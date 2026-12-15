"""FastAPI + uvloop + GStreamer WebRTC entrypoint for metamorph-engine."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from metamorph_engine.config import EngineSettings, get_settings
from metamorph_engine.server.auth import JWTAuthenticator
from metamorph_engine.server.lifecycle import InstanceLifecycleManager
from metamorph_engine.server.log_forwarder import EngineLogForwarder
from metamorph_engine.server.routes import session_router, system_router, webrtc_router
from metamorph_engine.session import AssetLoader, EngineSessionManager
from metamorph_engine.video.base import VideoPipeline
from metamorph_engine.voice.base import VoicePipeline
from metamorph_engine.webrtc.manager import TransportFactory, WebRtcSessionController
from metamorph_engine.webrtc.runtime import GstRuntime

logger = logging.getLogger("metamorph_engine.main")


def configure_engine_logging(level_name: str = "info") -> None:
    """Ensure `metamorph_engine.*` INFO/WARNING logs emit to stderr."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    pkg_logger = logging.getLogger("metamorph_engine")
    pkg_logger.setLevel(level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(formatter)
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False


def create_app(
    settings: EngineSettings | None = None,
    *,
    shutdown_callback: Callable[[], None] | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
    asset_transport: httpx.AsyncBaseTransport | None = None,
    voice_pipeline_factory: Callable[[EngineSettings], VoicePipeline] | None = None,
    video_pipeline_factory: Callable[[EngineSettings], VideoPipeline] | None = None,
    webrtc_transport_factory: TransportFactory | None = None,
) -> FastAPI:
    """Create and wire a configured FastAPI unified inference application."""
    cfg = settings or get_settings()
    authenticator = JWTAuthenticator(cfg)
    asset_loader = AssetLoader(cfg, http_transport=asset_transport)
    session_manager = EngineSessionManager(
        cfg,
        asset_loader,
        voice_pipeline_factory=voice_pipeline_factory,
        video_pipeline_factory=video_pipeline_factory,
    )

    webrtc_holder: list[WebRtcSessionController] = []

    async def _teardown_all() -> None:
        if webrtc_holder:
            await webrtc_holder[0].shutdown()
        await session_manager.shutdown_pipelines()

    lifecycle = InstanceLifecycleManager(
        cfg,
        shutdown_callback=shutdown_callback,
        webhook_transport=webhook_transport,
        on_teardown=_teardown_all,
    )
    webrtc_controller = WebRtcSessionController(
        settings=cfg,
        authenticator=authenticator,
        lifecycle=lifecycle,
        session_manager=session_manager,
        transport_factory=webrtc_transport_factory,
    )
    webrtc_holder.append(webrtc_controller)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        """Load pipelines, optionally bootstrap assets, and mark instance ready."""

        async def _boot_sequence() -> None:
            t_boot = time.monotonic()
            logger.info(
                "Starting metamorph-engine boot (modalities=%s, async=%s)",
                list(cfg.enabled_modalities),
                cfg.use_async_startup,
            )
            await session_manager.load_and_warmup()
            await session_manager.bootstrap_assets()
            logger.info(
                "metamorph-engine warmup and asset bootstrap completed in %.1fs",
                time.monotonic() - t_boot,
            )
            await lifecycle.mark_ready()

        startup_task: asyncio.Task[None] | None = None
        if cfg.use_async_startup:

            async def _run_async_boot() -> None:
                try:
                    await _boot_sequence()
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    logger.exception("Async startup warmup failed: %s", exc)
                    await lifecycle.mark_startup_failed(str(exc) or type(exc).__name__)

            startup_task = asyncio.create_task(_run_async_boot(), name="engine-startup-warmup")
        else:
            await _boot_sequence()

        try:
            yield
        finally:
            if startup_task is not None and not startup_task.done():
                startup_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await startup_task
            await lifecycle.cancel_timers()
            await webrtc_controller.shutdown()
            await session_manager.shutdown_pipelines()
            GstRuntime.stop_if_running()

    application = FastAPI(
        title="metamorph-engine",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    application.state.settings = cfg
    application.state.authenticator = authenticator
    application.state.asset_loader = asset_loader
    application.state.session_manager = session_manager
    application.state.lifecycle = lifecycle
    application.state.webrtc = webrtc_controller

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(system_router)
    application.include_router(session_router)
    application.include_router(webrtc_router)
    return application


app = create_app()


def run() -> None:
    """Launch uvicorn with uvloop and httptools wired to lifecycle exit."""
    cfg = get_settings()
    log_forwarder: EngineLogForwarder | None = None
    if cfg.lifecycle_webhook_url and cfg.lifecycle_webhook_secret:
        logs_url = f"{cfg.lifecycle_webhook_url.rstrip('/')}/logs"
        log_forwarder = EngineLogForwarder(
            logs_url=logs_url,
            secret=cfg.lifecycle_webhook_secret,
            instance_id=cfg.instance_id,
            modalities=list(cfg.enabled_modalities),
        )
        log_forwarder.start(capture_fds=True)

    configure_engine_logging(cfg.log_level)
    server_holder: dict[str, uvicorn.Server] = {}

    def _trigger_exit() -> None:
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    application = create_app(cfg, shutdown_callback=_trigger_exit)
    uv_config = uvicorn.Config(
        application,
        host=cfg.host,
        port=cfg.port,
        workers=1,
        loop="uvloop",
        http="httptools",
        access_log=cfg.access_log,
        log_level=cfg.log_level,
    )
    server = uvicorn.Server(uv_config)
    server_holder["server"] = server
    try:
        server.run()
    finally:
        if log_forwarder is not None:
            log_forwarder.stop()


__all__ = ["app", "configure_engine_logging", "create_app", "run"]

if __name__ == "__main__":
    run()
