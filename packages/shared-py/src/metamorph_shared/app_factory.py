"""FastAPI + uvloop application factory and runner shared by metamorph engines."""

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

from metamorph_shared.auth import JWTAuthenticator
from metamorph_shared.config import BaseEngineSettings
from metamorph_shared.lifecycle import InstanceLifecycleManager
from metamorph_shared.routes import session_router, system_router, ws_router
from metamorph_shared.session import SessionManagerProtocol

logger = logging.getLogger("metamorph_shared.app")


def configure_engine_logging(package_name: str, level_name: str = "info") -> None:
    """Ensure `metamorph_shared.*` and `<package_name>.*` INFO/WARNING logs emit to stderr."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    for name in ("metamorph_shared", package_name):
        pkg_logger = logging.getLogger(name)
        pkg_logger.setLevel(level)
        if not pkg_logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(formatter)
            pkg_logger.addHandler(handler)
        pkg_logger.propagate = False


def create_engine_app[TSettings: BaseEngineSettings, TAssetLoader](
    *,
    title: str,
    settings: TSettings,
    asset_loader_factory: Callable[[TSettings, httpx.AsyncBaseTransport | None], TAssetLoader],
    session_manager_factory: Callable[[TSettings, TAssetLoader], SessionManagerProtocol],
    shutdown_callback: Callable[[], None] | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
    asset_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and wire a configured FastAPI inference application."""
    authenticator = JWTAuthenticator(settings)
    asset_loader = asset_loader_factory(settings, asset_transport)
    session_manager = session_manager_factory(settings, asset_loader)
    lifecycle = InstanceLifecycleManager(
        settings,
        shutdown_callback=shutdown_callback,
        webhook_transport=webhook_transport,
        on_teardown=session_manager.shutdown_pipelines,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        """Load pipeline, optionally bootstrap assets, and mark instance ready."""

        async def _boot_sequence() -> None:
            t_boot = time.monotonic()
            logger.info(
                "Starting %s boot (modalities=%s, async=%s)",
                title,
                ",".join(settings.enabled_modalities),
                settings.use_async_startup,
            )
            await session_manager.load_and_warmup()
            await session_manager.bootstrap_assets()
            logger.info(
                "%s warmup and asset bootstrap completed in %.1fs",
                title,
                time.monotonic() - t_boot,
            )
            await lifecycle.mark_ready()

        startup_task: asyncio.Task[None] | None = None
        if settings.use_async_startup:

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
            await session_manager.shutdown_pipelines()

    application = FastAPI(
        title=title,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    application.state.settings = settings
    application.state.authenticator = authenticator
    application.state.asset_loader = asset_loader
    application.state.session_manager = session_manager
    application.state.lifecycle = lifecycle

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(system_router)
    application.include_router(session_router)
    application.include_router(ws_router)
    return application


def run_engine_server[TSettings: BaseEngineSettings](
    *,
    title: str,
    package_name: str,
    settings_factory: Callable[[], TSettings],
    app_builder: Callable[[TSettings, Callable[[], None] | None], FastAPI],
) -> None:
    """Launch uvicorn with uvloop and httptools wired to lifecycle exit."""
    settings = settings_factory()
    configure_engine_logging(package_name, settings.log_level)
    server_holder: dict[str, uvicorn.Server] = {}

    def _trigger_exit() -> None:
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    application = app_builder(settings, _trigger_exit)
    config = uvicorn.Config(
        application,
        host=settings.host,
        port=settings.port,
        workers=1,
        loop="uvloop",
        http="httptools",
        ws="websockets-sansio",
        ws_max_size=settings.ws_max_size_bytes,
        ws_per_message_deflate=False,
        access_log=settings.access_log,
        log_level=settings.log_level,
    )
    server = uvicorn.Server(config)
    server_holder["server"] = server
    server.run()
