"""FastAPI + uvloop entrypoint for metamorph-engine-video."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from fastapi import FastAPI
from metamorph_shared.app_factory import (
    configure_engine_logging,
    create_engine_app,
    run_engine_server,
)

from metamorph_engine_video.assets import VideoAssetLoader
from metamorph_engine_video.config import VideoEngineSettings, get_settings
from metamorph_engine_video.pipelines.base import VideoPipeline
from metamorph_engine_video.session import VideoSessionManager


def create_app(
    settings: VideoEngineSettings | None = None,
    *,
    shutdown_callback: Callable[[], None] | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
    asset_transport: httpx.AsyncBaseTransport | None = None,
    pipeline_factory: Callable[[VideoEngineSettings], VideoPipeline] | None = None,
) -> FastAPI:
    """Create and wire a configured FastAPI video inference application."""
    cfg = settings or get_settings()
    return create_engine_app(
        title="metamorph-engine-video",
        settings=cfg,
        asset_loader_factory=lambda s, t: VideoAssetLoader(s, http_transport=t),
        session_manager_factory=lambda s, a: VideoSessionManager(
            s, a, pipeline_factory=pipeline_factory
        ),
        shutdown_callback=shutdown_callback,
        webhook_transport=webhook_transport,
        asset_transport=asset_transport,
    )


app = create_app()


def run() -> None:
    """Launch uvicorn with uvloop and httptools wired to lifecycle exit."""
    run_engine_server(
        title="metamorph-engine-video",
        package_name="metamorph_engine_video",
        settings_factory=get_settings,
        app_builder=lambda s, cb: create_app(s, shutdown_callback=cb),
    )


__all__ = ["app", "configure_engine_logging", "create_app", "run"]

if __name__ == "__main__":
    run()
