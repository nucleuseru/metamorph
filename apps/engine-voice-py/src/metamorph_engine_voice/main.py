"""FastAPI + uvloop entrypoint for metamorph-engine-voice."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from fastapi import FastAPI
from metamorph_shared.app_factory import (
    configure_engine_logging,
    create_engine_app,
    run_engine_server,
)

from metamorph_engine_voice.assets import VoiceAssetLoader
from metamorph_engine_voice.config import VoiceEngineSettings, get_settings
from metamorph_engine_voice.pipelines.base import VoicePipeline
from metamorph_engine_voice.session import VoiceSessionManager


def create_app(
    settings: VoiceEngineSettings | None = None,
    *,
    shutdown_callback: Callable[[], None] | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
    asset_transport: httpx.AsyncBaseTransport | None = None,
    pipeline_factory: Callable[[VoiceEngineSettings], VoicePipeline] | None = None,
) -> FastAPI:
    """Create and wire a configured FastAPI voice inference application."""
    cfg = settings or get_settings()
    return create_engine_app(
        title="metamorph-engine-voice",
        settings=cfg,
        asset_loader_factory=lambda s, t: VoiceAssetLoader(s, http_transport=t),
        session_manager_factory=lambda s, a: VoiceSessionManager(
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
        title="metamorph-engine-voice",
        package_name="metamorph_engine_voice",
        settings_factory=get_settings,
        app_builder=lambda s, cb: create_app(s, shutdown_callback=cb),
    )


__all__ = ["app", "configure_engine_logging", "create_app", "run"]

if __name__ == "__main__":
    run()
