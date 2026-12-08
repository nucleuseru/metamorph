"""Authenticated HTTP endpoints for session status, config, and shutdown."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from metamorph_engine.server.auth import RequireAuthDep, require_http_auth
from metamorph_engine.server.lifecycle import InstanceLifecycleManager, LifecycleState
from metamorph_engine.server.protocol import (
    ConfigUpdateResponse,
    SessionConfigPatch,
    SessionStatusResponse,
    ShutdownResponse,
)
from metamorph_engine.session import (
    AssetError,
    EngineSessionManager,
    ModalityForbiddenError,
)

router = APIRouter(
    prefix="/session",
    tags=["session"],
    dependencies=[Depends(require_http_auth)],
)


@router.get("/status")
async def get_session_status(
    request: Request,
    claims: RequireAuthDep,
) -> SessionStatusResponse:
    """Return instance lifecycle state, countdowns, staged assets, and latency telemetry."""
    settings = request.app.state.settings
    lifecycle: InstanceLifecycleManager = request.app.state.lifecycle
    manager: EngineSessionManager = request.app.state.session_manager
    active = manager.active_stream
    return SessionStatusResponse(
        instance_id=settings.instance_id,
        user_id=lifecycle.active_user_id or claims.sub,
        lifecycle_state=str(lifecycle.state),
        enabled_modalities=list(settings.enabled_modalities),
        connected=lifecycle.connected,
        active_session_id=active.session_id if active is not None else None,
        disconnect_countdown_s=lifecycle.disconnect_countdown_remaining_s(),
        idle_countdown_s=lifecycle.idle_countdown_remaining_s(),
        assets=manager.get_bootstrap_status(),
        sync=manager.get_sync_telemetry(),
    )


@router.post("/config")
async def update_session_config(
    request: Request,
    patch: SessionConfigPatch,
    claims: RequireAuthDep,
) -> ConfigUpdateResponse:
    """Update prompt, asset URLs/base64, or pipeline parameters (hot-swapping if active)."""
    if request.app.state.lifecycle.state == LifecycleState.BOOTING:
        raise HTTPException(status_code=503, detail="Instance is still warming up.")
    manager: EngineSessionManager = request.app.state.session_manager
    try:
        return await manager.apply_config_patch(
            patch,
            authorized_modalities=claims.modalities,
        )
    except ModalityForbiddenError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except AssetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/shutdown")
async def shutdown_instance(
    request: Request,
    claims: RequireAuthDep,
) -> ShutdownResponse:
    """Explicitly trigger graceful instance teardown and signed webhook emission."""
    lifecycle: InstanceLifecycleManager = request.app.state.lifecycle
    reason = f"api_requested_by:{claims.sub}"
    lifecycle.schedule_shutdown(reason)
    return ShutdownResponse(status="shutting_down", reason=reason)
