"""Authenticated HTTP WebRTC signaling routes (/webrtc/offer, /webrtc/ice, /webrtc/sessions)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from metamorph_engine.server.auth import RequireAuthDep, require_http_auth
from metamorph_engine.server.lifecycle import LifecycleConflictError
from metamorph_engine.server.protocol import (
    WebRtcAnswerResponse,
    WebRtcIceCandidateRequest,
    WebRtcIceRestartRequest,
    WebRtcIceRestartResponse,
    WebRtcOfferRequest,
    WebRtcOkResponse,
)
from metamorph_engine.session import AssetError, ModalityForbiddenError
from metamorph_engine.webrtc.manager import (
    WebRtcNotReadyError,
    WebRtcPeerNotFoundError,
    WebRtcSessionController,
)

router = APIRouter(
    prefix="/webrtc",
    tags=["webrtc"],
    dependencies=[Depends(require_http_auth)],
)


@router.post("/offer", status_code=201)
async def post_webrtc_offer(
    request: Request,
    payload: WebRtcOfferRequest,
    claims: RequireAuthDep,
) -> WebRtcAnswerResponse:
    """Negotiate a browser WebRTC SDP offer and return a gathered GStreamer SDP answer."""
    controller: WebRtcSessionController = request.app.state.webrtc
    try:
        return await controller.handle_offer(payload, claims)
    except WebRtcNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LifecycleConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ModalityForbiddenError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (AssetError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/ice")
async def post_webrtc_ice(
    request: Request,
    payload: WebRtcIceCandidateRequest,
    _claims: RequireAuthDep,
) -> WebRtcOkResponse:
    """Deliver a trickled browser ICE candidate to the active WebRTC peer."""
    controller: WebRtcSessionController = request.app.state.webrtc
    try:
        await controller.handle_ice_candidate(payload)
    except WebRtcPeerNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return WebRtcOkResponse(ok=True)


@router.post("/ice-restart")
async def post_webrtc_ice_restart(
    request: Request,
    payload: WebRtcIceRestartRequest,
    _claims: RequireAuthDep,
) -> WebRtcIceRestartResponse:
    """Perform an in-place ICE restart on an active peer without tearing down media pipelines."""
    controller: WebRtcSessionController = request.app.state.webrtc
    try:
        return await controller.handle_ice_restart(payload)
    except WebRtcPeerNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/sessions/{peer_id}")
async def delete_webrtc_session(
    request: Request,
    peer_id: str,
    _claims: RequireAuthDep,
) -> WebRtcOkResponse:
    """Close an active WebRTC peer connection cleanly and transition to disconnect grace."""
    controller: WebRtcSessionController = request.app.state.webrtc
    await controller.handle_close(peer_id)
    return WebRtcOkResponse(ok=True)
