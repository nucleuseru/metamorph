"""Single-user WebRTC peer controller, DataChannel control loop, takeover, and watchdogs."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import ValidationError

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.auth import AuthError, JWTAuthenticator, JWTClaims
from metamorph_engine.server.lifecycle import (
    InstanceLifecycleManager,
    LifecycleConflictError,
    LifecycleState,
)
from metamorph_engine.server.protocol import (
    SessionConfigPatch,
    WebRtcAnswerResponse,
    WebRtcAudioConfig,
    WebRtcIceCandidateRequest,
    WebRtcIceRestartRequest,
    WebRtcIceRestartResponse,
    WebRtcOfferRequest,
    WebRtcVideoConfig,
)
from metamorph_engine.session import (
    AssetError,
    EngineSessionManager,
    EngineStreamSession,
    ModalityForbiddenError,
)
from metamorph_engine.video.base import VideoFrameIn, VideoFrameOut
from metamorph_engine.voice.base import AudioChunkIn
from metamorph_engine.webrtc.abr import AdaptiveBitrateController, NetworkFeedback
from metamorph_engine.webrtc.gst_peer import (
    GstWebRtcPeerTransport,
    PeerCallbacks,
    WebRtcPeerTransport,
)

logger = logging.getLogger("metamorph_engine.webrtc.manager")

TransportFactory = Callable[
    [str, EngineSettings, PeerCallbacks, asyncio.AbstractEventLoop], WebRtcPeerTransport
]


def _default_transport_factory(
    peer_id: str,
    settings: EngineSettings,
    callbacks: PeerCallbacks,
    loop: asyncio.AbstractEventLoop,
) -> WebRtcPeerTransport:
    return GstWebRtcPeerTransport(
        peer_id=peer_id,
        settings=settings,
        callbacks=callbacks,
        loop=loop,
    )


class WebRtcNotReadyError(RuntimeError):
    """Raised when an offer arrives while the engine is still warming up."""


class WebRtcPeerNotFoundError(LookupError):
    """Raised when an ICE candidate or close targets an unknown/stale peer id."""


@dataclass(slots=True)
class _ActivePeer:
    peer_id: str
    lease_id: str
    claims: JWTClaims
    transport: WebRtcPeerTransport
    stream: EngineStreamSession
    abr: AdaptiveBitrateController
    last_heartbeat_mono: float
    expiry_task: asyncio.Task[None] | None = None
    heartbeat_task: asyncio.Task[None] | None = None
    abr_task: asyncio.Task[None] | None = None
    closing: bool = False


class WebRtcSessionController:
    """Owns the active dedicated-user WebRTC peer, lifecycle lease, and DataChannel protocol."""

    def __init__(
        self,
        *,
        settings: EngineSettings,
        authenticator: JWTAuthenticator,
        lifecycle: InstanceLifecycleManager,
        session_manager: EngineSessionManager,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        self._settings = settings
        self._authenticator = authenticator
        self._lifecycle = lifecycle
        self._session_manager = session_manager
        self._transport_factory = transport_factory or _default_transport_factory
        self._lock = asyncio.Lock()
        self._active: _ActivePeer | None = None

    @property
    def active_peer_id(self) -> str | None:
        return self._active.peer_id if self._active is not None else None

    def _ready_payload(self, peer: _ActivePeer) -> dict[str, Any]:
        return {
            "type": "ready",
            "peer_id": peer.peer_id,
            "user_id": peer.claims.sub,
            "instance_id": self._settings.instance_id,
            "authorized_modalities": list(peer.claims.modalities),
            "enabled_modalities": list(self._settings.enabled_modalities),
            "assets": self._session_manager.get_bootstrap_status().model_dump(),
        }

    def _auth_ok_payload(self, claims: JWTClaims) -> dict[str, Any]:
        return {
            "type": "auth_ok",
            "user_id": claims.sub,
            "instance_id": self._settings.instance_id,
            "authorized_modalities": list(claims.modalities),
            "enabled_modalities": list(self._settings.enabled_modalities),
            "assets": self._session_manager.get_bootstrap_status().model_dump(),
        }

    def _schedule_expiry_watchdog(self, peer: _ActivePeer) -> None:
        if peer.expiry_task is not None and not peer.expiry_task.done():
            peer.expiry_task.cancel()
            peer.expiry_task = None
        if not self._settings.enforce_token_expiry or not peer.claims.exp:
            return
        delay_s = max(0.0, peer.claims.exp + self._settings.jwt_leeway_s - time.time())
        expected_exp = peer.claims.exp

        async def _watchdog() -> None:
            try:
                await asyncio.sleep(delay_s)
                if peer.closing or peer.claims.exp != expected_exp:
                    return
                with contextlib.suppress(Exception):
                    await peer.transport.send_control(
                        {
                            "type": "error",
                            "code": "token_expired",
                            "message": "JWT expired; send auth_refresh or reconnect.",
                        }
                    )
                await self._teardown_peer(peer, reason="token_expired", release_lease=True)
            except asyncio.CancelledError:
                return

        peer.expiry_task = asyncio.create_task(
            _watchdog(), name=f"webrtc-expiry-{peer.peer_id[:8]}"
        )

    def _schedule_heartbeat_watchdog(self, peer: _ActivePeer) -> None:
        timeout_s = self._settings.webrtc_heartbeat_timeout_s

        async def _heartbeat() -> None:
            try:
                while not peer.closing:
                    await asyncio.sleep(min(5.0, timeout_s / 2.0))
                    if peer.closing:
                        return
                    if time.monotonic() - peer.last_heartbeat_mono > timeout_s:
                        logger.info(
                            "WebRTC heartbeat timed out after %.1fs (peer=%s)",
                            timeout_s,
                            peer.peer_id[:8],
                        )
                        await self._teardown_peer(
                            peer, reason="heartbeat_timeout", release_lease=True
                        )
                        return
            except asyncio.CancelledError:
                return

        peer.heartbeat_task = asyncio.create_task(
            _heartbeat(), name=f"webrtc-heartbeat-{peer.peer_id[:8]}"
        )

    def _apply_network_feedback(self, peer: _ActivePeer, feedback: NetworkFeedback) -> None:
        if peer.closing:
            return
        decision = peer.abr.observe(feedback)
        if decision.video_bitrate_bps is not None and peer.stream.video_active:
            logger.info(
                "ABR adjusted video bitrate -> %d kbps (peer=%s, loss=%.1f%%, rtt=%s)",
                decision.video_bitrate_bps // 1000,
                peer.peer_id[:8],
                feedback.loss_fraction * 100.0,
                f"{feedback.rtt_ms:.0f}ms" if feedback.rtt_ms is not None else "n/a",
            )
            peer.transport.update_video_bitrate(decision.video_bitrate_bps)
        if decision.opus_fec_loss_pct is not None and peer.stream.voice_active:
            logger.info(
                "ABR adjusted Opus FEC loss-pct -> %d%% (peer=%s)",
                decision.opus_fec_loss_pct,
                peer.peer_id[:8],
            )
            peer.transport.update_audio_fec(decision.opus_fec_loss_pct)

    def _schedule_abr_loop(self, peer: _ActivePeer) -> None:
        if not self._settings.webrtc_abr_enabled:
            return
        interval_s = self._settings.webrtc_abr_poll_interval_s

        async def _poll_stats() -> None:
            try:
                while not peer.closing:
                    await asyncio.sleep(interval_s)
                    if peer.closing:
                        return
                    feedback = await peer.transport.collect_network_feedback()
                    if feedback is not None:
                        self._apply_network_feedback(peer, feedback)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.debug("ABR stats loop exited for peer=%s", peer.peer_id[:8], exc_info=True)

        peer.abr_task = asyncio.create_task(_poll_stats(), name=f"webrtc-abr-{peer.peer_id[:8]}")

    async def _teardown_peer(
        self,
        peer: _ActivePeer,
        *,
        reason: str,
        release_lease: bool,
        notify_superseded: str | None = None,
    ) -> None:
        async with self._lock:
            if peer.closing:
                return
            peer.closing = True
            if self._active is peer:
                self._active = None

        current_task = asyncio.current_task()
        if (
            peer.expiry_task is not None
            and peer.expiry_task is not current_task
            and not peer.expiry_task.done()
        ):
            peer.expiry_task.cancel()
        if (
            peer.heartbeat_task is not None
            and peer.heartbeat_task is not current_task
            and not peer.heartbeat_task.done()
        ):
            peer.heartbeat_task.cancel()
        if (
            peer.abr_task is not None
            and peer.abr_task is not current_task
            and not peer.abr_task.done()
        ):
            peer.abr_task.cancel()

        if notify_superseded is not None:
            with contextlib.suppress(Exception):
                await peer.transport.send_control(
                    {"type": "session_superseded", "message": notify_superseded}
                )

        with contextlib.suppress(Exception):
            await self._session_manager.stop_stream(peer.stream)
        with contextlib.suppress(Exception):
            await peer.transport.close()

        if release_lease:
            await self._lifecycle.release_connection(peer.lease_id, reason=reason)

    async def _handle_control_message(self, peer: _ActivePeer, payload: dict[str, Any]) -> None:
        if peer.closing:
            return
        peer.last_heartbeat_mono = time.monotonic()
        msg_type = payload.get("type")

        if msg_type == "ping":
            await peer.transport.send_control(
                {"type": "pong", "t": payload.get("t"), "ts": time.time() * 1000.0}
            )
            return

        if msg_type == "auth_refresh":
            try:
                new_claims = self._authenticator.verify_token(str(payload.get("token") or ""))
                peer.claims = new_claims
                self._schedule_expiry_watchdog(peer)
                await peer.transport.send_control(self._auth_ok_payload(new_claims))
            except AuthError as exc:
                await peer.transport.send_control(
                    {"type": "error", "code": "auth_failed", "message": exc.detail}
                )
                await self._teardown_peer(peer, reason="auth_refresh_failed", release_lease=True)
            return

        if msg_type == "track_state":
            video_paused = payload.get("video_paused")
            audio_muted = payload.get("audio_muted")
            peer.stream.set_track_paused(
                video_paused=bool(video_paused) if isinstance(video_paused, bool) else None,
                audio_paused=bool(audio_muted) if isinstance(audio_muted, bool) else None,
            )
            return

        if msg_type == "network_stats":
            raw_loss = payload.get("rx_loss_fraction")
            raw_rtt = payload.get("rtt_ms")
            raw_jitter = payload.get("jitter_ms")
            raw_bwe = payload.get("available_downlink_bps")
            feedback = NetworkFeedback(
                loss_fraction=float(raw_loss) if isinstance(raw_loss, int | float) else 0.0,
                rtt_ms=float(raw_rtt) if isinstance(raw_rtt, int | float) else None,
                jitter_ms=float(raw_jitter) if isinstance(raw_jitter, int | float) else None,
                available_downlink_bps=(
                    float(raw_bwe) if isinstance(raw_bwe, int | float) else None
                ),
            )
            self._apply_network_feedback(peer, feedback)
            return

        if msg_type == "update_config":
            patch_data = {k: v for k, v in payload.items() if k != "type"}
            try:
                patch = SessionConfigPatch.model_validate(patch_data)
                res = await self._session_manager.apply_config_patch(
                    patch,
                    authorized_modalities=peer.claims.modalities,
                )
                if patch.video is not None and patch.video.output_quality is not None:
                    # Map 1-100 quality to proportional bitrate scaling around configured default
                    scale = max(0.35, min(1.5, patch.video.output_quality / 75.0))
                    new_max = round(self._settings.video_output_bitrate * scale)
                    clamped = peer.abr.set_max_bitrate(new_max)
                    peer.transport.update_video_bitrate(clamped)
                peer.transport.request_keyframe()
                await peer.transport.send_control({"type": "config_updated", **res.model_dump()})
            except ModalityForbiddenError as exc:
                await peer.transport.send_control(
                    {"type": "error", "code": "forbidden", "message": str(exc)}
                )
            except (ValidationError, AssetError, ValueError) as exc:
                await peer.transport.send_control(
                    {"type": "error", "code": "invalid_config", "message": str(exc)}
                )
            return

        if msg_type == "stop":
            with contextlib.suppress(Exception):
                await peer.transport.send_control({"type": "stopped"})
            await self._teardown_peer(peer, reason="client_stopped", release_lease=True)
            return

        await peer.transport.send_control(
            {
                "type": "error",
                "code": "unknown_message",
                "message": f"Unknown type: {msg_type!r}",
            }
        )

    async def handle_offer(
        self,
        req: WebRtcOfferRequest,
        claims: JWTClaims,
    ) -> WebRtcAnswerResponse:
        """Accept a browser SDP offer, supersede any stale peer, and start streaming."""
        if self._lifecycle.state == LifecycleState.BOOTING:
            raise WebRtcNotReadyError("Instance is still warming up.")
        if self._lifecycle.state == LifecycleState.SHUTTING_DOWN:
            raise LifecycleConflictError("Instance is shutting down.")

        peer_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        peer_holder: dict[str, _ActivePeer] = {}

        async def _on_video_frame(frame: VideoFrameIn) -> None:
            active = peer_holder.get("peer")
            if active is None or active.closing:
                return
            active.last_heartbeat_mono = time.monotonic()
            await active.stream.submit_video_frame(frame)

        async def _on_audio_chunk(chunk: AudioChunkIn) -> None:
            active = peer_holder.get("peer")
            if active is None or active.closing:
                return
            active.last_heartbeat_mono = time.monotonic()
            await active.stream.submit_audio_chunk(chunk)

        async def _on_control_message(payload: dict[str, Any]) -> None:
            active = peer_holder.get("peer")
            if active is not None:
                await self._handle_control_message(active, payload)

        async def _on_control_open() -> None:
            active = peer_holder.get("peer")
            if active is not None and not active.closing:
                active.last_heartbeat_mono = time.monotonic()
                await active.transport.send_control(self._ready_payload(active))

        async def _on_disconnected(reason: str) -> None:
            active = peer_holder.get("peer")
            if active is not None:
                await self._teardown_peer(active, reason=reason, release_lease=True)

        callbacks = PeerCallbacks(
            on_video_frame=_on_video_frame,
            on_audio_chunk=_on_audio_chunk,
            on_control_message=_on_control_message,
            on_control_open=_on_control_open,
            on_disconnected=_on_disconnected,
        )
        transport = self._transport_factory(peer_id, self._settings, callbacks, loop)

        async def _supersede(reason: str) -> None:
            active = peer_holder.get("peer")
            if active is not None:
                await self._teardown_peer(
                    active,
                    reason=reason,
                    release_lease=False,
                    notify_superseded=reason,
                )

        lease_id = await self._lifecycle.register_connection(claims.sub, _supersede)

        patch = req.config or SessionConfigPatch()
        try:

            async def _push_video(frame: VideoFrameOut, pts_ns: int, duration_ns: int) -> None:
                await transport.push_video(frame, pts_ns, duration_ns)

            async def _push_audio(
                samples: np.ndarray, sample_rate: int, pts_ns: int, duration_ns: int
            ) -> None:
                await transport.push_audio(samples, sample_rate, pts_ns, duration_ns)

            stream = await self._session_manager.start_stream(
                patch=patch,
                authorized_modalities=claims.modalities,
                on_video_out=_push_video,
                on_audio_out=_push_audio,
                send_control_cb=transport.send_control,
                session_id=peer_id,
            )

            v_cfg = stream.video_config
            a_cfg = stream.voice_config
            video_in_size = (
                (v_cfg.width, v_cfg.height)
                if v_cfg is not None
                else (self._settings.video_width, self._settings.video_height)
            )
            video_out_size = (
                (self._settings.video_output_width, self._settings.video_output_height)
                if self._settings.video_upscale and self._settings.backend == "gpu"
                else video_in_size
            )
            video_fps = v_cfg.fps if v_cfg is not None else self._settings.video_fps
            video_bitrate = (
                v_cfg.output_bitrate if v_cfg is not None else self._settings.video_output_bitrate
            )
            audio_in_sr = (
                a_cfg.input_sample_rate if a_cfg is not None else self._settings.voice_sample_rate
            )
            audio_out_sr = (
                a_cfg.output_sample_rate
                if a_cfg is not None
                else (
                    self._settings.voice_output_sample_rate
                    if self._settings.voice_enhance and self._settings.backend == "gpu"
                    else self._settings.voice_sample_rate
                )
            )

            answer_sdp = await transport.accept_offer(
                req.sdp,
                ice_servers=req.ice_servers,
                enable_video=stream.video_active,
                enable_audio=stream.voice_active,
                video_in_size=video_in_size,
                video_out_size=video_out_size,
                video_fps=video_fps,
                video_bitrate=video_bitrate,
                audio_in_sample_rate=audio_in_sr,
                audio_out_sample_rate=audio_out_sr,
            )
        except Exception:
            with contextlib.suppress(Exception):
                await self._session_manager.stop_stream(None)
            with contextlib.suppress(Exception):
                await transport.close()
            await self._lifecycle.release_connection(lease_id, reason="webrtc_offer_failed")
            raise

        abr = AdaptiveBitrateController(
            initial_bitrate_bps=video_bitrate,
            min_bitrate_bps=self._settings.webrtc_min_video_bitrate,
            max_bitrate_bps=video_bitrate,
            baseline_opus_loss_pct=self._settings.webrtc_opus_fec_loss_pct,
            enabled=self._settings.webrtc_abr_enabled,
        )
        active_peer = _ActivePeer(
            peer_id=peer_id,
            lease_id=lease_id,
            claims=claims,
            transport=transport,
            stream=stream,
            abr=abr,
            last_heartbeat_mono=time.monotonic(),
        )
        peer_holder["peer"] = active_peer

        async with self._lock:
            self._active = active_peer

        self._schedule_expiry_watchdog(active_peer)
        self._schedule_heartbeat_watchdog(active_peer)
        self._schedule_abr_loop(active_peer)

        return WebRtcAnswerResponse(
            peer_id=peer_id,
            sdp=answer_sdp,
            type="answer",
            voice_active=stream.voice_active,
            video_active=stream.video_active,
            video_config=(
                WebRtcVideoConfig(
                    width=video_in_size[0],
                    height=video_in_size[1],
                    output_width=video_out_size[0],
                    output_height=video_out_size[1],
                    fps=video_fps,
                )
                if stream.video_active
                else None
            ),
            audio_config=(
                WebRtcAudioConfig(
                    sample_rate=48000,
                    block_time_s=a_cfg.block_time_s,
                )
                if stream.voice_active and a_cfg is not None
                else None
            ),
            assets=self._session_manager.get_bootstrap_status(),
        )

    async def handle_ice_candidate(self, req: WebRtcIceCandidateRequest) -> None:
        """Forward a trickled browser ICE candidate to the active matching peer."""
        active = self._active
        if active is None or active.closing or active.peer_id != req.peer_id:
            raise WebRtcPeerNotFoundError(f"Active WebRTC peer '{req.peer_id}' not found.")
        active.last_heartbeat_mono = time.monotonic()
        await active.transport.add_ice_candidate(req.sdp_mline_index, req.candidate)

    async def handle_ice_restart(self, req: WebRtcIceRestartRequest) -> WebRtcIceRestartResponse:
        """Perform an in-place ICE restart on the matching active peer."""
        active = self._active
        if active is None or active.closing or active.peer_id != req.peer_id:
            raise WebRtcPeerNotFoundError(f"Active WebRTC peer '{req.peer_id}' not found.")
        active.last_heartbeat_mono = time.monotonic()
        answer_sdp = await active.transport.restart_ice(
            req.sdp,
            ice_servers=req.ice_servers,
        )
        return WebRtcIceRestartResponse(
            peer_id=active.peer_id,
            sdp=answer_sdp,
            type="answer",
        )

    async def handle_close(self, peer_id: str) -> None:
        """Close the matching active WebRTC peer and enter `disconnect_grace`."""
        active = self._active
        if active is None or active.peer_id != peer_id:
            return
        await self._teardown_peer(active, reason="client_closed", release_lease=True)

    async def shutdown(self) -> None:
        """Close any active WebRTC peer during instance shutdown."""
        active = self._active
        if active is not None:
            await self._teardown_peer(active, reason="instance_shutdown", release_lease=False)
