"""Shared test utilities: Ed25519 keypairs, JWT minting, and fake httpx transports."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import IceServerConfig
from metamorph_engine.video.base import VideoFrameIn, VideoFrameOut
from metamorph_engine.voice.base import AudioChunkIn
from metamorph_engine.webrtc.abr import NetworkFeedback
from metamorph_engine.webrtc.gst_peer import PeerCallbacks, WebRtcPeerTransport
from PIL import Image

SAMPLE_OFFER_SDP = (
    "v=0\r\n"
    "o=- 4611731400430051336 2 IN IP4 127.0.0.1\r\n"
    "s=-\r\n"
    "t=0 0\r\n"
    "a=group:BUNDLE 0 1 2\r\n"
    "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
    "c=IN IP4 0.0.0.0\r\n"
    "a=mid:0\r\n"
    "a=sendrecv\r\n"
    "a=rtpmap:111 opus/48000/2\r\n"
    "m=video 9 UDP/TLS/RTP/SAVPF 102 96\r\n"
    "c=IN IP4 0.0.0.0\r\n"
    "a=mid:1\r\n"
    "a=sendrecv\r\n"
    "a=rtpmap:102 H264/90000\r\n"
    "a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n"
    "a=rtpmap:96 VP8/90000\r\n"
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
    "c=IN IP4 0.0.0.0\r\n"
    "a=mid:2\r\n"
    "a=sctp-port:5000\r\n"
)


def make_i420_frame(width: int = 64, height: int = 48, fill: int = 128) -> np.ndarray:
    """Create a tightly packed uint8 I420 frame `(height * 3 // 2, width)`."""
    return np.full((height * 3 // 2, width), fill, dtype=np.uint8)


class FakeWebRtcPeerTransport(WebRtcPeerTransport):
    """In-memory deterministic `WebRtcPeerTransport` for fast CPU signaling/media tests."""

    def __init__(
        self,
        *,
        peer_id: str,
        settings: EngineSettings,
        callbacks: PeerCallbacks,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.peer_id = peer_id
        self.settings = settings
        self.callbacks = callbacks
        self.loop = loop
        self.offer_sdp: str | None = None
        self.ice_servers: list[IceServerConfig] = []
        self.ice_candidates: list[tuple[int, str]] = []
        self.control_out: list[dict[str, Any]] = []
        self.video_out: list[tuple[VideoFrameOut, int, int]] = []
        self.audio_out: list[tuple[np.ndarray, int, int, int]] = []
        self.bitrates: list[int] = []
        self.opus_fec_pcts: list[int] = []
        self.keyframe_requests: int = 0
        self.ice_restart_offers: list[tuple[str, list[IceServerConfig]]] = []
        self.next_network_feedback: NetworkFeedback | None = None
        self.audio_in_sample_rate: int | None = None
        self.audio_out_sample_rate: int | None = None
        self.closed = False

    async def accept_offer(
        self,
        sdp: str,
        *,
        ice_servers: list[IceServerConfig],
        enable_video: bool,
        enable_audio: bool,
        video_in_size: tuple[int, int],
        video_out_size: tuple[int, int],
        video_fps: int,
        video_bitrate: int,
        audio_in_sample_rate: int,
        audio_out_sample_rate: int,
    ) -> str:
        del enable_video, enable_audio, video_in_size, video_out_size, video_fps
        self.offer_sdp = sdp
        self.ice_servers = list(ice_servers)
        self.bitrates.append(video_bitrate)
        self.audio_in_sample_rate = audio_in_sample_rate
        self.audio_out_sample_rate = audio_out_sample_rate
        self.loop.call_soon(lambda: asyncio.create_task(self.callbacks.on_control_open()))
        return (
            "v=0\r\n"
            "o=- 1 2 IN IP4 127.0.0.1\r\n"
            "s=metamorph-fake-answer\r\n"
            "t=0 0\r\n"
            "a=candidate:1 1 UDP 2122260223 127.0.0.1 50000 typ host\r\n"
        )

    async def add_ice_candidate(self, sdp_mline_index: int, candidate: str) -> None:
        self.ice_candidates.append((sdp_mline_index, candidate))

    async def send_control(self, payload: dict[str, Any]) -> None:
        self.control_out.append(payload)

    async def push_video(self, frame: VideoFrameOut, pts_ns: int, duration_ns: int) -> None:
        self.video_out.append((frame, pts_ns, duration_ns))

    async def push_audio(
        self,
        samples: np.ndarray,
        sample_rate: int,
        pts_ns: int,
        duration_ns: int,
    ) -> None:
        self.audio_out.append((samples.copy(), sample_rate, pts_ns, duration_ns))

    def update_video_bitrate(self, bitrate_bps: int) -> None:
        self.bitrates.append(bitrate_bps)

    def update_audio_fec(self, loss_pct: int) -> None:
        self.opus_fec_pcts.append(loss_pct)

    def request_keyframe(self) -> None:
        self.keyframe_requests += 1

    async def collect_network_feedback(self) -> NetworkFeedback | None:
        fb = self.next_network_feedback
        self.next_network_feedback = None
        return fb

    async def restart_ice(
        self,
        sdp: str,
        *,
        ice_servers: list[IceServerConfig],
    ) -> str:
        self.ice_restart_offers.append((sdp, list(ice_servers)))
        self.keyframe_requests += 1
        return (
            "v=0\r\n"
            "o=- 1 3 IN IP4 127.0.0.1\r\n"
            "s=metamorph-fake-ice-restart\r\n"
            "t=0 0\r\n"
            "a=candidate:2 1 UDP 2122260223 127.0.0.1 50001 typ host\r\n"
        )

    async def close(self) -> None:
        self.closed = True

    def inject_control(self, payload: dict[str, Any]) -> None:
        fut = asyncio.run_coroutine_threadsafe(
            self.callbacks.on_control_message(payload), self.loop
        )
        fut.result(timeout=2.0)

    def inject_video(self, frame: VideoFrameIn) -> None:
        fut = asyncio.run_coroutine_threadsafe(self.callbacks.on_video_frame(frame), self.loop)
        fut.result(timeout=2.0)

    def inject_audio(self, chunk: AudioChunkIn) -> None:
        fut = asyncio.run_coroutine_threadsafe(self.callbacks.on_audio_chunk(chunk), self.loop)
        fut.result(timeout=2.0)

    def inject_disconnect(self, reason: str = "ice_failed") -> None:
        fut = asyncio.run_coroutine_threadsafe(self.callbacks.on_disconnected(reason), self.loop)
        fut.result(timeout=2.0)


class FakeWebRtcHub:
    """Factory capturing every created `FakeWebRtcPeerTransport` for assertions."""

    def __init__(self) -> None:
        self.peers: list[FakeWebRtcPeerTransport] = []
        self.by_id: dict[str, FakeWebRtcPeerTransport] = {}

    def __call__(
        self,
        peer_id: str,
        settings: EngineSettings,
        callbacks: PeerCallbacks,
        loop: asyncio.AbstractEventLoop,
    ) -> FakeWebRtcPeerTransport:
        peer = FakeWebRtcPeerTransport(
            peer_id=peer_id,
            settings=settings,
            callbacks=callbacks,
            loop=loop,
        )
        self.peers.append(peer)
        self.by_id[peer_id] = peer
        return peer

    @property
    def latest(self) -> FakeWebRtcPeerTransport:
        assert self.peers, "No FakeWebRtcPeerTransport created yet."
        return self.peers[-1]


def make_jpeg_bytes(
    *,
    width: int = 64,
    height: int = 48,
    color: tuple[int, int, int] = (100, 140, 220),
) -> bytes:
    """Create an in-memory JPEG image."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def generate_ed25519_keypair() -> tuple[Ed25519PrivateKey, str]:
    """Generate an ephemeral Ed25519 private key and its PEM public key."""
    private_key = Ed25519PrivateKey.generate()
    public_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return private_key, public_pem


def jwks_for(private_key: Ed25519PrivateKey, kid: str = "key-1") -> dict[str, Any]:
    """Build a JWKS payload containing the Ed25519 public key for `kid`."""
    raw = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    x = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return {"keys": [{"kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "kid": kid, "x": x}]}


def mint_jwt(
    private_key: Ed25519PrivateKey,
    *,
    kid: str | None = "key-1",
    sub: str = "user-1",
    aud: str | None = "inst-1",
    iss: str | None = None,
    modalities: list[str] | None = None,
    exp_offset_s: int = 300,
) -> str:
    """Mint an EdDSA JWT matching the apps/api contract."""
    now = int(time.time())
    payload: dict[str, Any] = {
        "sub": sub,
        "iat": now,
        "exp": now + exp_offset_s,
    }
    if aud is not None:
        payload["aud"] = aud
    if iss is not None:
        payload["iss"] = iss
    if modalities is not None:
        payload["modalities"] = modalities
    headers = {"kid": kid} if kid is not None else None
    return jwt.encode(payload, private_key, algorithm="EdDSA", headers=headers)


@dataclass
class RecordedWebhook:
    """Captured lifecycle webhook call."""

    url: str
    headers: dict[str, str]
    body: bytes
    payload: dict[str, Any]


@dataclass
class WebhookRecorder(httpx.AsyncBaseTransport):
    """Fake httpx transport capturing signed lifecycle webhooks."""

    secret: str | None = None
    events: list[RecordedWebhook] = field(default_factory=list)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = request.content
        headers = {k.lower(): v for k, v in request.headers.items()}
        payload = json.loads(body.decode("utf-8"))
        if self.secret is not None:
            sig = headers.get("x-metamorph-signature")
            expected = (
                "sha256=" + hmac.new(self.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
            )
            assert sig == expected, f"Invalid webhook signature: {sig} != {expected}"
        self.events.append(
            RecordedWebhook(
                url=str(request.url),
                headers=headers,
                body=body,
                payload=payload,
            )
        )
        return httpx.Response(200, json={"ok": True})


class StaticAssetTransport(httpx.AsyncBaseTransport):
    """Fake httpx transport serving fixed binary assets by URL."""

    def __init__(self, assets: dict[str, bytes]) -> None:
        self._assets = assets

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url not in self._assets:
            return httpx.Response(404)
        data = self._assets[url]
        return httpx.Response(
            200,
            content=data,
            headers={"content-length": str(len(data))},
        )
