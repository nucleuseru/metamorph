"""HTTP, WebRTC signaling, and DataChannel control schemas for metamorph engines."""

from __future__ import annotations

from enum import IntEnum, IntFlag
from typing import Literal

from pydantic import BaseModel, Field

Modality = Literal["voice", "video"]


class Track(IntEnum):
    """Internal media track identifier."""

    VIDEO = 1
    AUDIO = 2


class FrameFlags(IntFlag):
    """Internal per-frame/chunk bitflags emitted by inference pipelines."""

    NONE = 0
    KEYFRAME = 0x0001
    END_OF_CHUNK = 0x0002
    SILENCE = 0x0004
    PASSTHROUGH = 0x0008
    SPEECH_ACTIVE = 0x0010
    START_OF_CHUNK = 0x0020


class VideoStartConfig(BaseModel):
    """Per-session video pipeline parameters."""

    enabled: bool = True
    width: int | None = Field(default=None, ge=16, le=4096)
    height: int | None = Field(default=None, ge=16, le=4096)
    fps: int | None = Field(default=None, ge=1, le=120)
    num_inference_steps: int | None = Field(default=None, ge=1, le=50)
    seed: int | None = None
    output_quality: int | None = Field(default=None, ge=1, le=100)
    freeze_kv_on_static: bool | None = None
    static_diff_thresh: float | None = Field(default=None, ge=0.0)


class AudioStartConfig(BaseModel):
    """Per-session voice pipeline parameters."""

    enabled: bool = True
    input_sample_rate: int = Field(default=22050, ge=8000, le=96000)
    output_sample_rate: int | None = Field(default=None, ge=8000, le=96000)
    diffusion_steps: int | None = Field(default=None, ge=1, le=50)
    cfg_rate: float | None = Field(default=None, ge=0.0, le=2.0)
    block_time_s: float | None = Field(default=None, gt=0.02, le=2.0)
    vad_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    passthrough: bool = False


class SessionConfigPatch(BaseModel):
    """Configuration & reference asset update payload for HTTP and DataChannel control."""

    prompt: str | None = None
    ref_image_url: str | None = None
    ref_image_base64: str | None = None
    clear_ref_image: bool = False
    ref_audio_url: str | None = None
    ref_audio_base64: str | None = None
    video: VideoStartConfig | None = None
    audio: AudioStartConfig | None = None


class IceServerConfig(BaseModel):
    """STUN/TURN ICE server configuration entry (RFC 8489 ephemeral credentials)."""

    urls: list[str]
    username: str | None = None
    credential: str | None = None


class WebRtcOfferRequest(BaseModel):
    """Browser SDP offer + ephemeral engine ICE servers + optional initial config."""

    sdp: str
    type: Literal["offer"] = "offer"
    ice_servers: list[IceServerConfig] = Field(default_factory=list)
    config: SessionConfigPatch | None = None


class WebRtcVideoConfig(BaseModel):
    """Active video stream dimensions and frame rate negotiated for WebRTC."""

    width: int
    height: int
    output_width: int
    output_height: int
    fps: int


class WebRtcAudioConfig(BaseModel):
    """Active audio stream parameters negotiated for WebRTC."""

    sample_rate: int
    block_time_s: float


class BootstrapStatus(BaseModel):
    """Summary of currently staged reference assets and pipeline state."""

    has_prompt: bool
    prompt_preview: str | None = None
    has_ref_image: bool
    has_ref_audio: bool
    voice_ready: bool
    video_ready: bool


class WebRtcAnswerResponse(BaseModel):
    """Engine SDP answer (with gathered ICE candidates) and active session metadata."""

    peer_id: str
    sdp: str
    type: Literal["answer"] = "answer"
    voice_active: bool
    video_active: bool
    video_config: WebRtcVideoConfig | None = None
    audio_config: WebRtcAudioConfig | None = None
    assets: BootstrapStatus


class WebRtcIceCandidateRequest(BaseModel):
    """Trickle ICE candidate posted from the browser to the engine."""

    peer_id: str
    candidate: str
    sdp_mline_index: int = Field(ge=0)
    sdp_mid: str | None = None


class WebRtcIceRestartRequest(BaseModel):
    """In-place ICE restart SDP offer posted for an existing peer."""

    peer_id: str
    sdp: str
    type: Literal["offer"] = "offer"
    ice_servers: list[IceServerConfig] = Field(default_factory=list)


class WebRtcIceRestartResponse(BaseModel):
    """Engine SDP answer (with fresh ICE candidates) for an in-place ICE restart."""

    peer_id: str
    sdp: str
    type: Literal["answer"] = "answer"


class WebRtcOkResponse(BaseModel):
    """Generic acknowledgement for WebRTC ICE and peer teardown endpoints."""

    ok: bool = True


class HealthResponse(BaseModel):
    """Liveness response for orchestrators and load balancers."""

    status: Literal["ok"] = "ok"
    instance_id: str
    backend: Literal["gpu", "mock"] = "gpu"
    enabled_modalities: list[Modality]


class ReadyResponse(BaseModel):
    """Readiness response reflecting startup warmup and shutdown status."""

    status: Literal["warming", "ready", "shutting_down"]
    lifecycle_state: str
    instance_id: str
    enabled_modalities: list[Modality]
    reason: str | None = None


class SyncTelemetry(BaseModel):
    """Real-time media latency and engine-side A/V hold telemetry."""

    video_latency_ms: float
    audio_latency_ms: float
    av_hold_video_ms: float = 0.0
    av_hold_audio_ms: float = 0.0


class SessionStatusResponse(BaseModel):
    """Authenticated instance & active stream status."""

    instance_id: str
    user_id: str | None = None
    lifecycle_state: str
    enabled_modalities: list[Modality]
    connected: bool
    active_session_id: str | None = None
    disconnect_countdown_s: float | None = None
    idle_countdown_s: float | None = None
    assets: BootstrapStatus
    sync: SyncTelemetry


class ConfigUpdateResponse(BaseModel):
    """Response returned after updating session prompt, assets, or parameters."""

    ok: bool = True
    hot_swapped: bool
    assets: BootstrapStatus


class ShutdownResponse(BaseModel):
    """Response returned when explicit graceful shutdown is initiated."""

    status: Literal["shutting_down"] = "shutting_down"
    reason: str
