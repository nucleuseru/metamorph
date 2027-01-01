"""Unit tests for WebRTC signaling, TURN URIs, SDP parsing, and DataChannel control."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from _testing import SAMPLE_OFFER_SDP, mint_jwt
from conftest import build_engine_test_settings, create_mock_engine_app
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.server.lifecycle import LifecycleState
from metamorph_engine.webrtc.codecs import (
    embed_ice_candidates_in_sdp,
    format_stun_uri,
    format_turn_uri,
    parse_offer_sdp_codecs,
)
from metamorph_engine.webrtc.runtime import (
    _load_gst_modules,
    assert_gstreamer_available,
    is_gstreamer_available,
)


def test_turn_and_stun_uri_percent_encoding() -> None:
    assert format_stun_uri("stun:203.0.113.10:3478") == "stun://203.0.113.10:3478"
    assert format_stun_uri("stun://203.0.113.10:3478") == "stun://203.0.113.10:3478"

    uri = format_turn_uri(
        "turn:203.0.113.10:3478?transport=udp",
        username="1799999999:sess-1:engine",
        credential="ab+cd/ef==",
    )
    assert uri == (
        "turn://1799999999%3Asess-1%3Aengine:ab%2Bcd%2Fef%3D%3D@203.0.113.10:3478?transport=udp"
    )

    tls_uri = format_turn_uri(
        "turns:turn.example.com:5349?transport=tcp",
        username="1799999999:u",
        credential="x/y+z=",
    )
    assert tls_uri == "turns://1799999999%3Au:x%2Fy%2Bz%3D@turn.example.com:5349?transport=tcp"


def test_parse_offer_sdp_codecs_prefers_h264_high_then_main_then_constrained_baseline() -> None:
    info = parse_offer_sdp_codecs(SAMPLE_OFFER_SDP)
    assert info.has_audio is True
    assert info.has_video is True
    assert info.media_order == ("audio", "video")
    assert info.video_codec == "H264"
    assert info.video_pt == 102
    assert info.video_h264_profile == "constrained-baseline"
    assert info.audio_pt == 111
    assert info.audio_mid == "0"
    assert info.video_mid == "1"

    high_and_cb_sdp = (
        "v=0\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102 104 106\r\n"
        "a=rtpmap:102 H264/90000\r\n"
        "a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n"
        "a=rtpmap:104 H264/90000\r\n"
        "a=fmtp:104 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=4d001f\r\n"
        "a=rtpmap:106 H264/90000\r\n"
        "a=fmtp:106 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=640c1f\r\n"
    )
    high_info = parse_offer_sdp_codecs(high_and_cb_sdp)
    assert high_info.video_codec == "H264"
    assert high_info.video_pt == 106
    assert high_info.video_h264_profile == "high"

    main_and_cb_sdp = (
        "v=0\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102 104\r\n"
        "a=rtpmap:102 H264/90000\r\n"
        "a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n"
        "a=rtpmap:104 H264/90000\r\n"
        "a=fmtp:104 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=4d001f\r\n"
    )
    main_info = parse_offer_sdp_codecs(main_and_cb_sdp)
    assert main_info.video_pt == 104
    assert main_info.video_h264_profile == "main"

    vp8_only = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=rtpmap:96 VP8/90000\r\n"
    vp8_info = parse_offer_sdp_codecs(vp8_only)
    assert vp8_info.has_video is True
    assert vp8_info.has_audio is False
    assert vp8_info.media_order == ("video",)
    assert vp8_info.video_codec == "VP8"
    assert vp8_info.video_pt == 96


def test_embed_ice_candidates_merges_without_duplication() -> None:
    sdp = (
        "v=0\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        "a=mid:0\r\n"
        "a=candidate:1 1 UDP 1 127.0.0.1 40000 typ host\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102\r\n"
        "a=mid:1\r\n"
    )
    merged = embed_ice_candidates_in_sdp(
        sdp,
        [
            (0, "candidate:1 1 UDP 1 127.0.0.1 40000 typ host"),
            (0, "candidate:2 1 UDP 2 203.0.113.10 49200 typ relay"),
            (1, "candidate:3 1 UDP 1 127.0.0.1 40001 typ host"),
        ],
    )
    assert merged.count("candidate:1 1 UDP") == 1
    assert "a=candidate:2 1 UDP 2 203.0.113.10 49200 typ relay" in merged
    assert "a=candidate:3 1 UDP 1 127.0.0.1 40001 typ host" in merged


def test_webrtc_ice_candidate_and_disconnect_transitions_to_grace(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_engine_test_settings(enable_voice=True, enable_video=True)
    app = create_mock_engine_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        offer = client.post(
            "/webrtc/offer",
            headers=headers,
            json={
                "sdp": SAMPLE_OFFER_SDP,
                "ice_servers": [
                    {"urls": ["stun:203.0.113.10:3478"]},
                    {
                        "urls": ["turn:203.0.113.10:3478?transport=udp"],
                        "username": "1799999999:sess:engine",
                        "credential": "secret+pass=",
                    },
                ],
            },
        )
        assert offer.status_code == 201
        peer_id = offer.json()["peer_id"]
        peer = app.state.test_webrtc_hub.latest
        assert len(peer.ice_servers) == 2

        ice_ok = client.post(
            "/webrtc/ice",
            headers=headers,
            json={
                "peer_id": peer_id,
                "candidate": "candidate:1 1 UDP 2122260223 127.0.0.1 55555 typ host",
                "sdp_mline_index": 0,
            },
        )
        assert ice_ok.status_code == 200
        assert len(peer.ice_candidates) == 1

        ice_missing = client.post(
            "/webrtc/ice",
            headers=headers,
            json={
                "peer_id": "unknown-peer",
                "candidate": "candidate:1 1 UDP 2122260223 127.0.0.1 55555 typ host",
                "sdp_mline_index": 0,
            },
        )
        assert ice_missing.status_code == 404

        peer.inject_control({"type": "track_state", "video_paused": True, "audio_muted": False})
        peer.inject_disconnect("ice_failed")

        status = client.get("/session/status", headers=headers).json()
        assert status["connected"] is False
        assert status["lifecycle_state"] == LifecycleState.DISCONNECT_GRACE


def test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path() -> None:
    """PyGObject loads typelibs via gi.repository.<NS>, not gi.repository attributes."""
    required: list[tuple[str, str]] = []
    imported: list[str] = []

    fake_gi = SimpleNamespace(require_version=lambda ns, ver: required.append((ns, ver)))
    fake_namespaces = {
        f"gi.repository.{ns}": SimpleNamespace(name=ns)
        for ns in (
            "GLib",
            "GObject",
            "Gst",
            "GstApp",
            "GstSdp",
            "GstWebRTC",
            "GstVideo",
        )
    }

    def _fake_import(name: str) -> object:
        imported.append(name)
        if name == "gi":
            return fake_gi
        if name == "gi.repository":
            # Bare module with NO attributes (matches real PyGObject DynamicImporter behavior)
            return SimpleNamespace()
        return fake_namespaces[name]

    with patch("metamorph_engine.webrtc.runtime.importlib.import_module", side_effect=_fake_import):
        mods = _load_gst_modules()

    assert [m.name for m in mods] == [
        "GLib",
        "GObject",
        "Gst",
        "GstApp",
        "GstSdp",
        "GstWebRTC",
        "GstVideo",
    ]
    assert ("GLib", "2.0") in required
    assert ("GstWebRTC", "1.0") in required
    assert "gi.repository" not in imported


def test_parse_offer_sdp_codecs_handles_bundle_only_port_zero() -> None:
    """RFC 8843 port-0 m-lines with a=bundle-only remain active; plain port-0 is rejected."""
    bundle_sdp = (
        "v=0\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102\r\n"
        "a=mid:video0\r\n"
        "a=rtpmap:102 H264/90000\r\n"
        "m=audio 0 UDP/TLS/RTP/SAVPF 111\r\n"
        "a=bundle-only\r\n"
        "a=mid:audio1\r\n"
        "a=rtpmap:111 OPUS/48000/2\r\n"
    )
    info = parse_offer_sdp_codecs(bundle_sdp)
    assert info.has_video is True
    assert info.has_audio is True
    assert info.media_order == ("video", "audio")
    assert info.audio_pt == 111

    rejected_sdp = (
        "v=0\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102\r\n"
        "a=mid:video0\r\n"
        "a=rtpmap:102 H264/90000\r\n"
        "m=audio 0 UDP/TLS/RTP/SAVPF 111\r\n"
        "a=mid:audio1\r\n"
        "a=rtpmap:111 OPUS/48000/2\r\n"
    )
    rejected = parse_offer_sdp_codecs(rejected_sdp)
    assert rejected.has_video is True
    assert rejected.has_audio is False
    assert rejected.media_order == ("video",)


def test_assert_gstreamer_available_reports_missing_elements_and_version() -> None:
    """assert_gstreamer_available surfaces missing elements instead of failing silently."""
    available = {"webrtcbin", "opusenc"}
    fake_gst = SimpleNamespace(
        is_initialized=lambda: True,
        init=lambda _arg: None,
        version_string=lambda: "GStreamer 1.24.2",
        ElementFactory=SimpleNamespace(find=lambda name: object() if name in available else None),
    )
    fake_mods = (None, None, fake_gst, None, None, None, None)

    with patch("metamorph_engine.webrtc.runtime._load_gst_modules", return_value=fake_mods):
        assert assert_gstreamer_available(("webrtcbin", "opusenc")) == "GStreamer 1.24.2"
        assert is_gstreamer_available() is True
        with pytest.raises(RuntimeError, match="x264enc"):
            assert_gstreamer_available(("webrtcbin", "x264enc"))

    with (
        patch(
            "metamorph_engine.webrtc.runtime._load_gst_modules",
            side_effect=ImportError("Namespace GLib not available"),
        ),
    ):
        assert is_gstreamer_available() is False
        with pytest.raises(ImportError, match="Namespace GLib not available"):
            assert_gstreamer_available()


def test_apply_opus_ptime_to_sdp_configures_low_latency_framing() -> None:
    from metamorph_engine.webrtc.codecs import apply_opus_ptime_to_sdp

    sdp = (
        "v=0\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        "a=rtpmap:111 opus/48000/2\r\n"
        "a=fmtp:111 minptime=20;stereo=1\r\n"
        "a=ptime:20\r\n"
        "a=maxptime:40\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102\r\n"
        "a=rtpmap:102 H264/90000\r\n"
    )
    updated = apply_opus_ptime_to_sdp(sdp, ptime_ms=10)
    assert "a=fmtp:111 minptime=10;stereo=1;useinbandfec=1\r\n" in updated
    assert "a=ptime:10\r\n" in updated
    assert "a=maxptime:20\r\n" in updated
    assert "a=ptime:20" not in updated
    assert "a=maxptime:40" not in updated

    no_fmtp = "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=rtpmap:111 opus/48000/2\r\n"
    added = apply_opus_ptime_to_sdp(no_fmtp, ptime_ms=10)
    assert "a=fmtp:111 minptime=10;useinbandfec=1\r\n" in added
    assert "a=ptime:10\r\n" in added

    video_only = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\na=rtpmap:102 H264/90000\r\n"
    assert apply_opus_ptime_to_sdp(video_only, ptime_ms=10) == video_only


def test_apply_video_bitrate_to_sdp_and_nvenc_settings() -> None:
    from metamorph_engine.webrtc.codecs import apply_video_bitrate_to_sdp, create_video_encoder

    sdp = (
        "v=0\r\n"
        "m=video 9 UDP/TLS/RTP/SAVPF 102\r\n"
        "a=rtpmap:102 H264/90000\r\n"
        "a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=640c1f\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        "a=rtpmap:111 opus/48000/2\r\n"
    )
    updated = apply_video_bitrate_to_sdp(sdp, start_kbps=2500, min_kbps=1000)
    assert (
        "a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=640c1f;"
        "x-google-start-bitrate=2500;x-google-min-bitrate=1000\r\n"
    ) in updated

    no_fmtp = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\na=rtpmap:102 H264/90000\r\n"
    added = apply_video_bitrate_to_sdp(no_fmtp, start_kbps=2500, min_kbps=1000)
    assert "a=fmtp:102 x-google-start-bitrate=2500;x-google-min-bitrate=1000\r\n" in added

    audio_only = "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=rtpmap:111 opus/48000/2\r\n"
    assert apply_video_bitrate_to_sdp(audio_only, start_kbps=2500, min_kbps=1000) == audio_only

    props: dict[str, object] = {}

    class _FakeElem:
        def find_property(self, name: str) -> object:
            return (
                object()
                if name
                in (
                    "bitrate",
                    "gop-size",
                    "bframes",
                    "zerolatency",
                    "repeat-sequence-header",
                    "spatial-aq",
                    "aq-strength",
                    "preset",
                    "rc-mode",
                )
                else None
            )

        def set_property(self, name: str, val: object) -> None:
            props[name] = val

    fake_gst = SimpleNamespace(ElementFactory=SimpleNamespace(make=lambda _f, _n=None: _FakeElem()))
    with patch("metamorph_engine.webrtc.codecs.probe_nvenc_h264", return_value=True):
        _enc, name = create_video_encoder(
            fake_gst,
            codec="H264",
            use_nvenc=True,
            bitrate_bps=6_000_000,
            fps=16,
            h264_profile="high",
        )
    assert name == "nvh264enc"
    assert props["gop-size"] == 32
    assert props["spatial-aq"] is True
    assert props["aq-strength"] == 8


def test_low_latency_engine_settings_defaults() -> None:
    from metamorph_engine.config import EngineSettings
    from metamorph_engine.video.base import (
        VIDEO_OUTPUT_BITRATE,
        VIDEO_SCHEDULER_SHIFT,
        VIDEO_SETTLE_FRAMES,
    )
    from metamorph_engine.voice.base import (
        VOICE_BLOCK_TIME_S,
        VOICE_DIFFUSION_STEPS,
        VOICE_EXTRA_CONTEXT_LEFT_S,
        VOICE_MAX_PROMPT_LENGTH_S,
    )
    from metamorph_engine.webrtc.av_sync import AV_SYNC_SAFETY_MARGIN_MS
    from metamorph_engine.webrtc.gst_peer import (
        WEBRTC_ICE_GATHER_TIMEOUT_S,
        WEBRTC_JITTER_BUFFER_MS,
        WEBRTC_MIN_VIDEO_BITRATE,
        WEBRTC_OPUS_FRAME_SIZE_MS,
    )

    settings = EngineSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.video_orientation == "landscape"
    assert settings.video_width == 1248
    assert settings.video_height == 720
    assert settings.video_fps == 16

    portrait = EngineSettings(_env_file=None, video_orientation="portrait")  # type: ignore[call-arg]
    assert portrait.video_width == 720
    assert portrait.video_height == 1248
    assert portrait.video_fps == 16

    assert pytest.approx(5.159) == VIDEO_SCHEDULER_SHIFT
    assert VIDEO_SETTLE_FRAMES == 12
    assert VIDEO_OUTPUT_BITRATE == 6_000_000
    assert WEBRTC_MIN_VIDEO_BITRATE == 1_500_000
    assert VOICE_DIFFUSION_STEPS == 15
    assert pytest.approx(0.2) == VOICE_BLOCK_TIME_S
    assert pytest.approx(5.0) == VOICE_MAX_PROMPT_LENGTH_S
    assert pytest.approx(3.0) == VOICE_EXTRA_CONTEXT_LEFT_S
    assert WEBRTC_JITTER_BUFFER_MS == 40
    assert WEBRTC_OPUS_FRAME_SIZE_MS == 10
    assert pytest.approx(1.5) == WEBRTC_ICE_GATHER_TIMEOUT_S
    assert pytest.approx(20.0) == AV_SYNC_SAFETY_MARGIN_MS
