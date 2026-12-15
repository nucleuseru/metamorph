"""Unit tests for WebRTC signaling, TURN URIs, SDP parsing, and DataChannel control."""

from __future__ import annotations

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


def test_parse_offer_sdp_codecs_prefers_h264_constrained_baseline_and_preserves_order() -> None:
    info = parse_offer_sdp_codecs(SAMPLE_OFFER_SDP)
    assert info.has_audio is True
    assert info.has_video is True
    assert info.media_order == ("audio", "video")
    assert info.video_codec == "H264"
    assert info.video_pt == 102
    assert info.audio_pt == 111
    assert info.audio_mid == "0"
    assert info.video_mid == "1"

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
