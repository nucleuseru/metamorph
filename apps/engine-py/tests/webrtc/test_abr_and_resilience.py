"""Unit tests for RTCP adaptive bitrate, Opus FEC scaling, and in-place ICE restart."""

from __future__ import annotations

from types import SimpleNamespace

from _testing import SAMPLE_OFFER_SDP, mint_jwt
from conftest import build_engine_test_settings, create_mock_engine_app
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.webrtc.abr import (
    AdaptiveBitrateController,
    NetworkFeedback,
    compute_opus_fec_loss_pct,
    extract_gst_stats_entries,
    parse_webrtc_stats_entries,
)


def test_parse_webrtc_stats_entries_handles_rtcp_rr_and_fixed_point_ntp() -> None:
    fb = parse_webrtc_stats_entries(
        [
            {"_name": "outbound-rtp", "type": "outbound-rtp", "packets-sent": 100},
            {
                "_name": "remote-inbound-rtp-video",
                "type": "remote-inbound-rtp",
                "fraction-lost": 0.075,
                "round-trip-time": 0.14,
                "jitter": 0.018,
            },
            {
                "_name": "remote-inbound-rtp-audio",
                "type": "remote-inbound-rtp",
                "rb-fractionlost": 51,  # 51 / 255 == 0.20
                "rb-round-trip": 65536 // 2,  # 0.5s -> 500ms
            },
        ]
    )
    assert fb is not None
    assert abs(fb.loss_fraction - 0.20) < 1e-6
    assert fb.rtt_ms is not None and abs(fb.rtt_ms - 500.0) < 1e-3
    assert fb.jitter_ms is not None and abs(fb.jitter_ms - 18.0) < 1e-3


def test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually() -> None:
    abr = AdaptiveBitrateController(
        initial_bitrate_bps=8_000_000,
        min_bitrate_bps=600_000,
        max_bitrate_bps=8_000_000,
        baseline_opus_loss_pct=10,
    )

    # Severe 12% packet loss -> immediate 35% bitrate reduction & Opus FEC bump to 30%
    d1 = abr.observe(NetworkFeedback(loss_fraction=0.12, rtt_ms=90.0), now_s=10.0)
    assert d1.video_bitrate_bps == 5_200_000
    assert d1.opus_fec_loss_pct == 30

    # Within 1.5s cooldown -> no double-drop
    d_cool = abr.observe(NetworkFeedback(loss_fraction=0.12, rtt_ms=110.0), now_s=10.5)
    assert d_cool.video_bitrate_bps is None

    # Downlink BWE cap overrides bitrate immediately
    d2 = abr.observe(
        NetworkFeedback(loss_fraction=0.04, rtt_ms=100.0, available_downlink_bps=1_200_000),
        now_s=12.0,
    )
    assert d2.video_bitrate_bps == 1_020_000

    # Clean network recovers gradually once cooldown passes and loss EWMA settles
    abr.observe(NetworkFeedback(loss_fraction=0.0, rtt_ms=80.0), now_s=14.0)
    abr.observe(NetworkFeedback(loss_fraction=0.0, rtt_ms=80.0), now_s=15.0)
    abr.observe(NetworkFeedback(loss_fraction=0.0, rtt_ms=80.0), now_s=16.0)
    d_up = abr.observe(NetworkFeedback(loss_fraction=0.0, rtt_ms=80.0), now_s=17.0)
    assert d_up.video_bitrate_bps is not None
    assert d_up.video_bitrate_bps > 1_020_000
    assert compute_opus_fec_loss_pct(0.0, baseline_pct=10) == 10


def test_datachannel_network_stats_drives_encoder_abr_and_opus_fec(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_engine_test_settings(
        enable_voice=True,
        enable_video=True,
        video_output_bitrate=8_000_000,
    )
    app = create_mock_engine_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])

    with TestClient(app) as client:
        resp = client.post(
            "/webrtc/offer",
            headers={"Authorization": f"Bearer {token}"},
            json={"sdp": SAMPLE_OFFER_SDP},
        )
        assert resp.status_code == 201
        peer = app.state.test_webrtc_hub.latest
        assert peer.bitrates == [8_000_000]

        peer.inject_control(
            {
                "type": "network_stats",
                "rx_loss_fraction": 0.14,
                "rtt_ms": 220.0,
                "jitter_ms": 35.0,
            }
        )
        assert len(peer.bitrates) == 2
        assert peer.bitrates[-1] < 8_000_000
        assert peer.opus_fec_pcts[-1] == 30


def test_http_ice_restart_renegotiates_existing_peer_and_rejects_stale_peer(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_engine_test_settings(enable_voice=True, enable_video=True)
    app = create_mock_engine_app(settings)
    token = mint_jwt(jwks_signer, modalities=["voice", "video"])
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        offer = client.post("/webrtc/offer", headers=headers, json={"sdp": SAMPLE_OFFER_SDP})
        assert offer.status_code == 201
        peer_id = offer.json()["peer_id"]
        peer = app.state.test_webrtc_hub.by_id[peer_id]

        restart = client.post(
            "/webrtc/ice-restart",
            headers=headers,
            json={
                "peer_id": peer_id,
                "sdp": SAMPLE_OFFER_SDP,
                "ice_servers": [
                    {
                        "urls": ["turn:203.0.113.10:3478?transport=udp"],
                        "username": "1700000000:sess:engine",
                        "credential": "fresh-cred",
                    }
                ],
            },
        )
        assert restart.status_code == 200
        body = restart.json()
        assert body["peer_id"] == peer_id
        assert body["type"] == "answer"
        assert "a=candidate:" in body["sdp"]
        assert len(peer.ice_restart_offers) == 1
        assert peer.ice_restart_offers[0][1][0].username == "1700000000:sess:engine"
        assert peer.keyframe_requests >= 1
        assert peer.closed is False

        stale = client.post(
            "/webrtc/ice-restart",
            headers=headers,
            json={"peer_id": "unknown-peer", "sdp": SAMPLE_OFFER_SDP},
        )
        assert stale.status_code == 404


def test_extract_gst_stats_entries_detaches_glib_enums_and_objects() -> None:
    """Stats extraction must materialize plain Python primitives before promise release."""

    class _FakeStruct:
        def __init__(self, name: str, fields: dict[str, object]) -> None:
            self._name = name
            self._keys = list(fields.keys())
            self._fields = fields

        def get_name(self) -> str:
            return self._name

        def n_fields(self) -> int:
            return len(self._keys)

        def nth_field_name(self, idx: int) -> str:
            return self._keys[idx]

        def get_value(self, name: str) -> object:
            return self._fields[name]

        def foreach(self, *_args: object) -> bool:
            return True

    inner = _FakeStruct(
        "remote-inbound-rtp",
        {
            "type": SimpleNamespace(value_nick="remote-inbound-rtp"),
            "fraction-lost": 0.05,
            "round-trip-time": 0.12,
            "nested-boxed": object(),
        },
    )
    outer = _FakeStruct("application/x-gst-webrtc-stats", {"stat0": inner})
    entries = extract_gst_stats_entries(outer)
    assert len(entries) == 1
    assert entries[0]["type"] == "remote-inbound-rtp"
    assert isinstance(entries[0]["nested-boxed"], str)
    fb = parse_webrtc_stats_entries(entries)
    assert fb is not None
    assert abs(fb.loss_fraction - 0.05) < 1e-6
    assert fb.rtt_ms is not None and abs(fb.rtt_ms - 120.0) < 1e-3
