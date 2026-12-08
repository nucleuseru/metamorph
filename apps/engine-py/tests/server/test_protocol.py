"""Tests for the 16-byte multiplexed binary framing protocol."""

from __future__ import annotations

import pytest
from metamorph_engine.server.protocol import (
    HEADER_SIZE,
    AudioCodec,
    FrameFlags,
    ProtocolError,
    Track,
    VideoCodec,
    audio_codec_from_name,
    pack_frame,
    unpack_frame,
    video_codec_from_name,
)


def test_pack_unpack_h264_roundtrip() -> None:
    payload = b"\x00\x00\x00\x01\x65idr-slice"
    wire = pack_frame(
        Track.VIDEO,
        VideoCodec.H264_ANNEXB,
        seq=42,
        pts_us=1_234_567_890,
        payload=payload,
        flags=FrameFlags.KEYFRAME | FrameFlags.END_OF_CHUNK,
    )
    assert len(wire) == HEADER_SIZE + len(payload)

    header, view = unpack_frame(wire)
    assert header.version == 1
    assert header.track == Track.VIDEO
    assert header.codec == VideoCodec.H264_ANNEXB
    assert header.flags == (FrameFlags.KEYFRAME | FrameFlags.END_OF_CHUNK)
    assert header.seq == 42
    assert header.pts_us == 1_234_567_890
    assert bytes(view) == payload
    assert video_codec_from_name("h264") == VideoCodec.H264_ANNEXB


def test_pack_unpack_audio_roundtrip() -> None:
    payload = b"\x01\x02\x03\x04" * 16
    wire = pack_frame(
        Track.AUDIO,
        AudioCodec.PCM_S16LE,
        seq=99,
        pts_us=500_000,
        payload=memoryview(payload),
        flags=FrameFlags.SPEECH_ACTIVE,
    )
    header, view = unpack_frame(wire)
    assert header.track == Track.AUDIO
    assert header.codec == AudioCodec.PCM_S16LE
    assert header.flags == FrameFlags.SPEECH_ACTIVE
    assert header.seq == 99
    assert header.pts_us == 500_000
    assert bytes(view) == payload
    assert audio_codec_from_name("pcm_s16le") == AudioCodec.PCM_S16LE
    assert audio_codec_from_name("pcm_f32le") == AudioCodec.PCM_F32LE


def test_pack_unpack_audio_f32le_roundtrip() -> None:
    payload = b"\x00\x00\x80\x3f\x00\x00\x00\xbf"
    wire = pack_frame(
        Track.AUDIO,
        AudioCodec.PCM_F32LE,
        seq=100,
        pts_us=600_000,
        payload=payload,
        flags=FrameFlags.NONE,
    )
    header, view = unpack_frame(wire)
    assert header.track == Track.AUDIO
    assert header.codec == AudioCodec.PCM_F32LE
    assert header.seq == 100
    assert header.pts_us == 600_000
    assert bytes(view) == payload


def test_unpack_rejects_malformed_frames() -> None:
    with pytest.raises(ProtocolError, match="shorter"):
        unpack_frame(b"short")

    bad_ver = b"\x02\x11\x00\x00\x00\x00\x00\x01" + b"\x00" * 8
    with pytest.raises(ProtocolError, match="version"):
        unpack_frame(bad_ver)

    bad_track = b"\x01\x91\x00\x00\x00\x00\x00\x01" + b"\x00" * 8
    with pytest.raises(ProtocolError, match="track"):
        unpack_frame(bad_track)

    bad_codec = b"\x01\x19\x00\x00\x00\x00\x00\x01" + b"\x00" * 8
    with pytest.raises(ProtocolError, match="codec"):
        unpack_frame(bad_codec)


def test_pack_rejects_overflow_fields() -> None:
    with pytest.raises(ProtocolError, match="seq"):
        pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=-1, pts_us=0, payload=b"")
    with pytest.raises(ProtocolError, match="pts_us"):
        pack_frame(Track.AUDIO, AudioCodec.PCM_S16LE, seq=1, pts_us=-5, payload=b"")


def test_track_latency_tracker_smooths_envelope_and_clamps_negative() -> None:
    from metamorph_engine.session.telemetry import TrackLatencyTracker

    now = 100.0
    tracker = TrackLatencyTracker(Track.VIDEO, clock=lambda: now)

    tracker.note_ingress(pts_us=0, now_s=100.0)
    tracker.note_egress(pts_us=0, completed_at_s=100.200)
    assert tracker.get_telemetry().video_latency_ms == pytest.approx(200.0, abs=1.0)
    assert tracker.get_telemetry().audio_latency_ms == 0.0

    # Spike rises quickly (alpha=0.4)
    tracker.note_ingress(pts_us=100_000, now_s=100.1)
    tracker.note_egress(pts_us=100_000, completed_at_s=100.500)
    assert 260.0 <= tracker.get_telemetry().video_latency_ms <= 300.0

    # Negative elapsed clamps to >= 0 ms
    tracker.note_ingress(pts_us=200_000, now_s=100.2)
    tracker.note_egress(pts_us=200_000, completed_at_s=100.1)
    assert tracker.get_telemetry().video_latency_ms >= 0.0
