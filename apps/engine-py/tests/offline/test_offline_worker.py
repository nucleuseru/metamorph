"""Unit & integration tests for the offline video/voice pull-queue processor and worker."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from metamorph_engine.config import EngineSettings
from metamorph_engine.offline.processor import (
    OfflineJobProcessor,
    OfflineJobSpec,
    probe_video_metadata,
)
from metamorph_engine.offline.worker import OfflineQueueWorker

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_test_mp4(path: Path, *, width: int, height: int, duration_s: float = 0.5) -> None:
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_s}:size={width}x{height}:rate=24",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:sample_rate=48000:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ]
    )


def _make_test_wav(path: Path, *, duration_s: float = 0.5) -> None:
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:sample_rate=48000:duration={duration_s}",
            str(path),
        ]
    )


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
@pytest.mark.parametrize(
    ("mode", "width", "height", "expected_orientation"),
    [
        ("video_and_voice", 180, 320, "portrait"),
        ("video_only", 320, 180, "landscape"),
        ("voice_only", 180, 320, "portrait"),
    ],
)
def test_offline_worker_processes_all_three_modes_with_mock_backend(
    tmp_path: Path,
    mode: Any,
    width: int,
    height: int,
    expected_orientation: str,
) -> None:
    src_mp4 = tmp_path / "source.mp4"
    ref_wav = tmp_path / "ref.wav"
    _make_test_mp4(src_mp4, width=width, height=height, duration_s=0.4)
    _make_test_wav(ref_wav, duration_s=0.4)

    src_bytes = src_mp4.read_bytes()
    ref_wav_bytes = ref_wav.read_bytes()
    uploaded_output: dict[str, bytes] = {}
    progress_events: list[dict[str, Any]] = []
    completed_events: list[dict[str, Any]] = []
    claimed_once = {"done": False}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/internal/offline-worker/claim":
            assert request.headers.get("authorization") == "Bearer secret-123"
            if claimed_once["done"]:
                return httpx.Response(204)
            claimed_once["done"] = True
            return httpx.Response(
                200,
                json={
                    "job_id": "job-1",
                    "mode": mode,
                    "prompt": "test character swap",
                    "source_url": "https://storage.test/source.mp4",
                    "source_filename": "source.mp4",
                    "ref_image_url": None,
                    "ref_audio_url": (
                        "https://storage.test/ref.wav" if mode != "video_only" else None
                    ),
                    "output_upload_url": "https://storage.test/output.mp4",
                    "output_content_type": "video/mp4",
                    "target_fps": 24,
                },
            )
        if request.url.path == "/source.mp4" and request.method == "GET":
            return httpx.Response(200, content=src_bytes)
        if request.url.path == "/ref.wav" and request.method == "GET":
            return httpx.Response(200, content=ref_wav_bytes)
        if request.url.path == "/output.mp4" and request.method == "PUT":
            uploaded_output["bytes"] = request.read()
            return httpx.Response(200)
        if request.url.path == "/internal/offline-worker/jobs/job-1/progress":
            progress_events.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/internal/offline-worker/jobs/job-1/complete":
            completed_events.append(json.loads(request.read().decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "status": "completed"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    client = httpx.Client(transport=transport)
    settings = EngineSettings(backend="mock", warmup_on_startup=False)
    processor = OfflineJobProcessor(settings, offload_dir=tmp_path / "offload", http_client=client)
    worker = OfflineQueueWorker(
        api_url="https://api.test",
        worker_secret="secret-123",
        worker_id="test-worker",
        processor=processor,
        http_client=client,
    )

    try:
        assert worker.run_one_cycle() is True
        assert worker.run_one_cycle() is False
    finally:
        worker.close()
        processor.close()
        client.close()

    assert "bytes" in uploaded_output and len(uploaded_output["bytes"]) > 500
    assert len(completed_events) == 1
    assert completed_events[0]["orientation"] == expected_orientation
    assert completed_events[0]["output_byte_size"] == len(uploaded_output["bytes"])
    assert len(progress_events) >= 2

    out_file = tmp_path / "verified_out.mp4"
    out_file.write_bytes(uploaded_output["bytes"])
    out_meta = probe_video_metadata(out_file)
    assert out_meta.orientation == expected_orientation
    assert out_meta.has_audio is True


def test_offline_job_spec_defaults_to_24fps() -> None:
    spec = OfflineJobSpec(
        job_id="j1",
        mode="video_only",
        prompt="hello",
        source_url="https://s/in.mp4",
        source_filename="in.mp4",
        ref_image_url=None,
        ref_audio_url=None,
        output_upload_url="https://s/out.mp4",
    )
    assert spec.target_fps == 24


def test_offline_worker_exits_cleanly_on_410_gone(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/internal/offline-worker/claim"
        return httpx.Response(410, json={"shutdown": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    processor = OfflineJobProcessor(
        EngineSettings(backend="mock", warmup_on_startup=False),
        offload_dir=tmp_path / "offload",
        http_client=client,
    )
    worker = OfflineQueueWorker(
        api_url="https://api.test",
        worker_secret="secret",
        worker_id="colab-ep-1",
        processor=processor,
        poll_interval_s=0.05,
        http_client=client,
    )
    worker.run_forever(once=False)
    assert calls == 1


def test_offline_worker_exits_after_idle_timeout(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    processor = OfflineJobProcessor(
        EngineSettings(backend="mock", warmup_on_startup=False),
        offload_dir=tmp_path / "offload",
        http_client=client,
    )
    worker = OfflineQueueWorker(
        api_url="https://api.test",
        worker_secret="secret",
        worker_id="colab-ep-idle",
        processor=processor,
        poll_interval_s=0.05,
        idle_timeout_s=0.12,
        http_client=client,
    )
    worker.run_forever(once=False)
    assert calls >= 2
