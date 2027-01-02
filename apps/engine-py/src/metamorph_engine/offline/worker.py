"""Pull-queue CLI worker (`metamorph-offline-worker`) for Colab T4 / GPU offline jobs."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from metamorph_engine.config import EngineSettings
from metamorph_engine.main import configure_engine_logging
from metamorph_engine.offline.processor import (
    OFFLINE_VIDEO_FPS,
    OfflineJobProcessor,
    OfflineJobSpec,
    Orientation,
)

logger = logging.getLogger("metamorph_engine.offline.worker")


class OfflineQueueWorker:
    """Polls `apps/api` for queued offline jobs, executes them, and reports progress/results."""

    def __init__(
        self,
        *,
        api_url: str,
        worker_secret: str,
        worker_id: str,
        processor: OfflineJobProcessor,
        poll_interval_s: float = 5.0,
        idle_timeout_s: float = 0.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.worker_secret = worker_secret
        self.worker_id = worker_id
        self.processor = processor
        self.poll_interval_s = max(0.05, poll_interval_s)
        self.idle_timeout_s = max(0.0, idle_timeout_s)
        self._http = http_client or httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0))
        self._owns_http = http_client is None
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.worker_secret}",
            "Content-Type": "application/json",
        }

    def claim_once(self) -> OfflineJobSpec | None:
        resp = self._http.post(
            f"{self.api_url}/internal/offline-worker/claim",
            headers=self._headers,
            json={"worker_id": self.worker_id},
        )
        if resp.status_code == 204:
            return None
        if resp.status_code == 410:
            logger.info("API signaled runtime shutdown (410 Gone); stopping worker cleanly.")
            self._stop_requested = True
            return None
        resp.raise_for_status()
        data = resp.json()
        return OfflineJobSpec(
            job_id=str(data["job_id"]),
            mode=data["mode"],
            prompt=data.get("prompt"),
            source_url=str(data["source_url"]),
            source_filename=str(data["source_filename"]),
            ref_image_url=data.get("ref_image_url"),
            ref_audio_url=data.get("ref_audio_url"),
            output_upload_url=str(data["output_upload_url"]),
            output_content_type=str(data.get("output_content_type") or "video/mp4"),
            target_fps=int(data.get("target_fps") or OFFLINE_VIDEO_FPS),
        )

    def report_progress(
        self,
        job_id: str,
        *,
        stage: str,
        progress_pct: int,
        completed_chunks: int,
        total_chunks: int,
        orientation: Orientation | None,
        duration_s: float | None,
    ) -> None:
        payload: dict[str, Any] = {
            "worker_id": self.worker_id,
            "stage": stage,
            "progress_pct": int(progress_pct),
            "completed_chunks": int(completed_chunks),
            "total_chunks": int(total_chunks),
        }
        if orientation is not None:
            payload["orientation"] = orientation
        if duration_s is not None:
            payload["duration_s"] = float(duration_s)
        try:
            resp = self._http.post(
                f"{self.api_url}/internal/offline-worker/jobs/{job_id}/progress",
                headers=self._headers,
                json=payload,
            )
            if resp.status_code >= 400:
                logger.warning("Progress update failed (%s): %s", resp.status_code, resp.text)
        except Exception as exc:
            logger.warning("Progress update error for job %s: %s", job_id, exc)

    def report_complete(
        self,
        job_id: str,
        *,
        output_byte_size: int,
        orientation: Orientation,
        duration_s: float,
    ) -> None:
        resp = self._http.post(
            f"{self.api_url}/internal/offline-worker/jobs/{job_id}/complete",
            headers=self._headers,
            json={
                "worker_id": self.worker_id,
                "output_byte_size": int(output_byte_size),
                "orientation": orientation,
                "duration_s": float(duration_s),
            },
        )
        resp.raise_for_status()

    def report_fail(self, job_id: str, error_message: str) -> None:
        try:
            self._http.post(
                f"{self.api_url}/internal/offline-worker/jobs/{job_id}/fail",
                headers=self._headers,
                json={
                    "worker_id": self.worker_id,
                    "error_message": (error_message or "Unknown worker error")[:1800],
                },
            )
        except Exception as exc:
            logger.error("Failed reporting job %s failure: %s", job_id, exc)

    def run_one_cycle(self) -> bool:
        """Attempt to claim and process a single job. Returns True if a job was claimed."""
        spec = self.claim_once()
        if spec is None:
            return False

        logger.info(
            "Claimed offline job %s (mode=%s, file=%s)",
            spec.job_id,
            spec.mode,
            spec.source_filename,
        )
        try:
            result = self.processor.process_job(
                spec,
                on_progress=lambda stage, pct, done_c, tot_c, orient, dur: self.report_progress(
                    spec.job_id,
                    stage=stage,
                    progress_pct=pct,
                    completed_chunks=done_c,
                    total_chunks=tot_c,
                    orientation=orient,
                    duration_s=dur,
                ),
            )
            self.report_complete(
                spec.job_id,
                output_byte_size=result.output_byte_size,
                orientation=result.orientation,
                duration_s=result.duration_s,
            )
            logger.info(
                "Completed offline job %s (output=%d bytes, orientation=%s, duration=%.2fs)",
                spec.job_id,
                result.output_byte_size,
                result.orientation,
                result.duration_s,
            )
        except Exception as exc:
            logger.exception("Offline job %s failed: %s", spec.job_id, exc)
            self.report_fail(spec.job_id, str(exc) or type(exc).__name__)
        return True

    def run_forever(self, *, once: bool = False) -> None:
        logger.info(
            "Starting metamorph-offline-worker id=%s api=%s poll=%.1fs idle_timeout=%.0fs once=%s",
            self.worker_id,
            self.api_url,
            self.poll_interval_s,
            self.idle_timeout_s,
            once,
        )
        idle_since: float | None = time.monotonic()
        while not self._stop_requested:
            try:
                claimed = self.run_one_cycle()
                if self._stop_requested:
                    return
                if claimed:
                    idle_since = time.monotonic()
                    if once:
                        return
                else:
                    if once:
                        logger.info("Queue empty (--once set); exiting.")
                        return
                    if (
                        self.idle_timeout_s > 0.0
                        and idle_since is not None
                        and (time.monotonic() - idle_since) >= self.idle_timeout_s
                    ):
                        logger.info(
                            "Worker idle for %.1fs (>= %.1fs); exiting cleanly.",
                            time.monotonic() - idle_since,
                            self.idle_timeout_s,
                        )
                        return
                    time.sleep(self.poll_interval_s)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                logger.exception("Worker poll error: %s", exc)
                if once:
                    raise
                time.sleep(self.poll_interval_s)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="metamorph-offline-worker",
        description="Pull-queue GPU worker for Metamorph offline video + voice jobs (Colab T4).",
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("OFFLINE_API_URL", ""),
        help="Base URL of apps/api (or set OFFLINE_API_URL).",
    )
    parser.add_argument(
        "--worker-secret",
        default=os.environ.get("OFFLINE_WORKER_SECRET", ""),
        help="Shared bearer secret matching OFFLINE_WORKER_SECRET on apps/api.",
    )
    parser.add_argument(
        "--worker-id",
        default=os.environ.get(
            "OFFLINE_WORKER_ID", f"colab-{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
        ),
        help="Unique worker identifier reported to apps/api.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=float(os.environ.get("OFFLINE_POLL_INTERVAL_S", "5.0")),
        help="Seconds between queue polls when idle (default: 5.0).",
    )
    parser.add_argument(
        "--idle-timeout-s",
        type=float,
        default=float(os.environ.get("OFFLINE_IDLE_TIMEOUT_S", "0")),
        help="Exit cleanly after this many idle seconds (0 disables self-exit).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one job (or exit immediately if queue is empty).",
    )
    parser.add_argument(
        "--backend",
        choices=("gpu", "mock"),
        default=os.environ.get("ENGINE_BACKEND", "gpu"),
        help="Inference backend ('gpu' or 'mock').",
    )
    parser.add_argument(
        "--offload-dir",
        default=os.environ.get("OFFLINE_OFFLOAD_DIR", "/content/offload"),
        help="Disk offload & quantized INT8 block cache directory.",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("ENGINE_LOG_LEVEL", "info"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    configure_engine_logging(args.log_level)

    if not args.api_url.strip():
        print("Error: --api-url or OFFLINE_API_URL is required.", file=sys.stderr)
        sys.exit(2)
    if not args.worker_secret.strip():
        print("Error: --worker-secret or OFFLINE_WORKER_SECRET is required.", file=sys.stderr)
        sys.exit(2)

    settings = EngineSettings(backend=args.backend, warmup_on_startup=False)
    processor = OfflineJobProcessor(settings, offload_dir=Path(args.offload_dir))
    worker = OfflineQueueWorker(
        api_url=args.api_url,
        worker_secret=args.worker_secret,
        worker_id=args.worker_id,
        processor=processor,
        poll_interval_s=args.poll_interval,
        idle_timeout_s=args.idle_timeout_s,
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        logger.info("Shutdown signal received; stopping after current cycle.")
        worker.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        worker.run_forever(once=args.once)
    finally:
        worker.close()
        processor.close()


if __name__ == "__main__":
    main()
