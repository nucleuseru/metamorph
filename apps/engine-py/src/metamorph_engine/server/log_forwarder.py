"""OS file-descriptor tee forwarding all container stdout/stderr logs to apps/api."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import queue
import sys
import threading
import time
from typing import Any, Literal

import httpx

LogStream = Literal["stdout", "stderr"]


def sign_log_batch(raw_body: bytes, secret: str) -> str:
    """Compute `sha256=<hex>` HMAC-SHA256 matching `apps/api`'s webhook verifier."""
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class EngineLogForwarder:
    """Tees OS stdout/stderr fds (1 & 2) and ships all raw lines to apps/api in signed batches."""

    def __init__(
        self,
        *,
        logs_url: str,
        secret: str,
        instance_id: str,
        modalities: list[str],
        flush_interval_s: float = 1.0,
        max_batch_size: int = 100,
        max_queue_size: int = 4096,
        http_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._logs_url = logs_url
        self._secret = secret
        self._instance_id = instance_id
        self._modalities = list(modalities)
        self._flush_interval_s = max(0.05, float(flush_interval_s))
        self._max_batch_size = max(1, int(max_batch_size))
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(64, int(max_queue_size)))
        self._stop_event = threading.Event()
        self._client = httpx.Client(timeout=5.0, transport=http_transport)

        self._installed_fds: list[tuple[int, int, int]] = []  # (target_fd, saved_fd, read_fd)
        self._reader_threads: list[threading.Thread] = []
        self._sender_thread: threading.Thread | None = None
        self._started = False

    def enqueue_line(self, stream: LogStream, line: str, *, timestamp: float | None = None) -> None:
        """Enqueue one raw log line without blocking; drops oldest if queue is saturated."""
        entry: dict[str, Any] = {
            "stream": stream,
            "line": line,
            "timestamp": time.time() if timestamp is None else float(timestamp),
        }
        try:
            self._queue.put_nowait(entry)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._queue.get_nowait()
            with contextlib.suppress(queue.Full):
                self._queue.put_nowait(entry)

    def start(self, *, capture_fds: bool = True) -> None:
        """Start background sender thread and optionally tee OS stdout/stderr fds."""
        if self._started:
            return
        self._started = True
        self._stop_event.clear()

        if capture_fds:
            self._install_fd_tee(1, "stdout")
            self._install_fd_tee(2, "stderr")

        self._sender_thread = threading.Thread(
            target=self._sender_loop,
            name="engine-log-sender",
            daemon=True,
        )
        self._sender_thread.start()

    def _install_fd_tee(self, target_fd: int, stream: LogStream) -> None:
        try:
            if target_fd == 1:
                sys.stdout.flush()
            elif target_fd == 2:
                sys.stderr.flush()
            saved_fd = os.dup(target_fd)
            read_fd, write_fd = os.pipe()
            os.dup2(write_fd, target_fd)
            os.close(write_fd)
        except OSError:
            return

        self._installed_fds.append((target_fd, saved_fd, read_fd))
        reader = threading.Thread(
            target=self._reader_loop,
            args=(stream, read_fd, saved_fd),
            name=f"engine-log-tee-{stream}",
            daemon=True,
        )
        self._reader_threads.append(reader)
        reader.start()

    def _reader_loop(self, stream: LogStream, read_fd: int, saved_fd: int) -> None:
        pending = ""
        try:
            while True:
                chunk = os.read(read_fd, 8192)
                if not chunk:
                    break
                with contextlib.suppress(OSError):
                    os.write(saved_fd, chunk)
                text = pending + chunk.decode("utf-8", errors="replace")
                lines = text.split("\n")
                pending = lines.pop()
                for line in lines:
                    self.enqueue_line(stream, line)
        except OSError:
            pass
        finally:
            if pending:
                self.enqueue_line(stream, pending)
            with contextlib.suppress(OSError):
                os.close(read_fd)

    def _drain_batch(self) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        deadline = time.monotonic() + self._flush_interval_s
        while len(batch) < self._max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and batch:
                break
            timeout = max(0.02, min(0.2, remaining if remaining > 0 else 0.05))
            try:
                batch.append(self._queue.get(timeout=timeout))
            except queue.Empty:
                if batch or self._stop_event.is_set():
                    break
        return batch

    def _flush_batch(self, entries: list[dict[str, Any]]) -> None:
        if not entries:
            return
        payload = {
            "instance_id": self._instance_id,
            "modalities": self._modalities,
            "entries": entries,
        }
        raw_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        sig = sign_log_batch(raw_body, self._secret)
        with contextlib.suppress(Exception):
            self._client.post(
                self._logs_url,
                content=raw_body,
                headers={
                    "Content-Type": "application/json",
                    "X-Metamorph-Signature": sig,
                },
            )

    def _sender_loop(self) -> None:
        while not self._stop_event.is_set():
            batch = self._drain_batch()
            if batch:
                self._flush_batch(batch)
        # Final drain after stop_event is set
        while True:
            tail: list[dict[str, Any]] = []
            while len(tail) < self._max_batch_size:
                try:
                    tail.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            if not tail:
                break
            self._flush_batch(tail)

    def stop(self, *, timeout: float = 2.0) -> None:
        """Restore original fds, drain remaining buffered lines, and close HTTP client."""
        if not self._started:
            return
        with contextlib.suppress(Exception):
            sys.stdout.flush()
            sys.stderr.flush()

        for target_fd, saved_fd, _read_fd in self._installed_fds:
            with contextlib.suppress(OSError):
                os.dup2(saved_fd, target_fd)
            with contextlib.suppress(OSError):
                os.close(saved_fd)
        self._installed_fds.clear()

        for reader in self._reader_threads:
            reader.join(timeout=min(0.5, timeout))
        self._reader_threads.clear()

        self._stop_event.set()
        if self._sender_thread is not None:
            self._sender_thread.join(timeout=timeout)
            self._sender_thread = None

        with contextlib.suppress(Exception):
            self._client.close()
        self._started = False
