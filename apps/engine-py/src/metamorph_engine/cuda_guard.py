"""Process-wide CUDA graph capture and default-generator RNG synchronization helpers.

PyTorch 2.9.1 has two CUDA graph bugs that interact in dual-modality (voice + video) mode:

1. `CUDAGeneratorState::register_graph()` lazily allocates `seed_extragraph_` and
   `offset_extragraph_` on the process-global default CUDA generator using the caller
   thread's `InferenceMode` state (pytorch/pytorch#166792, fixed in PR #172706).
   If a voice graph is captured first under `torch.inference_mode()`, later video graph
   captures under `torch.no_grad()` fail with:
   `Inplace update to inference tensor outside InferenceMode is not allowed.`
2. `CUDAGeneratorState::capture_prologue()` sets `capturing_ = True` globally on the
   default CUDA generator during capture (and leaves it stuck `True` on failure,
   pytorch/pytorch#171263). Concurrent default-generator RNG calls on another thread
   fail with `Offset increment outside graph capture encountered unexpectedly.`

This module stays stdlib-only so `voice/` and `video/` remain isolated from each other.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Generator
from typing import Any


class _CudaGraphCaptureRWLock:
    """Writer-preferring, reader-reentrant, writer-reentrant RW lock."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._reader_counts: dict[int, int] = {}
        self._writers_waiting = 0
        self._writer_tid: int | None = None
        self._writer_depth = 0

    @contextlib.contextmanager
    def read_lock(self) -> Generator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                yield_reentrant = True
            elif self._reader_counts.get(tid, 0) > 0:
                self._reader_counts[tid] += 1
                yield_reentrant = False
            else:
                while self._writer_tid is not None or self._writers_waiting > 0:
                    self._cond.wait()
                self._reader_counts[tid] = 1
                yield_reentrant = False

        if yield_reentrant:
            yield
            return

        try:
            yield
        finally:
            with self._cond:
                remaining = self._reader_counts[tid] - 1
                if remaining <= 0:
                    del self._reader_counts[tid]
                    if not self._reader_counts:
                        self._cond.notify_all()
                else:
                    self._reader_counts[tid] = remaining

    @contextlib.contextmanager
    def write_lock(self) -> Generator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth += 1
                reentrant = True
            elif tid in self._reader_counts:
                raise RuntimeError(
                    "Cannot upgrade CUDA RNG read lock to graph capture write lock "
                    "on the same thread."
                )
            else:
                reentrant = False
                self._writers_waiting += 1
                acquired = False
                try:
                    while self._writer_tid is not None or self._reader_counts:
                        self._cond.wait()
                    self._writer_tid = tid
                    self._writer_depth = 1
                    acquired = True
                finally:
                    self._writers_waiting -= 1
                    if not acquired and self._writers_waiting == 0 and self._writer_tid is None:
                        self._cond.notify_all()

        try:
            yield
        finally:
            with self._cond:
                self._writer_depth -= 1
                if not reentrant and self._writer_depth == 0:
                    self._writer_tid = None
                    self._cond.notify_all()


_CUDA_GRAPH_LOCK = _CudaGraphCaptureRWLock()


@contextlib.contextmanager
def cuda_graph_capture_guard() -> Generator[None]:
    """Serialize CUDA graph capture against all other captures and default-generator RNG ops."""
    with _CUDA_GRAPH_LOCK.write_lock():
        yield


@contextlib.contextmanager
def cuda_rng_guard() -> Generator[None]:
    """Allow concurrent default-generator RNG ops while blocking during active graph capture."""
    with _CUDA_GRAPH_LOCK.read_lock():
        yield


@contextlib.contextmanager
def no_inference_mode(torch_mod: Any) -> Generator[None]:
    """Disable `InferenceMode` while keeping autograd disabled via `no_grad()`.

    `torch.inference_mode(False)` MUST be entered BEFORE `torch.no_grad()` because
    `c10::InferenceMode(false)` sets `grad_mode = true`.
    """
    with contextlib.ExitStack() as stack:
        inf_mode = getattr(torch_mod, "inference_mode", None)
        if callable(inf_mode):
            try:
                cm = inf_mode(False)
            except TypeError:
                cm = None
            if cm is not None:
                stack.enter_context(cm)
        no_grad = getattr(torch_mod, "no_grad", None)
        if callable(no_grad):
            stack.enter_context(no_grad())
        yield
