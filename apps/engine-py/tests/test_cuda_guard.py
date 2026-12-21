"""Unit and regression tests for PyTorch 2.9.1 CUDA graph capture & RNG synchronization."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import types
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any

import pytest
from metamorph_engine.cuda_guard import (
    _CudaGraphCaptureRWLock,
    cuda_graph_capture_guard,
    cuda_rng_guard,
    no_inference_mode,
)
from metamorph_engine.video import accel as video_accel
from metamorph_engine.voice import accel as voice_accel


def test_rw_lock_allows_concurrent_readers() -> None:
    lock = _CudaGraphCaptureRWLock()
    barrier = threading.Barrier(2, timeout=2.0)
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            with lock.read_lock():
                barrier.wait()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_reader)
    t2 = threading.Thread(target=_reader)
    t1.start()
    t2.start()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert not errors


def test_rw_lock_writer_waits_for_readers_and_blocks_new_readers() -> None:
    lock = _CudaGraphCaptureRWLock()
    reader_entered = threading.Event()
    release_reader = threading.Event()
    writer_entered = threading.Event()
    release_writer = threading.Event()
    reader2_entered = threading.Event()
    events: list[str] = []
    events_lock = threading.Lock()

    def _record(label: str) -> None:
        with events_lock:
            events.append(label)

    def _reader1() -> None:
        with lock.read_lock():
            _record("r1_enter")
            reader_entered.set()
            assert release_reader.wait(timeout=2.0)
            _record("r1_exit")

    def _writer() -> None:
        assert reader_entered.wait(timeout=2.0)
        with lock.write_lock():
            _record("w_enter")
            writer_entered.set()
            assert release_writer.wait(timeout=2.0)
            _record("w_exit")

    def _reader2() -> None:
        assert writer_entered.wait(timeout=2.0)
        with lock.read_lock():
            _record("r2_enter")
            reader2_entered.set()

    t_r1 = threading.Thread(target=_reader1)
    t_w = threading.Thread(target=_writer)
    t_r1.start()
    t_w.start()

    assert reader_entered.wait(timeout=2.0)
    time.sleep(0.05)
    assert not writer_entered.is_set()

    release_reader.set()
    assert writer_entered.wait(timeout=2.0)

    t_r2 = threading.Thread(target=_reader2)
    t_r2.start()
    time.sleep(0.05)
    assert not reader2_entered.is_set()

    release_writer.set()
    assert reader2_entered.wait(timeout=2.0)

    t_r1.join(timeout=2.0)
    t_w.join(timeout=2.0)
    t_r2.join(timeout=2.0)
    assert events.index("r1_exit") < events.index("w_enter")
    assert events.index("w_exit") < events.index("r2_enter")


def test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer() -> None:
    lock = _CudaGraphCaptureRWLock()
    reader_holding = threading.Event()
    proceed_reenter = threading.Event()
    writer_entered = threading.Event()
    order: list[str] = []

    def _reader() -> None:
        with lock.read_lock():
            reader_holding.set()
            assert proceed_reenter.wait(timeout=2.0)
            with lock.read_lock():
                order.append("r_reentered")
            order.append("r_exit")

    def _writer() -> None:
        assert reader_holding.wait(timeout=2.0)
        with lock.write_lock():
            order.append("w_enter")
            writer_entered.set()

    t_r = threading.Thread(target=_reader)
    t_w = threading.Thread(target=_writer)
    t_r.start()
    t_w.start()

    assert reader_holding.wait(timeout=2.0)
    time.sleep(0.05)
    assert not writer_entered.is_set()
    proceed_reenter.set()
    assert writer_entered.wait(timeout=2.0)
    t_r.join(timeout=2.0)
    t_w.join(timeout=2.0)
    assert order == ["r_reentered", "r_exit", "w_enter"]


def test_rw_lock_writer_reentrancy_and_no_upgrade() -> None:
    lock = _CudaGraphCaptureRWLock()
    with lock.write_lock(), lock.write_lock(), lock.read_lock():
        pass

    with lock.read_lock(), pytest.raises(RuntimeError, match="Cannot upgrade"), lock.write_lock():
        pass

    # Module-level singletons remain clean after failure.
    with cuda_rng_guard():
        pass
    with cuda_graph_capture_guard():
        pass


def test_no_inference_mode_enters_inference_false_before_no_grad() -> None:
    tls = threading.local()
    entry_order: list[tuple[str, bool]] = []

    def _get(name: str, default: bool) -> bool:
        return bool(getattr(tls, name, default))

    @contextlib.contextmanager
    def _inference_mode(enabled: bool = True) -> Generator[None]:
        prev_inf = _get("inference_mode", False)
        prev_grad = _get("grad_mode", True)
        entry_order.append(("inference_mode", enabled))
        tls.inference_mode = enabled
        # Match PyTorch c10::InferenceMode: setting InferenceMode also toggles GradMode.
        tls.grad_mode = not enabled
        try:
            yield
        finally:
            tls.inference_mode = prev_inf
            tls.grad_mode = prev_grad

    @contextlib.contextmanager
    def _no_grad() -> Generator[None]:
        prev_grad = _get("grad_mode", True)
        entry_order.append(("no_grad", True))
        tls.grad_mode = False
        try:
            yield
        finally:
            tls.grad_mode = prev_grad

    fake_torch = SimpleNamespace(inference_mode=_inference_mode, no_grad=_no_grad)

    with _inference_mode(True):
        assert _get("inference_mode", False) is True
        assert _get("grad_mode", True) is False
        with no_inference_mode(fake_torch):
            assert _get("inference_mode", False) is False
            assert _get("grad_mode", True) is False
        assert _get("inference_mode", False) is True
        assert _get("grad_mode", True) is False

    assert _get("inference_mode", False) is False
    assert _get("grad_mode", True) is True
    assert entry_order == [
        ("inference_mode", True),
        ("inference_mode", False),
        ("no_grad", True),
    ]

    # Minimal zero-arg inference_mode stub falls back gracefully and still enters no_grad.
    no_grad_entered = False

    @contextlib.contextmanager
    def _zero_arg_inf() -> Generator[None]:
        yield

    @contextlib.contextmanager
    def _track_no_grad() -> Generator[None]:
        nonlocal no_grad_entered
        no_grad_entered = True
        yield

    minimal_torch = SimpleNamespace(inference_mode=_zero_arg_inf, no_grad=_track_no_grad)
    with no_inference_mode(minimal_torch):
        assert no_grad_entered is True


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], torch_sim: _PyTorch291Sim, is_inference: bool):
        self.shape = shape
        self._torch = torch_sim
        self.is_inference = is_inference
        self.dtype = torch_sim.float32
        self.device = SimpleNamespace(type="cuda")

    def size(self, dim: int) -> int:
        return self.shape[dim]

    def copy_(self, _src: Any) -> _FakeTensor:
        return self

    def fill_(self, _val: float) -> _FakeTensor:
        return self

    def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
        return self

    def clone(self) -> _FakeTensor:
        return self._torch.empty_like(self)

    def squeeze(self) -> _FakeTensor:
        return self

    def normal_(self) -> _FakeTensor:
        self._torch._check_rng_op()
        return self

    def uniform_(self, _a: float, _b: float) -> _FakeTensor:
        self._torch._check_rng_op()
        return self

    def __getitem__(self, _idx: Any) -> _FakeTensor:
        return self

    def __mul__(self, _other: Any) -> _FakeTensor:
        return self

    def __add__(self, _other: Any) -> _FakeTensor:
        return self


class _PyTorch291Sim:
    """Models PyTorch 2.9.1 CUDAGeneratorState bugs (#166792 and #171263)."""

    def __init__(self) -> None:
        self.float32 = "float32"
        self.bfloat16 = "bfloat16"
        self.long = "long"
        self._tls = threading.local()
        self._gen_lock = threading.Lock()
        self.seed_extragraph_is_inference: bool | None = None
        self.capturing = False
        self.capture_records: list[dict[str, Any]] = []
        self.static_buffer_is_inference: list[bool] = []
        self.on_capture_begin: Callable[[], None] | None = None
        self.cuda = self._make_cuda_ns()

    def _tls_inference_mode(self) -> bool:
        return bool(getattr(self._tls, "inference_mode", False))

    def _tls_grad_mode(self) -> bool:
        return bool(getattr(self._tls, "grad_mode", True))

    def _tls_stream_capturing(self) -> bool:
        return bool(getattr(self._tls, "stream_capturing", False))

    def _check_rng_op(self) -> None:
        with self._gen_lock:
            if self.capturing and not self._tls_stream_capturing():
                raise RuntimeError(
                    "Offset increment outside graph capture encountered unexpectedly."
                )
            if self._tls_stream_capturing():
                active = getattr(self._tls, "active_graph", None)
                if active is not None:
                    active.uses_rng = True

    @contextlib.contextmanager
    def inference_mode(self, enabled: bool = True) -> Generator[None]:
        prev_inf = self._tls_inference_mode()
        prev_grad = self._tls_grad_mode()
        self._tls.inference_mode = enabled
        self._tls.grad_mode = not enabled
        try:
            yield
        finally:
            self._tls.inference_mode = prev_inf
            self._tls.grad_mode = prev_grad

    @contextlib.contextmanager
    def no_grad(self) -> Generator[None]:
        prev_grad = self._tls_grad_mode()
        self._tls.grad_mode = False
        try:
            yield
        finally:
            self._tls.grad_mode = prev_grad

    @contextlib.contextmanager
    def autocast(self, **_kwargs: Any) -> Generator[None]:
        yield

    def empty_like(self, tensor: _FakeTensor) -> _FakeTensor:
        is_inf = self._tls_inference_mode()
        self.static_buffer_is_inference.append(is_inf)
        return _FakeTensor(tensor.shape, self, is_inference=is_inf)

    def empty(self, shape: tuple[int, ...], **_kwargs: Any) -> _FakeTensor:
        is_inf = self._tls_inference_mode()
        self.static_buffer_is_inference.append(is_inf)
        return _FakeTensor(shape, self, is_inference=is_inf)

    def linspace(self, _start: float, _end: float, steps: int, **_kwargs: Any) -> _FakeTensor:
        is_inf = self._tls_inference_mode()
        self.static_buffer_is_inference.append(is_inf)
        return _FakeTensor((steps,), self, is_inference=is_inf)

    def randn(self, shape: list[int] | tuple[int, ...], **_kwargs: Any) -> _FakeTensor:
        self._check_rng_op()
        return _FakeTensor(tuple(shape), self, is_inference=self._tls_inference_mode())

    def _make_cuda_ns(self) -> Any:
        sim = self

        class _Stream:
            def __init__(self, device: Any = None) -> None:
                self.device = device

            def wait_stream(self, _other: Any) -> None:
                pass

        class _CUDAGraph:
            def __init__(self) -> None:
                self.uses_rng = False

            def replay(self) -> None:
                if self.uses_rng:
                    sim._check_rng_op()

        @contextlib.contextmanager
        def _graph(
            graph_obj: _CUDAGraph,
            pool: Any = None,
            stream: Any = None,
            capture_error_mode: str = "global",
        ) -> Generator[None]:
            del pool, stream
            with sim._gen_lock:
                if sim.seed_extragraph_is_inference is None:
                    sim.seed_extragraph_is_inference = sim._tls_inference_mode()
                sim.capturing = True
                sim.capture_records.append(
                    {
                        "capture_error_mode": capture_error_mode,
                        "inference_mode": sim._tls_inference_mode(),
                        "grad_mode": sim._tls_grad_mode(),
                    }
                )
                if sim.seed_extragraph_is_inference and not sim._tls_inference_mode():
                    # Matches PyTorch 2.9.1: capture_prologue leaves capturing_ = True on throw.
                    raise RuntimeError(
                        "Inplace update to inference tensor outside InferenceMode is not allowed."
                    )
            sim._tls.stream_capturing = True
            sim._tls.active_graph = graph_obj
            succeeded = False
            try:
                if sim.on_capture_begin is not None:
                    sim.on_capture_begin()
                yield
                succeeded = True
            finally:
                sim._tls.active_graph = None
                sim._tls.stream_capturing = False
                if succeeded:
                    with sim._gen_lock:
                        sim.capturing = False

        @contextlib.contextmanager
        def _stream(_s: Any) -> Generator[None]:
            yield

        return SimpleNamespace(
            CUDAGraph=_CUDAGraph,
            Stream=_Stream,
            graph=_graph,
            stream=_stream,
            current_stream=lambda _dev=None: _Stream(),
            synchronize=lambda _dev=None: None,
            graph_pool_handle=lambda: object(),
        )


def _install_fake_xvideo_modules(
    monkeypatch: pytest.MonkeyPatch,
    sim: _PyTorch291Sim,
) -> tuple[type[Any], type[Any]]:
    xvideo_mod: Any = types.ModuleType("xvideo")
    serving_mod: Any = types.ModuleType("xvideo.serving")
    graph_runner_mod: Any = types.ModuleType("xvideo.serving.graph_runner")
    models_mod: Any = types.ModuleType("xvideo.models")
    vae_pkg_mod: Any = types.ModuleType("xvideo.models.vae")
    vae_mod: Any = types.ModuleType("xvideo.models.vae.vae")

    class _StreamingGraphRunner:
        def __init__(self, device: Any) -> None:
            self.device = device
            self.dtype = sim.bfloat16
            self.num_layers = 0
            self.prev1_off = 0
            self.chunk_tokens = 1
            self.in_noise = _FakeTensor((1, 4, 1, 2, 2), sim, is_inference=False)
            self.in_latent = _FakeTensor((1, 4, 1, 2, 2), sim, is_inference=False)
            self.in_timestep = _FakeTensor((1,), sim, is_inference=False)
            self.in_prompt = _FakeTensor((1, 1, 4), sim, is_inference=False)
            self.in_ref_latent = _FakeTensor((1, 4, 1, 2, 2), sim, is_inference=False)
            self.in_store_latent = _FakeTensor((1, 4, 1, 2, 2), sim, is_inference=False)
            self.in_store_timestep = _FakeTensor((1,), sim, is_inference=False)
            self.in_current_ids = _FakeTensor((1, 1), sim, is_inference=False)
            self._pool_assembler = None
            self._stage_writer = None
            self.transformer = _CallableNS(
                cache_context=lambda _name: contextlib.nullcontext(),
            )
            self.full_graph: Any = None
            self.out_latents: Any = None
            self.ready = False

        @contextlib.contextmanager
        def autocast_ctx(self) -> Generator[None]:
            yield

        def bind_session(self, _token: int, _prompt_embeds: Any) -> None:
            pass

        def seed_from_cache(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def capture(self, *, timesteps: Any, sigmas: Any) -> None:
            del timesteps, sigmas
            raise AssertionError("original capture should be patched")

    class _CallableNS(SimpleNamespace):
        def __call__(self, **_kwargs: Any) -> tuple[_FakeTensor]:
            return (_FakeTensor((1, 4, 1, 2, 2), sim, is_inference=sim._tls_inference_mode()),)

    class _DiagonalGaussianDistribution:
        def __init__(self, shape: tuple[int, ...] = (1, 4, 1, 2, 2)) -> None:
            self.shape = shape

        def sample(self, generator: Any = None) -> _FakeTensor:
            if generator is None:
                return sim.randn(self.shape)
            return _FakeTensor(self.shape, sim, is_inference=sim._tls_inference_mode())

    graph_runner_mod.StreamingGraphRunner = _StreamingGraphRunner
    vae_mod.DiagonalGaussianDistribution = _DiagonalGaussianDistribution
    monkeypatch.setitem(sys.modules, "xvideo", xvideo_mod)
    monkeypatch.setitem(sys.modules, "xvideo.serving", serving_mod)
    monkeypatch.setitem(sys.modules, "xvideo.serving.graph_runner", graph_runner_mod)
    monkeypatch.setitem(sys.modules, "xvideo.models", models_mod)
    monkeypatch.setitem(sys.modules, "xvideo.models.vae", vae_pkg_mod)
    monkeypatch.setitem(sys.modules, "xvideo.models.vae.vae", vae_mod)

    video_accel._patch_graph_runner(sim)
    video_accel._patch_vae_rng_guard(sim)
    return _StreamingGraphRunner, _DiagonalGaussianDistribution


def _make_voice_caches(
    sim: _PyTorch291Sim,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[voice_accel.XlsrGraphCache, voice_accel.CfmGraphCache, voice_accel.HiftGraphCache]:
    cuda_device = SimpleNamespace(type="cuda")
    monkeypatch.setattr(
        voice_accel,
        "solve_euler_fast",
        lambda *_args, **_kwargs: _FakeTensor((1, 80, 10), sim, is_inference=False),
    )

    class _PatchedVocoder:
        _metamorph_patched_hift = True

        def __call__(self, mel: _FakeTensor) -> _FakeTensor:
            with cuda_rng_guard():
                sim._check_rng_op()
            return _FakeTensor((1, mel.shape[-1] * 2), sim, is_inference=False)

    fake_cfm = SimpleNamespace(
        _metamorph_patched_cfm=True,
        in_channels=80,
        solve_euler=lambda *_a, **_kw: None,
        estimator=SimpleNamespace(is_causal=False, final_layer_type="mlp"),
    )
    fake_model = SimpleNamespace(cfm=fake_cfm)

    xlsr_cache = voice_accel.XlsrGraphCache(
        sim,
        cuda_device,
        lambda wav: wav.clone(),
        enabled=True,
    )
    cfm_cache = voice_accel.CfmGraphCache(
        sim,
        SimpleNamespace(),
        cuda_device,
        "float16",
        fake_model,
        enabled=True,
    )
    hift_cache = voice_accel.HiftGraphCache(
        sim,
        cuda_device,
        _PatchedVocoder(),
        enabled=True,
    )
    return xlsr_cache, cfm_cache, hift_cache


def test_pytorch_291_voice_then_video_capture_and_vae_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim = _PyTorch291Sim()
    runner_cls, dist_cls = _install_fake_xvideo_modules(monkeypatch, sim)
    xlsr_cache, cfm_cache, hift_cache = _make_voice_caches(sim, monkeypatch)

    wav = _FakeTensor((1, 16000), sim, is_inference=False)
    cat_cond = _FakeTensor((1, 10, 80), sim, is_inference=False)
    mel2 = _FakeTensor((1, 80, 4), sim, is_inference=False)
    style2 = _FakeTensor((1, 192), sim, is_inference=False)
    mel_fp32 = _FakeTensor((1, 80, 12), sim, is_inference=False)

    # Even if a caller runs voice under inference_mode(True), capture clears InferenceMode
    # while keeping grad_mode=False and allocates static graph inputs outside InferenceMode.
    with sim.inference_mode(True):
        xlsr_cache.run(wav)
        cfm_cache.run(cat_cond, mel2, style2, diffusion_steps=2, cfg_rate=0.7)
        hift_cache.run(mel_fp32)

    assert sim.seed_extragraph_is_inference is False
    assert len(sim.capture_records) == 3
    for rec in sim.capture_records:
        assert rec["inference_mode"] is False
        assert rec["grad_mode"] is False
        assert rec["capture_error_mode"] == "thread_local"
    static_buffers = [
        item
        for cache in (xlsr_cache, cfm_cache, hift_cache)
        for entry in cache._entries.values()
        for item in entry
        if isinstance(item, _FakeTensor)
    ]
    assert static_buffers
    assert not any(buf.is_inference for buf in static_buffers)

    # Now JoyAI captures under no_grad() and samples VAE latents using default generator.
    runner = runner_cls(SimpleNamespace(type="cuda"))
    with sim.no_grad():
        runner.capture(timesteps=[1.0], sigmas=[1.0, 0.0])
    assert runner.ready is True

    sample = dist_cls().sample()
    assert sample.shape == (1, 4, 1, 2, 2)


def test_pytorch_291_concurrent_capture_and_rng_across_modalities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim = _PyTorch291Sim()
    runner_cls, dist_cls = _install_fake_xvideo_modules(monkeypatch, sim)
    xlsr_cache, cfm_cache, hift_cache = _make_voice_caches(sim, monkeypatch)

    cat_cond = _FakeTensor((1, 10, 80), sim, is_inference=False)
    mel2 = _FakeTensor((1, 80, 4), sim, is_inference=False)
    style2 = _FakeTensor((1, 192), sim, is_inference=False)
    mel_fp32 = _FakeTensor((1, 80, 12), sim, is_inference=False)

    # Warm caches so Direction B exercises replay paths (in_noise.normal_ and RNG graph.replay).
    cfm_cache.run(cat_cond, mel2, style2, diffusion_steps=2, cfg_rate=0.7)
    hift_cache.run(mel_fp32)
    assert hift_cache._entries
    hift_graph = next(iter(hift_cache._entries.values()))[0]
    assert hift_graph.uses_rng is True

    sim.on_capture_begin = lambda: time.sleep(0.02)

    # Direction A: voice graph capture vs concurrent JoyAI VAE default-generator sample().
    errors_a: list[BaseException] = []
    done_a = threading.Event()
    vae_calls = 0

    def _capture_voice() -> None:
        try:
            xlsr_cache.run(_FakeTensor((1, 24000), sim, is_inference=False))
        except BaseException as exc:
            errors_a.append(exc)
        finally:
            done_a.set()

    def _sample_vae() -> None:
        nonlocal vae_calls
        dist = dist_cls()
        try:
            while not done_a.is_set():
                dist.sample()
                vae_calls += 1
        except BaseException as exc:
            errors_a.append(exc)

    t_va = threading.Thread(target=_sample_vae)
    t_va.start()
    t_cap_a = threading.Thread(target=_capture_voice)
    t_cap_a.start()
    t_cap_a.join(timeout=3.0)
    t_va.join(timeout=3.0)
    assert not errors_a
    assert vae_calls > 0

    # Direction B: JoyAI graph capture vs concurrent voice CFM normal_() + HiFT RNG replay().
    errors_b: list[BaseException] = []
    done_b = threading.Event()
    voice_replays = 0

    def _capture_video() -> None:
        try:
            runner = runner_cls(SimpleNamespace(type="cuda"))
            with sim.no_grad():
                runner.capture(timesteps=[1.0], sigmas=[1.0, 0.0])
            assert runner.ready is True
        except BaseException as exc:
            errors_b.append(exc)
        finally:
            done_b.set()

    def _replay_voice() -> None:
        nonlocal voice_replays
        try:
            while not done_b.is_set():
                cfm_cache.run(cat_cond, mel2, style2, diffusion_steps=2, cfg_rate=0.7)
                hift_cache.run(mel_fp32)
                voice_replays += 1
        except BaseException as exc:
            errors_b.append(exc)

    t_vb = threading.Thread(target=_replay_voice)
    t_vb.start()
    t_cap_b = threading.Thread(target=_capture_video)
    t_cap_b.start()
    t_cap_b.join(timeout=3.0)
    t_vb.join(timeout=3.0)
    assert not errors_b
    assert voice_replays > 0
