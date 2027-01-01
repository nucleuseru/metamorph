"""Compile cache configuration/seeding and HuggingFace model download."""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("metamorph_engine.video.cache")

_CACHE_MODE_MARKER = ".metamorph_compile_mode"
_CACHE_MANIFEST_FILE = ".metamorph_cache_manifest.json"
_CACHE_MANIFEST_SCHEMA = 1
_VALID_COMPILE_MODES = frozenset(
    {"none", "default", "reduce-overhead", "max-autotune-no-cudagraphs"}
)


def _runtime_cache_fingerprint() -> dict[str, str | int | None]:
    """Return the active PyTorch/CUDA version fingerprint for compile-cache validation."""
    torch_version: str | None = None
    cuda_version: str | None = None
    try:
        torch = importlib.import_module("torch")
        torch_version = getattr(torch, "__version__", None)
        version_mod = getattr(torch, "version", None)
        cuda_version = getattr(version_mod, "cuda", None) if version_mod is not None else None
    except Exception:
        pass
    return {
        "schema": _CACHE_MANIFEST_SCHEMA,
        "torch": torch_version,
        "cuda": cuda_version,
    }


def _purge_compile_cache(cache_dir: Path) -> None:
    """Clear extracted compile artifacts while keeping cache directories ready for fresh builds."""
    for subdir in ("torchinductor", "triton", "nv_compute"):
        target = cache_dir / subdir
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True, exist_ok=True)
    for marker in (_CACHE_MODE_MARKER, _CACHE_MANIFEST_FILE):
        with contextlib.suppress(OSError):
            (cache_dir / marker).unlink(missing_ok=True)


def _validate_cache_manifest(cache_dir: Path) -> bool:
    """Verify `.metamorph_cache_manifest.json` matches the active torch/CUDA stack if present.

    Returns False and purges stale artifacts when the manifest exists but mismatches or is corrupt.
    """
    manifest_path = cache_dir / _CACHE_MANIFEST_FILE
    if not manifest_path.is_file():
        return True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Corrupt compile cache manifest at %s (%s); purging cache",
            manifest_path,
            exc,
        )
        _purge_compile_cache(cache_dir)
        return False

    if not isinstance(manifest, dict):
        logger.warning(
            "Invalid compile cache manifest structure at %s; purging cache",
            manifest_path,
        )
        _purge_compile_cache(cache_dir)
        return False

    expected = _runtime_cache_fingerprint()
    if manifest.get("schema") != expected["schema"]:
        logger.warning(
            "Compile cache schema mismatch (cached=%r, expected=%r); purging cache",
            manifest.get("schema"),
            expected["schema"],
        )
        _purge_compile_cache(cache_dir)
        return False

    for field in ("torch", "cuda"):
        expected_val = expected[field]
        cached_val = manifest.get(field)
        if expected_val is not None and cached_val is not None and cached_val != expected_val:
            logger.warning(
                "Compile cache %s mismatch (cached=%s, runtime=%s); purging cache",
                field,
                cached_val,
                expected_val,
            )
            _purge_compile_cache(cache_dir)
            return False

    return True


def _dir_has_files(path: Path) -> bool:
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:
        return False


def _read_compile_mode_marker(path: Path) -> str | None:
    try:
        val = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return val if val in _VALID_COMPILE_MODES else None


def _resolve_video_compile_mode(
    *,
    cache_dir: Path | None = None,
    build_for_upload: bool = False,
) -> str:
    """Resolve effective `torch.compile` mode for xVAE.

    Reuses `max-autotune-no-cudagraphs` (or the marker mode) when a pre-warmed Inductor
    cache exists on disk, or uses `max-autotune-no-cudagraphs` when `build_for_upload=True`
    on a cache miss; otherwise uses fast `default`.
    """
    root = cache_dir or Path(os.environ.get("JOYOMNI_CACHE_ROOT", "/tmp/metamorph-cache"))
    inductor_dir = root / "torchinductor"
    if _dir_has_files(inductor_dir):
        return _read_compile_mode_marker(root / _CACHE_MODE_MARKER) or "max-autotune-no-cudagraphs"
    if build_for_upload:
        return "max-autotune-no-cudagraphs"

    return "default"


def _configure_compile_cache_env(cache_dir: Path) -> Path:
    """Create local compile cache directories and configure Inductor/Triton/CUDA env vars."""
    inductor_dir = cache_dir / "torchinductor"
    triton_dir = cache_dir / "triton"
    nv_dir = cache_dir / "nv_compute"
    for d in (inductor_dir, triton_dir, nv_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["JOYOMNI_CACHE_ROOT"] = str(cache_dir)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
    os.environ["CUDA_CACHE_PATH"] = str(nv_dir)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    return inductor_dir


def _configure_and_seed_compile_cache(cache_dir: Path, cache_url: str | None) -> bool:
    """Configure local compile cache dirs and stream-extract an S3 archive when provided."""
    inductor_dir = _configure_compile_cache_env(cache_dir)
    if _dir_has_files(inductor_dir) and _validate_cache_manifest(cache_dir):
        return True

    if cache_url:
        proc: subprocess.Popen[bytes] | None = None
        err_thread: threading.Thread | None = None
        stderr_chunks: list[bytes] = []
        try:
            t0 = time.monotonic()
            proc = subprocess.Popen(
                ["tar", "--zstd", "-xf", "-", "-C", str(cache_dir)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None

            def _drain_stderr(pipe: Any) -> None:
                remaining = 65536
                with contextlib.suppress(OSError, ValueError):
                    while True:
                        buf = pipe.read(4096)
                        if not buf:
                            break
                        if remaining > 0:
                            take = buf[:remaining]
                            stderr_chunks.append(take)
                            remaining -= len(take)

            if proc.stderr is not None:
                err_thread = threading.Thread(
                    target=_drain_stderr,
                    args=(proc.stderr,),
                    daemon=True,
                    name="tar-stderr-drain",
                )
                err_thread.start()

            with (
                httpx.Client(timeout=120.0, follow_redirects=True) as client,
                client.stream("GET", cache_url) as resp,
            ):
                resp.raise_for_status()
                for chunk in resp.iter_bytes():
                    proc.stdin.write(chunk)
            proc.stdin.close()
            rc = proc.wait()
            if err_thread is not None:
                err_thread.join(timeout=2.0)
            stderr_bytes = b"".join(stderr_chunks)
            if rc != 0:
                raise subprocess.CalledProcessError(rc, proc.args, stderr=stderr_bytes)
            logger.info(
                "Streamed and extracted S3 compile cache into %s in %.1fs",
                cache_dir,
                time.monotonic() - t0,
            )
            return _validate_cache_manifest(cache_dir) and _dir_has_files(inductor_dir)
        except Exception as exc:
            logger.warning("Failed seeding compile cache from S3: %s", exc)
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=5)
            if err_thread is not None and err_thread.is_alive():
                err_thread.join(timeout=1.0)
        finally:
            if proc is not None:
                if proc.stdin is not None and not proc.stdin.closed:
                    with contextlib.suppress(OSError):
                        proc.stdin.close()
                if proc.stderr is not None and not proc.stderr.closed:
                    with contextlib.suppress(OSError):
                        proc.stderr.close()

    return _dir_has_files(inductor_dir)


def _pack_and_upload_compile_cache(cache_dir: Path, upload_url: str, compile_mode: str) -> bool:
    """Pack `cache_dir` into `.tar.zst` and PUT to a presigned S3 upload URL."""
    tmp_path: Path | None = None
    try:
        t0 = time.monotonic()
        (cache_dir / _CACHE_MODE_MARKER).write_text(f"{compile_mode}\n", encoding="utf-8")
        manifest = {**_runtime_cache_fingerprint(), "compile_mode": compile_mode}
        (cache_dir / _CACHE_MANIFEST_FILE).write_text(
            json.dumps(manifest, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        fd, raw_tmp = tempfile.mkstemp(prefix="metamorph-cache-", suffix=".tar.zst")
        os.close(fd)
        tmp_path = Path(raw_tmp)
        subprocess.run(
            ["tar", "--zstd", "-cf", str(tmp_path), "-C", str(cache_dir), "."],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        size_mb = tmp_path.stat().st_size / (1024.0 * 1024.0)
        with tmp_path.open("rb") as fh, httpx.Client(timeout=300.0) as client:
            resp = client.put(
                upload_url,
                content=fh,
                headers={"Content-Type": "application/zstd"},
            )
            resp.raise_for_status()
        logger.info(
            "Uploaded %.1f MiB compile cache (%s) to S3 in %.1fs",
            size_mb,
            compile_mode,
            time.monotonic() - t0,
        )
        return True
    except Exception as exc:
        logger.warning("Failed uploading compile cache to S3: %s", exc)
        return False
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _snapshot_download_compat(
    hf_hub: Any,
    *,
    repo_id: str,
    local_dir: str,
    allow_patterns: list[str] | None = None,
) -> Any:
    """Call `hf_hub.snapshot_download` with `allow_patterns` when supported by the callable."""
    if allow_patterns is not None:
        try:
            return hf_hub.snapshot_download(
                repo_id=repo_id, local_dir=local_dir, allow_patterns=allow_patterns
            )
        except TypeError:
            pass
    return hf_hub.snapshot_download(repo_id=repo_id, local_dir=local_dir)


def _ensure_video_models_downloaded(
    model_dir: Path,
    *,
    dit_ckpt: str | None = None,
    vae_ckpt: str | None = None,
    text_encoder_ckpt: str | None = None,
) -> tuple[str, str, str]:
    """Ensure JoyAI-Video-Edit & MiMo-VL weights exist under `model_dir`, downloading if needed."""
    joy_dir = model_dir / "JoyAI-Video-Edit"
    mimo_dir = model_dir / "MiMo-VL-7B-RL-2508"

    resolved_dit = dit_ckpt or str(joy_dir / "dit" / "joyai_video_edit_dit_1101_face++.pth")
    resolved_vae = vae_ckpt or str(joy_dir / "vae")
    resolved_text = text_encoder_ckpt or str(mimo_dir)

    explicit_missing: list[str] = []
    if dit_ckpt and not Path(dit_ckpt).is_file():
        explicit_missing.append(f"DiT checkpoint ({dit_ckpt})")
    if vae_ckpt and not Path(vae_ckpt).exists():
        explicit_missing.append(f"VAE checkpoint ({vae_ckpt})")
    if text_encoder_ckpt and not Path(text_encoder_ckpt).exists():
        explicit_missing.append(f"MiMo-VL text encoder ({text_encoder_ckpt})")
    if explicit_missing:
        raise FileNotFoundError(
            "Missing required JoyAI video checkpoints: " + ", ".join(explicit_missing)
        )

    need_joy = (not dit_ckpt and not Path(resolved_dit).is_file()) or (
        not vae_ckpt and not _dir_has_files(Path(resolved_vae))
    )
    need_mimo = not text_encoder_ckpt and not _dir_has_files(Path(resolved_text))

    if need_joy or need_mimo:
        hf_hub = importlib.import_module("huggingface_hub")
        jobs: list[Callable[[], Any]] = []
        if need_joy:

            def _dl_joy() -> Any:
                logger.info("Downloading jdopensource/JoyAI-Video-Edit to %s", joy_dir)
                joy_dir.mkdir(parents=True, exist_ok=True)
                return _snapshot_download_compat(
                    hf_hub,
                    repo_id="jdopensource/JoyAI-Video-Edit",
                    local_dir=str(joy_dir),
                    allow_patterns=[
                        "dit/joyai_video_edit_dit_1101_face++.pth",
                        "vae/*",
                    ],
                )

            jobs.append(_dl_joy)

        if need_mimo:

            def _dl_mimo() -> Any:
                logger.info("Downloading XiaomiMiMo/MiMo-VL-7B-RL-2508 to %s", mimo_dir)
                mimo_dir.mkdir(parents=True, exist_ok=True)
                return _snapshot_download_compat(
                    hf_hub,
                    repo_id="XiaomiMiMo/MiMo-VL-7B-RL-2508",
                    local_dir=str(mimo_dir),
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*"],
                )

            jobs.append(_dl_mimo)

        if len(jobs) == 1:
            jobs[0]()
        else:
            with ThreadPoolExecutor(
                max_workers=len(jobs), thread_name_prefix="hf-download"
            ) as pool:
                futs = [pool.submit(fn) for fn in jobs]
                for fut in futs:
                    fut.result()

    os.environ["JOYOMNI_DIT_CKPT"] = resolved_dit
    os.environ["JOYOMNI_VAE_CKPT"] = resolved_vae
    os.environ["JOYOMNI_TEXT_ENCODER_CKPT"] = resolved_text
    return resolved_dit, resolved_vae, resolved_text
