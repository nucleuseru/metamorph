"""Tests for voice engine download script and Dockerfile."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

VOICE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = VOICE_DIR / "scripts"
ALL_SHELL_SCRIPTS = [
    SCRIPTS_DIR / "download_models.sh",
]


def test_voice_shell_scripts_are_executable_and_valid_bash() -> None:
    for script in ALL_SHELL_SCRIPTS:
        assert script.is_file(), f"Missing script: {script}"
        assert os.access(script, os.X_OK), f"Script is not executable: {script}"
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {script}: {res.stderr}"

    for script_name, flag in (
        ("prune_xlsr.py", "--layers"),
        ("optimize_voice_checkpoints.py", "--cache-dir"),
    ):
        py_script = SCRIPTS_DIR / script_name
        assert py_script.is_file()
        assert os.access(py_script, os.X_OK)
        res_help = subprocess.run(
            ["python3", str(py_script), "--help"],
            capture_output=True,
            text=True,
        )
        assert res_help.returncode == 0, res_help.stderr
        assert flag in res_help.stdout


def test_voice_download_models_dry_run_and_flags(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "models"
    pruned_dir = ckpt_dir / "facebook__wav2vec2-xls-r-300m-l12-fp16"
    pruned_dir.mkdir(parents=True)
    (pruned_dir / "model.safetensors").write_bytes(b"pruned")

    res = subprocess.run(
        [
            str(SCRIPTS_DIR / "download_models.sh"),
            "--dest",
            str(ckpt_dir),
            "--skip-campplus",
            "--force",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Plachta/Seed-VC" in res.stdout
    assert "DiT_uvit_tat_xlsr_ema.pth" in res.stdout
    assert "FunAudioLLM/CosyVoice-300M" in res.stdout
    assert "campplus_cn_common.bin" not in res.stdout
    assert "force_download=True" in res.stdout
    assert "facebook/wav2vec2-xls-r-300m" in res.stdout

    res_skip = subprocess.run(
        [
            str(SCRIPTS_DIR / "download_models.sh"),
            "--dest",
            str(ckpt_dir),
            "--skip-campplus",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "skipping raw download" in res_skip.stdout
    assert "snapshot_download" not in res_skip.stdout


def test_voice_dockerfile_is_slim_and_video_free() -> None:
    docker_content = (VOICE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM ghcr.io/astral-sh/uv:0.12 AS uv-bin" in docker_content
    assert "FROM python:3.12-slim AS gpu-builder" in docker_content
    assert "FROM python:3.12-slim AS gpu" in docker_content
    assert "AS mock" not in docker_content
    assert "ENGINE_VOICE_MODEL_DIR=/models" in docker_content
    assert 'ENTRYPOINT ["metamorph-engine-voice"]' in docker_content
    assert "--package metamorph-engine-voice" in docker_content
    for forbidden in ("ffmpeg", "sox", "librosa", "soundfile", "JoyAI-Video-Edit", "joyomni_ops"):
        assert forbidden not in docker_content, f"voice Dockerfile should not contain {forbidden}"
