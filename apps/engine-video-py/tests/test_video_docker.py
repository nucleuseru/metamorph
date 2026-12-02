"""Tests for video engine prewarm script, Dockerfile, and GitHub workflow."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

VIDEO_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = VIDEO_DIR / "scripts"
ALL_SHELL_SCRIPTS = [
    SCRIPTS_DIR / "prewarm_cache.sh",
]


def test_video_shell_scripts_are_executable_and_valid_bash() -> None:
    for script in ALL_SHELL_SCRIPTS:
        assert script.is_file(), f"Missing script: {script}"
        assert os.access(script, os.X_OK), f"Script is not executable: {script}"
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {script}: {res.stderr}"


def test_prewarm_cache_dry_run_and_api_upload_contract() -> None:
    script = SCRIPTS_DIR / "prewarm_cache.sh"
    res = subprocess.run(
        [str(script), "--res", "840x480", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "840x480" in res.stdout
    assert "/internal/engine/cache/upload-url" in res.stdout

    prewarm_src = script.read_text(encoding="utf-8")
    assert "ENGINE_PREWARM_SECRET" in prewarm_src
    assert "metamorph_engine_video" in prewarm_src
    assert "tar --zstd" in prewarm_src


def test_video_dockerfile_and_github_workflow() -> None:
    repo_root = VIDEO_DIR.parents[1]
    workflow = repo_root / ".github" / "workflows" / "engine-docker.yml"
    dockerfile = VIDEO_DIR / "Dockerfile"
    assert workflow.is_file(), f"Missing workflow: {workflow}"
    assert dockerfile.is_file(), f"Missing Dockerfile: {dockerfile}"

    content = workflow.read_text(encoding="utf-8")
    for required in (
        "apps/engine-voice-py/Dockerfile",
        "apps/engine-video-py/Dockerfile",
        "docker/login-action",
        "docker/build-push-action",
        "DOCKERHUB_USERNAME",
        "DOCKERHUB_TOKEN",
        "fromJSON(needs.test.outputs.matrix)",
        "swapon /swapfile",
    ):
        assert required in content, f"Workflow missing expected entry: {required}"

    docker_content = dockerfile.read_text(encoding="utf-8")
    dockerignore_content = (VIDEO_DIR / "Dockerfile.dockerignore").read_text(encoding="utf-8")
    assert 'JOYOMNI_OPS_CUDA_ARCHS="120a"' in docker_content
    assert "AS mock" not in docker_content
    assert "voice-mock" not in content and "video-mock" not in content
    assert 'TORCH_CUDA_ARCH_LIST="12.0"' in docker_content
    assert "JOYOMNI_LOW_VRAM=1" in docker_content
    assert "NVIDIA_DRIVER_CAPABILITIES=compute,utility,video" in docker_content
    assert "HF_HUB_ENABLE_HF_TRANSFER=1" in docker_content
    assert "PyNvVideoCodec" in docker_content
    assert "hf-transfer" in docker_content
    assert "joyomni_ops-broadcast-norm.patch" in docker_content
    assert "quantize_dit_fp8.py" in docker_content
    assert 'ENTRYPOINT ["metamorph-engine-video"]' in docker_content
    assert "zstd" in docker_content
    assert "vendor/JoyAI-Video-Edit/deploy/rv2v_reference" in dockerignore_content
    assert "vendor/seed-vc" in dockerignore_content
    assert "--package metamorph-engine-video" in docker_content
    for forbidden in (
        "torchaudio",
        "munch",
        "ffmpeg",
        "sox",
        "libsndfile1",
        "librosa",
        "soundfile",
        "imageio-ffmpeg",
    ):
        assert forbidden not in docker_content, f"video Dockerfile should not contain {forbidden}"
