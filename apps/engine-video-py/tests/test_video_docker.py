"""Tests for video engine Dockerfile and GitHub workflow."""

from __future__ import annotations

from pathlib import Path

VIDEO_DIR = Path(__file__).resolve().parents[1]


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
    assert "HF_XET_HIGH_PERFORMANCE=1" in docker_content
    assert "PyNvVideoCodec" in docker_content
    assert "hf-xet" in docker_content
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
