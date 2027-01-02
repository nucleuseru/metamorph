"""Offline video & voice job processor (video_and_voice, video_only, voice_only @ 24 FPS)."""

from __future__ import annotations

import dataclasses
import gc
import importlib
import json
import logging
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from PIL import Image

from metamorph_engine.config import EngineSettings
from metamorph_engine.offline.t4_offload import (
    install_t4_disk_offload_hooks,
    preencode_prompt_with_disk_offload,
    should_use_t4_disk_offload,
    wrap_vae_cache_flush,
)
from metamorph_engine.video.base import VideoFrameIn, VideoPipeline, VideoSessionConfig
from metamorph_engine.voice.base import AudioChunkIn, AudioSessionConfig, VoicePipeline

logger = logging.getLogger("metamorph_engine.offline.processor")

OFFLINE_VIDEO_FPS = 24
OFFLINE_PORTRAIT_SIZE = (720, 1248)
OFFLINE_LANDSCAPE_SIZE = (1248, 720)
DEFAULT_OFFLINE_PROMPT = (
    "Replace the person in the video with the character from the reference image, "
    "keeping natural head movements, facial expressions, and lighting."
)

OfflineMode = Literal["video_and_voice", "video_only", "voice_only"]
Orientation = Literal["landscape", "portrait"]


@dataclasses.dataclass(frozen=True, slots=True)
class OfflineJobSpec:
    job_id: str
    mode: OfflineMode
    prompt: str | None
    source_url: str
    source_filename: str
    ref_image_url: str | None
    ref_audio_url: str | None
    output_upload_url: str
    output_content_type: str = "video/mp4"
    target_fps: int = OFFLINE_VIDEO_FPS


@dataclasses.dataclass(frozen=True, slots=True)
class VideoMetadata:
    width: int
    height: int
    orientation: Orientation
    duration_s: float
    has_audio: bool


@dataclasses.dataclass(frozen=True, slots=True)
class OfflineJobResult:
    output_byte_size: int
    orientation: Orientation
    duration_s: float


ProgressCallback = Callable[[str, int, int, int, Orientation | None, float | None], None]


def probe_video_metadata(path: Path) -> VideoMetadata:
    """Inspect source video dimensions (honoring rotation), duration, and audio presence."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    info = json.loads(out)
    streams = info.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError("Uploaded file does not contain a valid video stream.")

    raw_w = int(video_stream.get("width") or 0)
    raw_h = int(video_stream.get("height") or 0)
    if raw_w <= 0 or raw_h <= 0:
        raise RuntimeError(f"Invalid video dimensions: {raw_w}x{raw_h}")

    rotation = 0
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"]))
        except (TypeError, ValueError):
            rotation = 0
    if rotation == 0:
        for sd in video_stream.get("side_data_list") or []:
            if "rotation" in sd:
                try:
                    rotation = int(float(sd["rotation"]))
                    break
                except (TypeError, ValueError):
                    pass

    display_w, display_h = (raw_h, raw_w) if abs(rotation) % 180 == 90 else (raw_w, raw_h)
    orientation: Orientation = "portrait" if display_h > display_w else "landscape"
    duration_s = float((info.get("format") or {}).get("duration") or 0.0)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    return VideoMetadata(
        width=display_w,
        height=display_h,
        orientation=orientation,
        duration_s=duration_s,
        has_audio=has_audio,
    )


def decode_video_i420(path: Path, width: int, height: int, fps: int) -> list[np.ndarray]:
    """Decode auto-rotated source video into tightly packed (H*3//2, W) uint8 I420 frames."""
    vf = (
        f"fps={fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frame_bytes = width * height * 3 // 2
    n_frames = len(raw) // frame_bytes
    if n_frames <= 0:
        raise RuntimeError("Decoded 0 video frames from source video.")
    return [
        np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=i * frame_bytes)
        .reshape(height * 3 // 2, width)
        .copy()
        for i in range(n_frames)
    ]


def decode_audio_f32(path: Path, sr: int = 48000) -> np.ndarray:
    """Decode audio track into mono float32 PCM at `sr` Hz."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav_f32(path: Path, samples: np.ndarray, sr: int = 48000) -> None:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def mux_i420_to_mp4(
    frames: list[np.ndarray],
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int,
    audio_source_path: Path | None,
) -> None:
    """Encode raw I420 frames into H.264 MP4, optionally muxing an audio file or source track."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if audio_source_path is not None:
        cmd.extend(["-i", str(audio_source_path), "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        cmd.extend(["-map", "0:v:0"])

    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast"])
    if audio_source_path is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend(["-movflags", "+faststart", str(out_mp4)])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg video mux failed with exit code {rc}")


def remux_video_with_cloned_audio(
    source_video: Path,
    cloned_wav: Path,
    out_mp4: Path,
) -> None:
    """Replace the audio track of `source_video` with `cloned_wav`, stream-copying video."""
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(source_video),
            "-i",
            str(cloned_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )


def _download_streaming(client: httpx.Client, url: str, dest: Path) -> None:
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)


def _upload_streaming(client: httpx.Client, url: str, src: Path, content_type: str) -> None:
    size = src.stat().st_size

    def _iter_file() -> Any:
        with src.open("rb") as fh:
            while True:
                data = fh.read(1024 * 1024)
                if not data:
                    break
                yield data

    resp = client.put(
        url,
        content=_iter_file(),
        headers={"Content-Type": content_type, "Content-Length": str(size)},
    )
    resp.raise_for_status()


def _i420_to_rgb_pil(i420: np.ndarray, width: int, height: int) -> Image.Image:
    try:
        cv2 = importlib.import_module("cv2")
        rgb = cv2.cvtColor(i420, cv2.COLOR_YUV2RGB_I420)
        return Image.fromarray(rgb)
    except Exception:
        # Pure-numpy BT.709 fallback when OpenCV is unavailable (e.g., CPU mock tests)
        y = i420[:height, :width].astype(np.float32)
        uv_flat = i420[height:, :].reshape(-1)
        u_len = (height // 2) * (width // 2)
        u = (
            uv_flat[:u_len]
            .reshape(height // 2, width // 2)
            .repeat(2, axis=0)
            .repeat(2, axis=1)
            .astype(np.float32)
            - 128.0
        )
        v = (
            uv_flat[u_len : 2 * u_len]
            .reshape(height // 2, width // 2)
            .repeat(2, axis=0)
            .repeat(2, axis=1)
            .astype(np.float32)
            - 128.0
        )
        r = np.clip(y + 1.5748 * v, 0, 255).astype(np.uint8)
        g = np.clip(y - 0.1873 * u - 0.4681 * v, 0, 255).astype(np.uint8)
        b = np.clip(y + 1.8556 * u, 0, 255).astype(np.uint8)
        return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


class OfflineJobProcessor:
    """Executes offline video/voice inference jobs using the real metamorph-engine pipelines."""

    def __init__(
        self,
        settings: EngineSettings,
        *,
        offload_dir: Path = Path("/content/offload"),
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.offload_dir = offload_dir
        self._http = http_client or httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0))
        self._owns_http = http_client is None
        self._video_pipeline: VideoPipeline | None = None
        self._prompt_cache: dict[str, tuple[Any, Any]] = {}
        self._t4_hooks_installed = False

    def close(self) -> None:
        if self._video_pipeline is not None:
            self._video_pipeline.close()
            self._video_pipeline = None
        if self._owns_http:
            self._http.close()

    def _build_voice_pipeline(self) -> VoicePipeline:
        if self.settings.backend == "mock":
            from metamorph_engine.voice.mock import SimulatedVoicePipeline

            return SimulatedVoicePipeline(self.settings, simulate_latency=False)
        from metamorph_engine.voice.seedvc import SeedVCVoicePipeline

        return SeedVCVoicePipeline(self.settings)

    def _get_or_load_video_pipeline(
        self,
        *,
        orientation: Orientation,
        prompt: str,
        anchor_rgb: Image.Image,
    ) -> VideoPipeline:
        if self.settings.backend == "mock":
            if self._video_pipeline is None:
                from metamorph_engine.video.mock import SimulatedVideoPipeline

                pipe = SimulatedVideoPipeline(self.settings, chunk_frames=8, simulate_latency=False)
                pipe.warmup()
                self._video_pipeline = pipe
            return self._video_pipeline

        use_t4 = should_use_t4_disk_offload()
        if use_t4:
            # Unload any cached DiT before loading MiMo-VL-7B if a brand-new prompt needs encoding
            formatted_key = f"<|im_start|>user\n<image>\n{prompt}<|im_end|>\n"
            if formatted_key not in self._prompt_cache:
                if self._video_pipeline is not None:
                    self._video_pipeline.close()
                    self._video_pipeline = None
                    gc.collect()
                    torch = importlib.import_module("torch")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                from metamorph_engine.video.cache import _ensure_video_models_downloaded

                _, _, text_ckpt = _ensure_video_models_downloaded(
                    Path(self.settings.video_model_dir)
                )
                key, pair = preencode_prompt_with_disk_offload(
                    prompt=prompt,
                    anchor_rgb=anchor_rgb,
                    vendor_dir=self.settings.resolved_vendor_dir,
                    text_encoder_ckpt=text_ckpt,
                    offload_dir=self.offload_dir,
                )
                self._prompt_cache[key] = pair

            if not self._t4_hooks_installed:
                install_t4_disk_offload_hooks(
                    vendor_dir=self.settings.resolved_vendor_dir,
                    offload_dir=self.offload_dir,
                    prompt_cache=self._prompt_cache,
                )
                self._t4_hooks_installed = True

        if self._video_pipeline is None:
            from metamorph_engine.video.joyai import JoyAIVideoPipeline

            cfg = self.settings.model_copy(
                update={"video_orientation": orientation, "warmup_on_startup": False}
            )
            pipe = JoyAIVideoPipeline(cfg)
            pipe.warmup()
            if use_t4:
                wrap_vae_cache_flush(pipe)
            self._video_pipeline = pipe
        return self._video_pipeline

    def _run_voice_clone(
        self,
        source_video: Path,
        ref_audio_path: Path,
        out_wav_path: Path,
    ) -> None:
        source_audio = decode_audio_f32(source_video, sr=48000)
        ref_audio = decode_audio_f32(ref_audio_path, sr=48000)

        voice_pipeline = self._build_voice_pipeline()
        try:
            voice_pipeline.warmup()
            voice_pipeline.set_reference_audio(ref_audio, 48000)
            session = voice_pipeline.create_session(AudioSessionConfig())
            chunk_samples = 480  # 10 ms @ 48 kHz
            padded = np.concatenate([source_audio, np.zeros(9600, dtype=np.float32)])
            emitted: list[np.ndarray] = []

            for i in range(0, len(padded), chunk_samples):
                sl = padded[i : i + chunk_samples]
                if sl.size < chunk_samples:
                    sl = np.pad(sl, (0, chunk_samples - sl.size))
                outs = session.push_audio(
                    AudioChunkIn(
                        samples=sl,
                        sample_rate=48000,
                        seq=i // chunk_samples + 1,
                        pts_us=(i // chunk_samples) * 10_000,
                    )
                )
                for o in outs:
                    emitted.append(o.samples)
            session.close()
        finally:
            voice_pipeline.close()
            del voice_pipeline
            gc.collect()
            if self.settings.backend != "mock":
                torch = importlib.import_module("torch")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        audio_out = (
            np.concatenate(emitted)[: len(source_audio)] if emitted else np.zeros_like(source_audio)
        )
        write_wav_f32(out_wav_path, audio_out, sr=48000)

    def _run_video_swap(
        self,
        source_frames: list[np.ndarray],
        *,
        width: int,
        height: int,
        fps: int,
        orientation: Orientation,
        duration_s: float,
        ref_image_path: Path | None,
        prompt: str,
        progress_base: int,
        progress_span: int,
        on_progress: ProgressCallback | None,
    ) -> list[np.ndarray]:
        anchor_rgb = _i420_to_rgb_pil(source_frames[0], width, height)
        video_pipeline = self._get_or_load_video_pipeline(
            orientation=orientation, prompt=prompt, anchor_rgb=anchor_rgb
        )
        ref_img = Image.open(ref_image_path).convert("RGB") if ref_image_path else None
        cfg = VideoSessionConfig(
            prompt=prompt,
            width=width,
            height=height,
            fps=fps,
            num_inference_steps=2,
            settle_frames=0,
            freeze_kv_on_static=False,
        )
        session = video_pipeline.create_session(cfg, ref_img)
        try:
            chunk_size = 8
            n_orig = len(source_frames)
            if self.settings.backend == "mock":
                pad_needed = (-n_orig) % chunk_size
                padded = list(source_frames) + [source_frames[-1]] * pad_needed
                batches = [padded[i : i + chunk_size] for i in range(0, len(padded), chunk_size)]
            else:
                # JoyAI processes frame 0 as a 1-frame anchor chunk, then 8-frame chunks
                tail = list(source_frames[1:])
                pad_needed = (-len(tail)) % chunk_size
                padded_tail = tail + [source_frames[-1]] * pad_needed
                batches = [[source_frames[0]]] + [
                    padded_tail[i : i + chunk_size] for i in range(0, len(padded_tail), chunk_size)
                ]

            total_chunks = len(batches)
            out_frames: list[np.ndarray] = []
            seq = 0

            if on_progress:
                on_progress(
                    "swapping_video", progress_base, 0, total_chunks, orientation, duration_s
                )

            for c_idx, batch in enumerate(batches):
                expect = len(batch)
                for frame_i420 in batch:
                    seq += 1
                    session.push_frame(
                        VideoFrameIn(
                            i420=frame_i420,
                            width=width,
                            height=height,
                            seq=seq,
                            pts_us=round((seq - 1) * 1_000_000 / fps),
                        )
                    )

                got = 0
                deadline = time.monotonic() + 600.0
                while got < expect and time.monotonic() < deadline:
                    for o in session.poll_outputs(timeout=0.5):
                        out_frames.append(o.i420)
                        got += 1
                if got < expect:
                    raise TimeoutError(
                        f"Video chunk {c_idx + 1}/{total_chunks} timed out ({got}/{expect})"
                    )

                pct = progress_base + round(((c_idx + 1) / max(1, total_chunks)) * progress_span)
                if on_progress:
                    on_progress(
                        "swapping_video",
                        pct,
                        c_idx + 1,
                        total_chunks,
                        orientation,
                        duration_s,
                    )
        finally:
            session.close()
            gc.collect()
            if self.settings.backend != "mock":
                torch = importlib.import_module("torch")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return out_frames[: len(source_frames)]

    def process_job(
        self,
        job: OfflineJobSpec,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> OfflineJobResult:
        """Download source & references, execute the requested mode, and upload final MP4."""
        with tempfile.TemporaryDirectory(prefix=f"metamorph-offline-{job.job_id[:8]}-") as tmp:
            work = Path(tmp)
            src_ext = Path(job.source_filename).suffix or ".mp4"
            source_path = work / f"source{src_ext}"
            ref_image_path: Path | None = None
            ref_audio_path: Path | None = None
            cloned_wav_path = work / "cloned_voice.wav"
            out_mp4_path = work / "output.mp4"

            if on_progress:
                on_progress("downloading", 2, 0, 0, None, None)

            _download_streaming(self._http, job.source_url, source_path)
            if job.ref_image_url:
                ref_image_path = work / "ref_image"
                _download_streaming(self._http, job.ref_image_url, ref_image_path)
            if job.ref_audio_url:
                ref_audio_path = work / "ref_audio"
                _download_streaming(self._http, job.ref_audio_url, ref_audio_path)

            meta = probe_video_metadata(source_path)
            width, height = (
                OFFLINE_PORTRAIT_SIZE if meta.orientation == "portrait" else OFFLINE_LANDSCAPE_SIZE
            )
            fps = max(1, int(job.target_fps or OFFLINE_VIDEO_FPS))
            logger.info(
                "Offline job %s: mode=%s orient=%s (%dx%d @ %dfps) dur=%.2fs audio=%s",
                job.job_id,
                job.mode,
                meta.orientation,
                width,
                height,
                fps,
                meta.duration_s,
                meta.has_audio,
            )

            # Mode 1: Voice only (Seed-VC on video audio + copy video stream)
            if job.mode == "voice_only":
                if not meta.has_audio:
                    raise RuntimeError("Source video has no audio track to clone.")
                if ref_audio_path is None:
                    raise RuntimeError("Voice-only mode requires a character reference voice clip.")
                if on_progress:
                    on_progress("cloning_voice", 15, 0, 1, meta.orientation, meta.duration_s)
                self._run_voice_clone(source_path, ref_audio_path, cloned_wav_path)
                if on_progress:
                    on_progress("muxing", 80, 1, 1, meta.orientation, meta.duration_s)
                remux_video_with_cloned_audio(source_path, cloned_wav_path, out_mp4_path)
            else:
                # Mode 2 & 3: video_only or video_and_voice
                audio_for_mux: Path | None = source_path if meta.has_audio else None
                if job.mode == "video_and_voice" and meta.has_audio:
                    if ref_audio_path is None:
                        raise RuntimeError(
                            "Video + voice mode requires a character reference voice clip."
                        )
                    if on_progress:
                        on_progress("cloning_voice", 8, 0, 0, meta.orientation, meta.duration_s)
                    self._run_voice_clone(source_path, ref_audio_path, cloned_wav_path)
                    audio_for_mux = cloned_wav_path

                source_frames = decode_video_i420(source_path, width, height, fps)
                prompt = (job.prompt or "").strip() or DEFAULT_OFFLINE_PROMPT
                swapped = self._run_video_swap(
                    source_frames,
                    width=width,
                    height=height,
                    fps=fps,
                    orientation=meta.orientation,
                    duration_s=meta.duration_s,
                    ref_image_path=ref_image_path,
                    prompt=prompt,
                    progress_base=15,
                    progress_span=75,
                    on_progress=on_progress,
                )
                if on_progress:
                    on_progress("muxing", 92, 0, 0, meta.orientation, meta.duration_s)
                mux_i420_to_mp4(
                    swapped,
                    out_mp4_path,
                    width=width,
                    height=height,
                    fps=fps,
                    audio_source_path=audio_for_mux,
                )

            if on_progress:
                on_progress("uploading_output", 96, 0, 0, meta.orientation, meta.duration_s)
            _upload_streaming(
                self._http, job.output_upload_url, out_mp4_path, job.output_content_type
            )
            out_size = out_mp4_path.stat().st_size
            return OfflineJobResult(
                output_byte_size=out_size,
                orientation=meta.orientation,
                duration_s=meta.duration_s,
            )
