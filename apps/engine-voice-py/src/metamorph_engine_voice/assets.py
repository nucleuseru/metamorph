"""Reference audio asset loading, validation, and decoding."""

from __future__ import annotations

import asyncio
import importlib
import io
import wave

import numpy as np
from metamorph_shared.assets import AssetError, BaseAssetLoader

from metamorph_engine_voice.config import VoiceEngineSettings
from metamorph_engine_voice.pipelines.base import resample_audio_hq


def _decode_wav_bytes_stdlib(data: bytes) -> tuple[np.ndarray, int]:
    """Decode uncompressed PCM WAV bytes using Python's stdlib `wave` module."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if channels <= 0 or framerate <= 0:
        raise AssetError("Invalid WAV header metadata.")

    if sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        pcm = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AssetError(f"Unsupported WAV sample width: {sampwidth} bytes.")

    if channels > 1:
        usable = (pcm.size // channels) * channels
        pcm = pcm[:usable].reshape(-1, channels).mean(axis=1)
    return np.clip(pcm, -1.0, 1.0).astype(np.float32, copy=False), framerate


def _decode_audio_sync(data: bytes, target_sr: int) -> np.ndarray:
    """Decode encoded audio bytes (WAV, MP3, FLAC, OGG, M4A) to mono float32."""
    if not data:
        raise AssetError("Empty reference audio payload.")

    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            audio, sr = _decode_wav_bytes_stdlib(data)
            return resample_audio_hq(audio, sr, target_sr)
        except wave.Error:
            pass

    try:
        av = importlib.import_module("av")
        chunks: list[np.ndarray] = []
        with av.open(io.BytesIO(data)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AssetError("No audio stream found in uploaded reference audio.")
            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=target_sr,
            )
            for frame in container.decode(audio_streams[0]):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
        if not chunks:
            raise AssetError("Decoded reference audio is empty.")
        return np.clip(np.concatenate(chunks), -1.0, 1.0).astype(np.float32, copy=False)
    except AssetError:
        raise
    except Exception as exc:
        raise AssetError(f"Unable to decode reference audio bytes: {exc}") from exc


class VoiceAssetLoader(BaseAssetLoader):
    """Async loader & validator for URL, base64, and multipart reference audio."""

    _settings: VoiceEngineSettings

    async def load_ref_audio(
        self,
        *,
        target_sr: int,
        url: str | None = None,
        b64: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> np.ndarray:
        """Load and decode reference audio into mono float32 PCM at `target_sr`."""
        data = await self.resolve_bytes(
            url=url,
            b64=b64,
            raw_bytes=raw_bytes,
            max_bytes=self._settings.max_ref_audio_bytes,
            label="Reference audio",
        )
        return await asyncio.to_thread(_decode_audio_sync, data, target_sr)
