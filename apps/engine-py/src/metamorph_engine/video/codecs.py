"""H.264/NVENC video codec helpers."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import logging
import os
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from PIL import Image

from metamorph_engine.video.accel import (
    _CpuI420Chunk,
    _GpuNv12Chunk,
    _Yuv420Frame,
)
from metamorph_engine.video.accel import (
    is_nvenc_available as is_nvenc_available,
)

logger = logging.getLogger("metamorph_engine.video.codecs")


def is_h264_codec_available() -> bool:
    """Return True when PyAV (`av`) and OpenCV (`cv2`) are installed for H.264 transcoding."""
    return (
        importlib.util.find_spec("av") is not None and importlib.util.find_spec("cv2") is not None
    )


class _H264Decoder:
    """Stateful H.264 Annex-B decoder returning I420 frames for GPU BT.709->RGB or CPU RGB."""

    def __init__(self, *, use_gpu_yuv: bool | None = None) -> None:
        self._av: Any = importlib.import_module("av")
        self._cv2: Any = importlib.import_module("cv2")
        self._dec = self._av.CodecContext.create("h264", "r")
        if use_gpu_yuv is None:
            try:
                torch_mod = importlib.import_module("torch")
                use_gpu_yuv = bool(torch_mod.cuda.is_available())
            except Exception:
                use_gpu_yuv = False
        self._use_gpu_yuv = bool(use_gpu_yuv)
        self._bt601_to_bt709 = np.array(
            [
                [1.086529, -0.072448, -0.014080],
                [0.096451, 0.844939, 0.058610],
                [-0.014082, -0.027645, 1.041727],
            ],
            dtype=np.float32,
        )

    def decode_one(self, annexb_au: bytes) -> Any | None:
        """Decode one H.264 Annex-B access unit; returns None while waiting for IDR/SPS/PPS."""
        try:
            frames = self._dec.decode(self._av.Packet(annexb_au))
        except self._av.error.InvalidDataError:
            return None
        if not frames:
            return None
        vframe = frames[-1]
        i420 = vframe.to_ndarray(format="yuv420p")
        if self._use_gpu_yuv:
            return _Yuv420Frame(i420=i420, width=int(vframe.width), height=int(vframe.height))
        rgb = self._cv2.cvtColor(i420, self._cv2.COLOR_YUV2RGB_I420)
        return self._cv2.transform(rgb, self._bt601_to_bt709)

    def reset(self) -> None:
        """Reset decoder state after stream discontinuity."""
        self._dec = self._av.CodecContext.create("h264", "r")


def _annexb_contains_idr(bitstream: bytes) -> bool:
    """Return True if an Annex-B H.264 bitstream contains an IDR slice (NAL type 5)."""
    mv = memoryview(bitstream)
    n = len(mv)
    i = 0
    while i + 3 < n:
        if mv[i] == 0 and mv[i + 1] == 0:
            if mv[i + 2] == 1:
                if i + 3 < n and (mv[i + 3] & 0x1F) == 5:
                    return True
                i += 3
                continue
            if i + 4 < n and mv[i + 2] == 0 and mv[i + 3] == 1:
                if (mv[i + 4] & 0x1F) == 5:
                    return True
                i += 4
                continue
        i += 1
    return False


class _DlpackTensorAdapter:
    """Adapts PyTorch keyword-only `__dlpack__` for PyNvVideoCodec's positional call."""

    def __init__(self, tensor: Any) -> None:
        contiguous_fn = getattr(tensor, "contiguous", None)
        self._tensor = contiguous_fn() if callable(contiguous_fn) else tensor

    def contiguous(self) -> _DlpackTensorAdapter:
        return self

    def detach(self) -> _DlpackTensorAdapter:
        return self

    def cuda(self, *args: Any, **kwargs: Any) -> _DlpackTensorAdapter:
        del args, kwargs
        return self

    def __dlpack__(self, stream: int | None = None, **kwargs: Any) -> Any:
        return self._tensor.__dlpack__(stream=stream, **kwargs)

    def __dlpack_device__(self) -> Any:
        return self._tensor.__dlpack_device__()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tensor, name)


class _NvencH264Encoder:
    """Zero-copy GPU-resident NVENC H.264 Annex-B encoder via PyNvVideoCodec."""

    def __init__(
        self,
        quality: int = 75,
        *,
        bitrate: int = 8_000_000,
        fps: int = 24,
    ) -> None:
        self._nvc: Any = importlib.import_module("PyNvVideoCodec")
        self._torch: Any = importlib.import_module("torch")
        self._enc: Any | None = None
        self._size: tuple[int, int] | None = None
        self._bound_stream_ptr: int | None = None
        self._bitrate = max(0, int(bitrate))
        self._fps = max(1, int(fps))
        self._qp = self.crf_for_quality(quality)
        self._want_qp = self._qp
        self._want_reset = False

    @staticmethod
    def crf_for_quality(quality: int) -> int:
        return max(14, min(30, round(35 - int(quality) / 4)))

    def set_quality(self, quality: int) -> None:
        self._want_qp = self.crf_for_quality(quality)

    def reset(self) -> None:
        self._want_reset = True

    def close(self) -> None:
        """Flush and release the underlying NVENC hardware encoder session."""
        if self._enc is not None:
            with contextlib.suppress(Exception):
                end_fn = getattr(self._enc, "EndEncode", None)
                if callable(end_fn):
                    end_fn()
            self._enc = None
            self._size = None
            self._bound_stream_ptr = None

    def _ensure_encoder(self, width: int, height: int, *, device: Any = None) -> None:
        want_qp = int(self._want_qp)
        if (
            self._enc is not None
            and self._size == (width, height)
            and not self._want_reset
            and want_qp == self._qp
        ):
            return
        self.close()
        self._want_reset = False
        self._qp = want_qp
        stream_ptr: int | None = None
        cuda_mod = getattr(self._torch, "cuda", None)
        if device is not None and cuda_mod is not None and hasattr(cuda_mod, "current_stream"):
            with contextlib.suppress(Exception):
                cur_stream = cuda_mod.current_stream(device)
                raw_ptr = getattr(cur_stream, "cuda_stream", None)
                if isinstance(raw_ptr, int) and raw_ptr > 0:
                    stream_ptr = raw_ptr

        enc_kwargs: dict[str, Any] = {
            "width": width,
            "height": height,
            "fmt": "NV12",
            "usecpuinputbuffer": False,
            "codec": "h264",
            "preset": "P1",
            "tuning_info": "ultra_low_latency",
            "gop": 16,
            "idrperiod": 16,
            "repeatspspps": 1,
        }
        if self._bitrate > 0:
            enc_kwargs["rc"] = "vbr"
            enc_kwargs["bitrate"] = self._bitrate
            enc_kwargs["maxbitrate"] = int(self._bitrate * 1.25)
            enc_kwargs["fps"] = self._fps
        else:
            enc_kwargs["rc"] = "constqp"
            enc_kwargs["initqp"] = self._qp
        if stream_ptr is not None:
            try:
                self._enc = self._nvc.CreateEncoder(**enc_kwargs, cudastream=stream_ptr)
                self._bound_stream_ptr = stream_ptr
                self._size = (width, height)
                return
            except TypeError:
                pass
        try:
            self._enc = self._nvc.CreateEncoder(**enc_kwargs)
        except Exception:
            if self._bitrate > 0:
                enc_kwargs.pop("bitrate", None)
                enc_kwargs.pop("maxbitrate", None)
                enc_kwargs.pop("fps", None)
                enc_kwargs["rc"] = "constqp"
                enc_kwargs["initqp"] = self._qp
                self._enc = self._nvc.CreateEncoder(**enc_kwargs)
            else:
                raise
        self._bound_stream_ptr = None
        self._size = (width, height)

    def encode_one(self, frame: _GpuNv12Chunk) -> list[tuple[bytes, bool]]:
        """Encode one CUDA NV12 frame via DLPack into Annex-B `(payload, is_keyframe)` packets."""
        self._ensure_encoder(frame.width, frame.height, device=frame.tensor.device)
        assert self._enc is not None
        if frame.event is not None:
            cuda_mod = getattr(self._torch, "cuda", None)
            cur_stream = (
                cuda_mod.current_stream(frame.tensor.device)
                if cuda_mod is not None and hasattr(cuda_mod, "current_stream")
                else None
            )
            if (
                self._bound_stream_ptr is not None
                and cur_stream is not None
                and getattr(cur_stream, "cuda_stream", None) == self._bound_stream_ptr
            ):
                cur_stream.wait_event(frame.event)
            else:
                frame.event.synchronize()
        bitstream = self._enc.Encode(_DlpackTensorAdapter(frame.tensor))
        if not bitstream:
            return []
        raw = bytes(bitstream)
        return [(raw, _annexb_contains_idr(raw))]

    def encode(self, frames: Sequence[_GpuNv12Chunk]) -> list[tuple[bytes, bool]]:
        out: list[tuple[bytes, bool]] = []
        for frame in frames:
            out.extend(self.encode_one(frame))
        return out


class _H264Encoder:
    """Low-latency libx264 Annex-B encoder accepting GPU-converted I420 or RGB frames."""

    def __init__(
        self,
        quality: int = 75,
        *,
        bitrate: int = 8_000_000,
        fps: int = 24,
    ) -> None:
        self._av: Any = importlib.import_module("av")
        self._cv2: Any = importlib.import_module("cv2")
        self._enc: Any | None = None
        self._size: tuple[int, int] | None = None
        self._bitrate = max(0, int(bitrate))
        self._fps = max(1, int(fps))
        self._crf = self.crf_for_quality(quality)
        self._want_crf = self._crf
        self._want_reset = False
        self._pts_idx = 0

    @staticmethod
    def crf_for_quality(quality: int) -> int:
        """Map 1-100 quality slider to x264 CRF in [14, 30]."""
        return max(14, min(30, round(35 - int(quality) / 4)))

    def set_quality(self, quality: int) -> None:
        """Update target CRF for subsequent chunks."""
        self._want_crf = self.crf_for_quality(quality)

    def reset(self) -> None:
        """Force encoder re-initialization on the next chunk."""
        self._want_reset = True

    @staticmethod
    def _frame_dims(frame: Any) -> tuple[int, int]:
        if isinstance(frame, (_CpuI420Chunk, _GpuNv12Chunk)):
            return frame.width, frame.height
        h, w = frame.shape[:2]
        return int(w), int(h)

    def _to_i420(self, frame: Any) -> np.ndarray:
        if isinstance(frame, _CpuI420Chunk):
            return frame.planes
        if isinstance(frame, _GpuNv12Chunk):
            if frame.event is not None:
                torch_mod: Any = importlib.import_module("torch")

                torch_mod.cuda.current_stream(frame.tensor.device).wait_event(frame.event)
            nv12 = frame.tensor.cpu().numpy()
            h, w = frame.height, frame.width
            y = nv12[:h, :]
            uv = nv12[h:, :].reshape(h // 2, w // 2, 2)
            u = np.ascontiguousarray(uv[:, :, 0])
            v = np.ascontiguousarray(uv[:, :, 1])
            return np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)], axis=0).reshape(
                h + h // 2, w
            )
        return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2YUV_I420)

    def encode_one(self, frame: Any) -> list[tuple[bytes, bool]]:
        """Encode one RGB or I420 frame into Annex-B `(payload, is_keyframe)` packets."""
        w, h = self._frame_dims(frame)
        want_crf = int(self._want_crf)
        if self._enc is None or self._size != (w, h) or self._want_reset or want_crf != self._crf:
            self._want_reset = False
            self._crf = want_crf
            self._enc = None
            enc = self._av.CodecContext.create("libx264", "w")
            enc.width = w
            enc.height = h
            enc.pix_fmt = "yuv420p"
            enc.time_base = Fraction(1, self._fps)
            enc.framerate = Fraction(self._fps, 1)
            enc.gop_size = 16
            enc.thread_count = min(4, os.cpu_count() or 4)
            with contextlib.suppress(Exception):
                enc.thread_type = "SLICE"
            enc.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "g": "16",
            }
            if self._bitrate > 0:
                enc.bit_rate = self._bitrate
                kbps = max(500, self._bitrate // 1000)
                max_kbps = int(kbps * 1.25)
                enc.options["x264-params"] = (
                    f"keyint=16:scenecut=0:repeat-headers=1:vbv-maxrate={max_kbps}:vbv-bufsize={kbps}:"
                    "colorprim=smpte170m:transfer=smpte170m:colormatrix=smpte170m:range=tv"
                )
            else:
                enc.options["crf"] = str(self._crf)
                enc.options["x264-params"] = (
                    "keyint=16:scenecut=0:repeat-headers=1:"
                    "colorprim=smpte170m:transfer=smpte170m:colormatrix=smpte170m:range=tv"
                )
            enc.open()
            self._enc = enc
            self._size = (w, h)
            self._pts_idx = 0

        i420 = self._to_i420(frame)
        vframe = self._av.VideoFrame.from_ndarray(i420, format="yuv420p")
        vframe.pts = self._pts_idx
        self._pts_idx += 1
        return [(bytes(pkt), bool(pkt.is_keyframe)) for pkt in self._enc.encode(vframe)]

    def encode(self, frames: Sequence[Any]) -> list[tuple[bytes, bool]]:
        """Encode RGB/I420 uint8 frames into Annex-B `(payload, is_keyframe)` packets."""
        if not frames:
            return []
        out: list[tuple[bytes, bool]] = []
        for frame in frames:
            out.extend(self.encode_one(frame))
        return out


def _as_rgb_pil(img: Image.Image | None) -> Image.Image | None:
    if img is None:
        return None
    return img if img.mode == "RGB" else img.convert("RGB")
