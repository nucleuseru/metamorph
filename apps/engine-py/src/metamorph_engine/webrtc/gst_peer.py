"""GStreamer `webrtcbin` peer transport handling full media codecs, ICE/TURN, and DataChannel."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import secrets
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

import numpy as np

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import FrameFlags, IceServerConfig
from metamorph_engine.video.base import VideoFrameIn, VideoFrameOut
from metamorph_engine.voice.base import AudioChunkIn
from metamorph_engine.webrtc.abr import (
    NetworkFeedback,
    extract_gst_stats_entries,
    parse_webrtc_stats_entries,
)
from metamorph_engine.webrtc.codecs import (
    apply_opus_ptime_to_sdp,
    apply_video_bitrate_to_sdp,
    create_h264_decoder,
    create_video_encoder,
    embed_ice_candidates_in_sdp,
    extract_i420_from_sample,
    format_stun_uri,
    format_turn_uri,
    make_i420_gst_buffer,
    parse_offer_sdp_codecs,
    set_enum_property_any,
    set_if_property,
    update_encoder_bitrate,
)
from metamorph_engine.webrtc.runtime import GstRuntime

logger = logging.getLogger("metamorph_engine.webrtc.gst_peer")


@dataclass(slots=True)
class PeerCallbacks:
    """Async callbacks invoked by `WebRtcPeerTransport` into the session controller."""

    on_video_frame: Callable[[VideoFrameIn], Coroutine[Any, Any, None]]
    on_audio_chunk: Callable[[AudioChunkIn], Coroutine[Any, Any, None]]
    on_control_message: Callable[[dict[str, Any]], Coroutine[Any, Any, None]]
    on_control_open: Callable[[], Coroutine[Any, Any, None]]
    on_disconnected: Callable[[str], Coroutine[Any, Any, None]]


class WebRtcPeerTransport(ABC):
    """Abstract single-peer WebRTC transport (GStreamer in prod, fake in fast unit tests)."""

    peer_id: str

    @abstractmethod
    async def accept_offer(
        self,
        sdp: str,
        *,
        ice_servers: list[IceServerConfig],
        enable_video: bool,
        enable_audio: bool,
        video_in_size: tuple[int, int],
        video_out_size: tuple[int, int],
        video_fps: int,
        video_bitrate: int,
        audio_in_sample_rate: int,
        audio_out_sample_rate: int,
    ) -> str:
        """Accept browser SDP offer, negotiate media + ICE, and return gathered answer SDP."""

    @abstractmethod
    async def add_ice_candidate(self, sdp_mline_index: int, candidate: str) -> None:
        """Add a trickled ICE candidate from the remote browser."""

    @abstractmethod
    async def send_control(self, payload: dict[str, Any]) -> None:
        """Send a JSON control message over the WebRTC DataChannel."""

    @abstractmethod
    async def push_video(self, frame: VideoFrameOut, pts_ns: int, duration_ns: int) -> None:
        """Push a raw I420 video frame to the outgoing WebRTC video track."""

    @abstractmethod
    async def push_audio(
        self,
        samples: np.ndarray,
        sample_rate: int,
        pts_ns: int,
        duration_ns: int,
    ) -> None:
        """Push mono float32 PCM samples to the outgoing WebRTC audio track."""

    @abstractmethod
    def update_video_bitrate(self, bitrate_bps: int) -> None:
        """Dynamically update outgoing video encoder target bitrate."""

    @abstractmethod
    def update_audio_fec(self, loss_pct: int) -> None:
        """Dynamically update outgoing Opus FEC expected packet-loss percentage."""

    @abstractmethod
    def request_keyframe(self) -> None:
        """Request an immediate IDR keyframe from the outgoing video encoder."""

    @abstractmethod
    async def collect_network_feedback(self) -> NetworkFeedback | None:
        """Poll RTCP/transport downlink stats from the active peer connection."""

    @abstractmethod
    async def restart_ice(
        self,
        sdp: str,
        *,
        ice_servers: list[IceServerConfig],
    ) -> str:
        """Renegotiate ICE in place on the existing peer and return gathered answer SDP."""

    @abstractmethod
    async def close(self) -> None:
        """Close the peer connection and release all media resources."""


class GstWebRtcPeerTransport(WebRtcPeerTransport):
    """Full GStreamer `webrtcbin` peer transport with NVENC/x264, NVDEC/avdec, and Opus."""

    def __init__(
        self,
        *,
        peer_id: str,
        settings: EngineSettings,
        callbacks: PeerCallbacks,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.peer_id = peer_id
        self._settings = settings
        self._callbacks = callbacks
        self._loop = loop
        self._rt = GstRuntime.get()

        self._pipeline: Any | None = None
        self._webrtc: Any | None = None
        self._video_appsrc: Any | None = None
        self._audio_appsrc: Any | None = None
        self._video_encoder: Any | None = None
        self._video_encoder_name: str = ""
        self._audio_encoder: Any | None = None
        self._control_dc: Any | None = None

        self._dc_lock = threading.Lock()
        self._dc_open = False
        self._dc_pending: list[str] = []

        self._video_in_size: tuple[int, int] = (settings.video_width, settings.video_height)
        self._video_out_size: tuple[int, int] = (
            settings.video_output_width,
            settings.video_output_height,
        )
        self._video_fps = settings.video_fps
        self._audio_in_sample_rate = settings.voice_sample_rate
        self._audio_out_sample_rate = (
            settings.voice_output_sample_rate
            if settings.voice_enhance and settings.backend == "gpu"
            else settings.voice_sample_rate
        )
        self._enable_video = False
        self._enable_audio = False

        self._video_in_seq = 0
        self._audio_in_seq = 0
        self._session_t0_ns = time.monotonic_ns()
        self._pipeline_pts_origin_ns: int | None = None

        self._ice_candidates_lock = threading.Lock()
        self._gathered_candidates: list[tuple[int, str]] = []
        self._gather_done_fut: asyncio.Future[None] | None = None
        self._disconnect_timer: asyncio.TimerHandle | None = None
        self._disconnect_emitted = False
        self._closed = False
        self._ingress_counter = 0
        self._egress_video_caps_size: tuple[int, int] | None = None
        self._used_egress_ssrcs: set[int] = set()
        self._video_egress_ssrc: int | None = None
        self._audio_egress_ssrc: int | None = None
        self._video_push_err_logged = False
        self._video_bitrate = self._settings.video_output_bitrate

    def _allocate_egress_ssrc(self) -> int:
        """Allocate a unique non-zero 32-bit RTP SSRC for an egress payloader/capsfilter.

        Pinning a deterministic non-zero SSRC on both the payloader and its `application/x-rtp`
        capsfilter before `create-answer` ensures `webrtcbin` announces the real primary SSRC in
        `a=ssrc-group:FID` / `a=ssrc:` lines instead of `0` (which otherwise causes browsers to
        treat incoming video RTP packets as an unsignaled SSRC and never paint them to `<video>`).
        """
        while True:
            ssrc = secrets.randbelow(0xFFFF_FFFE) + 1
            if ssrc not in self._used_egress_ssrcs:
                self._used_egress_ssrcs.add(ssrc)
                return ssrc

    def _schedule_coro(self, coro: Coroutine[Any, Any, None]) -> None:
        if self._closed:
            coro.close()
            return

        def _spawn() -> None:
            if self._closed:
                coro.close()
                return
            task = self._loop.create_task(coro)
            task.add_done_callback(self._log_task_exception)

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(_spawn)

    @staticmethod
    def _log_task_exception(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.debug("WebRTC callback task raised: %s", exc)

    def _compute_ingress_pts_us(self, sample: Any) -> int:
        gst = self._rt.Gst
        buf = sample.get_buffer()
        seg = sample.get_segment()
        if buf is not None and buf.pts != gst.CLOCK_TIME_NONE and seg is not None:
            running = seg.to_running_time(gst.Format.TIME, buf.pts)
            if running != gst.CLOCK_TIME_NONE:
                if self._pipeline_pts_origin_ns is None:
                    self._pipeline_pts_origin_ns = int(running)
                rel_ns = max(0, int(running) - self._pipeline_pts_origin_ns)
                return rel_ns // 1_000
        return max(0, (time.monotonic_ns() - self._session_t0_ns) // 1_000)

    def _configure_ice_servers(self, webrtc: Any, ice_servers: list[IceServerConfig]) -> None:
        set_enum_property_any(webrtc, "bundle-policy", ("max-bundle", 3))
        if self._settings.webrtc_ice_transport_policy == "relay":
            set_enum_property_any(webrtc, "ice-transport-policy", ("relay", 1))
        else:
            set_enum_property_any(webrtc, "ice-transport-policy", ("all", 0))

        stun_set = False
        for server in ice_servers:
            for raw_url in server.urls:
                lower = raw_url.strip().lower()
                if lower.startswith("stun:"):
                    if not stun_set:
                        set_if_property(webrtc, "stun-server", format_stun_uri(raw_url))
                        stun_set = True
                elif lower.startswith(("turn:", "turns:")):
                    turn_uri = format_turn_uri(raw_url, server.username, server.credential)
                    try:
                        added = webrtc.emit("add-turn-server", turn_uri)
                        if not added:
                            logger.warning(
                                "webrtcbin add-turn-server returned False for %s", raw_url
                            )
                    except Exception as exc:
                        logger.warning("Failed to add TURN server %s: %s", raw_url, exc)

    def _attach_video_egress(
        self,
        pipeline: Any,
        webrtc: Any,
        *,
        codec: str,
        payload_type: int,
        width: int,
        height: int,
        fps: int,
        bitrate: int,
        h264_profile: str = "constrained-baseline",
    ) -> None:
        gst = self._rt.Gst
        appsrc = gst.ElementFactory.make("appsrc", "video-egress-src")
        if appsrc is None:
            raise RuntimeError("GStreamer element 'appsrc' is unavailable.")
        appsrc.set_property("is-live", True)
        appsrc.set_property("format", gst.Format.TIME)
        appsrc.set_property("do-timestamp", False)
        appsrc.set_property("block", False)
        set_if_property(appsrc, "max-bytes", 16 * 1024 * 1024)
        set_if_property(appsrc, "leaky-type", 2)  # downstream drop oldest on congestion

        raw_caps = gst.Caps.from_string(
            f"video/x-raw,format=I420,width={width},height={height},framerate={fps}/1,colorimetry=bt709"
        )
        appsrc.set_property("caps", raw_caps)
        self._egress_video_caps_size = (width, height)

        use_nvenc = self._settings.video_use_nvenc and self._settings.backend == "gpu"
        enc, enc_name = create_video_encoder(
            gst,
            codec=codec,
            use_nvenc=use_nvenc,
            bitrate_bps=bitrate,
            fps=fps,
            h264_profile=h264_profile,
        )
        self._video_encoder = enc
        self._video_encoder_name = enc_name

        video_ssrc = self._allocate_egress_ssrc()
        self._video_egress_ssrc = video_ssrc

        elems: list[Any] = [appsrc, enc]
        if codec == "VP8":
            pay = gst.ElementFactory.make("rtpvp8pay", "video-pay")
            if pay is None:
                raise RuntimeError("GStreamer element 'rtpvp8pay' is unavailable.")
            set_if_property(pay, "pt", payload_type)
            set_if_property(pay, "ssrc", video_ssrc)
            set_if_property(pay, "picture-id-mode", 1)
            rtp_caps = gst.ElementFactory.make("capsfilter", "video-rtp-caps")
            rtp_caps.set_property(
                "caps",
                gst.Caps.from_string(
                    f"application/x-rtp,media=video,encoding-name=VP8,payload={payload_type},clock-rate=90000,ssrc=(uint){video_ssrc}"
                ),
            )
            elems.extend([pay, rtp_caps])
        else:
            h264_caps = gst.ElementFactory.make("capsfilter", "video-h264-caps")
            h264_caps.set_property(
                "caps",
                gst.Caps.from_string(
                    f"video/x-h264,profile={h264_profile},stream-format=byte-stream,alignment=au"
                ),
            )
            parser = gst.ElementFactory.make("h264parse", "video-parse")
            if parser is None:
                raise RuntimeError("GStreamer element 'h264parse' is unavailable.")
            set_if_property(parser, "config-interval", -1)
            pay = gst.ElementFactory.make("rtph264pay", "video-pay")
            if pay is None:
                raise RuntimeError("GStreamer element 'rtph264pay' is unavailable.")
            set_if_property(pay, "pt", payload_type)
            set_if_property(pay, "ssrc", video_ssrc)
            set_if_property(pay, "config-interval", -1)
            set_enum_property_any(pay, "aggregate-mode", ("zero-latency", 1))
            rtp_caps = gst.ElementFactory.make("capsfilter", "video-rtp-caps")
            rtp_caps.set_property(
                "caps",
                gst.Caps.from_string(
                    f"application/x-rtp,media=video,encoding-name=H264,payload={payload_type},clock-rate=90000,packetization-mode=(string)1,ssrc=(uint){video_ssrc}"
                ),
            )
            elems.extend([h264_caps, parser, pay, rtp_caps])

        # Never make the post-payloader queue leaky or small-buffer-capped: a single H.264
        # keyframe expands into 20-80 RTP packet buffers, so dropping individual RTP packets
        # corrupts every frame before it reaches webrtcbin. Frame-level dropping happens
        # upstream at appsrc (1 buffer = 1 raw I420 frame).
        queue = gst.ElementFactory.make("queue", "video-egress-q")
        set_if_property(queue, "max-size-buffers", 0)
        set_if_property(queue, "max-size-time", 200_000_000)
        set_if_property(queue, "max-size-bytes", 4 * 1024 * 1024)
        set_if_property(queue, "leaky", 0)
        elems.append(queue)

        for elem in elems:
            pipeline.add(elem)
        for prev, nxt in itertools.pairwise(elems):
            if not prev.link(nxt):
                raise RuntimeError(f"Failed linking {prev.name} -> {nxt.name}")

        sink_pad = webrtc.request_pad_simple("sink_%u")
        if sink_pad is None:
            raise RuntimeError("Failed requesting video sink pad on webrtcbin.")
        src_pad = queue.get_static_pad("src")
        if src_pad.link(sink_pad) != gst.PadLinkReturn.OK:
            raise RuntimeError("Failed linking video egress queue to webrtcbin.")

        self._video_appsrc = appsrc

    def _attach_audio_egress(
        self,
        pipeline: Any,
        webrtc: Any,
        *,
        payload_type: int,
        sample_rate: int,
    ) -> None:
        gst = self._rt.Gst
        appsrc = gst.ElementFactory.make("appsrc", "audio-egress-src")
        if appsrc is None:
            raise RuntimeError("GStreamer element 'appsrc' is unavailable.")
        appsrc.set_property("is-live", True)
        appsrc.set_property("format", gst.Format.TIME)
        appsrc.set_property("do-timestamp", False)
        appsrc.set_property("block", False)
        set_if_property(appsrc, "max-bytes", 2 * 1024 * 1024)

        in_caps = gst.Caps.from_string(
            f"audio/x-raw,format=F32LE,layout=interleaved,rate={sample_rate},channels=1"
        )
        appsrc.set_property("caps", in_caps)

        conv = gst.ElementFactory.make("audioconvert", "audio-egress-conv")
        resample = gst.ElementFactory.make("audioresample", "audio-egress-res")
        opus_caps = gst.ElementFactory.make("capsfilter", "audio-opus-in-caps")
        opus_caps.set_property(
            "caps",
            gst.Caps.from_string("audio/x-raw,rate=48000,channels=1"),
        )
        opusenc = gst.ElementFactory.make("opusenc", "audio-enc")
        if opusenc is None:
            raise RuntimeError("GStreamer element 'opusenc' is unavailable.")
        set_if_property(opusenc, "bitrate", self._settings.webrtc_audio_bitrate)
        set_if_property(opusenc, "inband-fec", True)
        set_if_property(opusenc, "packet-loss-percentage", self._settings.webrtc_opus_fec_loss_pct)
        frame_ms = int(self._settings.webrtc_opus_frame_size_ms)
        set_enum_property_any(opusenc, "frame-size", (str(frame_ms), frame_ms))
        set_enum_property_any(opusenc, "audio-type", ("generic", 2049))
        set_enum_property_any(opusenc, "bandwidth", ("fullband", 1105))
        self._audio_encoder = opusenc

        audio_ssrc = self._allocate_egress_ssrc()
        self._audio_egress_ssrc = audio_ssrc

        pay = gst.ElementFactory.make("rtpopuspay", "audio-pay")
        if pay is None:
            raise RuntimeError("GStreamer element 'rtpopuspay' is unavailable.")
        set_if_property(pay, "pt", payload_type)
        set_if_property(pay, "ssrc", audio_ssrc)

        rtp_caps = gst.ElementFactory.make("capsfilter", "audio-rtp-caps")
        rtp_caps.set_property(
            "caps",
            gst.Caps.from_string(
                f"application/x-rtp,media=audio,encoding-name=OPUS,payload={payload_type},clock-rate=48000,ssrc=(uint){audio_ssrc}"
            ),
        )
        queue = gst.ElementFactory.make("queue", "audio-egress-q")
        set_if_property(queue, "max-size-buffers", 32)
        set_if_property(queue, "max-size-time", 0)
        set_if_property(queue, "max-size-bytes", 0)

        elems = [appsrc, conv, resample, opus_caps, opusenc, pay, rtp_caps, queue]
        for elem in elems:
            if elem is None:
                raise RuntimeError("Missing required GStreamer audio egress element.")
            pipeline.add(elem)
        for prev, nxt in itertools.pairwise(elems):
            if not prev.link(nxt):
                raise RuntimeError(f"Failed linking {prev.name} -> {nxt.name}")

        sink_pad = webrtc.request_pad_simple("sink_%u")
        if sink_pad is None:
            raise RuntimeError("Failed requesting audio sink pad on webrtcbin.")
        src_pad = queue.get_static_pad("src")
        if src_pad.link(sink_pad) != gst.PadLinkReturn.OK:
            raise RuntimeError("Failed linking audio egress queue to webrtcbin.")

        self._audio_appsrc = appsrc

    def _on_pad_added(self, _webrtc: Any, pad: Any) -> None:
        gst = self._rt.Gst
        if self._closed or self._pipeline is None:
            return
        if pad.get_direction() != gst.PadDirection.SRC:
            return
        caps = pad.get_current_caps() or pad.query_caps(None)
        if caps is None or caps.is_empty():
            return
        struct = caps.get_structure(0)
        media = struct.get_string("media")
        encoding = (struct.get_string("encoding-name") or "").upper()
        self._ingress_counter += 1
        tag = f"in{self._ingress_counter}"

        if media == "video" and self._enable_video:
            self._wire_video_ingress(pad, encoding, tag)
        elif media == "audio" and self._enable_audio:
            self._wire_audio_ingress(pad, encoding, tag)
        else:
            fakesink = gst.ElementFactory.make("fakesink", f"drop-{tag}")
            if fakesink is not None:
                self._pipeline.add(fakesink)
                fakesink.sync_state_with_parent()
                pad.link(fakesink.get_static_pad("sink"))

    def _wire_video_ingress(self, pad: Any, encoding: str, tag: str) -> None:
        gst = self._rt.Gst
        pipeline = self._pipeline
        if pipeline is None:
            return

        elems: list[Any] = []
        if encoding == "H264":
            depay = gst.ElementFactory.make("rtph264depay", f"vdepay-{tag}")
            parser = gst.ElementFactory.make("h264parse", f"vparse-{tag}")
            use_nvdec = self._settings.video_use_nvenc and self._settings.backend == "gpu"
            dec, _ = create_h264_decoder(gst, use_nvdec=use_nvdec)
            elems.extend([depay, parser, dec])
        elif encoding == "VP8":
            depay = gst.ElementFactory.make("rtpvp8depay", f"vdepay-{tag}")
            dec = gst.ElementFactory.make("vp8dec", f"vdec-{tag}")
            elems.extend([depay, dec])
        elif encoding == "VP9":
            depay = gst.ElementFactory.make("rtpvp9depay", f"vdepay-{tag}")
            dec = gst.ElementFactory.make("vp9dec", f"vdec-{tag}")
            elems.extend([depay, dec])
        else:
            logger.warning("Unsupported incoming video encoding %r; dropping track.", encoding)
            return

        w_in, h_in = self._video_in_size
        conv = gst.ElementFactory.make("videoconvert", f"vconv-{tag}")
        crop = gst.ElementFactory.make("aspectratiocrop", f"vcrop-{tag}")
        scale = gst.ElementFactory.make("videoscale", f"vscale-{tag}")
        capsf = gst.ElementFactory.make("capsfilter", f"vcaps-{tag}")
        appsink = gst.ElementFactory.make("appsink", f"vsink-{tag}")
        if any(e is None for e in [*elems, conv, scale, capsf, appsink]):
            logger.error("Failed creating GStreamer video ingress elements for %s", encoding)
            return

        set_enum_property_any(scale, "method", ("lanczos", 3))

        if crop is not None:
            gst.util_set_object_arg(crop, "aspect-ratio", f"{w_in}/{h_in}")
            elems.extend([conv, crop, scale, capsf, appsink])
        else:
            elems.extend([conv, scale, capsf, appsink])

        capsf.set_property(
            "caps",
            gst.Caps.from_string(
                f"video/x-raw,format=I420,width={w_in},height={h_in},colorimetry=bt709"
            ),
        )
        appsink.set_property("emit-signals", True)
        appsink.set_property("sync", False)
        appsink.set_property("drop", True)
        appsink.set_property("max-buffers", 2)
        appsink.connect("new-sample", self._on_video_sample)

        for elem in elems:
            pipeline.add(elem)
        for prev, nxt in itertools.pairwise(elems):
            if not prev.link(nxt):
                logger.error("Failed linking video ingress %s -> %s", prev.name, nxt.name)
                return
        for elem in elems:
            elem.sync_state_with_parent()

        ret = pad.link(elems[0].get_static_pad("sink"))
        if ret != gst.PadLinkReturn.OK:
            logger.error("Failed linking webrtcbin video src pad (%s): %s", encoding, ret)
        else:
            logger.info(
                "Linked incoming WebRTC video track (%s -> I420 %dx%d)", encoding, w_in, h_in
            )

    def _wire_audio_ingress(self, pad: Any, encoding: str, tag: str) -> None:
        gst = self._rt.Gst
        pipeline = self._pipeline
        if pipeline is None:
            return

        if encoding != "OPUS":
            logger.warning("Unsupported incoming audio encoding %r; expected OPUS.", encoding)
            return

        depay = gst.ElementFactory.make("rtpopusdepay", f"adepay-{tag}")
        dec = gst.ElementFactory.make("opusdec", f"adec-{tag}")
        conv = gst.ElementFactory.make("audioconvert", f"aconv-{tag}")
        resample = gst.ElementFactory.make("audioresample", f"ares-{tag}")
        capsf = gst.ElementFactory.make("capsfilter", f"acaps-{tag}")
        appsink = gst.ElementFactory.make("appsink", f"asink-{tag}")
        elems = [depay, dec, conv, resample, capsf, appsink]
        if any(e is None for e in elems):
            logger.error("Failed creating GStreamer audio ingress elements.")
            return

        set_if_property(dec, "plc", True)
        set_if_property(dec, "use-inband-fec", True)
        capsf.set_property(
            "caps",
            gst.Caps.from_string(
                f"audio/x-raw,format=F32LE,layout=interleaved,rate={self._audio_in_sample_rate},channels=1"
            ),
        )
        appsink.set_property("emit-signals", True)
        appsink.set_property("sync", False)
        appsink.set_property("drop", True)
        appsink.set_property("max-buffers", 16)
        appsink.connect("new-sample", self._on_audio_sample)

        for elem in elems:
            pipeline.add(elem)
        for prev, nxt in itertools.pairwise(elems):
            if not prev.link(nxt):
                logger.error("Failed linking audio ingress %s -> %s", prev.name, nxt.name)
                return
        for elem in elems:
            elem.sync_state_with_parent()

        ret = pad.link(depay.get_static_pad("sink"))
        if ret != gst.PadLinkReturn.OK:
            logger.error("Failed linking webrtcbin audio src pad: %s", ret)
        else:
            logger.info(
                "Linked incoming WebRTC audio track (OPUS -> F32LE %dHz)",
                self._audio_in_sample_rate,
            )

    def _on_video_sample(self, sink: Any) -> Any:
        gst = self._rt.Gst
        sample = sink.emit("pull-sample")
        if sample is None or self._closed:
            return gst.FlowReturn.OK
        extracted = extract_i420_from_sample(sample, gst, self._rt.GstVideo)
        if extracted is None:
            return gst.FlowReturn.OK
        i420, w, h = extracted
        pts_us = self._compute_ingress_pts_us(sample)
        self._video_in_seq += 1
        frame = VideoFrameIn(
            i420=i420,
            width=w,
            height=h,
            seq=self._video_in_seq,
            pts_us=pts_us,
            flags=FrameFlags.NONE,
        )
        self._schedule_coro(self._callbacks.on_video_frame(frame))
        return gst.FlowReturn.OK

    def _on_audio_sample(self, sink: Any) -> Any:
        gst = self._rt.Gst
        sample = sink.emit("pull-sample")
        if sample is None or self._closed:
            return gst.FlowReturn.OK
        buf = sample.get_buffer()
        if buf is None:
            return gst.FlowReturn.OK
        ok, map_info = buf.map(gst.MapFlags.READ)
        if not ok:
            return gst.FlowReturn.OK
        try:
            samples = np.frombuffer(map_info.data, dtype="<f4").copy()
        finally:
            buf.unmap(map_info)
        if samples.size == 0:
            return gst.FlowReturn.OK
        samples = np.clip(np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        pts_us = self._compute_ingress_pts_us(sample)
        self._audio_in_seq += 1
        chunk = AudioChunkIn(
            samples=samples,
            sample_rate=self._audio_in_sample_rate,
            seq=self._audio_in_seq,
            pts_us=pts_us,
            flags=FrameFlags.NONE,
        )
        self._schedule_coro(self._callbacks.on_audio_chunk(chunk))
        return gst.FlowReturn.OK

    def _on_data_channel(self, _webrtc: Any, channel: Any) -> None:
        label = channel.get_property("label")
        logger.info("WebRTC DataChannel attached (peer=%s, label=%s)", self.peer_id[:8], label)
        if label != "control" and self._control_dc is not None:
            return
        self._control_dc = channel
        channel.connect("on-open", self._on_dc_open)
        channel.connect("on-close", self._on_dc_close)
        channel.connect("on-error", self._on_dc_error)
        channel.connect("on-message-string", self._on_dc_message_string)
        # If the channel is already open when the signal arrives
        ready_state = channel.get_property("ready-state")
        if ready_state == self._rt.GstWebRTC.WebRTCDataChannelState.OPEN:
            self._on_dc_open(channel)

    def _on_dc_open(self, channel: Any) -> None:
        with self._dc_lock:
            if self._dc_open:
                return
            self._dc_open = True
            pending = list(self._dc_pending)
            self._dc_pending.clear()
        for raw in pending:
            with contextlib.suppress(Exception):
                channel.emit("send-string", raw)
        self._schedule_coro(self._callbacks.on_control_open())

    def _on_dc_close(self, _channel: Any) -> None:
        with self._dc_lock:
            self._dc_open = False

    def _on_dc_error(self, _channel: Any, error: Any) -> None:
        logger.warning("WebRTC DataChannel error (peer=%s): %s", self.peer_id[:8], error)

    def _on_dc_message_string(self, _channel: Any, text: str) -> None:
        if self._closed:
            return
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            self._schedule_coro(
                self.send_control({"type": "error", "code": "bad_json", "message": "Invalid JSON."})
            )
            return
        if not isinstance(payload, dict):
            self._schedule_coro(
                self.send_control(
                    {"type": "error", "code": "bad_json", "message": "Expected JSON object."}
                )
            )
            return
        self._schedule_coro(self._callbacks.on_control_message(payload))

    def _on_ice_candidate(self, _webrtc: Any, mline_index: int, candidate: str) -> None:
        if candidate:
            with self._ice_candidates_lock:
                self._gathered_candidates.append((int(mline_index), str(candidate)))

    def _on_ice_gathering_state(self, webrtc: Any, _pspec: Any) -> None:
        state = webrtc.get_property("ice-gathering-state")
        if state == self._rt.GstWebRTC.WebRTCICEGatheringState.COMPLETE:
            fut = self._gather_done_fut
            if fut is not None and not fut.done():
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(fut.set_result, None)

    def _trigger_disconnect(self, reason: str) -> None:
        if self._closed or self._disconnect_emitted:
            return
        self._disconnect_emitted = True
        self._schedule_coro(self._callbacks.on_disconnected(reason))

    def _on_ice_connection_state(self, webrtc: Any, _pspec: Any) -> None:
        state = webrtc.get_property("ice-connection-state")
        ice_enum = self._rt.GstWebRTC.WebRTCICEConnectionState
        logger.info("ICE connection state (peer=%s): %s", self.peer_id[:8], state.value_nick)

        def _update() -> None:
            if self._closed:
                return
            if state in (ice_enum.CONNECTED, ice_enum.COMPLETED):
                if self._disconnect_timer is not None:
                    self._disconnect_timer.cancel()
                    self._disconnect_timer = None
                self.request_keyframe()
            elif state == ice_enum.DISCONNECTED:
                if self._disconnect_timer is None:
                    self._disconnect_timer = self._loop.call_later(
                        self._settings.webrtc_disconnect_grace_s,
                        lambda: self._trigger_disconnect("ice_disconnected_timeout"),
                    )
            elif state in (ice_enum.FAILED, ice_enum.CLOSED):
                if self._disconnect_timer is not None:
                    self._disconnect_timer.cancel()
                    self._disconnect_timer = None
                self._trigger_disconnect(f"ice_{state.value_nick}")

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(_update)

    def _on_bus_message(self, _bus: Any, message: Any) -> None:
        if self._closed:
            return
        gst = self._rt.Gst
        if message.type == gst.MessageType.ERROR:
            err, debug = message.parse_error()
            logger.error(
                "GStreamer pipeline error (peer=%s): %s (%s)", self.peer_id[:8], err, debug
            )
            self._trigger_disconnect("gst_pipeline_error")
        elif message.type == gst.MessageType.EOS:
            logger.info("GStreamer pipeline EOS (peer=%s)", self.peer_id[:8])

    async def accept_offer(
        self,
        sdp: str,
        *,
        ice_servers: list[IceServerConfig],
        enable_video: bool,
        enable_audio: bool,
        video_in_size: tuple[int, int],
        video_out_size: tuple[int, int],
        video_fps: int,
        video_bitrate: int,
        audio_in_sample_rate: int,
        audio_out_sample_rate: int,
    ) -> str:
        gst = self._rt.Gst
        gst_sdp = self._rt.GstSdp
        gst_webrtc = self._rt.GstWebRTC

        self._video_in_size = video_in_size
        self._video_out_size = video_out_size
        self._video_fps = video_fps
        self._video_bitrate = video_bitrate
        self._audio_in_sample_rate = audio_in_sample_rate
        self._audio_out_sample_rate = audio_out_sample_rate

        offer_info = parse_offer_sdp_codecs(sdp)
        self._enable_video = enable_video and offer_info.has_video
        self._enable_audio = enable_audio and offer_info.has_audio

        pipeline = gst.Pipeline.new(f"metamorph-webrtc-{self.peer_id[:8]}")
        webrtc = gst.ElementFactory.make("webrtcbin", "webrtcbin")
        if pipeline is None or webrtc is None:
            raise RuntimeError("Failed creating GStreamer pipeline or webrtcbin.")

        self._configure_ice_servers(webrtc, ice_servers)
        set_if_property(webrtc, "latency", self._settings.webrtc_jitter_buffer_ms)
        set_if_property(webrtc, "reuse-source-pads", True)
        pipeline.add(webrtc)

        # Link egress branches in the exact m-line order of the browser's offer SDP
        # so webrtcbin binds each egress RTP stream to the matching sendrecv transceiver.
        for media in offer_info.media_order:
            if media == "video" and self._enable_video:
                self._attach_video_egress(
                    pipeline,
                    webrtc,
                    codec=offer_info.video_codec,
                    payload_type=offer_info.video_pt,
                    width=video_out_size[0],
                    height=video_out_size[1],
                    fps=video_fps,
                    bitrate=video_bitrate,
                    h264_profile=offer_info.video_h264_profile,
                )
            elif media == "audio" and self._enable_audio:
                self._attach_audio_egress(
                    pipeline,
                    webrtc,
                    payload_type=offer_info.audio_pt,
                    sample_rate=audio_out_sample_rate,
                )

        webrtc.connect("pad-added", self._on_pad_added)
        webrtc.connect("on-data-channel", self._on_data_channel)
        webrtc.connect("on-ice-candidate", self._on_ice_candidate)
        webrtc.connect("notify::ice-gathering-state", self._on_ice_gathering_state)
        webrtc.connect("notify::ice-connection-state", self._on_ice_connection_state)

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        self._pipeline = pipeline
        self._webrtc = webrtc
        self._gather_done_fut = self._loop.create_future()

        ret = pipeline.set_state(gst.State.PLAYING)
        if ret == gst.StateChangeReturn.FAILURE:
            await self.close()
            raise RuntimeError("Failed transitioning GStreamer WebRTC pipeline to PLAYING.")

        # 1) Parse and set remote SDP offer
        res, sdp_msg = gst_sdp.SDPMessage.new_from_text(sdp)
        if res != gst_sdp.SDPResult.OK:
            await self.close()
            raise ValueError("Invalid SDP offer text.")
        offer_desc = gst_webrtc.WebRTCSessionDescription.new(
            gst_webrtc.WebRTCSDPType.OFFER, sdp_msg
        )

        remote_set_fut: asyncio.Future[None] = self._loop.create_future()

        def _on_remote_set(promise: Any, _user_data: Any) -> None:
            reply = promise.get_reply()
            err_msg = self._extract_promise_error(reply)
            if not remote_set_fut.done():
                with contextlib.suppress(RuntimeError):
                    if err_msg is not None:
                        self._loop.call_soon_threadsafe(
                            remote_set_fut.set_exception,
                            RuntimeError(f"webrtcbin set-remote-description failed: {err_msg}"),
                        )
                    else:
                        self._loop.call_soon_threadsafe(remote_set_fut.set_result, None)

        promise_remote = gst.Promise.new_with_change_func(_on_remote_set, None)
        webrtc.emit("set-remote-description", offer_desc, promise_remote)
        await asyncio.wait_for(remote_set_fut, timeout=5.0)

        self._enable_transceiver_nack(webrtc)

        # 2) Create SDP answer
        answer_fut: asyncio.Future[Any] = self._loop.create_future()

        def _on_answer_created(promise: Any, _user_data: Any) -> None:
            reply = promise.get_reply()
            if reply is None:
                err = RuntimeError("webrtcbin create-answer returned empty reply.")
                if not answer_fut.done():
                    with contextlib.suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(answer_fut.set_exception, err)
                return
            err_msg = self._extract_promise_error(reply)
            if err_msg is not None:
                err = RuntimeError(f"webrtcbin create-answer failed: {err_msg}")
                if not answer_fut.done():
                    with contextlib.suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(answer_fut.set_exception, err)
                return
            ans = reply.get_value("answer")
            if ans is None:
                err = RuntimeError("webrtcbin create-answer reply missing 'answer'.")
                if not answer_fut.done():
                    with contextlib.suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(answer_fut.set_exception, err)
                return
            # `reply.get_value("answer")` returns a borrowed pointer owned by `promise`;
            # deep-copy it before the callback returns and GStreamer frees the promise.
            ans_copy = ans.copy() if hasattr(ans, "copy") else ans
            if not answer_fut.done():
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(answer_fut.set_result, ans_copy)

        promise_ans = gst.Promise.new_with_change_func(_on_answer_created, None)
        webrtc.emit("create-answer", None, promise_ans)
        answer_desc = await asyncio.wait_for(answer_fut, timeout=5.0)

        # 3) Set local SDP answer (starts ICE gathering)
        local_set_fut: asyncio.Future[None] = self._loop.create_future()

        def _on_local_set(promise: Any, _user_data: Any) -> None:
            reply = promise.get_reply()
            err_msg = self._extract_promise_error(reply)
            if not local_set_fut.done():
                with contextlib.suppress(RuntimeError):
                    if err_msg is not None:
                        self._loop.call_soon_threadsafe(
                            local_set_fut.set_exception,
                            RuntimeError(f"webrtcbin set-local-description failed: {err_msg}"),
                        )
                    else:
                        self._loop.call_soon_threadsafe(local_set_fut.set_result, None)

        promise_local = gst.Promise.new_with_change_func(_on_local_set, None)
        webrtc.emit("set-local-description", answer_desc, promise_local)
        await asyncio.wait_for(local_set_fut, timeout=5.0)

        # 4) Wait briefly for ICE gathering (STUN + TURN relay candidates) to finish
        if (
            webrtc.get_property("ice-gathering-state")
            != gst_webrtc.WebRTCICEGatheringState.COMPLETE
        ):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._gather_done_fut,
                    timeout=self._settings.webrtc_ice_gather_timeout_s,
                )

        local_desc = webrtc.get_property("local-description")
        base_sdp = local_desc.sdp.as_text() if local_desc is not None else answer_desc.sdp.as_text()
        with self._ice_candidates_lock:
            candidates = list(self._gathered_candidates)
        answer_sdp = embed_ice_candidates_in_sdp(base_sdp, candidates)
        if self._enable_audio:
            answer_sdp = apply_opus_ptime_to_sdp(
                answer_sdp, int(self._settings.webrtc_opus_frame_size_ms)
            )
        if self._enable_video:
            min_kbps = max(250, min(1000, self._settings.webrtc_min_video_bitrate // 1000))
            start_kbps = max(min_kbps, min(2500, self._video_bitrate // 2000))
            answer_sdp = apply_video_bitrate_to_sdp(
                answer_sdp, start_kbps=start_kbps, min_kbps=min_kbps
            )
        return answer_sdp

    async def add_ice_candidate(self, sdp_mline_index: int, candidate: str) -> None:
        if self._closed or self._webrtc is None or not candidate.strip():
            return
        self._webrtc.emit("add-ice-candidate", int(sdp_mline_index), candidate.strip())

    async def send_control(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        raw = json.dumps(payload, separators=(",", ":"))
        with self._dc_lock:
            if not self._dc_open or self._control_dc is None:
                if len(self._dc_pending) < 64:
                    self._dc_pending.append(raw)
                return
            dc = self._control_dc
        with contextlib.suppress(Exception):
            dc.emit("send-string", raw)

    async def push_video(self, frame: VideoFrameOut, pts_ns: int, duration_ns: int) -> None:
        if self._closed or self._video_appsrc is None:
            return
        gst = self._rt.Gst
        if self._egress_video_caps_size != (frame.width, frame.height):
            new_caps = gst.Caps.from_string(
                f"video/x-raw,format=I420,width={frame.width},height={frame.height},framerate={self._video_fps}/1,colorimetry=bt709"
            )
            self._video_appsrc.set_property("caps", new_caps)
            self._egress_video_caps_size = (frame.width, frame.height)
        buf = make_i420_gst_buffer(
            gst,
            self._rt.GstVideo,
            frame.i420,
            frame.width,
            frame.height,
            pts_ns,
            duration_ns,
        )
        flow = self._video_appsrc.emit("push-buffer", buf)
        if flow != gst.FlowReturn.OK:
            if not self._video_push_err_logged:
                self._video_push_err_logged = True
                logger.warning(
                    "Video egress appsrc push-buffer returned %s (peer=%s, size=%dx%d)",
                    flow,
                    self.peer_id[:8],
                    frame.width,
                    frame.height,
                )
        elif self._video_push_err_logged:
            self._video_push_err_logged = False
        self._video_bitrate = self._settings.video_output_bitrate

    async def push_audio(
        self,
        samples: np.ndarray,
        sample_rate: int,
        pts_ns: int,
        duration_ns: int,
    ) -> None:
        if self._closed or self._audio_appsrc is None or samples.size == 0:
            return
        gst = self._rt.Gst
        raw = np.ascontiguousarray(samples, dtype="<f4").tobytes()
        buf = gst.Buffer.new_allocate(None, len(raw), None)
        buf.fill(0, raw)
        buf.pts = pts_ns
        buf.dts = pts_ns
        buf.duration = duration_ns
        self._audio_appsrc.emit("push-buffer", buf)

    @staticmethod
    def _extract_promise_error(reply: Any) -> str | None:
        if reply is None:
            return None
        try:
            if hasattr(reply, "has_field") and not reply.has_field("error"):
                return None
            err = reply.get_value("error")
        except Exception:
            return None
        if err is None:
            return None
        return str(getattr(err, "message", err))

    def _enable_transceiver_nack(self, webrtc: Any) -> None:
        """Enable RTCP NACK retransmission on all active `webrtcbin` transceivers."""
        count = 0
        try:
            trs = webrtc.emit("get-transceivers")
            if trs is not None and hasattr(trs, "len"):
                count = int(trs.len)
        except Exception:
            count = 8
        for idx in range(count):
            try:
                transceiver = webrtc.emit("get-transceiver", idx)
            except Exception:
                break
            if transceiver is None:
                break
            set_if_property(transceiver, "do-nack", True)

    def update_video_bitrate(self, bitrate_bps: int) -> None:
        if self._video_encoder is not None:
            update_encoder_bitrate(self._video_encoder, self._video_encoder_name, bitrate_bps)

    def update_audio_fec(self, loss_pct: int) -> None:
        if self._audio_encoder is not None:
            clamped = max(0, min(50, int(loss_pct)))
            set_if_property(self._audio_encoder, "packet-loss-percentage", clamped)

    def request_keyframe(self) -> None:
        if self._closed or self._video_encoder is None:
            return
        gst = self._rt.Gst
        gst_video = self._rt.GstVideo
        src_pad = self._video_encoder.get_static_pad("src")
        if src_pad is None:
            return
        with contextlib.suppress(Exception):
            event = gst_video.video_event_new_upstream_force_key_unit(gst.CLOCK_TIME_NONE, True, 0)
            src_pad.send_event(event)

    async def collect_network_feedback(self) -> NetworkFeedback | None:
        if self._closed or self._webrtc is None:
            return None
        gst = self._rt.Gst
        webrtc = self._webrtc
        stats_fut: asyncio.Future[list[dict[str, Any]]] = self._loop.create_future()

        def _on_stats(promise: Any, _user_data: Any) -> None:
            # Extract plain Python dicts synchronously while `promise` owns the GstStructure.
            reply = promise.get_reply()
            entries = extract_gst_stats_entries(reply)
            if not stats_fut.done():
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(stats_fut.set_result, entries)

        promise = gst.Promise.new_with_change_func(_on_stats, None)
        webrtc.emit("get-stats", None, promise)
        try:
            entries = await asyncio.wait_for(stats_fut, timeout=1.0)
        except TimeoutError:
            return None
        return parse_webrtc_stats_entries(entries)

    async def restart_ice(
        self,
        sdp: str,
        *,
        ice_servers: list[IceServerConfig],
    ) -> str:
        if self._closed or self._webrtc is None:
            raise RuntimeError("WebRTC peer is closed.")
        gst = self._rt.Gst
        gst_sdp = self._rt.GstSdp
        gst_webrtc = self._rt.GstWebRTC
        webrtc = self._webrtc

        if self._disconnect_timer is not None:
            self._disconnect_timer.cancel()
            self._disconnect_timer = None
        self._disconnect_emitted = False

        if ice_servers:
            self._configure_ice_servers(webrtc, ice_servers)

        with self._ice_candidates_lock:
            self._gathered_candidates.clear()
        self._gather_done_fut = self._loop.create_future()

        res, sdp_msg = gst_sdp.SDPMessage.new_from_text(sdp)
        if res != gst_sdp.SDPResult.OK:
            raise ValueError("Invalid ICE restart SDP offer text.")
        offer_desc = gst_webrtc.WebRTCSessionDescription.new(
            gst_webrtc.WebRTCSDPType.OFFER, sdp_msg
        )

        remote_set_fut: asyncio.Future[None] = self._loop.create_future()

        def _on_remote_set(promise: Any, _user_data: Any) -> None:
            reply = promise.get_reply()
            err_msg = self._extract_promise_error(reply)
            if not remote_set_fut.done():
                with contextlib.suppress(RuntimeError):
                    if err_msg is not None:
                        self._loop.call_soon_threadsafe(
                            remote_set_fut.set_exception,
                            RuntimeError(f"webrtcbin ICE restart set-remote failed: {err_msg}"),
                        )
                    else:
                        self._loop.call_soon_threadsafe(remote_set_fut.set_result, None)

        promise_remote = gst.Promise.new_with_change_func(_on_remote_set, None)
        webrtc.emit("set-remote-description", offer_desc, promise_remote)
        await asyncio.wait_for(remote_set_fut, timeout=5.0)
        self._enable_transceiver_nack(webrtc)

        answer_fut: asyncio.Future[Any] = self._loop.create_future()

        def _on_answer_created(promise: Any, _user_data: Any) -> None:
            reply = promise.get_reply()
            err_msg = self._extract_promise_error(reply)
            if err_msg is not None:
                err = RuntimeError(f"webrtcbin ICE restart create-answer failed: {err_msg}")
                if not answer_fut.done():
                    with contextlib.suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(answer_fut.set_exception, err)
                return
            ans = reply.get_value("answer") if reply is not None else None
            if ans is None:
                err = RuntimeError("webrtcbin ICE restart create-answer returned empty answer.")
                if not answer_fut.done():
                    with contextlib.suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(answer_fut.set_exception, err)
                return
            ans_copy = ans.copy() if hasattr(ans, "copy") else ans
            if not answer_fut.done():
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(answer_fut.set_result, ans_copy)

        promise_ans = gst.Promise.new_with_change_func(_on_answer_created, None)
        webrtc.emit("create-answer", None, promise_ans)
        answer_desc = await asyncio.wait_for(answer_fut, timeout=5.0)

        local_set_fut: asyncio.Future[None] = self._loop.create_future()

        def _on_local_set(promise: Any, _user_data: Any) -> None:
            reply = promise.get_reply()
            err_msg = self._extract_promise_error(reply)
            if not local_set_fut.done():
                with contextlib.suppress(RuntimeError):
                    if err_msg is not None:
                        self._loop.call_soon_threadsafe(
                            local_set_fut.set_exception,
                            RuntimeError(f"webrtcbin ICE restart set-local failed: {err_msg}"),
                        )
                    else:
                        self._loop.call_soon_threadsafe(local_set_fut.set_result, None)

        promise_local = gst.Promise.new_with_change_func(_on_local_set, None)
        webrtc.emit("set-local-description", answer_desc, promise_local)
        await asyncio.wait_for(local_set_fut, timeout=5.0)

        if (
            webrtc.get_property("ice-gathering-state")
            != gst_webrtc.WebRTCICEGatheringState.COMPLETE
        ):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._gather_done_fut,
                    timeout=self._settings.webrtc_ice_gather_timeout_s,
                )

        local_desc = webrtc.get_property("local-description")
        base_sdp = local_desc.sdp.as_text() if local_desc is not None else answer_desc.sdp.as_text()
        with self._ice_candidates_lock:
            candidates = list(self._gathered_candidates)
        self.request_keyframe()
        answer_sdp = embed_ice_candidates_in_sdp(base_sdp, candidates)
        if self._enable_audio:
            answer_sdp = apply_opus_ptime_to_sdp(
                answer_sdp, int(self._settings.webrtc_opus_frame_size_ms)
            )
        if self._enable_video:
            min_kbps = max(250, min(1000, self._settings.webrtc_min_video_bitrate // 1000))
            start_kbps = max(min_kbps, min(2500, self._video_bitrate // 2000))
            answer_sdp = apply_video_bitrate_to_sdp(
                answer_sdp, start_kbps=start_kbps, min_kbps=min_kbps
            )
        return answer_sdp

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._disconnect_timer is not None:
            self._disconnect_timer.cancel()
            self._disconnect_timer = None
        if self._gather_done_fut is not None and not self._gather_done_fut.done():
            self._gather_done_fut.set_result(None)

        dc = self._control_dc
        self._control_dc = None
        with self._dc_lock:
            self._dc_open = False
            self._dc_pending.clear()
        if dc is not None:
            with contextlib.suppress(Exception):
                dc.emit("close")

        pipeline = self._pipeline
        self._pipeline = None
        self._webrtc = None
        self._video_appsrc = None
        self._audio_appsrc = None
        self._video_encoder = None
        self._audio_encoder = None

        if pipeline is not None:
            gst = self._rt.Gst

            def _teardown() -> None:
                with contextlib.suppress(Exception):
                    bus = pipeline.get_bus()
                    if bus is not None:
                        bus.remove_signal_watch()
                with contextlib.suppress(Exception):
                    pipeline.set_state(gst.State.NULL)

            await asyncio.to_thread(_teardown)
