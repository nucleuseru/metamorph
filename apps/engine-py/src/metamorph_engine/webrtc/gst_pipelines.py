"""GStreamer ingress/egress bin and ICE server wiring helpers for WebRTC peers."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from metamorph_engine.server.protocol import IceServerConfig
from metamorph_engine.webrtc.codecs import (
    create_h264_decoder,
    create_video_encoder,
    format_stun_uri,
    format_turn_uri,
    set_enum_property_any,
    set_if_property,
)

logger = logging.getLogger("metamorph_engine.webrtc.gst_peer")


@dataclass(slots=True)
class VideoEgressHandles:
    appsrc: Any
    encoder: Any
    encoder_name: str
    ssrc: int
    caps_size: tuple[int, int]


@dataclass(slots=True)
class AudioEgressHandles:
    appsrc: Any
    encoder: Any
    ssrc: int


def configure_ice_servers(webrtc: Any, ice_servers: list[IceServerConfig]) -> None:
    """Configure STUN/TURN servers and bundle policy on a `webrtcbin` element."""
    set_enum_property_any(webrtc, "bundle-policy", ("max-bundle", 3))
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
                        logger.warning("webrtcbin add-turn-server returned False for %s", raw_url)
                except Exception as exc:
                    logger.warning("Failed to add TURN server %s: %s", raw_url, exc)


def attach_video_egress(
    gst: Any,
    pipeline: Any,
    webrtc: Any,
    *,
    codec: str,
    payload_type: int,
    width: int,
    height: int,
    fps: int,
    bitrate: int,
    use_nvenc: bool,
    ssrc: int,
    h264_profile: str = "constrained-baseline",
) -> VideoEgressHandles:
    """Construct and link the I420 -> encoder -> RTP payloader -> webrtcbin video egress chain."""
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

    enc, enc_name = create_video_encoder(
        gst,
        codec=codec,
        use_nvenc=use_nvenc,
        bitrate_bps=bitrate,
        fps=fps,
        h264_profile=h264_profile,
    )

    elems: list[Any] = [appsrc, enc]
    if codec == "VP8":
        pay = gst.ElementFactory.make("rtpvp8pay", "video-pay")
        if pay is None:
            raise RuntimeError("GStreamer element 'rtpvp8pay' is unavailable.")
        set_if_property(pay, "pt", payload_type)
        set_if_property(pay, "ssrc", ssrc)
        set_if_property(pay, "picture-id-mode", 1)
        rtp_caps = gst.ElementFactory.make("capsfilter", "video-rtp-caps")
        rtp_caps.set_property(
            "caps",
            gst.Caps.from_string(
                f"application/x-rtp,media=video,encoding-name=VP8,payload={payload_type},clock-rate=90000,ssrc=(uint){ssrc}"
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
        set_if_property(pay, "ssrc", ssrc)
        set_if_property(pay, "config-interval", -1)
        set_enum_property_any(pay, "aggregate-mode", ("zero-latency", 1))
        rtp_caps = gst.ElementFactory.make("capsfilter", "video-rtp-caps")
        rtp_caps.set_property(
            "caps",
            gst.Caps.from_string(
                f"application/x-rtp,media=video,encoding-name=H264,payload={payload_type},clock-rate=90000,packetization-mode=(string)1,ssrc=(uint){ssrc}"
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

    return VideoEgressHandles(
        appsrc=appsrc,
        encoder=enc,
        encoder_name=enc_name,
        ssrc=ssrc,
        caps_size=(width, height),
    )


def attach_audio_egress(
    gst: Any,
    pipeline: Any,
    webrtc: Any,
    *,
    payload_type: int,
    sample_rate: int,
    audio_bitrate: int,
    fec_loss_pct: int,
    frame_size_ms: int,
    ssrc: int,
) -> AudioEgressHandles:
    """Construct and link the F32LE -> Opus -> RTP -> webrtcbin audio egress chain."""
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
    set_if_property(opusenc, "bitrate", audio_bitrate)
    set_if_property(opusenc, "inband-fec", True)
    set_if_property(opusenc, "packet-loss-percentage", fec_loss_pct)
    set_enum_property_any(opusenc, "frame-size", (str(frame_size_ms), frame_size_ms))
    set_enum_property_any(opusenc, "audio-type", ("generic", 2049))
    set_enum_property_any(opusenc, "bandwidth", ("fullband", 1105))

    pay = gst.ElementFactory.make("rtpopuspay", "audio-pay")
    if pay is None:
        raise RuntimeError("GStreamer element 'rtpopuspay' is unavailable.")
    set_if_property(pay, "pt", payload_type)
    set_if_property(pay, "ssrc", ssrc)

    rtp_caps = gst.ElementFactory.make("capsfilter", "audio-rtp-caps")
    rtp_caps.set_property(
        "caps",
        gst.Caps.from_string(
            f"application/x-rtp,media=audio,encoding-name=OPUS,payload={payload_type},clock-rate=48000,ssrc=(uint){ssrc}"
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

    return AudioEgressHandles(appsrc=appsrc, encoder=opusenc, ssrc=ssrc)


def wire_video_ingress(
    gst: Any,
    pipeline: Any,
    pad: Any,
    *,
    encoding: str,
    tag: str,
    video_in_size: tuple[int, int],
    use_nvdec: bool,
    on_sample: Callable[[Any], Any],
) -> None:
    """Link an incoming webrtcbin RTP video pad to an I420 appsink."""
    elems: list[Any] = []
    if encoding == "H264":
        depay = gst.ElementFactory.make("rtph264depay", f"vdepay-{tag}")
        parser = gst.ElementFactory.make("h264parse", f"vparse-{tag}")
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

    w_in, h_in = video_in_size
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
    appsink.connect("new-sample", on_sample)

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
        logger.info("Linked incoming WebRTC video track (%s -> I420 %dx%d)", encoding, w_in, h_in)


def wire_audio_ingress(
    gst: Any,
    pipeline: Any,
    pad: Any,
    *,
    encoding: str,
    tag: str,
    audio_in_sample_rate: int,
    on_sample: Callable[[Any], Any],
) -> None:
    """Link an incoming webrtcbin RTP Opus audio pad to a mono F32LE appsink."""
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
            f"audio/x-raw,format=F32LE,layout=interleaved,rate={audio_in_sample_rate},channels=1"
        ),
    )
    appsink.set_property("emit-signals", True)
    appsink.set_property("sync", False)
    appsink.set_property("drop", True)
    appsink.set_property("max-buffers", 16)
    appsink.connect("new-sample", on_sample)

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
            audio_in_sample_rate,
        )
