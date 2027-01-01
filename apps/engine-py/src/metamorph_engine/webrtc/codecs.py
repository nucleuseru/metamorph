"""GStreamer WebRTC codec factories, SDP payload-type negotiation, and TURN URI encoding."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import numpy as np

logger = logging.getLogger("metamorph_engine.webrtc.codecs")


def format_stun_uri(raw_url: str) -> str:
    """Convert standard `stun:host:port` into GStreamer `stun://host:port` URI."""
    cleaned = raw_url.strip()
    if cleaned.startswith("stun://"):
        return cleaned
    if cleaned.startswith("stun:"):
        return f"stun://{cleaned[len('stun:') :]}"
    return f"stun://{cleaned}"


def format_turn_uri(
    raw_url: str,
    username: str | None = None,
    credential: str | None = None,
) -> str:
    """Convert ICE TURN URL + credentials into an RFC 3986 percent-encoded GStreamer URI.

    GStreamer's `webrtcbin` parses TURN URIs with `gst_uri_from_string()`. Coturn REST
    usernames (`<expiry>:<session>:<role>`) contain colons and Base64 HMAC passwords
    contain `/`, `+`, and `=`, all of which MUST be percent-encoded so URI parsing succeeds.
    """
    cleaned = raw_url.strip()
    if cleaned.startswith("turns://"):
        scheme = "turns"
        rest = cleaned[len("turns://") :]
    elif cleaned.startswith("turns:"):
        scheme = "turns"
        rest = cleaned[len("turns:") :]
    elif cleaned.startswith("turn://"):
        scheme = "turn"
        rest = cleaned[len("turn://") :]
    elif cleaned.startswith("turn:"):
        scheme = "turn"
        rest = cleaned[len("turn:") :]
    else:
        scheme = "turn"
        rest = cleaned

    # Strip any embedded userinfo if caller passed separate username/credential
    if "@" in rest and (username is not None or credential is not None):
        rest = rest.split("@", 1)[1]

    if username is not None and credential is not None:
        enc_user = quote(username, safe="")
        enc_pass = quote(credential, safe="")
        return f"{scheme}://{enc_user}:{enc_pass}@{rest}"
    if username is not None:
        enc_user = quote(username, safe="")
        return f"{scheme}://{enc_user}@{rest}"
    return f"{scheme}://{rest}"


@dataclass(frozen=True, slots=True)
class OfferMediaInfo:
    """Codec payload types and media presence parsed from a browser SDP offer."""

    has_video: bool
    has_audio: bool
    media_order: tuple[str, ...]
    video_codec: str  # "H264" or "VP8"
    video_pt: int
    audio_pt: int
    video_mid: str | None = None
    audio_mid: str | None = None
    video_h264_profile: str = "constrained-baseline"


_RTPMAP_RE = re.compile(r"^a=rtpmap:(\d+)\s+([A-Za-z0-9_-]+)/(\d+)(?:/(\d+))?")
_FMTP_RE = re.compile(r"^a=fmtp:(\d+)\s+(.+)$")


def embed_ice_candidates_in_sdp(
    sdp_text: str,
    candidates: list[tuple[int, str]],
) -> str:
    """Ensure gathered ICE candidates are embedded into their matching SDP `m=` sections.

    GStreamer `webrtcbin` emits candidates via `on-ice-candidate` without always appending
    them to `local-description.sdp`. Merging them guarantees complete non-trickle answers.
    """
    if not candidates:
        return sdp_text

    by_mline: dict[int, list[str]] = {}
    for mline_idx, raw_cand in candidates:
        cand = raw_cand.strip()
        if not cand:
            continue
        attr_line = cand if cand.startswith("a=") else f"a={cand}"
        bucket = by_mline.setdefault(mline_idx, [])
        if attr_line not in bucket:
            bucket.append(attr_line)

    if not by_mline:
        return sdp_text

    lines = sdp_text.replace("\r\n", "\n").split("\n")
    # Preserve trailing newline semantics
    had_trailing_nl = bool(lines and lines[-1] == "")
    if had_trailing_nl:
        lines = lines[:-1]

    out: list[str] = []
    cur_mline = -1
    cur_seen: set[str] = set()

    def _flush_cur() -> None:
        if cur_mline < 0:
            return
        for attr in by_mline.get(cur_mline, ()):
            if attr not in cur_seen:
                out.append(attr)

    for line in lines:
        if line.startswith("m="):
            _flush_cur()
            cur_mline += 1
            cur_seen = set()
            out.append(line)
        else:
            if cur_mline >= 0 and line.startswith("a=candidate:"):
                cur_seen.add(line)
            out.append(line)
    _flush_cur()

    joined = "\r\n".join(out)
    return f"{joined}\r\n" if had_trailing_nl else joined


def apply_opus_ptime_to_sdp(sdp_text: str, ptime_ms: int) -> str:
    """Annotate the audio m-line and Opus `a=fmtp` with low-latency `ptime`/`minptime`."""
    if ptime_ms <= 0 or "m=audio" not in sdp_text:
        return sdp_text

    lines = sdp_text.replace("\r\n", "\n").split("\n")
    had_trailing_nl = bool(lines and lines[-1] == "")
    if had_trailing_nl:
        lines = lines[:-1]

    # Split into session header + per-m-line sections
    sections: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if line.startswith("m=") and cur:
            sections.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        sections.append(cur)

    maxptime_ms = max(20, ptime_ms)
    updated_lines: list[str] = []
    for sec in sections:
        if not sec or not sec[0].startswith("m=audio "):
            updated_lines.extend(sec)
            continue

        opus_pts: set[int] = set()
        for line in sec[1:]:
            m_rtp = _RTPMAP_RE.match(line)
            if m_rtp and m_rtp.group(2).upper() == "OPUS":
                opus_pts.add(int(m_rtp.group(1)))

        if not opus_pts:
            updated_lines.extend(sec)
            continue

        new_sec: list[str] = []
        seen_ptime = False
        seen_maxptime = False
        fmtp_seen_pts: set[int] = set()
        for line in sec:
            if line.startswith("a=ptime:"):
                new_sec.append(f"a=ptime:{ptime_ms}")
                seen_ptime = True
                continue
            if line.startswith("a=maxptime:"):
                new_sec.append(f"a=maxptime:{maxptime_ms}")
                seen_maxptime = True
                continue
            m_fmtp = _FMTP_RE.match(line)
            if m_fmtp and int(m_fmtp.group(1)) in opus_pts:
                pt = int(m_fmtp.group(1))
                fmtp_seen_pts.add(pt)
                raw_params = [p.strip() for p in m_fmtp.group(2).split(";") if p.strip()]
                filtered = [p for p in raw_params if not p.lower().startswith("minptime=")]
                filtered.insert(0, f"minptime={ptime_ms}")
                if not any(p.lower().startswith("useinbandfec=") for p in filtered):
                    filtered.append("useinbandfec=1")
                new_sec.append(f"a=fmtp:{pt} {';'.join(filtered)}")
                continue
            new_sec.append(line)

        for pt in sorted(opus_pts - fmtp_seen_pts):
            new_sec.append(f"a=fmtp:{pt} minptime={ptime_ms};useinbandfec=1")
        if not seen_ptime:
            new_sec.append(f"a=ptime:{ptime_ms}")
        if not seen_maxptime:
            new_sec.append(f"a=maxptime:{maxptime_ms}")
        updated_lines.extend(new_sec)

    joined = "\r\n".join(updated_lines)
    return f"{joined}\r\n" if had_trailing_nl else joined


def apply_video_bitrate_to_sdp(
    sdp_text: str,
    *,
    start_kbps: int = 2500,
    min_kbps: int = 1000,
) -> str:
    """Annotate H.264/VP8 video `a=fmtp` lines with Google WebRTC start/min bitrate hints."""
    if start_kbps <= 0 or "m=video" not in sdp_text:
        return sdp_text

    eff_min = max(250, min(min_kbps, start_kbps))
    lines = sdp_text.replace("\r\n", "\n").split("\n")
    had_trailing_nl = bool(lines and lines[-1] == "")
    if had_trailing_nl:
        lines = lines[:-1]

    sections: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if line.startswith("m=") and cur:
            sections.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        sections.append(cur)

    updated_lines: list[str] = []
    for sec in sections:
        if not sec or not sec[0].startswith("m=video "):
            updated_lines.extend(sec)
            continue

        video_pts: set[int] = set()
        for line in sec[1:]:
            m_rtp = _RTPMAP_RE.match(line)
            if m_rtp and m_rtp.group(2).upper() in ("H264", "VP8"):
                video_pts.add(int(m_rtp.group(1)))

        if not video_pts:
            updated_lines.extend(sec)
            continue

        new_sec: list[str] = []
        fmtp_seen_pts: set[int] = set()
        for line in sec:
            m_fmtp = _FMTP_RE.match(line)
            if m_fmtp and int(m_fmtp.group(1)) in video_pts:
                pt = int(m_fmtp.group(1))
                fmtp_seen_pts.add(pt)
                raw_params = [p.strip() for p in m_fmtp.group(2).split(";") if p.strip()]
                filtered = [
                    p
                    for p in raw_params
                    if not p.lower().startswith(
                        ("x-google-start-bitrate=", "x-google-min-bitrate=")
                    )
                ]
                filtered.append(f"x-google-start-bitrate={start_kbps}")
                filtered.append(f"x-google-min-bitrate={eff_min}")
                new_sec.append(f"a=fmtp:{pt} {';'.join(filtered)}")
                continue
            new_sec.append(line)

        for pt in sorted(video_pts - fmtp_seen_pts):
            new_sec.append(
                f"a=fmtp:{pt} x-google-start-bitrate={start_kbps};x-google-min-bitrate={eff_min}"
            )
        updated_lines.extend(new_sec)

    joined = "\r\n".join(updated_lines)
    return f"{joined}\r\n" if had_trailing_nl else joined


def parse_offer_sdp_codecs(sdp_text: str) -> OfferMediaInfo:
    """Parse remote browser SDP offer to pick matching video (H264/VP8) and Opus payload types."""
    sections: list[tuple[str, list[str]]] = []
    current_media: str | None = None
    current_lines: list[str] = []

    for raw_line in sdp_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("m="):
            if current_media is not None:
                sections.append((current_media, current_lines))
            parts = line[2:].split()
            current_media = parts[0].lower() if parts else ""
            current_lines = [line]
        elif current_media is not None:
            current_lines.append(line)
    if current_media is not None:
        sections.append((current_media, current_lines))

    has_video = False
    has_audio = False
    media_order: list[str] = []
    video_codec = "H264"
    video_pt = 96
    audio_pt = 111
    video_mid: str | None = None
    audio_mid: str | None = None
    video_h264_profile = "constrained-baseline"

    for media, lines in sections:
        if media not in ("video", "audio"):
            continue
        m_parts = lines[0][2:].split()
        # Port 0 rejects an m-line EXCEPT when RFC 8843 `a=bundle-only` marks a bundled track.
        is_bundle_only = any(line == "a=bundle-only" for line in lines)
        if len(m_parts) >= 2 and m_parts[1] == "0" and not is_bundle_only:
            continue
        if any(line == "a=inactive" for line in lines):
            continue

        rtpmap: dict[int, tuple[str, int]] = {}
        fmtp: dict[int, str] = {}
        mid: str | None = None
        for line in lines[1:]:
            if line.startswith("a=mid:"):
                mid = line[6:].strip()
                continue
            m_rtp = _RTPMAP_RE.match(line)
            if m_rtp:
                rtpmap[int(m_rtp.group(1))] = (m_rtp.group(2).upper(), int(m_rtp.group(3)))
                continue
            m_fmtp = _FMTP_RE.match(line)
            if m_fmtp:
                fmtp[int(m_fmtp.group(1))] = m_fmtp.group(2).lower()

        if media == "video":
            has_video = True
            if "video" not in media_order:
                media_order.append("video")
            video_mid = mid
            h264_pts = [pt for pt, (enc, _) in rtpmap.items() if enc == "H264"]
            vp8_pts = [pt for pt, (enc, _) in rtpmap.items() if enc == "VP8"]
            if h264_pts:
                video_codec = "H264"
                # Prefer packetization-mode=1 with High (CABAC + 8x8dct, bframes=0) ->
                # Main (CABAC) -> Constrained Baseline (CAVLC fallback).
                chosen: int | None = None
                profile_tiers: tuple[tuple[str, tuple[str, ...]], ...] = (
                    ("high", ("profile-level-id=640c", "profile-level-id=6400")),
                    ("main", ("profile-level-id=4d00", "profile-level-id=4d40")),
                    ("constrained-baseline", ("profile-level-id=42e0", "profile-level-id=4200")),
                )
                for prof_name, prefixes in profile_tiers:
                    for pt in h264_pts:
                        fp = fmtp.get(pt, "")
                        if "packetization-mode=1" in fp and any(p in fp for p in prefixes):
                            chosen = pt
                            video_h264_profile = prof_name
                            break
                    if chosen is not None:
                        break
                if chosen is None:
                    for pt in h264_pts:
                        if "packetization-mode=1" in fmtp.get(pt, ""):
                            chosen = pt
                            video_h264_profile = "constrained-baseline"
                            break
                video_pt = chosen if chosen is not None else h264_pts[0]
            elif vp8_pts:
                video_codec = "VP8"
                video_pt = vp8_pts[0]

        elif media == "audio":
            has_audio = True
            if "audio" not in media_order:
                media_order.append("audio")
            audio_mid = mid
            opus_pts = [pt for pt, (enc, _) in rtpmap.items() if enc == "OPUS"]
            if opus_pts:
                audio_pt = opus_pts[0]

    return OfferMediaInfo(
        has_video=has_video,
        has_audio=has_audio,
        media_order=tuple(media_order),
        video_codec=video_codec,
        video_pt=video_pt,
        audio_pt=audio_pt,
        video_mid=video_mid,
        audio_mid=audio_mid,
        video_h264_profile=video_h264_profile,
    )


def set_if_property(elem: Any, prop_name: str, value: Any) -> bool:
    """Set a GObject property only when supported by the installed GStreamer version."""
    pspec = elem.find_property(prop_name)
    if pspec is None:
        return False
    try:
        elem.set_property(prop_name, value)
        return True
    except (TypeError, ValueError):
        return False


def set_enum_property_any(elem: Any, prop_name: str, candidates: tuple[Any, ...]) -> bool:
    """Try setting an enum property using version-tolerant nicknames or integer values."""
    if elem.find_property(prop_name) is None:
        return False
    for val in candidates:
        try:
            elem.set_property(prop_name, val)
            return True
        except (TypeError, ValueError):
            continue
    return False


@lru_cache(maxsize=4)
def _probe_gst_element(factory_name: str) -> bool:
    """Probe whether a GStreamer element exists and transitions NULL -> READY cleanly."""
    from metamorph_engine.webrtc.runtime import GstRuntime

    rt = GstRuntime.get()
    if rt.Gst.ElementFactory.find(factory_name) is None:
        return False
    elem = rt.Gst.ElementFactory.make(factory_name, None)
    if elem is None:
        return False
    try:
        ret = elem.set_state(rt.Gst.State.READY)
        return bool(ret != rt.Gst.StateChangeReturn.FAILURE)
    except Exception:
        return False
    finally:
        elem.set_state(rt.Gst.State.NULL)


def probe_nvenc_h264() -> bool:
    """Return True when GStreamer `nvh264enc` is available and initializes on this GPU."""
    return _probe_gst_element("nvh264enc")


def probe_nvdec_h264() -> bool:
    """Return True when GStreamer `nvh264dec` is available and initializes on this GPU."""
    return _probe_gst_element("nvh264dec")


def create_video_encoder(
    gst: Any,
    *,
    codec: str,
    use_nvenc: bool,
    bitrate_bps: int,
    fps: int,
    h264_profile: str = "constrained-baseline",
) -> tuple[Any, str]:
    """Create a low-latency GStreamer H.264 (nvh264enc / x264enc) or VP8 encoder."""
    bitrate_kbps = max(250, bitrate_bps // 1000)
    gop = max(16, fps * 2)

    if codec == "VP8":
        enc = gst.ElementFactory.make("vp8enc", "video-enc")
        if enc is None:
            raise RuntimeError("GStreamer element 'vp8enc' is unavailable.")
        set_if_property(enc, "target-bitrate", bitrate_bps)
        set_if_property(enc, "deadline", 1)
        set_if_property(enc, "cpu-used", 8)
        set_if_property(enc, "keyframe-max-dist", gop)
        set_if_property(enc, "error-resilient", 1)
        return enc, "vp8enc"

    if use_nvenc and probe_nvenc_h264():
        enc = gst.ElementFactory.make("nvh264enc", "video-enc")
        if enc is not None:
            set_if_property(enc, "bitrate", bitrate_kbps)
            set_if_property(enc, "gop-size", gop)
            set_if_property(enc, "bframes", 0)
            set_if_property(enc, "zerolatency", True)
            set_if_property(enc, "repeat-sequence-header", True)
            set_if_property(enc, "spatial-aq", True)
            set_if_property(enc, "aq-strength", 8)
            set_enum_property_any(
                enc, "preset", ("low-latency-hq", "low-latency", "low-latency-hp", "p1", 4)
            )
            set_enum_property_any(enc, "rc-mode", ("cbr-ld-hq", "vbr", "cbr", 2))
            logger.info(
                "Using GStreamer NVENC hardware encoder (nvh264enc, profile=%s, %d kbps, gop=%d)",
                h264_profile,
                bitrate_kbps,
                gop,
            )
            return enc, "nvh264enc"

    enc = gst.ElementFactory.make("x264enc", "video-enc")
    if enc is None:
        raise RuntimeError("Neither 'nvh264enc' nor 'x264enc' is available in GStreamer plugins.")
    use_cabac = h264_profile in ("high", "main")
    set_enum_property_any(enc, "tune", ("zerolatency", 4))
    # `ultrafast` disables CABAC/8x8dct; use `superfast` when High/Main profile is negotiated.
    if use_cabac:
        set_enum_property_any(enc, "speed-preset", ("superfast", 2))
    else:
        set_enum_property_any(enc, "speed-preset", ("ultrafast", 1))
    set_if_property(enc, "cabac", use_cabac)
    set_if_property(enc, "dct8x8", h264_profile == "high")
    set_if_property(enc, "bitrate", bitrate_kbps)
    set_if_property(enc, "key-int-max", gop)
    set_if_property(enc, "bframes", 0)
    set_if_property(enc, "sliced-threads", True)
    set_if_property(enc, "threads", min(4, os.cpu_count() or 4))
    set_if_property(enc, "byte-stream", True)
    set_if_property(enc, "vbv-buf-capacity", 300)
    logger.info(
        "Using GStreamer software encoder (x264enc, profile=%s, %d kbps, gop=%d)",
        h264_profile,
        bitrate_kbps,
        gop,
    )
    return enc, "x264enc"


def update_encoder_bitrate(encoder: Any, encoder_name: str, bitrate_bps: int) -> None:
    """Dynamically adjust bitrate on a running GStreamer video encoder."""
    if encoder is None:
        return
    if encoder_name == "vp8enc":
        set_if_property(encoder, "target-bitrate", max(250_000, bitrate_bps))
    else:
        set_if_property(encoder, "bitrate", max(250, bitrate_bps // 1000))


def create_h264_decoder(gst: Any, *, use_nvdec: bool) -> tuple[Any, str]:
    """Create GStreamer H.264 decoder (`nvh264dec` when available, else `avdec_h264`)."""
    if use_nvdec and probe_nvdec_h264():
        dec = gst.ElementFactory.make("nvh264dec", None)
        if dec is not None:
            logger.info("Using GStreamer NVDEC hardware decoder (nvh264dec)")
            return dec, "nvh264dec"
    dec = gst.ElementFactory.make("avdec_h264", None)
    if dec is None:
        raise RuntimeError("GStreamer element 'avdec_h264' is unavailable.")
    set_if_property(dec, "max-threads", min(4, os.cpu_count() or 4))
    logger.info("Using GStreamer software decoder (avdec_h264)")
    return dec, "avdec_h264"


def extract_i420_from_sample(
    sample: Any,
    gst: Any,
    gst_video: Any,
) -> tuple[np.ndarray, int, int] | None:
    """Extract tightly packed uint8 I420 `(H * 3 // 2, W)` from a GStreamer `GstSample`."""
    caps = sample.get_caps()
    buf = sample.get_buffer()
    if caps is None or buf is None:
        return None
    vinfo = gst_video.VideoInfo.new_from_caps(caps)
    if vinfo is None:
        return None
    w = int(vinfo.width)
    h = int(vinfo.height)
    if w <= 0 or h <= 0 or (w % 2) != 0 or (h % 2) != 0:
        return None

    vmeta = gst_video.buffer_get_video_meta(buf)
    ok, map_info = buf.map(gst.MapFlags.READ)
    if not ok:
        return None
    try:
        raw = memoryview(map_info.data)
        if vmeta is not None:
            y_off, u_off, v_off = int(vmeta.offset[0]), int(vmeta.offset[1]), int(vmeta.offset[2])
            y_st, u_st, v_st = int(vmeta.stride[0]), int(vmeta.stride[1]), int(vmeta.stride[2])
        else:
            y_off, u_off, v_off = (
                int(vinfo.offset[0]),
                int(vinfo.offset[1]),
                int(vinfo.offset[2]),
            )
            y_st, u_st, v_st = int(vinfo.stride[0]), int(vinfo.stride[1]), int(vinfo.stride[2])

        cw, ch = w // 2, h // 2
        if (
            y_off == 0
            and y_st == w
            and u_off == w * h
            and u_st == cw
            and v_off == w * h + cw * ch
            and v_st == cw
            and len(raw) >= w * h * 3 // 2
        ):
            arr = np.frombuffer(raw, dtype=np.uint8, count=w * h * 3 // 2).reshape(h + ch, w).copy()
            return arr, w, h

        # Stride-padded planes (common with nvh264dec / avdec_h264) -> repack tightly
        out = np.empty(w * h + 2 * cw * ch, dtype=np.uint8)
        y_2d = np.frombuffer(raw, dtype=np.uint8, offset=y_off, count=y_st * h).reshape(h, y_st)
        out[: w * h] = y_2d[:, :w].reshape(-1)
        u_2d = np.frombuffer(raw, dtype=np.uint8, offset=u_off, count=u_st * ch).reshape(ch, u_st)
        out[w * h : w * h + cw * ch] = u_2d[:, :cw].reshape(-1)
        v_2d = np.frombuffer(raw, dtype=np.uint8, offset=v_off, count=v_st * ch).reshape(ch, v_st)
        out[w * h + cw * ch :] = v_2d[:, :cw].reshape(-1)
        return out.reshape(h + ch, w), w, h
    finally:
        buf.unmap(map_info)


def make_i420_gst_buffer(
    gst: Any,
    gst_video: Any,
    i420: np.ndarray,
    width: int,
    height: int,
    pts_ns: int,
    duration_ns: int,
) -> Any:
    """Wrap tightly packed I420 `(H * 3 // 2, W)` uint8 data in a `Gst.Buffer` with VideoMeta."""
    raw_bytes = np.ascontiguousarray(i420, dtype=np.uint8).tobytes()
    buf = gst.Buffer.new_allocate(None, len(raw_bytes), None)
    buf.fill(0, raw_bytes)
    buf.pts = pts_ns
    buf.dts = pts_ns
    buf.duration = duration_ns

    y_size = width * height
    uv_size = (width // 2) * (height // 2)
    gst_video.buffer_add_video_meta_full(
        buf,
        gst_video.VideoFrameFlags.NONE,
        gst_video.VideoFormat.I420,
        width,
        height,
        3,
        [0, y_size, y_size + uv_size, 0],
        [width, width // 2, width // 2, 0],
    )
    return buf
