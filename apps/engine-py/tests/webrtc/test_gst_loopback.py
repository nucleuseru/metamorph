"""Real GStreamer `webrtcbin` loopback integration test (H.264 + Opus + DataChannel)."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import time
from typing import Any

import pytest
from metamorph_engine.config import EngineSettings
from metamorph_engine.session import AssetLoader, EngineSessionManager
from metamorph_engine.video.mock import SimulatedVideoPipeline
from metamorph_engine.voice.mock import SimulatedVoicePipeline
from metamorph_engine.webrtc.codecs import embed_ice_candidates_in_sdp
from metamorph_engine.webrtc.gst_peer import GstWebRtcPeerTransport, PeerCallbacks
from metamorph_engine.webrtc.runtime import GstRuntime, is_gstreamer_available

pytestmark = pytest.mark.skipif(
    not is_gstreamer_available(),
    reason="PyGObject + GStreamer webrtcbin not installed in this Python environment",
)


@pytest.mark.asyncio
async def test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback() -> None:
    """Wire a real GStreamer offerer to `GstWebRtcPeerTransport` answerer over localhost ICE."""
    rt = GstRuntime.get()
    gst = rt.Gst
    gst_sdp = rt.GstSdp
    gst_webrtc = rt.GstWebRTC

    for required in (
        "webrtcbin",
        "videotestsrc",
        "audiotestsrc",
        "x264enc",
        "avdec_h264",
        "rtph264pay",
        "rtph264depay",
        "opusenc",
        "opusdec",
        "rtpopuspay",
        "rtpopusdepay",
    ):
        if gst.ElementFactory.find(required) is None:
            pytest.skip(f"Missing GStreamer element {required}")

    settings = EngineSettings(
        backend="mock",
        enable_voice=True,
        enable_video=True,
        video_width=160,
        video_height=120,
        video_output_width=160,
        video_output_height=120,
        video_upscale=False,
        video_fps=15,
        video_use_nvenc=False,
        av_sync_enabled=False,
        webrtc_ice_gather_timeout_s=2.0,
    )
    asset_loader = AssetLoader(settings)
    manager = EngineSessionManager(
        settings,
        asset_loader,
        voice_pipeline_factory=lambda s: SimulatedVoicePipeline(s, simulate_latency=False),
        video_pipeline_factory=lambda s: SimulatedVideoPipeline(
            s, chunk_frames=1, simulate_latency=False
        ),
    )
    await manager.load_and_warmup()

    loop = asyncio.get_running_loop()
    received_video_in = 0
    received_audio_in = 0
    control_open_ev = asyncio.Event()
    control_msgs_from_offerer: list[dict[str, Any]] = []
    answerer_peer_holder: list[GstWebRtcPeerTransport] = []

    async def _on_video_in(frame: Any) -> None:
        nonlocal received_video_in
        received_video_in += 1
        if manager.active_stream is not None:
            await manager.active_stream.submit_video_frame(frame)

    async def _on_audio_in(chunk: Any) -> None:
        nonlocal received_audio_in
        received_audio_in += 1
        if manager.active_stream is not None:
            await manager.active_stream.submit_audio_chunk(chunk)

    async def _on_control_msg(msg: dict[str, Any]) -> None:
        control_msgs_from_offerer.append(msg)
        if msg.get("type") == "ping" and answerer_peer_holder:
            await answerer_peer_holder[0].send_control({"type": "pong", "t": msg.get("t")})

    async def _on_control_open() -> None:
        control_open_ev.set()

    async def _on_disconnected(_reason: str) -> None:
        return None

    answerer = GstWebRtcPeerTransport(
        peer_id="loopback-answerer",
        settings=settings,
        callbacks=PeerCallbacks(
            on_video_frame=_on_video_in,
            on_audio_chunk=_on_audio_in,
            on_control_message=_on_control_msg,
            on_control_open=_on_control_open,
            on_disconnected=_on_disconnected,
        ),
        loop=loop,
    )
    answerer_peer_holder.append(answerer)

    from metamorph_engine.server.protocol import SessionConfigPatch

    stream = await manager.start_stream(
        patch=SessionConfigPatch(),
        authorized_modalities=("voice", "video"),
        on_video_out=answerer.push_video,
        on_audio_out=answerer.push_audio,
        send_control_cb=answerer.send_control,
    )

    # Build a synthetic GStreamer offerer (simulating the browser: H.264 + Opus + "control" DC)
    offer_pipe = gst.parse_launch(
        "webrtcbin name=wb bundle-policy=max-bundle "
        "videotestsrc is-live=true pattern=ball ! "
        "video/x-raw,format=I420,width=160,height=120,framerate=15/1 ! "
        "x264enc tune=zerolatency speed-preset=ultrafast key-int-max=15 "
        "bitrate=400 byte-stream=true ! "
        "video/x-h264,profile=constrained-baseline ! h264parse config-interval=-1 ! "
        "rtph264pay pt=102 config-interval=-1 ! "
        "application/x-rtp,media=video,encoding-name=H264,payload=102,clock-rate=90000 ! wb. "
        "audiotestsrc is-live=true wave=sine freq=440 ! "
        "audio/x-raw,format=S16LE,rate=48000,channels=1 ! "
        "opusenc bitrate=64000 frame-size=20 ! rtpopuspay pt=111 ! "
        "application/x-rtp,media=audio,encoding-name=OPUS,payload=111,clock-rate=48000 ! wb."
    )
    wb = offer_pipe.get_by_name("wb")
    offer_cands: list[tuple[int, str]] = []
    offer_gather_done = threading.Event()
    client_pong_ev = threading.Event()
    client_rx_video = 0
    client_rx_audio = 0

    def _on_offer_ice(_wb: Any, mline: int, cand: str) -> None:
        if cand:
            offer_cands.append((int(mline), str(cand)))

    def _on_offer_gather(_wb: Any, _pspec: Any) -> None:
        if _wb.get_property("ice-gathering-state") == gst_webrtc.WebRTCICEGatheringState.COMPLETE:
            offer_gather_done.set()

    def _on_offer_pad(_wb: Any, pad: Any) -> None:
        nonlocal client_rx_video, client_rx_audio
        if pad.get_direction() != gst.PadDirection.SRC:
            return
        caps = pad.get_current_caps() or pad.query_caps(None)
        if caps is None or caps.is_empty():
            return
        media = caps.get_structure(0).get_string("media")
        sink = gst.ElementFactory.make("appsink", None)
        sink.set_property("emit-signals", True)
        sink.set_property("sync", False)
        offer_pipe.add(sink)
        sink.sync_state_with_parent()

        def _on_sample(s: Any, _media: str = media) -> Any:
            nonlocal client_rx_video, client_rx_audio
            if s.emit("pull-sample") is not None:
                if _media == "video":
                    client_rx_video += 1
                elif _media == "audio":
                    client_rx_audio += 1
            return gst.FlowReturn.OK

        sink.connect("new-sample", _on_sample)
        pad.link(sink.get_static_pad("sink"))

    wb.connect("on-ice-candidate", _on_offer_ice)
    wb.connect("notify::ice-gathering-state", _on_offer_gather)
    wb.connect("pad-added", _on_offer_pad)

    try:
        offer_pipe.set_state(gst.State.PLAYING)
        dc = wb.emit("create-data-channel", "control", None)

        def _on_client_dc_open(ch: Any) -> None:
            ch.emit("send-string", json.dumps({"type": "ping", "t": 777}))

        def _on_client_dc_msg(_ch: Any, text: str) -> None:
            msg = json.loads(text)
            if msg.get("type") == "pong" and msg.get("t") == 777:
                client_pong_ev.set()

        dc.connect("on-open", _on_client_dc_open)
        dc.connect("on-message-string", _on_client_dc_msg)

        offer_ready = threading.Event()
        offer_holder: list[Any] = []

        def _on_offer_created(promise: Any, _u: Any) -> None:
            reply = promise.get_reply()
            offer = reply.get_value("offer")
            offer_holder.append(offer.copy() if hasattr(offer, "copy") else offer)
            offer_ready.set()

        offer_promise = gst.Promise.new_with_change_func(_on_offer_created, None)
        wb.emit("create-offer", None, offer_promise)
        assert offer_ready.wait(timeout=5.0)
        offer_desc = offer_holder[0]
        wb.emit("set-local-description", offer_desc, gst.Promise.new())
        offer_gather_done.wait(timeout=2.0)

        offer_sdp = embed_ice_candidates_in_sdp(offer_desc.sdp.as_text(), offer_cands)

        answer_sdp = await answerer.accept_offer(
            offer_sdp,
            ice_servers=[],
            enable_video=True,
            enable_audio=True,
            video_in_size=(160, 120),
            video_out_size=(160, 120),
            video_fps=15,
            video_bitrate=400_000,
            audio_in_sample_rate=22050,
            audio_out_sample_rate=22050,
        )

        res, ans_msg = gst_sdp.SDPMessage.new_from_text(answer_sdp)
        assert res == gst_sdp.SDPResult.OK
        ans_desc = gst_webrtc.WebRTCSessionDescription.new(gst_webrtc.WebRTCSDPType.ANSWER, ans_msg)
        wb.emit("set-remote-description", ans_desc, gst.Promise.new())

        # Wait for bidirectional media + DataChannel ping/pong to flow
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if (
                client_pong_ev.is_set()
                and received_video_in >= 2
                and received_audio_in >= 2
                and client_rx_video >= 2
                and client_rx_audio >= 2
            ):
                break
            await asyncio.sleep(0.1)

        assert client_pong_ev.is_set(), "DataChannel ping/pong did not roundtrip"
        assert received_video_in >= 2, f"Expected >=2 video frames in, got {received_video_in}"
        assert received_audio_in >= 2, f"Expected >=2 audio chunks in, got {received_audio_in}"
        assert client_rx_video >= 2, f"Expected >=2 video RTP packets out, got {client_rx_video}"
        assert client_rx_audio >= 2, f"Expected >=2 audio RTP packets out, got {client_rx_audio}"

        # Exercise live RTCP stats polling, ABR encoder updates, and forced keyframe under GC
        await answerer.collect_network_feedback()
        answerer.update_video_bitrate(300_000)
        answerer.update_audio_fec(20)
        answerer.request_keyframe()
        gc.collect()
    finally:
        offer_pipe.set_state(gst.State.NULL)
        await manager.stop_stream(stream)
        await answerer.close()
        await manager.shutdown_pipelines()


@pytest.mark.asyncio
async def test_gst_webrtc_voice_only_chrome_offer_stats_and_ice_restart() -> None:
    """Exercise voice-only Chrome SDP offer, RTCP stats extraction, and ICE restart."""
    settings = EngineSettings(
        backend="mock",
        enable_voice=True,
        enable_video=False,
        av_sync_enabled=False,
        webrtc_ice_gather_timeout_s=1.0,
    )
    loop = asyncio.get_running_loop()

    async def _noop(*_args: Any) -> None:
        return None

    peer = GstWebRtcPeerTransport(
        peer_id="voice-only-peer",
        settings=settings,
        callbacks=PeerCallbacks(
            on_video_frame=_noop,
            on_audio_chunk=_noop,
            on_control_message=_noop,
            on_control_open=_noop,
            on_disconnected=_noop,
        ),
        loop=loop,
    )
    fp = "00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:" * 2
    fp = fp[:-1]
    offer = (
        "v=0\r\n"
        "o=- 1234567890123456789 2 IN IP4 127.0.0.1\r\n"
        "s=-\r\n"
        "t=0 0\r\n"
        "a=group:BUNDLE 0 1\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        "c=IN IP4 0.0.0.0\r\n"
        "a=ice-ufrag:abcd\r\n"
        "a=ice-pwd:abcdefghijklmnopqrstuvwx\r\n"
        "a=ice-options:trickle\r\n"
        f"a=fingerprint:sha-256 {fp}\r\n"
        "a=setup:actpass\r\n"
        "a=mid:0\r\n"
        "a=sendrecv\r\n"
        "a=rtcp-mux\r\n"
        "a=rtpmap:111 opus/48000/2\r\n"
        "a=fmtp:111 minptime=10;useinbandfec=1\r\n"
        "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
        "c=IN IP4 0.0.0.0\r\n"
        "a=ice-ufrag:abcd\r\n"
        "a=ice-pwd:abcdefghijklmnopqrstuvwx\r\n"
        f"a=fingerprint:sha-256 {fp}\r\n"
        "a=setup:actpass\r\n"
        "a=mid:1\r\n"
        "a=sctp-port:5000\r\n"
    )
    restart_offer = (
        offer.replace("o=- 1234567890123456789 2 ", "o=- 1234567890123456789 3 ")
        .replace("a=ice-ufrag:abcd", "a=ice-ufrag:efgh")
        .replace("a=ice-pwd:abcdefghijklmnopqrstuvwx", "a=ice-pwd:zyxwvutsrqponmlkjihgfedc")
    )
    try:
        answer = await peer.accept_offer(
            offer,
            ice_servers=[],
            enable_video=False,
            enable_audio=True,
            video_in_size=(160, 120),
            video_out_size=(160, 120),
            video_fps=15,
            video_bitrate=400_000,
            audio_in_sample_rate=22050,
            audio_out_sample_rate=48000,
        )
        gc.collect()
        assert "m=audio" in answer
        assert "a=sendrecv" in answer
        assert "m=application" in answer

        await peer.collect_network_feedback()
        gc.collect()

        restarted_answer = await peer.restart_ice(restart_offer, ice_servers=[])
        gc.collect()
        assert "m=audio" in restarted_answer
    finally:
        await peer.close()
        gc.collect()
