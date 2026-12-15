import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Schema } from "effect";

import {
  EngineControlClientMessage,
  EngineControlServerMessage,
  IceServerConfig,
  SessionConnectionMode,
  WebRtcAnswerResponse,
  WebRtcIceCandidateRequest,
  WebRtcIceRestartRequest,
  WebRtcIceRestartResponse,
  WebRtcOfferRequest,
} from "../src/index.ts";

describe("@metamorph/shared WebRTC schemas", () => {
  test("decodes WebRtcOfferRequest with ICE servers and config patch", () => {
    const decode = Schema.decodeUnknownSync(WebRtcOfferRequest);
    const parsed = decode({
      sdp: "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\n",
      type: "offer",
      ice_servers: [
        { urls: ["stun:203.0.113.10:3478"] },
        {
          urls: ["turn:203.0.113.10:3478?transport=udp", "turn:203.0.113.10:3478?transport=tcp"],
          username: "1799999999:sess-1:engine",
          credential: "abc+def/ghi=",
        },
      ],
      config: {
        prompt: "cyberpunk neon portrait",
        video: { enabled: true, width: 840, height: 480, fps: 24 },
        audio: { enabled: true, block_time_s: 0.32, vad_threshold: 0.5 },
      },
    });

    assert.equal(parsed.type, "offer");
    assert.equal(parsed.ice_servers?.length, 2);
    assert.equal(parsed.config?.prompt, "cyberpunk neon portrait");
  });

  test("decodes WebRtcAnswerResponse and WebRtcIceCandidateRequest", () => {
    const decodeAnswer = Schema.decodeUnknownSync(WebRtcAnswerResponse);
    const answer = decodeAnswer({
      peer_id: "peer-123",
      sdp: "v=0\r\n",
      type: "answer",
      voice_active: true,
      video_active: true,
      video_config: {
        width: 840,
        height: 480,
        output_width: 1280,
        output_height: 720,
        fps: 24,
      },
      audio_config: {
        sample_rate: 48000,
        block_time_s: 0.32,
      },
      assets: {
        has_prompt: true,
        prompt_preview: "cyberpunk",
        has_ref_image: true,
        has_ref_audio: true,
        voice_ready: true,
        video_ready: true,
      },
    });
    assert.equal(answer.peer_id, "peer-123");
    assert.equal(answer.video_config?.output_width, 1280);

    const decodeIce = Schema.decodeUnknownSync(WebRtcIceCandidateRequest);
    const ice = decodeIce({
      peer_id: "peer-123",
      candidate: "candidate:1 1 UDP 2122260223 192.0.2.1 54400 typ host",
      sdp_mline_index: 0,
      sdp_mid: "0",
    });
    assert.equal(ice.sdp_mline_index, 0);
  });

  test("decodes DataChannel client and server control messages", () => {
    const decodeClient = Schema.decodeUnknownSync(EngineControlClientMessage);
    const decodeServer = Schema.decodeUnknownSync(EngineControlServerMessage);

    assert.equal(
      decodeClient({ type: "track_state", video_paused: true, audio_muted: false }).type,
      "track_state",
    );
    assert.equal(
      decodeClient({
        type: "network_stats",
        rx_loss_fraction: 0.06,
        rtt_ms: 145,
        jitter_ms: 18,
        available_downlink_bps: 2_400_000,
      }).type,
      "network_stats",
    );
    assert.equal(
      Schema.decodeSync(WebRtcIceRestartRequest)({
        peer_id: "peer-1",
        sdp: "v=0\r\n",
        type: "offer",
      }).peer_id,
      "peer-1",
    );
    assert.equal(
      Schema.decodeSync(WebRtcIceRestartResponse)({
        peer_id: "peer-1",
        sdp: "v=0\r\n",
        type: "answer",
      }).type,
      "answer",
    );
    assert.equal(decodeClient({ type: "auth_refresh", token: "jwt-token" }).type, "auth_refresh");
    assert.equal(decodeServer({ type: "speech_active", active: true }).type, "speech_active");
    assert.equal(
      decodeServer({
        type: "sync_stats",
        frames_in_video: 24,
        frames_in_audio: 10,
        frames_out_video: 20,
        frames_out_audio: 10,
        video_latency_ms: 410,
        audio_latency_ms: 580,
        av_hold_video_ms: 170,
        av_hold_audio_ms: 0,
      }).type,
      "sync_stats",
    );

    assert.equal(Schema.decodeSync(SessionConnectionMode)("webrtc"), "webrtc");
    assert.deepEqual(Schema.decodeSync(IceServerConfig)({ urls: ["stun:127.0.0.1:3478"] }).urls, [
      "stun:127.0.0.1:3478",
    ]);
  });
});
