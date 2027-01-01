import assert from "node:assert/strict";
import { describe, test } from "node:test";

import type { WebRtcAnswerResponse, WebRtcIceCandidateRequest } from "@metamorph/shared";

import type { SessionDetail } from "../../src/lib/api-client.ts";
import {
  RealtimeSessionClient,
  type EngineStreamPhase,
} from "../../src/lib/media/session-engine-client.ts";

class FakeTrack {
  readonly kind: "video" | "audio";
  readonly id: string;
  enabled = true;
  readyState: "live" | "ended" = "live";
  stopped = false;

  constructor(kind: "video" | "audio", id: string) {
    this.kind = kind;
    this.id = id;
  }

  stop(): void {
    this.stopped = true;
    this.readyState = "ended";
  }
}

class FakeMediaStream {
  private tracks: FakeTrack[];

  constructor(tracks: FakeTrack[] = []) {
    this.tracks = [...tracks];
  }

  getTracks(): FakeTrack[] {
    return [...this.tracks];
  }

  getVideoTracks(): FakeTrack[] {
    return this.tracks.filter((t) => t.kind === "video");
  }

  getAudioTracks(): FakeTrack[] {
    return this.tracks.filter((t) => t.kind === "audio");
  }

  addTrack(track: FakeTrack): void {
    this.tracks.push(track);
  }

  removeTrack(track: FakeTrack): void {
    this.tracks = this.tracks.filter((t) => t !== track);
  }
}

class FakeDataChannel {
  readonly label: string;
  readyState: RTCDataChannelState = "connecting";
  private readonly openListeners: Array<() => void> = [];
  private readonly messageListeners: Array<(ev: { data: unknown }) => void> = [];
  readonly sent: Array<Record<string, unknown>> = [];
  closed = false;

  constructor(label: string) {
    this.label = label;
  }

  addEventListener(type: string, listener: (...args: never[]) => void): void {
    if (type === "open") {
      this.openListeners.push(listener as () => void);
    } else if (type === "message") {
      this.messageListeners.push(listener as (ev: { data: unknown }) => void);
    }
  }

  send(data: string): void {
    this.sent.push(JSON.parse(data) as Record<string, unknown>);
  }

  close(): void {
    this.closed = true;
    this.readyState = "closed";
  }

  simulateOpen(): void {
    this.readyState = "open";
    for (const fn of this.openListeners) fn();
  }

  simulateMessage(payload: Record<string, unknown>): void {
    const ev = { data: JSON.stringify(payload) };
    for (const fn of this.messageListeners) fn(ev);
  }
}

class FakeSender {
  track: FakeTrack | null;
  readonly replacedTracks: Array<FakeTrack | null> = [];
  params: RTCRtpSendParameters = {
    transactionId: "tx-1",
    codecs: [],
    headerExtensions: [],
    rtcp: {},
    encodings: [{}],
  };

  constructor(track: FakeTrack) {
    this.track = track;
  }

  getParameters(): RTCRtpSendParameters {
    return this.params;
  }

  async setParameters(next: RTCRtpSendParameters): Promise<void> {
    this.params = next;
  }

  async replaceTrack(next: FakeTrack | null): Promise<void> {
    this.track = next;
    this.replacedTracks.push(next);
  }
}

class FakePeerConnection {
  config: RTCConfiguration;
  readonly senders: FakeSender[] = [];
  readonly dataChannels: FakeDataChannel[] = [];
  localDescription: RTCSessionDescriptionInit | null = null;
  remoteDescription: RTCSessionDescriptionInit | null = null;
  connectionState: RTCPeerConnectionState = "new";
  iceConnectionState: RTCIceConnectionState = "new";
  restartIceCalls = 0;
  offerOptionsHistory: Array<RTCOfferOptions | undefined> = [];
  statsReport: Map<string, Record<string, unknown>> = new Map();
  closed = false;

  ontrack: ((ev: { track: FakeTrack }) => void) | null = null;
  onicecandidate: ((ev: { candidate: RTCIceCandidateInit | null }) => void) | null = null;
  onconnectionstatechange: (() => void) | null = null;
  oniceconnectionstatechange: (() => void) | null = null;

  constructor(config: RTCConfiguration) {
    this.config = config;
  }

  setConfiguration(next: RTCConfiguration): void {
    this.config = next;
  }

  restartIce(): void {
    this.restartIceCalls += 1;
  }

  async getStats(): Promise<Map<string, Record<string, unknown>>> {
    return this.statsReport;
  }

  addTransceiver(track: FakeTrack): { sender: FakeSender; setCodecPreferences: () => void } {
    const sender = new FakeSender(track);
    this.senders.push(sender);
    return {
      sender,
      setCodecPreferences: () => {},
    };
  }

  createDataChannel(label: string): FakeDataChannel {
    const dc = new FakeDataChannel(label);
    this.dataChannels.push(dc);
    return dc;
  }

  async createOffer(options?: RTCOfferOptions): Promise<RTCSessionDescriptionInit> {
    this.offerOptionsHistory.push(options);
    return {
      type: "offer",
      sdp: options?.iceRestart
        ? "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=restart\r\nt=0 0\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n"
        : "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n",
    };
  }

  async setLocalDescription(desc: RTCSessionDescriptionInit): Promise<void> {
    this.localDescription = desc;
  }

  async setRemoteDescription(desc: RTCSessionDescriptionInit): Promise<void> {
    this.remoteDescription = desc;
  }

  close(): void {
    this.closed = true;
    this.connectionState = "closed";
  }

  emitIceCandidate(candidate: string, sdpMLineIndex = 0, sdpMid = "0"): void {
    this.onicecandidate?.({
      candidate: { candidate, sdpMLineIndex, sdpMid },
    });
  }

  emitConnectionState(state: RTCPeerConnectionState): void {
    this.connectionState = state;
    this.onconnectionstatechange?.();
  }

  emitRemoteTrack(kind: "video" | "audio", id: string): FakeTrack {
    const track = new FakeTrack(kind, id);
    this.ontrack?.({ track });
    return track;
  }
}

function makeSession(modalities: Array<"voice" | "video"> = ["voice", "video"]): SessionDetail {
  const future = new Date(Date.now() + 3600_000).toISOString();
  return {
    id: "sess-webrtc-1",
    userId: "user-1",
    personaId: null,
    status: "ready",
    modalities,
    quality: "standard",
    provider: "local",
    gpuType: "local-cpu-sim",
    image: "metamorph-engine:latest",
    hourlyRateUsd: 0,
    idleTimeoutS: 120,
    disconnectTimeoutS: 30,
    maxDurationS: 7200,
    failureReason: null,
    activeSeconds: 0,
    estimatedCostUsd: 0,
    readyAt: new Date().toISOString(),
    connectedAt: null,
    disconnectedAt: null,
    endedAt: null,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    connection: {
      mode: "webrtc",
      signalingUrl: "http://localhost:3001/sessions/sess-webrtc-1/webrtc",
      httpUrl: "http://127.0.0.1:8000",
      iceServers: [
        { urls: ["stun:203.0.113.10:3478"] },
        {
          urls: ["turn:203.0.113.10:3478?transport=udp"],
          username: "9999999999:sess-webrtc-1:client",
          credential: "cred-1",
        },
      ],
      iceServersExpiresAt: future,
      token: "jwt-1",
      tokenExpiresAt: future,
    },
    initialConfig: {
      prompt: "cyberpunk jacket",
      refImageUrl: "https://cdn.example.com/ref.jpg",
      refAudioUrl: "https://cdn.example.com/ref.wav",
      video: { fps: 24 },
      audio: { diffusion_steps: 10 },
    },
  };
}

describe("RealtimeSessionClient (native WebRTC + DataChannel)", () => {
  test("buffers early ICE candidates, negotiates SDP, attaches remote tracks, and supports replaceTrack", async () => {
    const peers: FakePeerConnection[] = [];
    const sentIce: WebRtcIceCandidateRequest[] = [];
    const closedPeers: Array<{ peerId: string; keepalive?: boolean }> = [];
    const phases: EngineStreamPhase[] = [];
    const speechEvents: boolean[] = [];
    let droppedCount = 0;

    let offerResolve!: (val: WebRtcAnswerResponse) => void;
    const offerPromise = new Promise<WebRtcAnswerResponse>((r) => {
      offerResolve = r;
    });

    const remoteVideoEl = {
      muted: false,
      srcObject: null as unknown,
      play: async () => {},
    } as unknown as HTMLVideoElement;

    const fakeAudioEl = {
      autoplay: false,
      muted: false,
      srcObject: null as unknown,
      sinkId: "",
      play: async () => {},
      setSinkId: async (id: string) => {
        fakeAudioEl.sinkId = id;
      },
    };

    const previewTrack = new FakeTrack("video", "preview-cam-1");
    const localVideoEl = {
      srcObject: new FakeMediaStream([previewTrack]),
    } as unknown as HTMLVideoElement;

    let camCounter = 1;
    let micCounter = 0;

    const client = new RealtimeSessionClient(
      makeSession(["voice", "video"]),
      {
        onPhaseChange: (p) => phases.push(p),
        onSpeechActive: (a) => speechEvents.push(a),
        onDroppedFrame: () => {
          droppedCount += 1;
        },
      },
      {
        createPeerConnection: (cfg) => {
          const pc = new FakePeerConnection(cfg);
          peers.push(pc);
          return pc as unknown as RTCPeerConnection;
        },
        createMediaStream: (tracks) =>
          new FakeMediaStream((tracks as unknown as FakeTrack[]) ?? []) as unknown as MediaStream,
        getUserMedia: async (constraints) => {
          if (constraints.video) {
            camCounter += 1;
            return new FakeMediaStream([
              new FakeTrack("video", `cam-${camCounter}`),
            ]) as unknown as MediaStream;
          }
          micCounter += 1;
          return new FakeMediaStream([
            new FakeTrack("audio", `mic-${micCounter}`),
          ]) as unknown as MediaStream;
        },
        createAudioElement: () => fakeAudioEl as unknown as HTMLAudioElement,
        createAudioContext: () => null,
        sendOffer: async () => offerPromise,
        sendIce: async (_id, body) => {
          sentIce.push(body);
          return { ok: true };
        },
        closePeer: async (_id, peerId, opts) => {
          closedPeers.push({ peerId, keepalive: opts?.keepalive });
          return { ok: true };
        },
      },
    );

    const connectTask = client.connect({
      localVideoEl,
      remoteVideoEl,
      monitorMuted: true,
      speakerDeviceId: "spk-1",
    });

    // Wait a tick for offer creation & early ICE before /webrtc/offer resolves
    await new Promise((r) => setTimeout(r, 10));
    const pc = peers[0]!;
    assert.ok(pc);
    assert.equal(pc.config.iceServers?.length, 2);
    assert.equal(pc.dataChannels[0]?.label, "control");

    // Trickle an early ICE candidate BEFORE peer_id exists -> buffered!
    pc.emitIceCandidate("candidate:1 1 UDP 2122252543 127.0.0.1 5555 typ host", 0, "0");
    assert.equal(sentIce.length, 0);

    // Resolve server SDP answer -> flushes buffered ICE
    offerResolve({
      peer_id: "peer-100",
      sdp: "v=0\r\no=- 2 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n",
      type: "answer",
      voice_active: true,
      video_active: true,
      video_config: null,
      audio_config: null,
      assets: {
        has_prompt: true,
        has_ref_image: true,
        has_ref_audio: true,
        voice_ready: true,
        video_ready: true,
      },
    });
    await connectTask;

    assert.equal(sentIce.length, 1);
    assert.equal(sentIce[0]?.peer_id, "peer-100");
    assert.equal(pc.remoteDescription?.type, "answer");

    // Simulate DataChannel open + server messages
    const dc = pc.dataChannels[0]!;
    dc.simulateOpen();
    dc.simulateMessage({
      type: "ready",
      peer_id: "peer-100",
      user_id: "user-1",
      instance_id: "sess-webrtc-1",
      authorized_modalities: ["voice", "video"],
      enabled_modalities: ["voice", "video"],
      assets: {
        has_prompt: true,
        has_ref_image: true,
        has_ref_audio: true,
        voice_ready: true,
        video_ready: true,
      },
    });
    assert.equal(phases.at(-1), "streaming");

    dc.simulateMessage({ type: "speech_active", active: true });
    dc.simulateMessage({ type: "dropped", track: 1, seq: 9, reason: "overloaded" });
    assert.deepEqual(speechEvents, [true]);
    assert.equal(droppedCount, 1);

    // Toggle mic mute & cam pause -> disables track and emits track_state over DataChannel
    client.setMicMuted(true);
    client.setCamPaused(true);
    const trackStateMsgs = dc.sent.filter((m) => m.type === "track_state");
    assert.equal(trackStateMsgs.length, 2);
    assert.equal(trackStateMsgs[0]?.audio_muted, true);
    assert.equal(trackStateMsgs[1]?.video_paused, true);

    // Remote tracks attach to <video>, managed <audio> (Chromium fix), and getOutputStream()
    pc.emitRemoteTrack("video", "rem-v1");
    pc.emitRemoteTrack("audio", "rem-a1");
    assert.ok(remoteVideoEl.srcObject);
    assert.equal(remoteVideoEl.muted, true);
    assert.equal(fakeAudioEl.muted, true);
    assert.equal(fakeAudioEl.sinkId, "spk-1");
    assert.equal(client.getOutputStream()?.getTracks().length, 2);

    client.setMonitorMuted(false);
    assert.equal(fakeAudioEl.muted, false);
    await client.setSpeakerDevice("spk-2");
    assert.equal(fakeAudioEl.sinkId, "spk-2");

    // Live camera and microphone switching via replaceTrack (zero renegotiation)
    const videoSender = pc.senders.find((s) => s.track?.kind === "video")!;
    const audioSender = pc.senders.find((s) => s.track?.kind === "audio")!;
    await client.setCameraDevice("cam-dev-2");
    await client.setMicDevice("mic-dev-2");
    assert.equal(videoSender.replacedTracks.length, 1);
    assert.equal(videoSender.track?.id, "cam-2");
    assert.equal(audioSender.replacedTracks.length, 1);
    assert.equal(audioSender.track?.id, "mic-2");

    // Stop tears down peer cleanly and keeps preview track alive (not owned)
    client.stop({ keepalive: true });
    assert.equal(pc.closed, true);
    assert.equal(previewTrack.stopped, false);
    assert.deepEqual(closedPeers.at(-1), { peerId: "peer-100", keepalive: true });
    assert.equal(
      dc.sent.some((m) => m.type === "stop"),
      true,
    );
  });

  test("reconnects with refreshed ICE servers when ICE fails after initial connect", async () => {
    const peers: FakePeerConnection[] = [];
    let refreshCount = 0;
    const phases: EngineStreamPhase[] = [];
    const scheduledCallbacks: Array<() => void> = [];

    const client = new RealtimeSessionClient(
      makeSession(["voice"]),
      {
        onPhaseChange: (p) => phases.push(p),
      },
      {
        createPeerConnection: (cfg) => {
          const pc = new FakePeerConnection(cfg);
          peers.push(pc);
          return pc as unknown as RTCPeerConnection;
        },
        createMediaStream: (tracks) =>
          new FakeMediaStream((tracks as unknown as FakeTrack[]) ?? []) as unknown as MediaStream,
        getUserMedia: async () =>
          new FakeMediaStream([new FakeTrack("audio", "mic-1")]) as unknown as MediaStream,
        createAudioElement: () => null,
        createAudioContext: () => null,
        refreshIceServers: async () => {
          refreshCount += 1;
          return {
            iceServers: [
              {
                urls: ["turn:203.0.113.10:3478?transport=udp"],
                username: `fresh-${refreshCount}:sess-webrtc-1:client`,
                credential: "fresh-cred",
              },
            ],
            expiresAt: new Date(Date.now() + 3600_000).toISOString(),
          };
        },
        sendOffer: async () => ({
          peer_id: `peer-${peers.length}`,
          sdp: "v=0\r\n",
          type: "answer",
          voice_active: true,
          video_active: false,
          video_config: null,
          audio_config: null,
          assets: {
            has_prompt: false,
            has_ref_image: false,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: false,
          },
        }),
        sendIce: async () => ({ ok: true }),
        sendIceRestart: async () => {
          throw new Error("Peer expired on engine");
        },
        closePeer: async () => ({ ok: true }),
        setTimeoutFn: (fn, ms) => {
          if (ms === 1_000) {
            scheduledCallbacks.push(fn);
          }
          return 1 as unknown as ReturnType<typeof setTimeout>;
        },
        clearTimeoutFn: () => {},
        setIntervalFn: () => 1 as unknown as ReturnType<typeof setTimeout>,
        clearIntervalFn: () => {},
      },
    );

    await client.connect({});
    const firstPc = peers[0]!;
    firstPc.emitConnectionState("connected");
    assert.equal(phases.at(-1), "streaming");

    // Simulate ICE failure -> attempts in-place ICE restart, which rejects -> falls back to full rebuild
    firstPc.emitConnectionState("failed");
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(phases.at(-1), "reconnecting");
    assert.equal(scheduledCallbacks.length, 1);

    scheduledCallbacks[0]!();
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(refreshCount, 2);
    assert.equal(peers.length, 2);
    assert.equal(peers[1]?.config.iceServers?.[0]?.username, "fresh-2:sess-webrtc-1:client");

    client.stop();
  });

  test("performs in-place ICE restart on disconnect and reports pc.getStats() network telemetry", async () => {
    const peers: FakePeerConnection[] = [];
    const restartRequests: Array<{ peer_id: string; sdp: string }> = [];
    const phases: EngineStreamPhase[] = [];
    const timeoutCallbacks: Array<{ fn: () => void; ms: number }> = [];
    const intervalCallbacks: Array<{ fn: () => void; ms: number }> = [];

    const client = new RealtimeSessionClient(
      makeSession(["voice", "video"]),
      {
        onPhaseChange: (p) => phases.push(p),
      },
      {
        createPeerConnection: (cfg) => {
          const pc = new FakePeerConnection(cfg);
          peers.push(pc);
          return pc as unknown as RTCPeerConnection;
        },
        createMediaStream: (tracks) =>
          new FakeMediaStream((tracks as unknown as FakeTrack[]) ?? []) as unknown as MediaStream,
        getUserMedia: async (constraints) =>
          new FakeMediaStream([
            new FakeTrack(constraints.video ? "video" : "audio", "track-1"),
          ]) as unknown as MediaStream,
        createAudioElement: () => null,
        createAudioContext: () => null,
        refreshIceServers: async () => ({
          iceServers: [
            {
              urls: ["turn:203.0.113.10:3478?transport=udp"],
              username: "9999999999:sess-webrtc-1:client",
              credential: "refreshed-cred",
            },
          ],
          expiresAt: new Date(Date.now() + 3600_000).toISOString(),
        }),
        sendOffer: async () => ({
          peer_id: "peer-keepalive",
          sdp: "v=0\r\n",
          type: "answer",
          voice_active: true,
          video_active: true,
          video_config: null,
          audio_config: null,
          assets: {
            has_prompt: true,
            has_ref_image: true,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: true,
          },
        }),
        sendIce: async () => ({ ok: true }),
        sendIceRestart: async (_id, body) => {
          restartRequests.push({ peer_id: body.peer_id, sdp: body.sdp });
          return {
            peer_id: body.peer_id,
            sdp: "v=0\r\no=- 1 3 IN IP4 127.0.0.1\r\ns=restarted\r\nt=0 0\r\n",
            type: "answer",
          };
        },
        closePeer: async () => ({ ok: true }),
        setTimeoutFn: (fn, ms) => {
          timeoutCallbacks.push({ fn, ms });
          return timeoutCallbacks.length as unknown as ReturnType<typeof setTimeout>;
        },
        clearTimeoutFn: () => {},
        setIntervalFn: (fn, ms) => {
          intervalCallbacks.push({ fn, ms });
          return intervalCallbacks.length as unknown as ReturnType<typeof setTimeout>;
        },
        clearIntervalFn: () => {},
      },
    );

    await client.connect({});
    const pc = peers[0]!;
    const dc = pc.dataChannels[0]!;
    pc.emitConnectionState("connected");
    dc.simulateOpen();

    // Exercise pc.getStats() telemetry loop (first tick establishes baseline, second computes delta)
    const statsPoll = intervalCallbacks.find((c) => c.ms === 1_500);
    assert.ok(statsPoll);
    pc.statsReport = new Map([
      [
        "v-in",
        { id: "v-in", type: "inbound-rtp", packetsReceived: 100, packetsLost: 0, jitter: 0.01 },
      ],
      [
        "pair-1",
        {
          id: "pair-1",
          type: "candidate-pair",
          nominated: true,
          state: "succeeded",
          currentRoundTripTime: 0.12,
          availableIncomingBitrate: 2_500_000,
        },
      ],
    ]);
    statsPoll!.fn();
    await new Promise((r) => setTimeout(r, 10));

    pc.statsReport = new Map([
      [
        "v-in",
        { id: "v-in", type: "inbound-rtp", packetsReceived: 180, packetsLost: 20, jitter: 0.025 },
      ],
      [
        "pair-1",
        {
          id: "pair-1",
          type: "candidate-pair",
          nominated: true,
          state: "succeeded",
          currentRoundTripTime: 0.18,
          availableIncomingBitrate: 1_800_000,
        },
      ],
    ]);
    statsPoll!.fn();
    await new Promise((r) => setTimeout(r, 10));

    const netMsg = dc.sent.filter((m) => m.type === "network_stats").at(-1);
    assert.ok(netMsg);
    assert.equal(netMsg.rx_loss_fraction, 0.2);
    assert.equal(netMsg.rtt_ms, 180);
    assert.equal(netMsg.jitter_ms, 25);
    assert.equal(netMsg.available_downlink_bps, 1_800_000);

    // Simulate transient network switch (disconnected -> 1.5s timer -> in-place ICE restart -> connected)
    pc.emitConnectionState("disconnected");
    const restartDelay = timeoutCallbacks.find((c) => c.ms === 1_500);
    assert.ok(restartDelay);
    restartDelay!.fn();
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(peers.length, 1);
    assert.equal(pc.closed, false);
    assert.equal(pc.restartIceCalls, 1);
    assert.equal(pc.offerOptionsHistory.at(-1)?.iceRestart, true);
    assert.equal(restartRequests.length, 1);
    assert.equal(restartRequests[0]?.peer_id, "peer-keepalive");
    assert.equal(pc.remoteDescription?.sdp?.includes("s=restarted"), true);

    pc.emitConnectionState("connected");
    assert.equal(phases.at(-1), "streaming");

    client.stop();
  });

  test("uses a dedicated video-only stream on <video> and attaches late-mounted elements via setRemoteVideoElement", async () => {
    const peers: FakePeerConnection[] = [];

    const makeVideoEl = () => {
      let playCalls = 0;
      const el = {
        muted: false,
        srcObject: null as FakeMediaStream | null,
        play: async () => {
          playCalls += 1;
        },
        getPlayCalls: () => playCalls,
      };
      return el;
    };

    const fakeAudioEl = {
      autoplay: false,
      muted: false,
      srcObject: null as FakeMediaStream | null,
      play: async () => {},
    };

    const client = new RealtimeSessionClient(
      makeSession(["voice", "video"]),
      {},
      {
        createPeerConnection: (cfg) => {
          const pc = new FakePeerConnection(cfg);
          peers.push(pc);
          return pc as unknown as RTCPeerConnection;
        },
        createMediaStream: (tracks) =>
          new FakeMediaStream((tracks as unknown as FakeTrack[]) ?? []) as unknown as MediaStream,
        getUserMedia: async (constraints) =>
          new FakeMediaStream([
            new FakeTrack(constraints.video ? "video" : "audio", "local-1"),
          ]) as unknown as MediaStream,
        createAudioElement: () => fakeAudioEl as unknown as HTMLAudioElement,
        createAudioContext: () => null,
        sendOffer: async () => ({
          peer_id: "peer-late",
          sdp: "v=0\r\n",
          type: "answer",
          voice_active: true,
          video_active: true,
          video_config: null,
          audio_config: null,
          assets: {
            has_prompt: true,
            has_ref_image: true,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: true,
          },
        }),
        sendIce: async () => ({ ok: true }),
        closePeer: async () => ({ ok: true }),
      },
    );

    // Connect BEFORE any remote <video> element exists (e.g. reconnecting from voice mode)
    await client.connect({ remoteVideoEl: null, monitorMuted: true });
    const pc = peers[0]!;
    pc.emitRemoteTrack("video", "rem-video-late");
    pc.emitRemoteTrack("audio", "rem-audio-late");

    // Mount the first <video> element after tracks have already arrived
    const videoEl1 = makeVideoEl();
    client.setRemoteVideoElement(videoEl1 as unknown as HTMLVideoElement);
    assert.ok(videoEl1.srcObject);
    assert.equal(videoEl1.muted, true);
    assert.equal(videoEl1.getPlayCalls(), 1);
    assert.equal(videoEl1.srcObject.getTracks().length, 1);
    assert.equal(videoEl1.srcObject.getVideoTracks()[0]?.id, "rem-video-late");
    assert.equal(videoEl1.srcObject.getAudioTracks().length, 0);

    // Combined output stream still holds both tracks for recording/export
    assert.equal(client.getOutputStream()?.getTracks().length, 2);

    // Subsequent audio track updates must not mutate the video element's stream
    pc.emitRemoteTrack("audio", "rem-audio-2");
    assert.equal(videoEl1.srcObject.getTracks().length, 1);
    assert.equal(videoEl1.srcObject.getAudioTracks().length, 0);

    // Re-mounting onto a new <video> element detaches the previous element and attaches the new one
    const videoEl2 = makeVideoEl();
    client.setRemoteVideoElement(videoEl2 as unknown as HTMLVideoElement);
    assert.equal(videoEl1.srcObject, null);
    assert.ok(videoEl2.srcObject);
    assert.equal(videoEl2.srcObject.getVideoTracks()[0]?.id, "rem-video-late");
    assert.equal(videoEl2.getPlayCalls(), 1);

    // Stopping clears remoteVideoStream so future element attachments do not bind stale streams
    client.stop();
    assert.equal(videoEl2.srcObject, null);
    const videoEl3 = makeVideoEl();
    client.setRemoteVideoElement(videoEl3 as unknown as HTMLVideoElement);
    assert.equal(videoEl3.srcObject, null);
  });

  test("applies crisp 720p16 uplink capture, maintain-resolution without motion hint, 10ms Opus SDP, jitterBufferTarget, and jitterBufferDelay stats", async () => {
    const { buildCameraConstraints, preferLowLatencyOpusInSdp } =
      await import("../../src/lib/media/session-engine-client.ts");

    // 1) Camera constraints helper: landscape 1280x720@16, portrait 720x1280@16, custom device
    const land = buildCameraConstraints({ orientation: "landscape", facingMode: "user" });
    assert.deepEqual(land.width, { ideal: 1280 });
    assert.deepEqual(land.height, { ideal: 720 });
    assert.deepEqual(land.frameRate, { ideal: 16, max: 16 });
    assert.deepEqual(land.facingMode, { ideal: "user" });

    const port = buildCameraConstraints({ orientation: "portrait", deviceId: "cam-9" });
    assert.deepEqual(port.width, { ideal: 720 });
    assert.deepEqual(port.height, { ideal: 1280 });
    assert.deepEqual(port.deviceId, { exact: "cam-9" });

    // 2) Opus 10ms SDP munging preserves existing params and removes stale ptime
    const rawSdp = [
      "v=0",
      "o=- 1 1 IN IP4 127.0.0.1",
      "s=-",
      "t=0 0",
      "m=audio 9 UDP/TLS/RTP/SAVPF 111",
      "a=rtpmap:111 opus/48000/2",
      "a=fmtp:111 minptime=20;stereo=1",
      "a=ptime:20",
      "a=maxptime:40",
      "m=video 9 UDP/TLS/RTP/SAVPF 102",
      "a=rtpmap:102 H264/90000",
      "",
    ].join("\r\n");
    const munged = preferLowLatencyOpusInSdp(rawSdp, 10);
    assert.ok(munged.includes("a=fmtp:111 stereo=1;minptime=10;useinbandfec=1\r\n"));
    assert.ok(munged.includes("a=ptime:10\r\n"));
    assert.ok(munged.includes("a=maxptime:20\r\n"));
    assert.equal(munged.includes("a=ptime:20"), false);

    // 3) Full RealtimeSessionClient wiring: offer SDP, contentHint, jitterBufferTarget, jbDelay telemetry
    const capturedConstraints: MediaStreamConstraints[] = [];
    const sentOffers: string[] = [];
    const createdTracks: Array<FakeTrack & { contentHint?: string }> = [];
    const intervalCallbacks: Array<{ fn: () => void; ms: number }> = [];
    const peers: Array<
      FakePeerConnection & {
        emitRemoteTrackWithReceiver: (
          kind: "video" | "audio",
          id: string,
          receiver: { jitterBufferTarget: number | null },
        ) => void;
      }
    > = [];

    const session = makeSession(["voice", "video"]);
    const lowLatencySession: SessionDetail = {
      ...session,
      initialConfig: {
        ...session.initialConfig,
        video: { width: 840, height: 480, fps: 24 },
      },
    };

    const client = new RealtimeSessionClient(
      lowLatencySession,
      {},
      {
        createPeerConnection: (cfg) => {
          const pc = new FakePeerConnection(cfg) as FakePeerConnection & {
            emitRemoteTrackWithReceiver: (
              kind: "video" | "audio",
              id: string,
              receiver: { jitterBufferTarget: number | null },
            ) => void;
          };
          pc.createOffer = async () => ({
            type: "offer",
            sdp: rawSdp,
          });
          pc.emitRemoteTrackWithReceiver = (kind, id, receiver) => {
            const track = new FakeTrack(kind, id);
            (pc.ontrack as ((ev: { track: FakeTrack; receiver: unknown }) => void) | null)?.({
              track,
              receiver,
            });
          };
          peers.push(pc);
          return pc as unknown as RTCPeerConnection;
        },
        createMediaStream: (tracks) =>
          new FakeMediaStream((tracks as unknown as FakeTrack[]) ?? []) as unknown as MediaStream,
        getUserMedia: async (constraints) => {
          capturedConstraints.push(constraints);
          const track = new FakeTrack(constraints.video ? "video" : "audio", "ll-track");
          createdTracks.push(track);
          return new FakeMediaStream([track]) as unknown as MediaStream;
        },
        createAudioElement: () => null,
        createAudioContext: () => null,
        sendOffer: async (_id, body) => {
          sentOffers.push(body.sdp);
          return {
            peer_id: "peer-ll",
            sdp: "v=0\r\n",
            type: "answer",
            voice_active: true,
            video_active: true,
            video_config: null,
            audio_config: null,
            assets: {
              has_prompt: true,
              has_ref_image: true,
              has_ref_audio: true,
              voice_ready: true,
              video_ready: true,
            },
          };
        },
        sendIce: async () => ({ ok: true }),
        closePeer: async () => ({ ok: true }),
        setIntervalFn: (fn, ms) => {
          intervalCallbacks.push({ fn, ms });
          return intervalCallbacks.length as unknown as ReturnType<typeof setTimeout>;
        },
        clearIntervalFn: () => {},
      },
    );

    await client.connect({});
    const pc = peers[0]!;
    const dc = pc.dataChannels[0]!;

    // Offer SDP has 10ms Opus framing applied
    assert.equal(sentOffers.length, 1);
    assert.ok(sentOffers[0]!.includes("a=ptime:10"));
    assert.ok(sentOffers[0]!.includes("minptime=10"));

    // Camera capture upgrades 840x480 session floor to 1280x720@24, avoids motion contentHint,
    // raises uplink maxBitrate to 4 Mbps, and sets degradationPreference = "maintain-resolution"
    const videoCapture = capturedConstraints.find((c) => Boolean(c.video))
      ?.video as MediaTrackConstraints;
    assert.deepEqual(videoCapture.width, { ideal: 1280 });
    assert.deepEqual(videoCapture.height, { ideal: 720 });
    assert.deepEqual(videoCapture.frameRate, { ideal: 24, max: 24 });
    const audioCapture = capturedConstraints.find((c) => Boolean(c.audio))
      ?.audio as MediaTrackConstraints;
    assert.equal(audioCapture.echoCancellation, false);
    assert.equal(audioCapture.noiseSuppression, false);
    assert.equal(audioCapture.autoGainControl, false);
    const videoTrack = createdTracks.find((t) => t.kind === "video");
    assert.notEqual(videoTrack?.contentHint, "motion");
    const videoSender = pc.senders.find((s) => s.track?.kind === "video");
    assert.equal(videoSender?.params.encodings[0]?.maxFramerate, 24);
    assert.equal(videoSender?.params.encodings[0]?.maxBitrate, 4_000_000);
    assert.equal(
      (videoSender?.params as RTCRtpSendParameters | undefined)?.degradationPreference,
      "maintain-resolution",
    );

    // Remote tracks configure RTCRtpReceiver.jitterBufferTarget (20ms audio, 30ms video)
    const audioReceiver = { jitterBufferTarget: null as number | null };
    const videoReceiver = { jitterBufferTarget: null as number | null };
    pc.emitRemoteTrackWithReceiver("audio", "rem-a", audioReceiver);
    pc.emitRemoteTrackWithReceiver("video", "rem-v", videoReceiver);
    assert.equal(audioReceiver.jitterBufferTarget, 20);
    assert.equal(videoReceiver.jitterBufferTarget, 30);

    // Stats loop computes delta jitterBufferDelay / jitterBufferEmittedCount for audio & video
    dc.simulateOpen();
    const statsPoll = intervalCallbacks.find((c) => c.ms === 1_500);
    assert.ok(statsPoll);
    pc.statsReport = new Map([
      [
        "a-in",
        {
          id: "a-in",
          type: "inbound-rtp",
          kind: "audio",
          packetsReceived: 100,
          packetsLost: 0,
          jitterBufferDelay: 1.0,
          jitterBufferEmittedCount: 50,
        },
      ],
      [
        "v-in",
        {
          id: "v-in",
          type: "inbound-rtp",
          kind: "video",
          packetsReceived: 60,
          packetsLost: 0,
          jitterBufferDelay: 0.9,
          jitterBufferEmittedCount: 30,
        },
      ],
    ]);
    statsPoll!.fn();
    await new Promise((r) => setTimeout(r, 10));

    // Next sample: audio delta = 1.0s / 50 = 20ms; video delta = 1.05s / 30 = 35ms
    pc.statsReport = new Map([
      [
        "a-in",
        {
          id: "a-in",
          type: "inbound-rtp",
          kind: "audio",
          packetsReceived: 200,
          packetsLost: 0,
          jitterBufferDelay: 2.0,
          jitterBufferEmittedCount: 100,
        },
      ],
      [
        "v-in",
        {
          id: "v-in",
          type: "inbound-rtp",
          kind: "video",
          packetsReceived: 120,
          packetsLost: 0,
          jitterBufferDelay: 1.95,
          jitterBufferEmittedCount: 60,
        },
      ],
    ]);
    statsPoll!.fn();
    await new Promise((r) => setTimeout(r, 10));

    const netMsg = dc.sent.filter((m) => m.type === "network_stats").at(-1);
    assert.ok(netMsg);
    assert.equal(netMsg.audio_jitter_buffer_ms, 20);
    assert.equal(netMsg.video_jitter_buffer_ms, 35);
    assert.deepEqual(client.getJitterBufferStats(), { audioMs: 20, videoMs: 35 });

    client.stop();
    assert.deepEqual(client.getJitterBufferStats(), { audioMs: null, videoMs: null });
  });

  test("disables audio processing by default and supports toggling via setAudioProcessing", async () => {
    const { buildMicrophoneConstraints } = await import("../../src/lib/media/devices.ts");

    const defaultConstraints = buildMicrophoneConstraints();
    assert.equal(defaultConstraints.echoCancellation, false);
    assert.equal(defaultConstraints.noiseSuppression, false);
    assert.equal(defaultConstraints.autoGainControl, false);
    assert.equal(defaultConstraints.deviceId, undefined);

    const specificDisabled = buildMicrophoneConstraints("mic-studio-1");
    assert.deepEqual(specificDisabled.deviceId, { exact: "mic-studio-1" });
    assert.equal(specificDisabled.echoCancellation, false);
    assert.equal(specificDisabled.noiseSuppression, false);
    assert.equal(specificDisabled.autoGainControl, false);

    const enabledConstraints = buildMicrophoneConstraints({
      deviceId: "mic-studio-1",
      audioProcessing: true,
    });
    assert.deepEqual(enabledConstraints.deviceId, { exact: "mic-studio-1" });
    assert.equal(enabledConstraints.echoCancellation, true);
    assert.equal(enabledConstraints.noiseSuppression, true);
    assert.equal(enabledConstraints.autoGainControl, true);

    const capturedAudioConstraints: MediaTrackConstraints[] = [];
    const peers: FakePeerConnection[] = [];
    let micCount = 0;

    const client = new RealtimeSessionClient(
      makeSession(["voice"]),
      {},
      {
        createPeerConnection: (cfg) => {
          const pc = new FakePeerConnection(cfg);
          peers.push(pc);
          return pc as unknown as RTCPeerConnection;
        },
        createMediaStream: (tracks) =>
          new FakeMediaStream((tracks as unknown as FakeTrack[]) ?? []) as unknown as MediaStream,
        getUserMedia: async (constraints) => {
          capturedAudioConstraints.push(constraints.audio as MediaTrackConstraints);
          micCount += 1;
          return new FakeMediaStream([
            new FakeTrack("audio", `mic-ap-${micCount}`),
          ]) as unknown as MediaStream;
        },
        createAudioElement: () => null,
        createAudioContext: () => null,
        sendOffer: async () => ({
          peer_id: "peer-ap",
          sdp: "v=0\r\n",
          type: "answer",
          voice_active: true,
          video_active: false,
          video_config: null,
          audio_config: null,
          assets: {
            has_prompt: false,
            has_ref_image: false,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: false,
          },
        }),
        sendIce: async () => ({ ok: true }),
        closePeer: async () => ({ ok: true }),
      },
    );

    await client.connect({ micDeviceId: "mic-studio-1", micMuted: true });
    assert.equal(capturedAudioConstraints.length, 1);
    assert.deepEqual(capturedAudioConstraints[0], {
      deviceId: { exact: "mic-studio-1" },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    });

    await client.setAudioProcessing(true);
    assert.equal(capturedAudioConstraints.length, 2);
    assert.deepEqual(capturedAudioConstraints[1], {
      deviceId: { exact: "mic-studio-1" },
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    });
    const audioSender = peers[0]!.senders.find((s) => s.track?.kind === "audio");
    assert.equal(audioSender?.track?.id, "mic-ap-2");
    assert.equal(audioSender?.track?.enabled, false);

    await client.setAudioProcessing(false);
    assert.equal(capturedAudioConstraints.length, 3);
    assert.deepEqual(capturedAudioConstraints[2], {
      deviceId: { exact: "mic-studio-1" },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    });
    assert.equal(audioSender?.track?.id, "mic-ap-3");

    client.stop();
  });
});
