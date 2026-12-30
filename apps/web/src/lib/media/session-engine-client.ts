import type {
  AudioStartConfig,
  BootstrapStatus,
  EngineControlClientMessage,
  EngineControlServerMessage,
  IceServerConfig,
  Modality,
  VideoStartConfig,
} from "@metamorph/shared";

import {
  closeWebRtcPeer,
  mintSessionToken,
  refreshWebRtcIceServers,
  sendWebRtcIceCandidate,
  sendWebRtcIceRestart,
  sendWebRtcOffer,
  type HotSwapConfigInput,
  type SessionDetail,
} from "../api-client.ts";
import { buildMicrophoneConstraints } from "./devices.ts";

export type EngineStreamPhase =
  | "disconnected"
  | "connecting"
  | "starting"
  | "streaming"
  | "reconnecting"
  | "error";

export interface RealtimeSessionCallbacks {
  onPhaseChange?: (phase: EngineStreamPhase) => void;
  onConnectionModeChange?: (mode: "webrtc") => void;
  onDroppedFrame?: () => void;
  onBootstrapUpdate?: (assets: BootstrapStatus) => void;
  onInputLevel?: (rms: number) => void;
  onOutputLevel?: (rms: number) => void;
  onSpeechActive?: (active: boolean) => void;
  onError?: (message: string) => void;
  onStopped?: (reason?: string) => void;
}

export type TimerHandle = ReturnType<typeof setTimeout>;

export interface RealtimeSessionClientDeps {
  readonly sendOffer?: typeof sendWebRtcOffer;
  readonly sendIce?: typeof sendWebRtcIceCandidate;
  readonly sendIceRestart?: typeof sendWebRtcIceRestart;
  readonly closePeer?: typeof closeWebRtcPeer;
  readonly refreshIceServers?: typeof refreshWebRtcIceServers;
  readonly mintToken?: typeof mintSessionToken;
  readonly createPeerConnection?: (config: RTCConfiguration) => RTCPeerConnection;
  readonly getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
  readonly createMediaStream?: (tracks?: MediaStreamTrack[]) => MediaStream;
  readonly createAudioElement?: () => HTMLAudioElement | null;
  readonly createAudioContext?: () => AudioContext | null;
  readonly setTimeoutFn?: (fn: () => void, ms: number) => TimerHandle;
  readonly clearTimeoutFn?: (id: TimerHandle) => void;
  readonly setIntervalFn?: (fn: () => void, ms: number) => TimerHandle;
  readonly clearIntervalFn?: (id: TimerHandle) => void;
  readonly now?: () => number;
}

interface PendingIceCandidate {
  readonly candidate: string;
  readonly sdp_mline_index: number;
  readonly sdp_mid: string | null;
}

const INITIAL_CONNECT_BACKOFF_MS = [1_500, 2_500, 4_000, 5_000, 6_000] as const;
const RECONNECT_BACKOFF_MS = [1_000, 2_000, 4_000, 6_000] as const;
const ICE_RESTART_DELAY_MS = 1_500;
const ICE_RESTART_TIMEOUT_MS = 6_000;
const MAX_ICE_RESTARTS_PER_PEER = 2;
const NETWORK_STATS_INTERVAL_MS = 1_500;
const DEFAULT_CAPTURE_WIDTH = 1280;
const DEFAULT_CAPTURE_HEIGHT = 720;
const DEFAULT_CAPTURE_FPS = 24;
const OUTBOUND_VIDEO_MAX_BITRATE_BPS = 4_000_000;
const DEFAULT_OPUS_PTIME_MS = 10;
const AUDIO_JITTER_BUFFER_TARGET_MS = 20;
const VIDEO_JITTER_BUFFER_TARGET_MS = 30;

export interface CameraConstraintOptions {
  readonly deviceId?: string;
  readonly facingMode?: "user" | "environment";
  readonly orientation?: "landscape" | "portrait";
  readonly width?: number;
  readonly height?: number;
  readonly fps?: number;
}

export function buildCameraConstraints(opts: CameraConstraintOptions = {}): MediaTrackConstraints {
  const baseW = opts.width ?? DEFAULT_CAPTURE_WIDTH;
  const baseH = opts.height ?? DEFAULT_CAPTURE_HEIGHT;
  let width = baseW;
  let height = baseH;
  if (opts.orientation === "portrait") {
    width = Math.min(baseW, baseH);
    height = Math.max(baseW, baseH);
  } else if (opts.orientation === "landscape") {
    width = Math.max(baseW, baseH);
    height = Math.min(baseW, baseH);
  }
  const frameRate = opts.fps ?? DEFAULT_CAPTURE_FPS;
  return {
    ...(opts.deviceId
      ? { deviceId: { exact: opts.deviceId } }
      : opts.facingMode
        ? { facingMode: { ideal: opts.facingMode } }
        : {}),
    width: { ideal: width },
    height: { ideal: height },
    frameRate: { ideal: frameRate, max: Math.max(frameRate, DEFAULT_CAPTURE_FPS) },
  };
}

/**
 * Configure the Opus audio section of an SDP offer/answer for low-latency framing
 * (`a=ptime:10`, `a=maxptime:20`, and `minptime=10;useinbandfec=1` on Opus fmtp).
 */
export function preferLowLatencyOpusInSdp(sdp: string, ptimeMs = DEFAULT_OPUS_PTIME_MS): string {
  if (!sdp || !sdp.includes("m=audio")) return sdp;
  const clamped = Math.max(10, Math.min(60, Math.round(ptimeMs)));
  const maxPtime = Math.max(20, clamped);
  const lineEnding = sdp.includes("\r\n") ? "\r\n" : "\n";
  const hadTrailingNewline = sdp.endsWith("\n");
  const lines = sdp.split(/\r?\n/);
  if (hadTrailingNewline && lines[lines.length - 1] === "") {
    lines.pop();
  }

  const audioStart = lines.findIndex((line) => line.startsWith("m=audio "));
  if (audioStart === -1) return sdp;
  let audioEnd = lines.length;
  for (let i = audioStart + 1; i < lines.length; i++) {
    if (lines[i]!.startsWith("m=")) {
      audioEnd = i;
      break;
    }
  }

  const audioSection = lines.slice(audioStart, audioEnd);
  const opusPts = new Set<string>();
  for (const line of audioSection) {
    const match = /^a=rtpmap:(\d+)\s+opus\/\d+/i.exec(line);
    if (match?.[1]) {
      opusPts.add(match[1]);
    }
  }
  if (opusPts.size === 0) return sdp;

  const updatedFmtpPts = new Set<string>();
  const rewrittenAudio: string[] = [];

  for (const line of audioSection) {
    if (line.startsWith("a=ptime:") || line.startsWith("a=maxptime:")) {
      continue;
    }
    const fmtpMatch = /^a=fmtp:(\d+)\s+(.*)$/i.exec(line);
    if (fmtpMatch?.[1] && opusPts.has(fmtpMatch[1])) {
      const pt = fmtpMatch[1];
      updatedFmtpPts.add(pt);
      const rawParams = fmtpMatch[2] ?? "";
      const parts = rawParams
        .split(";")
        .map((p) => p.trim())
        .filter((p) => p.length > 0 && !p.toLowerCase().startsWith("minptime="));
      const hasFec = parts.some((p) => p.toLowerCase().startsWith("useinbandfec="));
      parts.push(`minptime=${clamped}`);
      if (!hasFec) {
        parts.push("useinbandfec=1");
      }
      rewrittenAudio.push(`a=fmtp:${pt} ${parts.join(";")}`);
      continue;
    }
    rewrittenAudio.push(line);
  }

  // Add fmtp lines for any Opus payload type that didn't already have one.
  const withMissingFmtp: string[] = [];
  for (const line of rewrittenAudio) {
    withMissingFmtp.push(line);
    const rtpmapMatch = /^a=rtpmap:(\d+)\s+opus\/\d+/i.exec(line);
    if (rtpmapMatch?.[1] && !updatedFmtpPts.has(rtpmapMatch[1])) {
      withMissingFmtp.push(`a=fmtp:${rtpmapMatch[1]} minptime=${clamped};useinbandfec=1`);
      updatedFmtpPts.add(rtpmapMatch[1]);
    }
  }

  withMissingFmtp.push(`a=ptime:${clamped}`, `a=maxptime:${maxPtime}`);

  const merged = [...lines.slice(0, audioStart), ...withMissingFmtp, ...lines.slice(audioEnd)];
  return merged.join(lineEnding) + (hadTrailingNewline ? lineEnding : "");
}

function clearMotionDegradationHint(track: MediaStreamTrack): void {
  if (track.kind !== "video") return;
  try {
    // Avoid Chromium's `"motion"` hint, which aggressively downscales resolution and raises QP
    // on talking-head faces; spatial fidelity is preserved via `degradationPreference`.
    if (track.contentHint === "motion") {
      track.contentHint = "";
    }
  } catch {
    // Non-fatal: some browsers/environments expose read-only contentHint
  }
}

function toRtcIceServers(servers: ReadonlyArray<IceServerConfig>): RTCIceServer[] {
  return servers.map((s) => ({
    urls: [...s.urls],
    ...(s.username != null ? { username: s.username } : {}),
    ...(s.credential != null ? { credential: s.credential } : {}),
  }));
}

function rankVideoCodec(codec: RTCRtpCodec): number {
  if (codec.mimeType.toLowerCase() !== "video/h264") return 4;
  const fmtp = (codec.sdpFmtpLine ?? "").toLowerCase();
  if (fmtp.includes("profile-level-id=640c") || fmtp.includes("profile-level-id=6400")) return 0;
  if (fmtp.includes("profile-level-id=4d00") || fmtp.includes("profile-level-id=4d40")) return 1;
  if (fmtp.includes("profile-level-id=42e0") || fmtp.includes("profile-level-id=4200")) return 2;
  return 3;
}

function preferH264OnTransceiver(transceiver: RTCRtpTransceiver): void {
  try {
    if (typeof transceiver.setCodecPreferences !== "function") return;
    const senderCaps =
      typeof RTCRtpSender !== "undefined" && typeof RTCRtpSender.getCapabilities === "function"
        ? RTCRtpSender.getCapabilities("video")
        : null;
    const receiverCaps =
      typeof RTCRtpReceiver !== "undefined" && typeof RTCRtpReceiver.getCapabilities === "function"
        ? RTCRtpReceiver.getCapabilities("video")
        : null;
    const codecs = senderCaps?.codecs ?? receiverCaps?.codecs;
    if (!codecs || codecs.length === 0) return;

    const ranked = codecs.map((codec, idx) => ({ codec, rank: rankVideoCodec(codec), idx }));
    if (!ranked.some((item) => item.rank < 4)) return;
    ranked.sort((a, b) => a.rank - b.rank || a.idx - b.idx);
    transceiver.setCodecPreferences(ranked.map((item) => item.codec));
  } catch {
    // Non-fatal: browser chooses default codec order
  }
}

async function applyOutboundVideoConstraints(
  sender: RTCRtpSender | null,
  targetFps = DEFAULT_CAPTURE_FPS,
): Promise<void> {
  if (!sender || typeof sender.getParameters !== "function") return;
  try {
    const params = sender.getParameters();
    const encodings = params.encodings && params.encodings.length > 0 ? params.encodings : [{}];
    const first = encodings[0] ?? {};
    first.maxBitrate = OUTBOUND_VIDEO_MAX_BITRATE_BPS;
    first.maxFramerate = Math.max(15, Math.round(targetFps));
    params.encodings = [first, ...encodings.slice(1)];
    params.degradationPreference = "maintain-resolution";
    await sender.setParameters(params);
  } catch {
    // Some browsers disallow setParameters before negotiation completes
  }
}

export class RealtimeSessionClient {
  private readonly activeModalities: ReadonlyArray<Modality>;
  private readonly session: SessionDetail;
  private readonly callbacks: RealtimeSessionCallbacks;
  private readonly deps: Required<RealtimeSessionClientDeps>;

  private pc: RTCPeerConnection | null = null;
  private controlDc: RTCDataChannel | null = null;
  private peerId: string | null = null;
  private pendingIce: PendingIceCandidate[] = [];

  private localVideoEl: HTMLVideoElement | null = null;
  private remoteVideoEl: HTMLVideoElement | null = null;
  private remoteAudioEl: HTMLAudioElement | null = null;
  private remoteStream: MediaStream | null = null;
  private remoteVideoStream: MediaStream | null = null;

  private videoSender: RTCRtpSender | null = null;
  private audioSender: RTCRtpSender | null = null;
  private ownedVideoTrack: MediaStreamTrack | null = null;
  private ownedAudioTrack: MediaStreamTrack | null = null;

  private meterCtx: AudioContext | null = null;
  private inputMeterSource: MediaStreamAudioSourceNode | null = null;
  private outputMeterSource: MediaStreamAudioSourceNode | null = null;
  private inputAnalyser: AnalyserNode | null = null;
  private outputAnalyser: AnalyserNode | null = null;
  private meterTimer: TimerHandle | null = null;

  private cameraDeviceId?: string;
  private micDeviceId?: string;
  private speakerDeviceId?: string;
  private micMuted = false;
  private camPaused = false;
  private monitorMuted = true;
  private audioProcessing = false;
  private initialOverrides: {
    prompt?: string | null;
    ref_image_url?: string | null;
    ref_audio_url?: string | null;
    video?: VideoStartConfig | null;
    audio?: AudioStartConfig | null;
  } = {};

  private bootstrapAssets: BootstrapStatus = {
    has_prompt: false,
    prompt_preview: null,
    has_ref_image: false,
    has_ref_audio: false,
    voice_ready: false,
    video_ready: false,
  };

  private hasConnectedOnce = false;
  private initialConnectAttempts = 0;
  private reconnectAttempts = 0;
  private intentionalStop = false;
  private lastEmittedPhase: EngineStreamPhase = "disconnected";
  private lastRttMs: number | null = null;

  private pingTimer: TimerHandle | null = null;
  private statsTimer: TimerHandle | null = null;
  private refreshTimer: TimerHandle | null = null;
  private reconnectTimer: TimerHandle | null = null;
  private disconnectGraceTimer: TimerHandle | null = null;
  private iceRestartFallbackTimer: TimerHandle | null = null;
  private iceRestartInFlight = false;
  private iceRestartCount = 0;
  private prevRxStats = new Map<
    string,
    {
      readonly received: number;
      readonly lost: number;
      readonly jbDelayS?: number;
      readonly jbEmitted?: number;
    }
  >();
  private lastJitterBufferMs: { audio: number | null; video: number | null } = {
    audio: null,
    video: null,
  };
  private connectGen = 0;

  constructor(
    session: SessionDetail,
    callbacks: RealtimeSessionCallbacks,
    deps: RealtimeSessionClientDeps = {},
  ) {
    this.session = session;
    this.callbacks = callbacks;
    const unique: Array<Modality> = [];
    for (const m of session.modalities) {
      if (!unique.includes(m)) unique.push(m);
    }
    this.activeModalities = unique.length > 0 ? unique : ["video"];

    this.deps = {
      sendOffer: deps.sendOffer ?? sendWebRtcOffer,
      sendIce: deps.sendIce ?? sendWebRtcIceCandidate,
      sendIceRestart: deps.sendIceRestart ?? sendWebRtcIceRestart,
      closePeer: deps.closePeer ?? closeWebRtcPeer,
      refreshIceServers: deps.refreshIceServers ?? refreshWebRtcIceServers,
      mintToken: deps.mintToken ?? mintSessionToken,
      createPeerConnection:
        deps.createPeerConnection ?? ((cfg) => new globalThis.RTCPeerConnection(cfg)),
      getUserMedia:
        deps.getUserMedia ??
        ((constraints) => globalThis.navigator.mediaDevices.getUserMedia(constraints)),
      createMediaStream:
        deps.createMediaStream ??
        ((tracks) => (tracks ? new globalThis.MediaStream(tracks) : new globalThis.MediaStream())),
      createAudioElement:
        deps.createAudioElement ??
        (() => (typeof document !== "undefined" ? document.createElement("audio") : null)),
      createAudioContext:
        deps.createAudioContext ??
        (() =>
          typeof globalThis.AudioContext !== "undefined" ? new globalThis.AudioContext() : null),
      setTimeoutFn: deps.setTimeoutFn ?? ((fn, ms) => globalThis.setTimeout(fn, ms)),
      clearTimeoutFn: deps.clearTimeoutFn ?? ((id) => globalThis.clearTimeout(id)),
      setIntervalFn: deps.setIntervalFn ?? ((fn, ms) => globalThis.setInterval(fn, ms)),
      clearIntervalFn: deps.clearIntervalFn ?? ((id) => globalThis.clearInterval(id)),
      now: deps.now ?? (() => Date.now()),
    };
  }

  async connect(options: {
    localVideoEl?: HTMLVideoElement | null;
    remoteVideoEl?: HTMLVideoElement | null;
    cameraDeviceId?: string;
    micDeviceId?: string;
    speakerDeviceId?: string;
    micMuted?: boolean;
    camPaused?: boolean;
    monitorMuted?: boolean;
    audioProcessing?: boolean;
    initialOverrides?: {
      prompt?: string | null;
      ref_image_url?: string | null;
      ref_audio_url?: string | null;
      video?: VideoStartConfig | null;
      audio?: AudioStartConfig | null;
    };
  }): Promise<void> {
    this.localVideoEl = options.localVideoEl ?? null;
    this.remoteVideoEl = options.remoteVideoEl ?? null;
    this.cameraDeviceId = options.cameraDeviceId;
    this.micDeviceId = options.micDeviceId;
    this.speakerDeviceId = options.speakerDeviceId;
    this.micMuted = options.micMuted ?? false;
    this.camPaused = options.camPaused ?? false;
    this.monitorMuted = options.monitorMuted ?? true;
    this.audioProcessing = options.audioProcessing ?? false;
    this.initialOverrides = options.initialOverrides ?? {};

    this.intentionalStop = false;
    this.hasConnectedOnce = false;
    this.initialConnectAttempts = 0;
    this.reconnectAttempts = 0;
    this.setPhase("connecting");
    this.callbacks.onConnectionModeChange?.("webrtc");

    await this.openPeerConnection({ isReconnect: false });
  }

  private setPhase(phase: EngineStreamPhase): void {
    if (phase !== this.lastEmittedPhase) {
      this.lastEmittedPhase = phase;
      this.callbacks.onPhaseChange?.(phase);
    }
  }

  private failSession(message: string, stopReason: string): void {
    if (this.intentionalStop) return;
    this.intentionalStop = true;
    this.teardownPeer({ notifyEngine: true, keepalive: false });
    this.lastEmittedPhase = "error";
    this.callbacks.onError?.(message);
    this.callbacks.onPhaseChange?.("error");
    this.callbacks.onStopped?.(stopReason);
  }

  private updateBootstrap(assets: BootstrapStatus): void {
    this.bootstrapAssets = assets;
    this.callbacks.onBootstrapUpdate?.(this.bootstrapAssets);
  }

  private async resolveIceServers(isReconnect: boolean): Promise<RTCIceServer[]> {
    const conn = this.session.connection;
    const expMs = conn.iceServersExpiresAt ? Date.parse(conn.iceServersExpiresAt) : Number.NaN;
    const nearExpiry =
      conn.iceServersExpiresAt !== null &&
      (Number.isNaN(expMs) || expMs - this.deps.now() < 60_000);
    if (!isReconnect && !nearExpiry && conn.iceServers.length > 0) {
      return toRtcIceServers(conn.iceServers);
    }
    try {
      const refreshed = await this.deps.refreshIceServers(this.session.id);
      return toRtcIceServers(refreshed.iceServers);
    } catch {
      return toRtcIceServers(conn.iceServers);
    }
  }

  private buildOfferConfig(): HotSwapConfigInput {
    const hasVideo = this.activeModalities.includes("video");
    const hasVoice = this.activeModalities.includes("voice");

    const prompt = hasVideo
      ? (this.initialOverrides.prompt ?? this.session.initialConfig.prompt ?? undefined)
      : undefined;
    const refImageUrl = hasVideo
      ? (this.initialOverrides.ref_image_url ?? this.session.initialConfig.refImageUrl ?? undefined)
      : undefined;
    const refAudioUrl = hasVoice
      ? (this.initialOverrides.ref_audio_url ?? this.session.initialConfig.refAudioUrl ?? undefined)
      : undefined;

    return {
      ...(prompt !== undefined ? { prompt } : {}),
      ...(refImageUrl !== undefined ? { refImageUrl } : {}),
      ...(refAudioUrl !== undefined ? { refAudioUrl } : {}),
      ...(hasVideo
        ? {
            video: {
              enabled: true,
              ...this.session.initialConfig.video,
              ...this.initialOverrides.video,
            },
          }
        : {}),
      ...(hasVoice
        ? {
            audio: {
              enabled: true,
              ...this.session.initialConfig.audio,
              ...this.initialOverrides.audio,
            },
          }
        : {}),
    };
  }

  private async openPeerConnection(opts: { isReconnect: boolean }): Promise<void> {
    if (this.intentionalStop) return;
    const gen = ++this.connectGen;
    this.teardownPeer({ notifyEngine: false, keepalive: false });
    this.setPhase(opts.isReconnect ? "reconnecting" : "connecting");

    try {
      const iceServers = await this.resolveIceServers(opts.isReconnect);
      if (this.intentionalStop || gen !== this.connectGen) return;

      const pc = this.deps.createPeerConnection({
        iceServers,
        bundlePolicy: "max-bundle",
      });
      this.pc = pc;
      this.peerId = null;
      this.pendingIce = [];
      this.remoteStream = this.deps.createMediaStream();

      const hasVideo = this.activeModalities.includes("video");
      const hasVoice = this.activeModalities.includes("voice");

      if (hasVideo) {
        const videoTrack = await this.acquireVideoTrack();
        if (this.intentionalStop || gen !== this.connectGen) {
          this.stopOwnedTracks();
          pc.close();
          return;
        }
        videoTrack.enabled = !this.camPaused;
        const stream = this.deps.createMediaStream([videoTrack]);
        if (typeof pc.addTransceiver === "function") {
          const transceiver = pc.addTransceiver(videoTrack, {
            direction: "sendrecv",
            streams: [stream],
          });
          preferH264OnTransceiver(transceiver);
          this.videoSender = transceiver.sender;
        } else {
          this.videoSender = pc.addTrack(videoTrack, stream);
        }
        await applyOutboundVideoConstraints(
          this.videoSender,
          this.getTargetVideoCaptureOptions().fps,
        );
      }

      if (hasVoice) {
        const audioTrack = await this.acquireAudioTrack(this.micDeviceId);
        if (this.intentionalStop || gen !== this.connectGen) {
          this.stopOwnedTracks();
          pc.close();
          return;
        }
        audioTrack.enabled = !this.micMuted;
        const stream = this.deps.createMediaStream([audioTrack]);
        if (typeof pc.addTransceiver === "function") {
          const transceiver = pc.addTransceiver(audioTrack, {
            direction: "sendrecv",
            streams: [stream],
          });
          this.audioSender = transceiver.sender;
        } else {
          this.audioSender = pc.addTrack(audioTrack, stream);
        }
        this.attachInputLevelMeter(stream);
      }

      const dc = pc.createDataChannel("control", { ordered: true });
      this.controlDc = dc;
      this.wireDataChannel(dc, pc, gen);

      pc.ontrack = (event: RTCTrackEvent) => {
        if (this.pc !== pc || this.intentionalStop) return;
        this.handleRemoteTrack(event.track, event.receiver);
      };

      pc.onicecandidate = (event: RTCPeerConnectionIceEvent) => {
        if (this.pc !== pc || this.intentionalStop) return;
        const cand = event.candidate;
        if (!cand || !cand.candidate) return;
        const item: PendingIceCandidate = {
          candidate: cand.candidate,
          sdp_mline_index: cand.sdpMLineIndex ?? 0,
          sdp_mid: cand.sdpMid ?? null,
        };
        if (this.peerId) {
          void this.deps
            .sendIce(this.session.id, {
              peer_id: this.peerId,
              candidate: item.candidate,
              sdp_mline_index: item.sdp_mline_index,
              sdp_mid: item.sdp_mid,
            })
            .catch(() => {});
        } else {
          this.pendingIce.push(item);
        }
      };

      const handleConnState = () => {
        if (this.pc !== pc || this.intentionalStop) return;
        const connState = pc.connectionState;
        const iceState = pc.iceConnectionState;

        if (connState === "connected" || iceState === "connected" || iceState === "completed") {
          this.clearDisconnectGraceTimer();
          this.clearIceRestartFallbackTimer();
          this.iceRestartInFlight = false;
          this.iceRestartCount = 0;
          this.hasConnectedOnce = true;
          this.initialConnectAttempts = 0;
          this.reconnectAttempts = 0;
          this.setPhase("streaming");
          this.attachRemoteVideoElement();
          if (this.remoteAudioEl && !this.monitorMuted) {
            void this.remoteAudioEl.play?.().catch(() => {});
          }
          return;
        }

        if (connState === "failed" || iceState === "failed") {
          this.clearDisconnectGraceTimer();
          this.clearIceRestartFallbackTimer();
          if (
            this.hasConnectedOnce &&
            this.peerId &&
            !this.iceRestartInFlight &&
            this.iceRestartCount < MAX_ICE_RESTARTS_PER_PEER
          ) {
            void this.attemptIceRestart(pc, gen);
            return;
          }
          this.handleTransientFailure(gen);
          return;
        }

        if (connState === "disconnected" || iceState === "disconnected") {
          if (this.disconnectGraceTimer === null && !this.iceRestartInFlight) {
            this.disconnectGraceTimer = this.deps.setTimeoutFn(() => {
              this.disconnectGraceTimer = null;
              if (this.pc !== pc || this.intentionalStop) return;
              if (
                pc.connectionState === "disconnected" ||
                pc.iceConnectionState === "disconnected"
              ) {
                if (this.peerId && this.iceRestartCount < MAX_ICE_RESTARTS_PER_PEER) {
                  void this.attemptIceRestart(pc, gen);
                } else {
                  this.handleTransientFailure(gen);
                }
              }
            }, ICE_RESTART_DELAY_MS);
          }
        }
      };

      pc.onconnectionstatechange = handleConnState;
      pc.oniceconnectionstatechange = handleConnState;

      this.setPhase(opts.isReconnect ? "reconnecting" : "starting");
      const offer = await pc.createOffer();
      if (this.intentionalStop || gen !== this.connectGen) return;
      const lowLatencyOffer: RTCSessionDescriptionInit =
        offer.sdp !== undefined ? { ...offer, sdp: preferLowLatencyOpusInSdp(offer.sdp) } : offer;
      try {
        await pc.setLocalDescription(lowLatencyOffer);
      } catch {
        await pc.setLocalDescription(offer);
      }
      if (this.intentionalStop || gen !== this.connectGen) return;

      const offerSdp = pc.localDescription?.sdp ?? lowLatencyOffer.sdp ?? "";
      const answer = await this.deps.sendOffer(this.session.id, {
        sdp: offerSdp,
        type: "offer",
        config: this.buildOfferConfig(),
      });
      if (this.intentionalStop || gen !== this.connectGen) {
        void this.deps
          .closePeer(this.session.id, answer.peer_id, { keepalive: true })
          .catch(() => {});
        return;
      }

      this.peerId = answer.peer_id;
      this.updateBootstrap(answer.assets);
      await pc.setRemoteDescription({ type: "answer", sdp: answer.sdp });
      if (this.intentionalStop || gen !== this.connectGen) return;

      const queued = this.pendingIce.splice(0, this.pendingIce.length);
      for (const item of queued) {
        void this.deps
          .sendIce(this.session.id, {
            peer_id: answer.peer_id,
            candidate: item.candidate,
            sdp_mline_index: item.sdp_mline_index,
            sdp_mid: item.sdp_mid,
          })
          .catch(() => {});
      }

      this.scheduleTokenRefresh(this.session.connection.tokenExpiresAt);
    } catch (err) {
      if (this.intentionalStop || gen !== this.connectGen) return;
      this.teardownPeer({ notifyEngine: true, keepalive: false });
      this.handleTransientFailure(gen, err);
    }
  }

  private async attemptIceRestart(pc: RTCPeerConnection, gen: number): Promise<void> {
    if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen || !this.peerId) {
      return;
    }
    const activePeerId = this.peerId;
    this.iceRestartInFlight = true;
    this.iceRestartCount += 1;
    this.setPhase("reconnecting");

    try {
      const freshIce = await this.resolveIceServers(true);
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;

      if (typeof pc.setConfiguration === "function") {
        try {
          pc.setConfiguration({ iceServers: freshIce, bundlePolicy: "max-bundle" });
        } catch {
          // Some browsers disallow mutating ICE configuration on an existing peer
        }
      }
      if (typeof pc.restartIce === "function") {
        pc.restartIce();
      }

      const offer = await pc.createOffer({ iceRestart: true });
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;
      const lowLatencyOffer: RTCSessionDescriptionInit =
        offer.sdp !== undefined ? { ...offer, sdp: preferLowLatencyOpusInSdp(offer.sdp) } : offer;
      try {
        await pc.setLocalDescription(lowLatencyOffer);
      } catch {
        await pc.setLocalDescription(offer);
      }
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;

      const offerSdp = pc.localDescription?.sdp ?? lowLatencyOffer.sdp ?? "";
      const answer = await this.deps.sendIceRestart(this.session.id, {
        peer_id: activePeerId,
        sdp: offerSdp,
        type: "offer",
      });
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;

      await pc.setRemoteDescription({ type: "answer", sdp: answer.sdp });
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;

      this.clearIceRestartFallbackTimer();
      this.iceRestartFallbackTimer = this.deps.setTimeoutFn(() => {
        this.iceRestartFallbackTimer = null;
        this.iceRestartInFlight = false;
        if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;
        const ok =
          pc.connectionState === "connected" ||
          pc.iceConnectionState === "connected" ||
          pc.iceConnectionState === "completed";
        if (!ok) {
          this.handleTransientFailure(gen);
        }
      }, ICE_RESTART_TIMEOUT_MS);
    } catch (err) {
      this.iceRestartInFlight = false;
      this.clearIceRestartFallbackTimer();
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;
      this.handleTransientFailure(gen, err);
    }
  }

  private handleTransientFailure(gen: number, err?: unknown): void {
    if (this.intentionalStop || gen !== this.connectGen) return;
    this.teardownPeer({ notifyEngine: true, keepalive: false });

    if (!this.hasConnectedOnce) {
      if (this.initialConnectAttempts < INITIAL_CONNECT_BACKOFF_MS.length) {
        const delayMs = INITIAL_CONNECT_BACKOFF_MS[this.initialConnectAttempts] ?? 6_000;
        this.initialConnectAttempts += 1;
        this.setPhase("connecting");
        this.reconnectTimer = this.deps.setTimeoutFn(() => {
          this.reconnectTimer = null;
          void this.openPeerConnection({ isReconnect: false });
        }, delayMs);
        return;
      }
      this.failSession(
        err instanceof Error ? err.message : "Could not connect to your live studio.",
        "connect_failed",
      );
      return;
    }

    if (this.reconnectAttempts < RECONNECT_BACKOFF_MS.length) {
      const delayMs = RECONNECT_BACKOFF_MS[this.reconnectAttempts] ?? 6_000;
      this.reconnectAttempts += 1;
      this.setPhase("reconnecting");
      this.reconnectTimer = this.deps.setTimeoutFn(() => {
        this.reconnectTimer = null;
        void this.openPeerConnection({ isReconnect: true });
      }, delayMs);
      return;
    }

    this.failSession(
      err instanceof Error
        ? err.message
        : "Your live connection was interrupted. Please try again.",
      "reconnect_failed",
    );
  }

  private wireDataChannel(dc: RTCDataChannel, pc: RTCPeerConnection, gen: number): void {
    dc.addEventListener("open", () => {
      if (this.pc !== pc || this.intentionalStop || gen !== this.connectGen) return;
      this.startPingLoop();
      this.startNetworkStatsLoop(pc);
      if (this.camPaused || this.micMuted) {
        this.sendControl({
          type: "track_state",
          video_paused: this.camPaused,
          audio_muted: this.micMuted,
        });
      }
    });

    dc.addEventListener("message", (event: MessageEvent) => {
      if (this.pc !== pc || this.intentionalStop) return;
      if (typeof event.data !== "string") return;
      let parsed: EngineControlServerMessage | null = null;
      try {
        parsed = JSON.parse(event.data) as EngineControlServerMessage;
      } catch {
        return;
      }
      if (parsed) {
        this.handleControlMessage(parsed);
      }
    });
  }

  private handleControlMessage(msg: EngineControlServerMessage): void {
    switch (msg.type) {
      case "ready": {
        this.updateBootstrap(msg.assets);
        this.hasConnectedOnce = true;
        this.initialConnectAttempts = 0;
        this.reconnectAttempts = 0;
        this.setPhase("streaming");
        this.attachRemoteVideoElement();
        break;
      }
      case "auth_ok": {
        this.updateBootstrap(msg.assets);
        break;
      }
      case "config_updated": {
        this.updateBootstrap(msg.assets);
        break;
      }
      case "pong": {
        if (typeof msg.t === "number") {
          this.lastRttMs = Math.max(0, Math.round(this.deps.now() - msg.t));
        }
        break;
      }
      case "sync_stats": {
        break;
      }
      case "speech_active": {
        this.callbacks.onSpeechActive?.(msg.active);
        break;
      }
      case "dropped": {
        this.callbacks.onDroppedFrame?.();
        break;
      }
      case "session_superseded": {
        this.failSession(msg.message, "superseded");
        break;
      }
      case "stopped": {
        this.intentionalStop = true;
        this.teardownPeer({ notifyEngine: false, keepalive: false });
        this.lastEmittedPhase = "disconnected";
        this.callbacks.onPhaseChange?.("disconnected");
        this.callbacks.onStopped?.("Session stopped");
        break;
      }
      case "error": {
        if (msg.code === "auth_failed" || msg.code === "token_expired") {
          this.failSession(msg.message, msg.code);
        } else if (!this.intentionalStop) {
          this.callbacks.onError?.(msg.message);
        }
        break;
      }
    }
  }

  private attachRemoteVideoElement(): void {
    if (!this.remoteVideoEl || !this.remoteVideoStream) return;
    this.remoteVideoEl.muted = true;
    if (this.remoteVideoEl.srcObject !== this.remoteVideoStream) {
      this.remoteVideoEl.srcObject = this.remoteVideoStream;
    }
    void this.remoteVideoEl.play?.().catch(() => {});
  }

  private getTargetVideoCaptureOptions(): { width: number; height: number; fps: number } {
    const videoCfg = {
      ...this.session.initialConfig.video,
      ...this.initialOverrides.video,
    };
    const cfgW =
      typeof videoCfg.width === "number" && videoCfg.width > 0 ? videoCfg.width : undefined;
    const cfgH =
      typeof videoCfg.height === "number" && videoCfg.height > 0 ? videoCfg.height : undefined;
    const isPortrait = cfgW !== undefined && cfgH !== undefined && cfgH > cfgW;
    // Request at least standard 720p (1280x720 or 720x1280) so UVC cameras never fall back to
    // 4:3 640x480 and double-crop/upscale into JoyAI's 480p xVAE.
    const floorW = isPortrait ? DEFAULT_CAPTURE_HEIGHT : DEFAULT_CAPTURE_WIDTH;
    const floorH = isPortrait ? DEFAULT_CAPTURE_WIDTH : DEFAULT_CAPTURE_HEIGHT;
    const width = cfgW !== undefined ? Math.max(cfgW, floorW) : floorW;
    const height = cfgH !== undefined ? Math.max(cfgH, floorH) : floorH;
    const fps =
      typeof videoCfg.fps === "number" && videoCfg.fps > 0 ? videoCfg.fps : DEFAULT_CAPTURE_FPS;
    return { width, height, fps };
  }

  private handleRemoteTrack(track: MediaStreamTrack, receiver?: RTCRtpReceiver | null): void {
    if (receiver) {
      const targetMs =
        track.kind === "audio" ? AUDIO_JITTER_BUFFER_TARGET_MS : VIDEO_JITTER_BUFFER_TARGET_MS;
      try {
        if ("jitterBufferTarget" in receiver) {
          (receiver as RTCRtpReceiver & { jitterBufferTarget: number | null }).jitterBufferTarget =
            targetMs;
        }
      } catch {
        // Non-fatal: older browsers may reject or lack jitterBufferTarget
      }
    }

    if (!this.remoteStream) {
      this.remoteStream = this.deps.createMediaStream();
    }
    const existing = this.remoteStream.getTracks().filter((t) => t.kind === track.kind);
    for (const old of existing) {
      this.remoteStream.removeTrack(old);
    }
    this.remoteStream.addTrack(track);

    if (track.kind === "video") {
      this.remoteVideoStream = this.deps.createMediaStream([track]);
      this.attachRemoteVideoElement();
      track.onunmute = () => {
        if (!this.intentionalStop) {
          this.attachRemoteVideoElement();
        }
      };
      return;
    }

    if (track.kind === "audio") {
      const audioOnlyStream = this.deps.createMediaStream([track]);
      if (!this.remoteAudioEl) {
        const audioEl = this.deps.createAudioElement();
        if (audioEl) {
          audioEl.autoplay = true;
          this.remoteAudioEl = audioEl;
        }
      }
      if (this.remoteAudioEl) {
        // Attach remote WebRTC audio track to an <audio> element so Chromium always decodes it
        this.remoteAudioEl.muted = this.monitorMuted;
        this.remoteAudioEl.srcObject = audioOnlyStream;
        if (this.speakerDeviceId && typeof this.remoteAudioEl.setSinkId === "function") {
          void this.remoteAudioEl.setSinkId(this.speakerDeviceId).catch(() => {});
        }
        void this.remoteAudioEl.play?.().catch(() => {});
      }
      this.attachOutputLevelMeter(audioOnlyStream);
    }
  }

  private async acquireVideoTrack(): Promise<MediaStreamTrack> {
    const existingStream = this.localVideoEl?.srcObject;
    if (existingStream && typeof (existingStream as MediaStream).getVideoTracks === "function") {
      const liveTrack = (existingStream as MediaStream)
        .getVideoTracks()
        .find((t) => t.readyState === "live");
      if (liveTrack) {
        clearMotionDegradationHint(liveTrack);
        return liveTrack;
      }
    }
    const stream = await this.deps.getUserMedia({
      video: buildCameraConstraints({
        ...(this.cameraDeviceId ? { deviceId: this.cameraDeviceId } : {}),
        ...this.getTargetVideoCaptureOptions(),
      }),
    });
    const track = stream.getVideoTracks()[0];
    if (!track) {
      throw new Error("No video track available from camera.");
    }
    clearMotionDegradationHint(track);
    this.ownedVideoTrack = track;
    return track;
  }

  private async acquireAudioTrack(deviceId?: string): Promise<MediaStreamTrack> {
    const stream = await this.deps.getUserMedia({
      audio: buildMicrophoneConstraints({
        ...(deviceId ? { deviceId } : {}),
        audioProcessing: this.audioProcessing,
      }),
    });
    const track = stream.getAudioTracks()[0];
    if (!track) {
      throw new Error("No audio track available from microphone.");
    }
    if (this.ownedAudioTrack && this.ownedAudioTrack !== track) {
      this.ownedAudioTrack.stop();
    }
    this.ownedAudioTrack = track;
    return track;
  }

  private ensureMeterContext(): AudioContext | null {
    if (!this.meterCtx) {
      this.meterCtx = this.deps.createAudioContext();
    }
    if (this.meterCtx && this.meterCtx.state === "suspended") {
      void this.meterCtx.resume?.().catch(() => {});
    }
    return this.meterCtx;
  }

  private ensureMeterLoop(): void {
    if (this.meterTimer !== null) return;
    let inBuf: Float32Array<ArrayBuffer> | null = null;
    let outBuf: Float32Array<ArrayBuffer> | null = null;
    this.meterTimer = this.deps.setIntervalFn(() => {
      if (this.inputAnalyser) {
        if (!inBuf || inBuf.length !== this.inputAnalyser.fftSize) {
          inBuf = new Float32Array(new ArrayBuffer(this.inputAnalyser.fftSize * 4));
        }
        this.inputAnalyser.getFloatTimeDomainData(inBuf);
        this.callbacks.onInputLevel?.(this.micMuted ? 0 : computeRms(inBuf));
      }
      if (this.outputAnalyser) {
        if (!outBuf || outBuf.length !== this.outputAnalyser.fftSize) {
          outBuf = new Float32Array(new ArrayBuffer(this.outputAnalyser.fftSize * 4));
        }
        this.outputAnalyser.getFloatTimeDomainData(outBuf);
        this.callbacks.onOutputLevel?.(computeRms(outBuf));
      }
    }, 50);
  }

  private attachInputLevelMeter(stream: MediaStream): void {
    const ctx = this.ensureMeterContext();
    if (!ctx) return;
    try {
      this.inputMeterSource?.disconnect();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      this.inputMeterSource = source;
      this.inputAnalyser = analyser;
      this.ensureMeterLoop();
    } catch {
      // Non-fatal in headless/test environments
    }
  }

  private attachOutputLevelMeter(stream: MediaStream): void {
    const ctx = this.ensureMeterContext();
    if (!ctx) return;
    try {
      this.outputMeterSource?.disconnect();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      this.outputMeterSource = source;
      this.outputAnalyser = analyser;
      this.ensureMeterLoop();
    } catch {
      // Non-fatal in headless/test environments
    }
  }

  private startPingLoop(): void {
    if (this.pingTimer !== null) {
      this.deps.clearIntervalFn(this.pingTimer);
    }
    this.pingTimer = this.deps.setIntervalFn(() => {
      this.sendControl({ type: "ping", t: this.deps.now() });
    }, 5_000);
  }

  private startNetworkStatsLoop(pc: RTCPeerConnection): void {
    if (this.statsTimer !== null) {
      this.deps.clearIntervalFn(this.statsTimer);
      this.statsTimer = null;
    }
    if (typeof pc.getStats !== "function") return;
    this.statsTimer = this.deps.setIntervalFn(() => {
      if (this.pc !== pc || this.intentionalStop) return;
      void this.collectAndReportNetworkStats(pc);
    }, NETWORK_STATS_INTERVAL_MS);
  }

  private async collectAndReportNetworkStats(pc: RTCPeerConnection): Promise<void> {
    if (this.pc !== pc || this.intentionalStop || this.controlDc?.readyState !== "open") return;
    try {
      const report = await pc.getStats();
      if (this.pc !== pc || this.intentionalStop) return;

      let maxLoss: number | undefined;
      let maxJitterMs: number | undefined;
      let rttMs: number | undefined;
      let availableDownlinkBps: number | undefined;
      let audioJitterBufferMs: number | undefined;
      let videoJitterBufferMs: number | undefined;

      report.forEach((rawStat) => {
        const stat = rawStat as Record<string, unknown>;
        const kind = stat["type"];
        if (kind === "inbound-rtp") {
          const id = String(stat["id"] ?? stat["ssrc"] ?? "inbound");
          const received = Number(stat["packetsReceived"] ?? 0);
          const lost = Number(stat["packetsLost"] ?? 0);
          const mediaKind = String(stat["kind"] ?? stat["mediaType"] ?? "");
          const rawJbDelayS = stat["jitterBufferDelay"];
          const rawJbEmitted = stat["jitterBufferEmittedCount"];
          const jbDelayS = typeof rawJbDelayS === "number" ? rawJbDelayS : Number.NaN;
          const jbEmitted = typeof rawJbEmitted === "number" ? rawJbEmitted : Number.NaN;
          const hasJbSample =
            Number.isFinite(jbDelayS) &&
            jbDelayS >= 0 &&
            Number.isFinite(jbEmitted) &&
            jbEmitted >= 0;

          const prev = this.prevRxStats.get(id);
          if (prev) {
            const dRecv = Math.max(0, received - prev.received);
            const dLost = Math.max(0, lost - prev.lost);
            const total = dRecv + dLost;
            if (total > 0) {
              const frac = Math.min(1, dLost / total);
              maxLoss = maxLoss === undefined ? frac : Math.max(maxLoss, frac);
            }
            if (hasJbSample && prev.jbDelayS !== undefined && prev.jbEmitted !== undefined) {
              const dDelay = jbDelayS - prev.jbDelayS;
              const dEmitted = jbEmitted - prev.jbEmitted;
              if (dDelay >= 0 && dEmitted > 0) {
                const avgMs = (dDelay / dEmitted) * 1000;
                if (mediaKind === "audio") {
                  audioJitterBufferMs = avgMs;
                  this.lastJitterBufferMs.audio = Number(avgMs.toFixed(1));
                } else if (mediaKind === "video") {
                  videoJitterBufferMs = avgMs;
                  this.lastJitterBufferMs.video = Number(avgMs.toFixed(1));
                }
              }
            }
          }
          this.prevRxStats.set(id, {
            received,
            lost,
            ...(hasJbSample ? { jbDelayS, jbEmitted } : {}),
          });

          const jitterS = Number(stat["jitter"]);
          if (Number.isFinite(jitterS) && jitterS >= 0) {
            const jMs = jitterS * 1000;
            maxJitterMs = maxJitterMs === undefined ? jMs : Math.max(maxJitterMs, jMs);
          }
        } else if (kind === "candidate-pair") {
          const state = stat["state"];
          const selected = stat["nominated"] === true || state === "succeeded";
          if (!selected) return;
          const curRttS = Number(stat["currentRoundTripTime"]);
          if (Number.isFinite(curRttS) && curRttS >= 0) {
            rttMs = curRttS * 1000;
          }
          const bwe = Number(stat["availableIncomingBitrate"]);
          if (Number.isFinite(bwe) && bwe > 0) {
            availableDownlinkBps = bwe;
          }
        }
      });

      if (
        maxLoss !== undefined ||
        rttMs !== undefined ||
        maxJitterMs !== undefined ||
        availableDownlinkBps !== undefined ||
        audioJitterBufferMs !== undefined ||
        videoJitterBufferMs !== undefined
      ) {
        this.sendControl({
          type: "network_stats",
          ...(maxLoss !== undefined ? { rx_loss_fraction: Number(maxLoss.toFixed(4)) } : {}),
          ...(rttMs !== undefined ? { rtt_ms: Number(rttMs.toFixed(1)) } : {}),
          ...(maxJitterMs !== undefined ? { jitter_ms: Number(maxJitterMs.toFixed(1)) } : {}),
          ...(availableDownlinkBps !== undefined
            ? { available_downlink_bps: Math.round(availableDownlinkBps) }
            : {}),
          ...(audioJitterBufferMs !== undefined
            ? { audio_jitter_buffer_ms: Number(audioJitterBufferMs.toFixed(1)) }
            : {}),
          ...(videoJitterBufferMs !== undefined
            ? { video_jitter_buffer_ms: Number(videoJitterBufferMs.toFixed(1)) }
            : {}),
        });
      }
    } catch {
      // Non-fatal: engine still polls RTCP Receiver Reports directly
    }
  }

  private scheduleTokenRefresh(expiresAtIso: string | null): void {
    if (this.refreshTimer !== null) {
      this.deps.clearTimeoutFn(this.refreshTimer);
      this.refreshTimer = null;
    }
    const now = this.deps.now();
    const parsedMs = expiresAtIso ? Date.parse(expiresAtIso) : Number.NaN;
    const expiresMs = Number.isFinite(parsedMs) ? parsedMs : now + 12 * 60_000;
    const delayMs = Math.min(10 * 60_000, Math.max(30_000, expiresMs - now - 120_000));
    this.refreshTimer = this.deps.setTimeoutFn(() => {
      this.refreshTimer = null;
      void this.refreshAuthToken();
    }, delayMs);
  }

  private async refreshAuthToken(): Promise<void> {
    if (this.intentionalStop) return;
    if (this.controlDc?.readyState !== "open") {
      this.refreshTimer = this.deps.setTimeoutFn(() => {
        this.refreshTimer = null;
        void this.refreshAuthToken();
      }, 5_000);
      return;
    }
    try {
      const minted = await this.deps.mintToken(this.session.id, {
        modalities: [...this.activeModalities],
      });
      if (this.intentionalStop) return;
      this.sendControl({ type: "auth_refresh", token: minted.token });
      this.scheduleTokenRefresh(minted.expiresAt);
    } catch (err) {
      if (this.intentionalStop) return;
      this.callbacks.onError?.(
        err instanceof Error ? err.message : "Failed to refresh session token.",
      );
      this.refreshTimer = this.deps.setTimeoutFn(() => {
        this.refreshTimer = null;
        void this.refreshAuthToken();
      }, 15_000);
    }
  }

  private sendControl(msg: EngineControlClientMessage): void {
    const dc = this.controlDc;
    if (dc && dc.readyState === "open") {
      try {
        dc.send(JSON.stringify(msg));
      } catch {
        // Ignore transient send race while closing
      }
    }
  }

  updateConfig(patch: {
    prompt?: string | null;
    ref_image_url?: string | null;
    ref_image_base64?: string | null;
    clear_ref_image?: boolean;
    ref_audio_url?: string | null;
    ref_audio_base64?: string | null;
    video?: VideoStartConfig | null;
    audio?: AudioStartConfig | null;
  }): void {
    const payload = {
      ...(patch.prompt !== undefined ? { prompt: patch.prompt } : {}),
      ...(patch.ref_image_url !== undefined ? { ref_image_url: patch.ref_image_url } : {}),
      ...(patch.ref_image_base64 !== undefined ? { ref_image_base64: patch.ref_image_base64 } : {}),
      ...(patch.clear_ref_image !== undefined ? { clear_ref_image: patch.clear_ref_image } : {}),
      ...(patch.video !== undefined ? { video: patch.video } : {}),
      ...(patch.ref_audio_url !== undefined ? { ref_audio_url: patch.ref_audio_url } : {}),
      ...(patch.ref_audio_base64 !== undefined ? { ref_audio_base64: patch.ref_audio_base64 } : {}),
      ...(patch.audio !== undefined ? { audio: patch.audio } : {}),
    };
    if (Object.keys(payload).length > 0) {
      this.sendControl({ type: "update_config", ...payload });
    }
  }

  setMicMuted(muted: boolean): void {
    this.micMuted = muted;
    if (this.audioSender?.track) {
      this.audioSender.track.enabled = !muted;
    }
    this.sendControl({ type: "track_state", audio_muted: muted });
  }

  setCamPaused(paused: boolean): void {
    this.camPaused = paused;
    if (this.videoSender?.track) {
      this.videoSender.track.enabled = !paused;
    }
    this.sendControl({ type: "track_state", video_paused: paused });
  }

  setMonitorMuted(muted: boolean): void {
    this.monitorMuted = muted;
    if (this.remoteAudioEl) {
      this.remoteAudioEl.muted = muted;
      if (!muted) {
        void this.remoteAudioEl.play?.().catch(() => {});
      }
    }
  }

  async setCameraStream(stream: MediaStream | null): Promise<void> {
    if (!this.videoSender || !stream) return;
    const track = stream.getVideoTracks().find((t) => t.readyState === "live");
    if (!track) return;
    clearMotionDegradationHint(track);
    track.enabled = !this.camPaused;
    if (this.ownedVideoTrack && this.ownedVideoTrack !== track) {
      this.ownedVideoTrack.stop();
      this.ownedVideoTrack = null;
    }
    await this.videoSender.replaceTrack(track);
  }

  async setCameraDevice(deviceId?: string): Promise<void> {
    this.cameraDeviceId = deviceId;
    if (!this.videoSender) return;
    const stream = await this.deps.getUserMedia({
      video: buildCameraConstraints({
        ...(deviceId ? { deviceId } : {}),
        ...this.getTargetVideoCaptureOptions(),
      }),
    });
    const track = stream.getVideoTracks()[0];
    if (!track) return;
    clearMotionDegradationHint(track);
    track.enabled = !this.camPaused;
    if (this.ownedVideoTrack && this.ownedVideoTrack !== track) {
      this.ownedVideoTrack.stop();
    }
    this.ownedVideoTrack = track;
    await this.videoSender.replaceTrack(track);
  }

  async setMicDevice(deviceId?: string): Promise<void> {
    this.micDeviceId = deviceId;
    if (!this.audioSender) return;
    const track = await this.acquireAudioTrack(deviceId);
    track.enabled = !this.micMuted;
    await this.audioSender.replaceTrack(track);
    this.attachInputLevelMeter(this.deps.createMediaStream([track]));
  }

  async setAudioProcessing(enabled: boolean): Promise<void> {
    const previous = this.audioProcessing;
    this.audioProcessing = enabled;
    if (!this.audioSender) return;
    try {
      const track = await this.acquireAudioTrack(this.micDeviceId);
      track.enabled = !this.micMuted;
      await this.audioSender.replaceTrack(track);
      this.attachInputLevelMeter(this.deps.createMediaStream([track]));
    } catch (err) {
      this.audioProcessing = previous;
      throw err;
    }
  }

  async setSpeakerDevice(deviceId: string): Promise<void> {
    this.speakerDeviceId = deviceId;
    if (this.remoteAudioEl && typeof this.remoteAudioEl.setSinkId === "function") {
      await this.remoteAudioEl.setSinkId(deviceId);
    }
  }

  setRemoteVideoElement(el: HTMLVideoElement | null): void {
    if (this.remoteVideoEl && this.remoteVideoEl !== el) {
      this.remoteVideoEl.srcObject = null;
    }
    this.remoteVideoEl = el;
    if (el && this.remoteVideoStream) {
      this.attachRemoteVideoElement();
    }
  }

  getOutputStream(): MediaStream | null {
    return this.remoteStream;
  }

  getRttMs(): number | null {
    return this.lastRttMs;
  }

  getJitterBufferStats(): { readonly audioMs: number | null; readonly videoMs: number | null } {
    return {
      audioMs: this.lastJitterBufferMs.audio,
      videoMs: this.lastJitterBufferMs.video,
    };
  }

  getConnectionMode(): "webrtc" {
    return "webrtc";
  }

  stop(options?: { readonly keepalive?: boolean }): void {
    this.intentionalStop = true;
    this.connectGen += 1;
    this.sendControl({ type: "stop" });
    this.teardownPeer({ notifyEngine: true, keepalive: options?.keepalive ?? true });
    this.lastEmittedPhase = "disconnected";
    this.callbacks.onPhaseChange?.("disconnected");
  }

  private clearTimers(): void {
    if (this.pingTimer !== null) {
      this.deps.clearIntervalFn(this.pingTimer);
      this.pingTimer = null;
    }
    if (this.statsTimer !== null) {
      this.deps.clearIntervalFn(this.statsTimer);
      this.statsTimer = null;
    }
    if (this.refreshTimer !== null) {
      this.deps.clearTimeoutFn(this.refreshTimer);
      this.refreshTimer = null;
    }
    if (this.reconnectTimer !== null) {
      this.deps.clearTimeoutFn(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.clearDisconnectGraceTimer();
    this.clearIceRestartFallbackTimer();
  }

  private clearDisconnectGraceTimer(): void {
    if (this.disconnectGraceTimer !== null) {
      this.deps.clearTimeoutFn(this.disconnectGraceTimer);
      this.disconnectGraceTimer = null;
    }
  }

  private clearIceRestartFallbackTimer(): void {
    if (this.iceRestartFallbackTimer !== null) {
      this.deps.clearTimeoutFn(this.iceRestartFallbackTimer);
      this.iceRestartFallbackTimer = null;
    }
  }

  private stopOwnedTracks(): void {
    if (this.ownedVideoTrack) {
      try {
        this.ownedVideoTrack.stop();
      } catch {
        // ignore
      }
      this.ownedVideoTrack = null;
    }
    if (this.ownedAudioTrack) {
      try {
        this.ownedAudioTrack.stop();
      } catch {
        // ignore
      }
      this.ownedAudioTrack = null;
    }
  }

  private teardownMeters(): void {
    if (this.meterTimer !== null) {
      this.deps.clearIntervalFn(this.meterTimer);
      this.meterTimer = null;
    }
    try {
      this.inputMeterSource?.disconnect();
    } catch {
      // ignore
    }
    try {
      this.outputMeterSource?.disconnect();
    } catch {
      // ignore
    }
    this.inputMeterSource = null;
    this.outputMeterSource = null;
    this.inputAnalyser = null;
    this.outputAnalyser = null;
    if (this.meterCtx) {
      void this.meterCtx.close?.().catch(() => {});
      this.meterCtx = null;
    }
  }

  private teardownPeer(opts: { notifyEngine: boolean; keepalive: boolean }): void {
    this.clearTimers();
    this.teardownMeters();

    const activePeerId = this.peerId;
    this.peerId = null;
    this.pendingIce = [];
    this.iceRestartInFlight = false;
    this.iceRestartCount = 0;
    this.prevRxStats.clear();
    this.lastJitterBufferMs = { audio: null, video: null };

    if (opts.notifyEngine && activePeerId) {
      void this.deps
        .closePeer(this.session.id, activePeerId, { keepalive: opts.keepalive })
        .catch(() => {});
    }

    if (this.controlDc) {
      try {
        this.controlDc.close();
      } catch {
        // ignore
      }
      this.controlDc = null;
    }

    if (this.pc) {
      try {
        this.pc.ontrack = null;
        this.pc.onicecandidate = null;
        this.pc.onconnectionstatechange = null;
        this.pc.oniceconnectionstatechange = null;
        this.pc.close();
      } catch {
        // ignore
      }
      this.pc = null;
    }

    this.videoSender = null;
    this.audioSender = null;
    this.stopOwnedTracks();

    if (this.remoteVideoEl) {
      this.remoteVideoEl.srcObject = null;
    }
    if (this.remoteAudioEl) {
      this.remoteAudioEl.srcObject = null;
    }
    this.remoteVideoStream = null;
    this.remoteStream = null;
  }
}

function computeRms(buf: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const s = buf[i] ?? 0;
    sum += s * s;
  }
  return Math.min(1, Math.sqrt(sum / Math.max(1, buf.length)) * 4);
}
