import {
  makeAVSyncEngine,
  type AVSyncEngine,
  type SyncMode,
  type TrackState,
} from "@metamorph/av-sync";
import {
  AudioCodec,
  FrameFlags,
  Track,
  VideoCodec,
  audioCodecFromName,
  packFrame,
  unpackFrame,
  videoCodecFromName,
  type AudioStartConfig,
  type BootstrapStatus,
  type EngineWsClientMessage,
  type Modality,
  type VideoCodecName,
  type VideoStartConfig,
} from "@metamorph/shared";

import {
  mintSessionToken,
  type ExtendedEngineWsServerMessage,
  type SessionConnectionInfo,
  type SessionDetail,
} from "@/lib/api-client";

import { AudioPipeline } from "./audio-pipeline";
import { VideoPipeline } from "./video-pipeline";

export type EngineStreamPhase =
  | "disconnected"
  | "connecting"
  | "authenticating"
  | "starting"
  | "streaming"
  | "reconnecting"
  | "error";

export type VideoActivityState = "editing" | "session_reset" | null;

export interface RealtimeTelemetry {
  readonly syncActive: boolean;
  readonly syncMode: SyncMode;
  readonly videoState: TrackState;
  readonly audioState: TrackState;
  readonly videoLatencyMs: number;
  readonly audioLatencyMs: number;
  readonly videoJitterMs: number;
  readonly audioJitterMs: number;
  readonly targetLatencyMs: number;
  readonly offsetMs: number;
  readonly avOffsetMs: number;
  readonly audioDriftMs: number;
  readonly audioPlaybackRate: number;
  readonly audioOutputLatencyMs: number;
  readonly manualOffsetMs: number;
  readonly audioHoldMs: number;
  readonly videoHoldMs: number;
  readonly videoQueueLength: number;
  readonly audioBufferedMs: number;
  readonly droppedVideoFrames: number;
  readonly audioUnderruns: number;
  readonly rttMs: number | null;
  readonly framesInVideo: number;
  readonly framesOutVideo: number;
  readonly framesInAudio: number;
  readonly framesOutAudio: number;
}

export interface RealtimeSessionCallbacks {
  onPhaseChange?: (phase: EngineStreamPhase) => void;
  onConnectionModeChange?: (mode: "relay") => void;
  onVideoActivityChange?: (activity: VideoActivityState, reason?: string | null) => void;
  onDroppedFrame?: () => void;
  onTelemetry?: (telemetry: RealtimeTelemetry) => void;
  onBootstrapUpdate?: (assets: BootstrapStatus) => void;
  onInputLevel?: (rms: number) => void;
  onOutputLevel?: (rms: number) => void;
  onSpeechActive?: (active: boolean) => void;
  onError?: (message: string) => void;
  onStopped?: (reason?: string) => void;
}

interface ModalitySocketState {
  readonly modality: Modality;
  ws: WebSocket | null;
  phase: EngineStreamPhase;
  hasSentInitialStart: boolean;
  hasAuthenticatedOnce: boolean;
  initialConnectAttempts: number;
  reconnectAttempts: number;
  pingTimer: number | null;
  refreshTimer: number | null;
  reconnectTimer: number | null;
  rttMs: number | null;
}

const INITIAL_CONNECT_BACKOFF_MS = [1_500, 2_500, 4_000, 5_000, 6_000, 6_000] as const;
const RECONNECT_BACKOFF_MS = [1_000, 2_000, 4_000, 6_000] as const;
const TELEMETRY_INTERVAL_MS = 250;

function makeSocketState(modality: Modality): ModalitySocketState {
  return {
    modality,
    ws: null,
    phase: "disconnected",
    hasSentInitialStart: false,
    hasAuthenticatedOnce: false,
    initialConnectAttempts: 0,
    reconnectAttempts: 0,
    pingTimer: null,
    refreshTimer: null,
    reconnectTimer: null,
    rttMs: null,
  };
}

export class RealtimeSessionClient {
  private readonly activeModalities: ReadonlyArray<Modality>;
  private readonly sockets = new Map<Modality, ModalitySocketState>();
  private audioPipeline: AudioPipeline | null = null;
  private videoPipeline: VideoPipeline | null = null;
  private audioBlockTimeMs = 400;
  private readonly syncEngine: AVSyncEngine<Uint8Array> = makeAVSyncEngine<Uint8Array>();
  private telemetryTimer: number | null = null;
  private videoSeq = 0;
  private audioSeq = 0;
  private latestFrames = {
    inVideo: 0,
    outVideo: 0,
    inAudio: 0,
    outAudio: 0,
  };
  private bootstrapAssets: BootstrapStatus = {
    has_prompt: false,
    prompt_preview: null,
    has_ref_image: false,
    has_ref_audio: false,
    voice_ready: false,
    video_ready: false,
  };
  private session: SessionDetail;
  private callbacks: RealtimeSessionCallbacks;
  private videoEl: HTMLVideoElement | null = null;
  private renderCanvas: HTMLCanvasElement | null = null;
  private micDeviceId?: string;
  private speakerDeviceId?: string;
  private micMuted = false;
  private camPaused = false;
  private monitorMuted = true;
  private manualAvOffsetMs = 0;
  private preferredVideoCodec: VideoCodecName = "mjpeg";
  private initialOverrides: {
    prompt?: string | null;
    ref_image_url?: string | null;
    ref_audio_url?: string | null;
    video?: VideoStartConfig | null;
    audio?: AudioStartConfig | null;
  } = {};

  private intentionalStop = false;
  private lastEmittedPhase: EngineStreamPhase = "disconnected";

  constructor(session: SessionDetail, callbacks: RealtimeSessionCallbacks) {
    this.session = session;
    this.callbacks = callbacks;
    const unique: Array<Modality> = [];
    for (const m of session.modalities) {
      if (!unique.includes(m)) unique.push(m);
    }
    this.activeModalities = unique.length > 0 ? unique : ["video"];
    for (const m of this.activeModalities) {
      this.sockets.set(m, makeSocketState(m));
    }
  }

  async connect(options: {
    videoEl: HTMLVideoElement | null;
    renderCanvas: HTMLCanvasElement | null;
    micDeviceId?: string;
    speakerDeviceId?: string;
    micMuted?: boolean;
    camPaused?: boolean;
    monitorMuted?: boolean;
    manualAvOffsetMs?: number;
    preferredVideoCodec?: VideoCodecName;
    initialOverrides?: {
      prompt?: string | null;
      ref_image_url?: string | null;
      ref_audio_url?: string | null;
      video?: VideoStartConfig | null;
      audio?: AudioStartConfig | null;
    };
  }): Promise<void> {
    this.videoEl = options.videoEl;
    this.renderCanvas = options.renderCanvas;
    this.micDeviceId = options.micDeviceId;
    this.speakerDeviceId = options.speakerDeviceId;
    this.micMuted = options.micMuted ?? false;
    this.camPaused = options.camPaused ?? false;
    this.monitorMuted = options.monitorMuted ?? true;
    this.setManualAvOffsetMs(options.manualAvOffsetMs ?? 0);
    this.preferredVideoCodec = options.preferredVideoCodec ?? "mjpeg";
    this.initialOverrides = options.initialOverrides ?? {};

    this.intentionalStop = false;
    for (const state of this.sockets.values()) {
      state.hasAuthenticatedOnce = false;
      state.initialConnectAttempts = 0;
      state.reconnectAttempts = 0;
      state.phase = "connecting";
    }
    this.emitAggregatePhase();

    await Promise.all(
      this.activeModalities.map((modality) => this.openSocket(modality, { isReconnect: false })),
    );
  }

  private getConnectionInfo(modality: Modality): SessionConnectionInfo {
    return this.session.connections?.[modality] ?? this.session.connection;
  }

  private emitAggregatePhase(): void {
    const phases = [...this.sockets.values()].map((s) => s.phase);
    let next: EngineStreamPhase = "disconnected";
    if (phases.includes("error")) next = "error";
    else if (phases.every((p) => p === "streaming")) next = "streaming";
    else if (phases.includes("reconnecting")) next = "reconnecting";
    else if (phases.includes("starting")) next = "starting";
    else if (phases.includes("authenticating")) next = "authenticating";
    else if (phases.includes("connecting")) next = "connecting";

    if (next !== this.lastEmittedPhase) {
      this.lastEmittedPhase = next;
      this.callbacks.onPhaseChange?.(next);
    }
  }

  private failSession(message: string, stopReason: string): void {
    if (this.intentionalStop) return;
    this.intentionalStop = true;
    this.closeAllSocketsAndPipelines();
    this.lastEmittedPhase = "error";
    this.callbacks.onError?.(message);
    this.callbacks.onPhaseChange?.("error");
    this.callbacks.onStopped?.(stopReason);
  }

  private handleAsyncOpenFailure(err: unknown): void {
    this.failSession(
      err instanceof Error ? err.message : "Could not connect to your live studio.",
      "connect_failed",
    );
  }

  private async openSocket(modality: Modality, opts: { isReconnect: boolean }): Promise<void> {
    if (this.intentionalStop) return;
    const state = this.sockets.get(modality);
    if (!state) return;

    state.phase = opts.isReconnect ? "reconnecting" : "connecting";
    this.emitAggregatePhase();

    const conn = this.getConnectionInfo(modality);
    let token = !opts.isReconnect ? conn.token : null;
    let tokenExpiresAt = !opts.isReconnect ? conn.tokenExpiresAt : null;
    const expiresAtMs = tokenExpiresAt ? Date.parse(tokenExpiresAt) : Number.NaN;
    const tokenNearExpiry = Number.isNaN(expiresAtMs) || expiresAtMs - Date.now() < 60_000;
    if (!token || tokenNearExpiry) {
      try {
        const minted = await mintSessionToken(this.session.id, { modalities: [modality] });
        token = minted.token;
        tokenExpiresAt = minted.expiresAt;
      } catch (err) {
        if (this.intentionalStop) return;
        throw err;
      }
    }

    if (this.intentionalStop) return;

    const url = this.resolveRelayWsUrl(conn, token);
    this.callbacks.onConnectionModeChange?.("relay");

    state.hasSentInitialStart = false;

    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.addEventListener("open", () => {
      if (state.ws !== ws) return;
      state.phase = "authenticating";
      this.emitAggregatePhase();
      this.sendJson(state, { type: "auth", token });
      this.scheduleTokenRefresh(state, tokenExpiresAt);
    });

    ws.addEventListener("message", (event) => {
      if (state.ws !== ws) return;
      if (typeof event.data === "string") {
        let parsed: ExtendedEngineWsServerMessage | null = null;
        try {
          parsed = JSON.parse(event.data) as ExtendedEngineWsServerMessage;
        } catch {
          return;
        }
        if (parsed.type === "auth_ok") {
          state.hasAuthenticatedOnce = true;
          state.initialConnectAttempts = 0;
          state.reconnectAttempts = 0;
        }
        this.handleTextMessage(state, parsed);
      } else if (event.data instanceof ArrayBuffer) {
        this.handleBinaryMessage(new Uint8Array(event.data));
      }
    });

    ws.addEventListener("error", () => {
      if (state.ws !== ws || this.intentionalStop) return;
      const canRetry = !state.hasAuthenticatedOnce
        ? state.initialConnectAttempts < INITIAL_CONNECT_BACKOFF_MS.length
        : state.reconnectAttempts < RECONNECT_BACKOFF_MS.length;
      if (canRetry) {
        return; // let close handler execute backoff retry
      }
      this.callbacks.onError?.(`WebSocket connection error (${modality}).`);
    });

    ws.addEventListener("close", (ev) => {
      if (state.ws !== ws) return;
      this.clearSocketTimers(state);
      this.teardownModalityPipeline(modality);
      state.ws = null;

      if (this.intentionalStop) {
        return;
      }

      if (ev.code === 4009) {
        this.failSession("Session superseded by another connection.", "superseded");
        return;
      }

      if (ev.code === 4001 || ev.code === 4003) {
        this.failSession(ev.reason || "Session authentication rejected.", "auth_failed");
        return;
      }

      // Transient failure before initial handshake -> retry
      if (!state.hasAuthenticatedOnce) {
        if (state.initialConnectAttempts < INITIAL_CONNECT_BACKOFF_MS.length) {
          const delayMs = INITIAL_CONNECT_BACKOFF_MS[state.initialConnectAttempts] ?? 6_000;
          state.initialConnectAttempts++;
          state.phase = "connecting";
          this.emitAggregatePhase();
          state.reconnectTimer = window.setTimeout(() => {
            state.reconnectTimer = null;
            void this.openSocket(modality, { isReconnect: false }).catch((err) =>
              this.handleAsyncOpenFailure(err),
            );
          }, delayMs);
          return;
        }

        this.failSession(
          "Could not connect to your live studio. Please try again.",
          "connect_failed",
        );
        return;
      }

      // Unexpected drop after establishing a session -> attempt disconnect_grace reconnect
      if (state.reconnectAttempts < RECONNECT_BACKOFF_MS.length) {
        const delayMs = RECONNECT_BACKOFF_MS[state.reconnectAttempts] ?? 6_000;
        state.reconnectAttempts++;
        state.phase = "reconnecting";
        this.emitAggregatePhase();
        state.reconnectTimer = window.setTimeout(() => {
          state.reconnectTimer = null;
          void this.openSocket(modality, { isReconnect: true }).catch((err) =>
            this.handleAsyncOpenFailure(err),
          );
        }, delayMs);
        return;
      }

      this.failSession(
        "Your live connection was interrupted. Please try again.",
        "reconnect_failed",
      );
    });
  }

  private clearSocketTimers(state: ModalitySocketState): void {
    if (state.pingTimer !== null) {
      window.clearInterval(state.pingTimer);
      state.pingTimer = null;
    }
    if (state.refreshTimer !== null) {
      window.clearTimeout(state.refreshTimer);
      state.refreshTimer = null;
    }
    if (state.reconnectTimer !== null) {
      window.clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
  }

  private resolveRelayWsUrl(conn: SessionConnectionInfo, token: string): string {
    const sep = conn.relayWsUrl.includes("?") ? "&" : "?";
    return `${conn.relayWsUrl}${sep}token=${encodeURIComponent(token)}`;
  }

  private scheduleTokenRefresh(state: ModalitySocketState, expiresAtIso: string | null): void {
    if (state.refreshTimer !== null) {
      window.clearTimeout(state.refreshTimer);
      state.refreshTimer = null;
    }
    const expiresMs = expiresAtIso ? Date.parse(expiresAtIso) : Date.now() + 15 * 60_000;
    const delayMs = Math.max(30_000, expiresMs - Date.now() - 120_000);
    state.refreshTimer = window.setTimeout(async () => {
      if (this.intentionalStop) return;
      try {
        const minted = await mintSessionToken(this.session.id, { modalities: [state.modality] });
        if (this.intentionalStop) return;
        this.sendJson(state, { type: "auth_refresh", token: minted.token });
        this.scheduleTokenRefresh(state, minted.expiresAt);
      } catch (err) {
        if (this.intentionalStop) return;
        this.callbacks.onError?.(
          err instanceof Error ? err.message : "Failed to refresh session token.",
        );
      }
    }, delayMs);
  }

  private sendJson(state: ModalitySocketState, msg: EngineWsClientMessage): void {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(msg));
    }
  }

  private mergeAndEmitBootstrap(modality: Modality, assets: BootstrapStatus): void {
    if (modality === "video") {
      this.bootstrapAssets = {
        ...this.bootstrapAssets,
        has_prompt: assets.has_prompt,
        prompt_preview: assets.prompt_preview ?? null,
        has_ref_image: assets.has_ref_image,
        video_ready: assets.video_ready,
      };
    } else {
      this.bootstrapAssets = {
        ...this.bootstrapAssets,
        has_ref_audio: assets.has_ref_audio,
        voice_ready: assets.voice_ready,
      };
    }
    this.callbacks.onBootstrapUpdate?.(this.bootstrapAssets);
  }

  private handleTextMessage(state: ModalitySocketState, msg: ExtendedEngineWsServerMessage): void {
    switch (msg.type) {
      case "auth_ok": {
        this.mergeAndEmitBootstrap(state.modality, msg.assets);
        // Critical fix: auth_refresh also replies with auth_ok; never re-send start if already sent!
        if (state.hasSentInitialStart) {
          return;
        }
        state.hasSentInitialStart = true;
        state.phase = "starting";
        this.emitAggregatePhase();

        if (state.modality === "video") {
          const refImageUrl =
            this.initialOverrides.ref_image_url ??
            (!msg.assets.has_ref_image ? this.session.initialConfig.refImageUrl : null) ??
            undefined;
          const prompt =
            this.initialOverrides.prompt ??
            (!msg.assets.has_prompt ? this.session.initialConfig.prompt : null) ??
            undefined;

          this.sendJson(state, {
            type: "start",
            session_id: this.session.id,
            ...(prompt !== undefined ? { prompt } : {}),
            ...(refImageUrl !== undefined ? { ref_image_url: refImageUrl } : {}),
            video: {
              enabled: true,
              input_codec: this.preferredVideoCodec,
              output_codec: this.preferredVideoCodec,
              ...this.session.initialConfig.video,
              ...this.initialOverrides.video,
            },
          });
        } else {
          const refAudioUrl =
            this.initialOverrides.ref_audio_url ??
            (!msg.assets.has_ref_audio ? this.session.initialConfig.refAudioUrl : null) ??
            undefined;

          this.sendJson(state, {
            type: "start",
            session_id: this.session.id,
            ...(refAudioUrl !== undefined ? { ref_audio_url: refAudioUrl } : {}),
            audio: {
              enabled: true,
              input_codec: "pcm_f32le",
              output_codec: "pcm_f32le",
              ...this.session.initialConfig.audio,
              ...this.initialOverrides.audio,
            },
          });
        }
        break;
      }

      case "started": {
        this.mergeAndEmitBootstrap(state.modality, msg.assets);
        state.phase = "streaming";
        this.emitAggregatePhase();
        void this.startModalityPipeline(state, msg).catch((err: unknown) => {
          if (this.intentionalStop) return;
          this.callbacks.onError?.(
            err instanceof Error ? err.message : "Failed to start camera or microphone.",
          );
          state.phase = "error";
          this.emitAggregatePhase();
        });
        this.startPingLoop(state);
        break;
      }

      case "config_updated": {
        this.mergeAndEmitBootstrap(state.modality, msg.assets);
        break;
      }

      case "pong": {
        if (typeof msg.t === "number") {
          state.rttMs = Math.max(0, Math.round(performance.now() - msg.t));
        }
        break;
      }

      case "sync_stats": {
        if (state.modality === "video") {
          this.latestFrames.inVideo = msg.frames_in_video;
          this.latestFrames.outVideo = msg.frames_out_video;
        } else {
          this.latestFrames.inAudio = msg.frames_in_audio;
          this.latestFrames.outAudio = msg.frames_out_audio;
        }
        this.emitTelemetry();
        break;
      }

      case "editing": {
        this.syncEngine.setTrackPaused(Track.VIDEO, this.camPaused);
        this.callbacks.onVideoActivityChange?.("editing", msg.reason);
        break;
      }

      case "session_reset": {
        this.videoPipeline?.resetDecoder();
        this.callbacks.onVideoActivityChange?.("session_reset", msg.reason);
        break;
      }

      case "dropped": {
        this.videoPipeline?.notifyBackpressure();
        this.callbacks.onDroppedFrame?.();
        break;
      }

      case "session_superseded": {
        if (!this.intentionalStop) {
          this.callbacks.onError?.(msg.message);
        }
        break;
      }

      case "stopped": {
        this.intentionalStop = true;
        this.closeAllSocketsAndPipelines();
        this.lastEmittedPhase = "disconnected";
        this.callbacks.onPhaseChange?.("disconnected");
        this.callbacks.onStopped?.("Session stopped");
        break;
      }

      case "error": {
        if (!this.intentionalStop) {
          this.callbacks.onError?.(msg.message);
        }
        break;
      }
    }
  }

  private reconfigureSyncTracks(): void {
    this.syncEngine.setManualOffsetMs(this.manualAvOffsetMs);
    this.syncEngine.configureTracks({
      videoEnabled: Boolean(this.videoPipeline),
      audioEnabled: Boolean(this.audioPipeline),
      audioBlockTimeMs: this.audioBlockTimeMs,
    });
    if (this.camPaused) {
      this.syncEngine.setTrackPaused(Track.VIDEO, true);
    }
    if (this.micMuted) {
      this.syncEngine.setTrackPaused(Track.AUDIO, true);
    }
  }

  private async startModalityPipeline(
    state: ModalitySocketState,
    started: Extract<ExtendedEngineWsServerMessage, { type: "started" }>,
  ): Promise<void> {
    if (state.modality === "video") {
      this.teardownModalityPipeline("video");

      const videoEnabled =
        started.video_active &&
        Boolean(started.video_config) &&
        Boolean(this.videoEl) &&
        Boolean(this.renderCanvas);

      if (videoEnabled && started.video_config && this.videoEl && this.renderCanvas) {
        const vCfg = started.video_config;
        const requestedQuality = this.initialOverrides.video?.output_quality;
        this.videoPipeline = new VideoPipeline({
          syncEngine: this.syncEngine,
          getBufferedBytes: () => state.ws?.bufferedAmount ?? 0,
          onEncodedFrame: (bytes, codec, ptsUs, flags) => {
            if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
            const buffered = state.ws.bufferedAmount;
            const maxBytes = codec === VideoCodec.H264_ANNEXB ? 384 * 1024 : 256 * 1024;
            if (buffered > maxBytes) {
              if (codec === VideoCodec.H264_ANNEXB) {
                this.videoPipeline?.requestKeyframe();
              }
              this.videoPipeline?.notifyBackpressure();
              return;
            }
            const packed = packFrame({
              track: Track.VIDEO,
              codec,
              seq: this.videoSeq++,
              ptsUs,
              payload: bytes,
              flags,
            });
            state.ws.send(packed.buffer as ArrayBuffer);
          },
        });

        this.reconfigureSyncTracks();

        await this.videoPipeline.start({
          videoEl: this.videoEl,
          renderCanvas: this.renderCanvas,
          width: vCfg.width,
          height: vCfg.height,
          fps: vCfg.fps,
          inputCodec: videoCodecFromName(vCfg.input_codec),
          outputCodec: videoCodecFromName(vCfg.output_codec),
          captureQuality: requestedQuality ? requestedQuality / 100 : 0.58,
          paused: this.camPaused,
        });
      }
    } else {
      this.teardownModalityPipeline("voice");

      const audioEnabled = started.voice_active && Boolean(started.audio_config);
      if (audioEnabled && started.audio_config) {
        const aCfg = started.audio_config;
        this.audioBlockTimeMs = aCfg.block_time_s * 1_000;
        const inCodec = audioCodecFromName(aCfg.input_codec);
        this.audioPipeline = new AudioPipeline({
          syncEngine: this.syncEngine,
          onCapturedChunk: (pcmBytes, ptsUs, rms, isSilence) => {
            this.callbacks.onInputLevel?.(rms);
            if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
            const packed = packFrame({
              track: Track.AUDIO,
              codec: inCodec,
              seq: this.audioSeq++,
              ptsUs,
              payload: pcmBytes,
              flags: isSilence ? FrameFlags.SILENCE : FrameFlags.NONE,
            });
            state.ws.send(packed.buffer as ArrayBuffer);
          },
          onInputLevel: (rms) => {
            this.callbacks.onInputLevel?.(rms);
          },
          onOutputLevel: (rms) => {
            this.callbacks.onOutputLevel?.(rms);
          },
        });

        this.reconfigureSyncTracks();

        await this.audioPipeline.start({
          inputSampleRate: aCfg.input_sample_rate,
          outputSampleRate: aCfg.output_sample_rate,
          inputCodec: inCodec,
          blockTimeS: aCfg.block_time_s,
          micDeviceId: this.micDeviceId,
          speakerDeviceId: this.speakerDeviceId,
          micMuted: this.micMuted,
          monitorMuted: this.monitorMuted,
        });
      }
    }

    this.startTelemetryLoop();
  }

  private handleBinaryMessage(bytes: Uint8Array): void {
    try {
      const { header, payload } = unpackFrame(bytes);
      if (header.track === Track.VIDEO) {
        void this.videoPipeline?.renderIncomingFrame(
          payload,
          header.codec as VideoCodec,
          header.flags,
          header.ptsUs,
          header.seq,
        );
      } else if (header.track === Track.AUDIO) {
        const speechActive = (header.flags & FrameFlags.SPEECH_ACTIVE) !== 0;
        this.callbacks.onSpeechActive?.(speechActive);
        this.audioPipeline?.enqueueOutput(
          payload,
          header.codec as AudioCodec,
          header.ptsUs,
          header.flags,
        );
      }
    } catch {
      // ignore malformed frame
    }
  }

  private computeAggregateRttMs(): number | null {
    let maxRtt: number | null = null;
    for (const state of this.sockets.values()) {
      if (state.rttMs !== null) {
        maxRtt = maxRtt === null ? state.rttMs : Math.max(maxRtt, state.rttMs);
      }
    }
    return maxRtt;
  }

  private emitTelemetry(): void {
    const syncTel = this.syncEngine.getTelemetry();
    this.callbacks.onTelemetry?.({
      syncActive: syncTel.syncActive,
      syncMode: syncTel.mode,
      videoState: syncTel.videoState,
      audioState: syncTel.audioState,
      videoLatencyMs: syncTel.videoLatencyMs,
      audioLatencyMs: syncTel.audioLatencyMs,
      videoJitterMs: syncTel.videoJitterMs,
      audioJitterMs: syncTel.audioJitterMs,
      targetLatencyMs: syncTel.targetDelayMs,
      offsetMs: syncTel.avOffsetMs,
      avOffsetMs: syncTel.avOffsetMs,
      audioDriftMs: syncTel.audioDriftMs,
      audioPlaybackRate: syncTel.audioPlaybackRate,
      audioOutputLatencyMs: syncTel.audioOutputLatencyMs,
      manualOffsetMs: syncTel.manualOffsetMs,
      audioHoldMs: syncTel.audioHoldMs,
      videoHoldMs: syncTel.videoHoldMs,
      videoQueueLength: syncTel.videoQueueLength,
      audioBufferedMs: syncTel.audioBufferedMs,
      droppedVideoFrames: syncTel.droppedVideoFrames,
      audioUnderruns: syncTel.audioUnderruns,
      rttMs: this.computeAggregateRttMs(),
      framesInVideo: this.latestFrames.inVideo,
      framesOutVideo: this.latestFrames.outVideo,
      framesInAudio: this.latestFrames.inAudio,
      framesOutAudio: this.latestFrames.outAudio,
    });
  }

  private startTelemetryLoop(): void {
    if (this.telemetryTimer !== null) return;
    this.telemetryTimer = window.setInterval(() => {
      this.emitTelemetry();
    }, TELEMETRY_INTERVAL_MS);
  }

  private startPingLoop(state: ModalitySocketState): void {
    if (state.pingTimer !== null) {
      window.clearInterval(state.pingTimer);
    }
    state.pingTimer = window.setInterval(() => {
      this.sendJson(state, { type: "ping", t: performance.now() });
    }, 5_000);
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
    if (typeof patch.audio?.block_time_s === "number") {
      this.audioBlockTimeMs = patch.audio.block_time_s * 1_000;
      this.audioPipeline?.setBlockTimeS(patch.audio.block_time_s);
      this.reconfigureSyncTracks();
    }

    const videoState = this.sockets.get("video");
    const voiceState = this.sockets.get("voice");

    const videoPatch: Partial<typeof patch> = {
      ...(patch.prompt !== undefined ? { prompt: patch.prompt } : {}),
      ...(patch.ref_image_url !== undefined ? { ref_image_url: patch.ref_image_url } : {}),
      ...(patch.ref_image_base64 !== undefined ? { ref_image_base64: patch.ref_image_base64 } : {}),
      ...(patch.clear_ref_image !== undefined ? { clear_ref_image: patch.clear_ref_image } : {}),
      ...(patch.video !== undefined ? { video: patch.video } : {}),
    };
    if (videoState && Object.keys(videoPatch).length > 0) {
      this.sendJson(videoState, { type: "update_config", ...videoPatch });
    }

    const voicePatch: Partial<typeof patch> = {
      ...(patch.ref_audio_url !== undefined ? { ref_audio_url: patch.ref_audio_url } : {}),
      ...(patch.ref_audio_base64 !== undefined ? { ref_audio_base64: patch.ref_audio_base64 } : {}),
      ...(patch.audio !== undefined ? { audio: patch.audio } : {}),
    };
    if (voiceState && Object.keys(voicePatch).length > 0) {
      this.sendJson(voiceState, { type: "update_config", ...voicePatch });
    }
  }

  setMicMuted(muted: boolean): void {
    this.micMuted = muted;
    this.audioPipeline?.setMicMuted(muted);
    this.syncEngine.setTrackPaused(Track.AUDIO, muted);
  }

  setCamPaused(paused: boolean): void {
    this.camPaused = paused;
    this.videoPipeline?.setPaused(paused);
    this.syncEngine.setTrackPaused(Track.VIDEO, paused);
  }

  setMonitorMuted(muted: boolean): void {
    this.monitorMuted = muted;
    this.audioPipeline?.setMonitorMuted(muted);
  }

  setManualAvOffsetMs(offsetMs: number): void {
    const clamped = Number.isFinite(offsetMs) ? Math.max(-250, Math.min(250, offsetMs)) : 0;
    this.manualAvOffsetMs = clamped;
    this.syncEngine.setManualOffsetMs(clamped);
  }

  async setMicDevice(deviceId?: string): Promise<void> {
    this.micDeviceId = deviceId;
    await this.audioPipeline?.setMicDevice(deviceId);
  }

  async setSpeakerDevice(deviceId: string): Promise<void> {
    this.speakerDeviceId = deviceId;
    await this.audioPipeline?.setSpeakerDevice(deviceId);
  }

  getOutputAudioStream(): MediaStream | null {
    return this.audioPipeline?.getOutputMediaStream() ?? null;
  }

  getConnectionMode(): "relay" {
    return "relay";
  }

  stop(): void {
    this.intentionalStop = true;
    for (const state of this.sockets.values()) {
      this.sendJson(state, { type: "stop" });
    }
    this.closeAllSocketsAndPipelines();
    this.lastEmittedPhase = "disconnected";
    this.callbacks.onPhaseChange?.("disconnected");
  }

  private teardownModalityPipeline(modality: Modality): void {
    if (modality === "video") {
      this.videoPipeline?.stop();
      this.videoPipeline = null;
      this.latestFrames.inVideo = 0;
      this.latestFrames.outVideo = 0;
    } else {
      this.audioPipeline?.stop();
      this.audioPipeline = null;
      this.latestFrames.inAudio = 0;
      this.latestFrames.outAudio = 0;
    }
    if (!this.videoPipeline && !this.audioPipeline) {
      if (this.telemetryTimer !== null) {
        window.clearInterval(this.telemetryTimer);
        this.telemetryTimer = null;
      }
      this.syncEngine.reset();
    } else {
      this.reconfigureSyncTracks();
    }
  }

  private closeAllSocketsAndPipelines(): void {
    for (const state of this.sockets.values()) {
      this.clearSocketTimers(state);
      state.phase = "disconnected";
      if (state.ws) {
        try {
          state.ws.close(1000, "Client stopped");
        } catch {
          // ignore
        }
        state.ws = null;
      }
    }
    this.teardownModalityPipeline("video");
    this.teardownModalityPipeline("voice");
  }
}
