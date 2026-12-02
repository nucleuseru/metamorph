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
  type VideoCodecName,
  type VideoStartConfig,
} from "@metamorph/shared";

import {
  mintSessionToken,
  type ExtendedEngineWsServerMessage,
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

export type VideoActivityState =
  | "editing"
  | "waiting_face"
  | "no_person"
  | "pe_running"
  | "session_reset"
  | null;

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
  onConnectionModeChange?: (mode: "direct" | "relay") => void;
  onVideoActivityChange?: (activity: VideoActivityState, reason?: string | null) => void;
  onPromptEnhanced?: (enhancedPrompt: string) => void;
  onDroppedFrame?: () => void;
  onTelemetry?: (telemetry: RealtimeTelemetry) => void;
  onBootstrapUpdate?: (assets: BootstrapStatus) => void;
  onInputLevel?: (rms: number) => void;
  onOutputLevel?: (rms: number) => void;
  onSpeechActive?: (active: boolean) => void;
  onError?: (message: string) => void;
  onStopped?: (reason?: string) => void;
}

const INITIAL_CONNECT_BACKOFF_MS = [1_500, 2_500, 4_000, 5_000, 6_000, 6_000] as const;
const RECONNECT_BACKOFF_MS = [1_000, 2_000, 4_000, 6_000] as const;
const DIRECT_OPEN_TIMEOUT_MS = 6_000;
const TELEMETRY_INTERVAL_MS = 250;

export class RealtimeSessionClient {
  private ws: WebSocket | null = null;
  private audioPipeline: AudioPipeline | null = null;
  private videoPipeline: VideoPipeline | null = null;
  private readonly syncEngine: AVSyncEngine<Uint8Array> = makeAVSyncEngine<Uint8Array>();
  private pingTimer: number | null = null;
  private telemetryTimer: number | null = null;
  private refreshTimer: number | null = null;
  private reconnectTimer: number | null = null;
  private connectTimeoutTimer: number | null = null;
  private videoSeq = 0;
  private audioSeq = 0;
  private rttMs: number | null = null;
  private latestFrames = {
    inVideo: 0,
    outVideo: 0,
    inAudio: 0,
    outAudio: 0,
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

  private hasSentInitialStart = false;
  private hasAuthenticatedOnce = false;
  private triedRelayFallback = false;
  private intentionalStop = false;
  private initialConnectAttempts = 0;
  private reconnectAttempts = 0;
  private activeConnectionMode: "direct" | "relay" = "relay";

  constructor(session: SessionDetail, callbacks: RealtimeSessionCallbacks) {
    this.session = session;
    this.callbacks = callbacks;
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
    this.triedRelayFallback = false;
    this.hasAuthenticatedOnce = false;
    this.initialConnectAttempts = 0;
    this.reconnectAttempts = 0;

    await this.openSocket({ preferDirect: true, isReconnect: false });
  }

  private handleAsyncOpenFailure(err: unknown): void {
    if (this.intentionalStop) return;
    this.callbacks.onError?.(
      err instanceof Error ? err.message : "Could not connect to your live studio.",
    );
    this.callbacks.onPhaseChange?.("error");
    this.callbacks.onStopped?.("connect_failed");
  }

  private async openSocket(opts: { preferDirect: boolean; isReconnect: boolean }): Promise<void> {
    if (this.intentionalStop) return;
    this.callbacks.onPhaseChange?.(opts.isReconnect ? "reconnecting" : "connecting");

    let token = !opts.isReconnect ? this.session.connection.token : null;
    let tokenExpiresAt = !opts.isReconnect ? this.session.connection.tokenExpiresAt : null;
    const expiresAtMs = tokenExpiresAt ? Date.parse(tokenExpiresAt) : Number.NaN;
    const tokenNearExpiry = Number.isNaN(expiresAtMs) || expiresAtMs - Date.now() < 60_000;
    if (!token || tokenNearExpiry) {
      const minted = await mintSessionToken(this.session.id);
      token = minted.token;
      tokenExpiresAt = minted.expiresAt;
    }

    if (this.intentionalStop) return;

    const { url, mode } = this.resolveWsUrl(token, opts.preferDirect);
    this.activeConnectionMode = mode;
    this.callbacks.onConnectionModeChange?.(mode);

    this.hasSentInitialStart = false;
    let receivedAuthOkOnThisSocket = false;
    let didFallback = false;

    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    if (mode === "direct") {
      this.clearConnectTimeout();
      this.connectTimeoutTimer = window.setTimeout(() => {
        if (!receivedAuthOkOnThisSocket && !this.intentionalStop && !this.triedRelayFallback) {
          didFallback = true;
          this.triedRelayFallback = true;
          try {
            ws.close(4000, "Direct WS timeout; falling back to relay");
          } catch {
            // ignore
          }
          void this.openSocket({ preferDirect: false, isReconnect: opts.isReconnect }).catch(
            (err) => this.handleAsyncOpenFailure(err),
          );
        }
      }, DIRECT_OPEN_TIMEOUT_MS);
    }

    ws.addEventListener("open", () => {
      if (this.ws !== ws) return;
      this.callbacks.onPhaseChange?.("authenticating");
      this.sendJson({ type: "auth", token });
      this.scheduleTokenRefresh(tokenExpiresAt);
    });

    ws.addEventListener("message", (event) => {
      if (this.ws !== ws) return;
      if (typeof event.data === "string") {
        let parsed: ExtendedEngineWsServerMessage | null = null;
        try {
          parsed = JSON.parse(event.data) as ExtendedEngineWsServerMessage;
        } catch {
          return;
        }
        if (parsed.type === "auth_ok") {
          receivedAuthOkOnThisSocket = true;
          this.hasAuthenticatedOnce = true;
          this.initialConnectAttempts = 0;
          this.reconnectAttempts = 0;
          this.clearConnectTimeout();
        }
        this.handleTextMessage(parsed);
      } else if (event.data instanceof ArrayBuffer) {
        this.handleBinaryMessage(new Uint8Array(event.data));
      }
    });

    ws.addEventListener("error", () => {
      if (this.ws !== ws || didFallback || this.intentionalStop) return;
      const canFallbackToRelay =
        !receivedAuthOkOnThisSocket && mode === "direct" && !this.triedRelayFallback;
      const canRetry = !this.hasAuthenticatedOnce
        ? this.initialConnectAttempts < INITIAL_CONNECT_BACKOFF_MS.length
        : this.reconnectAttempts < RECONNECT_BACKOFF_MS.length;
      if (canFallbackToRelay || canRetry) {
        return; // let close handler execute relay fallback or backoff retry
      }
      this.callbacks.onError?.("WebSocket connection error.");
    });

    ws.addEventListener("close", (ev) => {
      if (this.ws !== ws) return;
      this.clearConnectTimeout();
      this.teardownPipelines();
      this.ws = null;

      if (this.intentionalStop || didFallback) {
        return;
      }

      if (ev.code === 4009) {
        this.callbacks.onError?.("Session superseded by another connection.");
        this.callbacks.onPhaseChange?.("error");
        this.callbacks.onStopped?.("superseded");
        return;
      }

      if (ev.code === 4001 || ev.code === 4003) {
        this.callbacks.onError?.(ev.reason || "Session authentication rejected.");
        this.callbacks.onPhaseChange?.("error");
        this.callbacks.onStopped?.("auth_failed");
        return;
      }

      // Direct WS failed before handshake -> immediate transparent relay fallback
      if (!receivedAuthOkOnThisSocket && mode === "direct" && !this.triedRelayFallback) {
        this.triedRelayFallback = true;
        void this.openSocket({ preferDirect: false, isReconnect: opts.isReconnect }).catch((err) =>
          this.handleAsyncOpenFailure(err),
        );
        return;
      }

      // Transient failure before initial handshake (e.g. cloud proxy still propagating) -> retry
      if (!this.hasAuthenticatedOnce) {
        if (this.initialConnectAttempts < INITIAL_CONNECT_BACKOFF_MS.length) {
          const delayMs = INITIAL_CONNECT_BACKOFF_MS[this.initialConnectAttempts] ?? 6_000;
          this.initialConnectAttempts++;
          this.triedRelayFallback = false;
          this.callbacks.onPhaseChange?.("connecting");
          this.reconnectTimer = window.setTimeout(() => {
            this.reconnectTimer = null;
            void this.openSocket({ preferDirect: true, isReconnect: false }).catch((err) =>
              this.handleAsyncOpenFailure(err),
            );
          }, delayMs);
          return;
        }

        this.callbacks.onError?.("Could not connect to your live studio. Please try again.");
        this.callbacks.onPhaseChange?.("error");
        this.callbacks.onStopped?.("connect_failed");
        return;
      }

      // Unexpected drop after establishing a session -> attempt disconnect_grace reconnect
      if (this.reconnectAttempts < RECONNECT_BACKOFF_MS.length) {
        const delayMs = RECONNECT_BACKOFF_MS[this.reconnectAttempts] ?? 6_000;
        this.reconnectAttempts++;
        this.callbacks.onPhaseChange?.("reconnecting");
        this.reconnectTimer = window.setTimeout(() => {
          this.reconnectTimer = null;
          void this.openSocket({
            preferDirect: !this.triedRelayFallback,
            isReconnect: true,
          }).catch((err) => this.handleAsyncOpenFailure(err));
        }, delayMs);
        return;
      }

      this.callbacks.onError?.("Your live connection was interrupted. Please try again.");
      this.callbacks.onPhaseChange?.("error");
      this.callbacks.onStopped?.("reconnect_failed");
    });
  }

  private clearConnectTimeout(): void {
    if (this.connectTimeoutTimer !== null) {
      window.clearTimeout(this.connectTimeoutTimer);
      this.connectTimeoutTimer = null;
    }
  }

  private resolveWsUrl(
    token: string,
    preferDirect: boolean,
  ): { url: string; mode: "direct" | "relay" } {
    const conn = this.session.connection;
    const isHttps = typeof window !== "undefined" && window.location.protocol === "https:";
    const canUseDirect =
      preferDirect &&
      conn.mode === "direct" &&
      Boolean(conn.directWsUrl) &&
      (!isHttps || conn.tlsSupported || Boolean(conn.directWsUrl?.startsWith("wss://")));

    if (canUseDirect && conn.directWsUrl) {
      return { url: conn.directWsUrl, mode: "direct" };
    }

    const sep = conn.relayWsUrl.includes("?") ? "&" : "?";
    return {
      url: `${conn.relayWsUrl}${sep}token=${encodeURIComponent(token)}`,
      mode: "relay",
    };
  }

  private scheduleTokenRefresh(expiresAtIso: string | null): void {
    if (this.refreshTimer !== null) {
      window.clearTimeout(this.refreshTimer);
      this.refreshTimer = null;
    }
    const expiresMs = expiresAtIso ? Date.parse(expiresAtIso) : Date.now() + 15 * 60_000;
    const delayMs = Math.max(30_000, expiresMs - Date.now() - 120_000);
    this.refreshTimer = window.setTimeout(async () => {
      try {
        const minted = await mintSessionToken(this.session.id);
        this.sendJson({ type: "auth_refresh", token: minted.token });
        this.scheduleTokenRefresh(minted.expiresAt);
      } catch (err) {
        this.callbacks.onError?.(
          err instanceof Error ? err.message : "Failed to refresh session token.",
        );
      }
    }, delayMs);
  }

  private sendJson(msg: EngineWsClientMessage): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(msg));
    }
  }

  private handleTextMessage(msg: ExtendedEngineWsServerMessage): void {
    switch (msg.type) {
      case "auth_ok": {
        this.callbacks.onBootstrapUpdate?.(msg.assets);
        // Critical fix: auth_refresh also replies with auth_ok; never re-send start if already sent!
        if (this.hasSentInitialStart) {
          return;
        }
        this.hasSentInitialStart = true;
        this.callbacks.onPhaseChange?.("starting");
        const hasVideo = this.session.modalities.includes("video");
        const hasVoice = this.session.modalities.includes("voice");

        const refImageUrl = hasVideo
          ? (this.initialOverrides.ref_image_url ??
            (!msg.assets.has_ref_image ? this.session.initialConfig.refImageUrl : null) ??
            undefined)
          : undefined;
        const refAudioUrl = hasVoice
          ? (this.initialOverrides.ref_audio_url ??
            (!msg.assets.has_ref_audio ? this.session.initialConfig.refAudioUrl : null) ??
            undefined)
          : undefined;
        const prompt = hasVideo
          ? (this.initialOverrides.prompt ??
            (!msg.assets.has_prompt ? this.session.initialConfig.prompt : null) ??
            undefined)
          : undefined;

        this.sendJson({
          type: "start",
          session_id: this.session.id,
          ...(prompt !== undefined ? { prompt } : {}),
          ...(refImageUrl !== undefined ? { ref_image_url: refImageUrl } : {}),
          ...(refAudioUrl !== undefined ? { ref_audio_url: refAudioUrl } : {}),
          video: hasVideo
            ? {
                enabled: true,
                input_codec: this.preferredVideoCodec,
                output_codec: this.preferredVideoCodec,
                ...this.session.initialConfig.video,
                ...this.initialOverrides.video,
              }
            : { enabled: false },
          audio: hasVoice
            ? {
                enabled: true,
                input_codec: "pcm_s16le",
                output_codec: "pcm_s16le",
                ...this.session.initialConfig.audio,
                ...this.initialOverrides.audio,
              }
            : { enabled: false },
        });
        break;
      }

      case "started": {
        this.callbacks.onBootstrapUpdate?.(msg.assets);
        this.callbacks.onPhaseChange?.("streaming");
        void this.startMediaPipelines(msg).catch((err: unknown) => {
          if (this.intentionalStop) return;
          this.callbacks.onError?.(
            err instanceof Error ? err.message : "Failed to start camera or microphone.",
          );
          this.callbacks.onPhaseChange?.("error");
        });
        this.startPingLoop();
        break;
      }

      case "config_updated": {
        this.callbacks.onBootstrapUpdate?.(msg.assets);
        break;
      }

      case "pong": {
        if (typeof msg.t === "number") {
          this.rttMs = Math.max(0, Math.round(performance.now() - msg.t));
        }
        break;
      }

      case "sync_stats": {
        this.latestFrames = {
          inVideo: msg.frames_in_video,
          outVideo: msg.frames_out_video,
          inAudio: msg.frames_in_audio,
          outAudio: msg.frames_out_audio,
        };
        this.emitTelemetry();
        break;
      }

      case "waiting_face": {
        this.syncEngine.setTrackPaused(Track.VIDEO, true);
        this.callbacks.onVideoActivityChange?.("waiting_face", msg.reason);
        break;
      }

      case "no_person": {
        this.syncEngine.setTrackPaused(Track.VIDEO, true);
        this.callbacks.onVideoActivityChange?.("no_person", msg.reason);
        break;
      }

      case "editing": {
        this.syncEngine.setTrackPaused(Track.VIDEO, this.camPaused);
        this.callbacks.onVideoActivityChange?.("editing", msg.reason);
        break;
      }

      case "pe_running": {
        this.syncEngine.setTrackPaused(Track.VIDEO, true);
        this.callbacks.onVideoActivityChange?.("pe_running", msg.reason);
        break;
      }

      case "prompt_enhanced": {
        if (msg.enhanced_prompt) {
          this.callbacks.onPromptEnhanced?.(msg.enhanced_prompt);
        }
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
        this.callbacks.onError?.(msg.message);
        break;
      }

      case "stopped": {
        this.intentionalStop = true;
        this.teardownPipelines();
        this.callbacks.onPhaseChange?.("disconnected");
        this.callbacks.onStopped?.("Session stopped");
        break;
      }

      case "error": {
        this.callbacks.onError?.(msg.message);
        break;
      }
    }
  }

  private async startMediaPipelines(
    started: Extract<ExtendedEngineWsServerMessage, { type: "started" }>,
  ): Promise<void> {
    this.teardownPipelines();

    const videoEnabled =
      started.video_active &&
      Boolean(started.video_config) &&
      Boolean(this.videoEl) &&
      Boolean(this.renderCanvas);
    const audioEnabled = started.voice_active && Boolean(started.audio_config);
    const audioBlockTimeMs = started.audio_config ? started.audio_config.block_time_s * 1_000 : 400;

    this.syncEngine.setManualOffsetMs(this.manualAvOffsetMs);
    this.syncEngine.configureTracks({
      videoEnabled,
      audioEnabled,
      audioBlockTimeMs,
    });
    if (this.camPaused) {
      this.syncEngine.setTrackPaused(Track.VIDEO, true);
    }
    if (this.micMuted) {
      this.syncEngine.setTrackPaused(Track.AUDIO, true);
    }

    if (videoEnabled && started.video_config && this.videoEl && this.renderCanvas) {
      const vCfg = started.video_config;
      const requestedQuality = this.initialOverrides.video?.output_quality;
      this.videoPipeline = new VideoPipeline({
        syncEngine: this.syncEngine,
        getBufferedBytes: () => this.ws?.bufferedAmount ?? 0,
        onEncodedFrame: (bytes, codec, ptsUs, flags) => {
          if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
          const buffered = this.ws.bufferedAmount;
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
          this.ws.send(packed.buffer as ArrayBuffer);
        },
      });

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

    if (audioEnabled && started.audio_config) {
      const aCfg = started.audio_config;
      const inCodec = audioCodecFromName(aCfg.input_codec);
      this.audioPipeline = new AudioPipeline({
        syncEngine: this.syncEngine,
        onCapturedChunk: (pcmBytes, ptsUs, rms, isSilence) => {
          this.callbacks.onInputLevel?.(rms);
          if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
          const packed = packFrame({
            track: Track.AUDIO,
            codec: inCodec,
            seq: this.audioSeq++,
            ptsUs,
            payload: pcmBytes,
            flags: isSilence ? FrameFlags.SILENCE : FrameFlags.NONE,
          });
          this.ws.send(packed.buffer as ArrayBuffer);
        },
        onInputLevel: (rms) => {
          this.callbacks.onInputLevel?.(rms);
        },
        onOutputLevel: (rms) => {
          this.callbacks.onOutputLevel?.(rms);
        },
      });

      await this.audioPipeline.start({
        inputSampleRate: aCfg.input_sample_rate,
        outputSampleRate: aCfg.output_sample_rate,
        blockTimeS: aCfg.block_time_s,
        micDeviceId: this.micDeviceId,
        speakerDeviceId: this.speakerDeviceId,
        micMuted: this.micMuted,
        monitorMuted: this.monitorMuted,
      });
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
      rttMs: this.rttMs,
      framesInVideo: this.latestFrames.inVideo,
      framesOutVideo: this.latestFrames.outVideo,
      framesInAudio: this.latestFrames.inAudio,
      framesOutAudio: this.latestFrames.outAudio,
    });
  }

  private startTelemetryLoop(): void {
    if (this.telemetryTimer !== null) {
      window.clearInterval(this.telemetryTimer);
    }
    this.telemetryTimer = window.setInterval(() => {
      this.emitTelemetry();
    }, TELEMETRY_INTERVAL_MS);
  }

  private startPingLoop(): void {
    if (this.pingTimer !== null) {
      window.clearInterval(this.pingTimer);
    }
    this.pingTimer = window.setInterval(() => {
      this.sendJson({ type: "ping", t: performance.now() });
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
      this.audioPipeline?.setBlockTimeS(patch.audio.block_time_s);
      this.syncEngine.configureTracks({
        videoEnabled: Boolean(this.videoPipeline),
        audioEnabled: Boolean(this.audioPipeline),
        audioBlockTimeMs: patch.audio.block_time_s * 1_000,
      });
    }
    this.sendJson({ type: "update_config", ...patch });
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

  getConnectionMode(): "direct" | "relay" {
    return this.activeConnectionMode;
  }

  stop(): void {
    this.intentionalStop = true;
    this.clearConnectTimeout();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.sendJson({ type: "stop" });
    this.teardownPipelines();
    if (this.ws) {
      try {
        this.ws.close(1000, "Client stopped");
      } catch {
        // ignore
      }
      this.ws = null;
    }
    this.callbacks.onPhaseChange?.("disconnected");
  }

  private teardownPipelines(): void {
    if (this.pingTimer !== null) {
      window.clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
    if (this.telemetryTimer !== null) {
      window.clearInterval(this.telemetryTimer);
      this.telemetryTimer = null;
    }
    if (this.refreshTimer !== null) {
      window.clearTimeout(this.refreshTimer);
      this.refreshTimer = null;
    }
    this.videoPipeline?.stop();
    this.videoPipeline = null;
    this.audioPipeline?.stop();
    this.audioPipeline = null;
    this.syncEngine.reset();
    this.latestFrames = { inVideo: 0, outVideo: 0, inAudio: 0, outAudio: 0 };
  }
}
