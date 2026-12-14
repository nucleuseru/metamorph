import {
  AudioCodec,
  FrameFlags,
  Track,
  audioCodecFromName,
  packFrame,
  unpackFrame,
  type AudioStartConfig,
  type BootstrapStatus,
  type EngineWsClientMessage,
  type EngineWsServerMessage,
  type Modality,
  type VideoStartConfig,
} from "@metamorph/shared";

import { mintSessionToken, type SessionConnectionInfo, type SessionDetail } from "@/lib/api-client";

import { AudioPipeline } from "./audio-pipeline";
import { AVSyncEngine } from "./av-sync";
import { VideoPipeline } from "./video-pipeline";

export type EngineStreamPhase =
  | "disconnected"
  | "connecting"
  | "authenticating"
  | "starting"
  | "streaming"
  | "reconnecting"
  | "error";

export interface RealtimeSessionCallbacks {
  onPhaseChange?: (phase: EngineStreamPhase) => void;
  onConnectionModeChange?: (mode: "relay") => void;
  onDroppedFrame?: () => void;
  onBootstrapUpdate?: (assets: BootstrapStatus) => void;
  onInputLevel?: (rms: number) => void;
  onOutputLevel?: (rms: number) => void;
  onSpeechActive?: (active: boolean) => void;
  onError?: (message: string) => void;
  onStopped?: (reason?: string) => void;
}

interface SocketState {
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

function makeSocketState(): SocketState {
  return {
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
  private readonly socket: SocketState = makeSocketState();
  private audioPipeline: AudioPipeline | null = null;
  private videoPipeline: VideoPipeline | null = null;
  private readonly syncEngine: AVSyncEngine<Uint8Array> = new AVSyncEngine<Uint8Array>();
  private videoSeq = 0;
  private audioSeq = 0;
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
  }

  async connect(options: {
    videoEl: HTMLVideoElement | null;
    renderCanvas: HTMLCanvasElement | null;
    micDeviceId?: string;
    speakerDeviceId?: string;
    micMuted?: boolean;
    camPaused?: boolean;
    monitorMuted?: boolean;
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
    this.initialOverrides = options.initialOverrides ?? {};

    this.intentionalStop = false;
    this.socket.hasAuthenticatedOnce = false;
    this.socket.initialConnectAttempts = 0;
    this.socket.reconnectAttempts = 0;
    this.setPhase("connecting");

    await this.openSocket({ isReconnect: false });
  }

  private setPhase(phase: EngineStreamPhase): void {
    this.socket.phase = phase;
    if (phase !== this.lastEmittedPhase) {
      this.lastEmittedPhase = phase;
      this.callbacks.onPhaseChange?.(phase);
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

  private async openSocket(opts: { isReconnect: boolean }): Promise<void> {
    if (this.intentionalStop) return;
    const state = this.socket;

    this.setPhase(opts.isReconnect ? "reconnecting" : "connecting");

    const conn = this.session.connection;
    let token = !opts.isReconnect ? conn.token : null;
    let tokenExpiresAt = !opts.isReconnect ? conn.tokenExpiresAt : null;
    const expiresAtMs = tokenExpiresAt ? Date.parse(tokenExpiresAt) : Number.NaN;
    const tokenNearExpiry = Number.isNaN(expiresAtMs) || expiresAtMs - Date.now() < 60_000;
    if (!token || tokenNearExpiry) {
      try {
        const minted = await mintSessionToken(this.session.id, {
          modalities: [...this.activeModalities],
        });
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
      this.setPhase("authenticating");
      this.sendJson({ type: "auth", token });
      this.scheduleTokenRefresh(tokenExpiresAt);
    });

    ws.addEventListener("message", (event) => {
      if (state.ws !== ws) return;
      if (typeof event.data === "string") {
        let parsed: EngineWsServerMessage | null = null;
        try {
          parsed = JSON.parse(event.data) as EngineWsServerMessage;
        } catch {
          return;
        }
        if (parsed.type === "auth_ok") {
          state.hasAuthenticatedOnce = true;
          state.initialConnectAttempts = 0;
          state.reconnectAttempts = 0;
        }
        this.handleTextMessage(parsed);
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
      this.callbacks.onError?.("WebSocket connection error.");
    });

    ws.addEventListener("close", (ev) => {
      if (state.ws !== ws) return;
      this.clearSocketTimers();
      this.teardownModalityPipeline("video");
      this.teardownModalityPipeline("voice");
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
          this.setPhase("connecting");
          state.reconnectTimer = window.setTimeout(() => {
            state.reconnectTimer = null;
            void this.openSocket({ isReconnect: false }).catch((err) =>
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
        this.setPhase("reconnecting");
        state.reconnectTimer = window.setTimeout(() => {
          state.reconnectTimer = null;
          void this.openSocket({ isReconnect: true }).catch((err) =>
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

  private clearSocketTimers(): void {
    const state = this.socket;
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

  private scheduleTokenRefresh(expiresAtIso: string | null): void {
    const state = this.socket;
    if (state.refreshTimer !== null) {
      window.clearTimeout(state.refreshTimer);
      state.refreshTimer = null;
    }
    const expiresMs = expiresAtIso ? Date.parse(expiresAtIso) : Date.now() + 15 * 60_000;
    const delayMs = Math.max(30_000, expiresMs - Date.now() - 120_000);
    state.refreshTimer = window.setTimeout(async () => {
      if (this.intentionalStop) return;
      try {
        const minted = await mintSessionToken(this.session.id, {
          modalities: [...this.activeModalities],
        });
        if (this.intentionalStop) return;
        this.sendJson({ type: "auth_refresh", token: minted.token });
        this.scheduleTokenRefresh(minted.expiresAt);
      } catch (err) {
        if (this.intentionalStop) return;
        this.callbacks.onError?.(
          err instanceof Error ? err.message : "Failed to refresh session token.",
        );
      }
    }, delayMs);
  }

  private sendJson(msg: EngineWsClientMessage): void {
    const ws = this.socket.ws;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(msg));
    }
  }

  private updateBootstrap(assets: BootstrapStatus): void {
    this.bootstrapAssets = assets;
    this.callbacks.onBootstrapUpdate?.(this.bootstrapAssets);
  }

  private handleTextMessage(msg: EngineWsServerMessage): void {
    switch (msg.type) {
      case "auth_ok": {
        this.updateBootstrap(msg.assets);
        // Critical fix: auth_refresh also replies with auth_ok; never re-send start if already sent!
        if (this.socket.hasSentInitialStart) {
          return;
        }
        this.socket.hasSentInitialStart = true;
        this.setPhase("starting");

        const hasVideo = this.activeModalities.includes("video");
        const hasVoice = this.activeModalities.includes("voice");

        const refImageUrl = hasVideo
          ? (this.initialOverrides.ref_image_url ??
            (!msg.assets.has_ref_image ? this.session.initialConfig.refImageUrl : null) ??
            undefined)
          : undefined;
        const prompt = hasVideo
          ? (this.initialOverrides.prompt ??
            (!msg.assets.has_prompt ? this.session.initialConfig.prompt : null) ??
            undefined)
          : undefined;
        const refAudioUrl = hasVoice
          ? (this.initialOverrides.ref_audio_url ??
            (!msg.assets.has_ref_audio ? this.session.initialConfig.refAudioUrl : null) ??
            undefined)
          : undefined;

        this.sendJson({
          type: "start",
          session_id: this.session.id,
          ...(prompt !== undefined ? { prompt } : {}),
          ...(refImageUrl !== undefined ? { ref_image_url: refImageUrl } : {}),
          ...(refAudioUrl !== undefined ? { ref_audio_url: refAudioUrl } : {}),
          ...(hasVideo
            ? {
                video: {
                  enabled: true,
                  input_codec: "h264",
                  output_codec: "h264",
                  ...this.session.initialConfig.video,
                  ...this.initialOverrides.video,
                },
              }
            : {}),
          ...(hasVoice
            ? {
                audio: {
                  enabled: true,
                  input_codec: "pcm_f32le",
                  output_codec: "pcm_f32le",
                  ...this.session.initialConfig.audio,
                  ...this.initialOverrides.audio,
                },
              }
            : {}),
        });
        break;
      }

      case "started": {
        this.updateBootstrap(msg.assets);
        this.setPhase("streaming");
        void this.startPipelines(msg).catch((err: unknown) => {
          if (this.intentionalStop) return;
          this.callbacks.onError?.(
            err instanceof Error ? err.message : "Failed to start camera or microphone.",
          );
          this.setPhase("error");
        });
        this.startPingLoop();
        break;
      }

      case "config_updated": {
        this.updateBootstrap(msg.assets);
        this.videoPipeline?.requestKeyframe();
        break;
      }

      case "pong": {
        if (typeof msg.t === "number") {
          this.socket.rttMs = Math.max(0, Math.round(performance.now() - msg.t));
        }
        break;
      }

      case "sync_stats": {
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
    this.syncEngine.configureTracks({
      videoEnabled: Boolean(this.videoPipeline),
      audioEnabled: Boolean(this.audioPipeline),
    });
    if (this.camPaused) {
      this.syncEngine.setTrackPaused(Track.VIDEO, true);
    }
    if (this.micMuted) {
      this.syncEngine.setTrackPaused(Track.AUDIO, true);
    }
  }

  private async startPipelines(
    started: Extract<EngineWsServerMessage, { type: "started" }>,
  ): Promise<void> {
    this.teardownModalityPipeline("video");
    this.teardownModalityPipeline("voice");

    const videoEnabled =
      started.video_active &&
      Boolean(started.video_config) &&
      Boolean(this.videoEl) &&
      Boolean(this.renderCanvas);

    if (videoEnabled && started.video_config && this.videoEl && this.renderCanvas) {
      const vCfg = started.video_config;
      this.videoPipeline = new VideoPipeline({
        syncEngine: this.syncEngine,
        getBufferedBytes: () => this.socket.ws?.bufferedAmount ?? 0,
        onEncodedFrame: (bytes, codec, ptsUs, flags) => {
          const ws = this.socket.ws;
          if (!ws || ws.readyState !== WebSocket.OPEN) return;
          if (ws.bufferedAmount > 384 * 1024) {
            this.videoPipeline?.requestKeyframe();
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
          ws.send(packed.buffer as ArrayBuffer);
        },
      });

      this.reconfigureSyncTracks();

      await this.videoPipeline.start({
        videoEl: this.videoEl,
        renderCanvas: this.renderCanvas,
        width: vCfg.width,
        height: vCfg.height,
        fps: vCfg.fps,
        paused: this.camPaused,
      });
    }

    const audioEnabled = started.voice_active && Boolean(started.audio_config);
    if (audioEnabled && started.audio_config) {
      const aCfg = started.audio_config;
      const inCodec = audioCodecFromName(aCfg.input_codec);
      this.audioPipeline = new AudioPipeline({
        syncEngine: this.syncEngine,
        onCapturedChunk: (pcmBytes, ptsUs, rms, isSilence) => {
          this.callbacks.onInputLevel?.(rms);
          const ws = this.socket.ws;
          if (!ws || ws.readyState !== WebSocket.OPEN) return;
          const packed = packFrame({
            track: Track.AUDIO,
            codec: inCodec,
            seq: this.audioSeq++,
            ptsUs,
            payload: pcmBytes,
            flags: isSilence ? FrameFlags.SILENCE : FrameFlags.NONE,
          });
          ws.send(packed.buffer as ArrayBuffer);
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

  private handleBinaryMessage(bytes: Uint8Array): void {
    try {
      const { header, payload } = unpackFrame(bytes);
      if (header.track === Track.VIDEO) {
        void this.videoPipeline?.renderIncomingFrame(
          payload,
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

  private startPingLoop(): void {
    if (this.socket.pingTimer !== null) {
      window.clearInterval(this.socket.pingTimer);
    }
    this.socket.pingTimer = window.setInterval(() => {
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
      this.reconfigureSyncTracks();
    }

    const payload: Partial<typeof patch> = {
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
      this.sendJson({ type: "update_config", ...payload });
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
    this.sendJson({ type: "stop" });
    this.closeAllSocketsAndPipelines();
    this.lastEmittedPhase = "disconnected";
    this.callbacks.onPhaseChange?.("disconnected");
  }

  private teardownModalityPipeline(modality: Modality): void {
    if (modality === "video") {
      this.videoPipeline?.stop();
      this.videoPipeline = null;
    } else {
      this.audioPipeline?.stop();
      this.audioPipeline = null;
    }
    if (!this.videoPipeline && !this.audioPipeline) {
      this.syncEngine.reset();
    } else {
      this.reconfigureSyncTracks();
    }
  }

  private closeAllSocketsAndPipelines(): void {
    this.clearSocketTimers();
    this.socket.phase = "disconnected";
    if (this.socket.ws) {
      try {
        this.socket.ws.close(1000, "Client stopped");
      } catch {
        // ignore
      }
      this.socket.ws = null;
    }
    this.teardownModalityPipeline("video");
    this.teardownModalityPipeline("voice");
  }
}
