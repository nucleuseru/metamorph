import { makeAVSyncEngine, type AVSyncEngine } from "@metamorph/av-sync";
import { SyncedVideoPresenter, VideoCaptureClock } from "@metamorph/av-sync/web";
import { FrameFlags, VideoCodec, type VideoCodec as VideoCodecType } from "@metamorph/shared";

export async function isWebCodecsH264Supported(): Promise<boolean> {
  if (
    typeof window === "undefined" ||
    typeof VideoEncoder === "undefined" ||
    typeof VideoDecoder === "undefined"
  ) {
    return false;
  }
  try {
    const encSupport = await VideoEncoder.isConfigSupported({
      codec: "avc1.42001f",
      width: 840,
      height: 480,
      bitrate: 1_500_000,
      framerate: 24,
      avc: { format: "annexb" },
    });
    const decSupport = await VideoDecoder.isConfigSupported({
      codec: "avc1.42001f",
    });
    return Boolean(encSupport.supported && decSupport.supported);
  } catch {
    return false;
  }
}

function drawVideoCover(
  ctx: CanvasRenderingContext2D,
  videoEl: HTMLVideoElement,
  targetW: number,
  targetH: number,
): void {
  const srcW = videoEl.videoWidth || targetW;
  const srcH = videoEl.videoHeight || targetH;
  const srcAspect = srcW / srcH;
  const dstAspect = targetW / targetH;

  let sx = 0;
  let sy = 0;
  let sw = srcW;
  let sh = srcH;

  if (srcAspect > dstAspect) {
    sw = srcH * dstAspect;
    sx = (srcW - sw) / 2;
  } else if (srcAspect < dstAspect) {
    sh = srcW / dstAspect;
    sy = (srcH - sh) / 2;
  }

  ctx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, targetW, targetH);
}

const VIDEO_CAPTURE_BACKPRESSURE_BYTES = 192 * 1024;

export interface VideoPipelineCallbacks {
  syncEngine?: AVSyncEngine<Uint8Array>;
  onEncodedFrame: (bytes: Uint8Array, codec: VideoCodecType, ptsUs: bigint, flags: number) => void;
  onDecodedFrame?: () => void;
  getBufferedBytes?: () => number;
}

export class VideoPipeline {
  private captureTimer: number | null = null;
  private backpressureResetTimer: number | null = null;
  private captureCanvas: HTMLCanvasElement | null = null;
  private captureCtx: CanvasRenderingContext2D | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private encoder: VideoEncoder | null = null;
  private presenter: SyncedVideoPresenter | null = null;
  private readonly captureClock = new VideoCaptureClock();
  private readonly syncEngine: AVSyncEngine<Uint8Array>;
  private forceNextKeyframe = false;
  private encodingInFlight = false;
  private paused = false;
  private inputCodec: VideoCodecType = VideoCodec.MJPEG;
  private outputCodec: VideoCodecType = VideoCodec.MJPEG;
  private width = 840;
  private height = 480;
  private baseFps = 24;
  private effectiveFps = 24;
  private jpegQuality = 0.58;
  private frameCounter = 0;
  private readonly callbacks: VideoPipelineCallbacks;

  constructor(callbacks: VideoPipelineCallbacks) {
    this.callbacks = callbacks;
    this.syncEngine = callbacks.syncEngine ?? makeAVSyncEngine<Uint8Array>();
  }

  async start(options: {
    videoEl: HTMLVideoElement;
    renderCanvas: HTMLCanvasElement;
    width: number;
    height: number;
    fps: number;
    inputCodec: VideoCodecType;
    outputCodec: VideoCodecType;
    captureQuality?: number;
    paused?: boolean;
  }): Promise<void> {
    this.videoEl = options.videoEl;
    options.renderCanvas.width = options.width;
    options.renderCanvas.height = options.height;

    this.width = options.width;
    this.height = options.height;
    this.baseFps = Math.max(1, options.fps);
    this.effectiveFps = this.baseFps;
    this.inputCodec = options.inputCodec;
    this.outputCodec = options.outputCodec;
    this.jpegQuality = Math.max(0.4, Math.min(0.9, options.captureQuality ?? 0.58));
    this.paused = options.paused ?? false;
    this.frameCounter = 0;
    this.forceNextKeyframe = false;

    this.captureCanvas = document.createElement("canvas");
    this.captureCanvas.width = this.width;
    this.captureCanvas.height = this.height;
    this.captureCtx = this.captureCanvas.getContext("2d");

    this.captureClock.reset(true);
    this.captureClock.attach(options.videoEl);

    if (this.inputCodec === VideoCodec.H264_ANNEXB) {
      this.setupH264Encoder();
    }

    this.presenter = new SyncedVideoPresenter({
      syncEngine: this.syncEngine,
      renderCanvas: options.renderCanvas,
      outputCodec: this.outputCodec,
      onDecodedFrame: this.callbacks.onDecodedFrame,
      onKeyframeNeeded: () => this.requestKeyframe(),
    });
    this.presenter.start();

    this.restartCaptureTimer();
  }

  private restartCaptureTimer(): void {
    if (this.captureTimer !== null) {
      window.clearInterval(this.captureTimer);
      this.captureTimer = null;
    }
    const intervalMs = Math.max(16, Math.round(1000 / this.effectiveFps));
    this.captureTimer = window.setInterval(() => {
      void this.captureTick();
    }, intervalMs);
  }

  private setupH264Encoder(): void {
    this.encoder = new VideoEncoder({
      output: (chunk) => {
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        const flags = chunk.type === "key" ? FrameFlags.KEYFRAME : FrameFlags.NONE;
        const ptsUs = BigInt(Math.max(0, Math.round(chunk.timestamp)));
        this.callbacks.onEncodedFrame(bytes, VideoCodec.H264_ANNEXB, ptsUs, flags);
      },
      error: (err) => {
        console.error("VideoEncoder error:", err);
      },
    });
    this.encoder.configure({
      codec: "avc1.42001f",
      width: this.width,
      height: this.height,
      bitrate: 1_200_000,
      framerate: this.baseFps,
      latencyMode: "realtime",
      avc: { format: "annexb" },
    });
  }

  resetDecoder(): void {
    this.presenter?.resetDecoder();
  }

  requestKeyframe(): void {
    this.forceNextKeyframe = true;
  }

  notifyBackpressure(): void {
    const throttled = Math.max(8, Math.round(this.effectiveFps * 0.8));
    if (throttled < this.effectiveFps) {
      this.effectiveFps = throttled;
      this.restartCaptureTimer();
    }
    this.scheduleBackpressureRecovery();
  }

  private scheduleBackpressureRecovery(): void {
    if (this.backpressureResetTimer !== null) {
      window.clearTimeout(this.backpressureResetTimer);
    }
    this.backpressureResetTimer = window.setTimeout(() => {
      this.backpressureResetTimer = null;
      if (this.effectiveFps < this.baseFps && this.captureTimer !== null) {
        this.effectiveFps = Math.min(this.baseFps, this.effectiveFps + 4);
        this.restartCaptureTimer();
        if (this.effectiveFps < this.baseFps) {
          this.scheduleBackpressureRecovery();
        }
      }
    }, 3_000);
  }

  private async captureTick(): Promise<void> {
    if (this.paused || this.encodingInFlight) return;
    if (!this.videoEl || this.videoEl.readyState < 2) return;
    if (!this.captureCtx || !this.captureCanvas) return;

    const buffered = this.callbacks.getBufferedBytes?.() ?? 0;
    if (buffered > VIDEO_CAPTURE_BACKPRESSURE_BYTES) {
      this.notifyBackpressure();
      return;
    }

    this.encodingInFlight = true;
    try {
      const ptsUs = this.captureClock.samplePtsUs();
      drawVideoCover(this.captureCtx, this.videoEl, this.width, this.height);

      if (this.inputCodec === VideoCodec.H264_ANNEXB && this.encoder) {
        if (this.encoder.encodeQueueSize > 2) return;
        const frame = new VideoFrame(this.captureCanvas, {
          timestamp: Number(ptsUs),
        });
        const isKey = this.forceNextKeyframe || this.frameCounter % (this.baseFps * 2) === 0;
        this.forceNextKeyframe = false;
        this.encoder.encode(frame, { keyFrame: isKey });
        frame.close();
        this.frameCounter++;
      } else {
        const blob = await new Promise<Blob | null>((resolve) => {
          this.captureCanvas?.toBlob((b) => resolve(b), "image/jpeg", this.jpegQuality);
        });
        if (!blob) return;
        const bytes = new Uint8Array(await blob.arrayBuffer());
        this.callbacks.onEncodedFrame(bytes, VideoCodec.MJPEG, ptsUs, FrameFlags.KEYFRAME);
        this.frameCounter++;
      }
    } finally {
      this.encodingInFlight = false;
    }
  }

  async renderIncomingFrame(
    payload: Uint8Array,
    codec: VideoCodecType,
    flags: number,
    ptsUs: bigint,
    seq = 0,
  ): Promise<void> {
    this.presenter?.enqueueFrame(payload, codec, flags, ptsUs, seq);
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
  }

  stop(): void {
    if (this.captureTimer !== null) {
      window.clearInterval(this.captureTimer);
      this.captureTimer = null;
    }
    if (this.backpressureResetTimer !== null) {
      window.clearTimeout(this.backpressureResetTimer);
      this.backpressureResetTimer = null;
    }
    this.captureClock.detach();
    this.captureClock.reset(true);
    this.presenter?.stop();
    this.presenter = null;
    if (this.encoder) {
      try {
        this.encoder.close();
      } catch {
        // ignore
      }
      this.encoder = null;
    }
    this.videoEl = null;
    this.captureCanvas = null;
    this.captureCtx = null;
  }
}
