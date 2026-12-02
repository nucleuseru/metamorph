import {
  FrameFlags,
  Track,
  VideoCodec,
  type VideoCodec as VideoCodecType,
} from "@metamorph/shared";

import type { AVSyncEngine } from "../engine.ts";

const MAX_DECODED_VIDEO_FRAMES = 6;
const H264_DECODE_LOOKAHEAD_MS = 160;
const MJPEG_PREDECODE_LOOKAHEAD_MS = 60;

export function isAnnexBKeyframe(payload: Uint8Array): boolean {
  for (let i = 0; i < payload.byteLength - 4; i++) {
    if (payload[i] === 0 && payload[i + 1] === 0) {
      let headerIdx = -1;
      if (payload[i + 2] === 1) {
        headerIdx = i + 3;
      } else if (payload[i + 2] === 0 && payload[i + 3] === 1 && i + 4 < payload.byteLength) {
        headerIdx = i + 4;
      }
      if (headerIdx !== -1 && headerIdx < payload.byteLength) {
        const nalType = (payload[headerIdx] ?? 0) & 0x1f;
        if (nalType === 5 || nalType === 7) {
          return true;
        }
      }
    }
  }
  return false;
}

interface DecodedVideoEntry {
  readonly frame: VideoFrame;
  readonly ptsMs: number;
  readonly ptsUs: bigint;
}

interface PredecodedMjpegEntry {
  readonly ptsUs: bigint;
  readonly ptsMs: number;
  readonly bitmap: ImageBitmap;
}

export interface SyncedVideoPresenterOptions {
  readonly syncEngine: AVSyncEngine<Uint8Array>;
  readonly renderCanvas: HTMLCanvasElement;
  readonly outputCodec: VideoCodecType;
  readonly onDecodedFrame?: (() => void) | undefined;
  readonly onKeyframeNeeded?: (() => void) | undefined;
}

/**
 * Browser video presentation adapter wired to `AVSyncEngine`.
 *
 * Uses `requestAnimationFrame` driven by `AVSyncEngine`'s master playout PTS,
 * bounds decoded H.264 `VideoFrame` GPU surfaces strictly via lookahead decoding,
 * and pre-decodes upcoming MJPEG frames for jitter-free Canvas presentation.
 */
export class SyncedVideoPresenter {
  private readonly syncEngine: AVSyncEngine<Uint8Array>;
  private readonly renderCanvas: HTMLCanvasElement;
  private readonly renderCtx: CanvasRenderingContext2D | null;
  private readonly onDecodedFrame?: (() => void) | undefined;
  private readonly onKeyframeNeeded?: (() => void) | undefined;

  private outputCodec: VideoCodecType;
  private decoder: VideoDecoder | null = null;
  private awaitingKeyframe = true;
  private decodedPool: Array<DecodedVideoEntry> = [];

  private mjpegRenderInFlight = false;
  private predecodedMjpeg: PredecodedMjpegEntry | null = null;
  private predecodeInFlightPtsUs: bigint | null = null;

  private rafId: number | null = null;
  private stopped = false;

  constructor(options: SyncedVideoPresenterOptions) {
    this.syncEngine = options.syncEngine;
    this.renderCanvas = options.renderCanvas;
    this.renderCtx = options.renderCanvas.getContext("2d");
    this.outputCodec = options.outputCodec;
    this.onDecodedFrame = options.onDecodedFrame;
    this.onKeyframeNeeded = options.onKeyframeNeeded;
  }

  start(): void {
    this.stopped = false;
    if (this.outputCodec === VideoCodec.H264_ANNEXB) {
      this.setupH264Decoder();
    }
    this.startRenderLoop();
  }

  enqueueFrame(
    payload: Uint8Array,
    codec: VideoCodecType,
    flags: number,
    ptsUs: bigint,
    seq: number,
  ): void {
    if (this.stopped) return;
    if (codec !== this.outputCodec) {
      this.switchOutputCodec(codec);
    }

    const copy = new Uint8Array(payload.byteLength);
    copy.set(payload);
    const isKeyframe =
      codec === VideoCodec.H264_ANNEXB
        ? (flags & FrameFlags.KEYFRAME) !== 0 || isAnnexBKeyframe(copy)
        : true;

    this.syncEngine.pushVideoFrame({
      ptsUs,
      seq,
      codec,
      flags,
      payload: copy,
      isKeyframe,
      arrivedAtMs: performance.now(),
    });
  }

  resetDecoder(): void {
    this.releaseDecodedPool();
    this.releasePredecodedMjpeg();
    this.syncEngine.resetTrack(Track.VIDEO);
    this.awaitingKeyframe = true;

    if (this.outputCodec !== VideoCodec.H264_ANNEXB) {
      return;
    }
    this.closeDecoderInstance();
    if (!this.stopped) {
      this.setupH264Decoder();
    }
  }

  stop(): void {
    this.stopped = true;
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.mjpegRenderInFlight = false;
    this.predecodeInFlightPtsUs = null;
    this.releaseDecodedPool();
    this.releasePredecodedMjpeg();
    this.closeDecoderInstance();
  }

  private switchOutputCodec(nextCodec: VideoCodecType): void {
    this.releaseDecodedPool();
    this.releasePredecodedMjpeg();
    this.outputCodec = nextCodec;
    this.awaitingKeyframe = true;
    this.closeDecoderInstance();
    if (!this.stopped && nextCodec === VideoCodec.H264_ANNEXB) {
      this.setupH264Decoder();
    }
  }

  private setupH264Decoder(): void {
    if (typeof VideoDecoder === "undefined") return;
    this.awaitingKeyframe = true;
    this.decoder = new VideoDecoder({
      output: (frame) => {
        if (this.stopped) {
          frame.close();
          return;
        }
        const ptsUs = BigInt(Math.max(0, Math.round(frame.timestamp)));
        const ptsMs = Number(ptsUs) / 1_000;
        this.insertDecodedFrame({ frame, ptsMs, ptsUs });
      },
      error: () => {
        if (!this.stopped) {
          this.resetDecoder();
          this.onKeyframeNeeded?.();
        }
      },
    });
    this.decoder.configure({
      codec: "avc1.42001f",
      optimizeForLatency: true,
    });
  }

  private closeDecoderInstance(): void {
    if (!this.decoder) return;
    try {
      this.decoder.close();
    } catch {
      // ignore closed decoder errors
    }
    this.decoder = null;
  }

  private insertDecodedFrame(entry: DecodedVideoEntry): void {
    const len = this.decodedPool.length;
    const last = this.decodedPool[len - 1];
    if (last === undefined || last.ptsMs <= entry.ptsMs) {
      this.decodedPool.push(entry);
    } else {
      let idx = len;
      while (idx > 0) {
        const prev = this.decodedPool[idx - 1];
        if (prev === undefined || prev.ptsMs <= entry.ptsMs) break;
        idx--;
      }
      this.decodedPool.splice(idx, 0, entry);
    }

    while (this.decodedPool.length > MAX_DECODED_VIDEO_FRAMES) {
      const evicted = this.decodedPool.shift();
      evicted?.frame.close();
      this.syncEngine.recordVideoDropped(1);
    }
  }

  private releaseDecodedPool(): void {
    while (this.decodedPool.length > 0) {
      const item = this.decodedPool.shift();
      item?.frame.close();
    }
  }

  private releasePredecodedMjpeg(): void {
    if (this.predecodedMjpeg) {
      try {
        this.predecodedMjpeg.bitmap.close();
      } catch {
        // ignore
      }
      this.predecodedMjpeg = null;
    }
    this.predecodeInFlightPtsUs = null;
  }

  private startRenderLoop(): void {
    if (this.rafId !== null) return;
    const step = (rafNowMs: number): void => {
      if (this.stopped) return;
      this.rafId = window.requestAnimationFrame(step);
      const nowMs = Number.isFinite(rafNowMs) && rafNowMs > 0 ? rafNowMs : performance.now();

      if (this.outputCodec === VideoCodec.H264_ANNEXB) {
        this.stepH264(nowMs);
      } else {
        this.stepMjpeg(nowMs);
      }
    };
    this.rafId = window.requestAnimationFrame(step);
  }

  private stepH264(nowMs: number): void {
    const targetPtsMs = this.syncEngine.peekVideoTargetPtsMs(nowMs);

    this.pumpH264Decoder(targetPtsMs);

    let dueCount = 0;
    while (dueCount < this.decodedPool.length) {
      const candidate = this.decodedPool[dueCount];
      if (candidate === undefined || candidate.ptsMs > targetPtsMs) {
        break;
      }
      dueCount++;
    }

    if (dueCount === 0) {
      if (this.decodedPool.length > 0) {
        this.syncEngine.recordVideoRepeated();
      }
      return;
    }

    const dueFrames = this.decodedPool.splice(0, dueCount);
    const skipped = Math.max(0, dueFrames.length - 1);
    for (let i = 0; i < skipped; i++) {
      dueFrames[i]?.frame.close();
    }

    const chosen = dueFrames[dueFrames.length - 1];
    if (!chosen) return;

    try {
      if (this.renderCtx) {
        this.renderCtx.drawImage(
          chosen.frame,
          0,
          0,
          this.renderCanvas.width,
          this.renderCanvas.height,
        );
        this.syncEngine.recordVideoPresentation(chosen.ptsMs, nowMs, skipped);
        this.onDecodedFrame?.();
      } else if (skipped > 0) {
        this.syncEngine.recordVideoDropped(skipped);
      }
    } finally {
      chosen.frame.close();
    }
  }

  private pumpH264Decoder(targetPtsMs: number): void {
    if (!this.decoder || this.decoder.state === "closed") return;

    if (this.syncEngine.consumeNeedsKeyframeRecovery()) {
      this.onKeyframeNeeded?.();
    }

    if (this.awaitingKeyframe) {
      this.syncEngine.discardLeadingVideoDeltas();
    }

    while (this.decodedPool.length + this.decoder.decodeQueueSize < MAX_DECODED_VIDEO_FRAMES) {
      const head = this.syncEngine.peekVideoQueueHead();
      if (!head || head.ptsMs > targetPtsMs + H264_DECODE_LOOKAHEAD_MS) {
        break;
      }

      const batch = this.syncEngine.drainEncodedVideoFrames(head.ptsMs);
      if (batch.length === 0) break;

      for (const frameItem of batch) {
        const isKey = frameItem.isKeyframe || isAnnexBKeyframe(frameItem.payload);
        if (this.awaitingKeyframe) {
          if (!isKey) {
            this.syncEngine.recordVideoDropped(1);
            continue;
          }
          this.awaitingKeyframe = false;
        }

        try {
          const chunk = new EncodedVideoChunk({
            type: isKey ? "key" : "delta",
            timestamp: Number(frameItem.ptsUs),
            data: frameItem.payload,
          });
          this.decoder.decode(chunk);
        } catch {
          this.resetDecoder();
          this.onKeyframeNeeded?.();
          return;
        }
      }
    }
  }

  private stepMjpeg(nowMs: number): void {
    if (this.mjpegRenderInFlight) return;

    const { frame: dueFrame, videoTargetPtsMs } = this.syncEngine.pollVideoFrame(nowMs);
    if (dueFrame !== null) {
      if (this.predecodedMjpeg && this.predecodedMjpeg.ptsUs === dueFrame.ptsUs) {
        const pre = this.predecodedMjpeg;
        this.predecodedMjpeg = null;
        try {
          if (this.renderCtx) {
            this.renderCtx.drawImage(
              pre.bitmap,
              0,
              0,
              this.renderCanvas.width,
              this.renderCanvas.height,
            );
            this.onDecodedFrame?.();
          }
        } finally {
          pre.bitmap.close();
        }
      } else {
        if (this.predecodedMjpeg && this.predecodedMjpeg.ptsUs < dueFrame.ptsUs) {
          this.releasePredecodedMjpeg();
        }
        this.mjpegRenderInFlight = true;
        const blob = new Blob([dueFrame.payload as Uint8Array<ArrayBuffer>], {
          type: "image/jpeg",
        });
        void createImageBitmap(blob)
          .then((bitmap) => {
            try {
              if (!this.stopped && this.renderCtx) {
                this.renderCtx.drawImage(
                  bitmap,
                  0,
                  0,
                  this.renderCanvas.width,
                  this.renderCanvas.height,
                );
                this.onDecodedFrame?.();
              }
            } finally {
              bitmap.close();
            }
          })
          .catch(() => {})
          .finally(() => {
            this.mjpegRenderInFlight = false;
          });
      }
    }

    const head = this.syncEngine.peekVideoQueueHead();
    if (
      head !== null &&
      head.ptsMs <= videoTargetPtsMs + MJPEG_PREDECODE_LOOKAHEAD_MS &&
      this.predecodedMjpeg?.ptsUs !== head.ptsUs &&
      this.predecodeInFlightPtsUs !== head.ptsUs
    ) {
      const targetPtsUs = head.ptsUs;
      const targetPtsMs = head.ptsMs;
      this.predecodeInFlightPtsUs = targetPtsUs;
      const blob = new Blob([head.payload as Uint8Array<ArrayBuffer>], {
        type: "image/jpeg",
      });
      void createImageBitmap(blob)
        .then((bitmap) => {
          const presentedPtsMs = this.syncEngine.getTelemetry(
            performance.now(),
          ).videoPresentedPtsMs;
          if (
            this.stopped ||
            this.predecodeInFlightPtsUs !== targetPtsUs ||
            (presentedPtsMs !== null && targetPtsMs <= presentedPtsMs)
          ) {
            bitmap.close();
            return;
          }
          if (this.predecodedMjpeg) {
            this.predecodedMjpeg.bitmap.close();
          }
          this.predecodedMjpeg = {
            ptsUs: targetPtsUs,
            ptsMs: targetPtsMs,
            bitmap,
          };
        })
        .catch(() => {})
        .finally(() => {
          if (this.predecodeInFlightPtsUs === targetPtsUs) {
            this.predecodeInFlightPtsUs = null;
          }
        });
    }
  }
}
