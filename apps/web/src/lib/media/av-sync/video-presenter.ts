import { FrameFlags, Track } from "@metamorph/shared";

import type { AVSyncEngine } from "./engine.ts";

const MAX_DECODED_VIDEO_FRAMES = 6;
const H264_DECODE_LOOKAHEAD_MS = 160;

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
}

export interface SyncedVideoPresenterOptions {
  readonly syncEngine: AVSyncEngine<Uint8Array>;
  readonly renderCanvas: HTMLCanvasElement;
  readonly onDecodedFrame?: (() => void) | undefined;
  readonly onKeyframeNeeded?: (() => void) | undefined;
}

/**
 * Browser H.264 Annex-B video presentation adapter wired to `AVSyncEngine`.
 *
 * Uses `requestAnimationFrame` driven by `AVSyncEngine`'s master playout PTS and
 * bounds decoded H.264 `VideoFrame` GPU surfaces strictly via lookahead decoding.
 */
export class SyncedVideoPresenter {
  private readonly syncEngine: AVSyncEngine<Uint8Array>;
  private readonly renderCanvas: HTMLCanvasElement;
  private readonly renderCtx: CanvasRenderingContext2D | null;
  private readonly onDecodedFrame?: (() => void) | undefined;
  private readonly onKeyframeNeeded?: (() => void) | undefined;

  private decoder: VideoDecoder | null = null;
  private awaitingKeyframe = true;
  private decodedPool: Array<DecodedVideoEntry> = [];

  private rafId: number | null = null;
  private stopped = false;

  constructor(options: SyncedVideoPresenterOptions) {
    this.syncEngine = options.syncEngine;
    this.renderCanvas = options.renderCanvas;
    this.renderCtx = options.renderCanvas.getContext("2d");
    this.onDecodedFrame = options.onDecodedFrame;
    this.onKeyframeNeeded = options.onKeyframeNeeded;
  }

  start(): void {
    this.stopped = false;
    this.setupH264Decoder();
    this.startRenderLoop();
  }

  enqueueFrame(payload: Uint8Array, flags: number, ptsUs: bigint, seq: number): void {
    if (this.stopped) return;

    const copy = new Uint8Array(payload.byteLength);
    copy.set(payload);
    const isKeyframe = (flags & FrameFlags.KEYFRAME) !== 0 || isAnnexBKeyframe(copy);

    this.syncEngine.pushVideoFrame({
      ptsUs,
      seq,
      payload: copy,
      isKeyframe,
      arrivedAtMs: performance.now(),
    });
  }

  resetDecoder(): void {
    this.releaseDecodedPool();
    this.syncEngine.resetTrack(Track.VIDEO);
    this.awaitingKeyframe = true;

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
    this.releaseDecodedPool();
    this.closeDecoderInstance();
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
        const ptsMs = Math.max(0, Math.round(frame.timestamp)) / 1_000;
        this.insertDecodedFrame({ frame, ptsMs });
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

  private startRenderLoop(): void {
    if (this.rafId !== null) return;
    const step = (rafNowMs: number): void => {
      if (this.stopped) return;
      this.rafId = window.requestAnimationFrame(step);
      const nowMs = Number.isFinite(rafNowMs) && rafNowMs > 0 ? rafNowMs : performance.now();
      this.stepH264(nowMs);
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
        const frameW = chosen.frame.displayWidth || chosen.frame.codedWidth;
        const frameH = chosen.frame.displayHeight || chosen.frame.codedHeight;
        if (
          frameW > 0 &&
          frameH > 0 &&
          (this.renderCanvas.width !== frameW || this.renderCanvas.height !== frameH)
        ) {
          this.renderCanvas.width = frameW;
          this.renderCanvas.height = frameH;
        }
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
}
