import { FrameFlags, VideoCodec, type VideoCodec as VideoCodecType } from "@metamorph/shared";

export interface QueuedVideoFrame<TPayload> {
  readonly ptsUs: bigint;
  readonly ptsMs: number;
  readonly seq: number;
  readonly codec: VideoCodecType;
  readonly flags: FrameFlags;
  readonly isKeyframe: boolean;
  readonly arrivedAtMs: number;
  readonly payload: TPayload;
  readonly onDrop?: (() => void) | undefined;
}

export interface SelectDueFrameResult<TPayload> {
  readonly frame: QueuedVideoFrame<TPayload> | null;
  readonly droppedCount: number;
}

function compareQueuedFrames<TPayload>(
  a: QueuedVideoFrame<TPayload>,
  b: QueuedVideoFrame<TPayload>,
): number {
  if (a.ptsUs < b.ptsUs) return -1;
  if (a.ptsUs > b.ptsUs) return 1;
  if (a.seq < b.seq) return -1;
  if (a.seq > b.seq) return 1;
  return 0;
}

/**
 * Bounded, PTS-sorted video frame queue with GOP-safe overflow eviction for H.264.
 */
export class VideoFrameQueue<TPayload> {
  private readonly items: Array<QueuedVideoFrame<TPayload>> = [];
  private maxLength: number;
  private needsKeyframeRecoveryValue = false;

  constructor(maxLength: number) {
    this.maxLength = Math.max(1, Math.floor(maxLength));
  }

  get length(): number {
    return this.items.length;
  }

  get needsKeyframeRecovery(): boolean {
    return this.needsKeyframeRecoveryValue;
  }

  consumeNeedsKeyframeRecovery(): boolean {
    const val = this.needsKeyframeRecoveryValue;
    this.needsKeyframeRecoveryValue = false;
    return val;
  }

  setMaxLength(maxLength: number): number {
    this.maxLength = Math.max(1, Math.floor(maxLength));
    return this.evictOverflow();
  }

  /**
   * Insert a frame in PTS order and evict overflow frames safely. Returns number of frames dropped.
   */
  enqueue(frame: QueuedVideoFrame<TPayload>): number {
    const len = this.items.length;
    if (len === 0) {
      this.items.push(frame);
      return this.evictOverflow();
    }

    const last = this.items[len - 1];
    if (last !== undefined && compareQueuedFrames(last, frame) <= 0) {
      this.items.push(frame);
    } else {
      let lo = 0;
      let hi = len;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        const midItem = this.items[mid];
        if (midItem !== undefined && compareQueuedFrames(midItem, frame) <= 0) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      this.items.splice(lo, 0, frame);
    }

    return this.evictOverflow();
  }

  peekHead(): QueuedVideoFrame<TPayload> | null {
    return this.items[0] ?? null;
  }

  /**
   * Select the newest frame whose `ptsMs <= targetPtsMs`, dropping any older due frames.
   */
  selectDueFrame(targetPtsMs: number): SelectDueFrameResult<TPayload> {
    let dueCount = 0;
    while (dueCount < this.items.length) {
      const candidate = this.items[dueCount];
      if (candidate === undefined || candidate.ptsMs > targetPtsMs) {
        break;
      }
      dueCount++;
    }

    if (dueCount === 0) {
      return { frame: null, droppedCount: 0 };
    }

    const dueFrames = this.items.splice(0, dueCount);
    const chosen = dueFrames[dueFrames.length - 1] ?? null;
    const skippedCount = Math.max(0, dueFrames.length - 1);
    for (let i = 0; i < skippedCount; i++) {
      dueFrames[i]?.onDrop?.();
    }
    return {
      frame: chosen,
      droppedCount: skippedCount,
    };
  }

  /**
   * Drain leading frames up to `maxPtsMs` in strict PTS order (used for H.264 sequential decode).
   */
  drainUpTo(maxPtsMs: number): Array<QueuedVideoFrame<TPayload>> {
    let count = 0;
    while (count < this.items.length) {
      const candidate = this.items[count];
      if (candidate === undefined || candidate.ptsMs > maxPtsMs) {
        break;
      }
      count++;
    }
    if (count === 0) {
      return [];
    }
    return this.items.splice(0, count);
  }

  /**
   * Remove leading non-keyframe H.264 delta packets until a keyframe is at head (if any).
   */
  discardLeadingDeltas(): number {
    let firstKeyIdx = -1;
    for (let i = 0; i < this.items.length; i++) {
      const item = this.items[i];
      if (item !== undefined && item.isKeyframe) {
        firstKeyIdx = i;
        break;
      }
    }

    const dropCount = firstKeyIdx === -1 ? this.items.length : firstKeyIdx;
    if (dropCount === 0) {
      return 0;
    }

    const dropped = this.items.splice(0, dropCount);
    for (const item of dropped) {
      item.onDrop?.();
    }
    return dropped.length;
  }

  clear(): number {
    const count = this.items.length;
    if (count === 0) {
      this.needsKeyframeRecoveryValue = false;
      return 0;
    }
    const removed = this.items.splice(0, count);
    for (const item of removed) {
      item.onDrop?.();
    }
    this.needsKeyframeRecoveryValue = false;
    return removed.length;
  }

  private evictOverflow(): number {
    let droppedCount = 0;
    while (this.items.length > this.maxLength) {
      const head = this.items[0];
      if (head === undefined) break;

      const isH264Head = head.codec === VideoCodec.H264_ANNEXB;
      if (!isH264Head) {
        const dropped = this.items.shift();
        dropped?.onDrop?.();
        droppedCount++;
        continue;
      }

      if (!head.isKeyframe) {
        let firstKeyIdx = -1;
        for (let i = 1; i < this.items.length; i++) {
          if (this.items[i]?.isKeyframe) {
            firstKeyIdx = i;
            break;
          }
        }
        const removeCount = firstKeyIdx === -1 ? 1 : firstKeyIdx;
        const removed = this.items.splice(0, removeCount);
        for (const item of removed) {
          item.onDrop?.();
        }
        droppedCount += removed.length;
        continue;
      }

      // Head is an H.264 keyframe: evict the entire leading GOP up to the next keyframe.
      let nextKeyIdx = -1;
      for (let i = 1; i < this.items.length; i++) {
        if (this.items[i]?.isKeyframe) {
          nextKeyIdx = i;
          break;
        }
      }

      if (nextKeyIdx !== -1) {
        const removedGop = this.items.splice(0, nextKeyIdx);
        for (const item of removedGop) {
          item.onDrop?.();
        }
        droppedCount += removedGop.length;
      } else {
        // Single oversized GOP without a newer keyframe: drop newest tail delta to keep prefix decodable
        // and signal keyframe recovery so the sender/decoder can start a fresh GOP.
        const droppedTail = this.items.pop();
        droppedTail?.onDrop?.();
        droppedCount++;
        this.needsKeyframeRecoveryValue = true;
      }
    }
    return droppedCount;
  }
}
