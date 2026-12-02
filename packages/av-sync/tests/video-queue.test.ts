import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { FrameFlags, VideoCodec } from "@metamorph/shared";

import { VideoFrameQueue } from "../src/video-queue.ts";

describe("VideoFrameQueue", () => {
  test("maintains PTS and seq ordering and skips stale due frames cleanly", () => {
    const queue = new VideoFrameQueue<string>(16);
    const dropped: string[] = [];

    queue.enqueue({
      ptsUs: 200_000n,
      ptsMs: 200,
      seq: 2,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      isKeyframe: true,
      arrivedAtMs: 250,
      payload: "f2",
      onDrop: () => dropped.push("f2"),
    });
    queue.enqueue({
      ptsUs: 100_000n,
      ptsMs: 100,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      isKeyframe: true,
      arrivedAtMs: 251,
      payload: "f1",
      onDrop: () => dropped.push("f1"),
    });
    queue.enqueue({
      ptsUs: 300_000n,
      ptsMs: 300,
      seq: 3,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      isKeyframe: true,
      arrivedAtMs: 320,
      payload: "f3",
      onDrop: () => dropped.push("f3"),
    });

    assert.equal(queue.peekHead()?.payload, "f1");

    const noneDue = queue.selectDueFrame(50);
    assert.equal(noneDue.frame, null);
    assert.equal(noneDue.droppedCount, 0);

    const res = queue.selectDueFrame(220);
    assert.equal(res.frame?.payload, "f2");
    assert.equal(res.droppedCount, 1);
    assert.deepEqual(dropped, ["f1"]);
    assert.equal(queue.length, 1);
    assert.equal(queue.peekHead()?.payload, "f3");
  });

  test("evicts entire leading H.264 GOP on overflow so no orphaned P-frames remain", () => {
    const queue = new VideoFrameQueue<string>(4);
    const dropped: string[] = [];

    const push = (seq: number, ptsMs: number, key: boolean) =>
      queue.enqueue({
        ptsUs: BigInt(ptsMs * 1_000),
        ptsMs,
        seq,
        codec: VideoCodec.H264_ANNEXB,
        flags: key ? FrameFlags.KEYFRAME : FrameFlags.NONE,
        isKeyframe: key,
        arrivedAtMs: ptsMs + 50,
        payload: `s${seq}`,
        onDrop: () => dropped.push(`s${seq}`),
      });

    // GOP 1: s1 (I), s2 (P), s3 (P)
    push(1, 100, true);
    push(2, 140, false);
    push(3, 180, false);
    // GOP 2: s4 (I), s5 (P) -> exceeds maxLength=4, should drop entire GOP 1 (s1, s2, s3)
    push(4, 220, true);
    const overflowDrops = push(5, 260, false);

    assert.equal(overflowDrops, 3);
    assert.deepEqual(dropped, ["s1", "s2", "s3"]);
    assert.equal(queue.length, 2);
    assert.equal(queue.peekHead()?.payload, "s4");
    assert.equal(queue.peekHead()?.isKeyframe, true);
  });

  test("signals keyframe recovery when single oversized H.264 GOP exceeds maxLength", () => {
    const queue = new VideoFrameQueue<string>(3);
    const dropped: string[] = [];

    for (let i = 0; i < 4; i++) {
      queue.enqueue({
        ptsUs: BigInt((i + 1) * 40_000),
        ptsMs: (i + 1) * 40,
        seq: i + 1,
        codec: VideoCodec.H264_ANNEXB,
        flags: i === 0 ? FrameFlags.KEYFRAME : FrameFlags.NONE,
        isKeyframe: i === 0,
        arrivedAtMs: 100,
        payload: `p${i}`,
        onDrop: () => dropped.push(`p${i}`),
      });
    }

    assert.equal(queue.length, 3);
    assert.equal(queue.peekHead()?.payload, "p0");
    assert.equal(queue.consumeNeedsKeyframeRecovery(), true);
    assert.equal(queue.consumeNeedsKeyframeRecovery(), false);
    assert.deepEqual(dropped, ["p3"]);
  });

  test("discardLeadingDeltas and clear invoke onDrop cleanly", () => {
    const queue = new VideoFrameQueue<string>(8);
    const dropped: string[] = [];

    queue.enqueue({
      ptsUs: 40_000n,
      ptsMs: 40,
      seq: 1,
      codec: VideoCodec.H264_ANNEXB,
      flags: FrameFlags.NONE,
      isKeyframe: false,
      arrivedAtMs: 80,
      payload: "orphan1",
      onDrop: () => dropped.push("orphan1"),
    });
    queue.enqueue({
      ptsUs: 80_000n,
      ptsMs: 80,
      seq: 2,
      codec: VideoCodec.H264_ANNEXB,
      flags: FrameFlags.KEYFRAME,
      isKeyframe: true,
      arrivedAtMs: 120,
      payload: "key1",
      onDrop: () => dropped.push("key1"),
    });

    assert.equal(queue.discardLeadingDeltas(), 1);
    assert.deepEqual(dropped, ["orphan1"]);
    assert.equal(queue.length, 1);

    assert.equal(queue.clear(), 1);
    assert.deepEqual(dropped, ["orphan1", "key1"]);
  });
});
