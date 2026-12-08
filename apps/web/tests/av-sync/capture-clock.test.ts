import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { AudioCaptureClock, VideoCaptureClock } from "../../src/lib/media/av-sync/capture-clock.ts";

describe("AudioCaptureClock", () => {
  test("rejects 0-35ms main-thread jitter, subtracts baseLatency, and tracks crystal drift", () => {
    let nowMs = 1_000;
    const clock = new AudioCaptureClock({
      targetSampleRate: 22_050,
      chunkSamples: 882, // exact 40ms chunks
      baseLatencyMs: 12,
      clock: () => nowMs,
    });

    const jitterPattern = [0, 18, 5, 34, 2, 22, 9, 1, 29, 4, 15, 0, 26, 3, 11];
    const ptsList: bigint[] = [];

    for (let i = 0; i < 40; i++) {
      const idealEndMs = 1_000 + (i + 1) * 40;
      const jitterMs = jitterPattern[i % jitterPattern.length] ?? 0;
      nowMs = idealEndMs + jitterMs;
      ptsList.push(clock.nextChunkPtsUs(i * 882, nowMs));
    }

    // First chunk ideal capture start = 1000 - 12 = 988ms -> 988,000 us
    assert.ok(
      ptsList[0]! >= 985_000n && ptsList[0]! <= 995_000n,
      `Expected initial PTS near 988,000us, got ${ptsList[0]}`,
    );

    // Check steady spacing near 40,000 us despite up to 34ms arrival jitter
    for (let i = 15; i < ptsList.length; i++) {
      const deltaUs = Number(ptsList[i]! - ptsList[i - 1]!);
      assert.ok(
        deltaUs >= 39_500 && deltaUs <= 40_500,
        `Expected steady ~40,000us step at i=${i}, got ${deltaUs}us`,
      );
    }

    // Simulate +80 ppm crystal drift (wall clock advances slightly slower than sample clock)
    const beforeDrift = ptsList[ptsList.length - 1]!;
    for (let i = 40; i < 140; i++) {
      const sampleTimeMs = (i + 1) * 40;
      nowMs = 1_000 + sampleTimeMs * 0.99992;
      const pts = clock.nextChunkPtsUs(i * 882, nowMs);
      assert.ok(pts > beforeDrift);
    }

    // Simulate >250ms discontinuity (e.g. mic device switch / tab sleep) -> re-anchors monotonically
    const prevPts = clock.nextChunkPtsUs(140 * 882, nowMs);
    clock.reset(false);
    nowMs += 800;
    const afterGapPts = clock.nextChunkPtsUs(0, nowMs);
    assert.ok(afterGapPts > prevPts);
    assert.ok(Number(afterGapPts - prevPts) >= 700_000);
  });
});

describe("VideoCaptureClock", () => {
  test("falls back cleanly to monotonic clock when requestVideoFrameCallback is absent", () => {
    let nowMs = 2_000;
    const clock = new VideoCaptureClock({ clock: () => nowMs });
    clock.attach(null);

    const p1 = clock.samplePtsUs();
    assert.equal(p1, 2_000_000n);

    // Even if clock fails to advance or regresses slightly, monotonicity holds
    nowMs = 1_990;
    const p2 = clock.samplePtsUs();
    assert.equal(p2, 2_000_001n);

    nowMs = 2_042;
    const p3 = clock.samplePtsUs();
    assert.equal(p3, 2_042_000n);
  });

  test("uses valid requestVideoFrameCallback presentationTime and ignores bogus timestamps", () => {
    let nowMs = 3_000;
    let storedCb: ((now: number, meta: { presentationTime?: number }) => void) | null = null;
    let cancelledHandle: number | null = null;

    const fakeVideo = {
      requestVideoFrameCallback(cb: (now: number, meta: { presentationTime?: number }) => void) {
        storedCb = cb;
        return 77;
      },
      cancelVideoFrameCallback(handle: number) {
        cancelledHandle = handle;
      },
    } as unknown as HTMLVideoElement;

    const clock = new VideoCaptureClock({ clock: () => nowMs });
    clock.attach(fakeVideo);
    assert.ok(storedCb !== null);

    // Frame presented 18ms before samplePtsUs is read
    nowMs = 3_018;
    (storedCb as (now: number, meta: { presentationTime?: number }) => void)(3_018, {
      presentationTime: 3_000,
    });
    assert.equal(clock.samplePtsUs(3_018), 3_000_000n);

    // Bogus presentationTime outside +/-250ms falls back to callback `now`
    nowMs = 3_060;
    (storedCb as (now: number, meta: { presentationTime?: number }) => void)(3_060, {
      presentationTime: 99_999,
    });
    assert.equal(clock.samplePtsUs(3_060), 3_060_000n);

    clock.detach();
    assert.equal(cancelledHandle, 77);
  });
});
