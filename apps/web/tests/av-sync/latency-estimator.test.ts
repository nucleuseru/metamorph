import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { TrackLatencyEstimator } from "../../src/lib/media/av-sync/latency-estimator.ts";

describe("TrackLatencyEstimator", () => {
  test("tracks worst-case bursty JoyAI video chunk arrival envelope without collapsing", () => {
    const estimator = new TrackLatencyEstimator();
    const burstIntervalMs = 166.67; // 4 frames per 24fps chunk

    let nowMs = 1_000;
    for (let chunk = 0; chunk < 12; chunk++) {
      const chunkArrivalMs = 1_000 + chunk * burstIntervalMs + 850;
      for (let i = 0; i < 4; i++) {
        const framePtsMs = 1_000 + (chunk * 4 + i) * 41.67;
        const sampleLat = chunkArrivalMs - framePtsMs;
        estimator.observe(sampleLat, chunkArrivalMs);
      }
      nowMs = chunkArrivalMs;
    }

    const effective = estimator.effectiveLatencyMs(2.0);
    assert.ok(nowMs > 1_000);
    assert.ok(
      estimator.latencyMs >= 780 && estimator.latencyMs <= 870,
      `Expected EWMA latency near upper envelope (~810ms), got ${estimator.latencyMs}`,
    );
    assert.ok(
      effective >= 830,
      `Expected effective latency with jitter cushion >= 830ms, got ${effective}`,
    );
  });

  test("rises rapidly on latency spikes and decays smoothly on recovery", () => {
    const estimator = new TrackLatencyEstimator();
    estimator.observe(300, 1_000);
    assert.equal(estimator.latencyMs, 300);

    // Single spike to 900ms jumps significantly (alphaUp = 0.35 -> 300 + 0.35*600 = 510)
    estimator.observe(900, 1_200);
    assert.ok(
      estimator.latencyMs >= 505,
      `Expected rapid rise >= 505ms, got ${estimator.latencyMs}`,
    );

    estimator.observe(900, 1_400);
    const peak = estimator.latencyMs;
    assert.ok(peak > 630);

    // Recovery back to 300ms decays gently per sample (alphaDown = 0.04)
    estimator.observe(300, 1_600);
    const afterOneRecovery = estimator.latencyMs;
    assert.ok(
      afterOneRecovery > peak - 30 && afterOneRecovery < peak,
      `Expected smooth small decay from ${peak}, got ${afterOneRecovery}`,
    );
  });

  test("clamps outliers, ignores non-finite inputs, and resets cleanly", () => {
    const estimator = new TrackLatencyEstimator({ maxSampleMs: 1_500 });
    estimator.observe(-50, 100);
    assert.equal(estimator.latencyMs, 0);
    assert.equal(estimator.hasSample, true);

    estimator.observe(10_000, 200);
    assert.ok(estimator.latencyMs <= 1_500);

    const beforeNaN = estimator.latencyMs;
    estimator.observe(Number.NaN, 300);
    estimator.observe(Number.POSITIVE_INFINITY, 400);
    assert.equal(estimator.latencyMs, beforeNaN);

    estimator.reset();
    assert.equal(estimator.hasSample, false);
    assert.equal(estimator.latencyMs, 0);
    assert.equal(estimator.jitterMs, 0);
    assert.equal(estimator.lastArrivalMs, null);
  });
});
