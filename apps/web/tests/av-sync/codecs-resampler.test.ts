import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { StreamingResampler } from "../../src/lib/media/av-sync/audio-player.ts";
import { isAnnexBKeyframe } from "../../src/lib/media/av-sync/video-presenter.ts";

describe("isAnnexBKeyframe", () => {
  test("detects IDR (NAL 5) and SPS (NAL 7) with 3-byte and 4-byte Annex-B start codes", () => {
    assert.equal(isAnnexBKeyframe(new Uint8Array([0, 0, 0, 1, 0x65, 0x88, 0x84])), true);
    assert.equal(isAnnexBKeyframe(new Uint8Array([0, 0, 1, 0x67, 0x42, 0xe0, 0x1e])), true);
    assert.equal(
      isAnnexBKeyframe(new Uint8Array([0, 0, 0, 1, 0x41, 0x9a, 0, 0, 1, 0x65, 0x11])),
      true,
    );
  });

  test("returns false for non-IDR slices, empty payloads, and too-short buffers", () => {
    assert.equal(isAnnexBKeyframe(new Uint8Array([0, 0, 0, 1, 0x41, 0x9a, 0x22])), false);
    assert.equal(isAnnexBKeyframe(new Uint8Array([0, 0, 1, 0x41, 0x9a])), false);
    assert.equal(isAnnexBKeyframe(new Uint8Array(0)), false);
    assert.equal(isAnnexBKeyframe(new Uint8Array([0, 0, 0, 1])), false);
  });
});

describe("StreamingResampler", () => {
  test("passes through unchanged at equal sample rates and handles empty input", () => {
    const resampler = new StreamingResampler(22050, 22050);
    assert.equal(resampler.process(new Float32Array(0)).length, 0);

    const input = new Float32Array([0.1, -0.2, 0.3, -0.4]);
    const output = resampler.process(input);
    assert.deepEqual([...output], [...input]);
  });

  test("upsamples and downsamples across block boundaries preserving low-frequency sine continuity", () => {
    const fromRate = 22050;
    const toRate = 48000;
    const freqHz = 220;
    const resampler = new StreamingResampler(fromRate, toRate);

    // Feed 1 second in two blocks to verify stateful boundary continuity
    const blockA = new Float32Array(11025);
    const blockB = new Float32Array(11025);
    for (let i = 0; i < 11025; i++) {
      blockA[i] = Math.sin((2 * Math.PI * freqHz * i) / fromRate);
      blockB[i] = Math.sin((2 * Math.PI * freqHz * (i + 11025)) / fromRate);
    }

    const outA = resampler.process(blockA);
    const outB = resampler.process(blockB);
    const totalOut = outA.length + outB.length;
    assert.ok(
      Math.abs(totalOut - toRate) <= 10,
      `Expected ~${toRate} upsampled samples, got ${totalOut}`,
    );

    // Boundary transition between outA end and outB start has no step discontinuity
    const stepDiff = Math.abs((outB[0] ?? 0) - (outA[outA.length - 1] ?? 0));
    const maxSlope = (2 * Math.PI * freqHz) / toRate + 0.02;
    assert.ok(stepDiff <= maxSlope, `Expected smooth block boundary, got step=${stepDiff}`);

    // Downsampler reduces length proportionally
    const down = new StreamingResampler(48000, 16000);
    const downOut = down.process(new Float32Array(4800));
    assert.ok(Math.abs(downOut.length - 1600) <= 5);
  });
});
