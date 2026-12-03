import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { StreamingResampler } from "../src/web/audio-player.ts";

function measureTonePower(samples: Float32Array, sampleRate: number, freqHz: number): number {
  let re = 0;
  let im = 0;
  const start = Math.floor(samples.length * 0.25); // skip filter transient
  const count = samples.length - start;
  const omega = (2 * Math.PI * freqHz) / sampleRate;
  for (let i = start; i < samples.length; i++) {
    const s = samples[i] ?? 0;
    const angle = omega * (i - start);
    re += s * Math.cos(angle);
    im -= s * Math.sin(angle);
  }
  return Math.sqrt(re * re + im * im) / Math.max(1, count);
}

function runResampledTone(freqHz: number, inRate = 22_050, outRate = 48_000): Float32Array {
  const resampler = new StreamingResampler(inRate, outRate);
  const outChunks: Array<Float32Array> = [];
  const blockLen = 882;
  for (let offset = 0; offset < inRate; offset += blockLen) {
    const len = Math.min(blockLen, inRate - offset);
    const chunk = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      chunk[i] = 0.5 * Math.sin((2 * Math.PI * freqHz * (offset + i)) / inRate);
    }
    outChunks.push(resampler.process(chunk));
  }

  const totalOut = outChunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalOut);
  let cursor = 0;
  for (const c of outChunks) {
    merged.set(c, cursor);
    cursor += c.length;
  }
  return merged;
}

describe("StreamingResampler", () => {
  test("preserves 1 kHz passband tone when upsampling 22050 -> 48000 Hz", () => {
    const outRate = 48_000;
    const merged = runResampledTone(1_000, 22_050, outRate);
    const fundamentalMag = measureTonePower(merged, outRate, 1_000);
    assert.ok(fundamentalMag > 0.23, `Expected preserved 1 kHz tone, got ${fundamentalMag}`);
  });

  test("upsamples 8 kHz tone cleanly while rejecting reflected ultrasonic image", () => {
    const inRate = 22_050;
    const outRate = 48_000;
    const merged = runResampledTone(8_000, inRate, outRate);
    const fundamentalMag = measureTonePower(merged, outRate, 8_000);
    const imageMag = measureTonePower(merged, outRate, inRate - 8_000);

    assert.ok(fundamentalMag > 0.15, `Expected preserved 8 kHz tone, got ${fundamentalMag}`);
    assert.ok(
      imageMag < fundamentalMag * 0.1,
      `Expected >20 dB imaging rejection at 14.05 kHz, got fund=${fundamentalMag}, img=${imageMag}`,
    );
  });

  test("preserves continuous phase across chunk boundaries without discontinuities", () => {
    const resampler = new StreamingResampler(22_050, 48_000);
    const chunkA = new Float32Array(441);
    const chunkB = new Float32Array(441);
    for (let i = 0; i < 441; i++) {
      chunkA[i] = 0.4 * Math.sin((2 * Math.PI * 440 * i) / 22_050);
      chunkB[i] = 0.4 * Math.sin((2 * Math.PI * 440 * (i + 441)) / 22_050);
    }

    const outA = resampler.process(chunkA);
    const outB = resampler.process(chunkB);
    const boundaryStep = Math.abs((outB[0] ?? 0) - (outA[outA.length - 1] ?? 0));
    assert.ok(boundaryStep < 0.08, `Expected smooth chunk seam, got delta=${boundaryStep}`);
  });
});
