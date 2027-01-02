import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  formatByteSize,
  formatDurationSeconds,
  formatOfflineModeLabel,
  formatOfflineStageLabel,
  formatOrientationResolution,
} from "../../src/components/offline/offline-status.ts";
import type { OfflineJob } from "../../src/lib/api-client.ts";

function makeJob(overrides: Partial<OfflineJob> = {}): OfflineJob {
  return {
    id: "job-12345678",
    userId: "user-1",
    personaId: "persona-1",
    personaName: "Hero",
    mode: "video_and_voice",
    status: "processing",
    stage: "swapping_video",
    prompt: "Swap character",
    orientation: "portrait",
    sourceFilename: "clip.mp4",
    sourceMimeType: "video/mp4",
    sourceByteSize: 1024 * 1024 * 5,
    sourceUrl: null,
    outputUrl: null,
    outputByteSize: null,
    durationS: 8.5,
    progressPct: 45,
    completedChunks: 8,
    totalChunks: 18,
    errorMessage: null,
    workerId: "colab-t4-1",
    startedAt: "2027-01-02T00:00:00.000Z",
    completedAt: null,
    createdAt: "2027-01-02T00:00:00.000Z",
    updatedAt: "2027-01-02T00:00:00.000Z",
    ...overrides,
  };
}

describe("offline-status helpers", () => {
  test("formats mode labels and chunk progress stages", () => {
    assert.equal(formatOfflineModeLabel("video_and_voice"), "Video + Voice");
    assert.equal(formatOfflineModeLabel("video_only"), "Video only");
    assert.equal(formatOfflineModeLabel("voice_only"), "Voice only");

    assert.equal(formatOfflineStageLabel(makeJob()), "Swapping video · Chunk 8/18");
    assert.equal(
      formatOfflineStageLabel(makeJob({ stage: "queued", status: "queued" })),
      "Queued for Colab T4 worker",
    );
    assert.equal(
      formatOfflineStageLabel(makeJob({ stage: "cloning_voice" })),
      "Cloning voice (Seed-VC)",
    );
    assert.equal(
      formatOfflineStageLabel(makeJob({ stage: "completed", status: "completed" })),
      "Ready",
    );
  });

  test("formats resolution, duration, and byte sizes", () => {
    assert.equal(formatOrientationResolution("portrait"), "720×1248 · 24 FPS");
    assert.equal(formatOrientationResolution("landscape"), "1248×720 · 24 FPS");
    assert.equal(formatOrientationResolution(null), "Auto 720p · 24 FPS");
    assert.equal(formatDurationSeconds(8.5), "8.5s");
    assert.equal(formatDurationSeconds(75), "1m 15s");
    assert.equal(formatByteSize(5 * 1024 * 1024), "5.0 MB");
  });
});
