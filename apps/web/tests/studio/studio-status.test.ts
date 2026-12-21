import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  formatTimer,
  getSessionReadyMessage,
  getStageStatusBadge,
  isSessionProvisioningOrWarming,
} from "../../src/components/studio/studio-status.ts";

describe("studio-status helpers", () => {
  test("formatTimer formats mm:ss and clamps negative durations", () => {
    assert.equal(formatTimer(-5), "00:00");
    assert.equal(formatTimer(0), "00:00");
    assert.equal(formatTimer(9), "00:09");
    assert.equal(formatTimer(125), "02:05");
  });

  test("getSessionReadyMessage adapts copy to active modalities", () => {
    assert.equal(getSessionReadyMessage(true, true).title, "Getting your studio ready...");
    assert.equal(getSessionReadyMessage(true, false).title, "Getting your look ready...");
    assert.equal(getSessionReadyMessage(false, true).title, "Getting your voice ready...");
  });

  test("getStageStatusBadge resolves live, warming, stopping, and idle states", () => {
    assert.equal(
      getStageStatusBadge({
        isSessionLive: false,
        isStarting: false,
        isStopping: false,
        sessionStatus: null,
        streamPhase: "disconnected",
      }),
      null,
    );

    assert.deepEqual(
      getStageStatusBadge({
        isSessionLive: true,
        isStarting: false,
        isStopping: false,
        sessionStatus: "warming",
        streamPhase: "disconnected",
      }),
      { label: "Warming up...", variant: "accent", indicator: "spinner" },
    );

    assert.deepEqual(
      getStageStatusBadge({
        isSessionLive: true,
        isStarting: false,
        isStopping: false,
        sessionStatus: "active",
        streamPhase: "streaming",
      }),
      { label: "LIVE", variant: "live", indicator: "live-dot" },
    );

    assert.deepEqual(
      getStageStatusBadge({
        isSessionLive: true,
        isStarting: false,
        isStopping: true,
        sessionStatus: "active",
        streamPhase: "streaming",
      }),
      { label: "Ending...", variant: "secondary", indicator: "spinner" },
    );
  });

  test("isSessionProvisioningOrWarming is true only while waiting for stream", () => {
    assert.equal(
      isSessionProvisioningOrWarming({
        isSessionLive: true,
        isStopping: false,
        sessionStatus: "warming",
        streamPhase: "disconnected",
      }),
      true,
    );
    assert.equal(
      isSessionProvisioningOrWarming({
        isSessionLive: true,
        isStopping: false,
        sessionStatus: "active",
        streamPhase: "streaming",
      }),
      false,
    );
    assert.equal(
      isSessionProvisioningOrWarming({
        isSessionLive: true,
        isStopping: true,
        sessionStatus: "warming",
        streamPhase: "disconnected",
      }),
      false,
    );
  });
});
