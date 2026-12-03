import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { FrameFlags, Track, VideoCodec } from "@metamorph/shared";
import { Effect } from "effect";

import { AVSyncEngine, makeAVSyncEngine, makeAVSyncEngineEffect } from "../src/engine.ts";
import { InvalidSyncConfigError } from "../src/errors.ts";
import { toSharedSyncTelemetry } from "../src/schema.ts";
import { AVSyncService } from "../src/service.ts";

describe("AVSyncEngine & AVSyncService", () => {
  test("single-modality voice-only and video-only run in bypass without cross-track hold", () => {
    let nowMs = 1_000;
    const voiceEngine = makeAVSyncEngine(undefined, () => nowMs);
    voiceEngine.configureTracks({ videoEnabled: false, audioEnabled: true });
    voiceEngine.noteAudioArrival({ ptsUs: 800_000n, durationMs: 400, arrivedAtMs: 1_000 });
    voiceEngine.updateAudioCursor({
      currentPtsMs: 800,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 1_000,
    });

    const vTick = voiceEngine.tick(1_000);
    assert.equal(vTick.telemetry.syncActive, false);
    assert.equal(vTick.telemetry.mode, "bypass_audio_only");
    assert.equal(vTick.telemetry.videoHoldMs, 0);

    const videoEngine = makeAVSyncEngine(undefined, () => nowMs);
    videoEngine.configureTracks({ videoEnabled: true, audioEnabled: false });
    videoEngine.pushVideoFrame({
      ptsUs: 700_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1, 2]),
      arrivedAtMs: 1_000,
    });

    const vidTick = videoEngine.pollVideoFrame(1_060);
    assert.equal(vidTick.frame?.seq, 1);
    const vidTel = videoEngine.getTelemetry(1_060);
    assert.equal(vidTel.syncActive, false);
    assert.equal(vidTel.mode, "bypass_video_only");
    assert.equal(vidTel.audioHoldMs, 0);
  });

  test("dual-modality holds faster audio to align with slower 850ms video", () => {
    let nowMs = 10_000;
    const engine = makeAVSyncEngine({ safetyMarginMs: 40 }, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true, audioBlockTimeMs: 400 });
    engine.setAudioOutputLatencyMs(20);

    // Simulated audio worklet cursor tracking desiredWorkletPtsMs -> audio plays at locked target
    let workletPtsMs: number | null = null;
    let priming = true;
    let currentRate = 1.0;

    for (let stepMs = 0; stepMs <= 3_500; stepMs += 10) {
      nowMs = 10_000 + stepMs;

      // Audio arrives every 400ms with 450ms pipeline latency
      if (stepMs >= 450 && (stepMs - 450) % 400 === 0) {
        const capMs = nowMs - 450;
        engine.noteAudioArrival({
          ptsUs: BigInt(capMs * 1_000),
          durationMs: 400,
          arrivedAtMs: nowMs,
        });
        if (workletPtsMs === null) {
          workletPtsMs = capMs;
        }
      }

      // Video arrives every 40ms with 850ms pipeline latency
      if (stepMs >= 850 && (stepMs - 850) % 40 === 0) {
        const capMs = nowMs - 850;
        engine.pushVideoFrame({
          ptsUs: BigInt(capMs * 1_000),
          seq: Math.floor((stepMs - 850) / 40) + 1,
          codec: VideoCodec.MJPEG,
          flags: FrameFlags.KEYFRAME,
          payload: new Uint8Array([9]),
          arrivedAtMs: nowMs,
        });
      }

      // Advance simulated worklet cursor
      if (workletPtsMs !== null) {
        if (!priming) {
          workletPtsMs += 10 * currentRate;
        }
        engine.updateAudioCursor({
          currentPtsMs: workletPtsMs,
          bufferedMs: 400,
          priming,
          underruns: 0,
          playbackRate: currentRate,
          reportedAtMs: nowMs,
        });
      }

      const audioTick = engine.tick(nowMs);
      currentRate = audioTick.audioDirective.playbackRate;
      if (
        priming &&
        workletPtsMs !== null &&
        audioTick.audioDirective.desiredWorkletPtsMs !== null &&
        workletPtsMs <= audioTick.audioDirective.desiredWorkletPtsMs
      ) {
        priming = false;
      }
      if (audioTick.audioDirective.resyncTargetPtsMs !== null) {
        workletPtsMs = audioTick.audioDirective.resyncTargetPtsMs;
      }

      engine.pollVideoFrame(nowMs);
    }

    const telemetry = engine.getTelemetry(nowMs);
    assert.equal(telemetry.syncActive, true);
    assert.equal(telemetry.mode, "locked");
    assert.ok(
      telemetry.audioHoldMs > 300,
      `Expected substantial audio hold, got ${telemetry.audioHoldMs}`,
    );
    assert.ok(
      Math.abs(telemetry.avOffsetMs) < 45,
      `Expected converged |avOffsetMs| < 45ms, got ${telemetry.avOffsetMs}`,
    );
  });

  test("dual-modality holds faster video when audio + Bluetooth outputLatency is slower", () => {
    let nowMs = 5_000;
    const engine = makeAVSyncEngine({ safetyMarginMs: 40 }, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });
    engine.setAudioOutputLatencyMs(140); // Bluetooth headphones

    // Audio pipeline = 600ms + 140ms outputLatency = 740ms; Video = 350ms
    engine.noteAudioArrival({ ptsUs: 4_400_000n, durationMs: 400, arrivedAtMs: 5_000 });
    engine.updateAudioCursor({
      currentPtsMs: 4_400,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 5_000,
    });

    // Video frame captured at 4,650ms arrives early at 5,000ms (350ms latency)
    engine.pushVideoFrame({
      ptsUs: 4_650_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1]),
      arrivedAtMs: 5_000,
    });

    // At now=5,000, audio ear PTS = 4,400 - 140 = 4,260ms, so video frame at 4,650ms MUST wait
    const earlyPoll = engine.pollVideoFrame(5_000);
    assert.equal(earlyPoll.frame, null);

    // Advance 390ms -> audio ear PTS reaches 4,650ms -> frame 4,650ms is presented right in sync!
    nowMs = 5_390;
    engine.noteAudioArrival({ ptsUs: 4_790_000n, durationMs: 400, arrivedAtMs: 5_390 });
    engine.updateAudioCursor({
      currentPtsMs: 4_790,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 5_390,
    });

    const alignedPoll = engine.pollVideoFrame(5_390);
    assert.equal(alignedPoll.frame?.seq, 1);
    const tel = engine.getTelemetry(5_390);
    assert.equal(tel.syncActive, true);
    assert.ok(Math.abs(tel.avOffsetMs) <= 1, `Expected ~0ms avOffset, got ${tel.avOffsetMs}`);
  });

  test("handles dynamic latency crossover mid-session smoothly", () => {
    let nowMs = 1_000;
    const engine = makeAVSyncEngine(undefined, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    let seq = 1;
    const advance = (durationMs: number, videoLatMs: number, audioLatMs: number): void => {
      const endMs = nowMs + durationMs;
      while (nowMs < endMs) {
        nowMs += 40;
        engine.pushVideoFrame({
          ptsUs: BigInt((nowMs - videoLatMs) * 1_000),
          seq: seq++,
          codec: VideoCodec.MJPEG,
          flags: FrameFlags.KEYFRAME,
          payload: new Uint8Array([1]),
          arrivedAtMs: nowMs,
        });
        engine.noteAudioArrival({
          ptsUs: BigInt((nowMs - audioLatMs) * 1_000),
          durationMs: 40,
          arrivedAtMs: nowMs,
        });
        engine.tick(nowMs);
      }
    };

    advance(1_000, 300, 450);
    const initialTarget = engine.getTelemetry(nowMs).targetDelayMs;

    // Video spikes to 1,100ms
    advance(2_000, 1_100, 450);
    const spikedTarget = engine.getTelemetry(nowMs).targetDelayMs;
    assert.ok(
      spikedTarget > initialTarget + 400,
      `Expected target delay spike, got ${spikedTarget}`,
    );

    // Video recovers to 350ms -> target decays smoothly (not instantaneously)
    advance(1_500, 350, 450);
    const recoveringTarget = engine.getTelemetry(nowMs).targetDelayMs;
    assert.ok(recoveringTarget < spikedTarget);
    assert.ok(recoveringTarget > 500, `Expected gradual decay, got ${recoveringTarget}`);
  });

  test("corrects +80 ppm hardware clock drift over 10+ simulated minutes with zero hard resyncs", () => {
    let nowMs = 10_000;
    const engine = makeAVSyncEngine({ safetyMarginMs: 40 }, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    const pipelineLatMs = 400;
    let workletPtsMs = nowMs - (pipelineLatMs + 40);
    let currentRate = 1.0;

    // 10.5 minutes = 630,000 ms in 50ms steps
    const totalMs = 630_000;
    const stepMs = 50;
    let maxAbsDrift = 0;

    for (let elapsed = 0; elapsed <= totalMs; elapsed += stepMs) {
      nowMs = 10_000 + elapsed;
      if (elapsed % 200 === 0) {
        engine.noteAudioArrival({
          ptsUs: BigInt((nowMs - pipelineLatMs) * 1_000),
          durationMs: 200,
          arrivedAtMs: nowMs,
        });
        engine.pushVideoFrame({
          ptsUs: BigInt((nowMs - pipelineLatMs) * 1_000),
          seq: elapsed / 200 + 1,
          codec: VideoCodec.MJPEG,
          flags: FrameFlags.KEYFRAME,
          payload: new Uint8Array([1]),
          arrivedAtMs: nowMs,
        });
      }

      // Hardware crystal runs +80 ppm fast (1.00008x)
      if (elapsed > 0) {
        workletPtsMs += stepMs * currentRate * 1.00008;
      }
      engine.updateAudioCursor({
        currentPtsMs: workletPtsMs,
        bufferedMs: 300,
        priming: false,
        underruns: 0,
        playbackRate: currentRate,
        reportedAtMs: nowMs,
      });

      const res = engine.tick(nowMs);
      currentRate = res.audioDirective.playbackRate;
      maxAbsDrift = Math.max(maxAbsDrift, Math.abs(res.telemetry.audioDriftMs));
      assert.ok(currentRate >= 0.975 && currentRate <= 1.025, `Rate ${currentRate} out of bounds`);
    }

    const finalTelemetry = engine.getTelemetry(nowMs);
    assert.equal(finalTelemetry.audioHardResyncs, 0);
    assert.ok(
      maxAbsDrift <= 22,
      `Expected drift tightly bounded near deadband, got maxAbsDrift=${maxAbsDrift}`,
    );
  });

  test("issues opportunistic silenceTrimMs when audio lags and triggers hard resync with cooldown on severe stall", () => {
    let nowMs = 10_000;
    const engine = makeAVSyncEngine(undefined, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    engine.noteAudioArrival({
      ptsUs: 9_600_000n,
      durationMs: 400,
      flags: FrameFlags.SILENCE,
      arrivedAtMs: 10_000,
    });
    engine.pushVideoFrame({
      ptsUs: 9_600_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1]),
      arrivedAtMs: 10_000,
    });

    // Audio lags 80ms behind desired present PTS (9,560) -> cursor at 9,480
    engine.updateAudioCursor({
      currentPtsMs: 9_480,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 10_000,
    });

    const trimTick = engine.tick(10_000);
    assert.ok(trimTick.audioDirective.silenceTrimMs > 0);
    assert.ok(trimTick.audioDirective.playbackRate > 1.0);
    assert.equal(trimTick.audioDirective.resyncTargetPtsMs, null);

    // Severe discontinuity (>300ms): triggers resync once, then respects 400ms cooldown
    nowMs = 10_200;
    engine.updateAudioCursor({
      currentPtsMs: 9_100,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 10_200,
    });
    const resync1 = engine.tick(10_200);
    assert.ok(resync1.audioDirective.resyncTargetPtsMs !== null);
    assert.equal(resync1.telemetry.audioHardResyncs, 1);

    // Within 100ms cooldown -> no duplicate resync issued
    nowMs = 10_300;
    engine.updateAudioCursor({
      currentPtsMs: 9_100,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 10_300,
    });
    const resync2 = engine.tick(10_300);
    assert.equal(resync2.audioDirective.resyncTargetPtsMs, null);
    assert.equal(resync2.telemetry.audioHardResyncs, 1);
  });

  test("applies manualOffsetMs sign convention and headroom properly", () => {
    let nowMs = 5_000;
    const engine = makeAVSyncEngine({ safetyMarginMs: 40 }, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    engine.noteAudioArrival({ ptsUs: 4_700_000n, durationMs: 400, arrivedAtMs: 5_000 });
    engine.pushVideoFrame({
      ptsUs: 4_650_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1]),
      arrivedAtMs: 5_000,
    });
    engine.updateAudioCursor({
      currentPtsMs: 4_660,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 5_000,
    });

    // +100ms delays video relative to audio (videoTargetPtsMs = masterPtsMs - 100 = 4,560 < 4,650)
    engine.setManualOffsetMs(100);
    const delayedTick = engine.tick(5_000);
    assert.equal(Math.round(delayedTick.videoTargetPtsMs), 4_560);

    // -100ms advances video (videoTargetPtsMs = 4,760) and adds 100ms to rawTargetDelayMs
    engine.setManualOffsetMs(-100);
    const advancedTick = engine.tick(5_000);
    assert.equal(Math.round(advancedTick.videoTargetPtsMs), 4_760);
    assert.ok(advancedTick.telemetry.rawTargetDelayMs >= 350 + 100 + 40);
  });

  test("handles pause, stale peer timeout, virtual clock fallback, and per-track reset", () => {
    let nowMs = 1_000;
    const engine = makeAVSyncEngine({ staleTrackTimeoutMs: 2_000 }, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    engine.noteAudioArrival({ ptsUs: 800_000n, durationMs: 400, arrivedAtMs: 1_000 });
    engine.pushVideoFrame({
      ptsUs: 600_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1]),
      arrivedAtMs: 1_000,
    });
    engine.updateAudioCursor({
      currentPtsMs: 800,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 1_000,
    });

    assert.equal(engine.tick(1_000).telemetry.mode, "locked");

    // Pause audio -> video switches seamlessly to virtual_clock (no jump)
    engine.setTrackPaused(Track.AUDIO, true);
    nowMs = 1_040;
    const pausedTick = engine.tick(1_040);
    assert.equal(pausedTick.telemetry.audioState, "paused");
    assert.equal(pausedTick.telemetry.mode, "bypass_video_only");
    assert.ok(
      Math.abs(pausedTick.masterPtsMs - 840) < 25,
      `Expected smooth virtual clock continuity around 840ms, got ${pausedTick.masterPtsMs}`,
    );

    // Unpause audio and verify stale video timeout after 2,000ms
    engine.setTrackPaused(Track.AUDIO, false);
    nowMs = 3_100;
    engine.noteAudioArrival({ ptsUs: 2_900_000n, durationMs: 400, arrivedAtMs: 3_100 });
    engine.updateAudioCursor({
      currentPtsMs: 2_900,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 3_100,
    });
    const staleTick = engine.tick(3_100);
    assert.equal(staleTick.telemetry.videoState, "stale");
    assert.equal(staleTick.telemetry.syncActive, false);
    assert.equal(staleTick.telemetry.mode, "bypass_audio_only");

    // Resetting video track leaves audio state intact
    engine.resetTrack(Track.VIDEO);
    const afterVideoReset = engine.getTelemetry(3_100);
    assert.equal(afterVideoReset.videoLatencyMs, 0);
    assert.ok(afterVideoReset.audioLatencyMs > 0);
  });

  test("validates config via Effect and manages scoped lifecycle through AVSyncService", async () => {
    const exit = await Effect.runPromiseExit(
      makeAVSyncEngineEffect({ minPlayoutDelayMs: 1_500, maxPlayoutDelayMs: 500 }),
    );
    assert.equal(exit._tag, "Failure");

    assert.throws(() => makeAVSyncEngine({ minPlayoutDelayMs: -10 }), InvalidSyncConfigError);

    let capturedEngine: AVSyncEngine<unknown> | null = null;
    const shared = await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          const svc = yield* AVSyncService;
          capturedEngine = svc.engine;
          yield* svc.configureTracks({ videoEnabled: true, audioEnabled: true });
          yield* svc.noteAudioArrival({ ptsUs: 100_000n, arrivedAtMs: 300 });
          const tel = yield* svc.getTelemetry(300);
          return toSharedSyncTelemetry(tel);
        }).pipe(Effect.provide(AVSyncService.layer({ safetyMarginMs: 25 }, () => 300))),
      ),
    );

    assert.equal(shared.audio_latency_ms, 200);
    assert.ok(capturedEngine !== null);
    // Scope finalizer reset the underlying engine cleanly
    assert.equal((capturedEngine as AVSyncEngine<unknown>).getTelemetry(300).audioLatencyMs, 0);
  });

  test("60Hz video rAF polling never swallows pending audio resync or silence-trim directives", () => {
    let nowMs = 10_000;
    const engine = makeAVSyncEngine(undefined, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    engine.noteAudioArrival({ ptsUs: 9_600_000n, durationMs: 400, arrivedAtMs: 10_000 });
    engine.pushVideoFrame({
      ptsUs: 9_600_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1]),
      arrivedAtMs: 10_000,
    });
    engine.updateAudioCursor({
      currentPtsMs: 9_100,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 10_000,
    });

    // Video rAF runs multiple times before AudioWorklet telemetry ticks
    engine.pollVideoFrame(10_000);
    engine.peekVideoTargetPtsMs(10_016);
    engine.pollVideoFrame(10_032);

    const audioTick = engine.tick(10_032);
    assert.ok(audioTick.audioDirective.resyncTargetPtsMs !== null);
    assert.equal(audioTick.telemetry.audioHardResyncs, 1);
  });

  test("repeated setTrackPaused(Track.VIDEO, false) is idempotent and preserves queue & latency", () => {
    let nowMs = 2_000;
    const engine = makeAVSyncEngine(undefined, () => nowMs);
    engine.configureTracks({ videoEnabled: true, audioEnabled: true });

    engine.pushVideoFrame({
      ptsUs: 1_500_000n,
      seq: 1,
      codec: VideoCodec.MJPEG,
      flags: FrameFlags.KEYFRAME,
      payload: new Uint8Array([1, 2, 3]),
      arrivedAtMs: 2_000,
    });

    // Repeated unpause (e.g., server 'editing' messages) must not clear queue or reset latency
    engine.setTrackPaused(Track.VIDEO, false);
    engine.setTrackPaused(Track.VIDEO, false);

    const tel = engine.getTelemetry(2_000);
    assert.equal(tel.videoQueueLength, 1);
    assert.equal(tel.videoLatencyMs, 500);
  });

  test("voice-only bypass never slews playbackRate or triggers hard resyncs on audio drift", () => {
    let nowMs = 10_000;
    const engine = makeAVSyncEngine(
      { safetyMarginMs: 40, hardResyncThresholdMs: 280 },
      () => nowMs,
    );
    engine.configureTracks({ videoEnabled: false, audioEnabled: true, audioBlockTimeMs: 400 });

    engine.noteAudioArrival({
      ptsUs: 9_600_000n,
      durationMs: 400,
      flags: FrameFlags.SILENCE,
      arrivedAtMs: 10_000,
    });
    // Simulate severe >500ms cursor offset that would trigger hard resync & pitch slew in dual mode
    engine.updateAudioCursor({
      currentPtsMs: 8_900,
      bufferedMs: 400,
      priming: false,
      underruns: 0,
      playbackRate: 1.0,
      reportedAtMs: 10_000,
    });

    const tick = engine.tick(10_000);
    assert.equal(tick.telemetry.mode, "bypass_audio_only");
    assert.equal(tick.audioDirective.playbackRate, 1.0);
    assert.equal(tick.audioDirective.resyncTargetPtsMs, null);
    assert.equal(tick.audioDirective.silenceTrimMs, 0);
    assert.equal(tick.audioDirective.desiredWorkletPtsMs, null);
    assert.equal(tick.telemetry.audioDriftMs, 0);
    assert.equal(tick.telemetry.audioHardResyncs, 0);
  });
});
