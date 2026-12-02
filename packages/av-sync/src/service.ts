import type { Track as TrackType } from "@metamorph/shared";
import { Context, Effect, Layer } from "effect";

import {
  AVSyncEngine,
  makeAVSyncEngineEffect,
  type ConfigureTracksInput,
  type NoteAudioArrivalInput,
  type PollVideoFrameResult,
  type PushVideoFrameInput,
  type SyncTickResult,
} from "./engine.ts";
import type { InvalidSyncConfigError } from "./errors.ts";
import type { AVSyncConfig, AVSyncTelemetry, AudioWorkletTelemetry } from "./schema.ts";

export interface AVSyncServiceShape {
  readonly engine: AVSyncEngine<unknown>;
  readonly configureTracks: (input: ConfigureTracksInput) => Effect.Effect<void>;
  readonly setTrackPaused: (track: TrackType, paused: boolean) => Effect.Effect<void>;
  readonly setManualOffsetMs: (offsetMs: number) => Effect.Effect<void>;
  readonly pushVideoFrame: <TPayload>(
    input: PushVideoFrameInput<TPayload>,
  ) => Effect.Effect<number>;
  readonly noteAudioArrival: (input: NoteAudioArrivalInput) => Effect.Effect<void>;
  readonly updateAudioCursor: (telemetry: AudioWorkletTelemetry) => Effect.Effect<void>;
  readonly tick: (nowMs?: number) => Effect.Effect<SyncTickResult>;
  readonly pollVideoFrame: <TPayload = unknown>(
    nowMs?: number,
  ) => Effect.Effect<PollVideoFrameResult<TPayload>>;
  readonly getTelemetry: (nowMs?: number) => Effect.Effect<AVSyncTelemetry>;
  readonly resetTrack: (track: TrackType) => Effect.Effect<void>;
  readonly reset: Effect.Effect<void>;
}

/**
 * Effect service wrapper around `AVSyncEngine` with scoped cleanup.
 */
export class AVSyncService extends Context.Service<AVSyncService, AVSyncServiceShape>()(
  "@metamorph/av-sync/AVSyncService",
) {
  static readonly layer = (
    config?: Partial<AVSyncConfig>,
    clock?: () => number,
  ): Layer.Layer<AVSyncService, InvalidSyncConfigError> =>
    Layer.effect(
      AVSyncService,
      Effect.gen(function* () {
        const engine = yield* Effect.acquireRelease(
          makeAVSyncEngineEffect<unknown>(config, clock),
          (acquired) => Effect.sync(() => acquired.reset()),
        );

        const configureTracks = Effect.fnUntraced(function* (input: ConfigureTracksInput) {
          yield* Effect.sync(() => engine.configureTracks(input));
        });

        const setTrackPaused = Effect.fnUntraced(function* (track: TrackType, paused: boolean) {
          yield* Effect.sync(() => engine.setTrackPaused(track, paused));
        });

        const setManualOffsetMs = Effect.fnUntraced(function* (offsetMs: number) {
          yield* Effect.sync(() => engine.setManualOffsetMs(offsetMs));
        });

        const pushVideoFrame = <TPayload>(
          input: PushVideoFrameInput<TPayload>,
        ): Effect.Effect<number> =>
          Effect.sync(() => engine.pushVideoFrame(input as PushVideoFrameInput<unknown>));

        const noteAudioArrival = Effect.fnUntraced(function* (input: NoteAudioArrivalInput) {
          yield* Effect.sync(() => engine.noteAudioArrival(input));
        });

        const updateAudioCursor = Effect.fnUntraced(function* (telemetry: AudioWorkletTelemetry) {
          yield* Effect.sync(() => engine.updateAudioCursor(telemetry));
        });

        const tick = Effect.fnUntraced(function* (nowMs?: number) {
          return yield* Effect.sync(() => engine.tick(nowMs));
        });

        const pollVideoFrame = <TPayload = unknown>(
          nowMs?: number,
        ): Effect.Effect<PollVideoFrameResult<TPayload>> =>
          Effect.sync(() => engine.pollVideoFrame(nowMs) as PollVideoFrameResult<TPayload>);

        const getTelemetry = Effect.fnUntraced(function* (nowMs?: number) {
          return yield* Effect.sync(() => engine.getTelemetry(nowMs));
        });

        const resetTrack = Effect.fnUntraced(function* (track: TrackType) {
          yield* Effect.sync(() => engine.resetTrack(track));
        });

        const reset = Effect.sync(() => engine.reset());

        return AVSyncService.of({
          engine,
          configureTracks,
          setTrackPaused,
          setManualOffsetMs,
          pushVideoFrame,
          noteAudioArrival,
          updateAudioCursor,
          tick,
          pollVideoFrame,
          getTelemetry,
          resetTrack,
          reset,
        });
      }),
    );
}
