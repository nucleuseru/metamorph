import { and, eq, isNotNull, sql } from "drizzle-orm";
import { Effect, Layer } from "effect";

import { providerMachineStats } from "../db/schema.ts";
import {
  MachineTelemetryStore,
  StoreError,
  TELEMETRY_EWMA_ALPHA,
  buildMachineTelemetrySnapshot,
  type MachineStatsRecord,
  type RecordImagePullInput,
  type RecordStartupFailureInput,
  type RecordStartupReadyInput,
} from "../orchestrator/index.ts";
import { Database } from "../services/db.ts";

const toMachineStatsRecord = (
  row: typeof providerMachineStats.$inferSelect,
): MachineStatsRecord => ({
  provider: row.provider,
  machineId: row.machineId,
  image: row.image,
  hostId: row.hostId,
  geolocation: row.geolocation,
  imageCached: row.imageCached,
  avgImagePullS: row.avgImagePullS,
  avgVoiceWarmupS: row.avgVoiceWarmupS,
  avgVideoWarmupS: row.avgVideoWarmupS,
  successCount: row.successCount,
  failureCount: row.failureCount,
  consecutiveFailures: row.consecutiveFailures,
  lastSuccessAt: row.lastSuccessAt,
  lastFailureAt: row.lastFailureAt,
  lastFailureReason: row.lastFailureReason,
  updatedAt: row.updatedAt,
});

const sanitizeSample = (value: number | null | undefined): number | null =>
  value != null && Number.isFinite(value) && value >= 0 ? value : null;

export const DrizzleMachineTelemetryStoreLayer = Layer.effect(
  MachineTelemetryStore,
  Effect.gen(function* () {
    const db = yield* Database;
    const keepWeight = 1 - TELEMETRY_EWMA_ALPHA;

    return MachineTelemetryStore.of({
      getSnapshot: (provider, image) =>
        Effect.all([
          db
            .select()
            .from(providerMachineStats)
            .where(
              and(
                eq(providerMachineStats.provider, provider),
                eq(providerMachineStats.image, image),
              ),
            ),
          db
            .select({
              hostId: providerMachineStats.hostId,
              successCount: providerMachineStats.successCount,
              failureCount: providerMachineStats.failureCount,
              consecutiveFailures: providerMachineStats.consecutiveFailures,
              lastFailureAt: providerMachineStats.lastFailureAt,
            })
            .from(providerMachineStats)
            .where(
              and(
                eq(providerMachineStats.provider, provider),
                isNotNull(providerMachineStats.hostId),
              ),
            ),
        ]).pipe(
          Effect.map(([imageRows, hostRows]) =>
            buildMachineTelemetrySnapshot(imageRows.map(toMachineStatsRecord), hostRows),
          ),
          Effect.mapError((cause) => new StoreError({ operation: "telemetry.getSnapshot", cause })),
        ),

      recordImagePullCompleted: (input: RecordImagePullInput) => {
        const now = input.at ?? new Date();
        const pullSample = sanitizeSample(input.imagePullS);
        return db
          .insert(providerMachineStats)
          .values({
            provider: input.provider,
            machineId: input.machineId,
            image: input.image,
            hostId: input.hostId ?? null,
            geolocation: input.geolocation ?? null,
            imageCached: true,
            avgImagePullS: pullSample,
            updatedAt: now,
          })
          .onConflictDoUpdate({
            target: [
              providerMachineStats.provider,
              providerMachineStats.machineId,
              providerMachineStats.image,
            ],
            set: {
              hostId: input.hostId
                ? sql`COALESCE(${input.hostId}, ${providerMachineStats.hostId})`
                : providerMachineStats.hostId,
              geolocation: input.geolocation
                ? sql`COALESCE(${input.geolocation}, ${providerMachineStats.geolocation})`
                : providerMachineStats.geolocation,
              imageCached: true,
              avgImagePullS:
                pullSample !== null
                  ? sql`CASE
                      WHEN ${providerMachineStats.imageCached} THEN ${providerMachineStats.avgImagePullS}
                      WHEN ${providerMachineStats.avgImagePullS} IS NULL THEN ${pullSample}
                      ELSE ${providerMachineStats.avgImagePullS} * ${keepWeight} + ${pullSample} * ${TELEMETRY_EWMA_ALPHA}
                    END`
                  : providerMachineStats.avgImagePullS,
              updatedAt: now,
            },
          })
          .pipe(
            Effect.asVoid,
            Effect.mapError(
              (cause) => new StoreError({ operation: "telemetry.recordImagePullCompleted", cause }),
            ),
          );
      },

      recordStartupReady: (input: RecordStartupReadyInput) => {
        const now = input.at ?? new Date();
        const pullSample = sanitizeSample(input.imagePullS);
        const warmupSample = sanitizeSample(input.warmupS);
        const voiceSample = input.enableVideo ? null : warmupSample;
        const videoSample = input.enableVideo ? warmupSample : null;
        return db
          .insert(providerMachineStats)
          .values({
            provider: input.provider,
            machineId: input.machineId,
            image: input.image,
            hostId: input.hostId ?? null,
            geolocation: input.geolocation ?? null,
            imageCached: true,
            avgImagePullS: pullSample,
            avgVoiceWarmupS: voiceSample,
            avgVideoWarmupS: videoSample,
            successCount: 1,
            failureCount: 0,
            consecutiveFailures: 0,
            lastSuccessAt: now,
            updatedAt: now,
          })
          .onConflictDoUpdate({
            target: [
              providerMachineStats.provider,
              providerMachineStats.machineId,
              providerMachineStats.image,
            ],
            set: {
              hostId: input.hostId
                ? sql`COALESCE(${input.hostId}, ${providerMachineStats.hostId})`
                : providerMachineStats.hostId,
              geolocation: input.geolocation
                ? sql`COALESCE(${input.geolocation}, ${providerMachineStats.geolocation})`
                : providerMachineStats.geolocation,
              imageCached: true,
              avgImagePullS:
                pullSample !== null
                  ? sql`CASE
                      WHEN ${providerMachineStats.imageCached} THEN ${providerMachineStats.avgImagePullS}
                      WHEN ${providerMachineStats.avgImagePullS} IS NULL THEN ${pullSample}
                      ELSE ${providerMachineStats.avgImagePullS} * ${keepWeight} + ${pullSample} * ${TELEMETRY_EWMA_ALPHA}
                    END`
                  : providerMachineStats.avgImagePullS,
              avgVoiceWarmupS:
                voiceSample !== null
                  ? sql`CASE
                      WHEN ${providerMachineStats.avgVoiceWarmupS} IS NULL THEN ${voiceSample}
                      ELSE ${providerMachineStats.avgVoiceWarmupS} * ${keepWeight} + ${voiceSample} * ${TELEMETRY_EWMA_ALPHA}
                    END`
                  : providerMachineStats.avgVoiceWarmupS,
              avgVideoWarmupS:
                videoSample !== null
                  ? sql`CASE
                      WHEN ${providerMachineStats.avgVideoWarmupS} IS NULL THEN ${videoSample}
                      ELSE ${providerMachineStats.avgVideoWarmupS} * ${keepWeight} + ${videoSample} * ${TELEMETRY_EWMA_ALPHA}
                    END`
                  : providerMachineStats.avgVideoWarmupS,
              successCount: sql`${providerMachineStats.successCount} + 1`,
              consecutiveFailures: 0,
              lastSuccessAt: now,
              updatedAt: now,
            },
          })
          .pipe(
            Effect.asVoid,
            Effect.mapError(
              (cause) => new StoreError({ operation: "telemetry.recordStartupReady", cause }),
            ),
          );
      },

      recordStartupFailure: (input: RecordStartupFailureInput) => {
        const now = input.at ?? new Date();
        return db
          .insert(providerMachineStats)
          .values({
            provider: input.provider,
            machineId: input.machineId,
            image: input.image,
            hostId: input.hostId ?? null,
            geolocation: input.geolocation ?? null,
            imageCached: false,
            successCount: 0,
            failureCount: 1,
            consecutiveFailures: 1,
            lastFailureAt: now,
            lastFailureReason: input.reason,
            updatedAt: now,
          })
          .onConflictDoUpdate({
            target: [
              providerMachineStats.provider,
              providerMachineStats.machineId,
              providerMachineStats.image,
            ],
            set: {
              hostId: input.hostId
                ? sql`COALESCE(${input.hostId}, ${providerMachineStats.hostId})`
                : providerMachineStats.hostId,
              geolocation: input.geolocation
                ? sql`COALESCE(${input.geolocation}, ${providerMachineStats.geolocation})`
                : providerMachineStats.geolocation,
              imageCached: input.beforeRunning ? false : providerMachineStats.imageCached,
              failureCount: sql`${providerMachineStats.failureCount} + 1`,
              consecutiveFailures: sql`${providerMachineStats.consecutiveFailures} + 1`,
              lastFailureAt: now,
              lastFailureReason: input.reason,
              updatedAt: now,
            },
          })
          .pipe(
            Effect.asVoid,
            Effect.mapError(
              (cause) => new StoreError({ operation: "telemetry.recordStartupFailure", cause }),
            ),
          );
      },
    });
  }),
);
