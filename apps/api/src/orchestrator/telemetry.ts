import type { ProviderName } from "@metamorph/shared";
import { Context, Effect, Layer, Ref } from "effect";

import type { StoreError } from "./errors.ts";

export const TELEMETRY_EWMA_ALPHA = 0.4;
export const MAX_CACHED_MACHINES_SNAPSHOT = 32;

export interface MachineStatsRecord {
  readonly provider: ProviderName;
  readonly machineId: string;
  readonly image: string;
  readonly hostId: string | null;
  readonly geolocation: string | null;
  readonly imageCached: boolean;
  readonly avgImagePullS: number | null;
  readonly avgVoiceWarmupS: number | null;
  readonly avgVideoWarmupS: number | null;
  readonly successCount: number;
  readonly failureCount: number;
  readonly consecutiveFailures: number;
  readonly lastSuccessAt: Date | null;
  readonly lastFailureAt: Date | null;
  readonly lastFailureReason: string | null;
  readonly updatedAt: Date;
}

export interface HostReputationSummary {
  readonly hostId: string;
  readonly successCount: number;
  readonly failureCount: number;
  readonly consecutiveFailures: number;
  readonly lastFailureAt: Date | null;
}

export interface MachineTelemetrySnapshot {
  /** Machine-level telemetry for the requested `(provider, image)` keyed by `machineId`. */
  readonly byMachineId: ReadonlyMap<string, MachineStatsRecord>;
  /** Confirmed cached, healthy `machineId` values ordered by recency for targeted lookup. */
  readonly cachedMachineIds: ReadonlyArray<string>;
  /** Aggregated host-level reputation across all images on this provider keyed by `hostId`. */
  readonly byHostId: ReadonlyMap<string, HostReputationSummary>;
}

export interface RecordImagePullInput {
  readonly provider: ProviderName;
  readonly machineId: string;
  readonly image: string;
  readonly hostId?: string | null | undefined;
  readonly geolocation?: string | null | undefined;
  readonly imagePullS: number;
  readonly at?: Date | undefined;
}

export interface RecordStartupReadyInput {
  readonly provider: ProviderName;
  readonly machineId: string;
  readonly image: string;
  readonly hostId?: string | null | undefined;
  readonly geolocation?: string | null | undefined;
  readonly imagePullS?: number | null | undefined;
  readonly warmupS: number;
  /** Selects whether `warmupS` updates `avgVideoWarmupS` (true) or `avgVoiceWarmupS` (false). */
  readonly enableVideo: boolean;
  readonly at?: Date | undefined;
}

export interface RecordStartupFailureInput {
  readonly provider: ProviderName;
  readonly machineId: string;
  readonly image: string;
  readonly hostId?: string | null | undefined;
  readonly geolocation?: string | null | undefined;
  readonly reason: string;
  /** True when the failure occurred before container `running` (evicts cached flag). */
  readonly beforeRunning: boolean;
  readonly at?: Date | undefined;
}

export interface MachineTelemetryStoreShape {
  readonly getSnapshot: (
    provider: ProviderName,
    image: string,
  ) => Effect.Effect<MachineTelemetrySnapshot, StoreError>;
  readonly recordImagePullCompleted: (
    input: RecordImagePullInput,
  ) => Effect.Effect<void, StoreError>;
  readonly recordStartupReady: (input: RecordStartupReadyInput) => Effect.Effect<void, StoreError>;
  readonly recordStartupFailure: (
    input: RecordStartupFailureInput,
  ) => Effect.Effect<void, StoreError>;
}

export const EMPTY_MACHINE_TELEMETRY_SNAPSHOT: MachineTelemetrySnapshot = {
  byMachineId: new Map(),
  cachedMachineIds: [],
  byHostId: new Map(),
};

export const computeTelemetryEwma = (
  previous: number | null,
  sample: number | null | undefined,
): number | null => {
  if (sample == null || !Number.isFinite(sample) || sample < 0) return previous;
  if (previous == null || !Number.isFinite(previous)) return sample;
  return previous * (1 - TELEMETRY_EWMA_ALPHA) + sample * TELEMETRY_EWMA_ALPHA;
};

export const buildMachineTelemetrySnapshot = (
  imageRows: ReadonlyArray<MachineStatsRecord>,
  hostRows: ReadonlyArray<
    Pick<
      MachineStatsRecord,
      "hostId" | "successCount" | "failureCount" | "consecutiveFailures" | "lastFailureAt"
    >
  >,
): MachineTelemetrySnapshot => {
  const byMachineId = new Map<string, MachineStatsRecord>();
  for (const row of imageRows) {
    byMachineId.set(row.machineId, row);
  }

  const cachedMachineIds = imageRows
    .filter((row) => row.imageCached && row.consecutiveFailures === 0)
    .sort((a, b) => {
      const aTs = (a.lastSuccessAt ?? a.updatedAt).getTime();
      const bTs = (b.lastSuccessAt ?? b.updatedAt).getTime();
      return bTs - aTs;
    })
    .slice(0, MAX_CACHED_MACHINES_SNAPSHOT)
    .map((row) => row.machineId);

  const byHostId = new Map<string, HostReputationSummary>();
  for (const row of hostRows) {
    if (!row.hostId) continue;
    const prev = byHostId.get(row.hostId);
    if (!prev) {
      byHostId.set(row.hostId, {
        hostId: row.hostId,
        successCount: row.successCount,
        failureCount: row.failureCount,
        consecutiveFailures: row.consecutiveFailures,
        lastFailureAt: row.lastFailureAt,
      });
    } else {
      const latestFailure =
        prev.lastFailureAt && row.lastFailureAt
          ? prev.lastFailureAt.getTime() >= row.lastFailureAt.getTime()
            ? prev.lastFailureAt
            : row.lastFailureAt
          : (prev.lastFailureAt ?? row.lastFailureAt);
      byHostId.set(row.hostId, {
        hostId: row.hostId,
        successCount: prev.successCount + row.successCount,
        failureCount: prev.failureCount + row.failureCount,
        consecutiveFailures: Math.max(prev.consecutiveFailures, row.consecutiveFailures),
        lastFailureAt: latestFailure,
      });
    }
  }

  return { byMachineId, cachedMachineIds, byHostId };
};

const makeStatsKey = (provider: ProviderName, machineId: string, image: string): string =>
  `${provider}:${machineId}:${image}`;

export const noopMachineTelemetryStore: MachineTelemetryStoreShape = {
  getSnapshot: () => Effect.succeed(EMPTY_MACHINE_TELEMETRY_SNAPSHOT),
  recordImagePullCompleted: () => Effect.void,
  recordStartupReady: () => Effect.void,
  recordStartupFailure: () => Effect.void,
};

export class MachineTelemetryStore extends Context.Service<
  MachineTelemetryStore,
  MachineTelemetryStoreShape
>()("@metamorph/api/orchestrator/MachineTelemetryStore") {
  static readonly layerNoop = Layer.succeed(
    MachineTelemetryStore,
    MachineTelemetryStore.of(noopMachineTelemetryStore),
  );

  static readonly layerMemory = Layer.effect(
    MachineTelemetryStore,
    Effect.gen(function* () {
      const ref = yield* Ref.make(new Map<string, MachineStatsRecord>());

      const getSnapshot: MachineTelemetryStoreShape["getSnapshot"] = (provider, image) =>
        Ref.get(ref).pipe(
          Effect.map((map) => {
            const imageRows: Array<MachineStatsRecord> = [];
            const hostRows: Array<MachineStatsRecord> = [];
            for (const row of map.values()) {
              if (row.provider !== provider) continue;
              if (row.hostId) hostRows.push(row);
              if (row.image === image) imageRows.push(row);
            }
            return buildMachineTelemetrySnapshot(imageRows, hostRows);
          }),
        );

      const recordImagePullCompleted: MachineTelemetryStoreShape["recordImagePullCompleted"] = (
        input,
      ) =>
        Ref.update(ref, (map) => {
          const key = makeStatsKey(input.provider, input.machineId, input.image);
          const now = input.at ?? new Date();
          const prev = map.get(key);
          const next = new Map(map);
          next.set(key, {
            provider: input.provider,
            machineId: input.machineId,
            image: input.image,
            hostId: input.hostId ?? prev?.hostId ?? null,
            geolocation: input.geolocation ?? prev?.geolocation ?? null,
            imageCached: true,
            // Only update cold-pull EWMA when image wasn't already known cached
            avgImagePullS: prev?.imageCached
              ? prev.avgImagePullS
              : computeTelemetryEwma(prev?.avgImagePullS ?? null, input.imagePullS),
            avgVoiceWarmupS: prev?.avgVoiceWarmupS ?? null,
            avgVideoWarmupS: prev?.avgVideoWarmupS ?? null,
            successCount: prev?.successCount ?? 0,
            failureCount: prev?.failureCount ?? 0,
            consecutiveFailures: prev?.consecutiveFailures ?? 0,
            lastSuccessAt: prev?.lastSuccessAt ?? null,
            lastFailureAt: prev?.lastFailureAt ?? null,
            lastFailureReason: prev?.lastFailureReason ?? null,
            updatedAt: now,
          });
          return next;
        });

      const recordStartupReady: MachineTelemetryStoreShape["recordStartupReady"] = (input) =>
        Ref.update(ref, (map) => {
          const key = makeStatsKey(input.provider, input.machineId, input.image);
          const now = input.at ?? new Date();
          const prev = map.get(key);
          const next = new Map(map);
          next.set(key, {
            provider: input.provider,
            machineId: input.machineId,
            image: input.image,
            hostId: input.hostId ?? prev?.hostId ?? null,
            geolocation: input.geolocation ?? prev?.geolocation ?? null,
            imageCached: true,
            avgImagePullS:
              input.imagePullS != null && !prev?.imageCached
                ? computeTelemetryEwma(prev?.avgImagePullS ?? null, input.imagePullS)
                : (prev?.avgImagePullS ?? null),
            avgVoiceWarmupS: input.enableVideo
              ? (prev?.avgVoiceWarmupS ?? null)
              : computeTelemetryEwma(prev?.avgVoiceWarmupS ?? null, input.warmupS),
            avgVideoWarmupS: input.enableVideo
              ? computeTelemetryEwma(prev?.avgVideoWarmupS ?? null, input.warmupS)
              : (prev?.avgVideoWarmupS ?? null),
            successCount: (prev?.successCount ?? 0) + 1,
            failureCount: prev?.failureCount ?? 0,
            consecutiveFailures: 0,
            lastSuccessAt: now,
            lastFailureAt: prev?.lastFailureAt ?? null,
            lastFailureReason: prev?.lastFailureReason ?? null,
            updatedAt: now,
          });
          return next;
        });

      const recordStartupFailure: MachineTelemetryStoreShape["recordStartupFailure"] = (input) =>
        Ref.update(ref, (map) => {
          const key = makeStatsKey(input.provider, input.machineId, input.image);
          const now = input.at ?? new Date();
          const prev = map.get(key);
          const next = new Map(map);
          next.set(key, {
            provider: input.provider,
            machineId: input.machineId,
            image: input.image,
            hostId: input.hostId ?? prev?.hostId ?? null,
            geolocation: input.geolocation ?? prev?.geolocation ?? null,
            imageCached: input.beforeRunning ? false : (prev?.imageCached ?? false),
            avgImagePullS: prev?.avgImagePullS ?? null,
            avgVoiceWarmupS: prev?.avgVoiceWarmupS ?? null,
            avgVideoWarmupS: prev?.avgVideoWarmupS ?? null,
            successCount: prev?.successCount ?? 0,
            failureCount: (prev?.failureCount ?? 0) + 1,
            consecutiveFailures: (prev?.consecutiveFailures ?? 0) + 1,
            lastSuccessAt: prev?.lastSuccessAt ?? null,
            lastFailureAt: now,
            lastFailureReason: input.reason,
            updatedAt: now,
          });
          return next;
        });

      return MachineTelemetryStore.of({
        getSnapshot,
        recordImagePullCompleted,
        recordStartupReady,
        recordStartupFailure,
      });
    }),
  );
}
