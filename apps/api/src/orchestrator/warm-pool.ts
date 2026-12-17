import type { ProviderName } from "@metamorph/shared";
import { Context, Effect, Layer, Ref } from "effect";

import type { StoreError } from "./errors.ts";
import type { HardwareSpec } from "./sizing.ts";

export interface WarmPoolRecord {
  readonly id: string;
  readonly provider: ProviderName;
  readonly providerInstanceId: string;
  readonly providerMachineId: string | null;
  readonly providerHostId: string | null;
  readonly gpuType: string;
  readonly image: string;
  readonly profileKey: string;
  readonly webhookSecret: string;
  readonly hourlyRateUsd: number | null;
  readonly status: "standby" | "claiming";
  readonly stoppedAt: Date;
  readonly expiresAt: Date;
  readonly createdAt: Date;
  readonly updatedAt: Date;
}

export interface AddWarmPoolInput {
  readonly id: string;
  readonly provider: ProviderName;
  readonly providerInstanceId: string;
  readonly providerMachineId?: string | null | undefined;
  readonly providerHostId?: string | null | undefined;
  readonly gpuType: string;
  readonly image: string;
  readonly profileKey: string;
  readonly webhookSecret: string;
  readonly hourlyRateUsd: number | null;
  readonly stoppedAt: Date;
  readonly expiresAt: Date;
}

export interface ClaimWarmPoolInput {
  readonly provider: ProviderName;
  readonly profileKey: string;
  readonly nowMs: number;
}

export interface WarmPoolStoreShape {
  readonly add: (input: AddWarmPoolInput) => Effect.Effect<WarmPoolRecord, StoreError>;
  /** Atomically transitions the freshest matching standby slot to `claiming` and returns it. */
  readonly claim: (input: ClaimWarmPoolInput) => Effect.Effect<WarmPoolRecord | null, StoreError>;
  readonly remove: (id: string) => Effect.Effect<void, StoreError>;
  readonly countStandby: Effect.Effect<number, StoreError>;
  readonly listAll: Effect.Effect<ReadonlyArray<WarmPoolRecord>, StoreError>;
}

/**
 * Builds a deterministic container-compatibility key for warm pooling so stopped
 * instances are only reused by requests with matching image, GPU target, enabled
 * modalities, and video dimensions/FPS.
 */
export function computeWarmPoolProfileKey(hardware: HardwareSpec): string {
  const gpu = hardware.gpuName?.trim().toLowerCase() || "*";
  const mods = `v${hardware.enableVoice ? 1 : 0}V${hardware.enableVideo ? 1 : 0}`;
  const video = hardware.enableVideo
    ? `${hardware.videoWidth}x${hardware.videoHeight}->${hardware.videoOutputWidth}x${hardware.videoOutputHeight}@${hardware.videoFps}`
    : "novideo";
  return `${hardware.imageTarget}|${hardware.image}|${gpu}|${mods}|${video}`;
}

export class WarmPoolStore extends Context.Service<WarmPoolStore, WarmPoolStoreShape>()(
  "@metamorph/api/orchestrator/WarmPoolStore",
) {
  static readonly layerMemory = Layer.effect(
    WarmPoolStore,
    Effect.gen(function* () {
      const ref = yield* Ref.make(new Map<string, WarmPoolRecord>());

      const add: WarmPoolStoreShape["add"] = (input) =>
        Ref.modify(ref, (map) => {
          const now = new Date();
          const record: WarmPoolRecord = {
            id: input.id,
            provider: input.provider,
            providerInstanceId: input.providerInstanceId,
            providerMachineId: input.providerMachineId ?? null,
            providerHostId: input.providerHostId ?? null,
            gpuType: input.gpuType,
            image: input.image,
            profileKey: input.profileKey,
            webhookSecret: input.webhookSecret,
            hourlyRateUsd: input.hourlyRateUsd,
            status: "standby",
            stoppedAt: input.stoppedAt,
            expiresAt: input.expiresAt,
            createdAt: now,
            updatedAt: now,
          };
          const next = new Map(map);
          next.set(record.id, record);
          return [record, next] as const;
        });

      const claim: WarmPoolStoreShape["claim"] = (input) =>
        Ref.modify(ref, (map) => {
          let best: WarmPoolRecord | null = null;
          for (const item of map.values()) {
            if (
              item.status !== "standby" ||
              item.provider !== input.provider ||
              item.profileKey !== input.profileKey ||
              item.expiresAt.getTime() <= input.nowMs
            ) {
              continue;
            }
            if (best === null || item.stoppedAt.getTime() > best.stoppedAt.getTime()) {
              best = item;
            }
          }
          if (!best) return [null, map] as const;
          const claimed: WarmPoolRecord = {
            ...best,
            status: "claiming",
            updatedAt: new Date(input.nowMs),
          };
          const next = new Map(map);
          next.set(claimed.id, claimed);
          return [claimed, next] as const;
        });

      const remove: WarmPoolStoreShape["remove"] = (id) =>
        Ref.update(ref, (map) => {
          if (!map.has(id)) return map;
          const next = new Map(map);
          next.delete(id);
          return next;
        });

      const countStandby: WarmPoolStoreShape["countStandby"] = Ref.get(ref).pipe(
        Effect.map((map) => {
          let count = 0;
          for (const item of map.values()) {
            if (item.status === "standby") count += 1;
          }
          return count;
        }),
      );

      const listAll: WarmPoolStoreShape["listAll"] = Ref.get(ref).pipe(
        Effect.map((map) =>
          [...map.values()].sort((a, b) => b.stoppedAt.getTime() - a.stoppedAt.getTime()),
        ),
      );

      return WarmPoolStore.of({
        add,
        claim,
        remove,
        countStandby,
        listAll,
      });
    }),
  );
}
