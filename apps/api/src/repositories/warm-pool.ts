import { and, desc, eq, gt, sql } from "drizzle-orm";
import { Effect, Layer } from "effect";

import { warmPoolInstance } from "../db/schema.ts";
import {
  StoreError,
  WarmPoolStore,
  type AddWarmPoolInput,
  type ClaimWarmPoolInput,
  type WarmPoolRecord,
} from "../orchestrator/index.ts";
import { Database } from "../services/db.ts";

const toWarmPoolRecord = (row: typeof warmPoolInstance.$inferSelect): WarmPoolRecord => ({
  id: row.id,
  provider: row.provider,
  providerInstanceId: row.providerInstanceId,
  providerMachineId: row.providerMachineId,
  providerHostId: row.providerHostId,
  gpuType: row.gpuType,
  image: row.image,
  profileKey: row.profileKey,
  webhookSecret: row.webhookSecret,
  hourlyRateUsd: row.hourlyRateUsd,
  status: row.status,
  stoppedAt: row.stoppedAt,
  expiresAt: row.expiresAt,
  createdAt: row.createdAt,
  updatedAt: row.updatedAt,
});

export const DrizzleWarmPoolStoreLayer = Layer.effect(
  WarmPoolStore,
  Effect.gen(function* () {
    const db = yield* Database;

    return WarmPoolStore.of({
      add: (input: AddWarmPoolInput) =>
        db
          .insert(warmPoolInstance)
          .values({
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
          })
          .onConflictDoUpdate({
            target: warmPoolInstance.id,
            set: {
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
              updatedAt: new Date(),
            },
          })
          .returning()
          .pipe(
            Effect.map((rows) => toWarmPoolRecord(rows[0]!)),
            Effect.mapError((cause) => new StoreError({ operation: "warmPool.add", cause })),
          ),

      claim: (input: ClaimWarmPoolInput) => {
        const now = new Date(input.nowMs);
        const candidateSubquery = db
          .select({ id: warmPoolInstance.id })
          .from(warmPoolInstance)
          .where(
            and(
              eq(warmPoolInstance.provider, input.provider),
              eq(warmPoolInstance.profileKey, input.profileKey),
              eq(warmPoolInstance.status, "standby"),
              gt(warmPoolInstance.expiresAt, now),
            ),
          )
          .orderBy(desc(warmPoolInstance.stoppedAt))
          .limit(1)
          .for("update", { skipLocked: true });

        return db
          .update(warmPoolInstance)
          .set({ status: "claiming", updatedAt: now })
          .where(eq(warmPoolInstance.id, sql`(${candidateSubquery})`))
          .returning()
          .pipe(
            Effect.map((rows) => (rows[0] ? toWarmPoolRecord(rows[0]) : null)),
            Effect.mapError((cause) => new StoreError({ operation: "warmPool.claim", cause })),
          );
      },

      remove: (id: string) =>
        db
          .delete(warmPoolInstance)
          .where(eq(warmPoolInstance.id, id))
          .pipe(
            Effect.asVoid,
            Effect.mapError((cause) => new StoreError({ operation: "warmPool.remove", cause })),
          ),

      countStandby: db
        .select({ count: sql<number>`count(*)::int` })
        .from(warmPoolInstance)
        .where(eq(warmPoolInstance.status, "standby"))
        .pipe(
          Effect.map((rows) => rows[0]?.count ?? 0),
          Effect.mapError((cause) => new StoreError({ operation: "warmPool.countStandby", cause })),
        ),

      listAll: db
        .select()
        .from(warmPoolInstance)
        .orderBy(desc(warmPoolInstance.stoppedAt))
        .pipe(
          Effect.map((rows) => rows.map(toWarmPoolRecord)),
          Effect.mapError((cause) => new StoreError({ operation: "warmPool.listAll", cause })),
        ),
    });
  }),
);
