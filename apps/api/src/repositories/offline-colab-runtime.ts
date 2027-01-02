import { timingSafeEqual } from "node:crypto";

import type { OfflineColabRuntimeStatus } from "@metamorph/shared";
import { desc, eq, ne } from "drizzle-orm";
import { Clock, Context, Effect, Layer, Ref } from "effect";

import { offlineColabRuntime } from "../db/app-schema.ts";
import { Database } from "../services/db.ts";
import { firstOrNull, toRepoError, type RepositoryError } from "./shared.ts";

export interface OfflineColabRuntimeRecord {
  readonly id: string;
  readonly endpoint: string;
  readonly notebookHash: string;
  readonly proxyUrl: string;
  readonly kernelId: string | null;
  readonly workerSecret: string;
  readonly accelerator: string;
  readonly status: OfflineColabRuntimeStatus;
  readonly lastError: string | null;
  readonly lastActivityAt: Date;
  readonly startedAt: Date;
  readonly stoppedAt: Date | null;
  readonly updatedAt: Date;
}

interface CreateOfflineColabRuntimeInput {
  readonly id: string;
  readonly endpoint: string;
  readonly notebookHash: string;
  readonly proxyUrl: string;
  readonly kernelId?: string | null | undefined;
  readonly workerSecret: string;
  readonly accelerator: string;
}

interface OfflineColabRuntimeRepositoryShape {
  readonly create: (
    input: CreateOfflineColabRuntimeInput,
  ) => Effect.Effect<OfflineColabRuntimeRecord, RepositoryError>;
  readonly getActive: () => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly getLatest: () => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly listActive: () => Effect.Effect<
    ReadonlyArray<OfflineColabRuntimeRecord>,
    RepositoryError
  >;
  readonly findByWorkerSecret: (
    secret: string,
  ) => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly setKernelId: (
    id: string,
    kernelId: string,
  ) => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly markRunningAndTouch: (
    id: string,
  ) => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly touchActivity: (
    id: string,
  ) => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly markStopping: (
    id: string,
    errorMessage?: string | null,
  ) => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
  readonly markStopped: (
    id: string,
    errorMessage?: string | null,
  ) => Effect.Effect<OfflineColabRuntimeRecord | null, RepositoryError>;
}

const secretEquals = (a: string, b: string): boolean => {
  const bufA = Buffer.from(a, "utf8");
  const bufB = Buffer.from(b, "utf8");
  if (bufA.length !== bufB.length) return false;
  return timingSafeEqual(bufA, bufB);
};

export class OfflineColabRuntimeRepository extends Context.Service<
  OfflineColabRuntimeRepository,
  OfflineColabRuntimeRepositoryShape
>()("@metamorph/api/services/OfflineColabRuntimeRepository") {
  static readonly layerMemory = Layer.effect(
    OfflineColabRuntimeRepository,
    Effect.gen(function* () {
      const ref = yield* Ref.make(new Map<string, OfflineColabRuntimeRecord>());

      const sortedDesc = (rows: ReadonlyArray<OfflineColabRuntimeRecord>) =>
        [...rows].sort((a, b) => b.startedAt.getTime() - a.startedAt.getTime());

      return OfflineColabRuntimeRepository.of({
        create: (input) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            const record: OfflineColabRuntimeRecord = {
              id: input.id,
              endpoint: input.endpoint,
              notebookHash: input.notebookHash,
              proxyUrl: input.proxyUrl,
              kernelId: input.kernelId ?? null,
              workerSecret: input.workerSecret,
              accelerator: input.accelerator,
              status: "starting",
              lastError: null,
              lastActivityAt: now,
              startedAt: now,
              stoppedAt: null,
              updatedAt: now,
            };
            yield* Ref.update(ref, (m) => {
              const next = new Map(m);
              next.set(record.id, record);
              return next;
            });
            return record;
          }),

        getActive: () =>
          Ref.get(ref).pipe(
            Effect.map(
              (m) =>
                sortedDesc(Array.from(m.values()).filter((r) => r.status !== "stopped"))[0] ?? null,
            ),
          ),

        getLatest: () =>
          Ref.get(ref).pipe(Effect.map((m) => sortedDesc(Array.from(m.values()))[0] ?? null)),

        listActive: () =>
          Ref.get(ref).pipe(
            Effect.map((m) =>
              sortedDesc(Array.from(m.values()).filter((r) => r.status !== "stopped")),
            ),
          ),

        findByWorkerSecret: (secret) =>
          Ref.get(ref).pipe(
            Effect.map((m) => {
              for (const row of m.values()) {
                if (secretEquals(row.workerSecret, secret)) {
                  return row;
                }
              }
              return null;
            }),
          ),

        setKernelId: (id, kernelId) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing) return [null, m] as const;
              const updated: OfflineColabRuntimeRecord = {
                ...existing,
                kernelId,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        markRunningAndTouch: (id) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing || existing.status === "stopped" || existing.status === "stopping") {
                return [null, m] as const;
              }
              const updated: OfflineColabRuntimeRecord = {
                ...existing,
                status: "running",
                lastActivityAt: now,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        touchActivity: (id) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing) return [null, m] as const;
              const updated: OfflineColabRuntimeRecord = {
                ...existing,
                lastActivityAt: now,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        markStopping: (id, errorMessage) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing) return [null, m] as const;
              const updated: OfflineColabRuntimeRecord = {
                ...existing,
                status: "stopping",
                lastError: errorMessage !== undefined ? errorMessage : existing.lastError,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        markStopped: (id, errorMessage) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing) return [null, m] as const;
              const updated: OfflineColabRuntimeRecord = {
                ...existing,
                status: "stopped",
                lastError: errorMessage !== undefined ? errorMessage : existing.lastError,
                stoppedAt: now,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),
      });
    }),
  );

  static readonly layer = Layer.effect(
    OfflineColabRuntimeRepository,
    Effect.gen(function* () {
      const db = yield* Database;

      return OfflineColabRuntimeRepository.of({
        create: (input) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            const rows = yield* db
              .insert(offlineColabRuntime)
              .values({
                id: input.id,
                endpoint: input.endpoint,
                notebookHash: input.notebookHash,
                proxyUrl: input.proxyUrl,
                kernelId: input.kernelId ?? null,
                workerSecret: input.workerSecret,
                accelerator: input.accelerator,
                status: "starting",
                lastError: null,
                lastActivityAt: now,
                startedAt: now,
                stoppedAt: null,
                updatedAt: now,
              })
              .returning()
              .pipe(Effect.mapError(toRepoError));
            const created = rows[0];
            if (!created) {
              return yield* Effect.die(new Error("Insert offline_colab_runtime returned no rows"));
            }
            return created;
          }),

        getActive: () =>
          firstOrNull(
            db
              .select()
              .from(offlineColabRuntime)
              .where(ne(offlineColabRuntime.status, "stopped"))
              .orderBy(desc(offlineColabRuntime.startedAt))
              .limit(1),
          ),

        getLatest: () =>
          firstOrNull(
            db
              .select()
              .from(offlineColabRuntime)
              .orderBy(desc(offlineColabRuntime.startedAt))
              .limit(1),
          ),

        listActive: () =>
          db
            .select()
            .from(offlineColabRuntime)
            .where(ne(offlineColabRuntime.status, "stopped"))
            .orderBy(desc(offlineColabRuntime.startedAt))
            .pipe(Effect.mapError(toRepoError)),

        findByWorkerSecret: (secret) =>
          Effect.gen(function* () {
            const rows = yield* db
              .select()
              .from(offlineColabRuntime)
              .orderBy(desc(offlineColabRuntime.startedAt))
              .limit(20)
              .pipe(Effect.mapError(toRepoError));
            for (const row of rows) {
              if (secretEquals(row.workerSecret, secret)) {
                return row;
              }
            }
            return null;
          }),

        setKernelId: (id, kernelId) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineColabRuntime)
                .set({ kernelId, updatedAt: now })
                .where(eq(offlineColabRuntime.id, id))
                .returning(),
            );
          }),

        markRunningAndTouch: (id) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            const existing = yield* firstOrNull(
              db.select().from(offlineColabRuntime).where(eq(offlineColabRuntime.id, id)).limit(1),
            );
            if (!existing || existing.status === "stopped" || existing.status === "stopping") {
              return null;
            }
            return yield* firstOrNull(
              db
                .update(offlineColabRuntime)
                .set({ status: "running", lastActivityAt: now, updatedAt: now })
                .where(eq(offlineColabRuntime.id, id))
                .returning(),
            );
          }),

        touchActivity: (id) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineColabRuntime)
                .set({ lastActivityAt: now, updatedAt: now })
                .where(eq(offlineColabRuntime.id, id))
                .returning(),
            );
          }),

        markStopping: (id, errorMessage) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineColabRuntime)
                .set({
                  status: "stopping",
                  ...(errorMessage !== undefined ? { lastError: errorMessage } : {}),
                  updatedAt: now,
                })
                .where(eq(offlineColabRuntime.id, id))
                .returning(),
            );
          }),

        markStopped: (id, errorMessage) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineColabRuntime)
                .set({
                  status: "stopped",
                  ...(errorMessage !== undefined ? { lastError: errorMessage } : {}),
                  stoppedAt: now,
                  updatedAt: now,
                })
                .where(eq(offlineColabRuntime.id, id))
                .returning(),
            );
          }),
      });
    }),
  );
}
