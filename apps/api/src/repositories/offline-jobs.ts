import type {
  OfflineJobMode,
  OfflineJobStage,
  OfflineJobStatus,
  VideoOrientation,
} from "@metamorph/shared";
import { and, desc, eq, sql } from "drizzle-orm";
import { Clock, Context, Effect, Layer, Ref } from "effect";

import { offlineJob } from "../db/schema.ts";
import { Database } from "../services/db.ts";
import {
  RepositoryError,
  firstOrNull,
  getForUserInMemory,
  listByUserInMemory,
  toRepoError,
} from "./shared.ts";

export interface OfflineJobRecord {
  readonly id: string;
  readonly userId: string;
  readonly personaId: string | null;
  readonly personaName: string | null;
  readonly mode: OfflineJobMode;
  readonly status: OfflineJobStatus;
  readonly stage: OfflineJobStage;
  readonly prompt: string | null;
  readonly refImageAssetId: string | null;
  readonly refAudioAssetId: string | null;
  readonly sourceStorageKey: string;
  readonly sourceFilename: string;
  readonly sourceMimeType: string;
  readonly sourceByteSize: number | null;
  readonly outputStorageKey: string | null;
  readonly outputByteSize: number | null;
  readonly orientation: VideoOrientation | null;
  readonly durationS: number | null;
  readonly progressPct: number;
  readonly completedChunks: number;
  readonly totalChunks: number;
  readonly errorMessage: string | null;
  readonly workerId: string | null;
  readonly heartbeatAt: Date | null;
  readonly startedAt: Date | null;
  readonly completedAt: Date | null;
  readonly createdAt: Date;
  readonly updatedAt: Date;
}

interface CreateOfflineJobInput {
  readonly id: string;
  readonly userId: string;
  readonly personaId: string | null;
  readonly personaName: string | null;
  readonly mode: OfflineJobMode;
  readonly prompt: string | null;
  readonly refImageAssetId: string | null;
  readonly refAudioAssetId: string | null;
  readonly sourceStorageKey: string;
  readonly sourceFilename: string;
  readonly sourceMimeType: string;
  readonly sourceByteSize: number | null;
}

interface OfflineJobProgressPatch {
  readonly stage: OfflineJobStage;
  readonly progressPct: number;
  readonly completedChunks?: number | undefined;
  readonly totalChunks?: number | undefined;
  readonly orientation?: VideoOrientation | null | undefined;
  readonly durationS?: number | null | undefined;
}

interface OfflineJobCompletePatch {
  readonly outputStorageKey: string;
  readonly outputByteSize: number | null;
  readonly orientation?: VideoOrientation | null | undefined;
  readonly durationS?: number | null | undefined;
}

interface OfflineQueueSummary {
  readonly queuedCount: number;
  readonly processingCount: number;
  readonly latestCompletedAt: Date | null;
}

interface OfflineJobRepositoryShape {
  readonly create: (
    input: CreateOfflineJobInput,
  ) => Effect.Effect<OfflineJobRecord, RepositoryError>;
  readonly getById: (id: string) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly getByIdForUser: (
    id: string,
    userId: string,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly listByUser: (
    userId: string,
  ) => Effect.Effect<ReadonlyArray<OfflineJobRecord>, RepositoryError>;
  readonly markQueuedForUser: (
    id: string,
    userId: string,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly claimNextQueued: (
    workerId: string,
    staleAfterMs?: number,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly updateProgress: (
    id: string,
    workerId: string,
    patch: OfflineJobProgressPatch,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly complete: (
    id: string,
    workerId: string,
    patch: OfflineJobCompletePatch,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly fail: (
    id: string,
    workerId: string,
    errorMessage: string,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly deleteForUser: (
    id: string,
    userId: string,
  ) => Effect.Effect<OfflineJobRecord | null, RepositoryError>;
  readonly getQueueSummary: (
    staleAfterMs?: number,
  ) => Effect.Effect<OfflineQueueSummary, RepositoryError>;
}

const DEFAULT_STALE_HEARTBEAT_MS = 15 * 60 * 1000;

const clampPct = (v: number): number => Math.max(0, Math.min(100, Math.round(v)));

export class OfflineJobRepository extends Context.Service<
  OfflineJobRepository,
  OfflineJobRepositoryShape
>()("@metamorph/api/services/OfflineJobRepository") {
  static readonly layerMemory = Layer.effect(
    OfflineJobRepository,
    Effect.gen(function* () {
      const ref = yield* Ref.make(new Map<string, OfflineJobRecord>());

      return OfflineJobRepository.of({
        create: (input) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            const record: OfflineJobRecord = {
              ...input,
              status: "uploading",
              stage: "uploading",
              outputStorageKey: null,
              outputByteSize: null,
              orientation: null,
              durationS: null,
              progressPct: 0,
              completedChunks: 0,
              totalChunks: 0,
              errorMessage: null,
              workerId: null,
              heartbeatAt: null,
              startedAt: null,
              completedAt: null,
              createdAt: now,
              updatedAt: now,
            };
            yield* Ref.update(ref, (m) => new Map(m).set(record.id, record));
            return record;
          }),

        getById: (id) => Ref.get(ref).pipe(Effect.map((m) => m.get(id) ?? null)),

        getByIdForUser: (id, userId) => getForUserInMemory(ref, id, userId),

        listByUser: (userId) => listByUserInMemory(ref, userId),

        markQueuedForUser: (id, userId) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing || existing.userId !== userId) return [null, m] as const;
              if (existing.status !== "uploading") return [existing, m] as const;
              const updated: OfflineJobRecord = {
                ...existing,
                status: "queued",
                stage: "queued",
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        claimNextQueued: (workerId, staleAfterMs = DEFAULT_STALE_HEARTBEAT_MS) =>
          Effect.gen(function* () {
            const nowMs = yield* Clock.currentTimeMillis;
            const now = new Date(nowMs);
            const staleCutoff = nowMs - staleAfterMs;
            return yield* Ref.modify(ref, (m) => {
              const candidates = [...m.values()]
                .filter(
                  (r) =>
                    r.status === "queued" ||
                    (r.status === "processing" &&
                      (r.heartbeatAt === null || r.heartbeatAt.getTime() < staleCutoff)),
                )
                .sort((a, b) => a.createdAt.getTime() - b.createdAt.getTime());
              const chosen = candidates[0];
              if (!chosen) return [null, m] as const;
              const updated: OfflineJobRecord = {
                ...chosen,
                status: "processing",
                stage: "downloading",
                workerId,
                heartbeatAt: now,
                startedAt: chosen.startedAt ?? now,
                errorMessage: null,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(chosen.id, updated);
              return [updated, next] as const;
            });
          }),

        updateProgress: (id, workerId, patch) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing || existing.status !== "processing" || existing.workerId !== workerId) {
                return [null, m] as const;
              }
              const updated: OfflineJobRecord = {
                ...existing,
                stage: patch.stage,
                progressPct: clampPct(patch.progressPct),
                completedChunks: patch.completedChunks ?? existing.completedChunks,
                totalChunks: patch.totalChunks ?? existing.totalChunks,
                orientation:
                  patch.orientation !== undefined ? patch.orientation : existing.orientation,
                durationS: patch.durationS !== undefined ? patch.durationS : existing.durationS,
                heartbeatAt: now,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        complete: (id, workerId, patch) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing || existing.status !== "processing" || existing.workerId !== workerId) {
                return [null, m] as const;
              }
              const updated: OfflineJobRecord = {
                ...existing,
                status: "completed",
                stage: "completed",
                outputStorageKey: patch.outputStorageKey,
                outputByteSize: patch.outputByteSize,
                orientation:
                  patch.orientation !== undefined ? patch.orientation : existing.orientation,
                durationS: patch.durationS !== undefined ? patch.durationS : existing.durationS,
                progressPct: 100,
                completedChunks:
                  existing.totalChunks > 0 ? existing.totalChunks : existing.completedChunks,
                heartbeatAt: now,
                completedAt: now,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        fail: (id, workerId, errorMessage) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* Ref.modify(ref, (m) => {
              const existing = m.get(id);
              if (!existing || existing.status !== "processing" || existing.workerId !== workerId) {
                return [null, m] as const;
              }
              const updated: OfflineJobRecord = {
                ...existing,
                status: "failed",
                stage: "failed",
                errorMessage: errorMessage.slice(0, 2000),
                heartbeatAt: now,
                completedAt: now,
                updatedAt: now,
              };
              const next = new Map(m);
              next.set(id, updated);
              return [updated, next] as const;
            });
          }),

        deleteForUser: (id, userId) =>
          Ref.modify(ref, (m) => {
            const existing = m.get(id);
            if (!existing || existing.userId !== userId) return [null, m] as const;
            const next = new Map(m);
            next.delete(id);
            return [existing, next] as const;
          }),

        getQueueSummary: (staleAfterMs = DEFAULT_STALE_HEARTBEAT_MS) =>
          Effect.gen(function* () {
            const nowMs = yield* Clock.currentTimeMillis;
            const staleCutoff = nowMs - staleAfterMs;
            const records = Array.from((yield* Ref.get(ref)).values());
            let queuedCount = 0;
            let processingCount = 0;
            let latestCompletedAt: Date | null = null;
            for (const row of records) {
              if (row.status === "queued") {
                queuedCount += 1;
              } else if (row.status === "processing") {
                const hb = (row.heartbeatAt ?? row.startedAt ?? row.createdAt).getTime();
                if (hb < staleCutoff) {
                  queuedCount += 1;
                } else {
                  processingCount += 1;
                }
              } else if (
                (row.status === "completed" || row.status === "failed") &&
                row.completedAt &&
                (!latestCompletedAt || row.completedAt.getTime() > latestCompletedAt.getTime())
              ) {
                latestCompletedAt = row.completedAt;
              }
            }
            return { queuedCount, processingCount, latestCompletedAt };
          }),
      });
    }),
  );

  static readonly layer = Layer.effect(
    OfflineJobRepository,
    Effect.gen(function* () {
      const db = yield* Database;

      return OfflineJobRepository.of({
        create: (input) =>
          db
            .insert(offlineJob)
            .values({
              id: input.id,
              userId: input.userId,
              personaId: input.personaId,
              personaName: input.personaName,
              mode: input.mode,
              status: "uploading",
              stage: "uploading",
              prompt: input.prompt,
              refImageAssetId: input.refImageAssetId,
              refAudioAssetId: input.refAudioAssetId,
              sourceStorageKey: input.sourceStorageKey,
              sourceFilename: input.sourceFilename,
              sourceMimeType: input.sourceMimeType,
              sourceByteSize: input.sourceByteSize,
            })
            .returning()
            .pipe(
              Effect.map((rows) => rows[0]!),
              Effect.mapError((cause) => new RepositoryError({ message: cause.message, cause })),
            ),

        getById: (id) =>
          firstOrNull(db.select().from(offlineJob).where(eq(offlineJob.id, id)).limit(1)),

        getByIdForUser: (id, userId) =>
          firstOrNull(
            db
              .select()
              .from(offlineJob)
              .where(and(eq(offlineJob.id, id), eq(offlineJob.userId, userId)))
              .limit(1),
          ),

        listByUser: (userId) =>
          db
            .select()
            .from(offlineJob)
            .where(eq(offlineJob.userId, userId))
            .orderBy(desc(offlineJob.createdAt))
            .pipe(Effect.mapError(toRepoError)),

        markQueuedForUser: (id, userId) =>
          Effect.gen(function* () {
            const existing = yield* firstOrNull(
              db
                .select()
                .from(offlineJob)
                .where(and(eq(offlineJob.id, id), eq(offlineJob.userId, userId)))
                .limit(1),
            );
            if (!existing) return null;
            if (existing.status !== "uploading") return existing;
            return yield* firstOrNull(
              db
                .update(offlineJob)
                .set({ status: "queued", stage: "queued" })
                .where(
                  and(
                    eq(offlineJob.id, id),
                    eq(offlineJob.userId, userId),
                    eq(offlineJob.status, "uploading"),
                  ),
                )
                .returning(),
            );
          }),

        claimNextQueued: (workerId, staleAfterMs = DEFAULT_STALE_HEARTBEAT_MS) =>
          Effect.gen(function* () {
            const nowMs = yield* Clock.currentTimeMillis;
            const now = new Date(nowMs);
            const staleCutoff = new Date(nowMs - staleAfterMs);
            const claimed = yield* db
              .execute(sql`
                WITH next_job AS (
                  SELECT id
                  FROM offline_job
                  WHERE status = 'queued'
                     OR (status = 'processing' AND (heartbeat_at IS NULL OR heartbeat_at < ${staleCutoff}))
                  ORDER BY created_at ASC
                  FOR UPDATE SKIP LOCKED
                  LIMIT 1
                )
                UPDATE offline_job AS j
                SET
                  status = 'processing',
                  stage = 'downloading',
                  worker_id = ${workerId},
                  heartbeat_at = ${now},
                  started_at = COALESCE(j.started_at, ${now}),
                  error_message = NULL,
                  updated_at = ${now}
                FROM next_job
                WHERE j.id = next_job.id
                RETURNING j.id
              `)
              .pipe(Effect.mapError(toRepoError));

            const claimedId = (claimed.rows[0] as { readonly id?: string } | undefined)?.id;
            if (!claimedId) return null;
            return yield* firstOrNull(
              db.select().from(offlineJob).where(eq(offlineJob.id, claimedId)).limit(1),
            );
          }),

        updateProgress: (id, workerId, patch) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineJob)
                .set({
                  stage: patch.stage,
                  progressPct: clampPct(patch.progressPct),
                  ...(patch.completedChunks !== undefined
                    ? { completedChunks: patch.completedChunks }
                    : {}),
                  ...(patch.totalChunks !== undefined ? { totalChunks: patch.totalChunks } : {}),
                  ...(patch.orientation !== undefined ? { orientation: patch.orientation } : {}),
                  ...(patch.durationS !== undefined ? { durationS: patch.durationS } : {}),
                  heartbeatAt: now,
                  updatedAt: now,
                })
                .where(
                  and(
                    eq(offlineJob.id, id),
                    eq(offlineJob.status, "processing"),
                    eq(offlineJob.workerId, workerId),
                  ),
                )
                .returning(),
            );
          }),

        complete: (id, workerId, patch) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineJob)
                .set({
                  status: "completed",
                  stage: "completed",
                  outputStorageKey: patch.outputStorageKey,
                  outputByteSize: patch.outputByteSize,
                  ...(patch.orientation !== undefined ? { orientation: patch.orientation } : {}),
                  ...(patch.durationS !== undefined ? { durationS: patch.durationS } : {}),
                  progressPct: 100,
                  heartbeatAt: now,
                  completedAt: now,
                  updatedAt: now,
                })
                .where(
                  and(
                    eq(offlineJob.id, id),
                    eq(offlineJob.status, "processing"),
                    eq(offlineJob.workerId, workerId),
                  ),
                )
                .returning(),
            );
          }),

        fail: (id, workerId, errorMessage) =>
          Effect.gen(function* () {
            const now = new Date(yield* Clock.currentTimeMillis);
            return yield* firstOrNull(
              db
                .update(offlineJob)
                .set({
                  status: "failed",
                  stage: "failed",
                  errorMessage: errorMessage.slice(0, 2000),
                  heartbeatAt: now,
                  completedAt: now,
                  updatedAt: now,
                })
                .where(
                  and(
                    eq(offlineJob.id, id),
                    eq(offlineJob.status, "processing"),
                    eq(offlineJob.workerId, workerId),
                  ),
                )
                .returning(),
            );
          }),

        deleteForUser: (id, userId) =>
          firstOrNull(
            db
              .delete(offlineJob)
              .where(and(eq(offlineJob.id, id), eq(offlineJob.userId, userId)))
              .returning(),
          ),

        getQueueSummary: (staleAfterMs = DEFAULT_STALE_HEARTBEAT_MS) =>
          Effect.gen(function* () {
            const nowMs = yield* Clock.currentTimeMillis;
            const staleCutoff = new Date(nowMs - staleAfterMs);
            const result = yield* db
              .execute<{
                queued_count: string | number;
                processing_count: string | number;
                latest_completed_at: Date | string | null;
              }>(sql`
                SELECT
                  COUNT(*) FILTER (
                    WHERE status = 'queued'
                       OR (status = 'processing' AND COALESCE(heartbeat_at, started_at, created_at) < ${staleCutoff})
                  )::int AS queued_count,
                  COUNT(*) FILTER (
                    WHERE status = 'processing'
                      AND COALESCE(heartbeat_at, started_at, created_at) >= ${staleCutoff}
                  )::int AS processing_count,
                  MAX(completed_at) FILTER (
                    WHERE status IN ('completed', 'failed')
                  ) AS latest_completed_at
                FROM offline_job
              `)
              .pipe(Effect.mapError(toRepoError));
            const row = result.rows[0];
            return {
              queuedCount: Number(row?.queued_count ?? 0),
              processingCount: Number(row?.processing_count ?? 0),
              latestCompletedAt: row?.latest_completed_at
                ? new Date(row.latest_completed_at)
                : null,
            };
          }),
      });
    }),
  );
}
