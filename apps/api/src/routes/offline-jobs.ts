import { timingSafeEqual } from "node:crypto";

import { OfflineJobStage, VideoOrientation } from "@metamorph/shared";
import { Effect, Option, Schema } from "effect";
import { SecureRandom } from "effect/crypto";
import { HttpRouter, HttpServerRequest, HttpServerResponse } from "effect/http";
import { HttpApiBuilder } from "effect/http-api";

import {
  Api,
  BadRequest,
  NotFound,
  UnprocessableEntity,
  type OfflineJobResponse,
} from "../api/index.ts";
import { CurrentSession } from "../middleware/auth.ts";
import { OfflineColabManager } from "../offline/index.ts";
import {
  AssetRepository,
  OfflineColabRuntimeRepository,
  OfflineJobRepository,
  PersonaRepository,
  type OfflineColabRuntimeRecord,
  type OfflineJobRecord,
} from "../repositories/index.ts";
import { ObjectStorage } from "../services/storage.ts";

const OFFLINE_TARGET_FPS = 24;
const SOURCE_UPLOAD_URL_TTL_S = 7200; // 2 hours for large uploads on mobile networks
const WORKER_SIGNED_URL_TTL_S = 21600; // 6 hours for long Colab T4 disk-offload jobs

const ALLOWED_VIDEO_MIME_PREFIX = "video/";

const MIME_TO_EXT: Readonly<Record<string, string>> = {
  "video/mp4": "mp4",
  "video/quicktime": "mov",
  "video/webm": "webm",
  "video/x-matroska": "mkv",
  "video/mpeg": "mpeg",
  "video/3gpp": "3gp",
  "video/x-msvideo": "avi",
};

const normalizeVideoMime = (raw: string): string => (raw.split(";")[0] ?? "").trim().toLowerCase();

const extForVideo = (filename: string, mimeType: string): string => {
  const fromMime = MIME_TO_EXT[mimeType];
  if (fromMime) return fromMime;
  const match = /\.([a-z0-9]{2,5})$/i.exec(filename.trim());
  return match?.[1]?.toLowerCase() ?? "mp4";
};

const verifyWorkerSecret = (authHeader: string | undefined): boolean => {
  const expected = process.env["OFFLINE_WORKER_SECRET"]?.trim();
  if (!expected) return false;
  if (!authHeader || !authHeader.startsWith("Bearer ")) return false;
  const provided = authHeader.slice("Bearer ".length).trim();
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(expected, "utf8");
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
};

const formatOfflineJob = (
  record: OfflineJobRecord,
  urls: { readonly sourceUrl: string | null; readonly outputUrl: string | null },
): OfflineJobResponse => ({
  id: record.id,
  userId: record.userId,
  personaId: record.personaId,
  personaName: record.personaName,
  mode: record.mode,
  status: record.status,
  stage: record.stage,
  prompt: record.prompt,
  orientation: record.orientation,
  sourceFilename: record.sourceFilename,
  sourceMimeType: record.sourceMimeType,
  sourceByteSize: record.sourceByteSize,
  sourceUrl: urls.sourceUrl,
  outputUrl: urls.outputUrl,
  outputByteSize: record.outputByteSize,
  durationS: record.durationS,
  progressPct: record.progressPct,
  completedChunks: record.completedChunks,
  totalChunks: record.totalChunks,
  errorMessage: record.errorMessage,
  workerId: record.workerId,
  startedAt: record.startedAt ? record.startedAt.toISOString() : null,
  completedAt: record.completedAt ? record.completedAt.toISOString() : null,
  createdAt: record.createdAt.toISOString(),
  updatedAt: record.updatedAt.toISOString(),
});

const signJobUrls = (storage: ObjectStorage["Service"], record: OfflineJobRecord) =>
  Effect.gen(function* () {
    const sourceUrl =
      record.status === "uploading"
        ? null
        : yield* storage
            .getSignedObjectDownloadUrl({
              storageKey: record.sourceStorageKey,
              expiresInSeconds: 3600,
            })
            .pipe(Effect.orElseSucceed(() => null));

    const outputUrl =
      record.status === "completed" && record.outputStorageKey
        ? yield* storage
            .getSignedObjectDownloadUrl({
              storageKey: record.outputStorageKey,
              expiresInSeconds: 3600,
            })
            .pipe(Effect.orElseSucceed(() => null))
        : null;

    return formatOfflineJob(record, { sourceUrl, outputUrl });
  });

export const OfflineJobsHandlers = HttpApiBuilder.group(
  Api,
  "offlineJobs",
  Effect.fn(function* (handlers) {
    const jobs = yield* OfflineJobRepository;
    const personas = yield* PersonaRepository;
    const storage = yield* ObjectStorage;
    const colabManagerOpt = yield* Effect.serviceOption(OfflineColabManager);
    const colabManager = Option.getOrUndefined(colabManagerOpt);

    return handlers.handleAll({
      create: ({ payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const mimeType = normalizeVideoMime(payload.sourceMimeType);
          if (!mimeType.startsWith(ALLOWED_VIDEO_MIME_PREFIX)) {
            return yield* new UnprocessableEntity({
              message: `Unsupported video MIME type '${payload.sourceMimeType}'. Expected a video/* file.`,
            });
          }

          let personaRecord = null;
          if (payload.personaId) {
            personaRecord = yield* personas
              .getByIdForUser(payload.personaId, user.id)
              .pipe(Effect.orDie);
            if (!personaRecord) {
              return yield* new NotFound({
                message: `Character '${payload.personaId}' not found.`,
              });
            }
          }

          const resolvedPrompt =
            payload.prompt !== undefined && payload.prompt !== null && payload.prompt.trim() !== ""
              ? payload.prompt.trim()
              : personaRecord?.prompt?.trim() || null;
          const refImageAssetId = personaRecord?.refImageAssetId ?? null;
          const refAudioAssetId = personaRecord?.refAudioAssetId ?? null;

          const needsVideo = payload.mode === "video_and_voice" || payload.mode === "video_only";
          const needsVoice = payload.mode === "video_and_voice" || payload.mode === "voice_only";

          if (needsVideo && !refImageAssetId && !resolvedPrompt) {
            return yield* new UnprocessableEntity({
              message:
                "Video editing requires either a character with a reference photo or a text prompt.",
            });
          }
          if (needsVoice && !refAudioAssetId) {
            return yield* new UnprocessableEntity({
              message:
                "Voice cloning requires selecting a character with a reference voice clip attached.",
            });
          }

          const jobId = SecureRandom.uuidV4Unsafe();
          const ext = extForVideo(payload.sourceFilename, mimeType);
          const sourceStorageKey = `offline/${user.id}/${jobId}/source.${ext}`;

          const created = yield* jobs
            .create({
              id: jobId,
              userId: user.id,
              personaId: personaRecord?.id ?? null,
              personaName: personaRecord?.name ?? null,
              mode: payload.mode,
              prompt: resolvedPrompt,
              refImageAssetId: needsVideo ? refImageAssetId : null,
              refAudioAssetId: needsVoice ? refAudioAssetId : null,
              sourceStorageKey,
              sourceFilename: payload.sourceFilename.trim(),
              sourceMimeType: mimeType,
              sourceByteSize: payload.sourceByteSize ?? null,
            })
            .pipe(Effect.orDie);

          const uploadUrl = yield* storage
            .getSignedUploadUrl({
              storageKey: sourceStorageKey,
              contentType: mimeType,
              expiresInSeconds: SOURCE_UPLOAD_URL_TTL_S,
            })
            .pipe(Effect.orDie);

          return {
            job: formatOfflineJob(created, { sourceUrl: null, outputUrl: null }),
            uploadUrl,
            uploadHeaders: {
              "Content-Type": mimeType,
            },
          };
        }),

      enqueue: ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const existing = yield* jobs.getByIdForUser(params.id, user.id).pipe(Effect.orDie);
          if (!existing) {
            return yield* new NotFound({ message: `Offline job '${params.id}' not found.` });
          }

          if (existing.status === "uploading") {
            const uploaded = yield* storage.exists(existing.sourceStorageKey).pipe(Effect.orDie);
            if (!uploaded) {
              return yield* new BadRequest({
                message: "Source video has not been uploaded to storage yet.",
              });
            }
            const queued = yield* jobs.markQueuedForUser(params.id, user.id).pipe(Effect.orDie);
            if (!queued) {
              return yield* new NotFound({ message: `Offline job '${params.id}' not found.` });
            }
            if (colabManager) {
              yield* colabManager.notifyJobQueued();
            }
            return yield* signJobUrls(storage, queued);
          }

          if (existing.status === "queued" && colabManager) {
            yield* colabManager.notifyJobQueued();
          }

          return yield* signJobUrls(storage, existing);
        }),

      list: () =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const rows = yield* jobs.listByUser(user.id).pipe(Effect.orDie);
          const signed = yield* Effect.forEach(rows, (row) => signJobUrls(storage, row), {
            concurrency: 8,
          });
          const worker = colabManager ? yield* colabManager.getWorkerSummary() : undefined;
          return worker ? { jobs: signed, worker } : { jobs: signed };
        }),

      get: ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const found = yield* jobs.getByIdForUser(params.id, user.id).pipe(Effect.orDie);
          if (!found) {
            return yield* new NotFound({ message: `Offline job '${params.id}' not found.` });
          }
          return yield* signJobUrls(storage, found);
        }),

      remove: ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const deleted = yield* jobs.deleteForUser(params.id, user.id).pipe(Effect.orDie);
          if (!deleted) {
            return yield* new NotFound({ message: `Offline job '${params.id}' not found.` });
          }
          yield* storage.delete(deleted.sourceStorageKey).pipe(Effect.ignore);
          if (deleted.outputStorageKey) {
            yield* storage.delete(deleted.outputStorageKey).pipe(Effect.ignore);
          }
        }),
    });
  }),
);

const WorkerClaimBody = Schema.Struct({
  worker_id: Schema.NonEmptyString,
});

const WorkerProgressBody = Schema.Struct({
  worker_id: Schema.NonEmptyString,
  stage: OfflineJobStage,
  progress_pct: Schema.Finite,
  completed_chunks: Schema.optionalKey(Schema.Int),
  total_chunks: Schema.optionalKey(Schema.Int),
  orientation: Schema.optionalKey(Schema.NullOr(VideoOrientation)),
  duration_s: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
});

const WorkerCompleteBody = Schema.Struct({
  worker_id: Schema.NonEmptyString,
  output_byte_size: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  orientation: Schema.optionalKey(Schema.NullOr(VideoOrientation)),
  duration_s: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
});

const WorkerFailBody = Schema.Struct({
  worker_id: Schema.NonEmptyString,
  error_message: Schema.NonEmptyString,
});

const WorkerRuntimeErrorBody = Schema.Struct({
  worker_id: Schema.NonEmptyString,
  error_message: Schema.NonEmptyString,
});

const decodeClaim = Schema.decodeUnknownEffect(WorkerClaimBody);
const decodeProgress = Schema.decodeUnknownEffect(WorkerProgressBody);
const decodeComplete = Schema.decodeUnknownEffect(WorkerCompleteBody);
const decodeFail = Schema.decodeUnknownEffect(WorkerFailBody);
const decodeRuntimeError = Schema.decodeUnknownEffect(WorkerRuntimeErrorBody);

type WorkerAuthResult =
  | { readonly ok: false }
  | { readonly ok: true; readonly runtime: OfflineColabRuntimeRecord | null };

const authenticateWorker = (
  runtimes: OfflineColabRuntimeRepository["Service"] | undefined,
): Effect.Effect<WorkerAuthResult, never, HttpServerRequest.HttpServerRequest> =>
  Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest;
    const authHeader =
      typeof request.headers["authorization"] === "string"
        ? request.headers["authorization"]
        : undefined;
    if (!authHeader || !authHeader.startsWith("Bearer ")) {
      return { ok: false } as const;
    }
    const provided = authHeader.slice("Bearer ".length).trim();
    if (!provided) return { ok: false } as const;

    // 1) Check per-runtime secrets issued by OfflineColabManager (no static secret required)
    if (runtimes) {
      const runtime = yield* runtimes
        .findByWorkerSecret(provided)
        .pipe(Effect.orElseSucceed(() => null));
      if (runtime) {
        return { ok: true, runtime } as const;
      }
    }

    // 2) Optional static OFFLINE_WORKER_SECRET fallback (for local/dev/custom GPU workers)
    if (verifyWorkerSecret(authHeader)) {
      return { ok: true, runtime: null } as const;
    }

    return { ok: false } as const;
  });

/** Internal endpoints called by API-managed Colab T4 offline runtimes (and optional custom workers). */
export const OfflineWorkerRoutes = HttpRouter.use((router) =>
  Effect.gen(function* () {
    const jobs = yield* OfflineJobRepository;
    const assets = yield* AssetRepository;
    const storage = yield* ObjectStorage;
    const runtimesOpt = yield* Effect.serviceOption(OfflineColabRuntimeRepository);
    const runtimes = Option.getOrUndefined(runtimesOpt);
    const colabManagerOpt = yield* Effect.serviceOption(OfflineColabManager);
    const colabManager = Option.getOrUndefined(colabManagerOpt);

    const handleClaim = Effect.gen(function* () {
      const auth = yield* authenticateWorker(runtimes);
      if (!auth.ok) {
        return yield* HttpServerResponse.json({ error: "Unauthorized worker" }, { status: 401 });
      }
      if (
        auth.runtime &&
        (auth.runtime.status === "stopping" || auth.runtime.status === "stopped")
      ) {
        return yield* HttpServerResponse.json({ shutdown: true }, { status: 410 });
      }
      if (auth.runtime && runtimes && auth.runtime.status === "starting") {
        // Mark the Colab runtime ready on its first poll without bumping lastActivityAt on subsequent empty polls.
        yield* runtimes.markRunningAndTouch(auth.runtime.id).pipe(Effect.ignore);
      }

      const request = yield* HttpServerRequest.HttpServerRequest;
      const body = yield* request.json.pipe(Effect.flatMap(decodeClaim));
      const claimed = yield* jobs.claimNextQueued(body.worker_id);
      if (!claimed) {
        return HttpServerResponse.empty({ status: 204 });
      }
      if (auth.runtime && runtimes) {
        yield* runtimes.touchActivity(auth.runtime.id).pipe(Effect.ignore);
      }

      const sourceUrl = yield* storage.getSignedObjectDownloadUrl({
        storageKey: claimed.sourceStorageKey,
        expiresInSeconds: WORKER_SIGNED_URL_TTL_S,
      });

      const refImageAsset = claimed.refImageAssetId
        ? yield* assets.getById(claimed.refImageAssetId)
        : null;
      const refImageUrl = refImageAsset
        ? yield* storage.getSignedDownloadUrl({
            assetId: refImageAsset.id,
            storageKey: refImageAsset.storageKey,
            expiresInSeconds: WORKER_SIGNED_URL_TTL_S,
          })
        : null;

      const refAudioAsset = claimed.refAudioAssetId
        ? yield* assets.getById(claimed.refAudioAssetId)
        : null;
      const refAudioUrl = refAudioAsset
        ? yield* storage.getSignedDownloadUrl({
            assetId: refAudioAsset.id,
            storageKey: refAudioAsset.storageKey,
            expiresInSeconds: WORKER_SIGNED_URL_TTL_S,
          })
        : null;

      const outputStorageKey = `offline/${claimed.userId}/${claimed.id}/output.mp4`;
      const outputUploadUrl = yield* storage.getSignedUploadUrl({
        storageKey: outputStorageKey,
        contentType: "video/mp4",
        expiresInSeconds: WORKER_SIGNED_URL_TTL_S,
      });

      return yield* HttpServerResponse.json(
        {
          job_id: claimed.id,
          mode: claimed.mode,
          prompt: claimed.prompt,
          source_url: sourceUrl,
          source_filename: claimed.sourceFilename,
          ref_image_url: refImageUrl,
          ref_audio_url: refAudioUrl,
          output_upload_url: outputUploadUrl,
          output_content_type: "video/mp4",
          output_storage_key: outputStorageKey,
          target_fps: OFFLINE_TARGET_FPS,
        },
        { status: 200 },
      );
    }).pipe(
      Effect.catch((err) =>
        Effect.logError("Offline worker claim failed", err).pipe(
          Effect.as(HttpServerResponse.text("Bad Request", { status: 400 })),
        ),
      ),
    );

    const handleProgress = Effect.gen(function* () {
      const auth = yield* authenticateWorker(runtimes);
      if (!auth.ok) {
        return yield* HttpServerResponse.json({ error: "Unauthorized worker" }, { status: 401 });
      }
      if (auth.runtime && runtimes) {
        yield* runtimes.touchActivity(auth.runtime.id).pipe(Effect.ignore);
      }
      const params = yield* HttpRouter.params;
      const id = params["id"];
      if (!id) return yield* HttpServerResponse.json({ error: "Missing job id" }, { status: 400 });

      const request = yield* HttpServerRequest.HttpServerRequest;
      const body = yield* request.json.pipe(Effect.flatMap(decodeProgress));
      const updated = yield* jobs.updateProgress(id, body.worker_id, {
        stage: body.stage,
        progressPct: body.progress_pct,
        completedChunks: body.completed_chunks,
        totalChunks: body.total_chunks,
        orientation: body.orientation,
        durationS: body.duration_s,
      });
      if (!updated) {
        return yield* HttpServerResponse.json(
          { error: "Job not found or not owned by worker" },
          { status: 409 },
        );
      }
      return yield* HttpServerResponse.json({ ok: true, id: updated.id }, { status: 200 });
    }).pipe(
      Effect.catch((err) =>
        Effect.logError("Offline worker progress update failed", err).pipe(
          Effect.as(HttpServerResponse.text("Bad Request", { status: 400 })),
        ),
      ),
    );

    const handleComplete = Effect.gen(function* () {
      const auth = yield* authenticateWorker(runtimes);
      if (!auth.ok) {
        return yield* HttpServerResponse.json({ error: "Unauthorized worker" }, { status: 401 });
      }
      if (auth.runtime && runtimes) {
        yield* runtimes.touchActivity(auth.runtime.id).pipe(Effect.ignore);
      }
      const params = yield* HttpRouter.params;
      const id = params["id"];
      if (!id) return yield* HttpServerResponse.json({ error: "Missing job id" }, { status: 400 });

      const request = yield* HttpServerRequest.HttpServerRequest;
      const body = yield* request.json.pipe(Effect.flatMap(decodeComplete));
      const existing = yield* jobs.getById(id);
      if (!existing || existing.workerId !== body.worker_id) {
        return yield* HttpServerResponse.json(
          { error: "Job not found or not owned by worker" },
          { status: 409 },
        );
      }

      const outputStorageKey = `offline/${existing.userId}/${existing.id}/output.mp4`;
      const hasOutput = yield* storage.exists(outputStorageKey);
      if (!hasOutput) {
        return yield* HttpServerResponse.json(
          { error: "Rendered output MP4 not found in storage" },
          { status: 400 },
        );
      }

      const updated = yield* jobs.complete(id, body.worker_id, {
        outputStorageKey,
        outputByteSize: body.output_byte_size ?? null,
        orientation: body.orientation,
        durationS: body.duration_s,
      });
      if (!updated) {
        return yield* HttpServerResponse.json(
          { error: "Job state conflict during completion" },
          { status: 409 },
        );
      }
      return yield* HttpServerResponse.json(
        { ok: true, id: updated.id, status: updated.status },
        { status: 200 },
      );
    }).pipe(
      Effect.catch((err) =>
        Effect.logError("Offline worker complete failed", err).pipe(
          Effect.as(HttpServerResponse.text("Bad Request", { status: 400 })),
        ),
      ),
    );

    const handleFail = Effect.gen(function* () {
      const auth = yield* authenticateWorker(runtimes);
      if (!auth.ok) {
        return yield* HttpServerResponse.json({ error: "Unauthorized worker" }, { status: 401 });
      }
      if (auth.runtime && runtimes) {
        yield* runtimes.touchActivity(auth.runtime.id).pipe(Effect.ignore);
      }
      const params = yield* HttpRouter.params;
      const id = params["id"];
      if (!id) return yield* HttpServerResponse.json({ error: "Missing job id" }, { status: 400 });

      const request = yield* HttpServerRequest.HttpServerRequest;
      const body = yield* request.json.pipe(Effect.flatMap(decodeFail));
      const updated = yield* jobs.fail(id, body.worker_id, body.error_message);
      if (!updated) {
        return yield* HttpServerResponse.json(
          { error: "Job not found or not owned by worker" },
          { status: 409 },
        );
      }
      return yield* HttpServerResponse.json(
        { ok: true, id: updated.id, status: updated.status },
        { status: 200 },
      );
    }).pipe(
      Effect.catch((err) =>
        Effect.logError("Offline worker fail failed", err).pipe(
          Effect.as(HttpServerResponse.text("Bad Request", { status: 400 })),
        ),
      ),
    );

    const handleRuntimeError = Effect.gen(function* () {
      const auth = yield* authenticateWorker(runtimes);
      if (!auth.ok) {
        return yield* HttpServerResponse.json({ error: "Unauthorized worker" }, { status: 401 });
      }
      const request = yield* HttpServerRequest.HttpServerRequest;
      const body = yield* request.json.pipe(Effect.flatMap(decodeRuntimeError));
      yield* Effect.logError(
        `Colab offline runtime '${body.worker_id}' reported fatal error: ${body.error_message}`,
      );
      if (auth.runtime && colabManager) {
        yield* colabManager.reportRuntimeError(auth.runtime.id, body.error_message);
      }
      return yield* HttpServerResponse.json({ ok: true }, { status: 200 });
    }).pipe(
      Effect.catch((err) =>
        Effect.logError("Offline runtime error report failed", err).pipe(
          Effect.as(HttpServerResponse.text("Bad Request", { status: 400 })),
        ),
      ),
    );

    yield* router.add("POST", "/internal/offline-worker/claim", handleClaim);
    yield* router.add("POST", "/internal/offline-worker/jobs/:id/progress", handleProgress);
    yield* router.add("POST", "/internal/offline-worker/jobs/:id/complete", handleComplete);
    yield* router.add("POST", "/internal/offline-worker/jobs/:id/fail", handleFail);
    return yield* router.add("POST", "/internal/offline-worker/runtime-error", handleRuntimeError);
  }),
);

/** Signed object upload/download routes used when `ObjectStorage` runs with in-memory backend (dev/tests). */
export const LocalStorageObjectRoutes = HttpRouter.use((router) =>
  Effect.gen(function* () {
    const storage = yield* ObjectStorage;

    const verifySignedKey = Effect.gen(function* () {
      const request = yield* HttpServerRequest.HttpServerRequest;
      const urlOpt = HttpServerRequest.toURL(request);
      if (urlOpt._tag === "None") return null;
      const key = urlOpt.value.searchParams.get("key");
      const expiresRaw = urlOpt.value.searchParams.get("expires");
      const sig = urlOpt.value.searchParams.get("sig");
      const expires = expiresRaw ? Number.parseInt(expiresRaw, 10) : Number.NaN;
      if (!key || !sig || !Number.isFinite(expires)) return null;
      const ok = yield* storage.verifyLocalSignedUrl({ assetId: key, expires, sig });
      return ok ? key : null;
    });

    const handlePut = Effect.gen(function* () {
      if (storage.backend !== "memory") {
        return HttpServerResponse.text("Not Found", { status: 404 });
      }
      const key = yield* verifySignedKey;
      if (!key) {
        return HttpServerResponse.text("Invalid or expired signed upload URL", { status: 403 });
      }
      const request = yield* HttpServerRequest.HttpServerRequest;
      const bytes = new Uint8Array(yield* request.arrayBuffer);
      const ct =
        typeof request.headers["content-type"] === "string"
          ? request.headers["content-type"]
          : "application/octet-stream";
      yield* storage.put({ key, bytes, contentType: ct });
      return HttpServerResponse.empty({ status: 200 });
    }).pipe(
      Effect.catch((err) =>
        Effect.logError("Local signed upload failed", err).pipe(
          Effect.as(HttpServerResponse.text("Upload failed", { status: 500 })),
        ),
      ),
    );

    const handleGet = Effect.gen(function* () {
      if (storage.backend !== "memory") {
        return HttpServerResponse.text("Not Found", { status: 404 });
      }
      const key = yield* verifySignedKey;
      if (!key) {
        return HttpServerResponse.text("Invalid or expired signed download URL", { status: 403 });
      }
      const obj = yield* storage.get(key);
      return HttpServerResponse.uint8Array(obj.bytes, {
        status: 200,
        contentType: obj.contentType ?? "application/octet-stream",
        headers: { "cache-control": "private, max-age=60" },
      });
    }).pipe(Effect.orElseSucceed(() => HttpServerResponse.text("Not found", { status: 404 })));

    yield* router.add("PUT", "/internal/storage/upload", handlePut);
    return yield* router.add("GET", "/internal/storage/object", handleGet);
  }),
);
