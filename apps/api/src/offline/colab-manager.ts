import { randomBytes, randomUUID } from "node:crypto";

import type { OfflineWorkerSummary } from "@metamorph/shared";
import {
  Clock,
  Config,
  Context,
  Duration,
  Effect,
  Layer,
  Option,
  Redacted,
  Result,
  Schedule,
  Semaphore,
} from "effect";
import { Client } from "pg";

import {
  OfflineColabRuntimeRepository,
  OfflineJobRepository,
  type OfflineColabRuntimeRecord,
} from "../repositories/index.ts";
import { buildColabBootstrapCode } from "./bootstrap.ts";
import { ColabApiClient, makeColabApiClient, type ColabApiClientShape } from "./colab-client.ts";

/** Distinct Postgres advisory lock key so offline Colab orchestration never collides with live GPU reconciler. */
const OFFLINE_COLAB_ADVISORY_LOCK_KEY = 783_491_889;

const DEFAULT_ACCELERATOR = "T4";
const DEFAULT_IDLE_TIMEOUT_S = 300;
const DEFAULT_STARTUP_TIMEOUT_S = 900;
const DEFAULT_RECONCILE_INTERVAL_S = 15;
const DEFAULT_REPO_URL = "https://github.com/nucleuseru/metamorph.git";
const DEFAULT_GIT_REF = "development";

interface OfflineColabConfig {
  readonly enabled: boolean;
  readonly accelerator: string;
  readonly idleTimeoutS: number;
  readonly startupTimeoutS: number;
  readonly reconcileIntervalS: number;
  readonly apiPublicUrl: string;
  readonly repoUrl: string;
  readonly gitRef: string;
  readonly gitToken?: string | undefined;
  readonly hfToken?: string | undefined;
  readonly highMem?: boolean | undefined;
}

interface OfflineColabManagerShape {
  readonly config: OfflineColabConfig;
  /** Non-blocking wake-up trigger called whenever a user enqueues an offline job. */
  readonly notifyJobQueued: () => Effect.Effect<void, never>;
  /** Single-pass scale-up, health check, and idle scale-down reconciliation. */
  readonly reconcileOnce: Effect.Effect<void, never>;
  /** Reports a fatal bootstrap error from a worker and immediately tears down its T4 VM. */
  readonly reportRuntimeError: (
    runtimeId: string,
    errorMessage: string,
  ) => Effect.Effect<void, never>;
  /** Summarizes current auto-scaling worker state for `/offline` UI status display. */
  readonly getWorkerSummary: () => Effect.Effect<OfflineWorkerSummary, never>;
}

const cleanOption = (opt: Option.Option<string>): string | undefined => {
  if (Option.isNone(opt)) return undefined;
  const trimmed = opt.value.trim();
  return trimmed === "" ? undefined : trimmed;
};

const cleanRedactedOption = (opt: Option.Option<Redacted.Redacted<string>>): string | undefined => {
  if (Option.isNone(opt)) return undefined;
  const trimmed = Redacted.value(opt.value).trim();
  return trimmed === "" ? undefined : trimmed;
};

const makeDisabledManager = (idleTimeoutS = DEFAULT_IDLE_TIMEOUT_S): OfflineColabManagerShape => ({
  config: {
    enabled: false,
    accelerator: DEFAULT_ACCELERATOR,
    idleTimeoutS,
    startupTimeoutS: DEFAULT_STARTUP_TIMEOUT_S,
    reconcileIntervalS: DEFAULT_RECONCILE_INTERVAL_S,
    apiPublicUrl: "",
    repoUrl: DEFAULT_REPO_URL,
    gitRef: DEFAULT_GIT_REF,
  },
  notifyJobQueued: () => Effect.void,
  reconcileOnce: Effect.void,
  reportRuntimeError: () => Effect.void,
  getWorkerSummary: () =>
    Effect.succeed({
      enabled: false,
      status: "idle",
      accelerator: DEFAULT_ACCELERATOR,
      idleTimeoutS,
      lastError: null,
    }),
});

interface MakeOfflineColabManagerDeps {
  readonly config: OfflineColabConfig;
  readonly client: ColabApiClientShape;
  readonly jobs: OfflineJobRepository["Service"];
  readonly runtimes: OfflineColabRuntimeRepository["Service"];
  readonly withDistributedLock?:
    | (<A, E, R>(effect: Effect.Effect<A, E, R>) => Effect.Effect<void, E, R>)
    | undefined;
}

/**
 * Pure Effect constructor for the scale-to-zero Google Colab T4 orchestrator.
 * Automatically assigns a T4 runtime when jobs enter `queued`, verifies liveness
 * against Colab's API, and unassigns the VM after `idleTimeoutS` of zero work.
 */
export const makeOfflineColabManager = (
  deps: MakeOfflineColabManagerDeps,
): OfflineColabManagerShape => {
  const { config, client, jobs, runtimes } = deps;
  const localLock = Semaphore.makeUnsafe(1);

  const stopRuntimeSafely = (
    runtime: OfflineColabRuntimeRecord,
    reason: string,
    errorMessage?: string | null,
  ): Effect.Effect<void, never> =>
    Effect.gen(function* () {
      yield* Effect.logInfo(
        `Stopping Colab ${runtime.accelerator} runtime '${runtime.endpoint}' (${reason})`,
      );
      yield* runtimes.markStopping(runtime.id, errorMessage).pipe(Effect.ignore);
      const unassignResult = yield* client.unassignRuntime(runtime.endpoint).pipe(Effect.result);
      if (Result.isFailure(unassignResult)) {
        yield* Effect.logWarning(
          `Failed unassigning Colab runtime '${runtime.endpoint}': ${unassignResult.failure.message}`,
        );
      }
      yield* runtimes.markStopped(runtime.id, errorMessage).pipe(Effect.ignore);
    });

  const spinUpRuntime = Effect.gen(function* () {
    if (!config.apiPublicUrl) {
      yield* Effect.logWarning(
        "Cannot spin up Colab T4 worker: COLAB_OFFLINE_API_URL (or BETTER_AUTH_URL) is not configured.",
      );
      return;
    }

    const notebookHash = randomUUID();
    const workerSecret = randomBytes(32).toString("hex");
    const runtimeId = randomUUID();

    yield* Effect.logInfo(
      `Queued offline job detected; requesting Colab ${config.accelerator} runtime via API...`,
    );
    const assigned = yield* client
      .assignRuntime({
        notebookHash,
        accelerator: config.accelerator,
        variant: "GPU",
        highMem: config.highMem,
      })
      .pipe(Effect.result);

    if (Result.isFailure(assigned)) {
      yield* Effect.logWarning(
        `Failed assigning Colab ${config.accelerator} runtime: ${assigned.failure.message}`,
      );
      return;
    }

    const assignment = assigned.success;
    const record = yield* runtimes
      .create({
        id: runtimeId,
        endpoint: assignment.endpoint,
        notebookHash,
        proxyUrl: assignment.runtimeProxyInfo.url,
        workerSecret,
        accelerator: assignment.accelerator || config.accelerator,
      })
      .pipe(Effect.result);

    if (Result.isFailure(record)) {
      yield* Effect.logError(
        `Failed saving Colab runtime '${assignment.endpoint}' to DB; unassigning immediately.`,
      );
      yield* client.unassignRuntime(assignment.endpoint).pipe(Effect.ignore);
      return;
    }

    const kernelRes = yield* client
      .startKernel(assignment.runtimeProxyInfo.url, assignment.runtimeProxyInfo.token)
      .pipe(Effect.result);

    if (Result.isFailure(kernelRes)) {
      yield* stopRuntimeSafely(
        record.success,
        "kernel_start_failed",
        `Failed starting Colab kernel: ${kernelRes.failure.message}`,
      );
      return;
    }

    const kernel = kernelRes.success;
    yield* runtimes.setKernelId(record.success.id, kernel.id).pipe(Effect.ignore);

    const bootstrapCode = buildColabBootstrapCode({
      apiUrl: config.apiPublicUrl,
      workerSecret,
      workerId: `colab-${assignment.endpoint}`,
      repoUrl: config.repoUrl,
      gitRef: config.gitRef,
      gitToken: config.gitToken,
      hfToken: config.hfToken,
      idleTimeoutS: config.idleTimeoutS,
    });

    const execRes = yield* client
      .executeCode({
        proxyUrl: assignment.runtimeProxyInfo.url,
        proxyToken: assignment.runtimeProxyInfo.token,
        kernelId: kernel.id,
        code: bootstrapCode,
        timeoutMs: 60_000,
      })
      .pipe(Effect.result);

    if (Result.isFailure(execRes)) {
      yield* stopRuntimeSafely(
        record.success,
        "bootstrap_launch_failed",
        `Failed launching offline worker on Colab T4: ${execRes.failure.message}`,
      );
      return;
    }

    yield* Effect.logInfo(
      `Colab ${assignment.accelerator} runtime '${assignment.endpoint}' assigned and worker bootstrap launched (kernel=${kernel.id}).`,
    );
  });

  const reconcileBody: Effect.Effect<void, never> = Effect.gen(function* () {
    const nowMs = yield* Clock.currentTimeMillis;
    const summaryRes = yield* jobs.getQueueSummary().pipe(Effect.result);
    if (Result.isFailure(summaryRes)) {
      yield* Effect.logWarning(
        `Offline Colab reconciler skipped: failed querying queue summary (${summaryRes.failure.message})`,
      );
      return;
    }
    const queue = summaryRes.success;
    const hasWork = queue.queuedCount > 0 || queue.processingCount > 0;

    const activeRuntimesRes = yield* runtimes.listActive().pipe(Effect.result);
    if (Result.isFailure(activeRuntimesRes)) {
      return;
    }
    const activeRuntimes = activeRuntimesRes.success;

    // Retry unassign on any runtime previously stuck in `stopping`
    for (const rt of activeRuntimes) {
      if (rt.status === "stopping") {
        yield* stopRuntimeSafely(rt, "retry_stopping_cleanup");
      }
    }

    const liveTracked = activeRuntimes.filter((r) => r.status !== "stopping");

    // If more than one runtime somehow became active, release extras when idle or oldest duplicates
    const primary = liveTracked[0] ?? null;
    for (const extra of liveTracked.slice(1)) {
      yield* stopRuntimeSafely(extra, "duplicate_runtime_cleanup");
    }

    if (!primary) {
      if (queue.queuedCount > 0) {
        yield* spinUpRuntime;
      }
      return;
    }

    // Cross-check Colab server assignments to detect external preemption / expiry and obtain fresh proxy token
    const remoteRes = yield* client.listAssignments().pipe(Effect.result);
    const remoteAssignment = Result.isSuccess(remoteRes)
      ? (remoteRes.success.find((a) => a.endpoint === primary.endpoint) ?? null)
      : undefined;

    if (Result.isSuccess(remoteRes) && !remoteAssignment) {
      yield* Effect.logWarning(
        `Colab runtime '${primary.endpoint}' is no longer present on Colab; marking stopped.`,
      );
      yield* runtimes
        .markStopped(primary.id, "Colab runtime was reclaimed or disconnected externally.")
        .pipe(Effect.ignore);
      if (queue.queuedCount > 0) {
        yield* spinUpRuntime;
      }
      return;
    }

    // Keep proxy activity alive while work is actively running so Colab never reaps long renders
    if (hasWork && remoteAssignment) {
      yield* client
        .listKernels(remoteAssignment.runtimeProxyInfo.url, remoteAssignment.runtimeProxyInfo.token)
        .pipe(Effect.ignore);
    }

    // Enforce startup timeout if the worker never checked in to /claim
    if (primary.status === "starting") {
      const startupAgeS = (nowMs - primary.startedAt.getTime()) / 1000;
      if (startupAgeS >= config.startupTimeoutS) {
        yield* stopRuntimeSafely(
          primary,
          `startup_timeout_${config.startupTimeoutS}s`,
          `Colab T4 worker did not become ready within ${config.startupTimeoutS}s.`,
        );
        if (queue.queuedCount > 0) {
          yield* spinUpRuntime;
        }
        return;
      }
      // Still booting; if queue was emptied/cancelled while booting and idle timeout passed, spin down
      if (!hasWork && startupAgeS >= config.idleTimeoutS) {
        yield* stopRuntimeSafely(primary, "idle_during_startup");
      }
      return;
    }

    // Primary is `running` — scale down to zero once queue is empty for `idleTimeoutS`
    if (!hasWork) {
      const lastActiveMs = Math.max(
        primary.lastActivityAt.getTime(),
        queue.latestCompletedAt ? queue.latestCompletedAt.getTime() : 0,
      );
      const idleS = (nowMs - lastActiveMs) / 1000;
      if (idleS >= config.idleTimeoutS) {
        yield* stopRuntimeSafely(
          primary,
          `idle_timeout_${Math.round(idleS)}s>=${config.idleTimeoutS}s`,
        );
      }
    }
  });

  const runLocked = (eff: Effect.Effect<void, never>): Effect.Effect<void, never> => {
    const withLocal = localLock.withPermits(1)(eff);
    return deps.withDistributedLock ? deps.withDistributedLock(withLocal) : withLocal;
  };

  const reconcileOnce = runLocked(reconcileBody).pipe(
    Effect.withSpan("OfflineColabManager.reconcileOnce"),
  );

  return {
    config,
    notifyJobQueued: () =>
      reconcileOnce.pipe(
        Effect.catchCause((cause) =>
          Effect.logWarning("Offline Colab wake-up on job enqueue failed", cause),
        ),
        Effect.forkDetach,
        Effect.asVoid,
      ),
    reconcileOnce,
    reportRuntimeError: (runtimeId, errorMessage) =>
      runLocked(
        Effect.gen(function* () {
          const active = yield* runtimes.listActive().pipe(Effect.orElseSucceed(() => []));
          const target = active.find((r) => r.id === runtimeId);
          if (!target) return;
          yield* stopRuntimeSafely(target, "worker_bootstrap_error", errorMessage);
        }),
      ),
    getWorkerSummary: () =>
      Effect.gen(function* () {
        const active = yield* runtimes.getActive().pipe(Effect.orElseSucceed(() => null));
        if (active) {
          return {
            enabled: true,
            status: active.status === "stopped" ? "idle" : active.status,
            accelerator: active.accelerator,
            idleTimeoutS: config.idleTimeoutS,
            lastError: active.lastError,
          };
        }
        const latest = yield* runtimes.getLatest().pipe(Effect.orElseSucceed(() => null));
        return {
          enabled: true,
          status: "idle",
          accelerator: config.accelerator,
          idleTimeoutS: config.idleTimeoutS,
          lastError: latest?.lastError ?? null,
        };
      }),
  };
};

const makePostgresAdvisoryLock = (connectionString: string) => {
  return <A, E, R>(eff: Effect.Effect<A, E, R>): Effect.Effect<void, E, R> =>
    Effect.acquireUseRelease(
      Effect.tryPromise(async () => {
        const client = new Client({ connectionString });
        await client.connect();
        const res = await client.query<{ locked: boolean }>(
          "SELECT pg_try_advisory_lock($1) AS locked",
          [OFFLINE_COLAB_ADVISORY_LOCK_KEY],
        );
        if (res.rows[0]?.locked !== true) {
          await client.end().catch(() => undefined);
          return null;
        }
        return client;
      }).pipe(Effect.orElseSucceed(() => null)),
      (client) => (client ? Effect.asVoid(eff) : Effect.void),
      (client) =>
        client
          ? Effect.promise(async () => {
              await client
                .query("SELECT pg_advisory_unlock($1)", [OFFLINE_COLAB_ADVISORY_LOCK_KEY])
                .catch(() => undefined);
              await client.end().catch(() => undefined);
            })
          : Effect.void,
    );
};

export class OfflineColabManager extends Context.Service<
  OfflineColabManager,
  OfflineColabManagerShape
>()("@metamorph/api/offline/OfflineColabManager") {
  static readonly layerDisabled = Layer.succeed(OfflineColabManager, makeDisabledManager());

  static readonly layer = Layer.effect(
    OfflineColabManager,
    Effect.gen(function* () {
      const refreshTokenOpt = yield* Config.option(Config.Redacted("COLAB_OAUTH_REFRESH_TOKEN"));
      const refreshToken = cleanRedactedOption(refreshTokenOpt);

      const idleTimeoutS = yield* Config.Int("COLAB_OFFLINE_IDLE_TIMEOUT_S").pipe(
        Config.withDefault(DEFAULT_IDLE_TIMEOUT_S),
      );

      if (!refreshToken) {
        return makeDisabledManager(idleTimeoutS);
      }

      const clientId = cleanOption(yield* Config.option(Config.String("COLAB_OAUTH_CLIENT_ID")));
      const clientSecret = cleanRedactedOption(
        yield* Config.option(Config.Redacted("COLAB_OAUTH_CLIENT_SECRET")),
      );
      const tokenUri = cleanOption(yield* Config.option(Config.String("COLAB_OAUTH_TOKEN_URI")));
      const colabDomain = cleanOption(yield* Config.option(Config.String("COLAB_DOMAIN")));

      const accelerator = yield* Config.String("COLAB_OFFLINE_ACCELERATOR").pipe(
        Config.withDefault(DEFAULT_ACCELERATOR),
      );
      const startupTimeoutS = yield* Config.Int("COLAB_OFFLINE_STARTUP_TIMEOUT_S").pipe(
        Config.withDefault(DEFAULT_STARTUP_TIMEOUT_S),
      );
      const reconcileIntervalS = yield* Config.Int("COLAB_OFFLINE_RECONCILE_INTERVAL_S").pipe(
        Config.withDefault(DEFAULT_RECONCILE_INTERVAL_S),
      );
      const apiUrlOpt = yield* Config.option(Config.String("COLAB_OFFLINE_API_URL"));
      const publicApiUrlOpt = yield* Config.option(Config.String("API_PUBLIC_URL"));
      const betterAuthUrlOpt = yield* Config.option(Config.String("BETTER_AUTH_URL"));
      const apiPublicUrl =
        cleanOption(apiUrlOpt) ??
        cleanOption(publicApiUrlOpt) ??
        cleanOption(betterAuthUrlOpt) ??
        "";
      const repoUrl = yield* Config.String("COLAB_OFFLINE_REPO_URL").pipe(
        Config.withDefault(DEFAULT_REPO_URL),
      );
      const gitRef = yield* Config.String("COLAB_OFFLINE_GIT_REF").pipe(
        Config.withDefault(DEFAULT_GIT_REF),
      );
      const gitToken = cleanRedactedOption(
        yield* Config.option(Config.Redacted("COLAB_OFFLINE_GIT_TOKEN")),
      );
      const hfToken =
        cleanRedactedOption(yield* Config.option(Config.Redacted("COLAB_OFFLINE_HF_TOKEN"))) ??
        cleanRedactedOption(yield* Config.option(Config.Redacted("HF_TOKEN")));
      const highMem = yield* Config.Boolean("COLAB_OFFLINE_HIGH_MEM").pipe(
        Config.withDefault(false),
      );

      const dbUrlOpt = yield* Config.option(Config.Redacted("DATABASE_URL"));
      const dbUrl = cleanRedactedOption(dbUrlOpt);

      const clientOpt = yield* Effect.serviceOption(ColabApiClient);
      const client = Option.getOrElse(clientOpt, () =>
        makeColabApiClient({
          refreshToken,
          clientId,
          clientSecret,
          tokenUri,
          colabDomain,
        }),
      );

      const jobs = yield* OfflineJobRepository;
      const runtimes = yield* OfflineColabRuntimeRepository;

      return makeOfflineColabManager({
        config: {
          enabled: true,
          accelerator,
          idleTimeoutS: Math.max(30, idleTimeoutS),
          startupTimeoutS: Math.max(60, startupTimeoutS),
          reconcileIntervalS: Math.max(5, reconcileIntervalS),
          apiPublicUrl,
          repoUrl,
          gitRef,
          gitToken,
          hfToken,
          highMem,
        },
        client,
        jobs,
        runtimes,
        withDistributedLock: dbUrl ? makePostgresAdvisoryLock(dbUrl) : undefined,
      });
    }),
  );
}

/** Background layer running periodic scale-up & idle scale-down sweeps for Colab T4 offline runtimes. */
export const OfflineColabReconcilerLayer = Layer.effectDiscard(
  Effect.gen(function* () {
    const manager = yield* OfflineColabManager;
    if (!manager.config.enabled) {
      return;
    }

    const loop = manager.reconcileOnce.pipe(
      Effect.catchCause((cause) =>
        Effect.logWarning("Offline Colab reconciler tick failed", cause),
      ),
      Effect.repeat(
        Schedule.spaced(Duration.seconds(Math.max(5, manager.config.reconcileIntervalS))),
      ),
    );

    yield* Effect.forkScoped(loop);
  }),
);
