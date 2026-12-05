import { spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import { createServer } from "node:net";
import { dirname, resolve } from "node:path";

import { Effect } from "effect";

import { ProviderUnavailableError } from "../errors.ts";
import type {
  GpuProvider,
  ManagedProviderInstance,
  ProviderInstanceStatus,
  ProvisionRequest,
  ProvisionedInstance,
} from "../provider.ts";

export interface LocalProviderConfig {
  /** Path or binary name for `uv` (default: `"uv"`). */
  readonly uvBin?: string | undefined;
  /** Workspace root where `pyproject.toml` lives (auto-detected when omitted). */
  readonly cwd?: string | undefined;
  /** Bind address for spawned local engines (default: `"127.0.0.1"`). */
  readonly host?: string | undefined;
  /** Engine backend env (`"mock"` for CPU simulation, `"gpu"` for local GPU). Default: `"mock"`. */
  readonly backend?: "mock" | "gpu" | undefined;
  /** Forward spawned engine stderr/stdout logs to API stderr (default: `true`). */
  readonly forwardLogs?: boolean | undefined;
  /** Optional custom spawner for tests. */
  readonly spawnFn?: typeof spawn | undefined;
  /** Optional custom ephemeral port allocator for tests. */
  readonly allocatePort?: ((host: string) => Promise<number>) | undefined;
}

interface LocalProcessRecord {
  readonly providerInstanceId: string;
  readonly instanceId: string;
  readonly child: ChildProcess;
  readonly httpUrl: string;
  readonly wsUrl: string;
  readonly createdAtMs: number;
  status: ProviderInstanceStatus["status"];
  reason?: string | undefined;
}

function resolveWorkspaceRoot(explicitCwd?: string): string {
  if (explicitCwd && explicitCwd.trim() !== "") {
    return resolve(explicitCwd.trim());
  }
  let dir = process.cwd();
  for (let i = 0; i < 6; i++) {
    if (existsSync(resolve(dir, "pyproject.toml")) && existsSync(resolve(dir, "apps"))) {
      return dir;
    }
    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return process.cwd();
}

function allocateFreePort(host: string): Promise<number> {
  return new Promise((resolvePort, rejectPort) => {
    const server = createServer();
    server.unref();
    server.once("error", rejectPort);
    server.listen(0, host, () => {
      const addr = server.address();
      if (addr === null || typeof addr === "string") {
        server.close(() => rejectPort(new Error("Failed to resolve ephemeral TCP port.")));
        return;
      }
      const { port } = addr;
      server.close((err) => {
        if (err) rejectPort(err);
        else resolvePort(port);
      });
    });
  });
}

function resolveEnginePackage(request: ProvisionRequest): string {
  return request.modality === "voice" ? "metamorph-engine-voice" : "metamorph-engine-video";
}

function pipePrefixedLogs(child: ChildProcess, prefix: string): void {
  const forward = (chunk: Buffer) => {
    const text = chunk.toString("utf8");
    for (const line of text.split(/\r?\n/)) {
      if (line.length > 0) {
        process.stderr.write(`${prefix} ${line}\n`);
      }
    }
  };
  child.stdout?.on("data", forward);
  child.stderr?.on("data", forward);
}

/**
 * Creates a spawn-on-demand local `GpuProvider` that launches
 * `metamorph-engine-voice` / `metamorph-engine-video` via `uv run` with
 * `ENGINE_BACKEND=mock` (by default) on an ephemeral local port.
 */
export function makeLocalProvider(config: LocalProviderConfig = {}): Effect.Effect<GpuProvider> {
  return Effect.sync(() => {
    const uvBin = config.uvBin?.trim() || "uv";
    const cwd = resolveWorkspaceRoot(config.cwd);
    const host = config.host?.trim() || "127.0.0.1";
    const backend = config.backend ?? "mock";
    const forwardLogs = config.forwardLogs ?? true;
    const spawnImpl = config.spawnFn ?? spawn;
    const allocatePortImpl = config.allocatePort ?? allocateFreePort;

    const instances = new Map<string, LocalProcessRecord>();
    let seq = 0;

    const killAllOnExit = () => {
      for (const rec of instances.values()) {
        if (rec.status === "running" && rec.child.exitCode === null && !rec.child.killed) {
          try {
            rec.child.kill("SIGTERM");
          } catch {
            // Best-effort cleanup on parent process exit.
          }
        }
      }
    };
    process.once("exit", killAllOnExit);

    const provision: GpuProvider["provision"] = Effect.fn("LocalProvider.provision")(function* (
      request: ProvisionRequest,
    ) {
      const pkg = resolveEnginePackage(request);
      const port = yield* Effect.tryPromise({
        try: () => allocatePortImpl(host),
        catch: (cause) =>
          new ProviderUnavailableError({
            provider: "local",
            message: `Failed to allocate local port for ${pkg}: ${String(cause)}`,
            retryable: true,
          }),
      });

      seq += 1;
      const providerInstanceId = `local-${pkg === "metamorph-engine-voice" ? "voice" : "video"}-${seq}-${port}`;
      const httpUrl = `http://${host}:${port}`;
      const wsUrl = `ws://${host}:${port}/ws/session`;

      const childEnv: NodeJS.ProcessEnv = {
        ...process.env,
        ...request.env,
        ENGINE_BACKEND: backend,
        ENGINE_HOST: host,
        ENGINE_PORT: String(port),
      };

      const child = yield* Effect.try({
        try: () =>
          spawnImpl(uvBin, ["run", "--package", pkg, pkg], {
            cwd,
            env: childEnv,
            stdio: ["ignore", "pipe", "pipe"],
          }),
        catch: (cause) =>
          new ProviderUnavailableError({
            provider: "local",
            message: `Failed to spawn local engine (${uvBin} run --package ${pkg}): ${String(cause)}`,
            retryable: false,
          }),
      });

      const record: LocalProcessRecord = {
        providerInstanceId,
        instanceId: request.instanceId,
        child,
        httpUrl,
        wsUrl,
        createdAtMs: Date.now(),
        status: "running",
      };
      instances.set(providerInstanceId, record);

      if (forwardLogs) {
        pipePrefixedLogs(child, `[${providerInstanceId}]`);
      }

      child.once("error", (err) => {
        if (record.status !== "terminated") {
          record.status = "failed";
          record.reason = `Local engine process error: ${err.message}`;
        }
      });

      child.once("exit", (code, signal) => {
        if (record.status === "terminated") {
          return;
        }
        if (code === 0 || signal === "SIGTERM") {
          record.status = "stopped";
        } else {
          record.status = "failed";
          record.reason = `Local engine exited unexpectedly (code=${String(code)}, signal=${String(signal)})`;
        }
      });

      yield* Effect.logInfo(
        `Spawned local ${pkg} (${backend}) on ${httpUrl} (pid=${String(child.pid)}, instanceId=${request.instanceId})`,
      );

      const provisioned: ProvisionedInstance = {
        provider: "local",
        providerInstanceId,
        gpuType: backend === "mock" ? "local-cpu-sim" : "local-gpu",
        hourlyRateUsd: 0,
        httpUrl,
        wsUrl,
        tlsSupported: false,
      };
      return provisioned;
    });

    const getStatus: GpuProvider["getStatus"] = (providerInstanceId: string) =>
      Effect.sync(() => {
        const record = instances.get(providerInstanceId);
        if (!record) {
          const terminated: ProviderInstanceStatus = {
            status: "terminated",
            httpUrl: null,
            wsUrl: null,
            tlsSupported: false,
          };
          return terminated;
        }
        const status: ProviderInstanceStatus = {
          status: record.status,
          httpUrl: record.status === "running" ? record.httpUrl : null,
          wsUrl: record.status === "running" ? record.wsUrl : null,
          tlsSupported: false,
          reason: record.reason,
        };
        return status;
      });

    const terminate: GpuProvider["terminate"] = Effect.fn("LocalProvider.terminate")(function* (
      providerInstanceId: string,
    ) {
      const record = instances.get(providerInstanceId);
      if (!record) {
        return;
      }
      record.status = "terminated";
      instances.delete(providerInstanceId);

      if (record.child.exitCode === null && !record.child.killed) {
        yield* Effect.sync(() => {
          try {
            record.child.kill("SIGTERM");
          } catch {
            // Process may have exited between check and signal.
          }
          const forceKill = setTimeout(() => {
            if (record.child.exitCode === null && !record.child.killed) {
              try {
                record.child.kill("SIGKILL");
              } catch {
                // Ignore if already exited.
              }
            }
          }, 2000);
          forceKill.unref();
        });
      }
    });

    const listManaged: GpuProvider["listManaged"] = Effect.sync(() => {
      const result: Array<ManagedProviderInstance> = [];
      for (const rec of instances.values()) {
        result.push({
          provider: "local",
          providerInstanceId: rec.providerInstanceId,
          instanceId: rec.instanceId,
          status: rec.status,
          createdAtMs: rec.createdAtMs,
        });
      }
      return result;
    });

    return {
      name: "local",
      provision,
      getStatus,
      terminate,
      listManaged,
    } satisfies GpuProvider;
  });
}
