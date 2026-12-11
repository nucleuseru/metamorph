import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

import type { Modality, QualityTier } from "@metamorph/shared";
import { Effect, Fiber, Schema } from "effect";
import { HttpClient, HttpClientRequest } from "effect/http";

import { NoCapacityError, ProviderUnavailableError } from "../errors.ts";
import {
  decodeProviderJson,
  mapProviderHttpError,
  type CacheUrlResolver,
  type GpuProvider,
  type ManagedProviderInstance,
  type ProviderInstanceStatus,
  type ProvisionRequest,
  type ProvisionedInstance,
} from "../provider.ts";

export interface ColabOAuthCredentials {
  readonly clientId: string;
  readonly clientSecret: string;
  readonly refreshToken: string;
}

export interface ColabLogEntry {
  readonly instanceId: string;
  readonly runtimeName: string;
  readonly stream: "stdout" | "stderr";
  readonly line: string;
}

export interface ColabProviderConfig {
  readonly oauthClientId?: string | undefined;
  readonly oauthClientSecret?: string | undefined;
  readonly oauthRefreshToken?: string | undefined;
  readonly credentialsPath?: string | undefined;
  readonly apiBaseUrl?: string | undefined;
  readonly tokenUrl?: string | undefined;
  readonly repoUrl: string;
  readonly repoRef?: string | undefined;
  readonly gitToken?: string | undefined;
  readonly resolveCacheUrl?: CacheUrlResolver | undefined;
  readonly operationPollIntervalMs?: number | undefined;
  readonly operationTimeoutMs?: number | undefined;
  readonly bootstrapTimeoutMs?: number | undefined;
  /** Optional hook receiving each bootstrap and engine log line streamed from Colab. */
  readonly onLog?: ((entry: ColabLogEntry) => void) | undefined;
  /** Optional WebSocket factory for unit tests (defaults to Node's global `WebSocket`). */
  readonly createWebSocket?: ((url: string) => WebSocket) | undefined;
}

const DEFAULT_COLAB_API_URL = "https://colaboratory.googleapis.com";
const DEFAULT_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token";
const METAMORPH_RUNTIME_PREFIX = "metamorph-";
const METAMORPH_RESOURCE_PREFIX = `runtimes/${METAMORPH_RUNTIME_PREFIX}`;

const ColabConnectionInfoSchema = Schema.Struct({
  url: Schema.String,
  token: Schema.String,
  expireTime: Schema.optionalKey(Schema.String),
  endpoint: Schema.optionalKey(Schema.String),
});

const ColabRuntimeSchema = Schema.Struct({
  name: Schema.String,
  connectionInfo: Schema.optionalKey(ColabConnectionInfoSchema),
});

const ColabOperationSchema = Schema.Struct({
  name: Schema.optionalKey(Schema.String),
  done: Schema.optionalKey(Schema.Boolean),
  error: Schema.optionalKey(
    Schema.Struct({
      code: Schema.optionalKey(Schema.Int),
      message: Schema.optionalKey(Schema.String),
    }),
  ),
  response: Schema.optionalKey(Schema.Record(Schema.String, Schema.Unknown)),
});

const ColabListRuntimesSchema = Schema.Struct({
  runtimes: Schema.optionalKey(Schema.Array(ColabRuntimeSchema)),
});

const ColabTokenResponseSchema = Schema.Struct({
  access_token: Schema.String,
  expires_in: Schema.optionalKey(Schema.Finite),
});

const ColabKernelCreateSchema = Schema.Struct({
  id: Schema.String,
});

const decodeRuntime = Schema.decodeUnknownEffect(ColabRuntimeSchema);
const decodeOperation = Schema.decodeUnknownEffect(ColabOperationSchema);
const decodeListRuntimes = Schema.decodeUnknownEffect(ColabListRuntimesSchema);
const decodeTokenResponse = Schema.decodeUnknownEffect(ColabTokenResponseSchema);
const decodeKernelCreate = Schema.decodeUnknownEffect(ColabKernelCreateSchema);

interface ManagedColabRuntime {
  readonly runtimeName: string;
  readonly instanceId: string;
  readonly createdAtMs: number;
  status: ProviderInstanceStatus["status"];
  httpUrl: string | null;
  wsUrl: string | null;
  reason?: string | undefined;
  bootstrapFiber?: Fiber.Fiber<void> | undefined;
}

/**
 * Resolves Colab OAuth2 refresh credentials from explicit config or Google ADC JSON.
 * Returns `null` when neither source is configured.
 */
export function resolveColabCredentials(
  config: Pick<
    ColabProviderConfig,
    "oauthClientId" | "oauthClientSecret" | "oauthRefreshToken" | "credentialsPath"
  >,
): ColabOAuthCredentials | null {
  const clientId = config.oauthClientId?.trim();
  const clientSecret = config.oauthClientSecret?.trim();
  const refreshToken = config.oauthRefreshToken?.trim();
  if (clientId && clientSecret && refreshToken) {
    return { clientId, clientSecret, refreshToken };
  }

  const candidatePaths = [
    config.credentialsPath?.trim(),
    process.env["GOOGLE_APPLICATION_CREDENTIALS"]?.trim(),
    join(homedir(), ".config", "gcloud", "application_default_credentials.json"),
  ].filter((p): p is string => Boolean(p && p.length > 0));

  for (const filePath of candidatePaths) {
    if (!existsSync(filePath)) continue;
    try {
      const parsed = JSON.parse(readFileSync(filePath, "utf8")) as {
        client_id?: unknown;
        client_secret?: unknown;
        refresh_token?: unknown;
      };
      if (
        typeof parsed.client_id === "string" &&
        parsed.client_id.trim() !== "" &&
        typeof parsed.client_secret === "string" &&
        parsed.client_secret.trim() !== "" &&
        typeof parsed.refresh_token === "string" &&
        parsed.refresh_token.trim() !== ""
      ) {
        return {
          clientId: parsed.client_id.trim(),
          clientSecret: parsed.client_secret.trim(),
          refreshToken: parsed.refresh_token.trim(),
        };
      }
    } catch {
      // Ignore unreadable or malformed credential files and check next candidate.
    }
  }

  return null;
}

/** Builds a valid Colab `runtimeId` (1-63 lowercase `[a-z0-9-]`) prefixed with `metamorph-`. */
export function buildColabRuntimeId(instanceId: string): string {
  const cleaned = instanceId
    .toLowerCase()
    .replace(/[^a-z0-9-]/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");
  const suffix = cleaned.slice(0, 52) || "instance";
  return `${METAMORPH_RUNTIME_PREFIX}${suffix}`;
}

export interface ColabBootstrapParams {
  readonly mode: "voice" | "full";
  readonly repoUrl: string;
  readonly repoRef?: string | undefined;
  readonly gitToken?: string | undefined;
  readonly joyomniWheelUrl?: string | undefined;
  readonly joyomniWheelUploadUrl?: string | undefined;
  readonly voiceModelsUrl?: string | undefined;
  readonly voiceModelsUploadUrl?: string | undefined;
  readonly venvCacheUrl?: string | undefined;
  readonly venvCacheUploadUrl?: string | undefined;
  readonly env: Readonly<Record<string, string>>;
  readonly port?: number | undefined;
}

/**
 * Generates the self-contained Python bootstrap script executed inside the Colab Jupyter kernel.
 * All dynamic values are serialized via JSON so tokens/env values are never shell-interpolated.
 */
export function buildColabBootstrapPython(params: ColabBootstrapParams): string {
  const payload = JSON.stringify({
    mode: params.mode,
    repoUrl: params.repoUrl,
    repoRef: params.repoRef ?? "",
    gitToken: params.gitToken ?? "",
    joyomniWheelUrl: params.joyomniWheelUrl ?? "",
    joyomniWheelUploadUrl: params.joyomniWheelUploadUrl ?? "",
    voiceModelsUrl: params.voiceModelsUrl ?? "",
    voiceModelsUploadUrl: params.voiceModelsUploadUrl ?? "",
    venvCacheUrl: params.venvCacheUrl ?? "",
    venvCacheUploadUrl: params.venvCacheUploadUrl ?? "",
    env: params.env,
    port: params.port ?? 8000,
  });

  return `
import json, os, re, shutil, stat, subprocess, tempfile, time, urllib.request
from pathlib import Path

CFG = json.loads(${JSON.stringify(payload)})
PORT = int(CFG["port"])
MODE = CFG["mode"]
T0 = time.monotonic()

def log(msg: str) -> None:
    print(f"[+{time.monotonic() - T0:.1f}s] {msg}", flush=True)

def run_logged(label: str, cmd: list[str], env: dict[str, str] | None = None) -> None:
    log(f"Starting {label}...")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    if proc.stdout is not None:
        for line in proc.stdout:
            print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    log(f"Finished {label}")

def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        log(f"Using existing cloudflared: {existing}")
        return existing
    dest = Path("/tmp/cloudflared")
    if not dest.exists():
        log("Downloading cloudflared...")
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        urllib.request.urlretrieve(url, dest)
        dest.chmod(0o755)
        log("Downloaded cloudflared")
    return str(dest)

def start_tunnel(cf_bin: str) -> str:
    log_path = Path("/tmp/cloudflared.log")
    pattern = re.compile(r"https://[a-z0-9-]+\\.trycloudflare\\.com")
    last_log = ""
    log(f"Starting cloudflared Quick Tunnel for port {PORT}...")
    for _attempt in range(2):
        log_f = open(log_path, "wb")
        proc = subprocess.Popen(
            [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--protocol", "http2", "--no-autoupdate"],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if log_path.exists():
                last_log = log_path.read_text("utf-8", errors="ignore")
                m = pattern.search(last_log)
                if m:
                    url = m.group(0)
                    log(f"cloudflared Quick Tunnel ready: {url}")
                    return url
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_path.exists():
            last_log = log_path.read_text("utf-8", errors="ignore")
    tail = last_log[-500:].strip().replace("\\n", " | ")
    raise RuntimeError(f"Timed out waiting for cloudflared Quick Tunnel URL ({tail})")

def clone_repo() -> Path:
    repo_dir = Path.home() / "metamorph"
    if (repo_dir / ".git").is_dir():
        log(f"Using existing repo at {repo_dir}")
        return repo_dir
    env = os.environ.copy()
    askpass_path = None
    try:
        if CFG["gitToken"]:
            fd, askpass_path = tempfile.mkstemp(prefix="git_askpass_", suffix=".sh")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("#!/usr/bin/env python3\\nimport os, sys\\n")
                f.write('print("x-access-token" if "Username" in sys.argv[1] else os.environ["METAMORPH_GIT_TOKEN"])\\n')
            os.chmod(askpass_path, stat.S_IRWXU)
            env["GIT_ASKPASS"] = askpass_path
            env["GIT_TERMINAL_PROMPT"] = "0"
            env["METAMORPH_GIT_TOKEN"] = CFG["gitToken"]
        cmd = ["git", "clone", "--depth", "1"]
        if MODE != "voice":
            cmd.extend(["--recurse-submodules", "--shallow-submodules"])
        if CFG["repoRef"]:
            cmd.extend(["--branch", CFG["repoRef"]])
        cmd.extend([CFG["repoUrl"], str(repo_dir)])
        run_logged("git clone", cmd, env=env)
        if MODE == "voice":
            run_logged(
                "git submodule (seed-vc)",
                ["git", "-C", str(repo_dir), "submodule", "update", "--init", "--depth", "1", "vendor/seed-vc"],
                env=env,
            )
    finally:
        if askpass_path and os.path.exists(askpass_path):
            os.remove(askpass_path)
    return repo_dir

def run_setup(repo_dir: Path) -> None:
    setup_sh = repo_dir / "apps" / "engine-py" / "scripts" / "setup_gpu_vm.sh"
    cmd = ["bash", str(setup_sh), "--mode", MODE, "--port", str(PORT)]
    if CFG["joyomniWheelUrl"]:
        cmd.extend(["--joyomni-wheel-url", CFG["joyomniWheelUrl"]])
    if CFG["joyomniWheelUploadUrl"]:
        cmd.extend(["--joyomni-wheel-upload-url", CFG["joyomniWheelUploadUrl"]])
    if CFG["voiceModelsUrl"]:
        cmd.extend(["--voice-models-url", CFG["voiceModelsUrl"]])
    if CFG["voiceModelsUploadUrl"]:
        cmd.extend(["--voice-models-upload-url", CFG["voiceModelsUploadUrl"]])
    if CFG["venvCacheUrl"]:
        cmd.extend(["--venv-cache-url", CFG["venvCacheUrl"]])
    if CFG["venvCacheUploadUrl"]:
        cmd.extend(["--venv-cache-upload-url", CFG["venvCacheUploadUrl"]])
    env = os.environ.copy()
    if "HF_TOKEN" in CFG["env"] and CFG["env"]["HF_TOKEN"]:
        env["HF_TOKEN"] = CFG["env"]["HF_TOKEN"]
    run_logged("setup_gpu_vm.sh", cmd, env=env)

def start_engine() -> subprocess.Popen:
    venv_dir = Path.home() / "metamorph" / ".venv"
    env_file = venv_dir / f"engine-{MODE}.env"
    engine_env = os.environ.copy()
    if env_file.is_file():
        dump = subprocess.check_output(
            ["bash", "-lc", f"set -a && source '{env_file}' && env -0"],
        )
        for entry in dump.split(b"\\0"):
            if b"=" in entry:
                k, v = entry.split(b"=", 1)
                engine_env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    for k, v in CFG["env"].items():
        engine_env[str(k)] = str(v)
    engine_env["ENGINE_HOST"] = "0.0.0.0"
    engine_env["ENGINE_PORT"] = str(PORT)
    engine_env["PYTHONUNBUFFERED"] = "1"
    log(f"Starting metamorph-engine ({MODE} mode)...")
    log_f = open("/tmp/metamorph-engine.log", "wb")
    return subprocess.Popen(
        [str(venv_dir / "bin" / "metamorph-engine")],
        env=engine_env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

def tail_engine_log(proc: subprocess.Popen) -> None:
    log_path = Path("/tmp/metamorph-engine.log")
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            line = f.readline()
            if line:
                print(f"[engine] {line}", end="", flush=True)
                continue
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        for line in f:
            print(f"[engine] {line}", end="", flush=True)
    log(f"Engine process exited with code {proc.returncode}")

log(f"Colab bootstrap started (mode={MODE}, port={PORT})")
cf_bin = ensure_cloudflared()
tunnel_url = start_tunnel(cf_bin)
repo_dir = clone_repo()
run_setup(repo_dir)
engine_proc = start_engine()
print(f"METAMORPH_TUNNEL_URL={tunnel_url}", flush=True)
tail_engine_log(engine_proc)
`.trim();
}

function isCapacityHttpStatus(status: number, bodyText: string): boolean {
  if (status === 400 || status === 412 || status === 429) {
    return true;
  }
  const lower = bodyText.toLowerCase();
  return (
    lower.includes("resource_exhausted") ||
    lower.includes("failed_precondition") ||
    lower.includes("quota") ||
    lower.includes("capacity") ||
    lower.includes("no backends")
  );
}

function toWsBaseUrl(httpUrl: string): string {
  return httpUrl.replace(/\/+$/, "").replace(/^http(s?):\/\//i, "ws$1://");
}

function toRuntimeShortId(nameOrId: string): string {
  return nameOrId.startsWith("runtimes/") ? nameOrId.slice("runtimes/".length) : nameOrId;
}

function toRuntimeResourceName(nameOrId: string): string {
  return nameOrId.startsWith("runtimes/") ? nameOrId : `runtimes/${nameOrId}`;
}

function extractInstanceIdFromRuntimeName(runtimeName: string): string | null {
  if (!runtimeName.startsWith(METAMORPH_RESOURCE_PREFIX)) {
    return null;
  }
  const suffix = runtimeName.slice(METAMORPH_RESOURCE_PREFIX.length);
  return suffix === "" ? null : suffix;
}

async function runJupyterKernelSession(options: {
  readonly proxyUrl: string;
  readonly kernelId: string;
  readonly proxyToken: string;
  readonly code: string;
  readonly timeoutMs: number;
  readonly createWebSocket: (url: string) => WebSocket;
  readonly onLog: (stream: "stdout" | "stderr", line: string) => void;
  readonly onTunnelUrl: (tunnelUrl: string) => void;
  readonly signal: AbortSignal;
}): Promise<void> {
  const baseWs = toWsBaseUrl(options.proxyUrl).replace(/\/+$/, "");
  const sessionId = crypto.randomUUID();
  const msgId = crypto.randomUUID();
  const wsUrl =
    `${baseWs}/api/kernels/${encodeURIComponent(options.kernelId)}/channels` +
    `?session_id=${encodeURIComponent(sessionId)}` +
    `&colab-runtime-proxy-token=${encodeURIComponent(options.proxyToken)}`;

  if (options.signal.aborted) return;

  return await new Promise<void>((resolve, reject) => {
    let settled = false;
    let tunnelReceived = false;
    const lineBuffers: Record<"stdout" | "stderr", string> = { stdout: "", stderr: "" };
    const ws = options.createWebSocket(wsUrl);

    const emitTunnelIfPresent = (text: string) => {
      if (tunnelReceived) return;
      const match = text.match(/METAMORPH_TUNNEL_URL=(https:\/\/[^\s]+)/);
      if (match?.[1]) {
        tunnelReceived = true;
        clearTimeout(timer);
        options.onTunnelUrl(match[1]);
      }
    };

    const flushBuffers = () => {
      for (const streamName of ["stdout", "stderr"] as const) {
        const cleanLine = lineBuffers[streamName].replace(/\r+$/, "");
        lineBuffers[streamName] = "";
        if (cleanLine.length > 0) {
          options.onLog(streamName, cleanLine);
          emitTunnelIfPresent(cleanLine);
        }
      }
    };

    const finish = (cb: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      options.signal.removeEventListener("abort", onAbort);
      flushBuffers();
      try {
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
      } catch {
        // Ignore close errors during teardown.
      }
      cb();
    };

    const fail = (err: Error) => finish(() => reject(err));
    const done = () => finish(() => resolve());

    const onAbort = () => done();
    options.signal.addEventListener("abort", onAbort, { once: true });

    const timer = setTimeout(() => {
      if (!tunnelReceived) {
        fail(new Error(`Colab kernel bootstrap timed out after ${options.timeoutMs}ms`));
      }
    }, options.timeoutMs);

    ws.addEventListener("open", () => {
      ws.send(
        JSON.stringify({
          header: {
            msg_id: msgId,
            username: "metamorph",
            session: sessionId,
            msg_type: "execute_request",
            version: "5.3",
          },
          parent_header: {},
          metadata: {},
          content: {
            code: options.code,
            silent: false,
            store_history: false,
            user_expressions: {},
            allow_stdin: false,
            stop_on_error: true,
          },
          channel: "shell",
        }),
      );
    });

    ws.addEventListener("message", (event: MessageEvent) => {
      let msg: {
        readonly parent_header?: { readonly msg_id?: string };
        readonly msg_type?: string;
        readonly content?: {
          readonly name?: string;
          readonly text?: string;
          readonly status?: string;
          readonly ename?: string;
          readonly evalue?: string;
        };
      };
      try {
        const raw = typeof event.data === "string" ? event.data : String(event.data);
        msg = JSON.parse(raw) as typeof msg;
      } catch {
        return;
      }

      if (msg.parent_header?.msg_id && msg.parent_header.msg_id !== msgId) return;

      if (msg.msg_type === "stream" && typeof msg.content?.text === "string") {
        const streamName: "stdout" | "stderr" = msg.content.name === "stderr" ? "stderr" : "stdout";
        lineBuffers[streamName] += msg.content.text;
        const parts = lineBuffers[streamName].split("\n");
        lineBuffers[streamName] = parts.pop() ?? "";
        for (const rawLine of parts) {
          const cleanLine = rawLine.replace(/\r+$/, "");
          if (cleanLine.length > 0) {
            options.onLog(streamName, cleanLine);
            emitTunnelIfPresent(cleanLine);
          }
        }
        if (!tunnelReceived && lineBuffers[streamName].length > 0) {
          emitTunnelIfPresent(lineBuffers[streamName]);
        }
        return;
      }

      if (msg.msg_type === "error") {
        const errMsg = `Colab bootstrap failed (${msg.content?.ename ?? "KernelError"}: ${msg.content?.evalue ?? "Execution failed"})`;
        if (tunnelReceived) {
          options.onLog("stderr", errMsg);
          done();
        } else {
          fail(new Error(errMsg));
        }
        return;
      }

      if (msg.msg_type === "execute_reply") {
        if (msg.content?.status === "error") {
          const errMsg = `Colab bootstrap failed (${msg.content.ename ?? "KernelError"}: ${msg.content.evalue ?? "Execution failed"})`;
          if (tunnelReceived) {
            options.onLog("stderr", errMsg);
            done();
          } else {
            fail(new Error(errMsg));
          }
        } else if (tunnelReceived) {
          done();
        } else {
          fail(new Error("Colab bootstrap completed without emitting METAMORPH_TUNNEL_URL"));
        }
      }
    });

    ws.addEventListener("error", () => {
      if (tunnelReceived) {
        done();
      } else {
        fail(new Error("Colab kernel WebSocket connection error"));
      }
    });

    ws.addEventListener("close", () => {
      if (tunnelReceived) {
        done();
      } else {
        fail(new Error("Colab kernel WebSocket closed before tunnel URL was received"));
      }
    });
  });
}

/**
 * Creates a full-fledged Google Colab `GpuProvider` talking directly to the official
 * Colab REST API (`colaboratory.googleapis.com/v1beta`) and Jupyter kernel WebSocket.
 */
export const makeColabProvider = Effect.fn("ColabProvider.make")(function* (
  config: ColabProviderConfig,
) {
  const credentials = resolveColabCredentials(config);
  if (!credentials) {
    return yield* Effect.die(
      new Error("ColabProvider requires OAuth2 refresh credentials or ADC JSON."),
    );
  }

  const baseClient = yield* HttpClient.HttpClient;
  const apiBaseUrl = (config.apiBaseUrl ?? DEFAULT_COLAB_API_URL).replace(/\/+$/, "");
  const tokenUrl = (config.tokenUrl ?? DEFAULT_OAUTH_TOKEN_URL).trim();
  const pollIntervalMs = Math.max(50, config.operationPollIntervalMs ?? 2000);
  const operationTimeoutMs = Math.max(1000, config.operationTimeoutMs ?? 120_000);
  const bootstrapTimeoutMs = Math.max(1000, config.bootstrapTimeoutMs ?? 900_000);
  const createWebSocket = config.createWebSocket ?? ((url: string) => new WebSocket(url));

  let cachedToken: { accessToken: string; expiresAtMs: number } | null = null;
  const managed = new Map<string, ManagedColabRuntime>();

  const getAccessToken = Effect.fn("ColabProvider.getAccessToken")(function* () {
    const now = Date.now();
    if (cachedToken && now < cachedToken.expiresAtMs - 60_000) {
      return cachedToken.accessToken;
    }

    const body = new URLSearchParams({
      grant_type: "refresh_token",
      client_id: credentials.clientId,
      client_secret: credentials.clientSecret,
      refresh_token: credentials.refreshToken,
    }).toString();

    const resp = yield* HttpClientRequest.post(tokenUrl).pipe(
      HttpClientRequest.bodyText(body, "application/x-www-form-urlencoded"),
      baseClient.execute,
      Effect.mapError(mapProviderHttpError("colab", "Google OAuth token refresh")),
    );
    const parsed = yield* decodeProviderJson(
      "colab",
      "Google OAuth token refresh",
      resp,
      decodeTokenResponse,
    );

    const expiresInMs = Math.max(60, parsed.expires_in ?? 3600) * 1000;
    cachedToken = {
      accessToken: parsed.access_token,
      expiresAtMs: now + expiresInMs,
    };
    return cachedToken.accessToken;
  });

  const colabRequest = (req: HttpClientRequest.HttpClientRequest) =>
    Effect.gen(function* () {
      const token = yield* getAccessToken();
      return yield* req.pipe(
        HttpClientRequest.setHeader("authorization", `Bearer ${token}`),
        HttpClientRequest.setHeader("accept", "application/json"),
        baseClient.execute,
        Effect.mapError(mapProviderHttpError("colab", `Colab API ${req.method} ${req.url}`)),
      );
    });

  const pollOperation = Effect.fn("ColabProvider.pollOperation")(function* (
    initialOp: typeof ColabOperationSchema.Type,
    modality: Modality,
    quality: QualityTier,
  ) {
    let op = initialOp;
    const deadlineMs = Date.now() + operationTimeoutMs;
    while (!op.done) {
      if (!op.name) {
        return yield* new ProviderUnavailableError({
          provider: "colab",
          message: "Colab create operation did not return an operation name.",
          retryable: false,
        });
      }
      if (Date.now() >= deadlineMs) {
        return yield* new ProviderUnavailableError({
          provider: "colab",
          message: `Colab runtime operation '${op.name}' timed out after ${operationTimeoutMs}ms`,
          retryable: true,
        });
      }
      yield* Effect.sleep(pollIntervalMs);
      const opPath = op.name.startsWith("/") ? op.name : `/${op.name}`;
      const resp = yield* colabRequest(HttpClientRequest.get(`${apiBaseUrl}/v1${opPath}`));
      op = yield* decodeProviderJson("colab", `Colab GET ${opPath}`, resp, decodeOperation);
    }

    if (op.error) {
      const msg = op.error.message ?? `Colab operation failed (code=${String(op.error.code)})`;
      if (isCapacityHttpStatus(op.error.code === 8 ? 429 : 500, msg)) {
        return yield* new NoCapacityError({
          modality,
          quality,
          attemptedProviders: ["colab"],
          message: msg,
        });
      }
      return yield* new ProviderUnavailableError({
        provider: "colab",
        message: msg,
        retryable: true,
      });
    }

    return op;
  });

  const startBootstrap = Effect.fn("ColabProvider.startBootstrap")(function* (
    record: ManagedColabRuntime,
    proxyUrl: string,
    proxyToken: string,
    request: ProvisionRequest,
  ) {
    const mode = request.hardware.enableVideo ? "full" : "voice";
    const kernelUrl = `${proxyUrl.replace(/\/+$/, "")}/api/kernels`;

    const kernelResp = yield* HttpClientRequest.post(kernelUrl).pipe(
      HttpClientRequest.setHeader("x-colab-runtime-proxy-token", proxyToken),
      HttpClientRequest.bodyJsonUnsafe({ name: "python3" }),
      baseClient.execute,
      Effect.mapError(mapProviderHttpError("colab", "Colab POST /api/kernels")),
    );
    const kernel = yield* decodeProviderJson(
      "colab",
      "Colab POST /api/kernels",
      kernelResp,
      decodeKernelCreate,
    );

    let joyomniWheelUrl: string | undefined;
    let joyomniWheelUploadUrl: string | undefined;
    let voiceModelsUrl: string | undefined;
    let voiceModelsUploadUrl: string | undefined;
    let venvCacheUrl: string | undefined;
    let venvCacheUploadUrl: string | undefined;
    const engineEnv: Record<string, string> = { ...request.env };

    if (config.resolveCacheUrl) {
      const voiceRes = yield* config.resolveCacheUrl(
        "engine-cache/voice-models/v1.tar.gz",
        "application/gzip",
      );
      voiceModelsUrl = voiceRes.downloadUrl;
      voiceModelsUploadUrl = voiceRes.uploadUrl;

      const venvRes = yield* config.resolveCacheUrl(
        `engine-cache/venv/${mode}-py312-cu128-v1.tar.zst`,
        "application/zstd",
      );
      venvCacheUrl = venvRes.downloadUrl;
      venvCacheUploadUrl = venvRes.uploadUrl;

      if (mode === "full") {
        const wheelRes = yield* config.resolveCacheUrl(
          "engine-cache/wheels/joyomni_ops-sm120a-py312-cu128.whl",
          "application/octet-stream",
        );
        joyomniWheelUrl = wheelRes.downloadUrl;
        joyomniWheelUploadUrl = wheelRes.uploadUrl;

        if (!engineEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"]) {
          const compileRes = yield* config.resolveCacheUrl(
            "engine-cache/compile/colab-g4.tar.zst",
            "application/zstd",
          );
          if (compileRes.downloadUrl) {
            engineEnv["ENGINE_VIDEO_COMPILE_CACHE_URL"] = compileRes.downloadUrl;
          } else if (compileRes.uploadUrl) {
            engineEnv["ENGINE_VIDEO_COMPILE_CACHE_UPLOAD_URL"] = compileRes.uploadUrl;
          }
        }
      }
    }

    const bootstrapCode = buildColabBootstrapPython({
      mode,
      repoUrl: config.repoUrl,
      repoRef: config.repoRef,
      gitToken: config.gitToken,
      joyomniWheelUrl,
      joyomniWheelUploadUrl,
      voiceModelsUrl,
      voiceModelsUploadUrl,
      venvCacheUrl,
      venvCacheUploadUrl,
      env: engineEnv,
      port: 8000,
    });

    yield* Effect.tryPromise({
      try: (signal) =>
        runJupyterKernelSession({
          proxyUrl,
          kernelId: kernel.id,
          proxyToken,
          code: bootstrapCode,
          timeoutMs: bootstrapTimeoutMs,
          createWebSocket,
          signal,
          onLog: (stream, line) => {
            const formatted = `[colab:${record.instanceId}] ${line}`;
            Effect.runSync(
              stream === "stderr" ? Effect.logWarning(formatted) : Effect.logInfo(formatted),
            );
            config.onLog?.({
              instanceId: record.instanceId,
              runtimeName: record.runtimeName,
              stream,
              line,
            });
          },
          onTunnelUrl: (tunnelUrl) => {
            if (record.status === "terminated") return;
            record.status = "running";
            record.httpUrl = tunnelUrl.replace(/\/+$/, "");
            record.wsUrl = `${toWsBaseUrl(record.httpUrl)}/ws/session`;
            const elapsedS = ((Date.now() - record.createdAtMs) / 1000).toFixed(1);
            Effect.runSync(
              Effect.logInfo(
                `[colab:${record.instanceId}] Tunnel ready after ${elapsedS}s: ${record.httpUrl}`,
              ),
            );
          },
        }),
      catch: (cause) =>
        new ProviderUnavailableError({
          provider: "colab",
          message: cause instanceof Error ? cause.message : String(cause),
          retryable: true,
          cause,
        }),
    });
  });

  const provision: GpuProvider["provision"] = Effect.fn("ColabProvider.provision")(function* (
    request: ProvisionRequest,
  ) {
    const modality: Modality = request.hardware.enableVideo ? "video" : "voice";
    const accelerator = request.hardware.enableVideo ? "G4" : "T4";
    const runtimeId = buildColabRuntimeId(request.instanceId);
    const requestId = crypto.randomUUID();

    const createUrl =
      `${apiBaseUrl}/v1beta/runtimes` +
      `?runtimeId=${encodeURIComponent(runtimeId)}` +
      `&requestId=${encodeURIComponent(requestId)}`;

    const resp = yield* colabRequest(
      HttpClientRequest.post(createUrl).pipe(
        HttpClientRequest.bodyJsonUnsafe({
          runtimeSpec: {
            variant: "VARIANT_GPU",
            accelerator,
            shape: "SHAPE_STANDARD",
          },
        }),
      ),
    );

    if (resp.status < 200 || resp.status >= 300) {
      const text = yield* resp.text.pipe(Effect.orElseSucceed(() => ""));
      if (isCapacityHttpStatus(resp.status, text)) {
        return yield* new NoCapacityError({
          modality,
          quality: request.quality,
          attemptedProviders: ["colab"],
          message: `Colab ${accelerator} unavailable (HTTP ${resp.status}): ${text}`,
        });
      }
      return yield* new ProviderUnavailableError({
        provider: "colab",
        message: `Colab POST /v1beta/runtimes returned HTTP ${resp.status}: ${text}`,
        retryable: resp.status >= 500,
      });
    }

    const createJson = yield* resp.json.pipe(
      Effect.mapError(mapProviderHttpError("colab", "Colab runtime create JSON")),
    );

    let runtime: typeof ColabRuntimeSchema.Type | null = null;
    const maybeOp = yield* decodeOperation(createJson).pipe(Effect.option);
    if (maybeOp._tag === "Some" && (maybeOp.value.done !== undefined || maybeOp.value.name)) {
      const doneOp = yield* pollOperation(maybeOp.value, modality, request.quality);
      if (doneOp.response) {
        const parsedResp = yield* decodeRuntime(doneOp.response).pipe(Effect.option);
        if (parsedResp._tag === "Some") runtime = parsedResp.value;
      }
    } else {
      const directRuntime = yield* decodeRuntime(createJson).pipe(Effect.option);
      if (directRuntime._tag === "Some") runtime = directRuntime.value;
    }

    const runtimeName = runtime?.name ?? toRuntimeResourceName(runtimeId);
    if (!runtime?.connectionInfo) {
      const getResp = yield* colabRequest(
        HttpClientRequest.get(`${apiBaseUrl}/v1beta/${runtimeName}`),
      );
      if (getResp.status >= 200 && getResp.status < 300) {
        const getJson = yield* getResp.json.pipe(Effect.orElseSucceed(() => null));
        if (getJson !== null) {
          const parsedGet = yield* decodeRuntime(getJson).pipe(Effect.option);
          if (parsedGet._tag === "Some") runtime = parsedGet.value;
        }
      }
    }

    if (!runtime?.connectionInfo?.url || !runtime.connectionInfo.token) {
      return yield* new ProviderUnavailableError({
        provider: "colab",
        message: `Colab runtime '${runtimeName}' did not return connectionInfo`,
        retryable: true,
      });
    }

    const record: ManagedColabRuntime = {
      runtimeName,
      instanceId: request.instanceId,
      createdAtMs: Date.now(),
      status: "provisioning",
      httpUrl: null,
      wsUrl: null,
    };
    managed.set(runtimeName, record);
    yield* Effect.logInfo(
      `[colab:${request.instanceId}] Runtime '${runtimeName}' allocated (${accelerator}), starting bootstrap...`,
    );

    const bootstrapEffect = startBootstrap(
      record,
      runtime.connectionInfo.url,
      runtime.connectionInfo.token,
      request,
    ).pipe(
      Effect.catch((err) =>
        Effect.logError(`Colab bootstrap failed for '${runtimeName}': ${err.message}`).pipe(
          Effect.andThen(
            Effect.sync(() => {
              if (record.status !== "terminated") {
                record.status = "failed";
                record.reason = err.message;
              }
            }),
          ),
        ),
      ),
    );
    record.bootstrapFiber = yield* Effect.forkDetach(bootstrapEffect);

    return {
      provider: "colab",
      providerInstanceId: runtimeName,
      gpuType: accelerator === "G4" ? "Colab G4 (RTX PRO 6000)" : "Colab T4",
      hourlyRateUsd: null,
      httpUrl: null,
      wsUrl: null,
      tlsSupported: true,
    } satisfies ProvisionedInstance;
  });

  const getStatus: GpuProvider["getStatus"] = Effect.fn("ColabProvider.getStatus")(function* (
    providerInstanceId: string,
  ) {
    const runtimeName = toRuntimeResourceName(providerInstanceId);
    const local = managed.get(runtimeName);

    if (local && (local.status === "failed" || local.status === "terminated")) {
      return {
        status: local.status,
        httpUrl: null,
        wsUrl: null,
        tlsSupported: true,
        reason: local.reason,
      };
    }

    const resp = yield* colabRequest(HttpClientRequest.get(`${apiBaseUrl}/v1beta/${runtimeName}`));
    if (resp.status === 404) {
      if (local) {
        local.status = "terminated";
        if (local.bootstrapFiber) {
          yield* Fiber.interrupt(local.bootstrapFiber).pipe(Effect.ignore);
        }
      }
      return {
        status: "terminated" as const,
        httpUrl: null,
        wsUrl: null,
        tlsSupported: true,
        reason: "not_found",
      };
    }
    if (resp.status < 200 || resp.status >= 300) {
      return yield* new ProviderUnavailableError({
        provider: "colab",
        message: `Colab GET /v1beta/${runtimeName} returned HTTP ${resp.status}`,
        retryable: resp.status === 429 || resp.status >= 500,
      });
    }

    if (local?.status === "running" && local.httpUrl && local.wsUrl) {
      return {
        status: "running" as const,
        httpUrl: local.httpUrl,
        wsUrl: local.wsUrl,
        tlsSupported: true,
      };
    }

    return {
      status: "provisioning" as const,
      httpUrl: null,
      wsUrl: null,
      tlsSupported: true,
    };
  });

  const terminate: GpuProvider["terminate"] = Effect.fn("ColabProvider.terminate")(function* (
    providerInstanceId: string,
  ) {
    const runtimeName = toRuntimeResourceName(providerInstanceId);
    const local = managed.get(runtimeName);
    if (local) {
      local.status = "terminated";
      if (local.bootstrapFiber) {
        yield* Fiber.interrupt(local.bootstrapFiber).pipe(Effect.ignore);
      }
      managed.delete(runtimeName);
    }

    const shortId = toRuntimeShortId(runtimeName);
    const resp = yield* colabRequest(
      HttpClientRequest.delete(`${apiBaseUrl}/v1beta/runtimes/${encodeURIComponent(shortId)}`),
    );
    if (resp.status === 404 || (resp.status >= 200 && resp.status < 300)) {
      return;
    }
    return yield* new ProviderUnavailableError({
      provider: "colab",
      message: `Colab DELETE /v1beta/runtimes/${shortId} returned HTTP ${resp.status}`,
      retryable: resp.status === 429 || resp.status >= 500,
    });
  });

  const listManaged: GpuProvider["listManaged"] = Effect.gen(function* () {
    const resp = yield* colabRequest(HttpClientRequest.get(`${apiBaseUrl}/v1beta/runtimes`));
    const parsed = yield* decodeProviderJson(
      "colab",
      "Colab GET /v1beta/runtimes",
      resp,
      decodeListRuntimes,
    );

    const result: Array<ManagedProviderInstance> = [];
    for (const rt of parsed.runtimes ?? []) {
      const instanceId = extractInstanceIdFromRuntimeName(rt.name);
      if (instanceId === null) continue;
      const local = managed.get(rt.name);
      result.push({
        provider: "colab",
        providerInstanceId: rt.name,
        instanceId: local?.instanceId ?? instanceId,
        status: local?.status ?? "running",
        createdAtMs: local?.createdAtMs ?? null,
      });
    }
    return result;
  }).pipe(Effect.withSpan("ColabProvider.listManaged"));

  return {
    name: "colab",
    provision,
    getStatus,
    terminate,
    listManaged,
  } satisfies GpuProvider;
});
