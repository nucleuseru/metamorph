import { randomUUID } from "node:crypto";

import { Clock, Context, Data, Effect, Layer, Result } from "effect";

const XSSI_PREFIX = ")]}'\n";
const DEFAULT_COLAB_DOMAIN = "https://colab.research.google.com";
const DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token";

/**
 * Standard Google Cloud SDK / Colab OAuth2 public client credentials used by
 * `gcloud auth application-default login` and Google Colab tooling. Users can
 * override these with `COLAB_OAUTH_CLIENT_ID` / `COLAB_OAUTH_CLIENT_SECRET`.
 */
const DEFAULT_COLAB_OAUTH_CLIENT_ID =
  "764086051850-6qr4p6gpi6hn506pt8ejuq83di341hur.apps.googleusercontent.com";
const DEFAULT_COLAB_OAUTH_CLIENT_SECRET = "d-FL95Q19q7MQmFpd7hHD0Ty";

const COLAB_CLIENT_AGENT = "colab-cli";

class ColabApiError extends Data.TaggedError("ColabApiError")<{
  readonly message: string;
  readonly status?: number | undefined;
  readonly cause?: unknown;
}> {}

interface ColabRuntimeProxyInfo {
  readonly token: string;
  readonly tokenExpiresInSeconds: number;
  readonly url: string;
}

export interface ColabAssignment {
  readonly endpoint: string;
  readonly accelerator: string;
  readonly runtimeProxyInfo: ColabRuntimeProxyInfo;
}

interface ColabKernelInfo {
  readonly id: string;
  readonly name?: string | undefined;
  readonly executionState?: string | undefined;
}

interface ColabExecutionResult {
  readonly stdout: string;
  readonly stderr: string;
}

interface ColabApiClientConfig {
  readonly refreshToken: string;
  readonly clientId?: string | undefined;
  readonly clientSecret?: string | undefined;
  readonly tokenUri?: string | undefined;
  readonly colabDomain?: string | undefined;
  readonly requestTimeoutMs?: number | undefined;
}

export interface ColabApiClientShape {
  readonly listAssignments: () => Effect.Effect<ReadonlyArray<ColabAssignment>, ColabApiError>;
  readonly assignRuntime: (options: {
    readonly notebookHash: string;
    readonly accelerator: string;
    readonly variant?: "GPU" | "TPU" | "DEFAULT" | undefined;
    readonly highMem?: boolean | undefined;
  }) => Effect.Effect<ColabAssignment, ColabApiError>;
  readonly unassignRuntime: (endpoint: string) => Effect.Effect<void, ColabApiError>;
  readonly startKernel: (
    proxyUrl: string,
    proxyToken: string,
  ) => Effect.Effect<ColabKernelInfo, ColabApiError>;
  readonly listKernels: (
    proxyUrl: string,
    proxyToken: string,
  ) => Effect.Effect<ReadonlyArray<ColabKernelInfo>, ColabApiError>;
  readonly executeCode: (options: {
    readonly proxyUrl: string;
    readonly proxyToken: string;
    readonly kernelId: string;
    readonly code: string;
    readonly timeoutMs?: number | undefined;
  }) => Effect.Effect<ColabExecutionResult, ColabApiError>;
}

/** Matches Google Colab's web-safe base64-like notebook hash encoding. */
export const uuidToColabNbh = (uuid: string): string => {
  const transformed = uuid.replaceAll("-", "_");
  const padLen = Math.max(0, 44 - uuid.length);
  return transformed + ".".repeat(padLen);
};

const stripXssiPrefix = (body: string): string =>
  body.startsWith(XSSI_PREFIX) ? body.slice(XSSI_PREFIX.length) : body;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

const parseRuntimeProxyInfo = (raw: unknown): ColabRuntimeProxyInfo | null => {
  if (!isRecord(raw)) return null;
  if (typeof raw["token"] !== "string" || typeof raw["url"] !== "string") return null;
  const ttl =
    typeof raw["tokenExpiresInSeconds"] === "number" ? raw["tokenExpiresInSeconds"] : 3600;
  return {
    token: raw["token"],
    tokenExpiresInSeconds: ttl,
    url: raw["url"],
  };
};

const parseAssignment = (raw: unknown, fallbackAccelerator = "T4"): ColabAssignment | null => {
  if (!isRecord(raw)) return null;
  if (typeof raw["endpoint"] !== "string") return null;
  const proxy = parseRuntimeProxyInfo(raw["runtimeProxyInfo"]);
  if (!proxy) return null;
  const accelerator =
    typeof raw["accelerator"] === "string" ? raw["accelerator"] : fallbackAccelerator;
  return {
    endpoint: raw["endpoint"],
    accelerator,
    runtimeProxyInfo: proxy,
  };
};

interface NodeWebSocketInit {
  readonly headers?: Record<string, string>;
}

type NodeWebSocketCtor = new (url: string, options?: NodeWebSocketInit) => WebSocket;

const openWebSocketWithHeaders = (url: string, headers: Record<string, string>): WebSocket => {
  const Ctor = WebSocket as unknown as NodeWebSocketCtor;
  return new Ctor(url, { headers });
};

const buildAssignQuery = (options: {
  readonly notebookHash: string;
  readonly accelerator: string;
  readonly variant?: "GPU" | "TPU" | "DEFAULT" | undefined;
  readonly highMem?: boolean | undefined;
}): Record<string, string> => {
  const query: Record<string, string> = {
    nbh: uuidToColabNbh(options.notebookHash),
    variant: options.variant ?? "GPU",
    accelerator: options.accelerator,
  };
  if (options.highMem) {
    query["shape"] = "hm";
  }
  return query;
};

/**
 * Pure TypeScript client for Google Colab's REST assignment API and Jupyter
 * runtime proxy WebSocket API, authenticated directly via an OAuth2 refresh token.
 */
export const makeColabApiClient = (config: ColabApiClientConfig): ColabApiClientShape => {
  const clientId = config.clientId?.trim() || DEFAULT_COLAB_OAUTH_CLIENT_ID;
  const clientSecret = config.clientSecret?.trim() || DEFAULT_COLAB_OAUTH_CLIENT_SECRET;
  const tokenUri = (config.tokenUri?.trim() || DEFAULT_TOKEN_URI).replace(/\/$/, "");
  const colabDomain = (config.colabDomain?.trim() || DEFAULT_COLAB_DOMAIN).replace(/\/$/, "");
  const requestTimeoutMs = config.requestTimeoutMs ?? 60_000;

  let cachedToken: { accessToken: string; expiresAtMs: number } | null = null;

  const refreshAccessToken = (forceRefresh = false): Effect.Effect<string, ColabApiError> =>
    Effect.gen(function* () {
      const nowMs = yield* Clock.currentTimeMillis;
      if (!forceRefresh && cachedToken && nowMs < cachedToken.expiresAtMs) {
        return cachedToken.accessToken;
      }

      const body = new URLSearchParams({
        grant_type: "refresh_token",
        refresh_token: config.refreshToken,
        client_id: clientId,
        client_secret: clientSecret,
      });

      const res = yield* Effect.tryPromise({
        try: () =>
          fetch(tokenUri, {
            method: "POST",
            headers: {
              "Content-Type": "application/x-www-form-urlencoded",
              Accept: "application/json",
            },
            body: body.toString(),
            signal: AbortSignal.timeout(requestTimeoutMs),
          }),
        catch: (cause) =>
          new ColabApiError({
            message: `Google OAuth2 token refresh network error: ${cause instanceof Error ? cause.message : String(cause)}`,
            cause,
          }),
      });

      const text = yield* Effect.tryPromise({
        try: () => res.text(),
        catch: (cause) =>
          new ColabApiError({
            message: "Failed reading Google OAuth2 token refresh response",
            cause,
          }),
      });

      if (!res.ok) {
        return yield* new ColabApiError({
          message: `Google OAuth2 token refresh failed (${res.status}): ${text.slice(0, 300)}`,
          status: res.status,
        });
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch (cause) {
        return yield* new ColabApiError({
          message: "Google OAuth2 token refresh returned invalid JSON",
          cause,
        });
      }

      if (!isRecord(parsed) || typeof parsed["access_token"] !== "string") {
        return yield* new ColabApiError({
          message: "Google OAuth2 token refresh response missing access_token",
        });
      }

      const expiresIn = typeof parsed["expires_in"] === "number" ? parsed["expires_in"] : 3600;
      const safeTtlMs = Math.max(30, expiresIn - 60) * 1000;
      cachedToken = {
        accessToken: parsed["access_token"],
        expiresAtMs: nowMs + safeTtlMs,
      };
      return cachedToken.accessToken;
    });

  const issueColabRequest = (options: {
    readonly path: string;
    readonly method?: "GET" | "POST" | undefined;
    readonly query?: Record<string, string> | undefined;
    readonly headers?: Record<string, string> | undefined;
    readonly allowNotFound?: boolean | undefined;
  }): Effect.Effect<{ readonly status: number; readonly json: unknown }, ColabApiError> =>
    Effect.gen(function* () {
      const method = options.method ?? "GET";
      const url = new URL(options.path, `${colabDomain}/`);
      url.searchParams.set("authuser", "0");
      if (options.query) {
        for (const [k, v] of Object.entries(options.query)) {
          url.searchParams.set(k, v);
        }
      }

      const attempt = (forceRefresh: boolean) =>
        Effect.gen(function* () {
          const token = yield* refreshAccessToken(forceRefresh);
          const headers: Record<string, string> = {
            Accept: "application/json",
            Authorization: `Bearer ${token}`,
            "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
            ...options.headers,
          };
          const init: RequestInit = {
            method,
            headers,
            signal: AbortSignal.timeout(requestTimeoutMs),
            // Google frontend edges reject body-less POSTs with 411 Length Required.
            ...(method === "POST" ? { body: "{}" } : {}),
          };

          const res = yield* Effect.tryPromise({
            try: () => fetch(url, init),
            catch: (cause) =>
              new ColabApiError({
                message: `Colab API ${method} ${url.pathname} failed: ${cause instanceof Error ? cause.message : String(cause)}`,
                cause,
              }),
          });
          const rawText = yield* Effect.tryPromise({
            try: () => res.text(),
            catch: (cause) =>
              new ColabApiError({
                message: `Failed reading Colab API response for ${method} ${url.pathname}`,
                cause,
              }),
          });
          return { status: res.status, ok: res.ok, rawText };
        });

      let response = yield* attempt(false);
      if (response.status === 401) {
        response = yield* attempt(true);
      }

      if (response.status === 404 && options.allowNotFound) {
        return { status: 404, json: null };
      }

      if (!response.ok) {
        return yield* new ColabApiError({
          message: `Colab API ${method} ${url.pathname} returned ${response.status}: ${response.rawText.slice(0, 300)}`,
          status: response.status,
        });
      }

      const stripped = stripXssiPrefix(response.rawText).trim();
      if (!stripped) {
        return { status: response.status, json: null };
      }
      try {
        return { status: response.status, json: JSON.parse(stripped) as unknown };
      } catch (cause) {
        return yield* new ColabApiError({
          message: `Colab API ${method} ${url.pathname} returned malformed JSON`,
          status: response.status,
          cause,
        });
      }
    });

  return {
    listAssignments: () =>
      Effect.gen(function* () {
        const { json } = yield* issueColabRequest({ path: "/tun/m/assignments", method: "GET" });
        if (!isRecord(json) || !Array.isArray(json["assignments"])) {
          return [];
        }
        const results: Array<ColabAssignment> = [];
        for (const item of json["assignments"]) {
          const parsed = parseAssignment(item);
          if (parsed) results.push(parsed);
        }
        return results;
      }),

    assignRuntime: (options) =>
      Effect.gen(function* () {
        const query = buildAssignQuery(options);

        const firstGet = yield* issueColabRequest({
          path: "/tun/m/assign",
          method: "GET",
          query,
        });
        const existing = parseAssignment(firstGet.json, options.accelerator);
        if (existing) {
          return existing;
        }

        let xsrfToken =
          isRecord(firstGet.json) && typeof firstGet.json["token"] === "string"
            ? firstGet.json["token"]
            : null;
        if (!xsrfToken) {
          return yield* new ColabApiError({
            message: "Colab /tun/m/assign GET did not return an XSRF token or assignment",
          });
        }

        const maxRetries = 2;
        for (let attempt = 0; attempt <= maxRetries; attempt++) {
          const postResult = yield* issueColabRequest({
            path: "/tun/m/assign",
            method: "POST",
            query,
            headers: { "X-Goog-Colab-Token": xsrfToken },
          }).pipe(Effect.result);

          if (Result.isSuccess(postResult)) {
            const assigned = parseAssignment(postResult.success.json, options.accelerator);
            if (!assigned) {
              return yield* new ColabApiError({
                message: "Colab /tun/m/assign POST response missing endpoint or runtimeProxyInfo",
              });
            }
            return assigned;
          }

          const err = postResult.failure;
          const retryable = err.status === 502 || err.status === 503 || err.status === 504;
          if (!retryable || attempt >= maxRetries) {
            return yield* err;
          }

          yield* Effect.sleep(`${(attempt + 1) * 3} seconds`);
          const reconcileGet = yield* issueColabRequest({
            path: "/tun/m/assign",
            method: "GET",
            query,
          });
          const reconciled = parseAssignment(reconcileGet.json, options.accelerator);
          if (reconciled) {
            return reconciled;
          }
          if (isRecord(reconcileGet.json) && typeof reconcileGet.json["token"] === "string") {
            xsrfToken = reconcileGet.json["token"];
          }
        }

        return yield* new ColabApiError({ message: "Exhausted Colab /tun/m/assign retries" });
      }),

    unassignRuntime: (endpoint) =>
      Effect.gen(function* () {
        const path = `/tun/m/unassign/${encodeURIComponent(endpoint)}`;
        const getRes = yield* issueColabRequest({
          path,
          method: "GET",
          allowNotFound: true,
        });
        if (getRes.status === 404) {
          return;
        }
        const xsrfToken =
          isRecord(getRes.json) && typeof getRes.json["token"] === "string"
            ? getRes.json["token"]
            : null;
        if (!xsrfToken) {
          return yield* new ColabApiError({
            message: `Colab ${path} GET did not return an XSRF token`,
          });
        }
        yield* issueColabRequest({
          path,
          method: "POST",
          headers: { "X-Goog-Colab-Token": xsrfToken },
          allowNotFound: true,
        });
      }),

    startKernel: (proxyUrl, proxyToken) =>
      Effect.gen(function* () {
        const base = proxyUrl.replace(/\/$/, "");
        const res = yield* Effect.tryPromise({
          try: () =>
            fetch(`${base}/api/kernels`, {
              method: "POST",
              headers: {
                Accept: "application/json",
                "Content-Type": "application/json",
                Authorization: `Bearer ${proxyToken}`,
                "X-Colab-Runtime-Proxy-Token": proxyToken,
                "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
              },
              body: JSON.stringify({ name: "python3" }),
              signal: AbortSignal.timeout(requestTimeoutMs),
            }),
          catch: (cause) =>
            new ColabApiError({
              message: `Failed starting Colab kernel: ${cause instanceof Error ? cause.message : String(cause)}`,
              cause,
            }),
        });
        const text = yield* Effect.tryPromise({
          try: () => res.text(),
          catch: (cause) =>
            new ColabApiError({ message: "Failed reading Colab kernel response", cause }),
        });
        if (!res.ok) {
          return yield* new ColabApiError({
            message: `Colab POST /api/kernels returned ${res.status}: ${text.slice(0, 300)}`,
            status: res.status,
          });
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(text);
        } catch (cause) {
          return yield* new ColabApiError({
            message: "Colab POST /api/kernels returned invalid JSON",
            cause,
          });
        }
        if (!isRecord(parsed) || typeof parsed["id"] !== "string") {
          return yield* new ColabApiError({
            message: "Colab POST /api/kernels response missing kernel id",
          });
        }
        return {
          id: parsed["id"],
          name: typeof parsed["name"] === "string" ? parsed["name"] : undefined,
          executionState:
            typeof parsed["execution_state"] === "string" ? parsed["execution_state"] : undefined,
        };
      }),

    listKernels: (proxyUrl, proxyToken) =>
      Effect.gen(function* () {
        const base = proxyUrl.replace(/\/$/, "");
        const res = yield* Effect.tryPromise({
          try: () =>
            fetch(`${base}/api/kernels`, {
              method: "GET",
              headers: {
                Accept: "application/json",
                Authorization: `Bearer ${proxyToken}`,
                "X-Colab-Runtime-Proxy-Token": proxyToken,
                "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
              },
              signal: AbortSignal.timeout(15_000),
            }),
          catch: (cause) =>
            new ColabApiError({
              message: `Failed listing Colab kernels: ${cause instanceof Error ? cause.message : String(cause)}`,
              cause,
            }),
        });
        const text = yield* Effect.tryPromise({
          try: () => res.text(),
          catch: (cause) =>
            new ColabApiError({ message: "Failed reading Colab kernels list", cause }),
        });
        if (!res.ok) {
          return yield* new ColabApiError({
            message: `Colab GET /api/kernels returned ${res.status}: ${text.slice(0, 300)}`,
            status: res.status,
          });
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(text);
        } catch (cause) {
          return yield* new ColabApiError({
            message: "Colab GET /api/kernels returned invalid JSON",
            cause,
          });
        }
        if (!Array.isArray(parsed)) return [];
        const kernels: Array<ColabKernelInfo> = [];
        for (const item of parsed) {
          if (isRecord(item) && typeof item["id"] === "string") {
            kernels.push({
              id: item["id"],
              name: typeof item["name"] === "string" ? item["name"] : undefined,
              executionState:
                typeof item["execution_state"] === "string" ? item["execution_state"] : undefined,
            });
          }
        }
        return kernels;
      }),

    executeCode: ({ proxyUrl, proxyToken, kernelId, code, timeoutMs = 45_000 }) =>
      Effect.callback<ColabExecutionResult, ColabApiError>((resume) => {
        const sessionId = randomUUID();
        const msgId = randomUUID();
        const wsBase = proxyUrl.replace(/\/$/, "").replace(/^http/i, "ws");
        const wsUrl = new URL(`${wsBase}/api/kernels/${encodeURIComponent(kernelId)}/channels`);
        wsUrl.searchParams.set("session_id", sessionId);
        wsUrl.searchParams.set("token", proxyToken);
        wsUrl.searchParams.set("colab-runtime-proxy-token", proxyToken);

        let settled = false;
        let stdout = "";
        let stderr = "";
        let errorMsg: string | null = null;

        const ws = openWebSocketWithHeaders(wsUrl.toString(), {
          "X-Colab-Runtime-Proxy-Token": proxyToken,
          "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
        });

        const finish = (outcome: Effect.Effect<ColabExecutionResult, ColabApiError>) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          try {
            ws.close();
          } catch {
            // ignore close error
          }
          resume(outcome);
        };

        const timer = setTimeout(() => {
          finish(
            Effect.fail(
              new ColabApiError({
                message: `Timed out after ${timeoutMs}ms waiting for Colab kernel execution`,
              }),
            ),
          );
        }, timeoutMs);

        ws.addEventListener("open", () => {
          const payload = {
            header: {
              msg_id: msgId,
              username: "metamorph",
              session: sessionId,
              date: new Date().toISOString(),
              msg_type: "execute_request",
              version: "5.3",
            },
            parent_header: {},
            metadata: {},
            content: {
              code,
              silent: false,
              store_history: false,
              user_expressions: {},
              allow_stdin: false,
              stop_on_error: true,
            },
            buffers: [],
            channel: "shell",
          };
          ws.send(JSON.stringify(payload));
        });

        ws.addEventListener("message", (event) => {
          if (typeof event.data !== "string") return;
          let msg: unknown;
          try {
            msg = JSON.parse(event.data);
          } catch {
            return;
          }
          if (!isRecord(msg)) return;
          const header = isRecord(msg["header"]) ? msg["header"] : null;
          const parentHeader = isRecord(msg["parent_header"]) ? msg["parent_header"] : null;
          const content = isRecord(msg["content"]) ? msg["content"] : null;
          const msgType =
            (typeof msg["msg_type"] === "string" ? msg["msg_type"] : null) ??
            (header && typeof header["msg_type"] === "string" ? header["msg_type"] : null);
          const parentId =
            parentHeader && typeof parentHeader["msg_id"] === "string"
              ? parentHeader["msg_id"]
              : null;

          if (msgType === "status" && content) {
            const state = content["execution_state"];
            if (state === "dead" || state === "restarting") {
              finish(
                Effect.fail(
                  new ColabApiError({
                    message: `Colab kernel entered '${String(state)}' state before bootstrap finished`,
                  }),
                ),
              );
              return;
            }
          }

          if (parentId !== msgId) return;

          if (msgType === "stream" && content && typeof content["text"] === "string") {
            if (content["name"] === "stderr") {
              stderr += content["text"];
            } else {
              stdout += content["text"];
            }
          } else if (msgType === "error" && content) {
            const ename = typeof content["ename"] === "string" ? content["ename"] : "Error";
            const evalue = typeof content["evalue"] === "string" ? content["evalue"] : "";
            errorMsg = `${ename}: ${evalue}`.trim();
          } else if (msgType === "status" && content && content["execution_state"] === "idle") {
            if (errorMsg) {
              finish(
                Effect.fail(
                  new ColabApiError({
                    message: `Colab kernel bootstrap failed: ${errorMsg}`,
                  }),
                ),
              );
            } else {
              finish(Effect.succeed({ stdout, stderr }));
            }
          }
        });

        ws.addEventListener("error", () => {
          finish(
            Effect.fail(
              new ColabApiError({
                message: "Colab kernel WebSocket connection failed",
              }),
            ),
          );
        });

        ws.addEventListener("close", (event) => {
          if (!settled) {
            finish(
              Effect.fail(
                new ColabApiError({
                  message: `Colab kernel WebSocket closed prematurely (code=${event.code})`,
                }),
              ),
            );
          }
        });

        return Effect.sync(() => {
          settled = true;
          clearTimeout(timer);
          try {
            ws.close();
          } catch {
            // ignore
          }
        });
      }),
  };
};

export class ColabApiClient extends Context.Service<ColabApiClient, ColabApiClientShape>()(
  "@metamorph/api/offline/ColabApiClient",
) {
  static readonly layerFromConfig = (config: ColabApiClientConfig) =>
    Layer.succeed(ColabApiClient, makeColabApiClient(config));
}
