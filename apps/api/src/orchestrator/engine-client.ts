import {
  EngineConfigUpdateResponse,
  EngineReadyResponse,
  EngineSessionStatusResponse,
  EngineShutdownResponse,
  WebRtcAnswerResponse,
  WebRtcIceRestartResponse,
  WebRtcOkResponse,
  type SessionConfigPatch,
  type WebRtcIceCandidateRequest,
  type WebRtcIceRestartRequest,
  type WebRtcOfferRequest,
} from "@metamorph/shared";
import { Context, type Duration, Effect, Layer, Option, Schema } from "effect";
import { HttpClient, HttpClientRequest } from "effect/http";

import { EngineClientError } from "./errors.ts";

export interface EngineClientShape {
  readonly ready: (
    baseUrl: string,
    instanceId: string,
  ) => Effect.Effect<
    { readonly ready: boolean; readonly response: EngineReadyResponse },
    EngineClientError
  >;
  readonly getStatus: (
    baseUrl: string,
    instanceId: string,
    token: string,
  ) => Effect.Effect<EngineSessionStatusResponse, EngineClientError>;
  readonly updateConfig: (
    baseUrl: string,
    instanceId: string,
    token: string,
    patch: SessionConfigPatch,
  ) => Effect.Effect<EngineConfigUpdateResponse, EngineClientError>;
  readonly shutdown: (
    baseUrl: string,
    instanceId: string,
    token: string,
  ) => Effect.Effect<EngineShutdownResponse, EngineClientError>;
  readonly webrtcOffer: (
    baseUrl: string,
    instanceId: string,
    token: string,
    body: WebRtcOfferRequest,
  ) => Effect.Effect<WebRtcAnswerResponse, EngineClientError>;
  readonly webrtcIce: (
    baseUrl: string,
    instanceId: string,
    token: string,
    body: WebRtcIceCandidateRequest,
  ) => Effect.Effect<WebRtcOkResponse, EngineClientError>;
  readonly webrtcIceRestart: (
    baseUrl: string,
    instanceId: string,
    token: string,
    body: WebRtcIceRestartRequest,
  ) => Effect.Effect<WebRtcIceRestartResponse, EngineClientError>;
  readonly webrtcClose: (
    baseUrl: string,
    instanceId: string,
    token: string,
    peerId: string,
  ) => Effect.Effect<WebRtcOkResponse, EngineClientError>;
}

const decodeReady = Schema.decodeUnknownEffect(EngineReadyResponse);
const decodeStatus = Schema.decodeUnknownEffect(EngineSessionStatusResponse);
const decodeConfigUpdate = Schema.decodeUnknownEffect(EngineConfigUpdateResponse);
const decodeShutdown = Schema.decodeUnknownEffect(EngineShutdownResponse);
const decodeWebRtcAnswer = Schema.decodeUnknownEffect(WebRtcAnswerResponse);
const decodeWebRtcIceRestart = Schema.decodeUnknownEffect(WebRtcIceRestartResponse);
const decodeWebRtcOk = Schema.decodeUnknownEffect(WebRtcOkResponse);

const formatSchemaError = (cause: Schema.SchemaError): string => cause.issue.toString();

const decodeJsonResponse = <A>(
  instanceId: string,
  path: string,
  decode: (input: unknown) => Effect.Effect<A, Schema.SchemaError>,
) =>
  Effect.fnUntraced(function* (
    response: import("effect/http/HttpClientResponse").HttpClientResponse,
  ) {
    if (response.status < 200 || response.status >= 300) {
      const text = yield* response.text.pipe(Effect.orElseSucceed(() => ""));
      return yield* new EngineClientError({
        instanceId,
        status: response.status,
        message: `Engine ${path} returned HTTP ${response.status}${text ? `: ${text}` : ""}`,
      });
    }
    const json = yield* response.json.pipe(
      Effect.mapError(
        (cause) =>
          new EngineClientError({
            instanceId,
            status: response.status,
            message: `Invalid JSON from engine ${path}`,
            cause,
          }),
      ),
    );
    return yield* decode(json).pipe(
      Effect.mapError(
        (cause) =>
          new EngineClientError({
            instanceId,
            status: response.status,
            message: `Unexpected payload from engine ${path}: ${formatSchemaError(cause)}`,
            cause,
          }),
      ),
    );
  });

export class EngineClient extends Context.Service<EngineClient, EngineClientShape>()(
  "@metamorph/api/orchestrator/EngineClient",
) {
  static readonly layer = Layer.effect(
    EngineClient,
    Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient;

      const execute = Effect.fnUntraced(function* (
        instanceId: string,
        path: string,
        req: HttpClientRequest.HttpClientRequest,
        timeout?: Duration.Input,
      ) {
        const eff = http.execute(req).pipe(
          Effect.mapError(
            (cause) =>
              new EngineClientError({
                instanceId,
                message: `Engine request ${path} failed: ${cause.message}`,
                cause,
              }),
          ),
        );
        if (timeout === undefined) {
          return yield* eff;
        }
        const maybe = yield* eff.pipe(Effect.timeoutOption(timeout));
        if (Option.isNone(maybe)) {
          return yield* new EngineClientError({
            instanceId,
            message: `Engine request ${path} timed out`,
          });
        }
        return maybe.value;
      });

      const ready: EngineClientShape["ready"] = Effect.fn("EngineClient.ready")(function* (
        baseUrl: string,
        instanceId: string,
      ) {
        const clean = baseUrl.replace(/\/+$/, "");
        const resp = yield* execute(
          instanceId,
          "/ready",
          HttpClientRequest.get(`${clean}/ready`),
          "5 seconds",
        );
        if (resp.status !== 200 && resp.status !== 503) {
          const text = yield* resp.text.pipe(Effect.orElseSucceed(() => ""));
          return yield* new EngineClientError({
            instanceId,
            status: resp.status,
            message: `Engine /ready returned HTTP ${resp.status}${text ? `: ${text}` : ""}`,
          });
        }
        const json = yield* resp.json.pipe(
          Effect.mapError(
            (cause) =>
              new EngineClientError({
                instanceId,
                status: resp.status,
                message: "Invalid JSON from engine /ready",
                cause,
              }),
          ),
        );
        const parsed = yield* decodeReady(json).pipe(
          Effect.mapError(
            (cause) =>
              new EngineClientError({
                instanceId,
                status: resp.status,
                message: `Invalid /ready schema: ${formatSchemaError(cause)}`,
                cause,
              }),
          ),
        );
        return {
          ready: resp.status === 200 && parsed.status === "ready",
          response: parsed,
        };
      });

      const getStatus: EngineClientShape["getStatus"] = Effect.fn("EngineClient.getStatus")(
        function* (baseUrl: string, instanceId: string, token: string) {
          const clean = baseUrl.replace(/\/+$/, "");
          const req = HttpClientRequest.get(`${clean}/session/status`).pipe(
            HttpClientRequest.bearerToken(token),
            HttpClientRequest.acceptJson,
          );
          const resp = yield* execute(instanceId, "/session/status", req, "10 seconds");
          return yield* decodeJsonResponse(instanceId, "/session/status", decodeStatus)(resp);
        },
      );

      const updateConfig: EngineClientShape["updateConfig"] = Effect.fn(
        "EngineClient.updateConfig",
      )(function* (baseUrl: string, instanceId: string, token: string, patch: SessionConfigPatch) {
        const clean = baseUrl.replace(/\/+$/, "");
        const req = HttpClientRequest.post(`${clean}/session/config`).pipe(
          HttpClientRequest.bearerToken(token),
          HttpClientRequest.acceptJson,
          HttpClientRequest.bodyJsonUnsafe(patch),
        );
        const resp = yield* execute(instanceId, "/session/config", req, "10 seconds");
        return yield* decodeJsonResponse(instanceId, "/session/config", decodeConfigUpdate)(resp);
      });

      const shutdown: EngineClientShape["shutdown"] = Effect.fn("EngineClient.shutdown")(function* (
        baseUrl: string,
        instanceId: string,
        token: string,
      ) {
        const clean = baseUrl.replace(/\/+$/, "");
        const req = HttpClientRequest.post(`${clean}/session/shutdown`).pipe(
          HttpClientRequest.bearerToken(token),
          HttpClientRequest.acceptJson,
        );
        const resp = yield* execute(instanceId, "/session/shutdown", req, "10 seconds");
        return yield* decodeJsonResponse(instanceId, "/session/shutdown", decodeShutdown)(resp);
      });

      const webrtcOffer: EngineClientShape["webrtcOffer"] = Effect.fn("EngineClient.webrtcOffer")(
        function* (baseUrl: string, instanceId: string, token: string, body: WebRtcOfferRequest) {
          const clean = baseUrl.replace(/\/+$/, "");
          const req = HttpClientRequest.post(`${clean}/webrtc/offer`).pipe(
            HttpClientRequest.bearerToken(token),
            HttpClientRequest.acceptJson,
            HttpClientRequest.bodyJsonUnsafe(body),
          );
          const resp = yield* execute(instanceId, "/webrtc/offer", req, "30 seconds");
          return yield* decodeJsonResponse(instanceId, "/webrtc/offer", decodeWebRtcAnswer)(resp);
        },
      );

      const webrtcIce: EngineClientShape["webrtcIce"] = Effect.fn("EngineClient.webrtcIce")(
        function* (
          baseUrl: string,
          instanceId: string,
          token: string,
          body: WebRtcIceCandidateRequest,
        ) {
          const clean = baseUrl.replace(/\/+$/, "");
          const req = HttpClientRequest.post(`${clean}/webrtc/ice`).pipe(
            HttpClientRequest.bearerToken(token),
            HttpClientRequest.acceptJson,
            HttpClientRequest.bodyJsonUnsafe(body),
          );
          const resp = yield* execute(instanceId, "/webrtc/ice", req, "10 seconds");
          return yield* decodeJsonResponse(instanceId, "/webrtc/ice", decodeWebRtcOk)(resp);
        },
      );

      const webrtcIceRestart: EngineClientShape["webrtcIceRestart"] = Effect.fn(
        "EngineClient.webrtcIceRestart",
      )(function* (
        baseUrl: string,
        instanceId: string,
        token: string,
        body: WebRtcIceRestartRequest,
      ) {
        const clean = baseUrl.replace(/\/+$/, "");
        const req = HttpClientRequest.post(`${clean}/webrtc/ice-restart`).pipe(
          HttpClientRequest.bearerToken(token),
          HttpClientRequest.acceptJson,
          HttpClientRequest.bodyJsonUnsafe(body),
        );
        const resp = yield* execute(instanceId, "/webrtc/ice-restart", req, "20 seconds");
        return yield* decodeJsonResponse(
          instanceId,
          "/webrtc/ice-restart",
          decodeWebRtcIceRestart,
        )(resp);
      });

      const webrtcClose: EngineClientShape["webrtcClose"] = Effect.fn("EngineClient.webrtcClose")(
        function* (baseUrl: string, instanceId: string, token: string, peerId: string) {
          const clean = baseUrl.replace(/\/+$/, "");
          const path = `/webrtc/sessions/${encodeURIComponent(peerId)}`;
          const req = HttpClientRequest.delete(`${clean}${path}`).pipe(
            HttpClientRequest.bearerToken(token),
            HttpClientRequest.acceptJson,
          );
          const resp = yield* execute(instanceId, path, req, "10 seconds");
          return yield* decodeJsonResponse(instanceId, path, decodeWebRtcOk)(resp);
        },
      );

      return EngineClient.of({
        ready,
        getStatus,
        updateConfig,
        shutdown,
        webrtcOffer,
        webrtcIce,
        webrtcIceRestart,
        webrtcClose,
      });
    }),
  );
}
