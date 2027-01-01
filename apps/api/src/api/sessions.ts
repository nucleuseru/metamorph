import {
  CreateSessionRequest,
  EngineConfigUpdateResponse,
  HotSwapConfigRequest,
  SessionDetailResponse,
  SessionEngineStatusResponse,
  SessionEvent,
  SessionIceServersResponse,
  SessionListResponse,
  SessionTokenRequest,
  SessionTokenResponse,
  SessionWebRtcIceRestartRequest,
  SessionWebRtcOfferRequest,
  WebRtcAnswerResponse,
  WebRtcIceCandidateRequest,
  WebRtcIceRestartResponse,
  WebRtcOkResponse,
} from "@metamorph/shared";
import { Schema } from "effect";
import { HttpApiEndpoint, HttpApiGroup, HttpApiSchema } from "effect/http-api";

import { AuthMiddleware } from "../middleware/auth.ts";
import {
  BadGateway,
  BadRequest,
  Conflict,
  Forbidden,
  NotFound,
  ServiceUnavailable,
  UnprocessableEntity,
} from "./errors.ts";

export { HotSwapConfigRequest, SessionDetailResponse };

export class SessionsGroup extends HttpApiGroup.make("sessions")
  .add(
    HttpApiEndpoint.post("create", "/", {
      payload: CreateSessionRequest,
      success: SessionDetailResponse.pipe(HttpApiSchema.status(201)),
      error: [BadRequest, Forbidden, Conflict, NotFound, ServiceUnavailable, UnprocessableEntity],
    }),
  )
  .add(
    HttpApiEndpoint.get("list", "/", {
      query: {
        includeEnded: Schema.optionalKey(Schema.Boolean),
        limit: Schema.optionalKey(Schema.Int),
      },
      success: SessionListResponse,
    }),
  )
  .add(
    HttpApiEndpoint.get("active", "/active", {
      query: {
        includeCredentials: Schema.optionalKey(Schema.Boolean),
      },
      success: Schema.NullOr(SessionDetailResponse),
    }),
  )
  .add(
    HttpApiEndpoint.get("get", "/:id", {
      params: { id: Schema.String },
      success: SessionDetailResponse,
      error: NotFound,
    }),
  )
  .add(
    HttpApiEndpoint.post("mintToken", "/:id/token", {
      params: { id: Schema.String },
      payload: Schema.optional(SessionTokenRequest),
      success: SessionTokenResponse,
      error: [BadRequest, Forbidden, NotFound, Conflict],
    }),
  )
  .add(
    HttpApiEndpoint.get("engineStatus", "/:id/status", {
      params: { id: Schema.String },
      success: SessionEngineStatusResponse,
      error: [Forbidden, NotFound, Conflict, UnprocessableEntity, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.patch("updateConfig", "/:id/config", {
      params: { id: Schema.String },
      payload: HotSwapConfigRequest,
      success: EngineConfigUpdateResponse,
      error: [BadRequest, Forbidden, NotFound, Conflict, UnprocessableEntity, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.delete("stop", "/:id", {
      params: { id: Schema.String },
      success: SessionDetailResponse,
      error: [NotFound, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.get("events", "/:id/events", {
      params: { id: Schema.String },
      success: HttpApiSchema.StreamSse({
        data: SessionEvent,
        keepAlive: "15 seconds",
      }),
      error: NotFound,
    }),
  )
  .add(
    HttpApiEndpoint.post("webrtcOffer", "/:id/webrtc/offer", {
      params: { id: Schema.String },
      payload: SessionWebRtcOfferRequest,
      success: WebRtcAnswerResponse.pipe(HttpApiSchema.status(201)),
      error: [BadRequest, Forbidden, NotFound, Conflict, UnprocessableEntity, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.post("webrtcIce", "/:id/webrtc/ice", {
      params: { id: Schema.String },
      payload: WebRtcIceCandidateRequest,
      success: WebRtcOkResponse,
      error: [BadRequest, Forbidden, NotFound, Conflict, UnprocessableEntity, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.post("webrtcIceRestart", "/:id/webrtc/ice-restart", {
      params: { id: Schema.String },
      payload: SessionWebRtcIceRestartRequest,
      success: WebRtcIceRestartResponse,
      error: [BadRequest, Forbidden, NotFound, Conflict, UnprocessableEntity, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.delete("webrtcClose", "/:id/webrtc/:peerId", {
      params: { id: Schema.String, peerId: Schema.String },
      success: WebRtcOkResponse,
      error: [Forbidden, NotFound, Conflict, UnprocessableEntity, BadGateway],
    }),
  )
  .add(
    HttpApiEndpoint.post("webrtcIceServers", "/:id/webrtc/ice-servers", {
      params: { id: Schema.String },
      success: SessionIceServersResponse,
      error: [NotFound, Conflict],
    }),
  )
  .prefix("/sessions")
  .middleware(AuthMiddleware) {}
