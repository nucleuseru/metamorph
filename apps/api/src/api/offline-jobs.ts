import {
  CreateOfflineJobRequest,
  CreateOfflineJobResponse,
  OfflineJobListResponse,
  OfflineJobResponse,
} from "@metamorph/shared";
import { Schema } from "effect";
import { HttpApiEndpoint, HttpApiGroup, HttpApiSchema } from "effect/http-api";

import { AuthMiddleware } from "../middleware/auth.ts";
import { BadRequest, NotFound, UnprocessableEntity } from "./errors.ts";

export { OfflineJobResponse };

export class OfflineJobsGroup extends HttpApiGroup.make("offlineJobs")
  .add(
    HttpApiEndpoint.post("create", "/", {
      payload: CreateOfflineJobRequest,
      success: CreateOfflineJobResponse.pipe(HttpApiSchema.status(201)),
      error: [BadRequest, NotFound, UnprocessableEntity],
    }),
  )
  .add(
    HttpApiEndpoint.post("enqueue", "/:id/enqueue", {
      params: { id: Schema.String },
      success: OfflineJobResponse,
      error: [BadRequest, NotFound],
    }),
  )
  .add(
    HttpApiEndpoint.get("list", "/", {
      success: OfflineJobListResponse,
    }),
  )
  .add(
    HttpApiEndpoint.get("get", "/:id", {
      params: { id: Schema.String },
      success: OfflineJobResponse,
      error: NotFound,
    }),
  )
  .add(
    HttpApiEndpoint.delete("remove", "/:id", {
      params: { id: Schema.String },
      success: HttpApiSchema.NoContent,
      error: NotFound,
    }),
  )
  .prefix("/offline-jobs")
  .middleware(AuthMiddleware) {}
