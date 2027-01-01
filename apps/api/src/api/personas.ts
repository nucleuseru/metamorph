import {
  CreatePersonaRequest,
  PersonaListResponse,
  PersonaResponse,
  UpdatePersonaRequest,
} from "@metamorph/shared";
import { Schema } from "effect";
import { HttpApiEndpoint, HttpApiGroup, HttpApiSchema } from "effect/http-api";

import { AuthMiddleware } from "../middleware/auth.ts";
import { BadRequest, NotFound, UnprocessableEntity } from "./errors.ts";

export { PersonaResponse };

export class PersonasGroup extends HttpApiGroup.make("personas")
  .add(
    HttpApiEndpoint.post("create", "/", {
      payload: CreatePersonaRequest,
      success: PersonaResponse.pipe(HttpApiSchema.status(201)),
      error: [BadRequest, NotFound, UnprocessableEntity],
    }),
  )
  .add(
    HttpApiEndpoint.get("list", "/", {
      success: PersonaListResponse,
    }),
  )
  .add(
    HttpApiEndpoint.get("get", "/:id", {
      params: { id: Schema.String },
      success: PersonaResponse,
      error: NotFound,
    }),
  )
  .add(
    HttpApiEndpoint.patch("update", "/:id", {
      params: { id: Schema.String },
      payload: UpdatePersonaRequest,
      success: PersonaResponse,
      error: [BadRequest, NotFound, UnprocessableEntity],
    }),
  )
  .add(
    HttpApiEndpoint.delete("remove", "/:id", {
      params: { id: Schema.String },
      success: HttpApiSchema.NoContent,
      error: NotFound,
    }),
  )
  .prefix("/personas")
  .middleware(AuthMiddleware) {}
