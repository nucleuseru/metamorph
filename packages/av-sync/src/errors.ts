import { Schema } from "effect";

export class InvalidSyncConfigError extends Schema.TaggedError<
  InvalidSyncConfigError,
  { readonly brand: unique symbol }
>()("InvalidSyncConfigError", {
  message: Schema.String,
  cause: Schema.optionalKey(Schema.Defect()),
}) {}

export class InvalidFrameError extends Schema.TaggedError<
  InvalidFrameError,
  { readonly brand: unique symbol }
>()("InvalidFrameError", {
  message: Schema.String,
}) {}
