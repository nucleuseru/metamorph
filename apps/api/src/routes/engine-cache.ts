import { timingSafeEqual } from "node:crypto";

import { Config, Effect, Option, Redacted, Schema } from "effect";
import { HttpRouter, HttpServerRequest, HttpServerResponse } from "effect/http";

import { ObjectStorage } from "../services/storage.ts";

const CacheUploadRequest = Schema.Struct({
  width: Schema.Int.check(Schema.isGreaterThanOrEqualTo(64), Schema.isLessThanOrEqualTo(4096)),
  height: Schema.Int.check(Schema.isGreaterThanOrEqualTo(64), Schema.isLessThanOrEqualTo(4096)),
});

const decodeCacheUploadRequest = Schema.decodeUnknownEffect(CacheUploadRequest);

const secretsMatch = (provided: string, expected: string): boolean => {
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(expected, "utf8");
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
};

/** Issues presigned S3 PUT URLs for one-off RTX 5090 compile cache prewarm uploads. */
export const EngineCacheRoute = HttpRouter.use((router) =>
  Effect.gen(function* () {
    const storage = yield* ObjectStorage;
    const secretOpt = yield* Config.option(Config.Redacted("ENGINE_PREWARM_SECRET"));
    const expectedSecret = Option.isSome(secretOpt) ? Redacted.value(secretOpt.value).trim() : "";

    return yield* router.add(
      "POST",
      "/internal/engine/cache/upload-url",
      Effect.gen(function* () {
        if (!expectedSecret) {
          return yield* HttpServerResponse.json(
            { error: "ENGINE_PREWARM_SECRET is not configured" },
            { status: 503 },
          );
        }

        const request = yield* HttpServerRequest.HttpServerRequest;
        const authHeader = request.headers["authorization"];
        const bearer =
          typeof authHeader === "string" && authHeader.toLowerCase().startsWith("bearer ")
            ? authHeader.slice(7).trim()
            : "";
        if (!bearer || !secretsMatch(bearer, expectedSecret)) {
          return yield* HttpServerResponse.json({ error: "Unauthorized" }, { status: 401 });
        }

        const rawJson = yield* request.json.pipe(
          Effect.orElseSucceed(() => null),
        );
        const parsed = yield* decodeCacheUploadRequest(rawJson).pipe(
          Effect.mapError(() => "Invalid JSON body: expected integer width and height (64..4096)"),
        );

        const storageKey = `engine-cache/rtx5090/${parsed.width}x${parsed.height}.tar.zst`;
        const expiresInSeconds = 1800;
        const uploadUrl = yield* storage.getSignedUploadUrl({
          storageKey,
          contentType: "application/zstd",
          expiresInSeconds,
        });

        return yield* HttpServerResponse.json(
          { uploadUrl, storageKey, expiresInSeconds },
          { status: 200 },
        );
      }).pipe(
        Effect.catch((err) => {
          if (typeof err === "string") {
            return HttpServerResponse.json({ error: err }, { status: 400 });
          }
          return Effect.logError("Failed issuing engine cache upload URL", err).pipe(
            Effect.as(HttpServerResponse.text("Internal Server Error", { status: 500 })),
          );
        }),
      ),
    );
  }),
);
