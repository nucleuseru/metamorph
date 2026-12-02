import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { NodeCrypto } from "@effect/platform-node";
import { ConfigProvider, Effect, Exit, Layer } from "effect";

import { ObjectStorage } from "../src/services/storage.ts";

describe("ObjectStorage.layer", () => {
  test("fails when S3_BUCKET is unset", async () => {
    const exit = await Effect.runPromiseExit(
      ObjectStorage.useSync((s) => s).pipe(
        Effect.provide(
          ObjectStorage.layer.pipe(
            Layer.provide(ConfigProvider.layer(ConfigProvider.fromUnknown({}))),
          ),
        ),
      ),
    );
    assert.equal(Exit.isFailure(exit), true);
  });

  test("fails when S3_BUCKET is empty", async () => {
    const exit = await Effect.runPromiseExit(
      ObjectStorage.useSync((s) => s).pipe(
        Effect.provide(
          ObjectStorage.layer.pipe(
            Layer.provide(ConfigProvider.layer(ConfigProvider.fromUnknown({ S3_BUCKET: "   " }))),
          ),
        ),
      ),
    );
    assert.equal(Exit.isFailure(exit), true);
  });

  test("configures s3 backend when S3_BUCKET is set", async () => {
    const storage = await Effect.runPromise(
      Effect.scoped(
        ObjectStorage.useSync((s) => s).pipe(
          Effect.provide(
            ObjectStorage.layer.pipe(
              Layer.provide(
                ConfigProvider.layer(
                  ConfigProvider.fromUnknown({
                    S3_BUCKET: "test-bucket",
                    S3_REGION: "us-east-1",
                    AWS_ACCESS_KEY_ID: "test",
                    AWS_SECRET_ACCESS_KEY: "test",
                  }),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    assert.equal(storage.backend, "s3");
  });

  test("layerMemory supports exists and getSignedUploadUrl", async () => {
    await Effect.runPromise(
      Effect.gen(function* () {
        const storage = yield* ObjectStorage;
        assert.equal(yield* storage.exists("engine-cache/rtx5090/840x480.tar.zst"), false);
        yield* storage.put({
          key: "engine-cache/rtx5090/840x480.tar.zst",
          bytes: new Uint8Array([1, 2, 3]),
          contentType: "application/zstd",
        });
        assert.equal(yield* storage.exists("engine-cache/rtx5090/840x480.tar.zst"), true);
        const uploadUrl = yield* storage.getSignedUploadUrl({
          storageKey: "engine-cache/rtx5090/840x480.tar.zst",
          contentType: "application/zstd",
          expiresInSeconds: 600,
        });
        assert.ok(uploadUrl.includes("engine-cache%2Frtx5090%2F840x480.tar.zst"));
      }).pipe(Effect.provide(ObjectStorage.layerMemory().pipe(Layer.provide(NodeCrypto.layer)))),
    );
  });
});
