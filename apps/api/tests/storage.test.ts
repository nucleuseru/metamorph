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

  test("verifyLocalSignedUrl validates authentic URLs and rejects expired, tampered, or mismatched asset IDs", async () => {
    await Effect.runPromise(
      Effect.gen(function* () {
        const storage = yield* ObjectStorage;
        const url = yield* storage.getSignedDownloadUrl({
          assetId: "asset-42",
          storageKey: "users/u1/asset-42.png",
          expiresInSeconds: 60,
        });
        const parsed = new URL(url);
        const expires = Number(parsed.searchParams.get("expires"));
        const sig = parsed.searchParams.get("sig") ?? "";

        assert.equal(
          yield* storage.verifyLocalSignedUrl({ assetId: "asset-42", expires, sig }),
          true,
        );
        assert.equal(
          yield* storage.verifyLocalSignedUrl({ assetId: "asset-other", expires, sig }),
          false,
        );
        assert.equal(
          yield* storage.verifyLocalSignedUrl({
            assetId: "asset-42",
            expires,
            sig: "0".repeat(sig.length),
          }),
          false,
        );
        assert.equal(
          yield* storage.verifyLocalSignedUrl({
            assetId: "asset-42",
            expires: expires + 1,
            sig,
          }),
          false,
        );

        const expiredUrl = yield* storage.getSignedDownloadUrl({
          assetId: "asset-42",
          storageKey: "users/u1/asset-42.png",
          expiresInSeconds: -10,
        });
        const expiredParsed = new URL(expiredUrl);
        assert.equal(
          yield* storage.verifyLocalSignedUrl({
            assetId: "asset-42",
            expires: Number(expiredParsed.searchParams.get("expires")),
            sig: expiredParsed.searchParams.get("sig") ?? "",
          }),
          false,
        );
      }).pipe(Effect.provide(ObjectStorage.layerMemory().pipe(Layer.provide(NodeCrypto.layer)))),
    );
  });
});
