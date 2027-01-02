import assert from "node:assert/strict";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { after, describe, test } from "node:test";

import { NodeCrypto, NodeHttpServer } from "@effect/platform-node";
import { Effect, Exit, Layer, Scope } from "effect";
import { FetchHttpClient, HttpRouter } from "effect/http";

import {
  EngineClient,
  EngineOrchestrator,
  InstanceStore,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  defaultOrchestratorConfig,
  type GpuProvider,
} from "../src/orchestrator/index.ts";
import {
  AssetRepository,
  OfflineJobRepository,
  PersonaRepository,
  UsageRepository,
} from "../src/repositories/index.ts";
import { AppRoutes } from "../src/server.ts";
import { AudioProcessor } from "../src/services/audio-processor.ts";
import { Auth, type AuthShape } from "../src/services/auth.ts";
import { EngineTokenService } from "../src/services/engine-tokens.ts";
import { ObjectStorage } from "../src/services/storage.ts";
import { TurnService } from "../src/services/turn.ts";

const WORKER_SECRET = "test-offline-worker-secret-123456";

function makeTestAuthLayer() {
  const shape: AuthShape = {
    instance: {} as never,
    handler: () => Effect.succeed(new Response("unused", { status: 404 })),
    getSession: (headers: Headers) => {
      const uid = headers.get("x-test-user");
      if (!uid) return Effect.succeed(null);
      const now = new Date();
      return Effect.succeed({
        user: {
          id: uid,
          email: `${uid}@example.com`,
          name: uid,
          emailVerified: true,
          image: null,
          createdAt: now,
          updatedAt: now,
        },
        session: {
          id: `sess-${uid}`,
          userId: uid,
          token: `tok-${uid}`,
          expiresAt: new Date(now.getTime() + 3600_000),
          ipAddress: null,
          userAgent: null,
          createdAt: now,
          updatedAt: now,
        },
      });
    },
  };
  return Layer.succeed(Auth, Auth.of(shape));
}

describe("offline jobs API and worker pull-queue", () => {
  let apiPort = 0;
  let appScope: Scope.Closeable | undefined;
  let prevSecret: string | undefined;

  const setupDone = (async () => {
    prevSecret = process.env["OFFLINE_WORKER_SECRET"];
    process.env["OFFLINE_WORKER_SECRET"] = WORKER_SECRET;

    const probeServer = createServer();
    await new Promise<void>((resolve) => probeServer.listen(0, "127.0.0.1", () => resolve()));
    apiPort = (probeServer.address() as AddressInfo).port;
    await new Promise<void>((resolve) => probeServer.close(() => resolve()));
    const baseUrl = `http://127.0.0.1:${apiPort}`;

    const noopProvider: GpuProvider = {
      name: "local",
      provision: () => Effect.die("unused"),
      getStatus: () => Effect.die("unused"),
      terminate: () => Effect.void,
      listManaged: Effect.succeed([]),
    };

    const infraLayer = Layer.mergeAll(NodeCrypto.layer, FetchHttpClient.layer);
    const baseServices = Layer.mergeAll(
      makeTestAuthLayer(),
      AudioProcessor.layerNoop,
      ObjectStorage.layerMemory({ baseUrl }),
      EngineTokenService.layerEphemeral(),
      TurnService.layerFrom({
        host: "127.0.0.1",
        port: 3478,
        secret: "test-turn-secret",
        ttlSeconds: 600,
      }),
      AssetRepository.layerMemory,
      OfflineJobRepository.layerMemory,
      PersonaRepository.layerMemory,
      InstanceStore.layerMemory,
    ).pipe(Layer.provideMerge(infraLayer));

    const usageAndServices = UsageRepository.layerFromStore.pipe(Layer.provideMerge(baseServices));
    const orchestratorServices = EngineOrchestrator.layer.pipe(
      Layer.provideMerge(OrchestratorConfig.layerFrom(defaultOrchestratorConfig)),
      Layer.provideMerge(ProviderRegistry.layerFrom([noopProvider])),
      Layer.provideMerge(EngineClient.layer),
      Layer.provideMerge(OrchestratorEventBus.layer),
      Layer.provideMerge(usageAndServices),
    );

    const serverLayer = HttpRouter.serve(AppRoutes).pipe(
      Layer.provide(orchestratorServices),
      Layer.provide(NodeHttpServer.layer(createServer, { host: "127.0.0.1", port: apiPort })),
    );

    appScope = Scope.makeUnsafe();
    await Effect.runPromise(Layer.buildWithScope(serverLayer, appScope));
  })();

  after(async () => {
    await setupDone.catch(() => {});
    if (prevSecret === undefined) {
      delete process.env["OFFLINE_WORKER_SECRET"];
    } else {
      process.env["OFFLINE_WORKER_SECRET"] = prevSecret;
    }
    if (appScope) {
      await Effect.runPromise(Scope.close(appScope, Exit.void)).catch(() => {});
    }
  });

  const apiUrl = (path: string) => `http://127.0.0.1:${apiPort}${path}`;

  test("validates modes, uploads video, processes via worker pull-queue, and deletes S3 objects", async () => {
    await setupDone;

    // 1) Upload reference image & voice assets and create a character
    const imgForm = new FormData();
    imgForm.append("kind", "ref_image");
    imgForm.append(
      "file",
      new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: "image/jpeg" }),
      "hero.jpg",
    );
    const imgRes = await fetch(apiUrl("/assets"), {
      method: "POST",
      headers: { "x-test-user": "user-1" },
      body: imgForm,
    });
    assert.equal(imgRes.status, 201);
    const refImage = (await imgRes.json()) as { id: string };

    const wavForm = new FormData();
    wavForm.append("kind", "ref_audio");
    wavForm.append(
      "file",
      new Blob([new Uint8Array([0x52, 0x49, 0x46, 0x46])], { type: "audio/wav" }),
      "hero.wav",
    );
    const wavRes = await fetch(apiUrl("/assets"), {
      method: "POST",
      headers: { "x-test-user": "user-1" },
      body: wavForm,
    });
    assert.equal(wavRes.status, 201);
    const refAudio = (await wavRes.json()) as { id: string };

    const personaRes = await fetch(apiUrl("/personas"), {
      method: "POST",
      headers: { "x-test-user": "user-1", "content-type": "application/json" },
      body: JSON.stringify({
        name: "Armored Hero",
        modalities: ["video", "voice"],
        prompt: "Swap into the armored hero",
        refImageAssetId: refImage.id,
        refAudioAssetId: refAudio.id,
      }),
    });
    assert.equal(personaRes.status, 201);
    const persona = (await personaRes.json()) as { id: string };

    // 2) Reject non-video MIME and missing voice for voice_only
    const badMime = await fetch(apiUrl("/offline-jobs"), {
      method: "POST",
      headers: { "x-test-user": "user-1", "content-type": "application/json" },
      body: JSON.stringify({
        mode: "video_only",
        personaId: persona.id,
        sourceFilename: "note.txt",
        sourceMimeType: "text/plain",
      }),
    });
    assert.equal(badMime.status, 422);

    const missingVoice = await fetch(apiUrl("/offline-jobs"), {
      method: "POST",
      headers: { "x-test-user": "user-1", "content-type": "application/json" },
      body: JSON.stringify({
        mode: "voice_only",
        sourceFilename: "clip.mp4",
        sourceMimeType: "video/mp4",
      }),
    });
    assert.equal(missingVoice.status, 422);

    // 3) Create video_and_voice offline job
    const createRes = await fetch(apiUrl("/offline-jobs"), {
      method: "POST",
      headers: { "x-test-user": "user-1", "content-type": "application/json" },
      body: JSON.stringify({
        mode: "video_and_voice",
        personaId: persona.id,
        sourceFilename: "clip.mp4",
        sourceMimeType: "video/mp4",
        sourceByteSize: 12,
      }),
    });
    assert.equal(createRes.status, 201);
    const created = (await createRes.json()) as {
      job: { id: string; status: string };
      uploadUrl: string;
      uploadHeaders: Record<string, string>;
    };
    assert.equal(created.job.status, "uploading");

    // Enqueue before upload should fail with 400
    const prematureEnqueue = await fetch(apiUrl(`/offline-jobs/${created.job.id}/enqueue`), {
      method: "POST",
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(prematureEnqueue.status, 400);

    // 4) Upload source bytes directly to signed URL, then enqueue
    const putRes = await fetch(created.uploadUrl, {
      method: "PUT",
      headers: created.uploadHeaders,
      body: new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112, 109, 112, 52, 50]),
    });
    assert.equal(putRes.status, 200);

    const enqueueRes = await fetch(apiUrl(`/offline-jobs/${created.job.id}/enqueue`), {
      method: "POST",
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(enqueueRes.status, 200);
    const queued = (await enqueueRes.json()) as { status: string; stage: string };
    assert.equal(queued.status, "queued");
    assert.equal(queued.stage, "queued");

    // 5) Worker auth enforced
    const unauthClaim = await fetch(apiUrl("/internal/offline-worker/claim"), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ worker_id: "colab-t4-1" }),
    });
    assert.equal(unauthClaim.status, 401);

    // 6) Authorized worker claims job
    const claimRes = await fetch(apiUrl("/internal/offline-worker/claim"), {
      method: "POST",
      headers: {
        authorization: `Bearer ${WORKER_SECRET}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({ worker_id: "colab-t4-1" }),
    });
    assert.equal(claimRes.status, 200);
    const claimed = (await claimRes.json()) as {
      job_id: string;
      mode: string;
      source_url: string;
      ref_image_url: string | null;
      ref_audio_url: string | null;
      output_upload_url: string;
      target_fps: number;
    };
    assert.equal(claimed.job_id, created.job.id);
    assert.equal(claimed.mode, "video_and_voice");
    assert.equal(claimed.target_fps, 24);
    assert.ok(claimed.ref_image_url);
    assert.ok(claimed.ref_audio_url);

    // Source URL should be downloadable by worker
    const srcDownload = await fetch(claimed.source_url);
    assert.equal(srcDownload.status, 200);
    assert.equal((await srcDownload.arrayBuffer()).byteLength, 12);

    // Second claim while queue is empty returns 204
    const emptyClaim = await fetch(apiUrl("/internal/offline-worker/claim"), {
      method: "POST",
      headers: {
        authorization: `Bearer ${WORKER_SECRET}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({ worker_id: "colab-t4-2" }),
    });
    assert.equal(emptyClaim.status, 204);

    // 7) Worker reports chunk progress
    const progRes = await fetch(
      apiUrl(`/internal/offline-worker/jobs/${claimed.job_id}/progress`),
      {
        method: "POST",
        headers: {
          authorization: `Bearer ${WORKER_SECRET}`,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          worker_id: "colab-t4-1",
          stage: "swapping_video",
          progress_pct: 55,
          completed_chunks: 10,
          total_chunks: 18,
          orientation: "portrait",
          duration_s: 8.47,
        }),
      },
    );
    assert.equal(progRes.status, 200);

    // 8) Worker uploads output MP4 and completes job
    const outBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const outPut = await fetch(claimed.output_upload_url, {
      method: "PUT",
      headers: { "content-type": "video/mp4" },
      body: outBytes,
    });
    assert.equal(outPut.status, 200);

    const completeRes = await fetch(
      apiUrl(`/internal/offline-worker/jobs/${claimed.job_id}/complete`),
      {
        method: "POST",
        headers: {
          authorization: `Bearer ${WORKER_SECRET}`,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          worker_id: "colab-t4-1",
          output_byte_size: outBytes.byteLength,
          orientation: "portrait",
          duration_s: 8.47,
        }),
      },
    );
    assert.equal(completeRes.status, 200);

    // 9) User sees completed job with downloadable outputUrl
    const getRes = await fetch(apiUrl(`/offline-jobs/${claimed.job_id}`), {
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(getRes.status, 200);
    const completed = (await getRes.json()) as {
      status: string;
      progressPct: number;
      orientation: string;
      outputUrl: string | null;
      outputByteSize: number;
    };
    assert.equal(completed.status, "completed");
    assert.equal(completed.progressPct, 100);
    assert.equal(completed.orientation, "portrait");
    assert.equal(completed.outputByteSize, 8);
    assert.ok(completed.outputUrl);

    const outDl = await fetch(completed.outputUrl);
    assert.equal(outDl.status, 200);
    assert.equal((await outDl.arrayBuffer()).byteLength, 8);

    // 10) Deleting the job removes it and deletes output object from storage
    const delRes = await fetch(apiUrl(`/offline-jobs/${claimed.job_id}`), {
      method: "DELETE",
      headers: { "x-test-user": "user-1" },
    });
    assert.equal(delRes.status, 204);

    const afterDel = await fetch(completed.outputUrl);
    assert.equal(afterDel.status, 404);
  });
});
