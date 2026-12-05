import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import { after, describe, test } from "node:test";

import { NodeCrypto, NodeWS } from "@effect/platform-node";
import {
  EngineClient,
  EngineOrchestrator,
  InstanceStore,
  OrchestratorConfig,
  OrchestratorEventBus,
  ProviderRegistry,
  defaultOrchestratorConfig,
} from "@metamorph/orchestrator";
import { Effect, Exit, Layer, Context } from "effect";
import { FetchHttpClient, HttpRouter, HttpServer } from "effect/http";

import { AssetRepository, PersonaRepository, UsageRepository } from "../src/repositories/index.ts";
import { AppRoutes } from "../src/server.ts";
import { AudioProcessingError, AudioProcessor } from "../src/services/audio-processor.ts";
import { Auth, type AuthShape } from "../src/services/auth.ts";
import { EngineTokenService } from "../src/services/engine-tokens.ts";
import { ObjectStorage } from "../src/services/storage.ts";

function encodePcm16Wav(
  samples: Int16Array,
  sampleRate: number,
  channels = 1,
): Uint8Array<ArrayBuffer> {
  const bytesPerSample = 2;
  const dataBytes = samples.length * bytesPerSample;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * bytesPerSample, true);
  view.setUint16(32, channels * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);

  for (let i = 0; i < samples.length; i += 1) {
    view.setInt16(44 + i * 2, samples[i]!, true);
  }
  return new Uint8Array(buf);
}

function decodePcm16Wav(bytes: Uint8Array): {
  readonly channels: number;
  readonly sampleRate: number;
  readonly bitsPerSample: number;
  readonly samples: Int16Array;
} {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const readAscii = (offset: number, length: number) =>
    String.fromCharCode(...bytes.subarray(offset, offset + length));

  assert.equal(readAscii(0, 4), "RIFF");
  assert.equal(readAscii(8, 4), "WAVE");

  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataStart = -1;
  let dataLength = 0;

  let offset = 12;
  while (offset + 8 <= bytes.byteLength) {
    const id = readAscii(offset, 4);
    const size = view.getUint32(offset + 4, true);
    const bodyStart = offset + 8;
    if (id === "fmt ") {
      channels = view.getUint16(bodyStart + 2, true);
      sampleRate = view.getUint32(bodyStart + 4, true);
      bitsPerSample = view.getUint16(bodyStart + 14, true);
    } else if (id === "data") {
      dataStart = bodyStart;
      dataLength = size;
      break;
    }
    offset = bodyStart + size + (size % 2);
  }

  assert.ok(dataStart >= 0, "Expected WAV data chunk");
  const sampleCount = Math.floor(dataLength / 2);
  const samples = new Int16Array(sampleCount);
  for (let i = 0; i < sampleCount; i += 1) {
    samples[i] = view.getInt16(dataStart + i * 2, true);
  }
  return { channels, sampleRate, bitsPerSample, samples };
}

function makeNoisyVoiceClipWav(sampleRate = 44_100): {
  readonly wav: Uint8Array<ArrayBuffer>;
  readonly inputNoiseRms: number;
  readonly inputSpeechRms: number;
} {
  const totalSamples = sampleRate * 2;
  const samples = new Int16Array(totalSamples);
  let prng = 0x12345678;

  for (let i = 0; i < totalSamples; i += 1) {
    prng = (Math.imul(prng, 1664525) + 1013904223) >>> 0;
    const white = (prng / 0xffffffff) * 2 - 1;
    const t = i / sampleRate;
    const hum50Hz = Math.sin(2 * Math.PI * 50 * t) * 0.16;
    const broadbandNoise = white * 0.06;
    const speech300Hz = t >= 1.0 ? Math.sin(2 * Math.PI * 300 * t) * 0.35 : 0;
    const value = Math.max(-1, Math.min(1, hum50Hz + broadbandNoise + speech300Hz));
    samples[i] = Math.round(value * 32_767);
  }

  return {
    wav: encodePcm16Wav(samples, sampleRate, 1),
    inputNoiseRms: segmentRms(samples, sampleRate, 0.15, 0.9),
    inputSpeechRms: segmentRms(samples, sampleRate, 1.1, 1.9),
  };
}

function segmentRms(
  samples: Int16Array,
  sampleRate: number,
  startSec: number,
  endSec: number,
): number {
  const start = Math.max(0, Math.floor(startSec * sampleRate));
  const end = Math.min(samples.length, Math.floor(endSec * sampleRate));
  let sumSq = 0;
  for (let i = start; i < end; i += 1) {
    const normalized = samples[i]! / 32_768;
    sumSq += normalized * normalized;
  }
  return Math.sqrt(sumSq / Math.max(1, end - start));
}

async function listTempAudioDirs(): Promise<Set<string>> {
  const entries = await fs.readdir(os.tmpdir());
  return new Set(entries.filter((name) => name.startsWith("metamorph-audio-")));
}

function makeTestAuthShape(): AuthShape {
  const now = new Date();
  return {
    instance: {} as never,
    handler: () => Effect.succeed(new Response("unused", { status: 404 })),
    getSession: (headers: Headers) => {
      if (headers.get("x-test-user") !== "user-1") {
        return Effect.succeed(null);
      }
      return Effect.succeed({
        user: {
          id: "user-1",
          email: "ada@example.com",
          name: "Ada",
          emailVerified: true,
          image: null,
          createdAt: now,
          updatedAt: now,
        },
        session: {
          id: "sess-1",
          userId: "user-1",
          token: "tok-1",
          expiresAt: new Date(Date.now() + 3_600_000),
          createdAt: now,
          updatedAt: now,
        },
      });
    },
  };
}

describe("AudioProcessor", () => {
  test("denoises noisy WAV to 22.05 kHz mono PCM16 WAV and cleans up temp dirs", async () => {
    const beforeDirs = await listTempAudioDirs();
    const { wav, inputNoiseRms } = makeNoisyVoiceClipWav();

    const processed = await Effect.runPromise(
      Effect.gen(function* () {
        const processor = yield* AudioProcessor;
        return yield* processor.denoiseRefAudio({
          bytes: wav,
          filename: "noisy-clip.mp3",
          mimeType: "audio/mpeg",
        });
      }).pipe(Effect.provide(AudioProcessor.layer)),
    );

    const afterDirs = await listTempAudioDirs();
    for (const dir of afterDirs) {
      assert.ok(beforeDirs.has(dir), `Leaked temp audio directory: ${dir}`);
    }

    assert.equal(processed.mimeType, "audio/wav");
    assert.equal(processed.filename, "noisy-clip.wav");

    const decoded = decodePcm16Wav(processed.bytes);
    assert.equal(decoded.channels, 1);
    assert.equal(decoded.sampleRate, 22_050);
    assert.equal(decoded.bitsPerSample, 16);

    const outputNoiseRms = segmentRms(decoded.samples, decoded.sampleRate, 0.15, 0.9);
    const outputSpeechRms = segmentRms(decoded.samples, decoded.sampleRate, 1.1, 1.9);

    assert.ok(
      outputNoiseRms < inputNoiseRms / 2.5,
      `Expected noise RMS to drop >=2.5x (in=${inputNoiseRms.toFixed(4)}, out=${outputNoiseRms.toFixed(4)})`,
    );
    assert.ok(
      outputSpeechRms > 0.12 && outputSpeechRms > outputNoiseRms * 5,
      `Expected speech band preserved (speech=${outputSpeechRms.toFixed(4)}, noise=${outputNoiseRms.toFixed(4)})`,
    );
  });

  test("fails with AudioProcessingError on corrupt audio and cleans up temp dirs", async () => {
    const beforeDirs = await listTempAudioDirs();

    const exit = await Effect.runPromiseExit(
      Effect.gen(function* () {
        const processor = yield* AudioProcessor;
        return yield* processor.denoiseRefAudio({
          bytes: new Uint8Array([0, 1, 2, 3, 4, 5]),
          filename: "broken.mp3",
          mimeType: "audio/mpeg",
        });
      }).pipe(Effect.provide(AudioProcessor.layer)),
    );

    const afterDirs = await listTempAudioDirs();
    for (const dir of afterDirs) {
      assert.ok(beforeDirs.has(dir), `Leaked temp audio directory after failure: ${dir}`);
    }

    assert.ok(Exit.isFailure(exit));
    const result = await Effect.runPromise(
      Effect.flip(
        Effect.gen(function* () {
          const processor = yield* AudioProcessor;
          return yield* processor.denoiseRefAudio({
            bytes: new Uint8Array([0, 1, 2, 3]),
            filename: "broken.mp3",
            mimeType: "audio/mpeg",
          });
        }).pipe(Effect.provide(AudioProcessor.layer)),
      ),
    );
    assert.ok(result instanceof AudioProcessingError);
  });

  test("layerNoop passes audio bytes and metadata through unchanged", async () => {
    const raw = new Uint8Array([1, 2, 3, 4]);
    const processed = await Effect.runPromise(
      Effect.gen(function* () {
        const processor = yield* AudioProcessor;
        return yield* processor.denoiseRefAudio({
          bytes: raw,
          filename: "clip.mp3",
          mimeType: "audio/mpeg",
        });
      }).pipe(Effect.provide(AudioProcessor.layerNoop)),
    );

    assert.deepEqual(processed.bytes, raw);
    assert.equal(processed.mimeType, "audio/mpeg");
    assert.equal(processed.filename, "clip.mp3");
  });
});

describe("HTTP reference audio noise cancellation", () => {
  const capturedUploads: Array<{
    readonly filename?: string | undefined;
    readonly mimeType?: string | undefined;
    readonly bytes?: Uint8Array | undefined;
  }> = [];

  const mockEngineClient = Layer.succeed(
    EngineClient,
    EngineClient.of({
      health: () => Effect.die("unused"),
      ready: () => Effect.die("unused"),
      updateConfig: () => Effect.die("unused"),
      getStatus: () => Effect.die("unused"),
      shutdown: () => Effect.die("unused"),
      uploadAssets: (_url, _id, _token, assets) => {
        if (assets.refAudio) {
          capturedUploads.push({
            filename: assets.refAudio.filename,
            mimeType: assets.refAudio.mimeType,
            bytes: assets.refAudio.bytes,
          });
        }
        return Effect.succeed({
          ok: true,
          hot_swapped: true,
          assets: {
            has_prompt: false,
            prompt_preview: null,
            has_ref_image: false,
            has_ref_audio: true,
            voice_ready: true,
            video_ready: false,
          },
        });
      },
    }),
  );

  const authShape = makeTestAuthShape();
  const authServices = Context.make(Auth, Auth.of(authShape));

  const infraLayer = Layer.mergeAll(
    NodeCrypto.layer,
    FetchHttpClient.layer,
    NodeWS.layerWebSocketConstructor,
    HttpServer.layerServices,
  );
  const baseServices = Layer.mergeAll(
    Layer.succeed(Auth, Auth.of(authShape)),
    AudioProcessor.layer,
    ObjectStorage.layerMemory({ baseUrl: "http://localhost:3001" }),
    EngineTokenService.layerEphemeral(),
    AssetRepository.layerMemory,
    PersonaRepository.layerMemory,
    InstanceStore.layerMemory,
  ).pipe(Layer.provideMerge(infraLayer));
  const usageLayer = UsageRepository.layerFromStore.pipe(Layer.provideMerge(baseServices));
  const orchestratorLayer = EngineOrchestrator.layer.pipe(
    Layer.provideMerge(OrchestratorConfig.layerFrom(defaultOrchestratorConfig)),
    Layer.provideMerge(ProviderRegistry.layerFrom([])),
    Layer.provideMerge(mockEngineClient),
    Layer.provideMerge(OrchestratorEventBus.layer),
    Layer.provideMerge(usageLayer),
  );

  let readySessionId = "";

  const setupLayer = Layer.effectDiscard(
    Effect.gen(function* () {
      const store = yield* InstanceStore;
      readySessionId = "sess-audio-denoise";
      yield* store.create({
        id: readySessionId,
        userId: "user-1",
        personaId: null,
        status: "ready",
        modalities: ["voice"],
        quality: "standard",
        provider: "local",
        providerInstanceId: "local-1",
        gpuType: "NVIDIA RTX 4090",
        image: "metamorph-engine:voice",
        hourlyRateUsd: 1,
        httpUrl: "http://127.0.0.1:8000",
        wsUrl: "ws://127.0.0.1:8000/ws/session",
        tlsSupported: false,
        webhookSecret: "hook-secret",
        idleTimeoutS: 120,
        disconnectTimeoutS: 30,
        maxDurationS: 7200,
        initialPrompt: null,
        refImageAssetId: null,
        refAudioAssetId: null,
        instances: [
          {
            instanceId: readySessionId,
            modality: "voice",
            status: "ready",
            provider: "local",
            providerInstanceId: "local-1",
            gpuType: "NVIDIA RTX 4090",
            image: "metamorph-engine:voice",
            httpUrl: "http://127.0.0.1:8000",
            wsUrl: "ws://127.0.0.1:8000/ws/session",
            tlsSupported: false,
            webhookSecret: "hook-secret",
            hourlyRateUsd: 1,
            failureReason: null,
            readyAt: null,
            connectedAt: null,
            disconnectedAt: null,
            endedAt: null,
          },
        ],
      });
    }),
  );

  const { handler, dispose } = HttpRouter.toWebHandler(
    Layer.mergeAll(AppRoutes, setupLayer).pipe(Layer.provide(orchestratorLayer)),
    { disableLogger: true },
  );
  const callApi = (request: Request) => handler(request, authServices);

  after(async () => {
    await dispose();
  });

  test("POST /assets denoises ref_audio, stores WAV with updated sha256/byteSize, and rejects corrupt audio", async () => {
    const { wav, inputNoiseRms } = makeNoisyVoiceClipWav();
    const form = new FormData();
    form.set("kind", "ref_audio");
    form.set("file", new Blob([wav], { type: "audio/wav" }), "studio-take.wav");

    const uploadRes = await callApi(
      new Request("http://localhost:3001/assets", {
        method: "POST",
        headers: { "x-test-user": "user-1" },
        body: form,
      }),
    );
    assert.equal(uploadRes.status, 201);
    const asset = (await uploadRes.json()) as {
      readonly mimeType: string;
      readonly name: string;
      readonly byteSize: number;
      readonly sha256: string;
      readonly downloadUrl: string;
    };

    assert.equal(asset.mimeType, "audio/wav");
    assert.equal(asset.name, "studio-take.wav");

    const downloadRes = await callApi(new Request(asset.downloadUrl));
    assert.equal(downloadRes.status, 200);
    const downloadedBytes = new Uint8Array(await downloadRes.arrayBuffer());
    assert.equal(downloadedBytes.byteLength, asset.byteSize);
    assert.equal(createHash("sha256").update(downloadedBytes).digest("hex"), asset.sha256);

    const decoded = decodePcm16Wav(downloadedBytes);
    assert.equal(decoded.sampleRate, 22_050);
    assert.equal(decoded.channels, 1);
    const outputNoiseRms = segmentRms(decoded.samples, decoded.sampleRate, 0.15, 0.9);
    assert.ok(
      outputNoiseRms < inputNoiseRms / 2.5,
      `Expected POST /assets noise RMS to drop >=2.5x (in=${inputNoiseRms.toFixed(4)}, out=${outputNoiseRms.toFixed(4)})`,
    );

    // Custom display name is preserved even after format normalization to WAV
    const customForm = new FormData();
    customForm.set("kind", "ref_audio");
    customForm.set("name", "Narrator Clean");
    customForm.set("file", new Blob([wav], { type: "audio/wav" }), "take2.wav");
    const customRes = await callApi(
      new Request("http://localhost:3001/assets", {
        method: "POST",
        headers: { "x-test-user": "user-1" },
        body: customForm,
      }),
    );
    assert.equal(customRes.status, 201);
    const customJson = (await customRes.json()) as {
      readonly name: string;
      readonly mimeType: string;
    };
    assert.equal(customJson.name, "Narrator Clean");
    assert.equal(customJson.mimeType, "audio/wav");

    // Corrupt audio yields 422 Unprocessable Entity
    const badForm = new FormData();
    badForm.set("kind", "ref_audio");
    badForm.set(
      "file",
      new Blob([new Uint8Array([1, 2, 3, 4])], { type: "audio/mpeg" }),
      "bad.mp3",
    );
    const badRes = await callApi(
      new Request("http://localhost:3001/assets", {
        method: "POST",
        headers: { "x-test-user": "user-1" },
        body: badForm,
      }),
    );
    assert.equal(badRes.status, 422);
  });

  test("POST /sessions/:id/assets denoises ref_audio before forwarding to engine", async () => {
    const { wav, inputNoiseRms } = makeNoisyVoiceClipWav();
    const form = new FormData();
    form.set("ref_audio", new Blob([wav], { type: "audio/wav" }), "live-take.wav");

    const res = await callApi(
      new Request(`http://localhost:3001/sessions/${readySessionId}/assets`, {
        method: "POST",
        headers: { "x-test-user": "user-1" },
        body: form,
      }),
    );
    assert.equal(res.status, 200);
    assert.equal(capturedUploads.length, 1);

    const forwarded = capturedUploads[0]!;
    assert.equal(forwarded.mimeType, "audio/wav");
    assert.equal(forwarded.filename, "live-take.wav");
    const decoded = decodePcm16Wav(forwarded.bytes!);
    assert.equal(decoded.sampleRate, 22_050);
    assert.equal(decoded.channels, 1);
    const outputNoiseRms = segmentRms(decoded.samples, decoded.sampleRate, 0.15, 0.9);
    assert.ok(
      outputNoiseRms < inputNoiseRms / 2.5,
      `Expected POST /sessions/:id/assets noise RMS to drop >=2.5x (in=${inputNoiseRms.toFixed(4)}, out=${outputNoiseRms.toFixed(4)})`,
    );

    const badForm = new FormData();
    badForm.set(
      "ref_audio",
      new Blob([new Uint8Array([9, 8, 7, 6])], { type: "audio/wav" }),
      "bad.wav",
    );
    const badRes = await callApi(
      new Request(`http://localhost:3001/sessions/${readySessionId}/assets`, {
        method: "POST",
        headers: { "x-test-user": "user-1" },
        body: badForm,
      }),
    );
    assert.equal(badRes.status, 422);
  });
});
