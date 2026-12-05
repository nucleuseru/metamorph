import assert from "node:assert/strict";
import type { ChildProcess, SpawnOptions } from "node:child_process";
import { EventEmitter } from "node:events";
import test from "node:test";

import { Effect } from "effect";

import {
  defaultOrchestratorConfig,
  makeLocalProvider,
  resolveHardwareProfile,
  type ProvisionRequest,
} from "../src/index.ts";

class FakeChildProcess extends EventEmitter {
  readonly pid = 42424;
  exitCode: number | null = null;
  killed = false;
  readonly signals: Array<NodeJS.Signals | number | undefined> = [];
  readonly stdout = new EventEmitter();
  readonly stderr = new EventEmitter();

  kill(signal?: NodeJS.Signals | number): boolean {
    this.killed = true;
    this.signals.push(signal);
    this.exitCode = 0;
    this.emit("exit", 0, typeof signal === "string" ? signal : "SIGTERM");
    return true;
  }
}

function makeRequest(modality: "voice" | "video", instanceId: string): ProvisionRequest {
  return {
    instanceId,
    userId: "user-1",
    modality,
    quality: "standard",
    hardware: resolveHardwareProfile({
      modality,
      quality: "standard",
      config: defaultOrchestratorConfig,
    }),
    env: {
      ENGINE_INSTANCE_ID: instanceId,
      ENGINE_USER_ID: "user-1",
      ENGINE_JWT_JWKS_URL: "http://localhost:3001/.well-known/engine-jwks.json",
    },
  };
}

test("makeLocalProvider spawns voice and video mock engines, tracks status, and terminates cleanly", async () => {
  const spawned: Array<{
    cmd: string;
    args: ReadonlyArray<string>;
    options: SpawnOptions;
    child: FakeChildProcess;
  }> = [];
  let nextPort = 18001;

  const provider = await Effect.runPromise(
    makeLocalProvider({
      uvBin: "uv-test",
      cwd: "/tmp",
      host: "127.0.0.1",
      backend: "mock",
      forwardLogs: false,
      allocatePort: async () => nextPort++,
      spawnFn: ((cmd: string, args: ReadonlyArray<string>, options: SpawnOptions) => {
        const child = new FakeChildProcess();
        spawned.push({ cmd, args, options, child });
        return child as unknown as ChildProcess;
      }) as unknown as typeof import("node:child_process").spawn,
    }),
  );

  // 1. Provision voice instance
  const voiceInst = await Effect.runPromise(provider.provision(makeRequest("voice", "inst-v1")));
  assert.equal(voiceInst.provider, "local");
  assert.equal(voiceInst.gpuType, "local-cpu-sim");
  assert.equal(voiceInst.hourlyRateUsd, 0);
  assert.equal(voiceInst.httpUrl, "http://127.0.0.1:18001");
  assert.equal(voiceInst.wsUrl, "ws://127.0.0.1:18001/ws/session");
  assert.equal(voiceInst.tlsSupported, false);

  assert.equal(spawned.length, 1);
  assert.equal(spawned[0]?.cmd, "uv-test");
  assert.deepEqual(spawned[0]?.args, [
    "run",
    "--package",
    "metamorph-engine-voice",
    "metamorph-engine-voice",
  ]);
  assert.equal(spawned[0]?.options.env?.ENGINE_BACKEND, "mock");
  assert.equal(spawned[0]?.options.env?.ENGINE_PORT, "18001");
  assert.equal(spawned[0]?.options.env?.ENGINE_INSTANCE_ID, "inst-v1");

  // 2. Provision video instance
  const videoInst = await Effect.runPromise(provider.provision(makeRequest("video", "inst-vid1")));
  assert.equal(videoInst.httpUrl, "http://127.0.0.1:18002");
  assert.deepEqual(spawned[1]?.args, [
    "run",
    "--package",
    "metamorph-engine-video",
    "metamorph-engine-video",
  ]);

  // 3. Managed list & running status
  const managed = await Effect.runPromise(provider.listManaged);
  assert.equal(managed.length, 2);
  const voiceStatus = await Effect.runPromise(provider.getStatus(voiceInst.providerInstanceId));
  assert.equal(voiceStatus.status, "running");
  assert.equal(voiceStatus.httpUrl, "http://127.0.0.1:18001");

  // 4. Unexpected non-zero exit transitions video instance to failed
  const videoChild = spawned[1]?.child;
  assert.ok(videoChild);
  videoChild.exitCode = 1;
  videoChild.emit("exit", 1, null);
  const videoFailedStatus = await Effect.runPromise(
    provider.getStatus(videoInst.providerInstanceId),
  );
  assert.equal(videoFailedStatus.status, "failed");
  assert.equal(videoFailedStatus.httpUrl, null);

  // 5. Terminate voice instance sends SIGTERM and marks terminated
  await Effect.runPromise(provider.terminate(voiceInst.providerInstanceId));
  assert.deepEqual(spawned[0]?.child.signals, ["SIGTERM"]);
  const afterTerminate = await Effect.runPromise(provider.getStatus(voiceInst.providerInstanceId));
  assert.equal(afterTerminate.status, "terminated");
});
