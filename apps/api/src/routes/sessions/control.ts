import { EngineClient, OrchestratorEventBus } from "@metamorph/orchestrator";
import {
  TERMINAL_SESSION_STATUSES,
  type BootstrapStatus,
  type EngineConfigUpdateResponse,
  type EngineSessionStatusResponse,
  type Modality,
  type SessionConfigPatch,
  type SessionEngineStatusResponse,
} from "@metamorph/shared";
import { Effect, Stream } from "effect";
import type { HttpApiBuilder } from "effect/http-api";

import {
  BadRequest,
  Conflict,
  Forbidden,
  NotFound,
  PayloadTooLarge,
  UnprocessableEntity,
} from "../../api/index.ts";
import type { SessionsGroup } from "../../api/sessions.ts";
import { CurrentSession } from "../../middleware/auth.ts";
import { PersonaRepository } from "../../repositories/index.ts";
import {
  ALLOWED_AUDIO_MIME,
  AudioProcessor,
  normalizeMime,
} from "../../services/audio-processor.ts";
import { EngineTokenService } from "../../services/engine-tokens.ts";
import { mapMultipartError } from "../helpers.ts";
import { mapEngineClientError, type SessionHelpers } from "./helpers.ts";

const MAX_REF_IMAGE_BYTES = 15 * 1024 * 1024;
const MAX_REF_AUDIO_BYTES = 25 * 1024 * 1024;

type LifecycleHandled = "create" | "list" | "active" | "get" | "stop" | "events";

const minNullable = (values: ReadonlyArray<number | null | undefined>): number | null => {
  let result: number | null = null;
  for (const v of values) {
    if (typeof v === "number") {
      result = result === null ? v : Math.min(result, v);
    }
  }
  return result;
};

const mergeBootstrapStatus = (
  entries: ReadonlyArray<{ readonly modality: Modality; readonly assets: BootstrapStatus }>,
): BootstrapStatus => {
  const video = entries.find((e) => e.modality === "video")?.assets;
  const voice = entries.find((e) => e.modality === "voice")?.assets;
  return {
    has_prompt: video?.has_prompt ?? false,
    prompt_preview: video?.prompt_preview ?? null,
    has_ref_image: video?.has_ref_image ?? false,
    has_ref_audio: voice?.has_ref_audio ?? false,
    voice_ready: voice?.voice_ready ?? false,
    video_ready: video?.video_ready ?? false,
  };
};

const mergeEngineStatuses = (
  sessionId: string,
  modalities: ReadonlyArray<Modality>,
  entries: ReadonlyArray<{
    readonly modality: Modality;
    readonly status: EngineSessionStatusResponse;
  }>,
): SessionEngineStatusResponse => {
  if (entries.length === 1) {
    const single = entries[0]!.status;
    return {
      instance_id: single.instance_id,
      user_id: single.user_id ?? null,
      lifecycle_state: single.lifecycle_state,
      enabled_modalities: [single.modality],
      connected: single.connected,
      active_session_id: single.active_session_id ?? null,
      disconnect_countdown_s: single.disconnect_countdown_s ?? null,
      idle_countdown_s: single.idle_countdown_s ?? null,
      assets: single.assets,
      sync: single.sync,
    };
  }
  const video = entries.find((e) => e.modality === "video")?.status;
  const voice = entries.find((e) => e.modality === "voice")?.status;
  const primary = video ?? voice ?? entries[0]!.status;
  return {
    instance_id: sessionId,
    user_id: primary.user_id ?? null,
    lifecycle_state: primary.lifecycle_state,
    enabled_modalities: [...modalities],
    connected: entries.some((e) => e.status.connected),
    active_session_id: primary.active_session_id ?? null,
    disconnect_countdown_s: minNullable(entries.map((e) => e.status.disconnect_countdown_s)),
    idle_countdown_s: minNullable(entries.map((e) => e.status.idle_countdown_s)),
    assets: mergeBootstrapStatus(
      entries.map((e) => ({ modality: e.modality, assets: e.status.assets })),
    ),
    sync: {
      video_latency_ms: video?.sync.video_latency_ms ?? 0,
      audio_latency_ms: voice?.sync.audio_latency_ms ?? 0,
    },
  };
};

const mergeConfigUpdateResponses = (
  entries: ReadonlyArray<{
    readonly modality: Modality;
    readonly response: EngineConfigUpdateResponse;
  }>,
): EngineConfigUpdateResponse => {
  if (entries.length === 1) {
    return entries[0]!.response;
  }
  return {
    ok: entries.every((e) => e.response.ok),
    hot_swapped: entries.some((e) => e.response.hot_swapped),
    assets: mergeBootstrapStatus(
      entries.map((e) => ({ modality: e.modality, assets: e.response.assets })),
    ),
  };
};

export const makeSessionControlHandlers = <R>(
  handlers: HttpApiBuilder.Handlers<R, typeof SessionsGroup.endpoints, LifecycleHandled>,
  helpers: SessionHelpers,
) =>
  Effect.gen(function* () {
    const engineClient = yield* EngineClient;
    const eventBus = yield* OrchestratorEventBus;
    const tokenService = yield* EngineTokenService;
    const personas = yield* PersonaRepository;
    const audioProcessor = yield* AudioProcessor;

    const {
      resolveSignedAssetUrl,
      getOwnedSession,
      getControllableSession,
      mintShortLivedTokenForInstance,
    } = helpers;

    return handlers
      .handle("mintToken", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const found = yield* getOwnedSession(params.id, user.id);

          if (TERMINAL_SESSION_STATUSES.has(found.status) || found.status === "stopping") {
            return yield* new Conflict({
              message: `Cannot mint token for session '${found.id}' in status '${found.status}'.`,
            });
          }

          const requestedModalities = payload?.modalities ?? found.modalities;
          for (const mod of requestedModalities) {
            if (!found.modalities.includes(mod)) {
              return yield* new Forbidden({
                message: `Modality '${mod}' is not enabled on session '${found.id}'.`,
              });
            }
          }

          if (found.instances.length > 1 && requestedModalities.length !== 1) {
            return yield* new BadRequest({
              message:
                "Dual-modality sessions require specifying a single modality ('voice' or 'video') when minting a token.",
            });
          }

          if (
            payload?.ttlSeconds !== undefined &&
            (payload.ttlSeconds < 60 || payload.ttlSeconds > 3600)
          ) {
            return yield* new BadRequest({
              message: "ttlSeconds must be between 60 and 3600 seconds.",
            });
          }

          const targetModality = requestedModalities[0]!;
          const targetInst =
            found.instances.find((inst) => inst.modality === targetModality) ?? found.instances[0]!;

          return yield* tokenService
            .mintSessionToken({
              userId: user.id,
              instanceId: targetInst.instanceId,
              modalities: [targetInst.modality],
              ttlSeconds: payload?.ttlSeconds,
            })
            .pipe(Effect.orDie);
        }),
      )
      .handle("engineStatus", ({ params }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);

          const results = yield* Effect.forEach(
            ready.instances,
            (inst) =>
              Effect.gen(function* () {
                const { token } = yield* mintShortLivedTokenForInstance(user.id, inst);
                const status = yield* engineClient
                  .getStatus(inst.httpUrl, inst.instanceId, token)
                  .pipe(Effect.mapError(mapEngineClientError));
                return { modality: inst.modality, status };
              }),
            { concurrency: "unbounded" },
          );

          return mergeEngineStatuses(ready.id, ready.modalities, results);
        }),
      )
      .handle("updateConfig", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);

          const personaRecord = payload.personaId
            ? yield* personas.getByIdForUser(payload.personaId, user.id).pipe(Effect.orDie)
            : null;
          if (payload.personaId && !personaRecord) {
            return yield* new NotFound({
              message: `Persona '${payload.personaId}' not found.`,
            });
          }

          const hasVideo = ready.modalities.includes("video");
          const hasVoice = ready.modalities.includes("voice");

          const effectiveRefImageAssetId =
            payload.refImageAssetId !== undefined
              ? payload.refImageAssetId
              : hasVideo &&
                  !payload.clearRefImage &&
                  payload.refImageUrl === undefined &&
                  payload.refImageBase64 === undefined
                ? personaRecord?.refImageAssetId
                : null;
          const effectiveRefAudioAssetId =
            payload.refAudioAssetId !== undefined
              ? payload.refAudioAssetId
              : hasVoice &&
                  payload.refAudioUrl === undefined &&
                  payload.refAudioBase64 === undefined
                ? personaRecord?.refAudioAssetId
                : null;

          const [signedImgUrl, signedAudUrl] = yield* Effect.all([
            resolveSignedAssetUrl(user.id, effectiveRefImageAssetId, "ref_image"),
            resolveSignedAssetUrl(user.id, effectiveRefAudioAssetId, "ref_audio"),
          ]);

          const patchPrompt =
            payload.prompt !== undefined
              ? payload.prompt
              : hasVideo
                ? (personaRecord?.prompt ?? undefined)
                : undefined;
          const patchRefImageUrl =
            payload.refImageUrl !== undefined ? payload.refImageUrl : (signedImgUrl ?? undefined);
          const patchRefAudioUrl =
            payload.refAudioUrl !== undefined ? payload.refAudioUrl : (signedAudUrl ?? undefined);
          const patchVideo =
            payload.video !== undefined
              ? payload.video
              : hasVideo
                ? (personaRecord?.videoConfig ?? undefined)
                : undefined;
          const patchAudio =
            payload.audio !== undefined
              ? payload.audio
              : hasVoice
                ? (personaRecord?.audioConfig ?? undefined)
                : undefined;

          const videoPatch: SessionConfigPatch = {
            ...(patchPrompt !== undefined ? { prompt: patchPrompt } : {}),
            ...(patchRefImageUrl !== undefined ? { ref_image_url: patchRefImageUrl } : {}),
            ...(payload.refImageBase64 !== undefined
              ? { ref_image_base64: payload.refImageBase64 }
              : {}),
            ...(payload.clearRefImage !== undefined
              ? { clear_ref_image: payload.clearRefImage }
              : {}),
            ...(patchVideo !== undefined ? { video: patchVideo } : {}),
          };

          const voicePatch: SessionConfigPatch = {
            ...(patchRefAudioUrl !== undefined ? { ref_audio_url: patchRefAudioUrl } : {}),
            ...(payload.refAudioBase64 !== undefined
              ? { ref_audio_base64: payload.refAudioBase64 }
              : {}),
            ...(patchAudio !== undefined ? { audio: patchAudio } : {}),
          };

          const targets: Array<{
            readonly inst: (typeof ready.instances)[number];
            readonly patch: SessionConfigPatch;
          }> = [];

          const videoInst = ready.instances.find((i) => i.modality === "video");
          const voiceInst = ready.instances.find((i) => i.modality === "voice");

          if (videoInst && Object.keys(videoPatch).length > 0) {
            targets.push({ inst: videoInst, patch: videoPatch });
          }
          if (voiceInst && Object.keys(voicePatch).length > 0) {
            targets.push({ inst: voiceInst, patch: voicePatch });
          }

          // Fallback for empty patch: forward to primary instance to keep response shape consistent
          if (targets.length === 0) {
            const primary = videoInst ?? voiceInst ?? ready.instances[0]!;
            targets.push({
              inst: primary,
              patch: primary.modality === "video" ? videoPatch : voicePatch,
            });
          }

          const results = yield* Effect.forEach(
            targets,
            ({ inst, patch }) =>
              Effect.gen(function* () {
                const { token } = yield* mintShortLivedTokenForInstance(user.id, inst);
                const response = yield* engineClient
                  .updateConfig(inst.httpUrl, inst.instanceId, token, patch)
                  .pipe(Effect.mapError(mapEngineClientError));
                return { modality: inst.modality, response };
              }),
            { concurrency: "unbounded" },
          );

          const res = mergeConfigUpdateResponses(results);

          yield* eventBus.publish({
            type: "session_config_updated",
            sessionId: ready.id,
            result: res,
            timestamp: new Date().toISOString(),
          });

          return res;
        }),
      )
      .handle("uploadAssets", ({ params, payload }) =>
        Effect.gen(function* () {
          const { user } = yield* CurrentSession;
          const ready = yield* getControllableSession(params.id, user.id);

          let prompt: string | undefined;
          let clearRefImage: boolean | undefined;
          let refImage:
            | { readonly bytes: Uint8Array; readonly filename: string; readonly mimeType: string }
            | undefined;
          let refAudio:
            | { readonly bytes: Uint8Array; readonly filename: string; readonly mimeType: string }
            | undefined;

          yield* Stream.runForEach(payload, (part) =>
            Effect.gen(function* () {
              if (part._tag === "Field") {
                if (part.key === "prompt") prompt = part.value;
                if (part.key === "clear_ref_image") {
                  clearRefImage = part.value.trim().toLowerCase() === "true";
                }
                return;
              }
              if (part.key === "ref_image") {
                const bytes = yield* part.contentEffect;
                refImage = { bytes, filename: part.name, mimeType: part.contentType };
              } else if (part.key === "ref_audio") {
                const bytes = yield* part.contentEffect;
                refAudio = { bytes, filename: part.name, mimeType: part.contentType };
              }
            }),
          ).pipe(Effect.mapError((err) => mapMultipartError(err, "Upload too large")));

          if (refImage && refImage.bytes.byteLength > MAX_REF_IMAGE_BYTES) {
            return yield* new PayloadTooLarge({
              message: `ref_image exceeds ${MAX_REF_IMAGE_BYTES} bytes.`,
            });
          }

          let processedRefAudio = refAudio;
          if (refAudio) {
            if (refAudio.bytes.byteLength === 0) {
              return yield* new BadRequest({ message: "Uploaded 'ref_audio' part is empty." });
            }
            if (refAudio.bytes.byteLength > MAX_REF_AUDIO_BYTES) {
              return yield* new PayloadTooLarge({
                message: `ref_audio exceeds ${MAX_REF_AUDIO_BYTES} bytes.`,
              });
            }
            const normalizedAudioMime = normalizeMime(refAudio.mimeType);
            if (!ALLOWED_AUDIO_MIME.has(normalizedAudioMime)) {
              return yield* new UnprocessableEntity({
                message: `Unsupported MIME type '${normalizedAudioMime || "unknown"}' for 'ref_audio'.`,
              });
            }
            processedRefAudio = yield* audioProcessor
              .denoiseRefAudio({
                bytes: refAudio.bytes,
                filename: refAudio.filename,
                mimeType: normalizedAudioMime,
              })
              .pipe(Effect.mapError((err) => new UnprocessableEntity({ message: err.message })));
            if (processedRefAudio.bytes.byteLength > MAX_REF_AUDIO_BYTES) {
              return yield* new PayloadTooLarge({
                message: `ref_audio exceeds ${MAX_REF_AUDIO_BYTES} bytes.`,
              });
            }
          }

          const videoInst = ready.instances.find((i) => i.modality === "video");
          const voiceInst = ready.instances.find((i) => i.modality === "voice");

          const hasVideoParts =
            prompt !== undefined || clearRefImage !== undefined || refImage !== undefined;
          const hasVoiceParts = processedRefAudio !== undefined;

          const uploadTargets: Array<{
            readonly inst: (typeof ready.instances)[number];
            readonly upload: {
              readonly prompt?: string | undefined;
              readonly clearRefImage?: boolean | undefined;
              readonly refImage?: typeof refImage;
              readonly refAudio?: typeof processedRefAudio;
            };
          }> = [];

          if (videoInst && hasVideoParts) {
            uploadTargets.push({
              inst: videoInst,
              upload: { prompt, clearRefImage, refImage },
            });
          }
          if (voiceInst && hasVoiceParts) {
            uploadTargets.push({
              inst: voiceInst,
              upload: { refAudio: processedRefAudio },
            });
          }

          if (uploadTargets.length === 0) {
            const primary = videoInst ?? voiceInst ?? ready.instances[0]!;
            uploadTargets.push({
              inst: primary,
              upload: { prompt, clearRefImage, refImage, refAudio: processedRefAudio },
            });
          }

          const results = yield* Effect.forEach(
            uploadTargets,
            ({ inst, upload }) =>
              Effect.gen(function* () {
                const { token } = yield* mintShortLivedTokenForInstance(user.id, inst);
                const response = yield* engineClient
                  .uploadAssets(inst.httpUrl, inst.instanceId, token, upload)
                  .pipe(Effect.mapError(mapEngineClientError));
                return { modality: inst.modality, response };
              }),
            { concurrency: "unbounded" },
          );

          const res = mergeConfigUpdateResponses(results);

          yield* eventBus.publish({
            type: "session_config_updated",
            sessionId: ready.id,
            result: res,
            timestamp: new Date().toISOString(),
          });

          return res;
        }),
      );
  });
