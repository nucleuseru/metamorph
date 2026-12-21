import {
  TERMINAL_SESSION_STATUSES,
  type AudioStartConfig,
  type SessionConfigPatch,
  type VideoStartConfig,
} from "@metamorph/shared";
import { Config, Effect } from "effect";

import {
  BadGateway,
  Conflict,
  Forbidden,
  NotFound,
  UnprocessableEntity,
  type HotSwapConfigRequest,
  type SessionDetailResponse,
} from "../../api/index.ts";
import { getClientCountryFromRequest } from "../../lib/geo.ts";
import {
  EngineOrchestrator,
  assertSessionControllable,
  type EngineInstanceRecord,
} from "../../orchestrator/index.ts";
import {
  AssetRepository,
  PersonaRepository,
  type PersonaRecord,
} from "../../repositories/index.ts";
import { EngineTokenService } from "../../services/engine-tokens.ts";
import { ObjectStorage } from "../../services/storage.ts";
import { TurnService } from "../../services/turn.ts";
import { assertOwnedAsset } from "../helpers.ts";

const mapOrchestratorAccessError = (err: {
  readonly _tag: string;
  readonly message?: string;
  readonly instanceId?: string;
}) => {
  if (err._tag === "InstanceNotFoundError") {
    return new NotFound({ message: `Session '${err.instanceId ?? "unknown"}' not found.` });
  }
  return new Conflict({ message: err.message ?? "Session is not ready." });
};

export const mapEngineClientError = (err: {
  readonly status?: number | undefined;
  readonly message: string;
}) => {
  if (err.status === 403) return new Forbidden({ message: err.message });
  if (err.status === 404) return new NotFound({ message: err.message });
  if (err.status === 422) return new UnprocessableEntity({ message: err.message });
  if (err.status === 503) return new Conflict({ message: err.message });
  return new BadGateway({ message: err.message });
};

export const makeSessionHelpers = Effect.gen(function* () {
  const orchestrator = yield* EngineOrchestrator;
  const tokenService = yield* EngineTokenService;
  const turnService = yield* TurnService;
  const assets = yield* AssetRepository;
  const personas = yield* PersonaRepository;
  const storage = yield* ObjectStorage;

  const apiPublicBase = (yield* Config.String("API_PUBLIC_URL").pipe(
    Config.orElse(() => Config.String("BETTER_AUTH_URL")),
    Config.withDefault("http://localhost:3001"),
  )).replace(/\/+$/, "");

  const resolveSignedAssetUrl = Effect.fnUntraced(function* (
    userId: string,
    assetId: string | null | undefined,
    expectedKind: "ref_image" | "ref_audio",
  ) {
    if (!assetId) return null;
    const found = yield* assertOwnedAsset(assets, userId, assetId, expectedKind);
    return yield* storage
      .getSignedDownloadUrl({ assetId: found.id, storageKey: found.storageKey })
      .pipe(Effect.orDie);
  });

  const resolveOptionalSignedUrl = (
    assetId: string | null,
    userId: string,
    explicitUrl: string | null | undefined,
  ) => {
    if (explicitUrl !== undefined) return Effect.succeed(explicitUrl);
    if (!assetId) return Effect.succeed(null);
    return assets.getByIdForUser(assetId, userId).pipe(
      Effect.flatMap((a) =>
        a
          ? storage.getSignedDownloadUrl({ assetId: a.id, storageKey: a.storageKey })
          : Effect.succeed(null),
      ),
      Effect.orElseSucceed(() => null),
    );
  };

  const getOwnedSession = (sessionId: string, userId: string) =>
    orchestrator.getSessionForUser(sessionId, userId).pipe(
      Effect.catchTags({
        InstanceNotFoundError: (err) =>
          Effect.fail(new NotFound({ message: `Session '${err.instanceId}' not found.` })),
        StoreError: (err) => Effect.die(err),
      }),
    );

  const getControllableSession = (sessionId: string, userId: string) =>
    getOwnedSession(sessionId, userId).pipe(
      Effect.flatMap((record) =>
        assertSessionControllable(record).pipe(Effect.mapError(mapOrchestratorAccessError)),
      ),
    );

  const formatSession = Effect.fnUntraced(function* (
    record: EngineInstanceRecord,
    options?: {
      readonly includeToken?: boolean | undefined;
      readonly video?: VideoStartConfig | null | undefined;
      readonly audio?: AudioStartConfig | null | undefined;
      readonly explicitRefImageUrl?: string | null | undefined;
      readonly explicitRefAudioUrl?: string | null | undefined;
    },
  ): Effect.fn.Return<SessionDetailResponse> {
    const shouldHydratePersonaConfigs =
      options?.includeToken !== false &&
      record.personaId !== null &&
      (options?.video === undefined || options?.audio === undefined);

    const persona: PersonaRecord | null = shouldHydratePersonaConfigs
      ? yield* personas
          .getByIdForUser(record.personaId!, record.userId)
          .pipe(Effect.orElseSucceed(() => null))
      : null;

    const hydratedVideo =
      options?.video !== undefined
        ? options.video
        : record.modalities.includes("video")
          ? (persona?.videoConfig ?? null)
          : null;
    const hydratedAudio =
      options?.audio !== undefined
        ? options.audio
        : record.modalities.includes("voice")
          ? (persona?.audioConfig ?? null)
          : null;

    const [refImageUrl, refAudioUrl] = yield* Effect.all([
      resolveOptionalSignedUrl(record.refImageAssetId, record.userId, options?.explicitRefImageUrl),
      resolveOptionalSignedUrl(record.refAudioAssetId, record.userId, options?.explicitRefAudioUrl),
    ]);

    const shouldMintCredentials =
      options?.includeToken !== false && !TERMINAL_SESSION_STATUSES.has(record.status);
    const signalingUrl = `${apiPublicBase}/sessions/${encodeURIComponent(record.id)}/webrtc`;
    const clientCountry = shouldMintCredentials ? yield* getClientCountryFromRequest : undefined;

    const [minted, ice] = shouldMintCredentials
      ? yield* Effect.all([
          tokenService
            .mintSessionToken({
              userId: record.userId,
              instanceId: record.authAudience ?? record.id,
              modalities: record.modalities,
            })
            .pipe(Effect.orElseSucceed(() => null)),
          turnService.mintIceServers({
            sessionId: record.id,
            role: "client",
            clientCountry,
          }),
        ])
      : [null, null];

    const primaryConnection = {
      mode: "webrtc" as const,
      signalingUrl,
      httpUrl: record.httpUrl,
      iceServers: ice ? [...ice.iceServers] : [],
      iceServersExpiresAt: ice?.expiresAt ?? null,
      token: minted?.token ?? null,
      tokenExpiresAt: minted?.expiresAt ?? null,
    };

    return {
      id: record.id,
      userId: record.userId,
      personaId: record.personaId,
      status: record.status,
      modalities: [...record.modalities],
      quality: record.quality,
      provider: record.provider,
      gpuType: record.gpuType,
      image: record.image,
      hourlyRateUsd: record.hourlyRateUsd,
      idleTimeoutS: record.idleTimeoutS,
      disconnectTimeoutS: record.disconnectTimeoutS,
      maxDurationS: record.maxDurationS,
      failureReason: record.failureReason,
      activeSeconds: record.activeSeconds,
      estimatedCostUsd: record.estimatedCostUsd,
      readyAt: record.readyAt ? record.readyAt.toISOString() : null,
      connectedAt: record.connectedAt ? record.connectedAt.toISOString() : null,
      disconnectedAt: record.disconnectedAt ? record.disconnectedAt.toISOString() : null,
      endedAt: record.endedAt ? record.endedAt.toISOString() : null,
      createdAt: record.createdAt.toISOString(),
      updatedAt: record.updatedAt.toISOString(),
      connection: primaryConnection,
      initialConfig: {
        prompt: record.initialPrompt,
        refImageUrl,
        refAudioUrl,
        video: hydratedVideo,
        audio: hydratedAudio,
      },
    };
  });

  const resolveConfigPatch = Effect.fnUntraced(function* (
    userId: string,
    record: Pick<EngineInstanceRecord, "modalities">,
    payload: HotSwapConfigRequest,
  ) {
    const personaRecord = payload.personaId
      ? yield* personas.getByIdForUser(payload.personaId, userId).pipe(Effect.orDie)
      : null;
    if (payload.personaId && !personaRecord) {
      return yield* new NotFound({
        message: `Persona '${payload.personaId}' not found.`,
      });
    }

    const hasVideo = record.modalities.includes("video");
    const hasVoice = record.modalities.includes("voice");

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
        : hasVoice && payload.refAudioUrl === undefined && payload.refAudioBase64 === undefined
          ? personaRecord?.refAudioAssetId
          : null;

    const [signedImgUrl, signedAudUrl] = yield* Effect.all([
      resolveSignedAssetUrl(userId, effectiveRefImageAssetId, "ref_image"),
      resolveSignedAssetUrl(userId, effectiveRefAudioAssetId, "ref_audio"),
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

    const patch: SessionConfigPatch = {
      ...(patchPrompt !== undefined ? { prompt: patchPrompt } : {}),
      ...(patchRefImageUrl !== undefined ? { ref_image_url: patchRefImageUrl } : {}),
      ...(payload.refImageBase64 !== undefined ? { ref_image_base64: payload.refImageBase64 } : {}),
      ...(payload.clearRefImage !== undefined ? { clear_ref_image: payload.clearRefImage } : {}),
      ...(patchVideo !== undefined ? { video: patchVideo } : {}),
      ...(patchRefAudioUrl !== undefined ? { ref_audio_url: patchRefAudioUrl } : {}),
      ...(payload.refAudioBase64 !== undefined ? { ref_audio_base64: payload.refAudioBase64 } : {}),
      ...(patchAudio !== undefined ? { audio: patchAudio } : {}),
    };
    return patch;
  });

  const mintShortLivedToken = (
    userId: string,
    record: Pick<EngineInstanceRecord, "id" | "authAudience" | "modalities">,
  ) =>
    tokenService
      .mintSessionToken({
        userId,
        instanceId: record.authAudience ?? record.id,
        modalities: record.modalities,
        ttlSeconds: 120,
      })
      .pipe(Effect.orDie);

  const mintPeerToken = (
    userId: string,
    record: Pick<EngineInstanceRecord, "id" | "authAudience" | "modalities">,
  ) =>
    tokenService
      .mintSessionToken({
        userId,
        instanceId: record.authAudience ?? record.id,
        modalities: record.modalities,
      })
      .pipe(Effect.orDie);

  return {
    resolveSignedAssetUrl,
    resolveConfigPatch,
    getOwnedSession,
    getControllableSession,
    formatSession,
    mintShortLivedToken,
    mintPeerToken,
  };
});

export type SessionHelpers = Effect.Success<typeof makeSessionHelpers>;
