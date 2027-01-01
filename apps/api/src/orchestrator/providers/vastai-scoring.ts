import { Schema } from "effect";

import type { ProvisionRequest } from "../provider.ts";
import type { HostReputationSummary, MachineStatsRecord } from "../telemetry.ts";

const EMPTY_REGION_SET: ReadonlySet<string> = new Set();

export const VastOffer = Schema.Struct({
  id: Schema.Int,
  machine_id: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  host_id: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  gpu_name: Schema.optionalKey(Schema.String),
  gpu_ram: Schema.optionalKey(Schema.Finite),
  dph_total: Schema.optionalKey(Schema.Finite),
  dlperf: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  gpu_mem_bw: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  pcie_bw: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  cpu_ram: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  cpu_cores_effective: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  cpu_ghz: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  disk_bw: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_down: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_up: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_down_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  inet_up_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  storage_cost: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  reliability: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  duration: Schema.optionalKey(Schema.NullOr(Schema.Finite)),
  static_ip: Schema.optionalKey(Schema.NullOr(Schema.Boolean)),
  hosting_type: Schema.optionalKey(Schema.NullOr(Schema.Int)),
  geolocation: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export type VastOfferInfo = typeof VastOffer.Type;

export const DEFAULT_EXPECTED_SESSION_HOURS = 1.0;

const ENGINE_IMAGE_GB = 3.7;
const FULL_MODEL_DOWNLOAD_GB = 49.0;
const FULL_COMPILE_CACHE_GB = 1.0;
const IMAGE_EXTRACT_MULTIPLIER = 2.2;
const VOICE_EGRESS_GB_PER_HR = 0.05;
const FULL_EGRESS_GB_PER_HR = 3.6;
const FAILURE_COOLDOWN_WINDOW_MS = 30 * 60 * 1000;

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));

const positiveOrFallback = (value: number | null | undefined, fallback: number): number =>
  value != null && Number.isFinite(value) && value > 0 ? value : fallback;

/** Extracts a sanitized cache tag segment from an engine container image reference. */
export const normalizeCompileCacheTag = (image: string): string => {
  const withoutDigest = image.split("@")[0] ?? image;
  const lastSlash = withoutDigest.lastIndexOf("/");
  const lastColon = withoutDigest.lastIndexOf(":");
  const rawTag = lastColon > lastSlash ? withoutDigest.slice(lastColon + 1) : "latest";
  const slug = rawTag
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return slug || "latest";
};

/** Extracts a 2-letter uppercase ISO country code from Vast.ai `geolocation` strings (e.g. `"Frankfurt, DE"` -> `"DE"`). */
export const extractVastCountryCode = (geolocation: string | null | undefined): string | null => {
  if (!geolocation) return null;
  const trimmed = geolocation.trim();
  if (trimmed === "") return null;
  const match = /(?:^|[,\s])([A-Za-z]{2})$/.exec(trimmed);
  return match?.[1] ? match[1].toUpperCase() : null;
};

interface ScoreVastOfferOptions {
  readonly cachedMachineIds?: ReadonlySet<number> | undefined;
  readonly expectedSessionHours?: number | undefined;
  readonly preferredRegions?: ReadonlySet<string> | undefined;
  readonly machineStats?: MachineStatsRecord | undefined;
  readonly hostReputation?: HostReputationSummary | undefined;
  readonly nowMs?: number | undefined;
}

interface VastOfferScore {
  readonly total: number;
  readonly effectiveDphUsd: number;
  readonly estimatedSessionCostUsd: number;
  readonly estimatedStartupS: number;
  readonly imagePullS: number;
  readonly modelDownloadS: number;
  readonly cached: boolean;
  readonly inPreferredRegion: boolean;
  readonly telemetryMult: number;
}

const computeTelemetryMultiplier = (
  machineStats: MachineStatsRecord | undefined,
  hostReputation: HostReputationSummary | undefined,
  nowMs: number,
): number => {
  if (!machineStats && !hostReputation) return 1.0;

  const consecutiveFailures = Math.max(
    machineStats?.consecutiveFailures ?? 0,
    hostReputation?.consecutiveFailures ?? 0,
  );
  const machineFailMs = machineStats?.lastFailureAt?.getTime() ?? null;
  const hostFailMs = hostReputation?.lastFailureAt?.getTime() ?? null;
  const latestFailureMs =
    machineFailMs !== null && hostFailMs !== null
      ? Math.max(machineFailMs, hostFailMs)
      : (machineFailMs ?? hostFailMs);

  if (consecutiveFailures > 0) {
    if (latestFailureMs !== null && nowMs - latestFailureMs <= FAILURE_COOLDOWN_WINDOW_MS) {
      if (consecutiveFailures === 1) return 1.45;
      if (consecutiveFailures === 2) return 2.2;
      return 3.5;
    }
    const totalFailures = Math.max(
      machineStats?.failureCount ?? 0,
      hostReputation?.failureCount ?? 0,
    );
    const totalSuccesses = Math.max(
      machineStats?.successCount ?? 0,
      hostReputation?.successCount ?? 0,
    );
    const failureRate = totalFailures / Math.max(1, totalFailures + totalSuccesses);
    return 1 + 0.5 * failureRate;
  }

  if (machineStats && machineStats.failureCount > 0) {
    const failureRate =
      machineStats.failureCount /
      Math.max(1, machineStats.failureCount + machineStats.successCount);
    return 1 + 0.25 * failureRate;
  }

  if (machineStats && machineStats.successCount >= 2) {
    return 0.95;
  }

  return 1.0;
};

/**
 * Scores a Vast.ai offer using a physics-based startup time model (image pull + layer extraction
 * + 49 GB model download/load for full) and total effective session cost over `expectedSessionHours`,
 * blended with observed per-machine/host telemetry, reliability, datacenter peering, optional
 * region preference (global by default), and confirmed cache affinity.
 */
export const scoreVastOffer = (
  offer: VastOfferInfo,
  request: ProvisionRequest,
  options: ScoreVastOfferOptions = {},
): VastOfferScore => {
  const enableVideo = request.hardware.enableVideo;
  const sessionHours = Math.max(
    0.1,
    options.expectedSessionHours ?? DEFAULT_EXPECTED_SESSION_HOURS,
  );
  const preferredRegions = options.preferredRegions ?? EMPTY_REGION_SET;
  const machineStats = options.machineStats;
  const hostReputation = options.hostReputation;
  const nowMs = options.nowMs ?? Date.now();
  const cached =
    Boolean(machineStats?.imageCached) ||
    (offer.machine_id != null && (options.cachedMachineIds?.has(offer.machine_id) ?? false));

  const inetDownMbps = positiveOrFallback(offer.inet_down, enableVideo ? 800 : 400);
  const diskBwMBps = positiveOrFallback(offer.disk_bw, 500);
  const pcieBwGbps = positiveOrFallback(offer.pcie_bw, 12);
  const coresFactor =
    offer.cpu_cores_effective != null &&
    Number.isFinite(offer.cpu_cores_effective) &&
    offer.cpu_cores_effective > 0
      ? clamp(offer.cpu_cores_effective / 8, 0.55, 1.15)
      : 0.85;
  const ghzFactor =
    offer.cpu_ghz != null && Number.isFinite(offer.cpu_ghz) && offer.cpu_ghz > 0
      ? clamp(offer.cpu_ghz / 3.0, 0.75, 1.15)
      : 1.0;
  const cpuExtractFactor = coresFactor * ghzFactor;

  let imagePullS: number;
  if (cached) {
    imagePullS = 5;
  } else {
    const effImageDownMbps = Math.min(inetDownMbps * 0.65, 2000);
    const wireS = (ENGINE_IMAGE_GB * 8000) / effImageDownMbps;
    const effExtractMBps = clamp(diskBwMBps * 0.4 * cpuExtractFactor, 40, 1200);
    const extractS = (ENGINE_IMAGE_GB * IMAGE_EXTRACT_MULTIPLIER * 1000) / effExtractMBps;
    const syntheticImagePullS = Math.max(wireS, extractS) + 0.25 * Math.min(wireS, extractS) + 8;
    imagePullS =
      machineStats?.avgImagePullS != null
        ? 0.75 * machineStats.avgImagePullS + 0.25 * syntheticImagePullS
        : syntheticImagePullS;
  }

  let modelDownloadS = 0;
  let paidWarmupS = 10;
  if (enableVideo) {
    const effModelNetMBps = Math.min((inetDownMbps * 0.65) / 8, 600);
    const effModelDiskMBps = Math.max(80, diskBwMBps * 0.7);
    const modelBottleneckMBps = Math.min(effModelNetMBps, effModelDiskMBps);
    modelDownloadS = (FULL_MODEL_DOWNLOAD_GB * 1000) / modelBottleneckMBps;
    const modelLoadMBps = clamp(Math.min(diskBwMBps * 0.85, pcieBwGbps * 500), 300, 5000);
    const modelLoadS = (FULL_MODEL_DOWNLOAD_GB * 1000) / modelLoadMBps;
    paidWarmupS = modelDownloadS + modelLoadS + 25;
  }
  const observedWarmupS = enableVideo
    ? machineStats?.avgVideoWarmupS
    : machineStats?.avgVoiceWarmupS;
  if (observedWarmupS != null) {
    paidWarmupS = 0.75 * observedWarmupS + 0.25 * paidWarmupS;
  }

  const estimatedStartupS = imagePullS + paidWarmupS;

  const baseDph = Math.max(0, offer.dph_total ?? (enableVideo ? 2.0 : 0.5));
  const computeCostUsd = baseDph * (sessionHours + paidWarmupS / 3600);
  const storageCostUsd =
    ((Math.max(0, offer.storage_cost ?? 0) * request.hardware.diskGb) / 730) *
    (sessionHours + estimatedStartupS / 3600);
  const downGb = enableVideo
    ? (cached ? 0 : ENGINE_IMAGE_GB) + FULL_MODEL_DOWNLOAD_GB + FULL_COMPILE_CACHE_GB
    : cached
      ? 0.1
      : ENGINE_IMAGE_GB;
  const upGb = (enableVideo ? FULL_EGRESS_GB_PER_HR : VOICE_EGRESS_GB_PER_HR) * sessionHours;
  const networkCostUsd =
    Math.max(0, offer.inet_down_cost ?? 0) * downGb + Math.max(0, offer.inet_up_cost ?? 0) * upGb;

  const estimatedSessionCostUsd = computeCostUsd + storageCostUsd + networkCostUsd;
  const effectiveDphUsd = estimatedSessionCostUsd / sessionHours;

  const waitUsdPerMin = enableVideo ? 0.1 : 0.04;
  const waitPenaltyUsd = (estimatedStartupS / 60) * waitUsdPerMin;
  const cacheAffinityCreditUsd = cached ? (enableVideo ? 0.12 : 0.03) : 0;

  const reliability =
    offer.reliability != null && Number.isFinite(offer.reliability) ? offer.reliability : 0.97;
  const reliabilityMult = 1 + Math.max(0, 0.995 - reliability) * 4;
  const durationMult =
    offer.duration != null &&
    Number.isFinite(offer.duration) &&
    offer.duration < sessionHours * 7200
      ? 1.05
      : 1.0;
  const hostTierMult = offer.hosting_type === 1 ? 0.96 : offer.static_ip ? 0.98 : 1.0;
  const telemetryMult = computeTelemetryMultiplier(machineStats, hostReputation, nowMs);

  const countryCode = extractVastCountryCode(offer.geolocation);
  const inPreferredRegion =
    preferredRegions.size > 0 && countryCode !== null && preferredRegions.has(countryCode);
  let regionMult = 1.0;
  if (preferredRegions.size > 0) {
    if (countryCode === null) {
      regionMult = 1.04;
    } else if (!inPreferredRegion) {
      regionMult = 1.22;
    }
  }

  const adjustedObjectiveUsd = Math.max(
    0.001,
    (estimatedSessionCostUsd + waitPenaltyUsd - cacheAffinityCreditUsd) *
      reliabilityMult *
      durationMult *
      hostTierMult *
      telemetryMult *
      regionMult,
  );
  const pivotUsd = enableVideo ? 1.5 : 0.25;
  const total = 1 / (1 + adjustedObjectiveUsd / pivotUsd);

  return {
    total,
    effectiveDphUsd,
    estimatedSessionCostUsd,
    estimatedStartupS,
    imagePullS,
    modelDownloadS,
    cached,
    inPreferredRegion,
    telemetryMult,
  };
};
