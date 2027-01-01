export interface RxStatsSample {
  readonly received: number;
  readonly lost: number;
  readonly jbDelayS?: number;
  readonly jbEmitted?: number;
}

interface NetworkStatsControlPayload {
  readonly type: "network_stats";
  readonly rx_loss_fraction?: number;
  readonly rtt_ms?: number;
  readonly jitter_ms?: number;
  readonly available_downlink_bps?: number;
  readonly audio_jitter_buffer_ms?: number;
  readonly video_jitter_buffer_ms?: number;
}

/**
 * Extracts packet loss, RTT, jitter, downlink BWE, and audio/video jitter buffer averages
 * from a WebRTC `RTCStatsReport`, updating `prevRxStats` and `lastJitterBufferMs` in place.
 */
export function extractNetworkStatsSample(
  report: RTCStatsReport,
  prevRxStats: Map<string, RxStatsSample>,
  lastJitterBufferMs: { audio: number | null; video: number | null },
): NetworkStatsControlPayload | null {
  let maxLoss: number | undefined;
  let maxJitterMs: number | undefined;
  let rttMs: number | undefined;
  let availableDownlinkBps: number | undefined;
  let audioJitterBufferMs: number | undefined;
  let videoJitterBufferMs: number | undefined;

  report.forEach((rawStat) => {
    const stat = rawStat as Record<string, unknown>;
    const kind = stat["type"];
    if (kind === "inbound-rtp") {
      const id = String(stat["id"] ?? stat["ssrc"] ?? "inbound");
      const received = Number(stat["packetsReceived"] ?? 0);
      const lost = Number(stat["packetsLost"] ?? 0);
      const mediaKind = String(stat["kind"] ?? stat["mediaType"] ?? "");
      const rawJbDelayS = stat["jitterBufferDelay"];
      const rawJbEmitted = stat["jitterBufferEmittedCount"];
      const jbDelayS = typeof rawJbDelayS === "number" ? rawJbDelayS : Number.NaN;
      const jbEmitted = typeof rawJbEmitted === "number" ? rawJbEmitted : Number.NaN;
      const hasJbSample =
        Number.isFinite(jbDelayS) && jbDelayS >= 0 && Number.isFinite(jbEmitted) && jbEmitted >= 0;

      const prev = prevRxStats.get(id);
      if (prev) {
        const dRecv = Math.max(0, received - prev.received);
        const dLost = Math.max(0, lost - prev.lost);
        const total = dRecv + dLost;
        if (total > 0) {
          const frac = Math.min(1, dLost / total);
          maxLoss = maxLoss === undefined ? frac : Math.max(maxLoss, frac);
        }
        if (hasJbSample && prev.jbDelayS !== undefined && prev.jbEmitted !== undefined) {
          const dDelay = jbDelayS - prev.jbDelayS;
          const dEmitted = jbEmitted - prev.jbEmitted;
          if (dDelay >= 0 && dEmitted > 0) {
            const avgMs = (dDelay / dEmitted) * 1000;
            if (mediaKind === "audio") {
              audioJitterBufferMs = avgMs;
              lastJitterBufferMs.audio = Number(avgMs.toFixed(1));
            } else if (mediaKind === "video") {
              videoJitterBufferMs = avgMs;
              lastJitterBufferMs.video = Number(avgMs.toFixed(1));
            }
          }
        }
      }
      prevRxStats.set(id, {
        received,
        lost,
        ...(hasJbSample ? { jbDelayS, jbEmitted } : {}),
      });

      const jitterS = Number(stat["jitter"]);
      if (Number.isFinite(jitterS) && jitterS >= 0) {
        const jMs = jitterS * 1000;
        maxJitterMs = maxJitterMs === undefined ? jMs : Math.max(maxJitterMs, jMs);
      }
    } else if (kind === "candidate-pair") {
      const state = stat["state"];
      const selected = stat["nominated"] === true || state === "succeeded";
      if (!selected) return;
      const curRttS = Number(stat["currentRoundTripTime"]);
      if (Number.isFinite(curRttS) && curRttS >= 0) {
        rttMs = curRttS * 1000;
      }
      const bwe = Number(stat["availableIncomingBitrate"]);
      if (Number.isFinite(bwe) && bwe > 0) {
        availableDownlinkBps = bwe;
      }
    }
  });

  if (
    maxLoss === undefined &&
    rttMs === undefined &&
    maxJitterMs === undefined &&
    availableDownlinkBps === undefined &&
    audioJitterBufferMs === undefined &&
    videoJitterBufferMs === undefined
  ) {
    return null;
  }

  return {
    type: "network_stats",
    ...(maxLoss !== undefined ? { rx_loss_fraction: Number(maxLoss.toFixed(4)) } : {}),
    ...(rttMs !== undefined ? { rtt_ms: Number(rttMs.toFixed(1)) } : {}),
    ...(maxJitterMs !== undefined ? { jitter_ms: Number(maxJitterMs.toFixed(1)) } : {}),
    ...(availableDownlinkBps !== undefined
      ? { available_downlink_bps: Math.round(availableDownlinkBps) }
      : {}),
    ...(audioJitterBufferMs !== undefined
      ? { audio_jitter_buffer_ms: Number(audioJitterBufferMs.toFixed(1)) }
      : {}),
    ...(videoJitterBufferMs !== undefined
      ? { video_jitter_buffer_ms: Number(videoJitterBufferMs.toFixed(1)) }
      : {}),
  };
}
