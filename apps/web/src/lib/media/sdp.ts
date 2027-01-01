import type { IceServerConfig } from "@metamorph/shared";

export const DEFAULT_CAPTURE_WIDTH = 1280;
export const DEFAULT_CAPTURE_HEIGHT = 720;
export const DEFAULT_CAPTURE_FPS = 16;
const OUTBOUND_VIDEO_MAX_BITRATE_BPS = 4_000_000;
const DEFAULT_OPUS_PTIME_MS = 10;

interface CameraConstraintOptions {
  readonly deviceId?: string;
  readonly orientation?: "landscape" | "portrait";
  readonly width?: number;
  readonly height?: number;
  readonly fps?: number;
}

export function buildCameraConstraints(opts: CameraConstraintOptions = {}): MediaTrackConstraints {
  const baseW = opts.width ?? DEFAULT_CAPTURE_WIDTH;
  const baseH = opts.height ?? DEFAULT_CAPTURE_HEIGHT;
  let width = baseW;
  let height = baseH;
  if (opts.orientation === "portrait") {
    width = Math.min(baseW, baseH);
    height = Math.max(baseW, baseH);
  } else if (opts.orientation === "landscape") {
    width = Math.max(baseW, baseH);
    height = Math.min(baseW, baseH);
  }
  const frameRate = opts.fps ?? DEFAULT_CAPTURE_FPS;
  return {
    ...(opts.deviceId ? { deviceId: { exact: opts.deviceId } } : {}),
    width: { ideal: width },
    height: { ideal: height },
    frameRate: { ideal: frameRate, max: Math.max(frameRate, DEFAULT_CAPTURE_FPS) },
  };
}

/**
 * Configure the Opus audio section of an SDP offer/answer for low-latency framing
 * (`a=ptime:10`, `a=maxptime:20`, and `minptime=10;useinbandfec=1` on Opus fmtp).
 */
export function preferLowLatencyOpusInSdp(sdp: string, ptimeMs = DEFAULT_OPUS_PTIME_MS): string {
  if (!sdp || !sdp.includes("m=audio")) return sdp;
  const clamped = Math.max(10, Math.min(60, Math.round(ptimeMs)));
  const maxPtime = Math.max(20, clamped);
  const lineEnding = sdp.includes("\r\n") ? "\r\n" : "\n";
  const hadTrailingNewline = sdp.endsWith("\n");
  const lines = sdp.split(/\r?\n/);
  if (hadTrailingNewline && lines[lines.length - 1] === "") {
    lines.pop();
  }

  const audioStart = lines.findIndex((line) => line.startsWith("m=audio "));
  if (audioStart === -1) return sdp;
  let audioEnd = lines.length;
  for (let i = audioStart + 1; i < lines.length; i++) {
    if (lines[i]!.startsWith("m=")) {
      audioEnd = i;
      break;
    }
  }

  const audioSection = lines.slice(audioStart, audioEnd);
  const opusPts = new Set<string>();
  for (const line of audioSection) {
    const match = /^a=rtpmap:(\d+)\s+opus\/\d+/i.exec(line);
    if (match?.[1]) {
      opusPts.add(match[1]);
    }
  }
  if (opusPts.size === 0) return sdp;

  const updatedFmtpPts = new Set<string>();
  const rewrittenAudio: string[] = [];

  for (const line of audioSection) {
    if (line.startsWith("a=ptime:") || line.startsWith("a=maxptime:")) {
      continue;
    }
    const fmtpMatch = /^a=fmtp:(\d+)\s+(.*)$/i.exec(line);
    if (fmtpMatch?.[1] && opusPts.has(fmtpMatch[1])) {
      const pt = fmtpMatch[1];
      updatedFmtpPts.add(pt);
      const rawParams = fmtpMatch[2] ?? "";
      const parts = rawParams
        .split(";")
        .map((p) => p.trim())
        .filter((p) => p.length > 0 && !p.toLowerCase().startsWith("minptime="));
      const hasFec = parts.some((p) => p.toLowerCase().startsWith("useinbandfec="));
      parts.push(`minptime=${clamped}`);
      if (!hasFec) {
        parts.push("useinbandfec=1");
      }
      rewrittenAudio.push(`a=fmtp:${pt} ${parts.join(";")}`);
      continue;
    }
    rewrittenAudio.push(line);
  }

  // Add fmtp lines for any Opus payload type that didn't already have one.
  const withMissingFmtp: string[] = [];
  for (const line of rewrittenAudio) {
    withMissingFmtp.push(line);
    const rtpmapMatch = /^a=rtpmap:(\d+)\s+opus\/\d+/i.exec(line);
    if (rtpmapMatch?.[1] && !updatedFmtpPts.has(rtpmapMatch[1])) {
      withMissingFmtp.push(`a=fmtp:${rtpmapMatch[1]} minptime=${clamped};useinbandfec=1`);
      updatedFmtpPts.add(rtpmapMatch[1]);
    }
  }

  withMissingFmtp.push(`a=ptime:${clamped}`, `a=maxptime:${maxPtime}`);

  const merged = [...lines.slice(0, audioStart), ...withMissingFmtp, ...lines.slice(audioEnd)];
  return merged.join(lineEnding) + (hadTrailingNewline ? lineEnding : "");
}

export function clearMotionDegradationHint(track: MediaStreamTrack): void {
  if (track.kind !== "video") return;
  try {
    // Avoid Chromium's `"motion"` hint, which aggressively downscales resolution and raises QP
    // on talking-head faces; spatial fidelity is preserved via `degradationPreference`.
    if (track.contentHint === "motion") {
      track.contentHint = "";
    }
  } catch {
    // Non-fatal: some browsers/environments expose read-only contentHint
  }
}

export function toRtcIceServers(servers: ReadonlyArray<IceServerConfig>): RTCIceServer[] {
  return servers.map((s) => ({
    urls: [...s.urls],
    ...(s.username != null ? { username: s.username } : {}),
    ...(s.credential != null ? { credential: s.credential } : {}),
  }));
}

function rankVideoCodec(codec: RTCRtpCodec): number {
  if (codec.mimeType.toLowerCase() !== "video/h264") return 4;
  const fmtp = (codec.sdpFmtpLine ?? "").toLowerCase();
  if (fmtp.includes("profile-level-id=640c") || fmtp.includes("profile-level-id=6400")) return 0;
  if (fmtp.includes("profile-level-id=4d00") || fmtp.includes("profile-level-id=4d40")) return 1;
  if (fmtp.includes("profile-level-id=42e0") || fmtp.includes("profile-level-id=4200")) return 2;
  return 3;
}

export function preferH264OnTransceiver(transceiver: RTCRtpTransceiver): void {
  try {
    if (typeof transceiver.setCodecPreferences !== "function") return;
    const senderCaps =
      typeof RTCRtpSender !== "undefined" && typeof RTCRtpSender.getCapabilities === "function"
        ? RTCRtpSender.getCapabilities("video")
        : null;
    const receiverCaps =
      typeof RTCRtpReceiver !== "undefined" && typeof RTCRtpReceiver.getCapabilities === "function"
        ? RTCRtpReceiver.getCapabilities("video")
        : null;
    const codecs = senderCaps?.codecs ?? receiverCaps?.codecs;
    if (!codecs || codecs.length === 0) return;

    const ranked = codecs.map((codec, idx) => ({ codec, rank: rankVideoCodec(codec), idx }));
    if (!ranked.some((item) => item.rank < 4)) return;
    ranked.sort((a, b) => a.rank - b.rank || a.idx - b.idx);
    transceiver.setCodecPreferences(ranked.map((item) => item.codec));
  } catch {
    // Non-fatal: browser chooses default codec order
  }
}

export async function applyOutboundVideoConstraints(
  sender: RTCRtpSender | null,
  targetFps = DEFAULT_CAPTURE_FPS,
): Promise<void> {
  if (!sender || typeof sender.getParameters !== "function") return;
  try {
    const params = sender.getParameters();
    const encodings = params.encodings && params.encodings.length > 0 ? params.encodings : [{}];
    const first = encodings[0] ?? {};
    first.maxBitrate = OUTBOUND_VIDEO_MAX_BITRATE_BPS;
    first.maxFramerate = Math.max(15, Math.round(targetFps));
    params.encodings = [first, ...encodings.slice(1)];
    params.degradationPreference = "maintain-resolution";
    await sender.setParameters(params);
  } catch {
    // Some browsers disallow setParameters before negotiation completes
  }
}
