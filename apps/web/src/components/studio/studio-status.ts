import type { OrchestratedSessionStatus } from "@metamorph/shared";

import type { EngineStreamPhase } from "@/lib/media/session-engine-client";

export interface StageStatusBadge {
  readonly label: string;
  readonly variant: "secondary" | "accent" | "destructive" | "live";
  readonly indicator?: "spinner" | "live-dot";
}

export interface StudioCapturedMedia {
  readonly id: string;
  readonly kind: "clip" | "photo";
  readonly blob: Blob;
  readonly url: string;
  readonly filename: string;
  readonly mimeType: string;
  readonly durationS: number;
  readonly characterName: string;
  readonly modeLabel: string;
  readonly presetLabel: string;
}

export function formatTimer(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function getSessionReadyMessage(
  hasVideo: boolean,
  hasVoice: boolean,
): { title: string; subtitle: string } {
  if (hasVideo && hasVoice) {
    return {
      title: "Getting your studio ready...",
      subtitle: "Preparing your live look and voice. This usually takes a moment the first time.",
    };
  }
  if (hasVideo) {
    return {
      title: "Getting your look ready...",
      subtitle: "Preparing your live look. This usually takes a moment the first time.",
    };
  }
  if (hasVoice) {
    return {
      title: "Getting your voice ready...",
      subtitle: "Preparing your live voice. This usually takes a moment the first time.",
    };
  }
  return {
    title: "Getting your studio ready...",
    subtitle: "Preparing your live session. This usually takes a moment the first time.",
  };
}

/**
 * Resolves the stage status badge from the orchestrated session lifecycle and
 * client WebRTC stream phase.
 */
export function getStageStatusBadge({
  isSessionLive,
  isStarting,
  isStopping,
  sessionStatus,
  streamPhase,
}: {
  isSessionLive: boolean;
  isStarting: boolean;
  isStopping: boolean;
  sessionStatus: OrchestratedSessionStatus | null;
  streamPhase: EngineStreamPhase;
}): StageStatusBadge | null {
  if (isStopping || sessionStatus === "stopping") {
    return { label: "Ending...", variant: "secondary", indicator: "spinner" };
  }
  if (isSessionLive && sessionStatus === "stopped") {
    return { label: "Ended", variant: "secondary" };
  }
  if (isSessionLive && sessionStatus === "failed") {
    return { label: "Failed", variant: "destructive" };
  }
  if (isSessionLive && streamPhase === "error") {
    return { label: "Connection error", variant: "destructive" };
  }
  if (streamPhase === "streaming") {
    return { label: "LIVE", variant: "live", indicator: "live-dot" };
  }
  if (streamPhase === "reconnecting") {
    return { label: "Reconnecting...", variant: "destructive", indicator: "spinner" };
  }
  if (streamPhase === "starting") {
    return { label: "Starting stream...", variant: "accent", indicator: "spinner" };
  }
  if (streamPhase === "connecting") {
    return { label: "Connecting...", variant: "accent", indicator: "spinner" };
  }
  if (isStarting) {
    return { label: "Starting...", variant: "accent", indicator: "spinner" };
  }
  if (!isSessionLive) {
    return null;
  }
  if (sessionStatus === "provisioning") {
    return { label: "Provisioning...", variant: "accent", indicator: "spinner" };
  }
  if (sessionStatus === "warming") {
    return { label: "Warming up...", variant: "accent", indicator: "spinner" };
  }
  if (sessionStatus === "ready") {
    return { label: "Ready", variant: "accent", indicator: "spinner" };
  }
  if (sessionStatus === "disconnect_grace") {
    return { label: "Reconnecting...", variant: "destructive", indicator: "spinner" };
  }
  if (sessionStatus === "active") {
    return { label: "Connecting...", variant: "accent", indicator: "spinner" };
  }
  return { label: "Starting...", variant: "accent", indicator: "spinner" };
}

export function isSessionProvisioningOrWarming({
  isSessionLive,
  isStopping,
  sessionStatus,
  streamPhase,
}: {
  isSessionLive: boolean;
  isStopping: boolean;
  sessionStatus: OrchestratedSessionStatus | null;
  streamPhase: EngineStreamPhase;
}): boolean {
  const isStreaming = streamPhase === "streaming";
  const isReconnecting = streamPhase === "reconnecting";
  return (
    isSessionLive &&
    !isStopping &&
    !isStreaming &&
    !isReconnecting &&
    sessionStatus !== "stopping" &&
    sessionStatus !== "stopped" &&
    sessionStatus !== "failed" &&
    streamPhase !== "error" &&
    (sessionStatus === "provisioning" ||
      sessionStatus === "warming" ||
      sessionStatus === "ready" ||
      streamPhase === "connecting" ||
      streamPhase === "starting")
  );
}
