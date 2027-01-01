"use client";

import type { OrchestratedSessionStatus, SessionEngineStatusResponse } from "@metamorph/shared";
import { createContext, useContext, type RefObject } from "react";

import type { SessionDetail } from "@/lib/api-client";
import type { MediaDeviceOption } from "@/lib/media/devices";
import type { EngineStreamPhase } from "@/lib/media/session-engine-client";

import type { AudioLevelStore } from "./audio-level-store";
import type { StudioConfigState } from "./studio-controls";

export interface StudioContextValue {
  readonly localVideoRef: RefObject<HTMLVideoElement | null>;
  readonly remoteVideoRef: RefObject<HTMLVideoElement | null>;
  readonly audioLevels: AudioLevelStore;
  readonly config: StudioConfigState;
  readonly hasVideo: boolean;
  readonly hasVoice: boolean;
  readonly activeSession: SessionDetail | null;
  readonly sessionStatus: OrchestratedSessionStatus | null;
  readonly engineStatus: SessionEngineStatusResponse | null;
  readonly streamPhase: EngineStreamPhase;
  readonly speechActive: boolean;
  readonly micMuted: boolean;
  readonly camPaused: boolean;
  readonly monitorMuted: boolean;
  readonly isRecordingOutput: boolean;
  readonly recordingDurationS: number;
  readonly cameras: MediaDeviceOption[];
  readonly microphones: MediaDeviceOption[];
  readonly speakers: MediaDeviceOption[];
  readonly selectedCameraId: string;
  readonly selectedMicId: string;
  readonly selectedSpeakerId: string;
  readonly isStarting: boolean;
  readonly isStopping: boolean;
  readonly canGoLive: boolean;
  readonly preflightHint: string | null;
  readonly onSelectCamera: (id: string) => void;
  readonly onToggleCamPaused: () => void;
  readonly onToggleMicMuted: () => void;
  readonly onToggleMonitorMuted: () => void;
  readonly onSelectMic: (id: string) => void;
  readonly onSelectSpeaker: (id: string) => void;
  readonly onToggleRecordOutput: () => void;
  readonly onCaptureOutputSnapshot: () => void;
  readonly onStartSession: () => void;
  readonly onStopSession: () => void;
}

export const StudioContext = createContext<StudioContextValue | null>(null);

export function useStudio(): StudioContextValue {
  const ctx = useContext(StudioContext);
  if (!ctx) {
    throw new Error("useStudio must be used inside StudioContext.Provider");
  }
  return ctx;
}
