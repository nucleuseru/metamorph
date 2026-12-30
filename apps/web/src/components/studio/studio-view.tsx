"use client";

import type { OrchestratedSessionStatus } from "@metamorph/shared";
import { TERMINAL_SESSION_STATUSES } from "@metamorph/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import {
  queryKeys,
  useActiveSession,
  useCreateSession,
  usePersonas,
  useSessionEngineStatus,
  useStopSession,
  useUpdateSessionConfig,
} from "@/hooks/use-api";
import { useIsMobileStudio } from "@/hooks/use-is-mobile";
import { ApiError, getSession, subscribeSessionEvents, type SessionDetail } from "@/lib/api-client";
import {
  DEFAULT_VIDEO_PRESET,
  STUDIO_MODES,
  characterSupportsMode,
  composeVideoPrompt,
  findMatchingPreset,
  formatFriendlyError,
  isCharacterCompatibleWithMode,
  modalitiesFromMode,
  modeFromModalities,
} from "@/lib/creator-copy";
import {
  LiveOutputRecorder,
  MicLevelMonitor,
  captureVideoSnapshot,
  downloadBlob,
  enumerateMediaDevices,
  type MediaDeviceOption,
} from "@/lib/media/devices";
import {
  RealtimeSessionClient,
  buildCameraConstraints,
  type EngineStreamPhase,
} from "@/lib/media/session-engine-client";

import { MobileStudioView } from "./mobile-studio-view";
import { StudioControls, type StudioConfigState } from "./studio-controls";
import { StudioStage, type StudioViewLayout } from "./studio-stage";
import type { StudioCapturedMedia } from "./studio-status";

const DEFAULT_CONFIG: StudioConfigState = {
  mode: "both",
  orientation: "landscape",
  personaId: "",
  prompt: "",
  refImageAssetId: "",
  refAudioAssetId: "",
};

const SESSION_STATUS_RANK: Record<OrchestratedSessionStatus, number> = {
  provisioning: 0,
  warming: 1,
  ready: 2,
  active: 3,
  disconnect_grace: 3,
  stopping: 4,
  stopped: 5,
  failed: 5,
};

export function StudioView() {
  const isMobile = useIsMobileStudio();
  const searchParams = useSearchParams();
  const initialCharacterParam =
    searchParams.get("characterId") ?? searchParams.get("personaId") ?? "";

  const qc = useQueryClient();
  const { data: activeSession } = useActiveSession();
  const activeSessionId = activeSession?.id ?? null;

  const { data: personas = [] } = usePersonas();

  const createSessionMutation = useCreateSession();
  const stopSessionMutation = useStopSession();
  const updateConfigMutation = useUpdateSessionConfig();

  const [config, setConfig] = useState<StudioConfigState>(DEFAULT_CONFIG);
  const [appliedCharacterParam, setAppliedCharacterParam] = useState(false);

  // Media devices & local preview
  const localVideoRef = useRef<HTMLVideoElement | null>(null);
  const remoteVideoRef = useRef<HTMLVideoElement | null>(null);
  const localStreamRef = useRef<MediaStream | null>(null);
  const engineClientRef = useRef<RealtimeSessionClient | null>(null);
  const micMonitorRef = useRef<MicLevelMonitor | null>(null);
  const outputRecorderRef = useRef<LiveOutputRecorder | null>(null);
  const recordingTimerRef = useRef<number | null>(null);
  const hydratedSessionIdRef = useRef<string | null>(null);
  const autoConnectedSessionIdRef = useRef<string | null>(null);
  const stoppingSessionIdRef = useRef<string | null>(null);
  const userPickedOrientationRef = useRef(false);
  const captureUrlsRef = useRef<Set<string>>(new Set());

  const [cameras, setCameras] = useState<MediaDeviceOption[]>([]);
  const [microphones, setMicrophones] = useState<MediaDeviceOption[]>([]);
  const [speakers, setSpeakers] = useState<MediaDeviceOption[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState("");
  const [facingMode, setFacingMode] = useState<"user" | "environment">("user");
  const [selectedMicId, setSelectedMicId] = useState("");
  const [selectedSpeakerId, setSelectedSpeakerId] = useState("");

  // Live session state
  const [sessionStatus, setSessionStatus] = useState<OrchestratedSessionStatus | null>(null);
  const [streamPhase, setStreamPhase] = useState<EngineStreamPhase>("disconnected");
  const [inputLevel, setInputLevel] = useState(0);
  const [outputLevel, setOutputLevel] = useState(0);
  const [speechActive, setSpeechActive] = useState(false);

  // Local toggles & recording
  const [micMuted, setMicMuted] = useState(false);
  const [camPaused, setCamPaused] = useState(false);
  const [monitorMuted, setMonitorMuted] = useState(true);
  const [audioProcessing, setAudioProcessing] = useState(false);
  const [viewLayout] = useState<StudioViewLayout>("pip");
  const [isRecordingOutput, setIsRecordingOutput] = useState(false);
  const [recordingDurationS, setRecordingDurationS] = useState(0);
  const [captures, setCaptures] = useState<StudioCapturedMedia[]>([]);
  const [activeReviewCapture, setActiveReviewCapture] = useState<StudioCapturedMedia | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [noticeBanner, setNoticeBanner] = useState<string | null>(null);

  const hasVideo = config.mode === "video" || config.mode === "both";
  const hasVoice = config.mode === "voice" || config.mode === "both";

  const hasLookInput = Boolean(config.refImageAssetId);
  const hasVoiceInput = Boolean(config.refAudioAssetId);
  const missingLook = hasVideo && !hasLookInput;
  const missingVoice = hasVoice && !hasVoiceInput;
  const canGoLive = !missingLook && !missingVoice;
  const preflightHint =
    missingLook && missingVoice
      ? "Select a character with a photo and voice to go live."
      : missingLook
        ? "Select a character with a photo to go live."
        : missingVoice
          ? "Select a character with a voice to go live."
          : null;

  const isControllable =
    Boolean(activeSessionId) &&
    (sessionStatus === "ready" ||
      sessionStatus === "active" ||
      sessionStatus === "disconnect_grace");
  const { data: engineStatus } = useSessionEngineStatus(activeSessionId, isControllable);

  // Keep latest values in refs so the SSE/WebRTC lifecycle effect never tears down on toggles/keystrokes
  const activeSessionRef = useRef<SessionDetail | null>(activeSession ?? null);
  activeSessionRef.current = activeSession ?? null;

  const configRef = useRef(config);
  configRef.current = config;

  const mediaStateRef = useRef({
    micMuted,
    camPaused,
    monitorMuted,
    audioProcessing,
    selectedCameraId,
    selectedMicId,
    selectedSpeakerId,
  });
  mediaStateRef.current = {
    micMuted,
    camPaused,
    monitorMuted,
    audioProcessing,
    selectedCameraId,
    selectedMicId,
    selectedSpeakerId,
  };

  const patchConfig = useCallback((patch: Partial<StudioConfigState>) => {
    if (patch.orientation !== undefined) {
      userPickedOrientationRef.current = true;
    }
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  // Default to portrait on mobile viewports when idle unless the user picked an orientation
  useEffect(() => {
    if (activeSessionId || userPickedOrientationRef.current) return;
    setConfig((prev) => {
      const desired = isMobile ? "portrait" : "landscape";
      return prev.orientation === desired ? prev : { ...prev, orientation: desired };
    });
  }, [isMobile, activeSessionId]);

  // Enumerate connected media devices on mount
  useEffect(() => {
    void enumerateMediaDevices().then((devs) => {
      setCameras(devs.cameras);
      setMicrophones(devs.microphones);
      setSpeakers(devs.speakers);
      if (devs.cameras[0]) setSelectedCameraId((prev) => prev || devs.cameras[0]!.deviceId);
      if (devs.microphones[0]) setSelectedMicId((prev) => prev || devs.microphones[0]!.deviceId);
      if (devs.speakers[0]) setSelectedSpeakerId((prev) => prev || devs.speakers[0]!.deviceId);
    });
  }, []);

  // Apply ?characterId= (or ?personaId=) once characters load (when no active session)
  useEffect(() => {
    if (
      appliedCharacterParam ||
      !initialCharacterParam ||
      activeSessionId ||
      personas.length === 0
    ) {
      return;
    }
    const found = personas.find((p) => p.id === initialCharacterParam);
    if (found) {
      const nextMode = modeFromModalities(found.modalities);
      const supportsVideo =
        (nextMode === "video" || nextMode === "both") && characterSupportsMode(found, "video");
      const nextPrompt = supportsVideo
        ? composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, found.prompt)
        : (found.prompt ?? "");
      patchConfig({
        mode: nextMode,
        personaId: found.id,
        prompt: nextPrompt,
        refImageAssetId: found.refImageAssetId ?? "",
        refAudioAssetId: found.refAudioAssetId ?? "",
      });
      setAppliedCharacterParam(true);
    }
  }, [appliedCharacterParam, initialCharacterParam, activeSessionId, personas, patchConfig]);

  // Hydrate character assets when reconnecting to an active session on page load
  useEffect(() => {
    if (!activeSession || !activeSession.personaId || personas.length === 0) return;
    if (hydratedSessionIdRef.current === activeSession.id) return;
    const found = personas.find((p) => p.id === activeSession.personaId);
    if (found) {
      const curr = configRef.current;
      const supportsVideo =
        (curr.mode === "video" || curr.mode === "both") && characterSupportsMode(found, "video");
      const nextPrompt =
        curr.prompt ||
        (supportsVideo
          ? composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, found.prompt)
          : (found.prompt ?? ""));
      patchConfig({
        personaId: found.id,
        prompt: nextPrompt,
        refImageAssetId: curr.refImageAssetId || found.refImageAssetId || "",
        refAudioAssetId: curr.refAudioAssetId || found.refAudioAssetId || "",
      });
      hydratedSessionIdRef.current = activeSession.id;
    }
  }, [activeSession, personas, patchConfig]);

  // Manage local webcam preview stream when video modality is selected
  useEffect(() => {
    let cancelled = false;

    async function startPreview() {
      if (!hasVideo) {
        if (localStreamRef.current) {
          for (const t of localStreamRef.current.getTracks()) t.stop();
          localStreamRef.current = null;
        }
        return;
      }

      try {
        const videoConstraint = buildCameraConstraints({
          ...(selectedCameraId ? { deviceId: selectedCameraId } : { facingMode }),
          orientation: config.orientation,
        });
        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraint,
        });
        if (cancelled) {
          for (const t of stream.getTracks()) t.stop();
          return;
        }
        if (localStreamRef.current) {
          for (const t of localStreamRef.current.getTracks()) t.stop();
        }
        localStreamRef.current = stream;
        if (localVideoRef.current) {
          localVideoRef.current.srcObject = stream;
          await localVideoRef.current.play().catch(() => {});
        }
        if (engineClientRef.current) {
          await engineClientRef.current.setCameraStream(stream).catch(() => {});
        }
        const devs = await enumerateMediaDevices();
        setCameras(devs.cameras);
        setMicrophones(devs.microphones);
        setSpeakers(devs.speakers);
      } catch (err) {
        if (!cancelled) {
          setErrorBanner(
            formatFriendlyError(
              err,
              "Please allow camera access in your browser to preview your video.",
            ),
          );
        }
      }
    }

    void startPreview();

    return () => {
      cancelled = true;
    };
  }, [hasVideo, selectedCameraId, facingMode, config.orientation]);

  // Re-attach existing local preview stream when switching between mobile and desktop surfaces
  useEffect(() => {
    if (!hasVideo || !localStreamRef.current || !localVideoRef.current) return;
    if (localVideoRef.current.srcObject !== localStreamRef.current) {
      localVideoRef.current.srcObject = localStreamRef.current;
      void localVideoRef.current.play().catch(() => {});
    }
  }, [isMobile, hasVideo]);

  // Pre-launch microphone level meter preview
  useEffect(() => {
    if (activeSessionId || !hasVoice || micMuted) {
      micMonitorRef.current?.stop();
      micMonitorRef.current = null;
      if (!activeSessionId) setInputLevel(0);
      return;
    }

    const monitor = new MicLevelMonitor();
    micMonitorRef.current = monitor;
    void monitor
      .start(selectedMicId || undefined, setInputLevel, { audioProcessing })
      .catch(() => {});

    return () => {
      monitor.stop();
      if (micMonitorRef.current === monitor) {
        micMonitorRef.current = null;
      }
    };
  }, [activeSessionId, hasVoice, micMuted, selectedMicId, audioProcessing]);

  const stopOutputRecordingCleanup = useCallback(() => {
    if (recordingTimerRef.current !== null) {
      window.clearInterval(recordingTimerRef.current);
      recordingTimerRef.current = null;
    }
    outputRecorderRef.current?.cancel();
    outputRecorderRef.current = null;
    setIsRecordingOutput(false);
    setRecordingDurationS(0);
  }, []);

  // Cleanup on unmount and browser tab close
  useEffect(() => {
    const captureUrls = captureUrlsRef.current;
    const handlePageHide = () => {
      engineClientRef.current?.stop({ keepalive: true });
    };
    window.addEventListener("pagehide", handlePageHide);
    return () => {
      window.removeEventListener("pagehide", handlePageHide);
      stopOutputRecordingCleanup();
      micMonitorRef.current?.stop();
      engineClientRef.current?.stop({ keepalive: true });
      if (localStreamRef.current) {
        for (const t of localStreamRef.current.getTracks()) t.stop();
      }
      for (const url of captureUrls) {
        URL.revokeObjectURL(url);
      }
      captureUrls.clear();
    };
  }, [stopOutputRecordingCleanup]);

  const connectEngine = useCallback(async (session: SessionDetail) => {
    if (engineClientRef.current || stoppingSessionIdRef.current === session.id) return;
    autoConnectedSessionIdRef.current = session.id;
    micMonitorRef.current?.stop();
    micMonitorRef.current = null;

    const c = configRef.current;
    const m = mediaStateRef.current;

    const client = new RealtimeSessionClient(session, {
      onPhaseChange: (phase) => {
        setStreamPhase(phase);
        if (phase === "streaming") {
          setErrorBanner(null);
        }
      },
      onInputLevel: setInputLevel,
      onOutputLevel: setOutputLevel,
      onSpeechActive: setSpeechActive,
      onError: (msg) =>
        setErrorBanner(
          formatFriendlyError(msg, "Your live connection was interrupted. Please try again."),
        ),
      onStopped: (reason) => {
        engineClientRef.current = null;
        if (!reason || reason === "Session stopped") {
          setStreamPhase("disconnected");
        }
      },
    });
    engineClientRef.current = client;

    try {
      if (stoppingSessionIdRef.current === session.id) {
        engineClientRef.current?.stop();
        engineClientRef.current = null;
        return;
      }
      await client.connect({
        localVideoEl: localVideoRef.current,
        remoteVideoEl: remoteVideoRef.current,
        cameraDeviceId: m.selectedCameraId || undefined,
        micDeviceId: m.selectedMicId || undefined,
        speakerDeviceId: m.selectedSpeakerId || undefined,
        micMuted: m.micMuted,
        camPaused: m.camPaused,
        monitorMuted: m.monitorMuted,
        audioProcessing: m.audioProcessing,
        initialOverrides: {
          prompt: session.modalities.includes("video") ? c.prompt.trim() || null : null,
        },
      });
    } catch (err) {
      engineClientRef.current = null;
      if (stoppingSessionIdRef.current === session.id) {
        return;
      }
      setStreamPhase("error");
      setErrorBanner(
        formatFriendlyError(err, "Could not connect to your live studio. Please try again."),
      );
    }
  }, []);

  // Key SSE + WS management strictly on activeSessionId (no teardown on toggles/refetch)
  useEffect(() => {
    const session = activeSessionRef.current;
    if (!activeSessionId || !session) {
      hydratedSessionIdRef.current = null;
      autoConnectedSessionIdRef.current = null;
      stoppingSessionIdRef.current = null;
      setSessionStatus(null);
      setStreamPhase("disconnected");
      stopOutputRecordingCleanup();
      if (engineClientRef.current) {
        engineClientRef.current.stop();
        engineClientRef.current = null;
      }
      return;
    }

    autoConnectedSessionIdRef.current = null;
    setSessionStatus(session.status);

    const curr = configRef.current;
    const sessionPrompt = session.initialConfig.prompt ?? "";
    patchConfig({
      mode: modeFromModalities(session.modalities),
      ...(session.personaId && !curr.personaId ? { personaId: session.personaId } : {}),
      ...(!curr.prompt && sessionPrompt ? { prompt: sessionPrompt } : {}),
    });

    if (
      session.status === "ready" ||
      session.status === "active" ||
      session.status === "disconnect_grace"
    ) {
      void connectEngine(session);
    }

    const refreshAndConnect = () => {
      if (engineClientRef.current || stoppingSessionIdRef.current === activeSessionId) return;
      void getSession(activeSessionId)
        .then((fresh) => {
          if (stoppingSessionIdRef.current === activeSessionId) return;
          const merged: SessionDetail = {
            ...fresh,
            initialConfig: {
              ...fresh.initialConfig,
              video: fresh.initialConfig.video ?? session.initialConfig.video,
              audio: fresh.initialConfig.audio ?? session.initialConfig.audio,
            },
          };
          qc.setQueryData(queryKeys.activeSession, merged);
          void connectEngine(merged);
        })
        .catch(() => {});
    };

    const unsubscribe = subscribeSessionEvents(
      activeSessionId,
      (ev) => {
        if (ev.type === "session_status") {
          setSessionStatus(ev.status);
          if (ev.status === "ready" || ev.status === "active") {
            refreshAndConnect();
          }
          if (TERMINAL_SESSION_STATUSES.has(ev.status)) {
            if (stoppingSessionIdRef.current === activeSessionId) {
              stoppingSessionIdRef.current = null;
            }
            stopOutputRecordingCleanup();
            engineClientRef.current?.stop();
            engineClientRef.current = null;
            qc.setQueryData(queryKeys.activeSession, null);
          }
        } else if (ev.type === "session_ready") {
          setSessionStatus(ev.status);
          refreshAndConnect();
        } else if (ev.type === "session_stopped") {
          if (stoppingSessionIdRef.current === activeSessionId) {
            stoppingSessionIdRef.current = null;
          }
          stopOutputRecordingCleanup();
          engineClientRef.current?.stop();
          engineClientRef.current = null;
          setSessionStatus("stopped");
          qc.setQueryData(queryKeys.activeSession, null);
        } else if (ev.type === "session_failed") {
          const wasUserStopping = stoppingSessionIdRef.current === activeSessionId;
          if (wasUserStopping) {
            stoppingSessionIdRef.current = null;
          }
          stopOutputRecordingCleanup();
          engineClientRef.current?.stop();
          engineClientRef.current = null;
          setSessionStatus("failed");
          if (!wasUserStopping) {
            setErrorBanner(
              formatFriendlyError(
                ev.reason,
                "Your live session ended unexpectedly. Please try starting again.",
              ),
            );
          }
          qc.setQueryData(queryKeys.activeSession, null);
        }
      },
      () => {
        // EventSource auto-reconnects on transient drops
      },
    );

    return () => {
      unsubscribe();
    };
  }, [activeSessionId, connectEngine, patchConfig, qc, stopOutputRecordingCleanup]);

  // Fallback readiness sync when /sessions/active polling observes readiness (e.g. missed SSE)
  useEffect(() => {
    const session = activeSessionRef.current;
    if (!activeSessionId || !session) return;
    setSessionStatus((prev) =>
      prev === null || SESSION_STATUS_RANK[session.status] >= SESSION_STATUS_RANK[prev]
        ? session.status
        : prev,
    );
    if (
      (session.status === "ready" ||
        session.status === "active" ||
        session.status === "disconnect_grace") &&
      !engineClientRef.current &&
      autoConnectedSessionIdRef.current !== session.id &&
      stoppingSessionIdRef.current !== session.id
    ) {
      void connectEngine(session);
    }
  }, [activeSessionId, activeSession?.status, connectEngine]);

  // Keep the remote <video> element attached even if it mounts after connect() (e.g. mode sync on reconnect)
  // or when switching between mobile and desktop studio views.
  useEffect(() => {
    engineClientRef.current?.setRemoteVideoElement(hasVideo ? remoteVideoRef.current : null);
  }, [hasVideo, streamPhase, activeSessionId, isMobile]);

  async function handleStartSession() {
    if (!canGoLive) return;
    setErrorBanner(null);
    setNoticeBanner(null);
    const modalities = modalitiesFromMode(config.mode);

    try {
      await createSessionMutation.mutateAsync({
        modalities,
        quality: "standard",
        ...(hasVideo ? { orientation: config.orientation } : {}),
        ...(config.personaId ? { personaId: config.personaId } : {}),
        ...(hasVideo && config.prompt.trim() ? { prompt: config.prompt.trim() } : {}),
        ...(hasVideo && config.refImageAssetId ? { refImageAssetId: config.refImageAssetId } : {}),
        ...(hasVoice && config.refAudioAssetId ? { refAudioAssetId: config.refAudioAssetId } : {}),
      });
    } catch (err) {
      if (err instanceof ApiError && err.status === 409 && err.existingSessionId) {
        try {
          const existing = await getSession(err.existingSessionId);
          qc.setQueryData(queryKeys.activeSession, existing);
          setNoticeBanner("Reconnected to your live session.");
          return;
        } catch {
          // fall through to display friendly error
        }
      }
      setErrorBanner(
        formatFriendlyError(err, "Could not start your live studio. Please try again."),
      );
    }
  }

  async function handleStopSession() {
    if (!activeSession) return;
    stoppingSessionIdRef.current = activeSession.id;
    setSessionStatus("stopping");
    setErrorBanner(null);
    setNoticeBanner(null);
    stopOutputRecordingCleanup();
    engineClientRef.current?.stop();
    engineClientRef.current = null;
    try {
      await stopSessionMutation.mutateAsync(activeSession.id);
    } catch (err) {
      stoppingSessionIdRef.current = null;
      setErrorBanner(formatFriendlyError(err, "Could not end the session. Please try again."));
    }
  }

  async function handleSelectCharacter(characterId: string) {
    if (!characterId) {
      patchConfig({ personaId: "" });
      return;
    }
    const found = personas.find((p) => p.id === characterId);
    if (!found) return;

    if (!activeSession) {
      const nextMode = characterSupportsMode(found, config.mode)
        ? config.mode
        : modeFromModalities(found.modalities);
      const applyLook =
        (nextMode === "video" || nextMode === "both") && characterSupportsMode(found, "video");
      const nextPrompt = applyLook
        ? composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, found.prompt)
        : (found.prompt ?? "");
      patchConfig({
        mode: nextMode,
        personaId: found.id,
        prompt: nextPrompt,
        refImageAssetId: found.refImageAssetId ?? "",
        refAudioAssetId: found.refAudioAssetId ?? "",
      });
      return;
    }

    if (!isCharacterCompatibleWithMode(found, config.mode)) {
      return;
    }

    const applyLook = hasVideo && characterSupportsMode(found, "video");
    const nextPrompt = applyLook
      ? composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, found.prompt)
      : (found.prompt ?? "");

    patchConfig({
      personaId: found.id,
      ...(applyLook
        ? {
            prompt: nextPrompt,
            refImageAssetId: found.refImageAssetId ?? "",
          }
        : {}),
      ...(hasVoice && found.refAudioAssetId ? { refAudioAssetId: found.refAudioAssetId } : {}),
    });

    if (isControllable) {
      setErrorBanner(null);
      try {
        await updateConfigMutation.mutateAsync({
          id: activeSession.id,
          body: {
            ...(applyLook
              ? {
                  prompt: nextPrompt || null,
                  ...(found.refImageAssetId
                    ? { refImageAssetId: found.refImageAssetId }
                    : { clearRefImage: true }),
                }
              : {}),
            ...(hasVoice && found.refAudioAssetId
              ? { refAudioAssetId: found.refAudioAssetId }
              : {}),
          },
        });
      } catch (err) {
        setErrorBanner(
          formatFriendlyError(err, "Could not switch character right now. Please try again."),
        );
      }
    }
  }

  async function handleApplyPrompt(promptOverride?: string) {
    const nextPrompt = (promptOverride ?? config.prompt).trim();
    if (!activeSession || !isControllable) return;
    setErrorBanner(null);
    try {
      await updateConfigMutation.mutateAsync({
        id: activeSession.id,
        body: { prompt: nextPrompt },
      });
    } catch (err) {
      setErrorBanner(formatFriendlyError(err, "Could not update your look. Please try again."));
    }
  }

  function handlePickStyleSuggestion(value: string) {
    const activeCharacter = personas.find((p) => p.id === config.personaId);
    const composed = composeVideoPrompt(value, activeCharacter?.prompt);
    patchConfig({ prompt: composed });
    if (activeSession && isControllable) {
      void handleApplyPrompt(composed);
    }
  }

  function handleFlipCamera() {
    if (cameras.length >= 2) {
      const currentIdx = cameras.findIndex((cam) => cam.deviceId === selectedCameraId);
      const nextCam = cameras[(currentIdx + 1) % cameras.length];
      if (nextCam) {
        setSelectedCameraId(nextCam.deviceId);
        const lower = nextCam.label.toLowerCase();
        if (lower.includes("back") || lower.includes("rear") || lower.includes("environment")) {
          setFacingMode("environment");
        } else if (lower.includes("front") || lower.includes("user")) {
          setFacingMode("user");
        } else {
          setFacingMode((prev) => (prev === "user" ? "environment" : "user"));
        }
        return;
      }
    }
    setSelectedCameraId("");
    setFacingMode((prev) => (prev === "user" ? "environment" : "user"));
  }

  function createCaptureRecord({
    kind,
    blob,
    filename,
    durationS,
  }: {
    kind: "clip" | "photo";
    blob: Blob;
    filename: string;
    durationS: number;
  }): StudioCapturedMedia {
    const url = URL.createObjectURL(blob);
    captureUrlsRef.current.add(url);
    const activeCharacter = personas.find((p) => p.id === config.personaId);
    const modeLabel = STUDIO_MODES.find((m) => m.value === config.mode)?.label ?? "Look & Voice";
    const matchedPreset = findMatchingPreset(config.prompt, activeCharacter?.prompt);
    return {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      kind,
      blob,
      url,
      filename,
      mimeType: blob.type || (kind === "photo" ? "image/jpeg" : "video/webm"),
      durationS,
      characterName: activeCharacter?.name ?? "Metamorph Studio",
      modeLabel,
      presetLabel: hasVideo ? (matchedPreset?.label ?? "") : "",
    };
  }

  function handleDiscardCapture(id: string) {
    setCaptures((prev) => {
      const target = prev.find((c) => c.id === id);
      if (target) {
        URL.revokeObjectURL(target.url);
        captureUrlsRef.current.delete(target.url);
      }
      return prev.filter((c) => c.id !== id);
    });
    setActiveReviewCapture((prev) => (prev?.id === id ? null : prev));
  }

  async function handleToggleRecordOutput() {
    if (isRecordingOutput && outputRecorderRef.current) {
      const capturedDurationS = Math.max(1, recordingDurationS);
      try {
        const { blob, filename } = await outputRecorderRef.current.stop();
        stopOutputRecordingCleanup();
        if (isMobile) {
          const capture = createCaptureRecord({
            kind: "clip",
            blob,
            filename,
            durationS: capturedDurationS,
          });
          setCaptures((prev) => [capture, ...prev]);
          setActiveReviewCapture(capture);
        } else {
          downloadBlob(blob, filename);
        }
      } catch (err) {
        stopOutputRecordingCleanup();
        setErrorBanner(
          formatFriendlyError(err, "Could not save your recorded clip. Please try again."),
        );
      }
      return;
    }

    setErrorBanner(null);
    const recorder = new LiveOutputRecorder();
    try {
      recorder.start({
        stream: engineClientRef.current?.getOutputStream() ?? null,
      });
      outputRecorderRef.current = recorder;
      setIsRecordingOutput(true);
      setRecordingDurationS(0);
      recordingTimerRef.current = window.setInterval(() => {
        setRecordingDurationS((s) => s + 1);
      }, 1_000);
    } catch (err) {
      setErrorBanner(formatFriendlyError(err, "Could not start recording. Please try again."));
    }
  }

  async function handleCaptureOutputSnapshot() {
    if (!remoteVideoRef.current) return;
    setErrorBanner(null);
    try {
      const file = await captureVideoSnapshot(remoteVideoRef.current);
      if (isMobile) {
        const capture = createCaptureRecord({
          kind: "photo",
          blob: file,
          filename: file.name,
          durationS: 0,
        });
        setCaptures((prev) => [capture, ...prev]);
      } else {
        downloadBlob(file, file.name);
      }
    } catch (err) {
      setErrorBanner(formatFriendlyError(err, "Could not save a snapshot yet. Try again."));
    }
  }

  const handleToggleMicMuted = () => {
    const next = !micMuted;
    setMicMuted(next);
    engineClientRef.current?.setMicMuted(next);
  };

  const handleToggleCamPaused = () => {
    const next = !camPaused;
    setCamPaused(next);
    engineClientRef.current?.setCamPaused(next);
  };

  const handleToggleMonitorMuted = () => {
    const next = !monitorMuted;
    setMonitorMuted(next);
    engineClientRef.current?.setMonitorMuted(next);
  };

  const handleToggleAudioProcessing = (enabled: boolean) => {
    const previous = audioProcessing;
    setAudioProcessing(enabled);
    void engineClientRef.current?.setAudioProcessing(enabled).catch((err) => {
      setAudioProcessing(previous);
      setErrorBanner(
        formatFriendlyError(err, "Could not update microphone audio processing. Please try again."),
      );
    });
  };

  const handleSelectMic = (id: string) => {
    setSelectedMicId(id);
    void engineClientRef.current?.setMicDevice(id || undefined);
  };

  const handleSelectSpeaker = (id: string) => {
    setSelectedSpeakerId(id);
    void engineClientRef.current?.setSpeakerDevice(id);
  };

  if (isMobile) {
    return (
      <MobileStudioView
        localVideoRef={localVideoRef}
        remoteVideoRef={remoteVideoRef}
        config={config}
        hasVideo={hasVideo}
        hasVoice={hasVoice}
        personas={personas}
        activeSession={activeSession ?? null}
        sessionStatus={sessionStatus}
        engineStatus={engineStatus ?? null}
        streamPhase={streamPhase}
        inputLevel={inputLevel}
        outputLevel={outputLevel}
        speechActive={speechActive}
        micMuted={micMuted}
        camPaused={camPaused}
        monitorMuted={monitorMuted}
        audioProcessing={audioProcessing}
        isRecordingOutput={isRecordingOutput}
        recordingDurationS={recordingDurationS}
        facingMode={facingMode}
        microphones={microphones}
        speakers={speakers}
        selectedMicId={selectedMicId}
        selectedSpeakerId={selectedSpeakerId}
        isStarting={createSessionMutation.isPending}
        isStopping={stopSessionMutation.isPending}
        isApplyingConfig={updateConfigMutation.isPending}
        canGoLive={canGoLive}
        preflightHint={preflightHint}
        errorBanner={errorBanner}
        noticeBanner={noticeBanner}
        captures={captures}
        activeReviewCapture={activeReviewCapture}
        onDismissError={() => setErrorBanner(null)}
        onDismissNotice={() => setNoticeBanner(null)}
        onChangeConfig={patchConfig}
        onSelectCharacter={(id) => void handleSelectCharacter(id)}
        onPickStyleSuggestion={handlePickStyleSuggestion}
        onFlipCamera={handleFlipCamera}
        onToggleCamPaused={handleToggleCamPaused}
        onToggleMicMuted={handleToggleMicMuted}
        onToggleMonitorMuted={handleToggleMonitorMuted}
        onToggleAudioProcessing={handleToggleAudioProcessing}
        onSelectMic={handleSelectMic}
        onSelectSpeaker={handleSelectSpeaker}
        onToggleRecordOutput={() => void handleToggleRecordOutput()}
        onCaptureOutputSnapshot={() => void handleCaptureOutputSnapshot()}
        onStartSession={() => void handleStartSession()}
        onStopSession={() => void handleStopSession()}
        onOpenReviewCapture={setActiveReviewCapture}
        onDiscardCapture={handleDiscardCapture}
      />
    );
  }

  return (
    <div className="flex flex-col gap-6">
      {noticeBanner ? (
        <Alert>
          <AlertDescription>{noticeBanner}</AlertDescription>
        </Alert>
      ) : null}

      {errorBanner ? (
        <Alert variant="destructive">
          <AlertDescription>{errorBanner}</AlertDescription>
        </Alert>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-[1fr_360px]">
        <StudioStage
          localVideoRef={localVideoRef}
          remoteVideoRef={remoteVideoRef}
          hasVideo={hasVideo}
          hasVoice={hasVoice}
          orientation={config.orientation}
          activeSession={activeSession ?? null}
          sessionStatus={sessionStatus}
          engineStatus={engineStatus ?? null}
          streamPhase={streamPhase}
          inputLevel={inputLevel}
          outputLevel={outputLevel}
          speechActive={speechActive}
          micMuted={micMuted}
          camPaused={camPaused}
          monitorMuted={monitorMuted}
          viewLayout={viewLayout}
          isRecordingOutput={isRecordingOutput}
          recordingDurationS={recordingDurationS}
          cameras={cameras}
          microphones={microphones}
          speakers={speakers}
          selectedCameraId={selectedCameraId}
          selectedMicId={selectedMicId}
          selectedSpeakerId={selectedSpeakerId}
          isStarting={createSessionMutation.isPending}
          isStopping={stopSessionMutation.isPending}
          canGoLive={canGoLive}
          preflightHint={preflightHint}
          onToggleMicMuted={handleToggleMicMuted}
          onToggleCamPaused={handleToggleCamPaused}
          onToggleMonitorMuted={handleToggleMonitorMuted}
          onToggleRecordOutput={() => void handleToggleRecordOutput()}
          onCaptureOutputSnapshot={() => void handleCaptureOutputSnapshot()}
          onSelectCamera={setSelectedCameraId}
          onSelectMic={handleSelectMic}
          onSelectSpeaker={handleSelectSpeaker}
          onStartSession={() => void handleStartSession()}
          onStopSession={() => void handleStopSession()}
        />

        <StudioControls
          config={config}
          isSessionActive={Boolean(activeSession)}
          isApplyingConfig={updateConfigMutation.isPending}
          personas={personas}
          audioProcessing={audioProcessing}
          onChange={patchConfig}
          onSelectCharacter={(id) => void handleSelectCharacter(id)}
          onPickStyleSuggestion={handlePickStyleSuggestion}
          onToggleAudioProcessing={handleToggleAudioProcessing}
        />
      </div>
    </div>
  );
}
