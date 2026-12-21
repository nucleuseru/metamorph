"use client";

import type {
  OrchestratedSessionStatus,
  SessionEngineStatusResponse,
  VideoOrientation,
} from "@metamorph/shared";
import {
  CameraIcon,
  CameraRotateIcon,
  CaretDownIcon,
  DotsThreeVerticalIcon,
  ImagesIcon,
  MaskHappyIcon,
  MicrophoneIcon,
  MicrophoneSlashIcon,
  PictureInPictureIcon,
  PlayIcon,
  PlusIcon,
  ShareFatIcon,
  SignOutIcon,
  SparkleIcon,
  SpeakerHighIcon,
  SpeakerSlashIcon,
  TrashIcon,
  VideoCameraIcon,
  VideoCameraSlashIcon,
  WaveformIcon,
  XIcon,
} from "@phosphor-icons/react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";

import { Spinner } from "@/components/ui/spinner";
import type { Persona, SessionDetail } from "@/lib/api-client";
import { authClient } from "@/lib/auth-client";
import {
  STUDIO_MODES,
  STYLE_SUGGESTIONS,
  characterSupportsMode,
  formatModeLabel,
  isCharacterCompatibleWithMode,
  type StudioMode,
} from "@/lib/creator-copy";
import { shareOrDownloadMedia, type MediaDeviceOption } from "@/lib/media/devices";
import type { EngineStreamPhase } from "@/lib/media/session-engine-client";
import { cn } from "@/lib/utils";

import type { StudioConfigState } from "./studio-controls";
import {
  formatTimer,
  getSessionReadyMessage,
  getStageStatusBadge,
  isSessionProvisioningOrWarming,
  type StudioCapturedMedia,
} from "./studio-status";

const STUDIO_MODE_DESCRIPTIONS: Record<StudioMode, string> = {
  both: "Transform your appearance and clone your voice live.",
  video: "Transform your video appearance; keep your real voice.",
  voice: "Audio-only voice transformer with a live audio visualizer.",
};

interface MobileStudioViewProps {
  localVideoRef: RefObject<HTMLVideoElement | null>;
  remoteVideoRef: RefObject<HTMLVideoElement | null>;
  config: StudioConfigState;
  hasVideo: boolean;
  hasVoice: boolean;
  personas: Persona[];
  activeSession: SessionDetail | null;
  sessionStatus: OrchestratedSessionStatus | null;
  engineStatus: SessionEngineStatusResponse | null;
  streamPhase: EngineStreamPhase;
  inputLevel: number;
  outputLevel: number;
  speechActive: boolean;
  micMuted: boolean;
  camPaused: boolean;
  monitorMuted: boolean;
  isRecordingOutput: boolean;
  recordingDurationS: number;
  facingMode: "user" | "environment";
  microphones: MediaDeviceOption[];
  speakers: MediaDeviceOption[];
  selectedMicId: string;
  selectedSpeakerId: string;
  isStarting: boolean;
  isStopping: boolean;
  isApplyingConfig: boolean;
  canGoLive: boolean;
  preflightHint: string | null;
  errorBanner: string | null;
  noticeBanner: string | null;
  captures: StudioCapturedMedia[];
  activeReviewCapture: StudioCapturedMedia | null;
  onDismissError: () => void;
  onDismissNotice: () => void;
  onChangeConfig: (patch: Partial<StudioConfigState>) => void;
  onSelectCharacter: (characterId: string) => void;
  onPickStyleSuggestion: (value: string) => void;
  onFlipCamera: () => void;
  onToggleCamPaused: () => void;
  onToggleMicMuted: () => void;
  onToggleMonitorMuted: () => void;
  onSelectMic: (id: string) => void;
  onSelectSpeaker: (id: string) => void;
  onToggleRecordOutput: () => void;
  onCaptureOutputSnapshot: () => void;
  onStartSession: () => void;
  onStopSession: () => void;
  onOpenReviewCapture: (capture: StudioCapturedMedia | null) => void;
  onDiscardCapture: (id: string) => void;
}

/**
 * Native modal `<dialog>` sheet with `closedby="any"` and pointer-position
 * light-dismiss fallback for browsers without `closedBy` support.
 */
function NativeModalSheet({
  open,
  titleId,
  onClose,
  children,
}: {
  open: boolean;
  titleId: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = "";
      onCloseRef.current();
    };
    dialog.addEventListener("close", handleClose);

    // Fallback light dismiss when native `closedby="any"` is unavailable
    let cleanupOutside = () => {};
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const isOutside = (e: PointerEvent) => {
        const rect = dialog.getBoundingClientRect();
        return (
          e.clientX < rect.left ||
          e.clientX > rect.right ||
          e.clientY < rect.top ||
          e.clientY > rect.bottom
        );
      };
      let pressedOutside = false;
      const onDown = (e: PointerEvent) => {
        pressedOutside = isOutside(e);
      };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && isOutside(e) && dialog.open) {
          dialog.close();
        }
      };
      dialog.addEventListener("pointerdown", onDown);
      dialog.addEventListener("pointerup", onUp);
      cleanupOutside = () => {
        dialog.removeEventListener("pointerdown", onDown);
        dialog.removeEventListener("pointerup", onUp);
      };
    }

    return () => {
      dialog.removeEventListener("close", handleClose);
      cleanupOutside();
    };
  }, []);

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      className="mobile-studio-dialog"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      {children}
    </dialog>
  );
}

export function MobileStudioView({
  localVideoRef,
  remoteVideoRef,
  config,
  hasVideo,
  hasVoice,
  personas,
  activeSession,
  sessionStatus,
  engineStatus,
  streamPhase,
  inputLevel,
  outputLevel,
  speechActive,
  micMuted,
  camPaused,
  monitorMuted,
  isRecordingOutput,
  recordingDurationS,
  facingMode,
  microphones,
  speakers,
  selectedMicId,
  selectedSpeakerId,
  isStarting,
  isStopping,
  isApplyingConfig,
  canGoLive,
  preflightHint,
  errorBanner,
  noticeBanner,
  captures,
  activeReviewCapture,
  onDismissError,
  onDismissNotice,
  onChangeConfig,
  onSelectCharacter,
  onPickStyleSuggestion,
  onFlipCamera,
  onToggleCamPaused,
  onToggleMicMuted,
  onToggleMonitorMuted,
  onSelectMic,
  onSelectSpeaker,
  onToggleRecordOutput,
  onCaptureOutputSnapshot,
  onStartSession,
  onStopSession,
  onOpenReviewCapture,
  onDiscardCapture,
}: MobileStudioViewProps) {
  const router = useRouter();
  const { data: authSession } = authClient.useSession();
  const modeTitleId = useId();
  const menuTitleId = useId();
  const reviewTitleId = useId();

  const [presetsVisible, setPresetsVisible] = useState(true);
  const [pipVisible, setPipVisible] = useState(true);
  const [modeSheetOpen, setModeSheetOpen] = useState(false);
  const [menuSheetOpen, setMenuSheetOpen] = useState(false);
  const [isSigningOut, setIsSigningOut] = useState(false);
  const [flashKey, setFlashKey] = useState(0);
  const [transientToast, setTransientToast] = useState<string | null>(null);
  const [carouselStatusText, setCarouselStatusText] = useState("");

  const lensTrackRef = useRef<HTMLDivElement | null>(null);
  const suppressSnapSyncRef = useRef(false);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback((message: string) => {
    setTransientToast(message);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setTransientToast(null);
      toastTimerRef.current = null;
    }, 2_200);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  const isSessionLive = Boolean(activeSession);
  const isStreaming = streamPhase === "streaming";
  const isWarming = isSessionProvisioningOrWarming({
    isSessionLive,
    isStopping,
    sessionStatus,
    streamPhase,
  });

  const statusBadge = getStageStatusBadge({
    isSessionLive,
    isStarting,
    isStopping,
    sessionStatus,
    streamPhase,
  });

  const readyMessage = getSessionReadyMessage(hasVideo, hasVoice);

  const visibleCharacters = personas.filter((character) =>
    characterSupportsMode(character, config.mode),
  );
  const selectedCharacter = visibleCharacters.find((p) => p.id === config.personaId) ?? null;

  const currentModeLabel =
    STUDIO_MODES.find((opt) => opt.value === config.mode)?.label ?? "Look & Voice";

  const countdownWarningS =
    engineStatus?.disconnect_countdown_s !== null &&
    engineStatus?.disconnect_countdown_s !== undefined &&
    engineStatus.disconnect_countdown_s < 60
      ? Math.ceil(engineStatus.disconnect_countdown_s)
      : engineStatus?.idle_countdown_s !== null &&
          engineStatus?.idle_countdown_s !== undefined &&
          engineStatus.idle_countdown_s < 60
        ? Math.ceil(engineStatus.idle_countdown_s)
        : null;

  const suppressTimerRef = useRef<number | null>(null);

  const centerCharacterInCarousel = useCallback((characterId: string, smooth: boolean) => {
    const track = lensTrackRef.current;
    if (!track || !characterId) return;
    const target = track.querySelector<HTMLElement>(`[data-character-id="${characterId}"]`);
    if (!target) return;

    const trackRect = track.getBoundingClientRect();
    const targetRect = target.getBoundingClientRect();
    const delta = targetRect.left + targetRect.width / 2 - (trackRect.left + trackRect.width / 2);

    if (Math.abs(delta) < 0.5) return;

    suppressSnapSyncRef.current = true;
    if (suppressTimerRef.current !== null) {
      window.clearTimeout(suppressTimerRef.current);
      suppressTimerRef.current = null;
    }

    const releaseSuppression = () => {
      suppressSnapSyncRef.current = false;
      if (suppressTimerRef.current !== null) {
        window.clearTimeout(suppressTimerRef.current);
        suppressTimerRef.current = null;
      }
    };

    if ("onscrollend" in window) {
      track.addEventListener("scrollend", releaseSuppression, { once: true });
    }
    suppressTimerRef.current = window.setTimeout(releaseSuppression, 500);

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    track.scrollTo({
      left: track.scrollLeft + delta,
      behavior: smooth && !prefersReducedMotion ? "smooth" : "auto",
    });
  }, []);

  useEffect(() => {
    return () => {
      if (suppressTimerRef.current !== null) {
        window.clearTimeout(suppressTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (config.personaId) {
      centerCharacterInCarousel(config.personaId, false);
    }
  }, [config.personaId, config.mode, visibleCharacters.length, centerCharacterInCarousel]);

  // Keep character selection synced with horizontal scroll-snap gestures
  useEffect(() => {
    const track = lensTrackRef.current;
    if (!track) return;

    const selectNearestCharacter = () => {
      if (suppressSnapSyncRef.current || isApplyingConfig) return;
      const trackRect = track.getBoundingClientRect();
      const trackCenter = trackRect.left + trackRect.width / 2;
      const nodes = track.querySelectorAll<HTMLElement>("[data-character-id]");
      let nearestId: string | null = null;
      let minDist = Infinity;
      for (const node of nodes) {
        const nodeRect = node.getBoundingClientRect();
        const nodeCenter = nodeRect.left + nodeRect.width / 2;
        const dist = Math.abs(nodeCenter - trackCenter);
        if (dist < minDist) {
          minDist = dist;
          nearestId = node.dataset.characterId ?? null;
        }
      }
      if (!nearestId || nearestId === config.personaId) return;
      const found = visibleCharacters.find((c) => c.id === nearestId);
      if (!found) return;
      if (isSessionLive && !isCharacterCompatibleWithMode(found, config.mode)) return;
      setCarouselStatusText(`Selected ${found.name}`);
      onSelectCharacter(found.id);
    };

    if ("onscrollsnapchange" in HTMLElement.prototype) {
      const handleSnapChange = (ev: Event) => {
        if (suppressSnapSyncRef.current || isApplyingConfig) return;
        const snapTarget = (ev as Event & { snapTargetInline?: HTMLElement | null })
          .snapTargetInline;
        const id = snapTarget?.dataset?.characterId;
        if (!id || id === config.personaId) return;
        const found = visibleCharacters.find((c) => c.id === id);
        if (!found) return;
        if (isSessionLive && !isCharacterCompatibleWithMode(found, config.mode)) return;
        setCarouselStatusText(`Selected ${found.name}`);
        onSelectCharacter(found.id);
      };
      track.addEventListener("scrollsnapchange", handleSnapChange);
      return () => track.removeEventListener("scrollsnapchange", handleSnapChange);
    }

    if ("onscrollend" in window) {
      track.addEventListener("scrollend", selectNearestCharacter);
      return () => track.removeEventListener("scrollend", selectNearestCharacter);
    }

    let debounceId: number | null = null;
    const handleScroll = () => {
      if (debounceId !== null) window.clearTimeout(debounceId);
      debounceId = window.setTimeout(selectNearestCharacter, 120);
    };
    track.addEventListener("scroll", handleScroll, { passive: true });
    return () => {
      if (debounceId !== null) window.clearTimeout(debounceId);
      track.removeEventListener("scroll", handleScroll);
    };
  }, [
    config.mode,
    config.personaId,
    isApplyingConfig,
    isSessionLive,
    onSelectCharacter,
    visibleCharacters,
  ]);

  async function handleSignOut() {
    setIsSigningOut(true);
    try {
      await authClient.signOut();
      setMenuSheetOpen(false);
      router.replace("/");
    } finally {
      setIsSigningOut(false);
    }
  }

  function handleShutterPress() {
    if (!isSessionLive) {
      if (canGoLive && !isStarting) {
        onStartSession();
      } else if (preflightHint) {
        showToast(preflightHint);
      }
      return;
    }
    if (!isStreaming) {
      return;
    }
    onToggleRecordOutput();
  }

  function handleSnapshotPress() {
    if (!hasVideo || !isStreaming) return;
    setFlashKey((k) => k + 1);
    onCaptureOutputSnapshot();
  }

  async function handleShareOrSaveCapture(capture: StudioCapturedMedia) {
    const result = await shareOrDownloadMedia(
      capture.blob,
      capture.filename,
      `Metamorph — ${capture.characterName}`,
    );
    if (result === "shared") {
      showToast("Shared capture");
    } else if (result === "downloaded") {
      showToast("Saved to downloads");
    }
  }

  const latestCapture = captures[0] ?? null;
  const voiceEnergy = Math.min(1, Math.max(inputLevel, outputLevel));

  return (
    <div className="relative h-dvh w-full overflow-hidden bg-background text-foreground select-none">
      {/* FULL-BLEED CAMERA OR VOICE-ONLY VIEWFINDER */}
      {hasVideo ? (
        <div className="relative h-full w-full bg-background">
          {/* Transformed Remote WebRTC Video */}
          <video
            ref={remoteVideoRef}
            autoPlay
            playsInline
            muted
            className={cn(
              "h-full w-full bg-background object-cover",
              !isStreaming && "pointer-events-none invisible absolute inset-0",
            )}
          />

          {/* Local Camera Feed (Full-bleed in preview; floating Raw PiP when streaming) */}
          <video
            ref={localVideoRef}
            muted
            playsInline
            autoPlay
            className={cn(
              "bg-background object-cover transition-all duration-200",
              facingMode === "user" && "-scale-x-100",
              !isStreaming
                ? "h-full w-full"
                : pipVisible
                  ? "pointer-events-none absolute top-[calc(env(safe-area-inset-top)+4.5rem)] left-3.5 z-20 aspect-[9/16] w-20 rounded-2xl border border-white/25 shadow-xl"
                  : "pointer-events-none absolute size-px opacity-0",
              camPaused && (!isStreaming || pipVisible) && "opacity-30 grayscale",
            )}
          />

          {/* Tappable Raw PiP overlay to hide */}
          {isStreaming && pipVisible ? (
            <button
              type="button"
              onClick={() => {
                setPipVisible(false);
                showToast("Raw PiP hidden");
              }}
              aria-label="Hide raw camera preview"
              className="absolute top-[calc(env(safe-area-inset-top)+4.5rem)] left-3.5 z-20 aspect-[9/16] w-20 rounded-2xl"
            >
              <span className="absolute bottom-1.5 left-1.5 rounded bg-black/70 px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-white uppercase">
                Raw
              </span>
            </button>
          ) : null}
        </div>
      ) : (
        /* VOICE-ONLY AUDIO-REACTIVE CANVAS */
        <div className="relative flex h-full w-full flex-col items-center justify-center bg-gradient-to-b from-[#16181f] via-[#11131a] to-background px-6 pb-36">
          <div className="relative flex items-center justify-center">
            <div
              aria-hidden="true"
              className="absolute rounded-full border border-primary/20 transition-transform duration-100"
              style={{
                width: 248,
                height: 248,
                transform: `scale(${1 + voiceEnergy * 0.24})`,
              }}
            />
            <div
              aria-hidden="true"
              className="absolute rounded-full border border-primary/35 transition-transform duration-100"
              style={{
                width: 196,
                height: 196,
                transform: `scale(${1 + voiceEnergy * 0.16})`,
              }}
            />
            <div
              className={cn(
                "relative flex size-36 items-center justify-center overflow-hidden rounded-full border-2 bg-card shadow-2xl transition-all duration-150",
                speechActive
                  ? "border-primary shadow-[0_0_40px_rgba(0,144,255,0.45)]"
                  : "border-white/20",
              )}
              style={{ transform: `scale(${1 + voiceEnergy * 0.08})` }}
            >
              {selectedCharacter?.refImageUrl ? (
                <img
                  src={selectedCharacter.refImageUrl}
                  alt={selectedCharacter.name}
                  className="h-full w-full object-cover opacity-85"
                />
              ) : (
                <WaveformIcon className="size-12 text-accent-foreground" />
              )}
            </div>
          </div>

          <p className="mt-8 text-base font-semibold text-foreground">
            {isStreaming ? (speechActive ? "Voice Live" : "Listening...") : "Voice Preview"}
          </p>
          <p className="mt-1 max-w-xs text-center text-xs text-muted-foreground">
            {monitorMuted
              ? "Headphone monitor is off to prevent echo."
              : "Headphone monitor is on — wear headphones to avoid echo."}
          </p>
        </div>
      )}

      {/* TOP & BOTTOM GRADIENT SCRIMS */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 z-10 h-32 bg-gradient-to-b from-black/75 via-black/35 to-transparent"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 z-10 h-72 bg-gradient-to-t from-black/90 via-black/55 to-transparent"
      />

      {/* SNAPSHOT FLASH OVERLAY */}
      {flashKey > 0 ? (
        <div
          key={flashKey}
          aria-hidden="true"
          className="animate-shutter-flash pointer-events-none absolute inset-0 z-40 bg-white opacity-0"
        />
      ) : null}

      {/* WARM-UP / PROVISIONING OVERLAY */}
      {isWarming && activeSession ? (
        <div className="pointer-events-none absolute inset-0 z-20 flex flex-col items-center justify-center bg-black/50 px-8 pb-24 text-center backdrop-blur-md">
          <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-white/15 bg-black/60 px-3 py-1 text-xs font-semibold text-accent-foreground">
            <Spinner className="size-3.5" />
            <span>{statusBadge?.label ?? "Starting..."}</span>
          </div>
          <h2 className="text-base font-semibold text-white">{readyMessage.title}</h2>
          <p className="mt-1 max-w-xs text-xs text-white/75">{readyMessage.subtitle}</p>
        </div>
      ) : null}

      {/* TOP FLOATING BAR */}
      <div className="absolute inset-x-0 top-0 z-30 flex items-center justify-between gap-2 px-3.5 pt-[max(0.75rem,env(safe-area-inset-top))]">
        {/* Left: Status Pill + End Session Button */}
        <div className="flex items-center gap-1.5">
          <div className="inline-flex h-9 items-center gap-1.5 rounded-full border border-white/15 bg-black/60 px-3 text-xs font-semibold text-white backdrop-blur-md">
            {isRecordingOutput ? (
              <>
                <span className="size-2 animate-pulse rounded-full bg-destructive" />
                <span className="tabular-nums">REC {formatTimer(recordingDurationS)}</span>
              </>
            ) : statusBadge ? (
              <>
                {statusBadge.indicator === "live-dot" ? (
                  <span className="size-2 animate-pulse rounded-full bg-primary" />
                ) : statusBadge.indicator === "spinner" ? (
                  <Spinner className="size-3 text-accent-foreground" />
                ) : (
                  <span className="size-2 rounded-full bg-muted-foreground" />
                )}
                <span>{statusBadge.label}</span>
              </>
            ) : (
              <>
                <span className="size-2 rounded-full bg-muted-foreground" />
                <span>Preview</span>
              </>
            )}
          </div>

          {isSessionLive ? (
            <button
              type="button"
              disabled={isStopping}
              onClick={onStopSession}
              aria-label="End live session"
              className="inline-flex h-9 items-center rounded-full bg-destructive/90 px-3 text-xs font-semibold text-destructive-foreground shadow-sm transition-transform active:scale-95 disabled:opacity-50"
            >
              {isStopping ? "..." : "End"}
            </button>
          ) : null}
        </div>

        {/* Center: Mode Switcher Pill */}
        <button
          type="button"
          onClick={() => setModeSheetOpen(true)}
          aria-haspopup="dialog"
          aria-label="Change transform mode"
          className={cn(
            "inline-flex h-9 items-center gap-1 rounded-full border border-white/15 bg-black/60 px-3 text-xs font-semibold text-white backdrop-blur-md transition-transform active:scale-95",
            isSessionLive && "opacity-80",
          )}
        >
          <span className="truncate">{currentModeLabel}</span>
          {!isSessionLive ? <CaretDownIcon className="size-3.5 text-white/75" /> : null}
        </button>

        {/* Right: Studio Menu Button */}
        <button
          type="button"
          onClick={() => setMenuSheetOpen(true)}
          aria-haspopup="dialog"
          aria-label="Open studio menu"
          className="inline-flex size-9 items-center justify-center rounded-full border border-white/15 bg-black/60 text-white backdrop-blur-md transition-transform active:scale-95"
        >
          <DotsThreeVerticalIcon className="size-5" weight="bold" />
        </button>
      </div>

      {/* FLOATING BANNERS & TOASTS */}
      <div className="pointer-events-none absolute top-[calc(max(0.75rem,env(safe-area-inset-top))+3rem)] right-16 left-3.5 z-30 flex flex-col items-start gap-1.5">
        {countdownWarningS !== null ? (
          <div
            role="status"
            className="rounded-full border border-destructive/50 bg-destructive/85 px-3 py-1 text-xs font-semibold text-white backdrop-blur-md"
          >
            Session pausing in {countdownWarningS}s
          </div>
        ) : null}

        {errorBanner ? (
          <div
            role="alert"
            className="pointer-events-auto flex max-w-full items-center gap-2 rounded-2xl border border-destructive/50 bg-black/80 px-3 py-1.5 text-xs font-medium text-destructive-text backdrop-blur-md"
          >
            <span className="line-clamp-2">{errorBanner}</span>
            <button
              type="button"
              onClick={onDismissError}
              aria-label="Dismiss error"
              className="shrink-0 rounded-full p-0.5 text-white/80 hover:text-white"
            >
              <XIcon className="size-3.5" />
            </button>
          </div>
        ) : null}

        {noticeBanner ? (
          <div
            role="status"
            className="pointer-events-auto flex max-w-full items-center gap-2 rounded-full border border-primary/40 bg-black/75 px-3 py-1.5 text-xs font-medium text-accent-foreground backdrop-blur-md"
          >
            <span className="truncate">{noticeBanner}</span>
            <button
              type="button"
              onClick={onDismissNotice}
              aria-label="Dismiss notice"
              className="shrink-0 rounded-full p-0.5 text-white/80 hover:text-white"
            >
              <XIcon className="size-3.5" />
            </button>
          </div>
        ) : null}

        {transientToast ? (
          <div
            role="status"
            aria-live="polite"
            className="rounded-full border border-white/15 bg-black/75 px-3.5 py-1.5 text-xs font-medium text-white shadow-lg backdrop-blur-md"
          >
            {transientToast}
          </div>
        ) : null}

        {!isSessionLive && !canGoLive && preflightHint && !errorBanner && !transientToast ? (
          <div
            role="status"
            className="rounded-full border border-white/15 bg-black/65 px-3 py-1 text-xs font-medium text-white/85 backdrop-blur-md"
          >
            {preflightHint}
          </div>
        ) : null}
      </div>

      {/* RIGHT VERTICAL CAMERA RAIL */}
      <div className="absolute top-[calc(max(0.75rem,env(safe-area-inset-top))+4rem)] right-3.5 z-30 flex flex-col items-center gap-2.5">
        {hasVideo ? (
          <button
            type="button"
            onClick={() => {
              onFlipCamera();
              showToast(facingMode === "user" ? "Rear camera" : "Front camera");
            }}
            aria-label="Flip camera"
            className="flex size-10 items-center justify-center rounded-full border border-white/15 bg-black/60 text-white backdrop-blur-md transition-transform active:scale-90"
          >
            <CameraRotateIcon className="size-5" />
          </button>
        ) : null}

        {hasVideo ? (
          <button
            type="button"
            onClick={onToggleCamPaused}
            aria-label={camPaused ? "Resume camera" : "Pause camera"}
            aria-pressed={camPaused}
            className={cn(
              "flex size-10 items-center justify-center rounded-full border backdrop-blur-md transition-transform active:scale-90",
              camPaused
                ? "border-destructive/70 bg-destructive/25 text-destructive-text"
                : "border-white/15 bg-black/60 text-white",
            )}
          >
            {camPaused ? (
              <VideoCameraSlashIcon className="size-5" />
            ) : (
              <VideoCameraIcon className="size-5" />
            )}
          </button>
        ) : null}

        {hasVoice ? (
          <>
            <button
              type="button"
              onClick={onToggleMicMuted}
              aria-label={micMuted ? "Unmute microphone" : "Mute microphone"}
              aria-pressed={micMuted}
              className={cn(
                "flex size-10 items-center justify-center rounded-full border backdrop-blur-md transition-transform active:scale-90",
                micMuted
                  ? "border-destructive/70 bg-destructive/25 text-destructive-text"
                  : "border-white/15 bg-black/60 text-white",
              )}
            >
              {micMuted ? (
                <MicrophoneSlashIcon className="size-5" />
              ) : (
                <MicrophoneIcon className="size-5" />
              )}
            </button>

            <button
              type="button"
              onClick={() => {
                onToggleMonitorMuted();
                showToast(monitorMuted ? "Voice monitor on" : "Voice monitor muted");
              }}
              aria-label={monitorMuted ? "Enable voice monitor" : "Mute voice monitor"}
              aria-pressed={!monitorMuted}
              className={cn(
                "flex size-10 items-center justify-center rounded-full border backdrop-blur-md transition-transform active:scale-90",
                !monitorMuted
                  ? "border-accent-foreground/60 bg-primary/25 text-accent-foreground"
                  : "border-white/15 bg-black/60 text-white/80",
              )}
            >
              {monitorMuted ? (
                <SpeakerSlashIcon className="size-5" />
              ) : (
                <SpeakerHighIcon className="size-5" />
              )}
            </button>
          </>
        ) : null}

        {hasVideo ? (
          <button
            type="button"
            onClick={() => setPresetsVisible((v) => !v)}
            aria-label="Toggle style presets"
            aria-pressed={presetsVisible}
            className={cn(
              "flex size-10 items-center justify-center rounded-full border backdrop-blur-md transition-transform active:scale-90",
              presetsVisible
                ? "border-accent-foreground/60 bg-primary/25 text-accent-foreground"
                : "border-white/15 bg-black/60 text-white/80",
            )}
          >
            <SparkleIcon className="size-5" />
          </button>
        ) : null}

        {hasVideo && isStreaming ? (
          <button
            type="button"
            onClick={() => setPipVisible((v) => !v)}
            aria-label="Toggle raw camera picture-in-picture"
            aria-pressed={pipVisible}
            className={cn(
              "flex size-10 items-center justify-center rounded-full border backdrop-blur-md transition-transform active:scale-90",
              pipVisible
                ? "border-accent-foreground/60 bg-primary/25 text-accent-foreground"
                : "border-white/15 bg-black/60 text-white/80",
            )}
          >
            <PictureInPictureIcon className="size-5" />
          </button>
        ) : null}
      </div>

      {/* BOTTOM CAMERA DECK */}
      <div className="absolute inset-x-0 bottom-0 z-30 flex flex-col gap-2.5 pb-[max(1.25rem,env(safe-area-inset-bottom))]">
        {/* Style Preset Chips (Video Modes) */}
        {hasVideo && presetsVisible ? (
          <div className="px-3.5">
            <div
              role="radiogroup"
              aria-label="Transform style preset"
              className="mobile-preset-track no-scrollbar flex gap-1.5 overflow-x-auto"
            >
              {STYLE_SUGGESTIONS.map((suggestion) => {
                const isSelectedChip = config.prompt.trim() === suggestion.value;
                return (
                  <button
                    key={suggestion.label}
                    type="button"
                    role="radio"
                    aria-checked={isSelectedChip}
                    disabled={isApplyingConfig}
                    onClick={() => onPickStyleSuggestion(suggestion.value)}
                    className={cn(
                      "shrink-0 rounded-full border px-3 py-1.5 text-xs font-medium backdrop-blur-md transition-all active:scale-95 disabled:opacity-50",
                      isSelectedChip
                        ? "border-accent-foreground/60 bg-primary/30 text-white"
                        : "border-white/15 bg-black/55 text-white/85 hover:text-white",
                    )}
                  >
                    {suggestion.label}
                  </button>
                );
              })}
            </div>
          </div>
        ) : null}

        {/* Active Character Pill */}
        <div className="flex items-center justify-center px-4">
          <div className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-black/60 px-3 py-1 text-xs backdrop-blur-md">
            <span className="max-w-44 truncate font-semibold text-white">
              {selectedCharacter ? selectedCharacter.name : "Pick a character"}
            </span>
            {selectedCharacter ? (
              <>
                <span className="size-1 rounded-full bg-white/40" />
                <span className="text-muted-foreground">
                  {formatModeLabel(selectedCharacter.modalities)}
                </span>
              </>
            ) : null}
          </div>
        </div>

        {/* Snapchat-Style Character Lens Carousel */}
        <section
          aria-roledescription="carousel"
          aria-label="Character transformers"
          className="relative"
        >
          {visibleCharacters.length > 0 ? (
            <>
              <div
                ref={lensTrackRef}
                tabIndex={0}
                role="group"
                aria-label="Characters"
                className="mobile-lens-track relative no-scrollbar flex items-center gap-3.5 overflow-x-auto py-3.5"
              >
                {/* Exact leading spacer: 50% - 28px (half 56px avatar) - 14px (gap-3.5) */}
                <div aria-hidden="true" className="w-[calc(50%-42px)] shrink-0" />

                {visibleCharacters.map((character, idx) => {
                  const isSelected = character.id === config.personaId;
                  const isCompatible =
                    !isSessionLive || isCharacterCompatibleWithMode(character, config.mode);
                  return (
                    <button
                      key={character.id}
                      type="button"
                      data-character-id={character.id}
                      role="group"
                      aria-roledescription="slide"
                      aria-label={`${character.name}, ${idx + 1} of ${visibleCharacters.length}`}
                      aria-current={isSelected ? "true" : undefined}
                      disabled={!isCompatible || isApplyingConfig}
                      onClick={() => {
                        centerCharacterInCarousel(character.id, true);
                        setCarouselStatusText(`Selected ${character.name}`);
                        onSelectCharacter(character.id);
                      }}
                      className={cn(
                        "relative flex size-14 shrink-0 snap-center items-center justify-center overflow-hidden rounded-full border-2 bg-surface transition-all duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary disabled:opacity-40",
                        isSelected
                          ? "scale-110 border-white opacity-100 shadow-[0_0_20px_rgba(0,144,255,0.5)] ring-2 ring-primary ring-offset-2 ring-offset-background"
                          : "border-white/30 opacity-75 shadow-md hover:opacity-95",
                      )}
                    >
                      {character.refImageUrl ? (
                        <img
                          src={character.refImageUrl}
                          alt={character.name}
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <div className="flex h-full w-full items-center justify-center bg-gradient-to-br from-primary/70 to-accent text-white">
                          <WaveformIcon className="size-6" />
                        </div>
                      )}
                    </button>
                  );
                })}

                <Link
                  href="/characters"
                  aria-label="Create new character"
                  className="flex size-12 shrink-0 items-center justify-center rounded-full border border-white/20 bg-black/60 text-white/90 backdrop-blur-md transition-transform active:scale-95"
                >
                  <PlusIcon className="size-5" weight="bold" />
                </Link>

                {/* Exact trailing spacer so max scroll centers the last character with '+' cleanly beside it */}
                <div aria-hidden="true" className="w-[max(0px,calc(50%-104px))] shrink-0" />
              </div>

              <p className="sr-only" role="status" aria-live="polite">
                {carouselStatusText}
              </p>
            </>
          ) : (
            <div className="flex items-center justify-center px-4 py-2">
              <Link
                href="/characters"
                className="inline-flex h-10 items-center gap-1.5 rounded-full border border-white/20 bg-black/65 px-4 text-xs font-semibold text-white backdrop-blur-md transition-transform active:scale-95"
              >
                <PlusIcon className="size-4" weight="bold" />
                <span>
                  {personas.length === 0
                    ? "Create your first character"
                    : "Create character for this mode"}
                </span>
              </Link>
            </div>
          )}
        </section>

        {/* PRIMARY SHUTTER ROW */}
        <div className="mt-0.5 grid grid-cols-3 items-center px-6">
          {/* Left: Captured Media Tray */}
          <div className="flex justify-start">
            <button
              type="button"
              onClick={() => {
                if (latestCapture) {
                  onOpenReviewCapture(latestCapture);
                } else {
                  showToast("Record a clip or take a snapshot first");
                }
              }}
              aria-label="Open captured recordings"
              className="relative flex size-12 items-center justify-center overflow-hidden rounded-xl border border-white/20 bg-black/60 text-white/85 backdrop-blur-md transition-transform active:scale-90"
            >
              {latestCapture ? (
                latestCapture.kind === "photo" ? (
                  <img
                    src={latestCapture.url}
                    alt="Latest snapshot"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full w-full flex-col items-center justify-center bg-primary/25 text-accent-foreground">
                    <PlayIcon className="size-4" weight="fill" />
                    <span className="text-[10px] font-semibold tabular-nums">
                      {formatTimer(latestCapture.durationS)}
                    </span>
                  </div>
                )
              ) : (
                <ImagesIcon className="size-5" />
              )}

              {captures.length > 0 ? (
                <span className="absolute -top-1 -right-1 flex h-5 min-w-5 items-center justify-center rounded-full bg-primary px-1 text-[11px] font-bold text-primary-foreground">
                  {captures.length}
                </span>
              ) : null}
            </button>
          </div>

          {/* Center: Hero Shutter Button (Two-Step Flow) */}
          <div className="flex flex-col items-center">
            <button
              type="button"
              onClick={handleShutterPress}
              disabled={isSessionLive && !isStreaming}
              aria-label={
                !isSessionLive
                  ? "Start session"
                  : !isStreaming
                    ? "Starting session"
                    : isRecordingOutput
                      ? "Stop recording"
                      : "Start recording"
              }
              className={cn(
                "relative flex size-[74px] items-center justify-center rounded-full transition-transform focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-primary active:scale-95 disabled:opacity-80",
                !isSessionLive && !canGoLive && "opacity-55",
              )}
            >
              {isRecordingOutput ? (
                <span
                  aria-hidden="true"
                  className="absolute inset-0 animate-ping rounded-full border-2 border-destructive/75"
                />
              ) : null}

              {/* Outer Shutter Ring */}
              <span
                aria-hidden="true"
                className={cn(
                  "absolute inset-0 rounded-full border-[3.5px] transition-colors",
                  isRecordingOutput
                    ? "border-destructive"
                    : isSessionLive && !isStreaming
                      ? "border-primary/60"
                      : "border-white/95",
                )}
              />

              {/* Inner Core */}
              <span
                className={cn(
                  "flex items-center justify-center shadow-inner transition-all duration-200",
                  !isSessionLive
                    ? "size-[58px] rounded-full bg-primary text-primary-foreground"
                    : !isStreaming
                      ? "size-[54px] rounded-full bg-surface text-foreground"
                      : isRecordingOutput
                        ? "size-7 rounded-[7px] bg-destructive"
                        : "size-[58px] rounded-full bg-destructive",
                )}
              >
                {!isSessionLive ? (
                  isStarting ? (
                    <Spinner className="size-5" />
                  ) : (
                    <PlayIcon className="size-5 translate-x-0.5" weight="fill" />
                  )
                ) : !isStreaming ? (
                  <Spinner className="size-5 text-accent-foreground" />
                ) : null}
              </span>
            </button>

            <span className="mt-1.5 text-xs font-semibold text-white/90">
              {!isSessionLive
                ? isStarting
                  ? "Starting..."
                  : "Start Session"
                : !isStreaming
                  ? "Preparing..."
                  : isRecordingOutput
                    ? "Stop Clip"
                    : "Tap to Record"}
            </span>
          </div>

          {/* Right: Snapshot Button (hidden in Voice-only mode while preserving shutter centering) */}
          <div className="flex justify-end">
            {hasVideo ? (
              <button
                type="button"
                disabled={!isStreaming}
                onClick={handleSnapshotPress}
                aria-label="Take snapshot"
                className="flex size-12 items-center justify-center rounded-full border border-white/20 bg-black/60 text-white backdrop-blur-md transition-all active:scale-90 disabled:opacity-35"
              >
                <CameraIcon className="size-5" />
              </button>
            ) : null}
          </div>
        </div>
      </div>

      {/* MODE SELECTOR SHEET */}
      <NativeModalSheet
        open={modeSheetOpen}
        titleId={modeTitleId}
        onClose={() => setModeSheetOpen(false)}
      >
        <div className="rounded-2xl border border-border bg-card p-5 shadow-2xl">
          <div className="flex items-center justify-between gap-3">
            <h1 id={modeTitleId} className="text-base font-semibold text-foreground">
              What to transform
            </h1>
            <button
              type="button"
              onClick={() => setModeSheetOpen(false)}
              aria-label="Close mode selector"
              className="flex size-8 items-center justify-center rounded-full bg-surface text-muted-foreground hover:text-foreground"
            >
              <XIcon className="size-4" />
            </button>
          </div>

          <p className="mt-1 text-xs text-muted-foreground">
            {isSessionLive
              ? "End the active session to switch transform modes."
              : "Choose whether to transform your look, your voice, or both."}
          </p>

          <div className="mt-4 flex flex-col gap-2">
            {STUDIO_MODES.map((opt) => {
              const selected = config.mode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  disabled={isSessionLive}
                  onClick={() => {
                    const keepCharacter = Boolean(
                      selectedCharacter && characterSupportsMode(selectedCharacter, opt.value),
                    );
                    onChangeConfig({
                      mode: opt.value,
                      ...(keepCharacter ? {} : { personaId: "" }),
                    });
                    setModeSheetOpen(false);
                  }}
                  className={cn(
                    "flex w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-3 text-left transition-colors disabled:opacity-45",
                    selected
                      ? "border-primary bg-accent-soft/75 text-foreground"
                      : "border-border bg-surface text-foreground hover:border-primary/60",
                  )}
                >
                  <div>
                    <p className="text-xs font-semibold">{opt.label}</p>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {STUDIO_MODE_DESCRIPTIONS[opt.value]}
                    </p>
                  </div>
                  <span
                    className={cn(
                      "size-3 shrink-0 rounded-full",
                      selected ? "bg-primary" : "border border-muted-foreground/50",
                    )}
                  />
                </button>
              );
            })}
          </div>
        </div>
      </NativeModalSheet>

      {/* STUDIO MENU SHEET */}
      <NativeModalSheet
        open={menuSheetOpen}
        titleId={menuTitleId}
        onClose={() => setMenuSheetOpen(false)}
      >
        <div className="rounded-2xl border border-border bg-card p-5 shadow-2xl">
          <div className="flex items-center justify-between gap-3">
            <h1 id={menuTitleId} className="text-base font-semibold text-foreground">
              Metamorph Studio
            </h1>
            <button
              type="button"
              onClick={() => setMenuSheetOpen(false)}
              aria-label="Close studio menu"
              className="flex size-8 items-center justify-center rounded-full bg-surface text-muted-foreground hover:text-foreground"
            >
              <XIcon className="size-4" />
            </button>
          </div>

          <div className="mt-4 flex flex-col gap-2.5">
            <Link
              href="/characters"
              onClick={() => setMenuSheetOpen(false)}
              className="flex items-center justify-between rounded-xl border border-border bg-surface px-3.5 py-3 text-xs font-semibold text-foreground transition-colors hover:border-primary"
            >
              <span className="inline-flex items-center gap-2">
                <MaskHappyIcon className="size-4 text-primary" />
                Manage Characters
              </span>
              <span className="text-accent-foreground">Open</span>
            </Link>

            {hasVideo ? (
              <div className="flex items-center justify-between gap-3 rounded-xl border border-border bg-surface px-3.5 py-3 text-xs">
                <div>
                  <p className="font-semibold text-foreground">Aspect ratio</p>
                  <p className="text-muted-foreground">
                    {isSessionLive ? "End session to change" : "Portrait is default on mobile"}
                  </p>
                </div>
                <div className="inline-flex rounded-full border border-border bg-background p-0.5">
                  {(
                    ["portrait", "landscape"] as const satisfies ReadonlyArray<VideoOrientation>
                  ).map((value) => {
                    const active = config.orientation === value;
                    return (
                      <button
                        key={value}
                        type="button"
                        disabled={isSessionLive}
                        onClick={() => onChangeConfig({ orientation: value })}
                        className={cn(
                          "rounded-full px-2.5 py-1 text-xs font-semibold capitalize transition-colors disabled:opacity-50",
                          active ? "bg-primary text-primary-foreground" : "text-muted-foreground",
                        )}
                      >
                        {value}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : null}

            {hasVoice && microphones.length > 1 ? (
              <label className="flex flex-col gap-1.5 rounded-xl border border-border bg-surface px-3.5 py-3 text-xs">
                <span className="font-semibold text-foreground">Microphone</span>
                <select
                  value={selectedMicId}
                  onChange={(e) => onSelectMic(e.target.value)}
                  className="rounded-lg border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
                >
                  {microphones.map((mic) => (
                    <option key={mic.deviceId} value={mic.deviceId}>
                      {mic.label}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}

            {hasVoice && speakers.length > 1 ? (
              <label className="flex flex-col gap-1.5 rounded-xl border border-border bg-surface px-3.5 py-3 text-xs">
                <span className="font-semibold text-foreground">Output speaker</span>
                <select
                  value={selectedSpeakerId}
                  onChange={(e) => onSelectSpeaker(e.target.value)}
                  className="rounded-lg border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
                >
                  {speakers.map((speaker) => (
                    <option key={speaker.deviceId} value={speaker.deviceId}>
                      {speaker.label}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}

            <button
              type="button"
              disabled={isSigningOut}
              onClick={() => void handleSignOut()}
              className="flex w-full items-center justify-between rounded-xl border border-border px-3.5 py-3 text-left text-xs font-semibold text-destructive-text transition-colors hover:bg-destructive/10 disabled:opacity-50"
            >
              <span className="inline-flex items-center gap-2">
                {isSigningOut ? <Spinner className="size-4" /> : <SignOutIcon className="size-4" />}
                Sign out
              </span>
              {authSession ? (
                <span className="max-w-36 truncate font-normal text-muted-foreground">
                  {authSession.user.name || authSession.user.email}
                </span>
              ) : null}
            </button>
          </div>
        </div>
      </NativeModalSheet>

      {/* POST-CAPTURE REVIEW SHEET */}
      <NativeModalSheet
        open={Boolean(activeReviewCapture)}
        titleId={reviewTitleId}
        onClose={() => onOpenReviewCapture(null)}
      >
        {activeReviewCapture ? (
          <div className="overflow-hidden rounded-2xl border border-border bg-card shadow-2xl">
            <div className="relative bg-background">
              {activeReviewCapture.kind === "photo" ? (
                <img
                  src={activeReviewCapture.url}
                  alt={`Snapshot with ${activeReviewCapture.characterName}`}
                  className="max-h-72 w-full bg-background object-contain"
                />
              ) : activeReviewCapture.mimeType.startsWith("audio/") ? (
                <div className="flex flex-col items-center gap-4 px-5 py-8">
                  <div className="flex size-16 items-center justify-center rounded-full border border-primary/40 bg-accent-soft text-accent-foreground">
                    <WaveformIcon className="size-8" />
                  </div>
                  <audio src={activeReviewCapture.url} controls className="w-full" />
                </div>
              ) : (
                <video
                  src={activeReviewCapture.url}
                  controls
                  playsInline
                  autoPlay
                  loop
                  className="max-h-72 w-full bg-background object-contain"
                />
              )}

              <div className="pointer-events-none absolute inset-x-0 top-0 flex items-center justify-between p-3">
                <span className="rounded-full border border-white/15 bg-black/65 px-2.5 py-1 text-xs font-semibold text-white backdrop-blur-md">
                  {activeReviewCapture.kind === "clip"
                    ? `Clip · ${formatTimer(activeReviewCapture.durationS)}`
                    : "Snapshot · JPG"}
                </span>
                <button
                  type="button"
                  onClick={() => onOpenReviewCapture(null)}
                  aria-label="Close capture review"
                  className="pointer-events-auto flex size-8 items-center justify-center rounded-full border border-white/15 bg-black/65 text-white backdrop-blur-md"
                >
                  <XIcon className="size-4" />
                </button>
              </div>
            </div>

            <div className="p-4">
              <h1 id={reviewTitleId} className="text-sm font-semibold text-foreground">
                {activeReviewCapture.characterName}
              </h1>
              <p className="mt-0.5 text-xs text-muted-foreground">
                {activeReviewCapture.modeLabel}
                {activeReviewCapture.presetLabel ? ` · ${activeReviewCapture.presetLabel}` : ""}
              </p>

              <div className="mt-4 grid grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => void handleShareOrSaveCapture(activeReviewCapture)}
                  className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl bg-primary px-3 text-xs font-semibold text-primary-foreground transition-colors hover:bg-primary-hover"
                >
                  <ShareFatIcon className="size-4" />
                  Save / Share
                </button>
                <button
                  type="button"
                  onClick={() => onOpenReviewCapture(null)}
                  className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl border border-border bg-surface px-3 text-xs font-semibold text-foreground transition-colors hover:border-primary"
                >
                  Record Another
                </button>
              </div>

              <button
                type="button"
                onClick={() => {
                  onDiscardCapture(activeReviewCapture.id);
                  onOpenReviewCapture(null);
                  showToast("Take discarded");
                }}
                className="mt-2.5 inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-xl text-xs font-medium text-destructive-text transition-colors hover:bg-destructive/10"
              >
                <TrashIcon className="size-4" />
                Discard take
              </button>
            </div>
          </div>
        ) : null}
      </NativeModalSheet>
    </div>
  );
}
