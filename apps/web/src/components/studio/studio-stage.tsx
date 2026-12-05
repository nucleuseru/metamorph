"use client";

import type { OrchestratedSessionStatus, SessionEngineStatusResponse } from "@metamorph/shared";
import {
  ArrowsOutIcon,
  CameraIcon,
  CaretDownIcon,
  InfoIcon,
  MicrophoneIcon,
  MicrophoneSlashIcon,
  PlayIcon,
  RecordIcon,
  SpeakerHighIcon,
  SpeakerSlashIcon,
  StopIcon,
  VideoCameraIcon,
  VideoCameraSlashIcon,
  WaveformIcon,
  XIcon,
} from "@phosphor-icons/react";
import { useEffect, useState, type ReactNode, type RefObject } from "react";

import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import type { SessionDetail } from "@/lib/api-client";
import type { MediaDeviceOption } from "@/lib/media/devices";
import type { EngineStreamPhase, VideoActivityState } from "@/lib/media/session-engine-client";
import { cn } from "@/lib/utils";

export type StudioViewLayout = "pip" | "split";

interface StudioStageProps {
  localVideoRef: RefObject<HTMLVideoElement | null>;
  outputCanvasRef: RefObject<HTMLCanvasElement | null>;
  hasVideo: boolean;
  hasVoice: boolean;
  activeSession: SessionDetail | null;
  sessionStatus: OrchestratedSessionStatus | null;
  engineStatus: SessionEngineStatusResponse | null;
  streamPhase: EngineStreamPhase;
  videoActivity: VideoActivityState;
  videoActivityReason: string | null;
  inputLevel: number;
  outputLevel: number;
  speechActive: boolean;
  micMuted: boolean;
  camPaused: boolean;
  monitorMuted: boolean;
  viewLayout: StudioViewLayout;
  isRecordingOutput: boolean;
  recordingDurationS: number;
  cameras: MediaDeviceOption[];
  microphones: MediaDeviceOption[];
  speakers: MediaDeviceOption[];
  selectedCameraId: string;
  selectedMicId: string;
  selectedSpeakerId: string;
  isStarting: boolean;
  isStopping: boolean;
  canGoLive: boolean;
  preflightHint: string | null;
  onToggleMicMuted: () => void;
  onToggleCamPaused: () => void;
  onToggleMonitorMuted: () => void;
  onToggleRecordOutput: () => void;
  onCaptureOutputSnapshot: () => void;
  onSelectCamera: (id: string) => void;
  onSelectMic: (id: string) => void;
  onSelectSpeaker: (id: string) => void;
  onStartSession: () => void;
  onStopSession: () => void;
}

function formatTimer(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function getCoachingMessage(
  activity: VideoActivityState,
  _reason: string | null,
): { title: string; subtitle?: string } | null {
  if (!activity || activity === "editing") return null;
  if (activity === "session_reset") {
    return {
      title: "Welcome back — refreshing video...",
      subtitle: "Your stream will resume in a moment.",
    };
  }
  return null;
}

function getSessionReadyMessage(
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

interface StageStatusBadge {
  readonly label: string;
  readonly variant: "secondary" | "accent" | "destructive" | "live";
  readonly indicator?: "spinner" | "live-dot";
}

/**
 * Resolves the top-left stage status badge from the orchestrated session
 * lifecycle and client WebSocket stream phase.
 */
function getStageStatusBadge({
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
  if (streamPhase === "connecting" || streamPhase === "authenticating") {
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

export function StudioStage({
  localVideoRef,
  outputCanvasRef,
  hasVideo,
  hasVoice,
  activeSession,
  sessionStatus,
  engineStatus,
  streamPhase,
  videoActivity,
  videoActivityReason,
  inputLevel,
  outputLevel,
  speechActive,
  micMuted,
  camPaused,
  monitorMuted,
  viewLayout,
  isRecordingOutput,
  recordingDurationS,
  cameras,
  microphones,
  speakers,
  selectedCameraId,
  selectedMicId,
  selectedSpeakerId,
  isStarting,
  isStopping,
  canGoLive,
  preflightHint,
  onToggleMicMuted,
  onToggleCamPaused,
  onToggleMonitorMuted,
  onToggleRecordOutput,
  onCaptureOutputSnapshot,
  onSelectCamera,
  onSelectMic,
  onSelectSpeaker,
  onStartSession,
  onStopSession,
}: StudioStageProps) {
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [showFullscreenToast, setShowFullscreenToast] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    if (!isFullscreen) {
      setShowFullscreenToast(false);
      return;
    }
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setIsFullscreen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isFullscreen]);

  useEffect(() => {
    if (!showFullscreenToast) return;
    const timer = window.setTimeout(() => setShowFullscreenToast(false), 60_000);
    return () => window.clearTimeout(timer);
  }, [showFullscreenToast]);

  useEffect(() => {
    if (!activeSession) {
      setElapsedSeconds(0);
      return;
    }
    const createdMs = Date.parse(activeSession.createdAt);
    const updateElapsed = () => {
      setElapsedSeconds(Math.max(0, Math.floor((Date.now() - createdMs) / 1000)));
    };
    updateElapsed();
    const timer = window.setInterval(updateElapsed, 1_000);
    return () => window.clearInterval(timer);
  }, [activeSession]);

  const isSessionLive = Boolean(activeSession);
  const isStreaming = streamPhase === "streaming";
  const isReconnecting = streamPhase === "reconnecting";
  const isCleanView = hasVideo && isFullscreen;
  const isSplitView = viewLayout === "split" && isStreaming && !isCleanView;
  const isProvisioningOrWarming =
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
      streamPhase === "authenticating" ||
      streamPhase === "starting");

  const statusBadge = getStageStatusBadge({
    isSessionLive,
    isStarting,
    isStopping,
    sessionStatus,
    streamPhase,
  });

  const coaching = isStreaming ? getCoachingMessage(videoActivity, videoActivityReason) : null;
  const sessionReadyMessage = getSessionReadyMessage(hasVideo, hasVoice);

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

  return (
    <div className="flex flex-col gap-4">
      {/* Pre-flight Guardrail Hint */}
      {!isSessionLive && !canGoLive && preflightHint ? (
        <div
          role="status"
          className="flex items-center gap-2 rounded-md border border-border bg-card px-3 py-2 text-xs font-medium text-muted-foreground"
        >
          <InfoIcon className="size-4 shrink-0 text-accent-foreground" />
          <span>{preflightHint}</span>
        </div>
      ) : null}

      {/* Main Stage Surface */}
      <div
        className={cn(
          "relative overflow-hidden",
          isFullscreen
            ? "fixed inset-0 z-50 h-dvh w-dvw rounded-none border-0"
            : "aspect-video w-full rounded-md border border-border",
          hasVideo ? "bg-background" : "bg-card",
        )}
      >
        {/* Top Overlay Status */}
        {!isCleanView ? (
          <div className="pointer-events-none absolute top-3 right-3 left-3 z-20 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              {statusBadge ? (
                <Badge variant={statusBadge.variant} className="bg-background/95 backdrop-blur-sm">
                  {statusBadge.indicator === "live-dot" ? (
                    <span className="size-2 animate-pulse rounded-full bg-primary" />
                  ) : statusBadge.indicator === "spinner" ? (
                    <Spinner className="size-3" />
                  ) : null}
                  {statusBadge.label}
                </Badge>
              ) : null}

              {activeSession && isStreaming ? (
                <Badge
                  variant="outline"
                  className="bg-background/95 text-foreground tabular-nums backdrop-blur-sm"
                >
                  {formatTimer(elapsedSeconds)}
                </Badge>
              ) : null}

              {countdownWarningS !== null ? (
                <Badge variant="destructive" className="bg-background/95 backdrop-blur-sm">
                  Session pausing in {countdownWarningS}s
                </Badge>
              ) : null}
            </div>

            {hasVideo ? (
              <Button
                type="button"
                variant="outline"
                size="icon-sm"
                aria-label="Enter fullscreen preview"
                title="Enter windowed fullscreen preview (press Esc to exit)"
                onClick={() => {
                  setIsFullscreen(true);
                  setShowFullscreenToast(true);
                }}
                className="pointer-events-auto bg-background/95 backdrop-blur-sm"
              >
                <ArrowsOutIcon />
              </Button>
            ) : null}
          </div>
        ) : null}

        {isFullscreen && showFullscreenToast ? (
          <div
            role="status"
            className="fixed top-4 left-1/2 z-50 flex -translate-x-1/2 items-center gap-2 rounded-full border border-border bg-card/95 py-1.5 pr-2 pl-3.5 text-xs font-medium text-foreground shadow-sm backdrop-blur-sm"
          >
            <span>Press Esc to exit fullscreen</span>
            <button
              type="button"
              aria-label="Dismiss"
              onClick={() => setShowFullscreenToast(false)}
              className="inline-flex size-5 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-surface hover:text-foreground"
            >
              <XIcon className="size-3.5" />
            </button>
          </div>
        ) : null}

        {/* Video + Split / PiP View */}
        {hasVideo ? (
          <div
            className={cn(
              "relative h-full w-full",
              isSplitView ? "grid grid-cols-2 gap-0.5 bg-border" : "",
            )}
          >
            {/* Transformed Output Canvas */}
            <canvas
              ref={outputCanvasRef}
              className={cn("h-full w-full bg-background object-contain", !isStreaming && "hidden")}
            />

            {/* Local Self-View Video (Full in Preview, PiP or Split when Streaming) */}
            <video
              ref={localVideoRef}
              muted
              playsInline
              autoPlay
              className={cn(
                isFullscreen ? "object-contain transition-all" : "object-cover transition-all",
                !isStreaming
                  ? "h-full w-full"
                  : isCleanView
                    ? "pointer-events-none absolute size-px opacity-0"
                    : isSplitView
                      ? "h-full w-full bg-background"
                      : "absolute right-3 bottom-3 z-10 aspect-video w-36 rounded-md border border-border bg-background shadow-sm sm:w-48",
                camPaused && !isCleanView && "opacity-30 grayscale",
              )}
            />
          </div>
        ) : (
          /* Voice-Only Stage */
          <div className="flex h-full w-full flex-col items-center justify-center gap-6 px-6 py-6">
            <div className="flex flex-col items-center gap-2 text-center">
              <div
                className={cn(
                  "flex size-14 items-center justify-center rounded-full border border-border bg-surface text-foreground transition-colors",
                  speechActive && "border-primary/40 bg-accent-soft text-accent-foreground",
                )}
              >
                <WaveformIcon className="size-7" />
              </div>
              <p className="text-xl font-semibold text-foreground">
                {isStreaming ? (speechActive ? "Voice Live" : "Listening...") : "Voice Preview"}
              </p>
              <p className="text-xs font-medium text-muted-foreground">
                {monitorMuted
                  ? "Headphone preview is off to prevent echo."
                  : "Headphone preview is on — wear headphones to avoid echo."}
              </p>
            </div>

            <div className="grid w-full max-w-md grid-cols-2 gap-4">
              <div className="flex flex-col gap-2 rounded-md border border-border bg-surface p-4">
                <div className="flex items-center justify-between text-xs font-medium text-muted-foreground">
                  <span>Your Mic</span>
                  <span className="text-foreground tabular-nums">
                    {Math.round(inputLevel * 100)}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-tertiary">
                  <div
                    className="h-full rounded-full bg-primary transition-all duration-75"
                    style={{ width: `${Math.round(inputLevel * 100)}%` }}
                  />
                </div>
              </div>

              <div className="flex flex-col gap-2 rounded-md border border-border bg-surface p-4">
                <div className="flex items-center justify-between text-xs font-medium text-muted-foreground">
                  <span>Transformed Voice</span>
                  <span className="text-foreground tabular-nums">
                    {Math.round(outputLevel * 100)}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-tertiary">
                  <div
                    className="h-full rounded-full bg-secondary transition-all duration-75"
                    style={{ width: `${Math.round(outputLevel * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Friendly Framing Coaching Pill */}
        {coaching && !isCleanView ? (
          <div className="pointer-events-none absolute bottom-4 left-1/2 z-20 -translate-x-1/2">
            <div className="flex flex-col items-center gap-0.5 rounded-md border border-border bg-background/95 px-4 py-2.5 text-center shadow-xs backdrop-blur-md">
              <span className="text-sm font-semibold text-foreground">{coaching.title}</span>
              {coaching.subtitle ? (
                <span className="text-xs font-medium text-muted-foreground">
                  {coaching.subtitle}
                </span>
              ) : null}
            </div>
          </div>
        ) : null}

        {/* Calm Studio Loading Overlay */}
        {isProvisioningOrWarming && activeSession && !isCleanView ? (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 bg-background/95 px-6 text-center backdrop-blur-md">
            <Spinner className="size-7 text-primary" />
            <h2 className="text-xl font-semibold text-foreground">{sessionReadyMessage.title}</h2>
            <p className="max-w-sm text-sm font-medium text-muted-foreground">
              {sessionReadyMessage.subtitle}
            </p>
          </div>
        ) : null}
      </div>

      {/* Bottom Media Control Bar */}
      <div className="flex flex-col gap-3 rounded-md border border-border bg-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <TooltipProvider>
            <div
              role="group"
              aria-label="Studio controls"
              className="flex flex-wrap items-center gap-2"
            >
              {hasVideo ? (
                <MediaDeviceSplitButton
                  variant={camPaused ? "destructive" : "outline"}
                  icon={camPaused ? <VideoCameraSlashIcon /> : <VideoCameraIcon />}
                  label={camPaused ? "Camera Paused" : "Camera On"}
                  onToggle={onToggleCamPaused}
                  menuLabel="Camera"
                  emptyLabel="No cameras found"
                  devices={cameras}
                  selectedDeviceId={selectedCameraId}
                  onSelectDevice={onSelectCamera}
                />
              ) : null}

              {hasVoice ? (
                <>
                  <MediaDeviceSplitButton
                    variant={micMuted ? "destructive" : "outline"}
                    icon={micMuted ? <MicrophoneSlashIcon /> : <MicrophoneIcon />}
                    label={micMuted ? "Mic Muted" : "Mic On"}
                    onToggle={onToggleMicMuted}
                    menuLabel="Microphone"
                    emptyLabel="No microphones found"
                    devices={microphones}
                    selectedDeviceId={selectedMicId}
                    onSelectDevice={onSelectMic}
                  />

                  <MediaDeviceSplitButton
                    variant={monitorMuted ? "outline" : "secondary"}
                    icon={monitorMuted ? <SpeakerSlashIcon /> : <SpeakerHighIcon />}
                    label={monitorMuted ? "Hear Myself" : "Hear Myself: On"}
                    tooltip={
                      monitorMuted
                        ? "Hear your transformed voice (use headphones to avoid echo)"
                        : "Click to mute self-monitoring"
                    }
                    onToggle={onToggleMonitorMuted}
                    menuLabel="Speaker"
                    emptyLabel="No speakers found"
                    devices={speakers}
                    selectedDeviceId={selectedSpeakerId}
                    onSelectDevice={onSelectSpeaker}
                  />
                </>
              ) : null}

              {hasVideo && isStreaming ? (
                <Tooltip>
                  <TooltipTrigger
                    render={
                      <Button
                        type="button"
                        variant="outline"
                        size="icon-sm"
                        aria-label="Take Photo"
                        onClick={onCaptureOutputSnapshot}
                      >
                        <CameraIcon />
                      </Button>
                    }
                  />
                  <TooltipContent>Take Photo</TooltipContent>
                </Tooltip>
              ) : null}

              {isStreaming ? (
                <Tooltip>
                  <TooltipTrigger
                    render={
                      <Button
                        type="button"
                        variant={isRecordingOutput ? "destructive" : "outline"}
                        size="icon-sm"
                        aria-label={
                          isRecordingOutput
                            ? `Stop Recording (${formatTimer(recordingDurationS)})`
                            : "Record Clip"
                        }
                        onClick={onToggleRecordOutput}
                      >
                        <RecordIcon className={cn(isRecordingOutput && "animate-pulse")} />
                      </Button>
                    }
                  />
                  <TooltipContent>
                    {isRecordingOutput
                      ? `Stop Rec ${formatTimer(recordingDurationS)}`
                      : "Record Clip"}
                  </TooltipContent>
                </Tooltip>
              ) : null}
            </div>
          </TooltipProvider>

          {!isSessionLive ? (
            <Button
              type="button"
              size="lg"
              disabled={isStarting || !canGoLive}
              onClick={onStartSession}
            >
              {isStarting ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <PlayIcon data-icon="inline-start" />
              )}
              {isStarting ? "Starting..." : "Go Live"}
            </Button>
          ) : (
            <Button
              type="button"
              variant="destructive"
              size="lg"
              disabled={isStopping}
              onClick={onStopSession}
            >
              {isStopping ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <StopIcon data-icon="inline-start" />
              )}
              {isStopping ? "Ending..." : "End Session"}
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

function MediaDeviceSplitButton({
  variant,
  icon,
  label,
  tooltip,
  onToggle,
  menuLabel,
  emptyLabel,
  devices,
  selectedDeviceId,
  onSelectDevice,
}: {
  variant: "outline" | "secondary" | "destructive";
  icon: ReactNode;
  label: string;
  tooltip?: string;
  onToggle: () => void;
  menuLabel: string;
  emptyLabel: string;
  devices: MediaDeviceOption[];
  selectedDeviceId: string;
  onSelectDevice: (deviceId: string) => void;
}) {
  return (
    <div className="inline-flex items-center">
      <Tooltip>
        <TooltipTrigger
          render={
            <Button
              type="button"
              variant={variant}
              size="icon-sm"
              aria-label={label}
              onClick={onToggle}
              className="rounded-r-none"
            >
              {icon}
            </Button>
          }
        />
        <TooltipContent>{tooltip ?? label}</TooltipContent>
      </Tooltip>

      <DropdownMenu>
        <DropdownMenuTrigger
          aria-label={`Select ${menuLabel.toLowerCase()}`}
          className={cn(
            buttonVariants({ variant, size: "sm" }),
            "rounded-l-none px-1.5",
            variant === "destructive" ? "border-l border-destructive-foreground/20" : "-ml-px",
          )}
        >
          <CaretDownIcon className="size-3.5" aria-hidden="true" />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" side="top">
          <DropdownMenuGroup>
            <DropdownMenuLabel>{menuLabel}</DropdownMenuLabel>
            {devices.length === 0 ? (
              <DropdownMenuItem disabled>{emptyLabel}</DropdownMenuItem>
            ) : (
              <DropdownMenuRadioGroup
                value={selectedDeviceId}
                onValueChange={(value) => onSelectDevice(String(value))}
              >
                {devices.map((device) => (
                  <DropdownMenuRadioItem key={device.deviceId} value={device.deviceId}>
                    {device.label}
                  </DropdownMenuRadioItem>
                ))}
              </DropdownMenuRadioGroup>
            )}
          </DropdownMenuGroup>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
