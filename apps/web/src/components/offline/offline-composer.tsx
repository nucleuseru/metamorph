"use client";

import {
  FilmStripIcon,
  PencilSimpleIcon,
  PlusIcon,
  SparkleIcon,
  UploadSimpleIcon,
  VideoCameraIcon,
  WarningCircleIcon,
  WaveformIcon,
  XIcon,
} from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";

import { CharacterDialog } from "@/components/characters/character-dialog";
import {
  OFFLINE_MODE_OPTIONS,
  formatByteSize,
  formatDurationSeconds,
} from "@/components/offline/offline-status";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import { useCreateOfflineJob, useEnqueueOfflineJob, usePersonas } from "@/hooks/use-api";
import { uploadFileToSignedUrl, type OfflineJobMode, type Persona } from "@/lib/api-client";
import { formatFriendlyError } from "@/lib/creator-copy";
import { cn } from "@/lib/utils";

interface LocalVideoMeta {
  readonly width: number;
  readonly height: number;
  readonly durationS: number;
}

interface OfflineComposerProps {
  readonly initialCharacterId?: string | null;
}

export function OfflineComposer({ initialCharacterId }: OfflineComposerProps) {
  const { data: characters = [], isLoading: loadingCharacters } = usePersonas();
  const createJobMutation = useCreateOfflineJob();
  const enqueueJobMutation = useEnqueueOfflineJob();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState<LocalVideoMeta | null>(null);
  const [mode, setMode] = useState<OfflineJobMode>("video_and_voice");
  const [selectedCharacterId, setSelectedCharacterId] = useState<string | null>(
    initialCharacterId ?? null,
  );
  const [prompt, setPrompt] = useState("");
  const [promptDirty, setPromptDirty] = useState(false);

  const [dialogOpen, setDialogOpen] = useState(false);
  const [editingCharacter, setEditingCharacter] = useState<Persona | null>(null);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);

  // Sync deep-linked characterId once personas load
  useEffect(() => {
    if (!initialCharacterId || characters.length === 0) return;
    const match = characters.find((c) => c.id === initialCharacterId);
    if (match) {
      setSelectedCharacterId(match.id);
      if (!promptDirty && match.prompt) {
        setPrompt(match.prompt);
      }
    }
  }, [initialCharacterId, characters, promptDirty]);

  // Default to first character if none selected yet
  useEffect(() => {
    if (selectedCharacterId !== null || characters.length === 0) return;
    const first = characters[0];
    if (first) {
      setSelectedCharacterId(first.id);
      if (!promptDirty && first.prompt) {
        setPrompt(first.prompt);
      }
    }
  }, [characters, selectedCharacterId, promptDirty]);

  useEffect(() => {
    return () => {
      if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);
    };
  }, [videoPreviewUrl]);

  const selectedCharacter = useMemo(
    () => characters.find((c) => c.id === selectedCharacterId) ?? null,
    [characters, selectedCharacterId],
  );

  const needsVideo = mode === "video_and_voice" || mode === "video_only";
  const needsVoice = mode === "video_and_voice" || mode === "voice_only";

  const missingVoiceForMode = needsVoice && !selectedCharacter?.refAudioAssetId;
  const missingVisualForMode =
    needsVideo && !selectedCharacter?.refImageAssetId && prompt.trim().length === 0;

  const canSubmit =
    Boolean(videoFile) && !missingVoiceForMode && !missingVisualForMode && !isSubmitting;

  function handleSelectVideo(file: File | null) {
    setSubmitError(null);
    if (videoPreviewUrl) {
      URL.revokeObjectURL(videoPreviewUrl);
    }
    if (!file) {
      setVideoFile(null);
      setVideoPreviewUrl(null);
      setVideoMeta(null);
      return;
    }
    if (!file.type.startsWith("video/")) {
      setSubmitError("Please choose a valid video file (MP4, MOV, WebM, etc.).");
      return;
    }
    setVideoFile(file);
    setVideoMeta(null);
    setVideoPreviewUrl(URL.createObjectURL(file));
  }

  function handleSelectCharacter(character: Persona | null) {
    setSelectedCharacterId(character?.id ?? null);
    setPromptDirty(false);
    setPrompt(character?.prompt ?? "");
    setSubmitError(null);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!videoFile || !canSubmit) return;

    setSubmitError(null);
    setIsSubmitting(true);
    setUploadPct(0);

    try {
      const created = await createJobMutation.mutateAsync({
        mode,
        personaId: selectedCharacter?.id ?? null,
        prompt: needsVideo && prompt.trim() ? prompt.trim() : null,
        sourceFilename: videoFile.name || "upload.mp4",
        sourceMimeType: videoFile.type || "video/mp4",
        sourceByteSize: videoFile.size,
      });

      await uploadFileToSignedUrl(created.uploadUrl, videoFile, created.uploadHeaders, (pct) =>
        setUploadPct(pct),
      );

      await enqueueJobMutation.mutateAsync(created.job.id);

      // Reset selected file so user can immediately queue another edit
      handleSelectVideo(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err) {
      setSubmitError(formatFriendlyError(err, "Could not submit your video edit job."));
    } finally {
      setIsSubmitting(false);
      setUploadPct(null);
    }
  }

  const detectedOrientation =
    videoMeta && videoMeta.height > videoMeta.width
      ? "Portrait · 720×1248 · 24 FPS"
      : videoMeta
        ? "Landscape · 1248×720 · 24 FPS"
        : "Auto 720p · 24 FPS";

  return (
    <>
      <Card size="sm" className="h-fit">
        <CardHeader className="gap-1.5">
          <div className="flex items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2">
              <FilmStripIcon className="size-4 text-primary" />
              New Offline Edit
            </CardTitle>
            <Badge variant="accent">Colab T4 Queue</Badge>
          </div>
          <CardDescription>
            Upload any video to swap characters, clone voice, or both at native 720p · 24 FPS.
          </CardDescription>
        </CardHeader>

        <CardContent>
          <form onSubmit={handleSubmit} className="flex flex-col gap-5">
            {/* 1. Source Video Picker */}
            <div className="flex flex-col gap-2">
              <Label htmlFor="offline-video-input">Source video</Label>
              <input
                ref={fileInputRef}
                id="offline-video-input"
                type="file"
                accept="video/*"
                className="sr-only"
                onChange={(e) => handleSelectVideo(e.target.files?.[0] ?? null)}
              />

              {videoFile && videoPreviewUrl ? (
                <div className="flex flex-col gap-2.5 rounded-md border border-border bg-surface p-3">
                  <div className="relative overflow-hidden rounded-md border border-border bg-background">
                    <video
                      src={videoPreviewUrl}
                      controls
                      playsInline
                      muted
                      onLoadedMetadata={(e) => {
                        const v = e.currentTarget;
                        if (v.videoWidth > 0 && v.videoHeight > 0) {
                          setVideoMeta({
                            width: v.videoWidth,
                            height: v.videoHeight,
                            durationS: Number.isFinite(v.duration) ? v.duration : 0,
                          });
                        }
                      }}
                      className="max-h-64 w-full object-contain"
                    />
                    <Button
                      type="button"
                      variant="secondary"
                      size="icon-xs"
                      aria-label="Remove selected video"
                      className="absolute top-2 right-2"
                      onClick={() => {
                        handleSelectVideo(null);
                        if (fileInputRef.current) fileInputRef.current.value = "";
                      }}
                    >
                      <XIcon />
                    </Button>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="min-w-0 truncate font-medium text-foreground">
                      {videoFile.name}
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-muted-foreground">
                      <span>{formatByteSize(videoFile.size)}</span>
                      {videoMeta?.durationS ? (
                        <>
                          <span>·</span>
                          <span>{formatDurationSeconds(videoMeta.durationS)}</span>
                        </>
                      ) : null}
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-accent-foreground">
                      {detectedOrientation}
                    </span>
                    <Button
                      type="button"
                      variant="ghost"
                      size="xs"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      Replace video
                    </Button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="flex min-h-32 w-full flex-col items-center justify-center gap-2 rounded-md border border-dashed border-border bg-background px-4 py-6 text-center transition-colors hover:border-primary/70 hover:bg-surface focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                >
                  <UploadSimpleIcon className="size-6 text-accent-foreground" />
                  <span className="text-sm font-medium text-foreground">Tap to choose a video</span>
                  <span className="text-xs text-muted-foreground">
                    MP4, MOV, or WebM · Portrait or landscape auto-detected
                  </span>
                </button>
              )}
            </div>

            {/* 2. Mode Selector */}
            <div className="flex flex-col gap-2">
              <Label>Edit mode</Label>
              <div className="grid grid-cols-3 gap-1.5 rounded-md border border-border bg-background p-1">
                {OFFLINE_MODE_OPTIONS.map((opt) => {
                  const active = mode === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => {
                        setMode(opt.value);
                        setSubmitError(null);
                      }}
                      className={cn(
                        "flex min-h-9 items-center justify-center rounded-sm px-2 py-1.5 text-xs font-semibold transition-colors",
                        active
                          ? "bg-primary text-primary-foreground"
                          : "text-muted-foreground hover:bg-surface hover:text-foreground",
                      )}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              <p className="text-xs text-muted-foreground">
                {OFFLINE_MODE_OPTIONS.find((o) => o.value === mode)?.description}
              </p>
            </div>

            {/* 3. Character Selector + Inline Add/Edit */}
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <Label>Character</Label>
                <div className="flex items-center gap-1.5">
                  {selectedCharacter ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="xs"
                      onClick={() => {
                        setEditingCharacter(selectedCharacter);
                        setDialogOpen(true);
                      }}
                    >
                      <PencilSimpleIcon data-icon="inline-start" />
                      Edit
                    </Button>
                  ) : null}
                  <Button
                    type="button"
                    variant="outline"
                    size="xs"
                    onClick={() => {
                      setEditingCharacter(null);
                      setDialogOpen(true);
                    }}
                  >
                    <PlusIcon data-icon="inline-start" />
                    New
                  </Button>
                </div>
              </div>

              {loadingCharacters ? (
                <div className="flex items-center gap-2 rounded-md border border-border bg-surface p-3 text-xs text-muted-foreground">
                  <Spinner className="size-4" />
                  Loading characters…
                </div>
              ) : characters.length === 0 ? (
                <div className="flex flex-col gap-2.5 rounded-md border border-border bg-surface p-3.5 text-xs text-muted-foreground">
                  <p>No characters yet. Create one with a photo and/or voice clip to swap into.</p>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      setEditingCharacter(null);
                      setDialogOpen(true);
                    }}
                  >
                    <PlusIcon data-icon="inline-start" />
                    Create character
                  </Button>
                </div>
              ) : (
                <div className="grid max-h-56 grid-cols-1 gap-2 overflow-y-auto pr-0.5 sm:grid-cols-2 lg:grid-cols-1">
                  {mode === "video_only" ? (
                    <button
                      type="button"
                      onClick={() => handleSelectCharacter(null)}
                      className={cn(
                        "flex items-center justify-between gap-2 rounded-md border px-3 py-2.5 text-left transition-colors",
                        selectedCharacterId === null
                          ? "border-primary bg-accent-soft/50 text-foreground"
                          : "border-border bg-background text-muted-foreground hover:bg-surface hover:text-foreground",
                      )}
                    >
                      <div className="flex min-w-0 items-center gap-2.5">
                        <div className="flex size-9 shrink-0 items-center justify-center rounded-md border border-border bg-surface">
                          <SparkleIcon className="size-4 text-accent-foreground" />
                        </div>
                        <div className="min-w-0">
                          <div className="truncate text-xs font-semibold text-foreground">
                            Prompt only (no photo)
                          </div>
                          <div className="truncate text-[11px] text-muted-foreground">
                            Edit video using text prompt alone
                          </div>
                        </div>
                      </div>
                    </button>
                  ) : null}

                  {characters.map((character) => {
                    const isSelected = character.id === selectedCharacterId;
                    return (
                      <button
                        key={character.id}
                        type="button"
                        onClick={() => handleSelectCharacter(character)}
                        className={cn(
                          "flex items-center justify-between gap-2.5 rounded-md border p-2 text-left transition-colors",
                          isSelected
                            ? "border-primary bg-accent-soft/50"
                            : "border-border bg-background hover:bg-surface",
                        )}
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          {character.refImageUrl ? (
                            <img
                              src={character.refImageUrl}
                              alt={character.name}
                              className="size-10 shrink-0 rounded-md border border-border object-cover"
                            />
                          ) : (
                            <div className="flex size-10 shrink-0 items-center justify-center rounded-md border border-border bg-surface text-accent-foreground">
                              <WaveformIcon className="size-4" />
                            </div>
                          )}
                          <div className="min-w-0">
                            <div className="truncate text-xs font-semibold text-foreground">
                              {character.name}
                            </div>
                            <div className="mt-0.5 flex items-center gap-2 text-[11px] text-muted-foreground">
                              {character.refImageAssetId ? (
                                <span className="inline-flex items-center gap-1">
                                  <VideoCameraIcon className="size-3" />
                                  Photo
                                </span>
                              ) : null}
                              {character.refAudioAssetId ? (
                                <span className="inline-flex items-center gap-1">
                                  <WaveformIcon className="size-3" />
                                  Voice
                                </span>
                              ) : null}
                            </div>
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* 4. Prompt (for Video modes) */}
            {needsVideo ? (
              <div className="flex flex-col gap-2">
                <Label htmlFor="offline-prompt">Edit instructions</Label>
                <textarea
                  id="offline-prompt"
                  rows={3}
                  value={prompt}
                  onChange={(e) => {
                    setPrompt(e.target.value);
                    setPromptDirty(true);
                  }}
                  placeholder="Describe the swap or edit (e.g. Replace the person with the reference character, matching expressions and lighting)."
                  className="w-full rounded-md border border-border bg-background px-3 py-2.5 text-sm text-foreground placeholder:text-muted-foreground focus-visible:border-primary focus-visible:outline-none"
                />
              </div>
            ) : null}

            {/* Validation Callouts */}
            {missingVoiceForMode ? (
              <Alert variant="destructive">
                <WarningCircleIcon />
                <AlertDescription className="flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Selected character needs a reference voice clip for{" "}
                    {mode === "voice_only" ? "Voice only" : "Video + Voice"}.
                  </span>
                  {selectedCharacter ? (
                    <Button
                      type="button"
                      variant="outline"
                      size="xs"
                      onClick={() => {
                        setEditingCharacter(selectedCharacter);
                        setDialogOpen(true);
                      }}
                    >
                      Attach voice
                    </Button>
                  ) : null}
                </AlertDescription>
              </Alert>
            ) : null}

            {missingVisualForMode ? (
              <Alert>
                <AlertDescription>
                  Select a character with a reference photo or enter edit instructions above.
                </AlertDescription>
              </Alert>
            ) : null}

            {submitError ? (
              <Alert variant="destructive">
                <WarningCircleIcon />
                <AlertDescription>{submitError}</AlertDescription>
              </Alert>
            ) : null}

            {/* Upload Progress Bar */}
            {isSubmitting && uploadPct !== null ? (
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-muted-foreground">Uploading video to storage…</span>
                  <span className="font-mono text-foreground">{uploadPct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary/20">
                  <div
                    className="h-full rounded-full bg-primary transition-[width] duration-200"
                    style={{ width: `${uploadPct}%` }}
                  />
                </div>
              </div>
            ) : null}

            <Button type="submit" disabled={!canSubmit} className="w-full">
              {isSubmitting ? (
                <>
                  <Spinner data-icon="inline-start" />
                  {uploadPct !== null && uploadPct < 100
                    ? `Uploading (${uploadPct}%)…`
                    : "Queueing job…"}
                </>
              ) : (
                <>
                  <SparkleIcon data-icon="inline-start" />
                  Start Offline Edit
                </>
              )}
            </Button>
          </form>
        </CardContent>
      </Card>

      <CharacterDialog
        open={dialogOpen}
        onOpenChange={setDialogOpen}
        editingCharacter={editingCharacter}
      />
    </>
  );
}
