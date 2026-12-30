"use client";

import type { Modality } from "@metamorph/shared";
import { ImageIcon, UploadSimpleIcon, WaveformIcon, XIcon } from "@phosphor-icons/react";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { useCreatePersona, useUpdatePersona, useUploadAsset } from "@/hooks/use-api";
import type { CreatePersonaInput, Persona } from "@/lib/api-client";
import { formatFriendlyError } from "@/lib/creator-copy";

const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const MAX_AUDIO_BYTES = 25 * 1024 * 1024;
const ALLOWED_AUDIO_TYPES = new Set([
  "audio/wav",
  "audio/x-wav",
  "audio/mpeg",
  "audio/mp3",
  "audio/flac",
  "audio/ogg",
  "audio/mp4",
  "audio/x-m4a",
  "audio/webm",
]);

interface CharacterDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  editingCharacter: Persona | null;
  initialDraft?: Partial<CreatePersonaInput> | null;
  onSaved?: (character: Persona) => void;
}

export function CharacterDialog({
  open,
  onOpenChange,
  editingCharacter,
  initialDraft,
  onSaved,
}: CharacterDialogProps) {
  const photoInputId = useId();
  const audioInputId = useId();
  const promptInputId = useId();
  const promptDescId = useId();
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement | null>(null);

  const uploadMutation = useUploadAsset();
  const createMutation = useCreatePersona();
  const updateMutation = useUpdatePersona();

  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [refImageAssetId, setRefImageAssetId] = useState("");
  const [refAudioAssetId, setRefAudioAssetId] = useState("");
  const [photoLabel, setPhotoLabel] = useState<string | null>(null);
  const [photoPreviewUrl, setPhotoPreviewUrl] = useState<string | null>(null);
  const [audioLabel, setAudioLabel] = useState<string | null>(null);
  const [uploadingKind, setUploadingKind] = useState<"photo" | "audio" | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setUploadingKind(null);

    const source = editingCharacter ?? initialDraft ?? null;
    const nextImageId = source?.refImageAssetId ?? "";
    const nextAudioId = source?.refAudioAssetId ?? "";

    setName(source?.name ?? "");
    setPrompt(source?.prompt ?? "");
    setRefImageAssetId(nextImageId);
    setRefAudioAssetId(nextAudioId);
    setPhotoLabel(nextImageId ? "Photo attached" : null);
    setPhotoPreviewUrl(editingCharacter?.refImageUrl ?? null);
    setAudioLabel(nextAudioId ? "Audio attached" : null);
  }, [open, editingCharacter, initialDraft]);

  const isSaving = createMutation.isPending || updateMutation.isPending;
  const isBusy = uploadMutation.isPending || isSaving;

  async function handleUploadPhoto(file: File) {
    setError(null);
    if (file.type && !ALLOWED_IMAGE_TYPES.has(file.type)) {
      setError("Please choose a JPG, PNG, or WebP photo.");
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      setError("That photo is too large. Please choose one under 15 MB.");
      return;
    }
    setUploadingKind("photo");
    try {
      const asset = await uploadMutation.mutateAsync({
        kind: "ref_image",
        name: file.name,
        file,
      });
      setRefImageAssetId(asset.id);
      setPhotoLabel(file.name);
      setPhotoPreviewUrl(asset.downloadUrl);
    } catch (err) {
      setError(formatFriendlyError(err, "Could not upload that photo. Please try again."));
    } finally {
      setUploadingKind(null);
    }
  }

  async function handleUploadAudio(file: File) {
    setError(null);
    if (file.type && !ALLOWED_AUDIO_TYPES.has(file.type)) {
      setError("Please choose a WAV, MP3, FLAC, OGG, or M4A audio file.");
      return;
    }
    if (file.size > MAX_AUDIO_BYTES) {
      setError("That audio clip is too large. Please choose one under 25 MB.");
      return;
    }
    setUploadingKind("audio");
    try {
      const asset = await uploadMutation.mutateAsync({
        kind: "ref_audio",
        name: file.name,
        file,
      });
      setRefAudioAssetId(asset.id);
      setAudioLabel(file.name);
    } catch (err) {
      setError(formatFriendlyError(err, "Could not upload that audio clip. Please try again."));
    } finally {
      setUploadingKind(null);
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);

    const trimmedName = name.trim();
    if (!trimmedName) {
      setError("Give your character a name first.");
      return;
    }

    const modalities: Modality[] = [];
    if (refAudioAssetId) modalities.push("voice");
    if (refImageAssetId) modalities.push("video");
    if (modalities.length === 0) modalities.push("voice", "video");

    const trimmedPrompt = prompt.trim();
    const payload: CreatePersonaInput = {
      name: trimmedName,
      description: editingCharacter?.description ?? null,
      modalities,
      prompt: trimmedPrompt || null,
      refImageAssetId: refImageAssetId || null,
      refAudioAssetId: refAudioAssetId || null,
      videoConfig: null,
      audioConfig: null,
    };

    try {
      const saved = editingCharacter
        ? await updateMutation.mutateAsync({ id: editingCharacter.id, body: payload })
        : await createMutation.mutateAsync(payload);
      onSaved?.(saved);
      onOpenChange(false);
    } catch (err) {
      setError(formatFriendlyError(err, "Could not save this character. Please try again."));
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md p-5">
        <DialogHeader>
          <DialogTitle>{editingCharacter ? "Edit Character" : "Create Character"}</DialogTitle>
          <DialogDescription>Add a name and optional photo or voice clip.</DialogDescription>
        </DialogHeader>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 flex flex-col gap-4">
          <Field>
            <FieldLabel htmlFor="character-name">Name</FieldLabel>
            <Input
              id="character-name"
              required
              placeholder="e.g. Cyberpunk Host"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </Field>

          <Field>
            <FieldLabel htmlFor={promptInputId}>Appearance description (optional)</FieldLabel>
            <textarea
              id={promptInputId}
              rows={3}
              maxLength={1000}
              disabled={isBusy}
              aria-describedby={promptDescId}
              placeholder="e.g. shoulder-length curly dark brown hair, light stubble, tailored navy blazer over cream collared shirt and matching navy trousers"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full min-w-0 resize-none rounded-md border border-border bg-background px-3 py-2.5 text-sm font-medium text-foreground transition-colors outline-none placeholder:font-normal placeholder:text-muted-foreground focus-visible:border-primary focus-visible:ring-2 focus-visible:ring-primary/20 disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-50"
            />
            <FieldDescription id={promptDescId}>
              Describe hair, facial features, and full outfit for sharper character fidelity.
            </FieldDescription>
          </Field>

          <div className="grid gap-3 sm:grid-cols-2">
            {/* Optional Photo Upload */}
            <div className="flex flex-col gap-1.5">
              <FieldLabel htmlFor={photoInputId}>Photo (optional)</FieldLabel>
              <input
                ref={photoInputRef}
                id={photoInputId}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.currentTarget.value = "";
                  if (file) void handleUploadPhoto(file);
                }}
              />
              {refImageAssetId ? (
                <div className="flex h-11 items-center gap-2 rounded-md border border-border bg-surface px-2.5">
                  {photoPreviewUrl ? (
                    <img
                      src={photoPreviewUrl}
                      alt={photoLabel ?? "Uploaded photo"}
                      className="size-7 shrink-0 rounded-sm border border-border object-cover"
                    />
                  ) : (
                    <ImageIcon className="size-4 shrink-0 text-accent-foreground" />
                  )}
                  <span className="min-w-0 flex-1 truncate text-xs font-medium text-foreground">
                    {photoLabel ?? "Photo attached"}
                  </span>
                  <button
                    type="button"
                    aria-label="Remove photo"
                    disabled={isBusy}
                    onClick={() => {
                      setRefImageAssetId("");
                      setPhotoLabel(null);
                      setPhotoPreviewUrl(null);
                    }}
                    className="inline-flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-tertiary hover:text-foreground disabled:opacity-50"
                  >
                    <XIcon className="size-3.5" />
                  </button>
                </div>
              ) : (
                <Button
                  type="button"
                  variant="outline"
                  disabled={isBusy}
                  onClick={() => photoInputRef.current?.click()}
                  className="w-full justify-start rounded-md"
                >
                  {uploadingKind === "photo" ? (
                    <Spinner data-icon="inline-start" />
                  ) : (
                    <UploadSimpleIcon data-icon="inline-start" />
                  )}
                  {uploadingKind === "photo" ? "Uploading..." : "Upload photo"}
                </Button>
              )}
            </div>

            {/* Optional Audio Upload */}
            <div className="flex flex-col gap-1.5">
              <FieldLabel htmlFor={audioInputId}>Audio (optional)</FieldLabel>
              <input
                ref={audioInputRef}
                id={audioInputId}
                type="file"
                accept="audio/wav,audio/mpeg,audio/mp3,audio/flac,audio/ogg,audio/mp4,audio/x-m4a,audio/webm"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.currentTarget.value = "";
                  if (file) void handleUploadAudio(file);
                }}
              />
              {refAudioAssetId ? (
                <div className="flex h-11 items-center gap-2 rounded-md border border-border bg-surface px-2.5">
                  <WaveformIcon className="size-4 shrink-0 text-accent-foreground" />
                  <span className="min-w-0 flex-1 truncate text-xs font-medium text-foreground">
                    {audioLabel ?? "Audio attached"}
                  </span>
                  <button
                    type="button"
                    aria-label="Remove audio"
                    disabled={isBusy}
                    onClick={() => {
                      setRefAudioAssetId("");
                      setAudioLabel(null);
                    }}
                    className="inline-flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-tertiary hover:text-foreground disabled:opacity-50"
                  >
                    <XIcon className="size-3.5" />
                  </button>
                </div>
              ) : (
                <Button
                  type="button"
                  variant="outline"
                  disabled={isBusy}
                  onClick={() => audioInputRef.current?.click()}
                  className="w-full justify-start rounded-md"
                >
                  {uploadingKind === "audio" ? (
                    <Spinner data-icon="inline-start" />
                  ) : (
                    <UploadSimpleIcon data-icon="inline-start" />
                  )}
                  {uploadingKind === "audio" ? "Uploading..." : "Upload audio"}
                </Button>
              )}
            </div>
          </div>

          {error ? (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}

          <DialogFooter className="mt-2">
            <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={isBusy || !name.trim()}>
              {isSaving ? <Spinner data-icon="inline-start" /> : null}
              {editingCharacter ? "Save changes" : "Create character"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
