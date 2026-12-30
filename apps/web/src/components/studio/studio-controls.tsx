"use client";

import type { VideoOrientation } from "@metamorph/shared";
import { PlusIcon, WarningCircleIcon, WaveformIcon } from "@phosphor-icons/react";
import Link from "next/link";
import { useId } from "react";

import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import type { Persona } from "@/lib/api-client";
import {
  STUDIO_MODES,
  STYLE_SUGGESTIONS,
  characterSupportsMode,
  findMatchingPreset,
  formatModeLabel,
  isCharacterCompatibleWithMode,
  type StudioMode,
} from "@/lib/creator-copy";
import { cn } from "@/lib/utils";

export interface StudioConfigState {
  mode: StudioMode;
  orientation: VideoOrientation;
  personaId: string;
  prompt: string;
  refImageAssetId: string;
  refAudioAssetId: string;
}

interface StudioControlsProps {
  config: StudioConfigState;
  isSessionActive: boolean;
  isApplyingConfig: boolean;
  personas: Persona[];
  audioProcessing: boolean;
  onChange: (patch: Partial<StudioConfigState>) => void;
  onSelectCharacter: (characterId: string) => void;
  onPickStyleSuggestion: (value: string) => void;
  onToggleAudioProcessing: (enabled: boolean) => void;
}

export function StudioControls({
  config,
  isSessionActive,
  isApplyingConfig,
  personas,
  audioProcessing,
  onChange,
  onSelectCharacter,
  onPickStyleSuggestion,
  onToggleAudioProcessing,
}: StudioControlsProps) {
  const modeLabelId = useId();
  const orientationLabelId = useId();
  const audioProcessingId = useId();
  const audioProcessingDescId = useId();
  const hasVideo = config.mode === "video" || config.mode === "both";
  const hasVoice = config.mode === "voice" || config.mode === "both";
  const visibleCharacters = personas.filter((character) =>
    characterSupportsMode(character, config.mode),
  );
  const selectedCharacter = visibleCharacters.find((p) => p.id === config.personaId) ?? null;

  return (
    <Card size="sm" className="h-fit">
      <CardHeader>
        <CardTitle className="text-lg font-semibold">Your Setup</CardTitle>
      </CardHeader>

      <CardContent className="flex flex-col gap-5">
        {/* Mode Picker */}
        <div className="flex flex-col gap-2">
          <span id={modeLabelId} className="text-sm leading-5 font-semibold text-foreground">
            What to transform
          </span>
          <div
            role="radiogroup"
            aria-labelledby={modeLabelId}
            className="grid grid-cols-3 gap-1 rounded-full border border-border bg-surface p-1"
          >
            {STUDIO_MODES.map((opt) => {
              const selected = config.mode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  disabled={isSessionActive}
                  onClick={() => {
                    const keepCharacter = Boolean(
                      selectedCharacter && characterSupportsMode(selectedCharacter, opt.value),
                    );
                    onChange({
                      mode: opt.value,
                      ...(keepCharacter ? {} : { personaId: "" }),
                    });
                  }}
                  className={cn(
                    "h-8 rounded-full px-2 text-xs font-semibold transition-colors disabled:opacity-50",
                    selected
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          {isSessionActive ? (
            <p className="text-xs text-muted-foreground">End session to change mode.</p>
          ) : null}
        </div>

        {/* Orientation Picker */}
        {hasVideo ? (
          <div className="flex flex-col gap-2">
            <span
              id={orientationLabelId}
              className="text-sm leading-5 font-semibold text-foreground"
            >
              Aspect ratio
            </span>
            <div
              role="radiogroup"
              aria-labelledby={orientationLabelId}
              className="grid grid-cols-2 gap-1 rounded-full border border-border bg-surface p-1"
            >
              {(
                [
                  { value: "landscape", label: "Landscape 16:9" },
                  { value: "portrait", label: "Portrait 9:16" },
                ] as const
              ).map((opt) => {
                const selected = config.orientation === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    disabled={isSessionActive}
                    onClick={() => onChange({ orientation: opt.value })}
                    className={cn(
                      "h-8 rounded-full px-2 text-xs font-semibold transition-colors disabled:opacity-50",
                      selected
                        ? "bg-primary text-primary-foreground"
                        : "text-muted-foreground hover:text-foreground",
                    )}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
            {isSessionActive ? (
              <p className="text-xs text-muted-foreground">End session to change orientation.</p>
            ) : null}
          </div>
        ) : null}

        {/* Characters Quick-Switcher */}
        <div className="flex flex-col gap-2">
          <span className="text-sm leading-5 font-semibold text-foreground">Characters</span>
          {visibleCharacters.length > 0 ? (
            <div className="grid max-h-44 grid-cols-2 gap-2 overflow-y-auto pr-0.5">
              {visibleCharacters.map((character) => {
                const isSelected = character.id === config.personaId;
                const isCompatible =
                  !isSessionActive || isCharacterCompatibleWithMode(character, config.mode);
                return (
                  <button
                    key={character.id}
                    type="button"
                    aria-pressed={isSelected}
                    disabled={!isCompatible || isApplyingConfig}
                    onClick={() => onSelectCharacter(character.id)}
                    className={cn(
                      "flex items-center gap-2 rounded-md border p-2 text-left transition-colors focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-45",
                      isSelected
                        ? "border-primary bg-accent-soft/60"
                        : "border-border bg-background hover:bg-surface",
                    )}
                  >
                    {character.refImageUrl ? (
                      <img
                        src={character.refImageUrl}
                        alt={character.name}
                        className="size-9 shrink-0 rounded-sm border border-border object-cover"
                      />
                    ) : (
                      <div className="flex size-9 shrink-0 items-center justify-center rounded-sm border border-border bg-surface text-accent-foreground">
                        <WaveformIcon className="size-4" />
                      </div>
                    )}
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-semibold text-foreground">
                        {character.name}
                      </p>
                      <p className="truncate text-[11px] font-medium text-muted-foreground">
                        {formatModeLabel(character.modalities)}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="flex flex-col items-start gap-2 rounded-md border border-border bg-surface p-3">
              <p className="text-xs text-muted-foreground">
                {personas.length === 0
                  ? "No characters yet."
                  : "No characters match this mode yet."}
              </p>
              <Link
                href="/characters"
                className={buttonVariants({ variant: "outline", size: "xs" })}
              >
                <PlusIcon data-icon="inline-start" />
                Create Character
              </Link>
            </div>
          )}
          {selectedCharacter ? (
            <p className="text-xs text-muted-foreground">
              Using &ldquo;{selectedCharacter.name}&rdquo;.
            </p>
          ) : null}
        </div>

        {/* Presets Section */}
        {hasVideo ? (
          <>
            <Separator />
            <div className="flex flex-col gap-2">
              <span className="text-sm leading-5 font-semibold text-foreground">Presets</span>
              <div className="flex flex-wrap gap-1.5">
                {STYLE_SUGGESTIONS.map((suggestion) => {
                  const matchedPreset = findMatchingPreset(
                    config.prompt,
                    selectedCharacter?.prompt,
                  );
                  const isSelectedChip = matchedPreset?.label === suggestion.label;
                  return (
                    <button
                      key={suggestion.label}
                      type="button"
                      disabled={isApplyingConfig}
                      onClick={() => onPickStyleSuggestion(suggestion.value)}
                      className={cn(
                        "rounded-full border px-2.5 py-1 text-xs font-medium transition-colors disabled:pointer-events-none disabled:opacity-50",
                        isSelectedChip
                          ? "border-primary/40 bg-accent-soft text-accent-foreground"
                          : "border-border bg-surface text-foreground hover:border-primary/40 hover:bg-accent-soft hover:text-accent-foreground",
                      )}
                    >
                      {suggestion.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        ) : null}

        {/* Audio Processing Toggle */}
        {hasVoice ? (
          <>
            <Separator />
            <div className="flex flex-col gap-2">
              <div className="flex items-start justify-between gap-3">
                <div className="flex flex-col gap-0.5">
                  <label
                    htmlFor={audioProcessingId}
                    className="cursor-pointer text-sm leading-5 font-semibold text-foreground"
                  >
                    Audio processing
                  </label>
                  <p id={audioProcessingDescId} className="text-xs leading-4 text-muted-foreground">
                    Echo cancellation, noise suppression, and auto gain.
                  </p>
                </div>
                <Switch
                  id={audioProcessingId}
                  checked={audioProcessing}
                  onCheckedChange={onToggleAudioProcessing}
                  aria-describedby={audioProcessingDescId}
                  className="mt-0.5"
                />
              </div>

              <p
                role={audioProcessing ? "status" : undefined}
                className={cn(
                  "flex items-start gap-1.5 rounded-md border px-2.5 py-2 text-xs leading-4 font-medium transition-colors",
                  audioProcessing
                    ? "border-destructive/35 bg-destructive/12 text-destructive-text"
                    : "border-border bg-surface text-muted-foreground",
                )}
              >
                <WarningCircleIcon className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                <span>
                  {audioProcessing
                    ? "Browser audio processing is on — this may affect voice cloning quality."
                    : "Off by default. Enabling may affect voice cloning quality."}
                </span>
              </p>
            </div>
          </>
        ) : null}
      </CardContent>
    </Card>
  );
}
