"use client";

import type { VideoOrientation } from "@metamorph/shared";
import { PlusIcon, WaveformIcon } from "@phosphor-icons/react";
import Link from "next/link";
import { useId } from "react";

import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import type { Persona } from "@/lib/api-client";
import {
  STUDIO_MODES,
  STYLE_SUGGESTIONS,
  characterSupportsMode,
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
  onChange: (patch: Partial<StudioConfigState>) => void;
  onSelectCharacter: (characterId: string) => void;
  onPickStyleSuggestion: (value: string) => void;
}

export function StudioControls({
  config,
  isSessionActive,
  isApplyingConfig,
  personas,
  onChange,
  onSelectCharacter,
  onPickStyleSuggestion,
}: StudioControlsProps) {
  const modeLabelId = useId();
  const orientationLabelId = useId();
  const hasVideo = config.mode === "video" || config.mode === "both";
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
                  const isSelectedChip = config.prompt.trim() === suggestion.value;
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
      </CardContent>
    </Card>
  );
}
