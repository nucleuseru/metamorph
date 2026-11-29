"use client";

import { CheckIcon, TrashIcon, UploadSimpleIcon, XIcon } from "@phosphor-icons/react";
import { useId, useRef, useState } from "react";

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
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import type { MediaAsset } from "@/lib/api-client";
import { formatFriendlyError } from "@/lib/creator-copy";
import { cn } from "@/lib/utils";

const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

interface PhotoPickerProps {
  assets: MediaAsset[];
  selectedAssetId: string;
  onSelect: (assetId: string) => void;
  onUpload: (file: File) => Promise<void> | void;
  onClear?: () => void;
  onDeleteAsset?: (asset: MediaAsset) => Promise<void> | void;
  protectedAssetIds?: ReadonlySet<string>;
  isBusy?: boolean;
  showClear?: boolean;
}

export function PhotoPicker({
  assets,
  selectedAssetId,
  onSelect,
  onUpload,
  onClear,
  onDeleteAsset,
  protectedAssetIds,
  isBusy = false,
  showClear = false,
}: PhotoPickerProps) {
  const inputId = useId();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [localError, setLocalError] = useState<string | null>(null);
  const [assetToDelete, setAssetToDelete] = useState<MediaAsset | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

  async function handleFileSelected(file: File) {
    setLocalError(null);
    if (file.type && !ALLOWED_IMAGE_TYPES.has(file.type)) {
      setLocalError("Please choose a JPG, PNG, or WebP photo.");
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      setLocalError("That photo is too large. Please choose one under 15 MB.");
      return;
    }
    try {
      await onUpload(file);
    } catch (err) {
      setLocalError(formatFriendlyError(err, "Could not upload that photo. Please try again."));
    }
  }

  async function handleConfirmDelete() {
    if (!assetToDelete || !onDeleteAsset) return;
    setLocalError(null);
    setIsDeleting(true);
    try {
      await onDeleteAsset(assetToDelete);
      setAssetToDelete(null);
    } catch (err) {
      setLocalError(formatFriendlyError(err, "Could not remove that photo. Please try again."));
    } finally {
      setIsDeleting(false);
    }
  }

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={inputId}>Target photo</Label>
        {onClear && (selectedAssetId || showClear) ? (
          <Button type="button" variant="ghost" size="xs" disabled={isBusy} onClick={onClear}>
            <XIcon data-icon="inline-start" />
            Clear
          </Button>
        ) : null}
      </div>

      {assets.length > 0 ? (
        <div className="grid max-h-56 grid-cols-3 gap-2 overflow-y-auto pr-0.5">
          {assets.map((asset) => {
            const isSelected = asset.id === selectedAssetId;
            return (
              <div key={asset.id} className="group relative">
                <button
                  type="button"
                  aria-pressed={isSelected}
                  aria-label={`Select photo ${asset.name}`}
                  disabled={isBusy}
                  onClick={() => onSelect(asset.id)}
                  className={cn(
                    "relative block aspect-[4/3] w-full overflow-hidden rounded-md border bg-surface transition-all focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50",
                    isSelected
                      ? "border-primary ring-2 ring-primary/25"
                      : "border-border hover:border-primary/50",
                  )}
                >
                  <img
                    src={asset.downloadUrl}
                    alt={asset.name}
                    className="h-full w-full object-cover"
                  />
                  {isSelected ? (
                    <span
                      aria-hidden="true"
                      className="absolute top-1.5 left-1.5 inline-flex size-5 items-center justify-center rounded-full bg-primary text-primary-foreground shadow-xs"
                    >
                      <CheckIcon className="size-3" weight="bold" />
                    </span>
                  ) : null}
                </button>

                {onDeleteAsset && !protectedAssetIds?.has(asset.id) ? (
                  <button
                    type="button"
                    aria-label={`Delete ${asset.name} permanently`}
                    disabled={isBusy}
                    onClick={() => setAssetToDelete(asset)}
                    className="absolute top-1.5 right-1.5 inline-flex size-7 items-center justify-center rounded-full border border-border bg-background/95 text-muted-foreground opacity-90 shadow-xs transition-opacity hover:text-destructive-text focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50 sm:opacity-0 sm:group-focus-within:opacity-100 sm:group-hover:opacity-100"
                  >
                    <TrashIcon className="size-3.5" />
                  </button>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="rounded-md border border-dashed border-border bg-surface p-4 text-center text-xs text-muted-foreground">
          No saved photos yet. Upload a photo below.
        </div>
      )}

      <input
        ref={fileInputRef}
        id={inputId}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleFileSelected(file);
          e.target.value = "";
        }}
      />

      <Button
        type="button"
        variant="outline"
        size="xs"
        disabled={isBusy}
        onClick={() => fileInputRef.current?.click()}
      >
        <UploadSimpleIcon data-icon="inline-start" />
        Upload photo
      </Button>

      {localError ? (
        <Alert variant="destructive">
          <AlertDescription>{localError}</AlertDescription>
        </Alert>
      ) : null}

      {/* Delete confirmation dialog */}
      <Dialog
        open={Boolean(assetToDelete)}
        onOpenChange={(open) => !open && !isDeleting && setAssetToDelete(null)}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete photo permanently?</DialogTitle>
            <DialogDescription>
              This permanently deletes{" "}
              <span className="font-medium text-foreground">{assetToDelete?.name}</span> from your
              library. You won&apos;t be able to undo this.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              autoFocus
              disabled={isDeleting}
              onClick={() => setAssetToDelete(null)}
            >
              Cancel
            </Button>
            <Button
              type="button"
              variant="destructive"
              disabled={isDeleting}
              onClick={() => void handleConfirmDelete()}
            >
              {isDeleting ? <Spinner data-icon="inline-start" /> : null}
              Delete permanently
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
