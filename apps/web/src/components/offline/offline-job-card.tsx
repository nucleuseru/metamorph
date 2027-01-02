"use client";

import {
  CheckCircleIcon,
  ClockIcon,
  DownloadSimpleIcon,
  TrashIcon,
  WarningCircleIcon,
} from "@phosphor-icons/react";
import { useState } from "react";

import {
  formatByteSize,
  formatDurationSeconds,
  formatOfflineModeLabel,
  formatOfflineStageLabel,
  formatOrientationResolution,
} from "@/components/offline/offline-status";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import type { OfflineJob } from "@/lib/api-client";

interface OfflineJobCardProps {
  readonly job: OfflineJob;
  readonly isDeleting: boolean;
  readonly onDelete: (id: string) => void;
}

export function OfflineJobCard({ job, isDeleting, onDelete }: OfflineJobCardProps) {
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);

  const isActive =
    job.status === "uploading" || job.status === "queued" || job.status === "processing";
  const isCompleted = job.status === "completed";
  const isFailed = job.status === "failed";

  const createdLabel = new Date(job.createdAt).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });

  return (
    <>
      <Card size="sm">
        <CardHeader className="gap-2">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0 flex-1">
              <CardTitle className="truncate text-sm">
                {job.personaName
                  ? `${job.personaName} · ${job.sourceFilename}`
                  : job.sourceFilename}
              </CardTitle>
              <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[11px] text-muted-foreground">
                <span>{createdLabel}</span>
                <span>·</span>
                <span>{formatOrientationResolution(job.orientation)}</span>
                {job.durationS ? (
                  <>
                    <span>·</span>
                    <span>{formatDurationSeconds(job.durationS)}</span>
                  </>
                ) : null}
                {job.outputByteSize ? (
                  <>
                    <span>·</span>
                    <span>{formatByteSize(job.outputByteSize)}</span>
                  </>
                ) : job.sourceByteSize ? (
                  <>
                    <span>·</span>
                    <span>{formatByteSize(job.sourceByteSize)}</span>
                  </>
                ) : null}
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              <Badge variant="secondary">{formatOfflineModeLabel(job.mode)}</Badge>
              {isCompleted ? (
                <Badge variant="accent">
                  <CheckCircleIcon className="size-3.5" />
                  Ready
                </Badge>
              ) : isFailed ? (
                <Badge variant="destructive">
                  <WarningCircleIcon className="size-3.5" />
                  Failed
                </Badge>
              ) : (
                <Badge variant="accent">
                  {job.status === "processing" ? (
                    <Spinner className="size-3" />
                  ) : (
                    <ClockIcon className="size-3.5" />
                  )}
                  {job.status === "queued" ? "Queued" : "Processing"}
                </Badge>
              )}
            </div>
          </div>
        </CardHeader>

        <CardContent className="flex flex-col gap-3.5">
          {job.prompt ? (
            <p className="line-clamp-2 rounded-md border border-border bg-surface px-3 py-2 text-xs text-muted-foreground">
              {job.prompt}
            </p>
          ) : null}

          {isActive ? (
            <div className="flex flex-col gap-1.5 rounded-md border border-border bg-surface p-3">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-medium text-foreground">{formatOfflineStageLabel(job)}</span>
                <span className="font-mono text-accent-foreground">{job.progressPct}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-background">
                <div
                  className="h-full rounded-full bg-primary transition-[width] duration-500"
                  style={{
                    width: `${Math.max(job.status === "queued" ? 4 : 6, job.progressPct)}%`,
                  }}
                />
              </div>
            </div>
          ) : null}

          {isFailed && job.errorMessage ? (
            <Alert variant="destructive">
              <WarningCircleIcon />
              <AlertDescription className="break-words">{job.errorMessage}</AlertDescription>
            </Alert>
          ) : null}

          {isCompleted && job.outputUrl ? (
            <div className="overflow-hidden rounded-md border border-border bg-background">
              <video
                src={job.outputUrl}
                controls
                playsInline
                preload="metadata"
                className="max-h-[420px] w-full object-contain"
              />
            </div>
          ) : null}

          <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
            {isCompleted && job.outputUrl ? (
              <Button
                size="sm"
                render={
                  <a
                    href={job.outputUrl}
                    download={`metamorph-${job.mode}-${job.id.slice(0, 8)}.mp4`}
                  />
                }
                nativeButton={false}
              >
                <DownloadSimpleIcon data-icon="inline-start" />
                Download MP4
              </Button>
            ) : (
              <span className="font-mono text-[11px] text-muted-foreground">
                Job {job.id.slice(0, 8)}
              </span>
            )}

            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="text-destructive-text hover:bg-destructive/15 hover:text-destructive-text"
              disabled={isDeleting}
              onClick={() => setConfirmDeleteOpen(true)}
            >
              <TrashIcon data-icon="inline-start" />
              Delete
            </Button>
          </div>
        </CardContent>
      </Card>

      <Dialog open={confirmDeleteOpen} onOpenChange={setConfirmDeleteOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete offline video?</DialogTitle>
            <DialogDescription>
              This permanently removes{" "}
              <span className="font-medium text-foreground">{job.sourceFilename}</span> and any
              rendered output from S3 storage.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              autoFocus
              onClick={() => setConfirmDeleteOpen(false)}
            >
              Cancel
            </Button>
            <Button
              type="button"
              variant="destructive"
              disabled={isDeleting}
              onClick={() => {
                onDelete(job.id);
                setConfirmDeleteOpen(false);
              }}
            >
              {isDeleting ? <Spinner data-icon="inline-start" /> : null}
              Delete permanently
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
