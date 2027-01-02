"use client";

import { FilmStripIcon } from "@phosphor-icons/react";
import { useSearchParams } from "next/navigation";
import { useState } from "react";

import { OfflineComposer } from "@/components/offline/offline-composer";
import { OfflineJobCard } from "@/components/offline/offline-job-card";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Card, CardContent } from "@/components/ui/card";
import { Spinner } from "@/components/ui/spinner";
import { useDeleteOfflineJob, useOfflineJobs } from "@/hooks/use-api";
import type { OfflineWorkerSummary } from "@/lib/api-client";
import { formatFriendlyError } from "@/lib/creator-copy";

function formatIdleMinutes(seconds: number): string {
  if (seconds < 60) return `${seconds}s`;
  const mins = Math.round(seconds / 60);
  return `${mins}m`;
}

function WorkerStatusPill({ worker }: { readonly worker: OfflineWorkerSummary }) {
  if (!worker.enabled) return null;

  const idleLabel = formatIdleMinutes(worker.idleTimeoutS);
  const meta =
    worker.status === "running"
      ? {
          dot: "bg-[#30a46c]",
          text: `Colab ${worker.accelerator} active · auto-stops after ${idleLabel} idle`,
        }
      : worker.status === "starting"
        ? {
            dot: "bg-[#0090ff] animate-pulse",
            text: `Starting Colab ${worker.accelerator}…`,
          }
        : worker.status === "stopping"
          ? {
              dot: "bg-[#f5a623] animate-pulse",
              text: `Stopping Colab ${worker.accelerator}…`,
            }
          : {
              dot: "bg-muted-foreground/60",
              text: `Colab ${worker.accelerator} asleep · auto-starts on upload`,
            };

  return (
    <div className="inline-flex w-fit items-center gap-2 rounded-full border border-border bg-secondary/40 px-3 py-1 font-mono text-xs text-muted-foreground">
      <span className={`size-2 shrink-0 rounded-full ${meta.dot}`} aria-hidden="true" />
      <span>{meta.text}</span>
    </div>
  );
}

export function OfflineView() {
  const searchParams = useSearchParams();
  const initialCharacterId = searchParams.get("characterId");
  const { data, isLoading, error } = useOfflineJobs();
  const jobs = data?.jobs ?? [];
  const worker = data?.worker;
  const deleteMutation = useDeleteOfflineJob();
  const [deleteError, setDeleteError] = useState<string | null>(null);

  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="flex flex-col gap-2">
          <h1 className="text-3xl leading-tight font-semibold tracking-[-0.5px] text-foreground sm:text-4xl sm:leading-[43px]">
            Offline Video Editor
          </h1>
          <p className="max-w-2xl text-sm leading-relaxed font-medium text-muted-foreground sm:text-base sm:leading-[22.4px]">
            Upload a video from mobile or desktop to swap characters and clone voice asynchronously
            at 720p · 24 FPS on auto-scaling Colab T4.
          </p>
        </div>
        {worker ? <WorkerStatusPill worker={worker} /> : null}
      </div>

      {worker?.lastError ? (
        <Alert variant="destructive">
          <AlertDescription>Colab worker issue: {worker.lastError}</AlertDescription>
        </Alert>
      ) : null}

      {error ? (
        <Alert variant="destructive">
          <AlertDescription>
            {formatFriendlyError(error, "Could not load your offline video jobs right now.")}
          </AlertDescription>
        </Alert>
      ) : null}

      {deleteError ? (
        <Alert variant="destructive">
          <AlertDescription>{deleteError}</AlertDescription>
        </Alert>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-[420px_1fr] lg:items-start">
        <OfflineComposer initialCharacterId={initialCharacterId} />

        <section aria-label="Rendered videos and queue" className="flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-foreground">Your Renders</h2>
            <span className="font-mono text-xs text-muted-foreground">
              {jobs.length} {jobs.length === 1 ? "video" : "videos"}
            </span>
          </div>

          {isLoading ? (
            <div className="flex items-center justify-center py-16">
              <Spinner className="size-6 text-muted-foreground" />
            </div>
          ) : jobs.length === 0 ? (
            <Card size="sm">
              <CardContent className="flex flex-col items-center justify-center gap-3 py-14 text-center">
                <FilmStripIcon className="size-7 text-muted-foreground" />
                <p className="max-w-sm text-sm text-muted-foreground">
                  No offline renders yet. Upload a video on the left to queue your first character
                  swap or voice clone.
                </p>
              </CardContent>
            </Card>
          ) : (
            <div className="flex flex-col gap-4">
              {jobs.map((job) => (
                <OfflineJobCard
                  key={job.id}
                  job={job}
                  isDeleting={deleteMutation.isPending && deleteMutation.variables === job.id}
                  onDelete={(id) => {
                    setDeleteError(null);
                    deleteMutation.mutate(id, {
                      onError: (err) =>
                        setDeleteError(
                          formatFriendlyError(err, "Could not delete that render right now."),
                        ),
                    });
                  }}
                />
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
