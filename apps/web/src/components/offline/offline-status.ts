import type { OfflineJob, OfflineJobMode, OfflineJobStage } from "@/lib/api-client";

export const OFFLINE_MODE_OPTIONS: ReadonlyArray<{
  readonly value: OfflineJobMode;
  readonly label: string;
  readonly description: string;
}> = [
  {
    value: "video_and_voice",
    label: "Video + Voice",
    description: "Swap the character in the video and clone the spoken voice.",
  },
  {
    value: "video_only",
    label: "Video only",
    description: "Swap the character in the video and keep the original audio.",
  },
  {
    value: "voice_only",
    label: "Voice only",
    description: "Clone the video's spoken voice while keeping the original video.",
  },
];

export function formatOfflineModeLabel(mode: OfflineJobMode): string {
  switch (mode) {
    case "video_and_voice":
      return "Video + Voice";
    case "video_only":
      return "Video only";
    case "voice_only":
      return "Voice only";
  }
}

export function formatOfflineStageLabel(job: OfflineJob): string {
  const stage: OfflineJobStage = job.stage;
  switch (stage) {
    case "uploading":
      return "Uploading video";
    case "queued":
      return "Queued for Colab T4 worker";
    case "downloading":
      return "Loading video on GPU";
    case "cloning_voice":
      return "Cloning voice (Seed-VC)";
    case "swapping_video":
      return job.totalChunks > 0
        ? `Swapping video · Chunk ${job.completedChunks}/${job.totalChunks}`
        : "Swapping video (JoyAI)";
    case "muxing":
      return "Rendering MP4";
    case "uploading_output":
      return "Saving rendered video";
    case "completed":
      return "Ready";
    case "failed":
      return "Failed";
  }
}

export function formatByteSize(bytes: number | null): string {
  if (bytes === null || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatDurationSeconds(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds <= 0) return "";
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  if (mins === 0) return `${secs.toFixed(1)}s`;
  return `${mins}m ${Math.round(secs)}s`;
}

export function formatOrientationResolution(orientation: OfflineJob["orientation"]): string {
  if (orientation === "portrait") return "720×1248 · 24 FPS";
  if (orientation === "landscape") return "1248×720 · 24 FPS";
  return "Auto 720p · 24 FPS";
}
