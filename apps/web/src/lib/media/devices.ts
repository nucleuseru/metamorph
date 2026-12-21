export interface MediaDeviceOption {
  readonly deviceId: string;
  readonly label: string;
  readonly kind: MediaDeviceKind;
}

export interface EnumeratedMediaDevices {
  readonly cameras: MediaDeviceOption[];
  readonly microphones: MediaDeviceOption[];
  readonly speakers: MediaDeviceOption[];
}

export async function enumerateMediaDevices(): Promise<EnumeratedMediaDevices> {
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) {
    return { cameras: [], microphones: [], speakers: [] };
  }

  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras: MediaDeviceOption[] = [];
  const microphones: MediaDeviceOption[] = [];
  const speakers: MediaDeviceOption[] = [];

  for (const d of devices) {
    if (d.kind === "videoinput") {
      cameras.push({
        deviceId: d.deviceId,
        label: d.label || `Camera ${cameras.length + 1}`,
        kind: d.kind,
      });
    } else if (d.kind === "audioinput") {
      microphones.push({
        deviceId: d.deviceId,
        label: d.label || `Microphone ${microphones.length + 1}`,
        kind: d.kind,
      });
    } else if (d.kind === "audiooutput") {
      speakers.push({
        deviceId: d.deviceId,
        label: d.label || `Speaker ${speakers.length + 1}`,
        kind: d.kind,
      });
    }
  }

  return { cameras, microphones, speakers };
}

export async function captureVideoSnapshot(video: HTMLVideoElement): Promise<File> {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (width === 0 || height === 0) {
    throw new Error("No video frame is available to capture yet.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Unable to initialize snapshot canvas.");
  }
  ctx.drawImage(video, 0, 0, width, height);
  const blob = await new Promise<Blob | null>((resolve) => {
    canvas.toBlob((b) => resolve(b), "image/jpeg", 0.94);
  });
  if (!blob) {
    throw new Error("Failed to encode transformed frame snapshot.");
  }
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  return new File([blob], `metamorph-frame-${timestamp}.jpg`, { type: "image/jpeg" });
}

export interface MicrophoneConstraintOptions {
  readonly deviceId?: string;
  /**
   * Enable browser audio processing (echo cancellation, noise suppression,
   * and automatic gain control). Defaults to `false` so browser DSP does not
   * degrade voice cloning output.
   */
  readonly audioProcessing?: boolean;
}

/**
 * Build microphone capture constraints. Browser audio processing (echo
 * cancellation, noise suppression, and automatic gain control) is disabled by
 * default so DSP does not degrade voice cloning output.
 */
export function buildMicrophoneConstraints(
  options: MicrophoneConstraintOptions | string = {},
): MediaTrackConstraints {
  const opts = typeof options === "string" ? { deviceId: options } : options;
  const enabled = opts.audioProcessing ?? false;
  return {
    ...(opts.deviceId ? { deviceId: { exact: opts.deviceId } } : {}),
    echoCancellation: enabled,
    noiseSuppression: enabled,
    autoGainControl: enabled,
  };
}

/** Lightweight pre-launch microphone level meter for Studio preview. */
export class MicLevelMonitor {
  private audioCtx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private timer: number | null = null;

  async start(
    deviceId: string | undefined,
    onLevel: (rms: number) => void,
    options?: { audioProcessing?: boolean },
  ): Promise<void> {
    this.stop();
    const audioConstraint = buildMicrophoneConstraints({
      ...(deviceId ? { deviceId } : {}),
      audioProcessing: options?.audioProcessing ?? false,
    });

    this.stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
    this.audioCtx = new AudioContext();
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }
    const source = this.audioCtx.createMediaStreamSource(this.stream);
    const analyser = this.audioCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);
    const buf = new Float32Array(analyser.fftSize);

    this.timer = window.setInterval(() => {
      analyser.getFloatTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const s = buf[i] ?? 0;
        sum += s * s;
      }
      onLevel(Math.min(1, Math.sqrt(sum / buf.length) * 4));
    }, 50);
  }

  stop(): void {
    if (this.timer !== null) {
      window.clearInterval(this.timer);
      this.timer = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
  }
}

/** Records live transformed remote WebRTC video/audio MediaStream into a WebM file. */
export class LiveOutputRecorder {
  private recorder: MediaRecorder | null = null;
  private chunks: BlobPart[] = [];
  private isVideo = false;

  start(options: { stream?: MediaStream | null }): void {
    if (this.recorder) {
      throw new Error("Output recording is already in progress.");
    }

    const stream = options.stream;
    const videoTracks = stream
      ? stream.getVideoTracks().filter((t) => t.readyState === "live")
      : [];
    const audioTracks = stream
      ? stream.getAudioTracks().filter((t) => t.readyState === "live")
      : [];
    const tracks: MediaStreamTrack[] = [...videoTracks, ...audioTracks];
    this.isVideo = videoTracks.length > 0;

    if (tracks.length === 0) {
      throw new Error("No active video or audio output stream is available to record.");
    }

    const combined = new MediaStream(tracks);
    const candidates = this.isVideo
      ? [
          "video/webm;codecs=vp9,opus",
          "video/webm;codecs=vp8,opus",
          "video/webm",
          "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
          "video/mp4",
        ]
      : ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
    const mimeType =
      typeof MediaRecorder !== "undefined" && typeof MediaRecorder.isTypeSupported === "function"
        ? candidates.find((t) => MediaRecorder.isTypeSupported(t))
        : undefined;

    this.chunks = [];
    const recorderOptions: MediaRecorderOptions = {
      audioBitsPerSecond: 192_000,
      ...(this.isVideo ? { videoBitsPerSecond: 8_000_000 } : {}),
      ...(mimeType ? { mimeType } : {}),
    };
    this.recorder = new MediaRecorder(combined, recorderOptions);

    this.recorder.addEventListener("dataavailable", (ev) => {
      if (ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    });

    this.recorder.start(250);
  }

  async stop(): Promise<{ blob: Blob; filename: string }> {
    const recorder = this.recorder;
    if (!recorder) {
      throw new Error("No active output recording.");
    }

    const blob = await new Promise<Blob>((resolve) => {
      recorder.addEventListener(
        "stop",
        () => {
          const fallbackType = this.isVideo ? "video/webm" : "audio/webm";
          resolve(new Blob(this.chunks, { type: recorder.mimeType || fallbackType }));
        },
        { once: true },
      );
      recorder.stop();
    });

    this.cleanup();
    const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    const ext = blob.type.toLowerCase().includes("mp4") ? "mp4" : "webm";
    return {
      blob,
      filename: `metamorph-session-${timestamp}.${ext}`,
    };
  }

  cancel(): void {
    try {
      if (this.recorder && this.recorder.state !== "inactive") {
        this.recorder.stop();
      }
    } catch {
      // ignore
    }
    this.cleanup();
  }

  private cleanup(): void {
    this.recorder = null;
    this.chunks = [];
  }
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/**
 * Uses the native Web Share sheet when file sharing is supported (e.g. mobile
 * Safari/Chrome to save directly to Camera Roll or share), falling back to a
 * standard browser download.
 */
export async function shareOrDownloadMedia(
  blob: Blob,
  filename: string,
  title = "Metamorph capture",
): Promise<"shared" | "downloaded" | "cancelled"> {
  if (typeof navigator !== "undefined" && typeof navigator.share === "function") {
    try {
      const file = new File([blob], filename, {
        type: blob.type || "application/octet-stream",
      });
      if (typeof navigator.canShare !== "function" || navigator.canShare({ files: [file] })) {
        await navigator.share({ title, files: [file] });
        return "shared";
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return "cancelled";
      }
      // Fall through to direct download when native share is unavailable or rejected
    }
  }
  downloadBlob(blob, filename);
  return "downloaded";
}
