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

export async function captureCanvasSnapshot(canvas: HTMLCanvasElement): Promise<File> {
  if (canvas.width === 0 || canvas.height === 0) {
    throw new Error("No video frame is available to capture yet.");
  }
  const blob = await new Promise<Blob | null>((resolve) => {
    canvas.toBlob((b) => resolve(b), "image/jpeg", 0.94);
  });
  if (!blob) {
    throw new Error("Failed to encode transformed frame snapshot.");
  }
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  return new File([blob], `metamorph-frame-${timestamp}.jpg`, { type: "image/jpeg" });
}

/** Lightweight pre-launch microphone level meter for Studio preview. */
export class MicLevelMonitor {
  private audioCtx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private timer: number | null = null;

  async start(deviceId: string | undefined, onLevel: (rms: number) => void): Promise<void> {
    this.stop();
    const audioConstraint: MediaTrackConstraints | boolean = deviceId
      ? { deviceId: { exact: deviceId }, echoCancellation: true, noiseSuppression: true }
      : { echoCancellation: true, noiseSuppression: true };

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

/** Records live transformed video canvas and/or cloned audio output stream into a WebM file. */
export class LiveOutputRecorder {
  private recorder: MediaRecorder | null = null;
  private canvasStream: MediaStream | null = null;
  private chunks: BlobPart[] = [];
  private isVideo = false;

  start(options: {
    canvas?: HTMLCanvasElement | null;
    audioStream?: MediaStream | null;
    fps?: number;
  }): void {
    if (this.recorder) {
      throw new Error("Output recording is already in progress.");
    }

    const tracks: MediaStreamTrack[] = [];
    if (options.canvas && options.canvas.width > 0 && options.canvas.height > 0) {
      this.canvasStream = options.canvas.captureStream(options.fps ?? 24);
      for (const track of this.canvasStream.getVideoTracks()) {
        tracks.push(track);
      }
      this.isVideo = tracks.length > 0;
    } else {
      this.isVideo = false;
    }

    if (options.audioStream) {
      for (const track of options.audioStream.getAudioTracks()) {
        tracks.push(track);
      }
    }

    if (tracks.length === 0) {
      throw new Error("No active video or audio output stream is available to record.");
    }

    const combined = new MediaStream(tracks);
    const candidates = this.isVideo
      ? ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"]
      : ["audio/webm;codecs=opus", "audio/webm"];
    const mimeType = candidates.find((t) => MediaRecorder.isTypeSupported(t));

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
    return {
      blob,
      filename: `metamorph-session-${timestamp}.webm`,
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
    if (this.canvasStream) {
      for (const track of this.canvasStream.getTracks()) {
        track.stop();
      }
      this.canvasStream = null;
    }
    this.recorder = null;
    this.chunks = [];
  }
}
