import { spawn } from "node:child_process";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";

import { Config, Context, Effect, Layer, Schema } from "effect";

export const REF_AUDIO_DENOISE_FILTER = "highpass=f=80,afftdn=nr=16:nf=-30:nt=w:tn=1";

const TARGET_SAMPLE_RATE = "22050";
const DEFAULT_FFMPEG_TIMEOUT_MS = 30_000;
const WAV_HEADER_BYTES = 44;

export const AUDIO_MIME_EXT: Readonly<Record<string, string>> = {
  "audio/wav": "wav",
  "audio/x-wav": "wav",
  "audio/wave": "wav",
  "audio/mpeg": "mp3",
  "audio/mp3": "mp3",
  "audio/flac": "flac",
  "audio/ogg": "ogg",
  "audio/mp4": "m4a",
  "audio/x-m4a": "m4a",
  "audio/webm": "webm",
};

export const ALLOWED_AUDIO_MIME: ReadonlySet<string> = new Set(Object.keys(AUDIO_MIME_EXT));

export const normalizeMime = (raw: string): string => raw.split(";")[0]?.trim().toLowerCase() ?? "";

export class AudioProcessingError extends Schema.TaggedError<
  AudioProcessingError,
  { readonly brand: unique symbol }
>()("AudioProcessingError", {
  message: Schema.String,
  cause: Schema.optionalKey(Schema.Defect()),
}) {}

export interface RefAudioInput {
  readonly bytes: Uint8Array;
  readonly filename: string;
  readonly mimeType: string;
}

export interface ProcessedRefAudio {
  readonly bytes: Uint8Array;
  readonly mimeType: string;
  readonly filename: string;
}

interface AudioProcessorShape {
  readonly denoiseRefAudio: (
    input: RefAudioInput,
  ) => Effect.Effect<ProcessedRefAudio, AudioProcessingError>;
}

const resolveSafeInputExtension = (mimeType: string, filename: string): string => {
  const fromMime = AUDIO_MIME_EXT[normalizeMime(mimeType)];
  if (fromMime) return fromMime;
  const rawExt = path.extname(filename).replace(/^\./, "").toLowerCase();
  return /^[a-z0-9]{1,8}$/.test(rawExt) ? rawExt : "bin";
};

const toWavFilename = (filename: string): string => {
  const base = path.basename(filename.trim());
  if (!base) return "ref-audio.wav";
  const ext = path.extname(base);
  const stem = ext ? base.slice(0, -ext.length) : base;
  return `${stem || "ref-audio"}.wav`;
};

const runFfmpeg = (
  ffmpegPath: string,
  args: readonly string[],
  timeoutMs: number,
): Effect.Effect<void, AudioProcessingError> =>
  Effect.tryPromise({
    try: (signal) =>
      new Promise<void>((resolve, reject) => {
        const child = spawn(ffmpegPath, args, {
          stdio: ["ignore", "ignore", "pipe"],
        });
        let settled = false;
        const stderrChunks: Buffer[] = [];
        let stderrBytes = 0;

        const finish = (err?: Error) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          signal.removeEventListener("abort", onAbort);
          if (err) reject(err);
          else resolve();
        };

        const onAbort = () => {
          child.kill("SIGKILL");
          finish(new Error("Audio noise cancellation was aborted."));
        };

        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });

        const timer = setTimeout(() => {
          child.kill("SIGKILL");
          finish(new Error(`Audio noise cancellation timed out after ${timeoutMs}ms.`));
        }, timeoutMs);

        child.stderr.on("data", (chunk: Buffer) => {
          if (stderrBytes < 16_384) {
            stderrChunks.push(chunk);
            stderrBytes += chunk.byteLength;
          }
        });

        child.on("error", (err) => {
          finish(err);
        });

        child.on("close", (code, termSignal) => {
          if (code === 0) {
            finish();
            return;
          }
          const detail = Buffer.concat(stderrChunks).toString("utf8").trim();
          finish(
            new Error(
              detail.length > 0
                ? `Could not decode or denoise reference audio: ${detail}`
                : `ffmpeg exited with code ${code ?? "null"} (signal ${termSignal ?? "none"}).`,
            ),
          );
        });
      }),
    catch: (cause) =>
      new AudioProcessingError({
        message:
          cause instanceof Error
            ? cause.message
            : "Failed to execute ffmpeg for reference audio noise cancellation.",
        cause,
      }),
  });

const makeAudioProcessor = (options?: {
  readonly ffmpegPath?: string | undefined;
  readonly enabled?: boolean | undefined;
  readonly timeoutMs?: number | undefined;
}): AudioProcessorShape => {
  const ffmpegPath = options?.ffmpegPath ?? "ffmpeg";
  const enabled = options?.enabled ?? true;
  const timeoutMs = options?.timeoutMs ?? DEFAULT_FFMPEG_TIMEOUT_MS;

  if (!enabled) {
    return {
      denoiseRefAudio: (input) => Effect.succeed(input),
    };
  }

  return {
    denoiseRefAudio: (input) =>
      Effect.acquireUseRelease(
        Effect.tryPromise({
          try: () => fs.mkdtemp(path.join(os.tmpdir(), "metamorph-audio-")),
          catch: (cause) =>
            new AudioProcessingError({
              message: "Failed to allocate temporary directory for audio processing.",
              cause,
            }),
        }),
        (tmpDir) =>
          Effect.gen(function* () {
            const inExt = resolveSafeInputExtension(input.mimeType, input.filename);
            const inPath = path.join(tmpDir, `input.${inExt}`);
            const outPath = path.join(tmpDir, "output.wav");

            yield* Effect.tryPromise({
              try: () => fs.writeFile(inPath, input.bytes),
              catch: (cause) =>
                new AudioProcessingError({
                  message: "Failed to stage reference audio for processing.",
                  cause,
                }),
            });

            yield* runFfmpeg(
              ffmpegPath,
              [
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                inPath,
                "-vn",
                "-sn",
                "-dn",
                "-af",
                REF_AUDIO_DENOISE_FILTER,
                "-ac",
                "1",
                "-ar",
                TARGET_SAMPLE_RATE,
                "-c:a",
                "pcm_s16le",
                outPath,
              ],
              timeoutMs,
            );

            const outBuffer = yield* Effect.tryPromise({
              try: () => fs.readFile(outPath),
              catch: (cause) =>
                new AudioProcessingError({
                  message: "Failed to read denoised audio output.",
                  cause,
                }),
            });

            if (outBuffer.byteLength <= WAV_HEADER_BYTES) {
              return yield* new AudioProcessingError({
                message: "Uploaded reference audio contains no decodable audio samples.",
              });
            }

            return {
              bytes: new Uint8Array(outBuffer),
              mimeType: "audio/wav",
              filename: toWavFilename(input.filename),
            };
          }),
        (tmpDir) =>
          Effect.promise(() => fs.rm(tmpDir, { recursive: true, force: true })).pipe(Effect.ignore),
      ),
  };
};

/**
 * Server-side reference audio preprocessor using native FFmpeg to strip low-frequency
 * hum/noise and normalize uploaded clips to mono 22.05 kHz PCM16 WAV before storage or engine upload.
 */
export class AudioProcessor extends Context.Service<AudioProcessor, AudioProcessorShape>()(
  "@metamorph/api/services/AudioProcessor",
) {
  static readonly layerFrom = (options?: {
    readonly ffmpegPath?: string | undefined;
    readonly enabled?: boolean | undefined;
    readonly timeoutMs?: number | undefined;
  }) => Layer.succeed(AudioProcessor, makeAudioProcessor(options));

  static readonly layerNoop = Layer.succeed(AudioProcessor, makeAudioProcessor({ enabled: false }));

  static readonly layer = Layer.effect(
    AudioProcessor,
    Effect.gen(function* () {
      const ffmpegPath = yield* Config.String("FFMPEG_PATH").pipe(Config.withDefault("ffmpeg"));
      const enabled = yield* Config.Boolean("AUDIO_DENOISE_ENABLED").pipe(Config.withDefault(true));
      return makeAudioProcessor({ ffmpegPath, enabled });
    }),
  );
}
