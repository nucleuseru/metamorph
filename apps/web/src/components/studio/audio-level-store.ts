"use client";

import { useSyncExternalStore } from "react";

interface AudioLevelsSnapshot {
  readonly inputLevel: number;
  readonly outputLevel: number;
}

/**
 * External store isolating 20 Hz WebAudio RMS meter updates so only leaf
 * audio-visualizer components re-render instead of the entire Studio tree.
 */
export class AudioLevelStore {
  private snapshot: AudioLevelsSnapshot = { inputLevel: 0, outputLevel: 0 };
  private readonly listeners = new Set<() => void>();

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  readonly getSnapshot = (): AudioLevelsSnapshot => this.snapshot;

  setInputLevel(value: number): void {
    const clamped = Math.max(0, Math.min(1, value));
    if (Math.abs(clamped - this.snapshot.inputLevel) < 0.004) return;
    this.snapshot = { inputLevel: clamped, outputLevel: this.snapshot.outputLevel };
    this.emit();
  }

  setOutputLevel(value: number): void {
    const clamped = Math.max(0, Math.min(1, value));
    if (Math.abs(clamped - this.snapshot.outputLevel) < 0.004) return;
    this.snapshot = { inputLevel: this.snapshot.inputLevel, outputLevel: clamped };
    this.emit();
  }

  reset(): void {
    if (this.snapshot.inputLevel === 0 && this.snapshot.outputLevel === 0) return;
    this.snapshot = { inputLevel: 0, outputLevel: 0 };
    this.emit();
  }

  private emit(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }
}

export function useAudioLevels(store: AudioLevelStore): AudioLevelsSnapshot {
  return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
}
