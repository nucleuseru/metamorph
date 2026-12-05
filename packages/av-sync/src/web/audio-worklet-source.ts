/**
 * Inline AudioWorkletProcessor script implementing PTS-tracked playout, smooth rate
 * slewing, opportunistic silence-segment trimming, and crossfaded hard resync.
 */
export const SYNCED_PLAYBACK_WORKLET_SOURCE = `
class MetamorphSyncedPlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options.processorOptions || {};
    this.capacity = Math.max(Math.round(sampleRate * 6), 4096);
    this.ring = new Float32Array(this.capacity);
    this.readPtr = 0;
    this.writePtr = 0;
    this.available = 0;
    this.readFrac = 0;
    this.segments = [];

    this.priming = true;
    this.muted = false;
    this.targetRate = 1.0;
    this.currentRate = 1.0;
    this.desiredWorkletPtsMs = null;
    this.underruns = 0;
    this.silenceTrims = 0;

    this.levelCounter = 0;
    this.levelSum = 0;

    this.trimFadeSamples = Math.max(1, Math.round(sampleRate * 0.01));
    this.edgeFadeSamples = Math.max(1, Math.round(sampleRate * 0.005));
    this.fadeInRemaining = 0;
    this.underrunDecayRemaining = 0;
    this.lastOutputSample = 0;

    this.configureBuffer(opts.blockTimeS || 0.4);

    this.port.onmessage = (ev) => {
      const data = ev.data;
      if (!data) return;

      if (data.type === "mute") {
        this.muted = Boolean(data.muted);
        return;
      }

      if (data.type === "configure") {
        this.configureBuffer(data.blockTimeS);
        return;
      }

      if (data.type === "clear") {
        this.clearBuffer();
        return;
      }

      if (data.type === "control") {
        if (typeof data.playbackRate === "number" && Number.isFinite(data.playbackRate)) {
          this.targetRate = Math.max(0.95, Math.min(1.05, data.playbackRate));
        }
        if (data.desiredWorkletPtsMs === null || typeof data.desiredWorkletPtsMs === "number") {
          this.desiredWorkletPtsMs = data.desiredWorkletPtsMs;
        }
        return;
      }

      if (data.type === "resync" && typeof data.targetPtsMs === "number") {
        this.handleHardResync(data.targetPtsMs);
        return;
      }

      if (data.type === "silenceTrim" && typeof data.trimMs === "number") {
        this.handleSilenceTrim(data.trimMs);
        return;
      }

      if (data.type === "samples" && data.samples) {
        this.enqueueSamples(
          data.samples,
          typeof data.ptsMs === "number" ? data.ptsMs : 0,
          typeof data.durationMs === "number" ? data.durationMs : 0,
          Boolean(data.isSilence),
        );
      }
    };
  }

  configureBuffer(blockTimeS) {
    const safeBlockS =
      typeof blockTimeS === "number" && Number.isFinite(blockTimeS) && blockTimeS > 0.02
        ? blockTimeS
        : 0.4;
    // Hold >1 full block of jitter cushion before un-priming (capped at 500ms for large blocks)
    // so back-to-back chunked inference blocks do not immediately underrun.
    this.minPrimeSamples = Math.round(
      sampleRate * Math.min(0.5, Math.max(0.16, safeBlockS * 1.15)),
    );
    this.maxPrimeSamples = Math.round(
      sampleRate * Math.min(1.5, Math.max(0.50, safeBlockS * 2.5)),
    );
    this.maxBufferSamples = Math.round(sampleRate * Math.max(3.5, safeBlockS * 7.0));
    this.ensureCapacity(this.maxBufferSamples + Math.round(sampleRate * 1.5));
  }

  ensureCapacity(requiredSamples) {
    if (requiredSamples <= this.capacity) return;
    let nextCap = this.capacity;
    while (nextCap < requiredSamples) {
      nextCap *= 2;
    }
    const nextRing = new Float32Array(nextCap);
    for (let i = 0; i < this.available; i++) {
      nextRing[i] = this.ring[(this.readPtr + i) % this.capacity];
    }
    this.ring = nextRing;
    this.capacity = nextCap;
    this.readPtr = 0;
    this.writePtr = this.available % this.capacity;
  }

  clearBuffer() {
    this.readPtr = 0;
    this.writePtr = 0;
    this.available = 0;
    this.readFrac = 0;
    this.segments = [];
    this.priming = true;
    this.fadeInRemaining = 0;
    this.underrunDecayRemaining = 0;
    this.lastOutputSample = 0;
    this.currentRate = 1.0;
    this.targetRate = 1.0;
    this.desiredWorkletPtsMs = null;
  }

  consumeHeadSamples(count) {
    let rem = Math.min(count, this.available);
    if (rem <= 0) return;
    this.readPtr = (this.readPtr + rem) % this.capacity;
    this.available -= rem;
    while (rem > 0 && this.segments.length > 0) {
      const seg = this.segments[0];
      if (seg.len <= rem) {
        rem -= seg.len;
        this.segments.shift();
      } else {
        seg.len -= rem;
        seg.ptsMs += rem * seg.msPerSample;
        rem = 0;
      }
    }
  }

  enqueueSamples(samples, ptsMs, durationMs, isSilence) {
    const len = samples.length;
    if (len === 0) return;

    this.ensureCapacity(this.available + len + 16);
    for (let i = 0; i < len; i++) {
      this.ring[this.writePtr] = samples[i];
      this.writePtr = (this.writePtr + 1) % this.capacity;
    }
    this.available += len;

    const effectiveDurMs = durationMs > 0 ? durationMs : (len / sampleRate) * 1000;
    this.segments.push({
      len,
      ptsMs,
      msPerSample: effectiveDurMs / len,
      isSilence,
    });

    if (this.available > this.maxBufferSamples) {
      const drop = this.available - Math.round(this.maxBufferSamples * 0.7);
      if (!this.priming && drop > 0 && this.available > drop) {
        const oldPtr = this.readPtr;
        const newPtr = (this.readPtr + drop) % this.capacity;
        const fadeLen = Math.min(this.trimFadeSamples, drop, this.available - drop);
        for (let i = 0; i < fadeLen; i++) {
          const alpha = i / fadeLen;
          const oldIdx = (oldPtr + i) % this.capacity;
          const newIdx = (newPtr + i) % this.capacity;
          this.ring[newIdx] = this.ring[oldIdx] * (1 - alpha) + this.ring[newIdx] * alpha;
        }
      }
      this.consumeHeadSamples(drop);
      this.readFrac = 0;
    }

    this.maybeFinishPriming();
  }

  maybeFinishPriming() {
    if (!this.priming || this.available < this.minPrimeSamples) {
      return;
    }
    const headPtsMs = this.segments.length > 0 ? this.segments[0].ptsMs : null;
    const readyByPts =
      this.desiredWorkletPtsMs === null ||
      headPtsMs === null ||
      headPtsMs <= this.desiredWorkletPtsMs + 10;
    if (readyByPts || this.available >= this.maxPrimeSamples) {
      this.priming = false;
      this.fadeInRemaining = this.edgeFadeSamples;
      this.underrunDecayRemaining = 0;
    }
  }

  handleHardResync(targetPtsMs) {
    if (this.segments.length === 0 || this.available === 0) return;

    const headPtsMs = this.segments[0].ptsMs + this.readFrac * this.segments[0].msPerSample;
    const deltaMs = targetPtsMs - headPtsMs;

    if (deltaMs > 15) {
      // Audio is behind: skip forward to targetPtsMs with crossfade.
      let skipSamples = 0;
      let found = false;
      for (let i = 0; i < this.segments.length; i++) {
        const seg = this.segments[i];
        const segEndPts = seg.ptsMs + seg.len * seg.msPerSample;
        if (targetPtsMs <= segEndPts) {
          const offsetInSeg = Math.max(
            0,
            Math.round((targetPtsMs - seg.ptsMs) / seg.msPerSample),
          );
          skipSamples += Math.min(seg.len, offsetInSeg);
          found = true;
          break;
        }
        skipSamples += seg.len;
      }

      const maxSkip = Math.max(0, this.available - Math.round(sampleRate * 0.02));
      skipSamples = found ? Math.min(skipSamples, maxSkip) : maxSkip;
      if (skipSamples <= 0) return;

      if (!this.priming) {
        const fadeLen = Math.min(this.trimFadeSamples, skipSamples, this.available - skipSamples);
        for (let i = 0; i < fadeLen; i++) {
          const alpha = i / fadeLen;
          const oldIdx = (this.readPtr + i) % this.capacity;
          const newIdx = (this.readPtr + skipSamples + i) % this.capacity;
          this.ring[newIdx] = this.ring[oldIdx] * (1 - alpha) + this.ring[newIdx] * alpha;
        }
      }
      this.consumeHeadSamples(skipSamples);
      this.readFrac = 0;
      return;
    }

    if (deltaMs < -40) {
      // Audio is ahead: prepend faded silence hold before current audio without dropping speech.
      const holdMs = Math.min(1500, -deltaMs);
      const holdSamples = Math.round((holdMs / 1000) * sampleRate);
      if (holdSamples <= 0) return;

      this.ensureCapacity(this.available + holdSamples + 16);
      // Shift existing samples forward by moving readPtr backward? Write into fresh linear buffer cleanly.
      const total = this.available + holdSamples;
      const nextRing = new Float32Array(this.capacity);
      const decayLen = Math.min(this.edgeFadeSamples, holdSamples);
      for (let i = 0; i < decayLen; i++) {
        nextRing[i] = this.lastOutputSample * (1 - i / decayLen);
      }
      for (let i = 0; i < this.available; i++) {
        let sample = this.ring[(this.readPtr + i) % this.capacity];
        if (i < this.edgeFadeSamples) {
          sample *= i / this.edgeFadeSamples;
        }
        nextRing[holdSamples + i] = sample;
      }
      this.ring = nextRing;
      this.readPtr = 0;
      this.writePtr = total % this.capacity;
      this.available = total;
      this.readFrac = 0;
      this.segments.unshift({
        len: holdSamples,
        ptsMs: headPtsMs - holdMs,
        msPerSample: 1000 / sampleRate,
        isSilence: true,
      });
    }
  }

  handleSilenceTrim(trimMs) {
    const requestedSamples = Math.round((Math.max(0, trimMs) / 1000) * sampleRate);
    if (requestedSamples <= 0 || this.available <= this.minPrimeSamples) return;

    let offsetSamples = 0;
    for (let i = 0; i < this.segments.length; i++) {
      const seg = this.segments[i];
      if (seg.isSilence && seg.len > this.edgeFadeSamples * 2) {
        const cutSamples = Math.min(requestedSamples, seg.len - this.edgeFadeSamples);
        if (cutSamples <= 0) return;

        // Protect the immediate read head from glitching by starting cut after a short margin.
        const guard = i === 0 ? Math.min(this.edgeFadeSamples, seg.len - cutSamples) : 0;
        const cutStartOffset = offsetSamples + guard;
        const tailLen = this.available - (cutStartOffset + cutSamples);
        if (tailLen < 0) return;

        // Crossfade slice edges across the excised silence window.
        const fadeLen = Math.min(this.edgeFadeSamples, tailLen);
        for (let f = 0; f < fadeLen; f++) {
          const alpha = f / fadeLen;
          const preIdx = (this.readPtr + cutStartOffset + f) % this.capacity;
          const postIdx = (this.readPtr + cutStartOffset + cutSamples + f) % this.capacity;
          this.ring[postIdx] = this.ring[preIdx] * (1 - alpha) + this.ring[postIdx] * alpha;
        }

        // Compact remaining tail samples backward in the ring buffer.
        for (let j = 0; j < tailLen; j++) {
          const dst = (this.readPtr + cutStartOffset + j) % this.capacity;
          const src = (this.readPtr + cutStartOffset + cutSamples + j) % this.capacity;
          this.ring[dst] = this.ring[src];
        }

        this.available -= cutSamples;
        this.writePtr = (this.readPtr + this.available) % this.capacity;
        seg.len -= cutSamples;
        this.silenceTrims++;
        return;
      }
      offsetSamples += seg.len;
    }
  }

  getCurrentPtsMs() {
    if (this.segments.length === 0 || this.available === 0) {
      return null;
    }
    const seg = this.segments[0];
    return seg.ptsMs + this.readFrac * seg.msPerSample;
  }

  process(_inputs, outputs) {
    const monitorOut = outputs[0];
    const recordOut = outputs[1];
    if (!monitorOut || !monitorOut[0]) return true;
    const channel = monitorOut[0];
    const recChannel = recordOut && recordOut[0] ? recordOut[0] : null;

    if (this.priming && this.desiredWorkletPtsMs !== null) {
      const quantumMs = (channel.length / sampleRate) * 1000;
      this.desiredWorkletPtsMs += quantumMs;
      this.maybeFinishPriming();
    }

    // Smoothly slew playback rate per 128-sample render quantum; snap cleanly to 1.0x when idle.
    if (Math.abs(this.targetRate - 1.0) < 1e-5 && Math.abs(this.currentRate - 1.0) < 1e-4) {
      this.currentRate = 1.0;
    } else {
      this.currentRate += (this.targetRate - this.currentRate) * 0.12;
    }

    if (this.priming) {
      for (let i = 0; i < channel.length; i++) {
        let sample = 0;
        if (this.underrunDecayRemaining > 0) {
          this.underrunDecayRemaining--;
          sample = this.lastOutputSample * (this.underrunDecayRemaining / this.edgeFadeSamples);
        }
        this.levelSum += sample * sample;
        this.levelCounter++;
        channel[i] = this.muted ? 0 : sample;
        if (recChannel) recChannel[i] = sample;
      }
      if (this.underrunDecayRemaining === 0) {
        this.lastOutputSample = 0;
      }
    } else {
      const unityRate = this.currentRate === 1.0 && Math.abs(this.readFrac) < 1e-4;
      if (unityRate) {
        this.readFrac = 0;
      }
      for (let i = 0; i < channel.length; i++) {
        let sample = 0;
        if (
          (unityRate && this.available >= 1) ||
          this.available >= 2 ||
          (this.available === 1 && this.readFrac === 0)
        ) {
          if (unityRate) {
            sample = this.ring[this.readPtr];
            this.consumeHeadSamples(1);
          } else {
            const idx0 = this.readPtr;
            const idx1 = this.available >= 2 ? (this.readPtr + 1) % this.capacity : this.readPtr;
            const s0 = this.ring[idx0];
            const s1 = this.ring[idx1];
            sample = s0 + (s1 - s0) * this.readFrac;

            this.readFrac += this.currentRate;
            const intAdv = Math.floor(this.readFrac);
            if (intAdv > 0) {
              this.consumeHeadSamples(intAdv);
              this.readFrac -= intAdv;
            }
          }

          if (this.fadeInRemaining > 0) {
            const gain = 1 - this.fadeInRemaining / this.edgeFadeSamples;
            sample *= gain;
            this.fadeInRemaining--;
          }
          this.lastOutputSample = sample;
        } else {
          if (!this.priming) {
            this.priming = true;
            this.underruns++;
            this.underrunDecayRemaining =
              Math.abs(this.lastOutputSample) > 1e-5 ? this.edgeFadeSamples : 0;
          }
          if (this.underrunDecayRemaining > 0) {
            this.underrunDecayRemaining--;
            sample = this.lastOutputSample * (this.underrunDecayRemaining / this.edgeFadeSamples);
          } else {
            this.lastOutputSample = 0;
          }
        }

        this.levelSum += sample * sample;
        this.levelCounter++;
        channel[i] = this.muted ? 0 : sample;
        if (recChannel) {
          recChannel[i] = sample;
        }
      }
    }

    for (let c = 1; c < monitorOut.length; c++) {
      monitorOut[c].set(channel);
    }

    if (this.levelCounter >= 1024) {
      const rms = Math.sqrt(this.levelSum / this.levelCounter);
      const bufferedMs = ((this.available - this.readFrac) / sampleRate) * 1000;
      this.port.postMessage({
        type: "telemetry",
        rms,
        currentPtsMs: this.getCurrentPtsMs(),
        bufferedMs: Math.max(0, bufferedMs),
        priming: this.priming,
        underruns: this.underruns,
        silenceTrims: this.silenceTrims,
        playbackRate: this.currentRate,
      });
      this.levelCounter = 0;
      this.levelSum = 0;
    }

    return true;
  }
}
registerProcessor("metamorph-synced-playback-processor", MetamorphSyncedPlaybackProcessor);
`;
