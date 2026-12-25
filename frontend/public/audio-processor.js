/**
 * AudioWorkletProcessor that converts browser microphone audio (Float32, any sample rate,
 * mono or multi-channel) into Sarvam Realtime STT's required format:
 *   - 16,000 Hz sample rate (or targetSampleRate passed via processorOptions)
 *   - Mono (1 channel)
 *   - linear16 (16-bit signed little-endian PCM)
 *   - ~100 ms chunks (1,600 samples = 3,200 bytes at 16 kHz)
 *
 * Runs on the browser's dedicated audio rendering thread to avoid UI jank.
 */
class PCM16ResamplerProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.targetSampleRate = opts.targetSampleRate || 16000;
    this.chunkSize = opts.chunkSize || Math.round(this.targetSampleRate * 0.1); // 100 ms = 1600 samples
    this.ratio = sampleRate / this.targetSampleRate; // e.g., 48000 / 16000 = 3.0

    // Fractional index into the current input block (preserved across blocks).
    this.readIndex = 0;

    // Rolling mono buffer used so averaging/interpolation handles block boundaries cleanly.
    this.inputBuffer = new Float32Array(0);

    // Output PCM16 accumulation buffer (~100 ms).
    this.outputChunk = new Int16Array(this.chunkSize);
    this.outputOffset = 0;

    this.port.onmessage = (event) => {
      if (event.data?.type === 'flush') {
        this._flush();
      }
    };
  }

  _floatToInt16(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    return clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
  }

  _emitChunk(chunk) {
    // Transfer ownership of the ArrayBuffer (zero-copy) to the main thread.
    this.port.postMessage(chunk.buffer, [chunk.buffer]);
  }

  _pushOutputSample(int16Sample) {
    this.outputChunk[this.outputOffset++] = int16Sample;
    if (this.outputOffset >= this.chunkSize) {
      this._emitChunk(this.outputChunk);
      this.outputChunk = new Int16Array(this.chunkSize);
      this.outputOffset = 0;
    }
  }

  _flush() {
    if (this.outputOffset > 0) {
      const remaining = this.outputChunk.slice(0, this.outputOffset);
      this._emitChunk(remaining);
      this.outputChunk = new Int16Array(this.chunkSize);
      this.outputOffset = 0;
    }
  }

  _mixToMono(inputChannels) {
    const channelCount = inputChannels.length;
    const frameCount = inputChannels[0].length;
    if (channelCount === 1) {
      return inputChannels[0];
    }
    const mono = new Float32Array(frameCount);
    for (let i = 0; i < frameCount; i++) {
      let sum = 0;
      for (let ch = 0; ch < channelCount; ch++) {
        sum += inputChannels[ch][i];
      }
      mono[i] = sum / channelCount;
    }
    return mono;
  }

  process(inputs) {
    const inputChannels = inputs[0];
    if (!inputChannels || inputChannels.length === 0 || inputChannels[0].length === 0) {
      return true;
    }

    const mono = this._mixToMono(inputChannels);

    // Fast path: browser already runs at target sample rate.
    if (this.ratio === 1) {
      for (let i = 0; i < mono.length; i++) {
        this._pushOutputSample(this._floatToInt16(mono[i]));
      }
      return true;
    }

    // Append new samples to any leftover tail from the previous render quantum.
    const combined = new Float32Array(this.inputBuffer.length + mono.length);
    combined.set(this.inputBuffer, 0);
    combined.set(mono, this.inputBuffer.length);

    if (this.ratio > 1) {
      // Downsampling with box-car averaging (basic low-pass anti-aliasing) + linear edge weights.
      while (this.readIndex + this.ratio <= combined.length) {
        const start = this.readIndex;
        const end = start + this.ratio;
        const firstIdx = Math.floor(start);
        const lastIdx = Math.floor(end);

        let sum = 0;
        let weightSum = 0;

        for (let idx = firstIdx; idx <= lastIdx && idx < combined.length; idx++) {
          const segStart = Math.max(idx, start);
          const segEnd = Math.min(idx + 1, end);
          const weight = segEnd - segStart;
          if (weight > 0) {
            sum += combined[idx] * weight;
            weightSum += weight;
          }
        }

        const resampled = weightSum > 0 ? sum / weightSum : 0;
        this._pushOutputSample(this._floatToInt16(resampled));
        this.readIndex = end;
      }
    } else {
      // Upsampling with linear interpolation (if browser ever captures below target rate).
      while (this.readIndex + 1 < combined.length) {
        const idx = Math.floor(this.readIndex);
        const frac = this.readIndex - idx;
        const resampled = combined[idx] * (1 - frac) + combined[idx + 1] * frac;
        this._pushOutputSample(this._floatToInt16(resampled));
        this.readIndex += this.ratio;
      }
    }

    // Keep only the unconsumed tail for the next process() call.
    const consumeCount = Math.floor(this.readIndex);
    this.inputBuffer = combined.slice(consumeCount);
    this.readIndex -= consumeCount;

    return true;
  }
}

registerProcessor('pcm16-resampler-processor', PCM16ResamplerProcessor);
