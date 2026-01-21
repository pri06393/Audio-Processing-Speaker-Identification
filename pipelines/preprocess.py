import json
import numpy as np
import librosa
import soundfile as sf
import torch
import noisereduce as nr
import pyloudnorm as pyln
from silero_vad import load_silero_vad, get_speech_timestamps

# ===================== CONFIG ===================== #

TARGET_SR = 16000
LOUDNESS_TARGET = -16.0     # LUFS
NOISE_REDUCTION = 0.6       # Conservative

# ===================== STEP 1 ===================== #
# Format standardization: mono, 16kHz, float32

def load_and_standardize(path):
    audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    return audio.astype(np.float32), TARGET_SR

# ===================== STEP 2 ===================== #
# Voice Activity Detection (Silero)

vad_model = load_silero_vad()

def run_vad(audio, sr):
    wav = torch.from_numpy(audio)
    timestamps = get_speech_timestamps(
        wav,
        vad_model,
        sampling_rate=sr
    )

    speech_segments = []
    speech_audio = []

    for t in timestamps:
        start = t["start"]
        end = t["end"]
        speech_segments.append({
            "start": round(start / sr, 3),
            "end": round(end / sr, 3)
        })
        speech_audio.append(audio[start:end])

    speech_audio = (
        np.concatenate(speech_audio)
        if speech_audio else np.array([], dtype=np.float32)
    )

    return speech_audio, speech_segments

# ===================== STEP 3 ===================== #
# Conservative noise reduction

def reduce_noise(audio, sr):
    if len(audio) == 0:
        return audio
    return nr.reduce_noise(
        y=audio,
        sr=sr,
        prop_decrease=NOISE_REDUCTION,
        stationary=True
    )

# ===================== STEP 4 ===================== #
# Loudness normalization (LUFS)

def loudness_normalize(audio, sr):
    if len(audio) == 0:
        return audio

    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)

    normalized = pyln.normalize.loudness(
        audio, loudness, LOUDNESS_TARGET
    )

    # Hard limiter (prevents clipping)
    peak = np.max(np.abs(normalized))
    if peak > 0.99:
        normalized = normalized / peak * 0.99

    return normalized

# ===================== STEP 5 ===================== #
# Quality scoring

def compute_quality(original, processed, sr, segments):
    duration = len(original) / sr
    speech_duration = sum(
        seg["end"] - seg["start"]
        for seg in segments
    )

    if len(processed) > 0:
        noise = original[:len(processed)] - processed
        snr = 10 * np.log10(
            np.mean(processed ** 2) /
            (np.mean(noise ** 2) + 1e-9)
        )
        clipping_ratio = float(np.mean(np.abs(processed) > 0.99))
    else:
        snr = 0.0
        clipping_ratio = 0.0

    return {
        "duration_sec": round(duration, 2),
        "speech_ratio": round(speech_duration / max(duration, 1e-6), 3),
        "snr_db": round(float(snr), 2),
        "clipping_ratio": round(clipping_ratio, 6)
    }

# ===================== MAIN PIPELINE ===================== #

def preprocess(input_path):
    # Load & standardize
    audio, sr = load_and_standardize(input_path)

    # VAD
    speech_audio, segments = run_vad(audio, sr)

    # Noise reduction
    denoised = reduce_noise(speech_audio, sr)

    # Loudness normalization
    normalized = loudness_normalize(denoised, sr)

    # Save outputs
    sf.write("clean_audio.wav", normalized, sr)

    with open("speech_segments.json", "w") as f:
        json.dump(segments, f, indent=2)

    quality = compute_quality(audio, normalized, sr, segments)
    with open("quality.json", "w") as f:
        json.dump(quality, f, indent=2)

    print("✔ Audio preprocessing complete")

# ===================== RUN ===================== #

if __name__ == "__main__":
    preprocess("../data/CAR0001.mp3")
