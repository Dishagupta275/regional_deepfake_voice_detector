"""
extract_features.py

Walks through data/<class_name>/*.wav and extracts a feature vector per file:
- MFCCs (mean + std across time)
- Log-Mel spectrogram (mean + std across time)
- Spectral centroid, bandwidth, rolloff, zero-crossing rate
- Chroma STFT

Language-agnostic: works the same for Telugu, Hindi, English audio,
since it operates on the raw signal, not on text/phonemes.

Classes expected (folder names under data/):
    real/           -> genuine human speech
    ai_generated/    -> TTS / voice-cloned speech (e.g. Indic Parler-TTS, Indic-TTS)
    voice_changer/   -> pitch-shifted / formant-shifted speech (mobile voice-changer apps)
    mimicry/         -> human-to-human vocal impersonation

Usage:
    python extract_features.py
Output:
    features/dataset.csv
"""

import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

DATA_DIR = "data"
OUT_PATH = os.path.join("features", "dataset.csv")
SAMPLE_RATE = 16000
N_MFCC = 40
CLASSES = ["real", "ai_generated", "voice_changer", "mimicry"]


def extract_features_from_file(path):
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(y) < sr * 0.5:  # skip clips shorter than 0.5s
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    log_mel = librosa.power_to_db(mel)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    feats = {}
    for i in range(N_MFCC):
        feats[f"mfcc_{i}_mean"] = np.mean(mfcc[i])
        feats[f"mfcc_{i}_std"] = np.std(mfcc[i])

    feats["logmel_mean"] = np.mean(log_mel)
    feats["logmel_std"] = np.std(log_mel)
    feats["centroid_mean"] = np.mean(centroid)
    feats["bandwidth_mean"] = np.mean(bandwidth)
    feats["rolloff_mean"] = np.mean(rolloff)
    feats["zcr_mean"] = np.mean(zcr)
    feats["chroma_mean"] = np.mean(chroma)

    return feats


def main():
    rows = []
    for label in CLASSES:
        folder = os.path.join(DATA_DIR, label)
        if not os.path.isdir(folder):
            print(f"[warn] missing folder: {folder} (skipping)")
            continue
        files = [f for f in os.listdir(folder) if f.lower().endswith((".wav", ".flac", ".mp3", ".ogg", ".mp4", ".m4a", ".opus"))]
        print(f"[{label}] {len(files)} files")
        for fname in tqdm(files, desc=label):
            fpath = os.path.join(folder, fname)
            try:
                feats = extract_features_from_file(fpath)
                if feats is None:
                    continue
                feats["label"] = label
                feats["filename"] = fname
                rows.append(feats)
            except Exception as e:
                print(f"[error] {fpath}: {e}")

    if not rows:
        print("No data found. Populate data/<class>/ folders with .wav files first.")
        return

    df = pd.DataFrame(rows)
    os.makedirs("features", exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows -> {OUT_PATH}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
