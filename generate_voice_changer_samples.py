"""
generate_voice_changer_samples.py
Simulates mobile voice-changer apps by applying pitch-shift / speed
distortion to files in data/real/, saving results into data/voice_changer/.
This is language-independent -- it just needs data/real/ populated first
(with Telugu, Hindi, or any language recordings).

Generates a FIXED set of variants per real file (not one random pick),
so your voice-changer class has enough samples to actually train on.

Usage:
    python generate_voice_changer_samples.py
"""

import os
import librosa
import soundfile as sf

SRC_DIR = os.path.join("data", "real")
DST_DIR = os.path.join("data", "voice_changer")
SAMPLE_RATE = 16000

# Fixed set of (pitch_shift_semitones, speed_factor) variants applied to
# EVERY real file -- predictable, repeatable, and gives you 9x your real
# clip count in this class.
VARIANTS = [
    (-6, None), (-4, None), (-2, None),
    (2, None), (4, None), (6, None), (8, None),
    (-4, 0.95), (4, 1.05),
]

def transform(y, sr, n_steps, speed=None):
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    if speed is not None:
        y_shifted = librosa.effects.time_stretch(y_shifted, rate=speed)
    return y_shifted

def main():
    os.makedirs(DST_DIR, exist_ok=True)
    if not os.path.isdir(SRC_DIR):
        print(f"[error] {SRC_DIR} not found. Populate data/real/ first.")
        return

    files = [f for f in os.listdir(SRC_DIR)
             if f.lower().endswith((".wav", ".flac", ".mp3", ".ogg", ".mp4", ".m4a", ".opus"))]
    if not files:
        print(f"[warn] no audio files found in {SRC_DIR}")
        return

    count = 0
    for fname in files:
        y, sr = librosa.load(os.path.join(SRC_DIR, fname), sr=SAMPLE_RATE, mono=True)
        base = fname.rsplit('.', 1)[0]
        for n_steps, speed in VARIANTS:
            y_out = transform(y, sr, n_steps, speed)
            tag = f"{n_steps:+d}" + (f"_sp{speed}" if speed else "")
            out_name = f"vc_{base}_{tag}.wav"
            sf.write(os.path.join(DST_DIR, out_name), y_out, sr)
            count += 1

    print(f"Generated {count} voice-changer samples from {len(files)} real files -> {DST_DIR}")

if __name__ == "__main__":
    main()
