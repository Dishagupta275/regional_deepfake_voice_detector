import os
import json
import shutil
import tempfile

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from matplotlib.patches import Patch

from extract_features import extract_features_from_file
from convert_to_wav import convert_to_wav


MODELS_DIR = "models"
SAMPLE_RATE = 16000
WINDOW_SEC = 3.0       # length of each analysis window
MIN_WINDOW_SEC = 0.5   # shorter pieces are skipped (feature extractor needs >= 0.5 s)

FRIENDLY_LABELS = {
    "real": "Real Speech",
    "ai_generated": "AI-Generated / Cloned",
    "voice_changer": "Voice-Changer Altered",
    "mimicry": "Human Mimicry",
}

EXPLANATIONS = {
    "real": "The model predicts that this audio is most likely natural human speech.",
    "ai_generated": "The model detected acoustic patterns associated with AI-generated or cloned speech.",
    "voice_changer": "The model detected acoustic patterns associated with voice modification.",
    "mimicry": "The model detected acoustic patterns that may indicate human voice mimicry.",
}

RESULTS_DIRS = [
    ("Original audio", "results_raw"),
    ("WhatsApp-style (codec-compressed) audio", "results_codec"),
]

MODEL_NAMES = {
    "RandomForest": "Random Forest (MFCC + spectral features)",
    "CNN_logmel": "CNN (log-mel spectrogram)",
    "LSTM_mfcc": "LSTM (MFCC sequence)",
}

COLORS = {
    "real": "#2e9e5b",
    "ai_generated": "#d64545",
    "voice_changer": "#e0a030",
    "mimicry": "#4a7fd4",
}


@st.cache_resource
def load_artifacts():
    clf = joblib.load(os.path.join(MODELS_DIR, "classifier.joblib"))
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    return clf, le, scaler


def load_model_info():
    """Optional models/model_info.json with real, measured numbers, e.g.
    {"model": "Random Forest", "dataset_size": 172, "accuracy": "91%",
     "features": "MFCC + Log-Mel + spectral"}"""
    path = os.path.join(MODELS_DIR, "model_info.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_comparison():
    """Read the offline CNN / LSTM / Random Forest comparison written by train_compare.py."""
    found = []
    for title, folder in RESULTS_DIRS:
        path = os.path.join(folder, "results.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                found.append((title, json.load(f)))
    return found


def comparison_table(res):
    rows = ["| Model | Accuracy | Macro-F1 |", "|---|---|---|"]
    for key, name in MODEL_NAMES.items():
        if key in res:
            m = res[key]
            rows.append(
                f"| {name} | {m['accuracy_mean'] * 100:.1f}% ± {m['accuracy_std'] * 100:.1f} "
                f"| {m['macro_f1_mean'] * 100:.1f}% ± {m['macro_f1_std'] * 100:.1f} |"
            )
    return "\n".join(rows)


def classify_windows(wav_path, clf, le, scaler):
    """Split audio into ~3 s windows and classify each one.
    Returns (spans, proba, total_seconds) or None if nothing was usable."""
    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    total = len(y) / sr
    win = int(WINDOW_SEC * sr)
    min_len = int(MIN_WINDOW_SEC * sr)

    spans, feats_list = [], []
    tmp_dir = tempfile.mkdtemp()
    try:
        start = 0
        while start < len(y):
            seg = y[start:start + win]
            if len(seg) >= min_len:
                p = os.path.join(tmp_dir, f"w{start}.wav")
                sf.write(p, seg, sr)
                feats = extract_features_from_file(p)
                if feats is not None:
                    feats_list.append(feats)
                    spans.append((start / sr, (start + len(seg)) / sr))
            start += win
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not feats_list:
        return None

    X = pd.DataFrame(feats_list)
    proba = clf.predict_proba(scaler.transform(X))
    return spans, proba, total


def plot_timeline(spans, window_labels, total):
    fig, ax = plt.subplots(figsize=(7, 1.6))
    for (s, e), lab in zip(spans, window_labels):
        ax.barh(0, e - s, left=s, color=COLORS.get(lab, "#888888"), edgecolor="white")
    ax.set_xlim(0, total)
    ax.set_yticks([])
    ax.set_xlabel("Time (s)")
    handles = [Patch(color=COLORS.get(l, "#888888"), label=FRIENDLY_LABELS.get(l, l))
               for l in sorted(set(window_labels))]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=max(len(handles), 1), frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_confidence(classes, probs):
    order = np.argsort(probs)[::-1]
    names = [FRIENDLY_LABELS.get(classes[i], classes[i]) for i in order]
    vals = [probs[i] * 100 for i in order]
    fig, ax = plt.subplots(figsize=(6, 0.8 + 0.5 * len(names)))
    ax.barh(names, vals, color=[COLORS.get(classes[i], "#888888") for i in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(
        page_title="Telugu Voice Manipulation Detector",
        page_icon="🎙️",
        layout="centered",
    )

    st.title("🎙️ Voice Manipulation Detector")
    st.markdown(
        """
        **Detecting manipulated and AI-generated speech in regional languages**

        Upload a clip, press play, and see how each ~3-second part of it is classified.
        """
    )
    st.divider()

    if not os.path.exists(os.path.join(MODELS_DIR, "classifier.joblib")):
        st.warning("No trained model found. Please run train_model.py first.")
        return

    clf, le, scaler = load_artifacts()

    uploaded = st.file_uploader(
        "Upload an audio clip",
        type=["wav", "mp3", "flac", "m4a", "aac", "ogg", "wma"],
        help="Supported formats: WAV, MP3, FLAC, M4A, AAC, OGG and WMA.",
    )
    if uploaded is None:
        return

    file_extension = os.path.splitext(uploaded.name)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        temp_file.write(uploaded.getbuffer())
        original_temp_path = temp_file.name

    temp_path = None
    try:
        st.subheader("Uploaded Audio")
        st.audio(uploaded)

        with st.spinner("Preparing audio..."):
            if file_extension.lower() == ".wav":
                temp_path = original_temp_path
            else:
                temp_path = os.path.splitext(original_temp_path)[0] + "_converted.wav"
                convert_to_wav(original_temp_path, temp_path)

        with st.spinner("Analyzing audio..."):
            result = classify_windows(temp_path, clf, le, scaler)

        if result is None:
            st.error("Audio clip is too short. Please upload at least 0.5 seconds of audio.")
            return

        spans, proba, total = result
        classes = list(le.classes_)
        durations = np.array([e - s for s, e in spans])
        overall = np.average(proba, axis=0, weights=durations)
        top_idx = int(np.argmax(overall))
        label = classes[top_idx]
        window_labels = [classes[i] for i in np.argmax(proba, axis=1)]

        # ---------------- Timeline ----------------
        st.divider()
        st.subheader("Timeline")
        st.caption(
            f"The clip is split into ~{int(WINDOW_SEC)}-second windows and each one is "
            "classified separately. Compare the colours with the player above."
        )
        fig = plot_timeline(spans, window_labels, total)
        st.pyplot(fig)
        plt.close(fig)

        rows = ["| Time | Prediction | Confidence |", "|---|---|---|"]
        for (s, e), p, lab in zip(spans, proba, window_labels):
            rows.append(
                f"| {s:.1f}s – {e:.1f}s | {FRIENDLY_LABELS.get(lab, lab)} | {p.max() * 100:.1f}% |"
            )
        st.markdown("\n".join(rows))

        # ---------------- Overall result ----------------
        st.divider()
        st.subheader("Overall Result")
        msg = f"Prediction: {FRIENDLY_LABELS.get(label, label).upper()}"
        if label == "real":
            st.success(msg)
        elif label == "ai_generated":
            st.error(msg)
        elif label == "voice_changer":
            st.warning(msg)
        else:
            st.info(msg)
        st.write(EXPLANATIONS.get(label, "The audio has been classified based on its acoustic features."))
        st.caption("Overall result = average of the window predictions, weighted by window length.")

        # ---------------- Confidence ----------------
        st.divider()
        st.subheader("Prediction Confidence")
        fig2 = plot_confidence(classes, overall)
        st.pyplot(fig2)
        plt.close(fig2)
        st.metric("Highest Prediction Confidence", f"{overall[top_idx] * 100:.2f}%")

        # ---------------- Model information ----------------
        st.divider()
        st.subheader("Model Information")
        info = load_model_info()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Classification Model", info.get("model", type(clf).__name__))
            st.metric("Feature Extraction", info.get("features", "MFCC + spectral features"))
        with col2:
            st.metric("Dataset Size", str(info.get("dataset_size", "—")))
            st.metric("Test Accuracy", str(info.get("accuracy", "—")))

        comparison = load_comparison()
        if comparison:
            with st.expander("Model comparison: Random Forest vs CNN vs LSTM"):
                for title, res in comparison:
                    st.markdown(f"**{title}**")
                    st.markdown(comparison_table(res))
                    st.caption(
                        f"{res.get('folds', '?')}-fold cross-validation grouped by source recording, "
                        f"{res.get('epochs', '?')} epochs, classes: {', '.join(res.get('classes', []))}. "
                        "± is the standard deviation across folds."
                    )
                st.caption(
                    "The predictions above come from the Random Forest. The CNN and LSTM "
                    "were evaluated offline for comparison."
                )

        st.divider()
        st.caption(
            "⚠️ Prototype limitation: This model is trained on a limited Telugu-focused "
            "dataset and should be treated as an experimental detection tool rather than "
            "a definitive forensic system."
        )

    except Exception as e:
        st.error(f"Unable to process this audio file: {e}")
        st.info("For formats such as M4A, AAC, WMA, or OGG, make sure FFmpeg is installed correctly.")

    finally:
        if original_temp_path and os.path.exists(original_temp_path):
            os.remove(original_temp_path)
        if temp_path and temp_path != original_temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    main()
