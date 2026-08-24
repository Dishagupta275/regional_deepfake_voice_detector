"""
app.py

Streamlit demo: upload an audio clip, get a prediction across
real / ai_generated / voice_changer / mimicry, with class probabilities.

Run:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import librosa
import streamlit as st

from extract_features import extract_features_from_file, N_MFCC

MODELS_DIR = "models"


@st.cache_resource
def load_artifacts():
    clf = joblib.load(os.path.join(MODELS_DIR, "classifier.joblib"))
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    return clf, le, scaler


def main():
    st.set_page_config(page_title="Regional Language Voice Manipulation Detector", layout="centered")
    st.title("🎙️ Voice Manipulation Detector")
    st.caption("Detects: Real speech · AI-generated (TTS/cloned) · Voice-changer altered · Human mimicry")
    st.caption("Prototype — Telugu / Hindi focused, trained on team-collected + public corpus audio")

    if not os.path.exists(os.path.join(MODELS_DIR, "classifier.joblib")):
        st.warning("No trained model found yet. Run `train_model.py` after populating `data/` and "
                    "running `extract_features.py`.")
        return

    clf, le, scaler = load_artifacts()

    uploaded = st.file_uploader("Upload a .wav / .mp3 / .flac clip", type=["wav", "mp3", "flac"])

    if uploaded is not None:
        temp_path = "temp_upload.wav"
        with open(temp_path, "wb") as f:
            f.write(uploaded.getbuffer())

        st.audio(uploaded)

        with st.spinner("Extracting features and classifying..."):
            feats = extract_features_from_file(temp_path)
            if feats is None:
                st.error("Clip too short (needs to be at least 0.5s).")
                os.remove(temp_path)
                return

            X = pd.DataFrame([feats])
            X_s = scaler.transform(X)
            pred = clf.predict(X_s)[0]
            proba = clf.predict_proba(X_s)[0]
            label = le.inverse_transform([pred])[0]

        os.remove(temp_path)

        st.subheader(f"Prediction: `{label}`")
        prob_df = pd.DataFrame({"class": le.classes_, "probability": proba}).sort_values(
            "probability", ascending=False
        )
        st.bar_chart(prob_df.set_index("class"))

        if label != "real":
            st.info(
                "⚠️ This clip shows signs of manipulation. If this arrived in a call "
                "claiming to be a family member/authority figure asking for money or "
                "urgent action, verify through another channel before acting."
            )


if __name__ == "__main__":
    main()
