import os
import tempfile
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt 
from extract_features import extract_features_from_file
from convert_to_wav import convert_to_wav


MODELS_DIR = "models"


@st.cache_resource
def load_artifacts():

    clf = joblib.load(
        os.path.join(MODELS_DIR, "classifier.joblib")
    )

    le = joblib.load(
        os.path.join(MODELS_DIR, "label_encoder.joblib")
    )

    scaler = joblib.load(
        os.path.join(MODELS_DIR, "scaler.joblib")
    )

    return clf, le, scaler


def main():

    # --------------------------------------------------
    # PAGE CONFIG
    # --------------------------------------------------

    st.set_page_config(
        page_title="Telugu Voice Manipulation Detector",
        page_icon="🎙️",
        layout="centered"
    )

    # --------------------------------------------------
    # HEADER
    # --------------------------------------------------

    st.title("🎙️ Voice Manipulation Detector")

    st.markdown(
        """
        **Detecting manipulated and AI-generated speech in regional languages**

        This prototype analyzes an uploaded audio clip and classifies it as:

        **Real Speech · AI-Generated / Cloned Voice · Voice-Changer Altered**
        """
    )

    st.divider()

    # --------------------------------------------------
    # CHECK MODEL
    # --------------------------------------------------

    if not os.path.exists(
        os.path.join(MODELS_DIR, "classifier.joblib")
    ):
        st.warning(
            "No trained model found. "
            "Please run train_model.py first."
        )
        return

    clf, le, scaler = load_artifacts()

    # --------------------------------------------------
    # AUDIO UPLOAD
    # --------------------------------------------------

    uploaded = st.file_uploader(
        "Upload an audio clip",
        type=[
            "wav",
            "mp3",
            "flac",
            "m4a",
            "aac",
            "ogg",
            "wma"
        ],
        help=(
            "Supported formats: WAV, MP3, FLAC, "
            "M4A, AAC, OGG and WMA."
        )
    )

    if uploaded is None:
        return

    # --------------------------------------------------
    # CREATE TEMPORARY ORIGINAL FILE
    # --------------------------------------------------

    file_extension = os.path.splitext(uploaded.name)[1]

    if file_extension == "":
        file_extension = ".wav"

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=file_extension
    ) as temp_file:

        temp_file.write(uploaded.getbuffer())

        original_temp_path = temp_file.name

    temp_path = None

    try:

        # --------------------------------------------------
        # DISPLAY AUDIO
        # --------------------------------------------------

        st.subheader("Uploaded Audio")

        st.audio(uploaded)

        st.divider()

        # --------------------------------------------------
        # CONVERT TO WAV
        # --------------------------------------------------

        with st.spinner("Preparing audio..."):

            # If already WAV, use it directly
            if file_extension.lower() == ".wav":

                temp_path = original_temp_path

            else:

                temp_path = (
                    os.path.splitext(original_temp_path)[0]
                    + "_converted.wav"
                )

                convert_to_wav(
                    original_temp_path,
                    temp_path
                )

        # --------------------------------------------------
        # FEATURE EXTRACTION + PREDICTION
        # --------------------------------------------------

        with st.spinner("Analyzing audio..."):

            feats = extract_features_from_file(temp_path)

            if feats is None:

                st.error(
                    "Audio clip is too short. "
                    "Please upload at least 0.5 seconds of audio."
                )

                return

            X = pd.DataFrame([feats])

            X_s = scaler.transform(X)

            pred = clf.predict(X_s)[0]

            proba = clf.predict_proba(X_s)[0]

            label = le.inverse_transform([pred])[0]

        # --------------------------------------------------
        # FRIENDLY LABELS
        # --------------------------------------------------

        label_map = {

            "real":
                "REAL SPEECH",

            "ai_generated":
                "AI-GENERATED / CLONED VOICE",

            "voice_changer":
                "VOICE-CHANGER ALTERED",

            "mimicry":
                "HUMAN MIMICRY"
        }

        explanation_map = {

            "real":
                "The model predicts that this audio is most likely natural human speech.",

            "ai_generated":
                "The model detected acoustic patterns associated with AI-generated or cloned speech.",

            "voice_changer":
                "The model detected acoustic patterns associated with voice modification.",

            "mimicry":
                "The model detected acoustic patterns that may indicate human voice mimicry."
        }

        friendly_label = label_map.get(
            label,
            label.upper()
        )

        explanation = explanation_map.get(
            label,
            "The audio has been classified based on its acoustic features."
        )

        # --------------------------------------------------
        # DETECTION RESULT
        # --------------------------------------------------

        st.subheader("Detection Result")

        if label == "real":

            st.success(
                f"Prediction: {friendly_label}"
            )

        elif label == "ai_generated":

            st.error(
                f"Prediction: {friendly_label}"
            )

        elif label == "voice_changer":

            st.warning(
                f"Prediction: {friendly_label}"
            )

        else:

            st.info(
                f"Prediction: {friendly_label}"
            )

        st.write(explanation)

        # --------------------------------------------------
        # CONFIDENCE
        # --------------------------------------------------

        highest_confidence = float(
            np.max(proba)
        ) * 100

        st.divider()

        st.subheader("Prediction Confidence")

        prob_df = pd.DataFrame({
            "class": le.classes_,
            "probability": proba
        })

        friendly_classes = {

            "real":
                "Real Speech",

            "ai_generated":
                "AI-Generated",

            "voice_changer":
                "Voice-Changer",

            "mimicry":
                "Human Mimicry"
        }

        prob_df["class"] = prob_df["class"].map(
            friendly_classes
        )

        prob_df = prob_df.sort_values(
            "probability",
            ascending=False
        )

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(prob_df["class"], prob_df["probability"] * 100)
        ax.invert_yaxis()
        ax.set_xlabel("Probability (%)")
        ax.set_xlim(0, 100)
        st.pyplot(fig)
        plt.close(fig)

        st.metric(
            "Highest Prediction Confidence",
            f"{highest_confidence:.2f}%"
        )

        # --------------------------------------------------
        # MODEL INFORMATION
        # --------------------------------------------------

        st.divider()

        st.subheader("Model Information")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Classification Model",
                "Random Forest"
            )

            st.metric(
                "Feature Extraction",
                "MFCC + Log-Mel"
            )

        with col2:

            st.metric(
                "Dataset Size",
                "171 Samples"
            )

            st.metric(
                "Test Accuracy",
                "94%"
            )

        # --------------------------------------------------
        # DISCLAIMER
        # --------------------------------------------------

        st.divider()

        st.caption(
            "⚠️ Prototype limitation: This model is trained on a "
            "limited Telugu-focused dataset and should be treated as "
            "an experimental detection tool rather than a definitive "
            "forensic system."
        )

    except Exception as e:

        st.error(
            f"Unable to process this audio file: {e}"
        )

        st.info(
            "For formats such as M4A, AAC, WMA, or OGG, "
            "make sure FFmpeg is installed correctly."
        )

    finally:

        # --------------------------------------------------
        # CLEAN UP TEMPORARY FILES
        # --------------------------------------------------

        if (
            original_temp_path
            and os.path.exists(original_temp_path)
        ):
            os.remove(original_temp_path)

        # Don't delete twice if WAV was used directly
        if (
            temp_path
            and temp_path != original_temp_path
            and os.path.exists(temp_path)
        ):
            os.remove(temp_path)


if __name__ == "__main__":
    main()