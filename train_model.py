"""
train_model.py

Trains a multi-class classifier on features/dataset.csv
Classes: real / ai_generated / voice_changer / mimicry

Uses a RandomForest baseline (fast, interpretable, works well on small
datasets -- good for a prototype/demo before moving to a fine-tuned
Wav2Vec2/Whisper model for the final report).

Usage:
    python train_model.py
Output:
    models/classifier.joblib
    models/label_encoder.joblib
    models/scaler.joblib
    Prints classification report + confusion matrix
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

FEATURES_PATH = os.path.join("features", "dataset.csv")
MODELS_DIR = "models"


def main():
    if not os.path.exists(FEATURES_PATH):
        print(f"[error] {FEATURES_PATH} not found. Run extract_features.py first.")
        return

    df = pd.read_csv(FEATURES_PATH)
    if df["label"].nunique() < 2:
        print("[error] need at least 2 classes with data to train. "
              "Populate more of the data/<class>/ folders.")
        return

    X = df.drop(columns=["label", "filename"])
    y = df["label"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=42, class_weight="balanced"
    )
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    os.makedirs(MODELS_DIR, exist_ok=True)
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"))
    print(f"Confusion matrix saved -> {MODELS_DIR}/confusion_matrix.png")

    joblib.dump(clf, os.path.join(MODELS_DIR, "classifier.joblib"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    print(f"Model + encoder + scaler saved -> {MODELS_DIR}/")

    # Feature importance (useful for the explainability / XAI section)
    importances = pd.Series(clf.feature_importances_, index=X.columns)
    top10 = importances.sort_values(ascending=False).head(10)
    print("\nTop 10 most important features:")
    print(top10)


if __name__ == "__main__":
    main()
