"""
Compare Random Forest, CNN (log-mel) and LSTM (MFCC sequence) on the same
speaker/source-grouped stratified K-fold splits.

Expected folder layout (one folder per class, WAV files inside):
    data/
      real/            spk01_utt03.wav ...
      ai_generated/    spk01_utt03_rvc.wav ...
      voice_changer/   spk01_utt03_pitch.wav ...
      mimicry/         spk07_utt01.wav ...

GROUPING (important): the text before the first underscore in a filename is the
group id (e.g. "spk01"). All files sharing a group id stay on the SAME side of
every train/test split. Voice-changer and AI-generated files derived from a real
recording must share that recording's group id, otherwise test results leak.

Run:
    pip install librosa scikit-learn torch matplotlib numpy
    python train_compare.py --data data --folds 5 --epochs 30

Outputs (in --out, default results/): results.json, confusion_<model>.csv
Everything reported comes from held-out folds. No model selection is done on
test data (fixed epochs, last-epoch weights).
"""
import argparse
import glob
import json
import os
import re
import warnings

import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")
SR, DUR = 16000, 4.0
N_SAMPLES = int(SR * DUR)
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- features
def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) == 0:
        y = np.zeros(SR, dtype=np.float32)
    if len(y) < N_SAMPLES:  # tile (not zero-pad) so padding length can't leak the class
        y = np.tile(y, int(np.ceil(N_SAMPLES / len(y))))
    return y[:N_SAMPLES]


def tabular_features(y):
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    d = librosa.feature.delta(mfcc)
    cent = librosa.feature.spectral_centroid(y=y, sr=SR)
    bw = librosa.feature.spectral_bandwidth(y=y, sr=SR)
    roll = librosa.feature.spectral_rolloff(y=y, sr=SR)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=SR)
    parts = [mfcc, d, cent, bw, roll, zcr, rms]
    feats = np.concatenate([np.r_[p.mean(axis=1), p.std(axis=1)] for p in parts])
    return np.r_[feats, f0.mean(), f0.std()]


def mfcc_seq(y):  # (T, 40) for LSTM
    return librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40).T.astype(np.float32)


def log_mel(y):  # (1, 64, T) for CNN
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64)
    return librosa.power_to_db(m, ref=np.max)[None].astype(np.float32)


CLASSES = ["real", "ai_generated", "voice_changer", "mimicry"]
EXTS = ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.opus")


def group_id(cls, fname):
    """Map every file back to its SOURCE so derived files stay on one side."""
    stem = os.path.splitext(fname)[0]
    if cls == "voice_changer":
        stem = re.sub(r"^vc_", "", stem)
        stem = re.sub(r"_[+-]\d+(_sp[\d.]+)?$", "", stem)   # -> real file's name
    elif cls == "ai_generated":
        m = re.match(r"tts_sentence(\d+)_take\d+$", stem)   # Parler: group by sentence
        if m:
            stem = "parler_s" + m.group(1)
        else:                                                # inworld: group by voice
            m = re.match(r"inworld-tts-2_[^_]+__([^_]+)_", stem)
            stem = "inworld_" + (m.group(1) if m else stem)
    return stem


def build_dataset(root):
    paths, labels, groups = [], [], []
    for cls in CLASSES:  # fixed list: ignores real_originals/ and other folders
        files = sorted(p for e in EXTS for p in glob.glob(os.path.join(root, cls, e)))
        for p in files:
            paths.append(p)
            labels.append(cls)
            groups.append(group_id(cls, os.path.basename(p)))
    if not paths:
        raise SystemExit(f"No WAV files found under {root}")
    print(f"{len(paths)} files, classes: "
          f"{ {c: labels.count(c) for c in sorted(set(labels))} }, "
          f"{len(set(groups))} groups")
    X_tab, X_seq, X_mel = [], [], []
    for i, p in enumerate(paths, 1):
        y = load_audio(p)
        X_tab.append(tabular_features(y))
        X_seq.append(mfcc_seq(y))
        X_mel.append(log_mel(y))
        if i % 50 == 0:
            print(f"  features {i}/{len(paths)}")
    return (np.array(X_tab), np.array(X_seq), np.array(X_mel),
            np.array(labels), np.array(groups))


# ------------------------------------------------------------------- models
class CNN(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


class LSTM(nn.Module):
    def __init__(self, n_cls, n_in=40):
        super().__init__()
        self.rnn = nn.LSTM(n_in, 64, num_layers=2, batch_first=True,
                           bidirectional=True, dropout=0.3)
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.h(out.mean(dim=1))


def train_torch(make_model, Xtr, ytr, Xte, n_cls, epochs, norm_axes):
    torch.manual_seed(SEED)
    mu = Xtr.mean(axis=norm_axes, keepdims=True)
    sd = Xtr.std(axis=norm_axes, keepdims=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    model = make_model().to(DEVICE)
    counts = np.bincount(ytr, minlength=n_cls).astype(np.float32)
    w = torch.tensor(counts.sum() / (n_cls * np.maximum(counts, 1)), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    rng = np.random.RandomState(SEED)
    for _ in range(epochs):
        model.train()
        idx = rng.permutation(len(Xt))
        for s in range(0, len(idx), 16):
            b = idx[s:s + 16]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xt[b].to(DEVICE)), yt[b].to(DEVICE))
            loss.backward()
            opt.step()
    model.eval()
    Xe = torch.tensor(Xte, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for s in range(0, len(Xe), 64):
            out.append(model(Xe[s:s + 64].to(DEVICE)).argmax(1).cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X_tab, X_seq, X_mel, labels, groups = build_dataset(a.data)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    n_cls = len(le.classes_)
    names = list(le.classes_)

    cv = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=SEED)
    models = ["RandomForest", "CNN_logmel", "LSTM_mfcc"]
    fold_f1 = {m: [] for m in models}
    fold_acc = {m: [] for m in models}
    all_true = {m: [] for m in models}
    all_pred = {m: [] for m in models}

    for k, (tr, te) in enumerate(cv.split(X_tab, y, groups), 1):
        print(f"Fold {k}/{a.folds}: train={len(tr)} test={len(te)}")
        # sanity: no group appears on both sides
        assert not (set(groups[tr]) & set(groups[te])), "group leakage!"
        for nm, ix in (("train", tr), ("test", te)):
            c = {names[i]: int((y[ix] == i).sum()) for i in range(n_cls)}
            print(f"  {nm} class counts: {c}")
            if min(c.values()) == 0:
                print(f"  [warn] a class is missing from the {nm} split")

        sc = StandardScaler().fit(X_tab[tr])
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        rf.fit(sc.transform(X_tab[tr]), y[tr])
        preds = {"RandomForest": rf.predict(sc.transform(X_tab[te]))}
        preds["CNN_logmel"] = train_torch(lambda: CNN(n_cls), X_mel[tr], y[tr],
                                          X_mel[te], n_cls, a.epochs, (0, 2, 3))
        preds["LSTM_mfcc"] = train_torch(lambda: LSTM(n_cls), X_seq[tr], y[tr],
                                         X_seq[te], n_cls, a.epochs, (0, 1))
        for m in models:
            fold_f1[m].append(f1_score(y[te], preds[m], average="macro"))
            fold_acc[m].append(accuracy_score(y[te], preds[m]))
            all_true[m].extend(y[te])
            all_pred[m].extend(preds[m])
            print(f"  {m:13s} acc={fold_acc[m][-1]:.3f} macroF1={fold_f1[m][-1]:.3f}")

    summary = {}
    for m in models:
        cm = confusion_matrix(all_true[m], all_pred[m], labels=range(n_cls))
        np.savetxt(os.path.join(a.out, f"confusion_{m}.csv"), cm, fmt="%d",
                   delimiter=",", header=",".join(names), comments="")
        summary[m] = {
            "accuracy_mean": float(np.mean(fold_acc[m])),
            "accuracy_std": float(np.std(fold_acc[m])),
            "macro_f1_mean": float(np.mean(fold_f1[m])),
            "macro_f1_std": float(np.std(fold_f1[m])),
            "per_class_f1_pooled": dict(zip(
                names, f1_score(all_true[m], all_pred[m], average=None,
                                labels=range(n_cls)).round(3).tolist())),
        }
    summary["classes"] = names
    summary["folds"] = a.folds
    summary["epochs"] = a.epochs
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Mean +/- std over folds (held-out data only) ===")
    for m in models:
        s = summary[m]
        print(f"{m:13s} acc {s['accuracy_mean']:.3f}+/-{s['accuracy_std']:.3f}  "
              f"macroF1 {s['macro_f1_mean']:.3f}+/-{s['macro_f1_std']:.3f}")


if __name__ == "__main__":
    main()
