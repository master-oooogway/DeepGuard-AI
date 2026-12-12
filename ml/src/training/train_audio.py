import sys
import json
from pathlib import Path

import numpy as np
import joblib

from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from ml.src.data.audio_features import extract_audio_features

DATA = ROOT / "data/raw/audio_v1/train"
OUT = ROOT / "ml/models/audio"
OUT.mkdir(parents=True, exist_ok=True)

X, y = [], []
failed = 0

for category, label in [("real", 0), ("fake", 1)]:
    files = sorted(p for p in (DATA / category).rglob("*") if p.is_file())

    for path in tqdm(files, desc=category):
        try:
            features = extract_audio_features(path)

            if not np.isfinite(features).all():
                raise ValueError("Invalid features")

            X.append(features)
            y.append(label)

        except Exception:
            failed += 1

X = np.asarray(X)
y = np.asarray(y)

print("Usable samples:", len(y))
print("Failed samples:", failed)
print("Class counts:", np.bincount(y))

if len(np.unique(y)) != 2 or min(np.bincount(y)) < 20:
    raise RuntimeError("Insufficient usable samples.")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

def evaluate(features, labels):
    pred = model.predict(features)

    return {
        "samples": len(labels),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "confusion_matrix": confusion_matrix(labels, pred).tolist(),
        "report": classification_report(
            labels,
            pred,
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            output_dict=True,
            zero_division=0
        )
    }

metrics = {
    "model": "RandomForest-MFCC",
    "dataset": "ASVspoof_2021_DF_Balanced_Normalized",
    "evaluation": "Internal stratified sample split",
    "features": int(X.shape[1]),
    "failed_samples": failed,
    "train": evaluate(X_train, y_train),
    "validation": evaluate(X_val, y_val),
    "test": evaluate(X_test, y_test)
}

joblib.dump(model, OUT / "audio_detector.joblib")

(OUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8"
)

print(json.dumps(metrics, indent=2))
print("Audio model saved successfully.")
