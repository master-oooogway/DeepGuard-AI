from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np

from ml.src.data.audio_features import extract_audio_features

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "ml/models/audio/audio_detector.joblib"


@lru_cache(maxsize=1)
def load_audio_model():
    return joblib.load(MODEL_PATH)


def predict_audio(path):
    features = extract_audio_features(path)

    if not np.isfinite(features).all():
        raise ValueError("Invalid audio features.")

    model = load_audio_model()

    probabilities = model.predict_proba(
        features.reshape(1, -1)
    )[0]

    scores = dict(zip(model.classes_, probabilities))

    real = float(scores[0])
    fake = float(scores[1])

    if fake >= 0.65:
        assessment = "FAKE"
    elif real >= 0.65:
        assessment = "REAL"
    else:
        assessment = "UNCERTAIN"

    return {
        "assessment": assessment,
        "confidence": max(real, fake),
        "real_probability": real,
        "fake_probability": fake,
        "model": "RandomForest-MFCC",
        "experimental": True
    }
