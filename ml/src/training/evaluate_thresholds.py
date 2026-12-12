import torch
import numpy as np
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.metrics import confusion_matrix
from train_v3 import Faces

ROOT = Path(__file__).resolve().parents[3]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = Faces("val")
loader = DataLoader(dataset, batch_size=32, shuffle=False)

for version in ["v2", "v3", "v5"]:
    model = models.efficientnet_b0(weights=None)

    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.classifier[1].in_features, 2)
    )

    checkpoint = ROOT / "ml/models" / version / "deepguard_efficientnet_b0.pth"

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )["model_state_dict"]
    )

    model.to(DEVICE).eval()

    actual = []
    scores = []

    with torch.inference_mode():
        for x, y in loader:
            output = model(x.to(DEVICE))
            probability = torch.softmax(output, dim=1)[:, 1]
            scores.extend(probability.cpu().tolist())
            actual.extend(y.tolist())

    actual = np.array(actual)
    scores = np.array(scores)

    results = []

    for threshold in np.arange(0.10, 0.91, 0.05):
        predicted = (scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": round(float(threshold), 2),
            "balanced": balanced_accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro"),
            "real_recall": tn / (tn + fp),
            "fake_recall": tp / (tp + fn)
        })

    results.sort(
        key=lambda r: (r["balanced"], r["macro_f1"]),
        reverse=True
    )

    print("\nMODEL:", version.upper())
    print("Top 5 validation thresholds:")

    for r in results[:5]:
        print(
            f"Threshold={r['threshold']:.2f} | "
            f"Balanced={r['balanced']:.2%} | "
            f"Real={r['real_recall']:.2%} | "
            f"Fake={r['fake_recall']:.2%} | "
            f"Macro F1={r['macro_f1']:.2%}"
        )

    print("\nCurrent uncertainty policy:")

    for label, mask in [
        ("REAL", actual == 0),
        ("FAKE", actual == 1)
    ]:
        p = scores[mask]
        print(
            f"Actual {label}: "
            f"REAL={np.mean(p <= 0.35):.2%} | "
            f"UNCERTAIN={np.mean((p > 0.35) & (p < 0.65)):.2%} | "
            f"FAKE={np.mean(p >= 0.65):.2%}"
        )
