import torch
import numpy as np
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from train_v3 import Faces

ROOT = Path(__file__).resolve().parents[3]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

loader = DataLoader(Faces("val"), batch_size=32, shuffle=False)

for version in ["v2", "v3", "v5"]:
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.classifier[1].in_features, 2)
    )

    path = ROOT / "ml/models" / version / "deepguard_efficientnet_b0.pth"

    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    )

    model.to(DEVICE).eval()

    actual, scores = [], []

    with torch.inference_mode():
        for x, y in loader:
            p = torch.softmax(model(x.to(DEVICE)), dim=1)[:, 1]
            scores.extend(p.cpu().tolist())
            actual.extend(y.tolist())

    actual = np.array(actual)
    scores = np.array(scores)

    real = scores[actual == 0]
    fake = scores[actual == 1]

    results = []

    for low in np.arange(0.20, 0.71, 0.05):
        for high in np.arange(0.40, 0.96, 0.05):
            if high <= low:
                continue

            rr = np.mean(real <= low)
            fr = np.mean(fake >= high)
            fp = np.mean(real >= high)
            fn = np.mean(fake <= low)

            coverage = (rr + fr + fp + fn) / 2
            correct = (rr + fr) / 2

            results.append({
                "low": low,
                "high": high,
                "rr": rr,
                "fr": fr,
                "fp": fp,
                "fn": fn,
                "coverage": coverage,
                "correct": correct
            })

    print("\nMODEL:", version.upper())

    eligible = [
        r for r in results
        if r["fp"] <= 0.25
        and r["fn"] <= 0.15
        and r["coverage"] >= 0.60
    ]

    eligible.sort(key=lambda r: r["correct"], reverse=True)

    if not eligible:
        print("No policy satisfies all constraints.")
        continue

    for r in eligible[:5]:
        print(
            f"REAL <= {r['low']:.2f} | "
            f"FAKE >= {r['high']:.2f} | "
            f"Real recall={r['rr']:.2%} | "
            f"Fake recall={r['fr']:.2%} | "
            f"False positive={r['fp']:.2%} | "
            f"False negative={r['fn']:.2%} | "
            f"Balanced coverage={r['coverage']:.2%} | "
            f"Balanced correct={r['correct']:.2%}"
        )
