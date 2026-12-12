from pathlib import Path
from collections import Counter
import json

from ml.src.inference.video_predict import predict_video

ROOT = Path.cwd()
TEST = ROOT / "data/processed/faces_v2/test"
RAW = ROOT / "data/raw/faceforensics"

results = []

for category in sorted(TEST.iterdir()):
    if not category.is_dir():
        continue

    actual = "REAL" if category.name == "original" else "FAKE"

    if actual == "REAL":
        folder = RAW / "original_sequences/youtube/c23/videos"
    else:
        folder = RAW / "manipulated_sequences" / category.name / "c23/videos"

    for video in sorted(category.iterdir()):
        if not video.is_dir():
            continue

        path = folder / (video.name + ".mp4")

        if not path.exists():
            print("MISSING:", path)
            results.append({
                "video": video.name,
                "category": category.name,
                "actual": actual,
                "predicted": "MISSING"
            })
            continue

        try:
            result = predict_video(path)

            row = {
                "video": video.name,
                "category": category.name,
                "actual": actual,
                "predicted": result["assessment"],
                "fake_score": result["fake_probability"],
                "frames": result["frames_analyzed"]
            }

        except Exception as exc:
            row = {
                "video": video.name,
                "category": category.name,
                "actual": actual,
                "predicted": "ERROR",
                "error": str(exc)
            }

        results.append(row)

        print(
            category.name,
            video.name,
            actual,
            "->",
            row["predicted"],
            round(row.get("fake_score", 0), 4),
            flush=True
        )

print("\nFINAL VIDEO RESULTS")

for label in ["REAL", "FAKE"]:
    rows = [r for r in results if r["actual"] == label]
    print(label, "Total:", len(rows))
    print(dict(Counter(r["predicted"] for r in rows)))

correct = sum(r["actual"] == r["predicted"] for r in results)
uncertain = sum(r["predicted"] == "UNCERTAIN" for r in results)
errors = sum(r["predicted"] in {"ERROR", "MISSING"} for r in results)
incorrect = len(results) - correct - uncertain - errors

print("\nTotal:", len(results))
print("Correct:", correct)
print("Incorrect:", incorrect)
print("Uncertain:", uncertain)
print("Errors:", errors)

out = ROOT / "ml/models/v3/video_metrics.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("Results saved:", out)
