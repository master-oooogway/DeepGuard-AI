from pathlib import Path
import json
import numpy as np

from ml.src.inference import video_predict as vp

ROOT = Path.cwd()
DATA = ROOT / "data/processed/faces_v2/val"
RAW = ROOT / "data/raw/faceforensics"

records = []

original_mean = vp.np.mean

for category in sorted(DATA.iterdir()):
    if not category.is_dir():
        continue

    actual = 0 if category.name == "original" else 1

    if actual == 0:
        folder = RAW / "original_sequences/youtube/c23/videos"
    else:
        folder = RAW / "manipulated_sequences" / category.name / "c23/videos"

    for video in sorted(category.iterdir()):
        if not video.is_dir():
            continue

        path = folder / (video.name + ".mp4")
        captured = []

        def capture_mean(values, *args, **kwargs):
            captured.extend(values)
            return original_mean(values, *args, **kwargs)

        try:
            vp.np.mean = capture_mean
            result = vp.predict_video(path)
        except Exception as exc:
            print("ERROR:", path.name, str(exc))
            continue
        finally:
            vp.np.mean = original_mean

        if not captured:
            continue

        scores = np.array(captured)
        top3 = np.sort(scores)[-3:].mean()

        row = {
            "video": video.name,
            "category": category.name,
            "actual": actual,
            "mean": float(scores.mean()),
            "median": float(np.median(scores)),
            "top3": float(top3),
            "percentile75": float(np.percentile(scores, 75)),
            "hybrid": float(0.5 * scores.mean() + 0.5 * top3)
        }

        records.append(row)
        print(category.name, video.name, "DONE", flush=True)

out = ROOT / "ml/models/v3/video_validation_scores.json"
out.write_text(json.dumps(records, indent=2), encoding="utf-8")

print("\nSaved", len(records), "validation videos.")

for method in ["mean", "median", "top3", "percentile75", "hybrid"]:
    real = np.array([r[method] for r in records if r["actual"] == 0])
    fake = np.array([r[method] for r in records if r["actual"] == 1])

    if len(real) == 0 or len(fake) == 0:
        continue

    results = []

    for low in np.arange(20, 76, 5) / 100:
        for high in np.arange(40, 100, 5) / 100:
            if high <= low:
                continue

            rr = np.mean(real <= low)
            fr = np.mean(fake >= high)
            fp = np.mean(real >= high)
            fn = np.mean(fake <= low)

            coverage = (rr + fr + fp + fn) / 2
            correct = (rr + fr) / 2

            if fp <= 0.25 and fn <= 0.15 and coverage >= 0.60:
                results.append((correct, low, high, rr, fr, fp, fn, coverage))

    results.sort(reverse=True)

    print("\nMETHOD:", method)

    if not results:
        print("No eligible threshold policy.")
        continue

    for correct, low, high, rr, fr, fp, fn, coverage in results[:3]:
        print(
            f"Low={low:.2f} High={high:.2f} | "
            f"Real={rr:.2%} Fake={fr:.2%} | "
            f"FP={fp:.2%} FN={fn:.2%} | "
            f"Coverage={coverage:.2%} | "
            f"Balanced correct={correct:.2%}"
        )
