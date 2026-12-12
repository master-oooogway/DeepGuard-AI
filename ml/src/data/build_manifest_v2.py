from pathlib import Path
from collections import defaultdict, Counter
import csv
import random

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/faceforensics"
OUTPUT = ROOT / "data/processed/manifest_v2.csv"

SEED = 42

CATEGORIES = {
    "original": 0,
    "Deepfakes": 1,
    "Face2Face": 1,
    "FaceSwap": 1,
    "NeuralTextures": 1,
}

rows = []
parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    parent[find(b)] = find(a)

for category, label in CATEGORIES.items():
    folder = (
        RAW /
        ("original_sequences/youtube" if label == 0
         else f"manipulated_sequences/{category}") /
        "c23/videos"
    )

    for path in sorted(folder.glob("*.mp4")):
        ids = path.stem.split("_")

        for source in ids:
            union(ids[0], source)

        rows.append({
            "video_id": path.stem,
            "category": category,
            "label": label,
            "path": str(path.relative_to(ROOT)),
        })

groups = defaultdict(list)

for row in rows:
    group = find(row["video_id"].split("_")[0])
    row["group"] = group
    groups[group].append(row)

paired = []
real_only = []

for group, videos in groups.items():
    if any(v["label"] == 1 for v in videos):
        paired.append(group)
    else:
        real_only.append(group)

rng = random.Random(SEED)
assignments = {}

for pool in (paired, real_only):
    rng.shuffle(pool)
    n = len(pool)
    train_end = round(n * 0.70)
    val_end = round(n * 0.85)

    for i, group in enumerate(pool):
        assignments[group] = (
            "train" if i < train_end
            else "val" if i < val_end
            else "test"
        )

for row in rows:
    row["split"] = assignments[row["group"]]

sources = defaultdict(set)

for row in rows:
    sources[row["split"]].update(row["video_id"].split("_"))

assert not sources["train"] & sources["val"]
assert not sources["train"] & sources["test"]
assert not sources["val"] & sources["test"]

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "video_id", "category", "label",
            "path", "group", "split"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("Total videos:", len(rows))
print("Independent groups:", len(groups))
print("Manipulated groups:", len(paired))
print("Real-only groups:", len(real_only))

for split in ("train", "val", "test"):
    subset = [r for r in rows if r["split"] == split]
    print("\n", split.upper())
    print("Videos:", len(subset))
    print("Labels:", dict(Counter(r["label"] for r in subset)))
    print("Categories:", dict(Counter(r["category"] for r in subset)))

print("\nSource overlap: ZERO")
print("Saved:", OUTPUT)
