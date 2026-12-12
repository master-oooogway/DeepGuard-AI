from pathlib import Path
from collections import defaultdict, Counter
import csv
import random
import shutil

root = Path("data/processed")
source = root / "faces"
target = root / "faces_v2"

with (root / "manifest.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

parent = {}

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

for row in rows:
    ids = row["video_id"].split("_")
    for i in ids:
        parent[find(i)] = find(ids[0])

groups = defaultdict(list)

for row in rows:
    groups[find(row["video_id"].split("_")[0])].append(row)

keys = sorted(groups)
random.Random(42).shuffle(keys)

assignments = {}

for i, key in enumerate(keys):
    assignments[key] = "train" if i < 17 else "val" if i < 21 else "test"

counts = defaultdict(Counter)
sources = defaultdict(set)

for key, videos in groups.items():
    split = assignments[key]

    for row in videos:
        src = source / row["split"] / row["category"] / row["video_id"]
        dst = target / split / row["category"] / row["video_id"]

        if not src.exists():
            raise FileNotFoundError(src)

        shutil.copytree(src, dst, dirs_exist_ok=True)

        count = len(list(dst.glob("*.jpg")))
        counts[split][row["category"]] += count
        sources[split].update(row["video_id"].split("_"))

assert not sources["train"] & sources["val"]
assert not sources["train"] & sources["test"]
assert not sources["val"] & sources["test"]

for split, count in counts.items():
    print(split, dict(count), "Total:", sum(count.values()))

print("Source overlap: ZERO")
print("Dataset V2 ready.")
