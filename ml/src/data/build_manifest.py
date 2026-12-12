from pathlib import Path
import csv
import random
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "faceforensics"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "manifest.csv"

SEED = 42

CATEGORIES = {
    "original": 0,
    "Deepfakes": 1,
    "Face2Face": 1,
    "FaceSwap": 1,
    "NeuralTextures": 1,
}


def get_source_group(category, filename):
    stem = Path(filename).stem

    if category == "original":
        return f"src_{stem}"

    parts = stem.split("_")

    if len(parts) != 2:
        raise ValueError(f"Unexpected filename: {filename}")

    a, b = parts
    return f"pair_{min(a, b)}_{max(a, b)}"


def collect_videos():
    videos = []

    for category, label in CATEGORIES.items():
        video_dir = (
            RAW_DIR
            / ("original_sequences/youtube" if category == "original"
               else f"manipulated_sequences/{category}")
            / "c23"
            / "videos"
        )

        if not video_dir.exists():
            raise FileNotFoundError(f"Missing directory: {video_dir}")

        for path in sorted(video_dir.glob("*.mp4")):
            videos.append({
                "category": category,
                "label": label,
                "video_id": path.stem,
                "path": path,
                "group": get_source_group(category, path.name),
            })

    return videos


def split_groups(groups):
    random.seed(SEED)

    groups = list(groups)
    random.shuffle(groups)

    n = len(groups)

    train_end = round(n * 0.70)
    val_end = train_end + round(n * 0.15)

    return (
        set(groups[:train_end]),
        set(groups[train_end:val_end]),
        set(groups[val_end:]),
    )


def main():
    videos = collect_videos()

    if len(videos) != 250:
        raise RuntimeError(
            f"Expected 250 videos, found {len(videos)}"
        )

    grouped = defaultdict(list)

    for video in videos:
        grouped[video["group"]].append(video)

    train_groups, val_groups, test_groups = split_groups(grouped.keys())

    assignments = {}

    for group in train_groups:
        assignments[group] = "train"

    for group in val_groups:
        assignments[group] = "val"

    for group in test_groups:
        assignments[group] = "test"

    rows = []

    for video in videos:
        rows.append({
            "video_id": video["video_id"],
            "category": video["category"],
            "label": video["label"],
            "split": assignments[video["group"]],
            "group": video["group"],
            "path": str(video["path"].relative_to(PROJECT_ROOT)),
        })

    rows.sort(key=lambda x: (
        {"train": 0, "val": 1, "test": 2}[x["split"]],
        x["category"],
        x["video_id"],
    ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video_id",
                "category",
                "label",
                "split",
                "group",
                "path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 70)
    print("DeepGuard AI - Manifest Created")
    print("=" * 70)
    print(f"Videos : {len(rows)}")
    print(f"Groups : {len(grouped)}")
    print(f"Train  : {sum(r['split'] == 'train' for r in rows)}")
    print(f"Val    : {sum(r['split'] == 'val' for r in rows)}")
    print(f"Test   : {sum(r['split'] == 'test' for r in rows)}")
    print(f"\nSaved: {OUTPUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()