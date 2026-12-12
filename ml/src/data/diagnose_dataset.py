from pathlib import Path
from collections import Counter, defaultdict
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = PROJECT_ROOT / "data" / "processed" / "manifest.csv"
FACES_DIR = PROJECT_ROOT / "data" / "processed" / "faces"


def load_manifest():
    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = load_manifest()

    print("=" * 70)
    print("DeepGuard AI - Dataset Diagnosis")
    print("=" * 70)

    print(f"\nManifest rows: {len(rows)}")

    # ---------------------------------------------------------
    # Video-level statistics
    # ---------------------------------------------------------
    split_counts = Counter()
    split_labels = defaultdict(Counter)
    split_categories = defaultdict(Counter)

    source_ids = defaultdict(set)
    video_ids = defaultdict(set)

    for row in rows:
        split = row["split"]
        label = row["label"]
        category = row["category"]

        split_counts[split] += 1
        split_labels[split][label] += 1
        split_categories[split][category] += 1

        video_ids[split].add(row["video_id"])

        # The manifest contains source information used for grouping.
        if "source_a" in row:
            source_ids[split].add(row["source_a"])
        if "source_b" in row:
            source_ids[split].add(row["source_b"])

    print("\nVIDEO-LEVEL DISTRIBUTION")
    print("-" * 70)

    for split in ["train", "val", "test"]:
        print(f"\n{split.upper()}")
        print(f"Videos: {split_counts[split]}")
        print(f"REAL : {split_labels[split]['0']}")
        print(f"FAKE : {split_labels[split]['1']}")

        print("Categories:")
        for category, count in sorted(split_categories[split].items()):
            print(f"  {category:<20} {count}")

    # ---------------------------------------------------------
    # Check source overlap
    # ---------------------------------------------------------
    print("\nSOURCE OVERLAP CHECK")
    print("-" * 70)

    train_sources = source_ids["train"]
    val_sources = source_ids["val"]
    test_sources = source_ids["test"]

    print(f"Train unique sources: {len(train_sources)}")
    print(f"Val unique sources  : {len(val_sources)}")
    print(f"Test unique sources : {len(test_sources)}")

    print(f"\nTrain ∩ Val : {len(train_sources & val_sources)}")
    print(f"Train ∩ Test: {len(train_sources & test_sources)}")
    print(f"Val ∩ Test  : {len(val_sources & test_sources)}")

    if (
        train_sources & val_sources
        or train_sources & test_sources
        or val_sources & test_sources
    ):
        print("\nWARNING: SOURCE OVERLAP DETECTED")
    else:
        print("\nSource split appears clean.")

    # ---------------------------------------------------------
    # Face counts per video
    # ---------------------------------------------------------
    print("\nEXTRACTED FACE DISTRIBUTION")
    print("-" * 70)

    face_counts = defaultdict(Counter)

    for split in ["train", "val", "test"]:
        split_dir = FACES_DIR / split

        if not split_dir.exists():
            continue

        for category_dir in split_dir.iterdir():
            if not category_dir.is_dir():
                continue

            for video_dir in category_dir.iterdir():
                if not video_dir.is_dir():
                    continue

                count = len(list(video_dir.glob("*.jpg")))
                face_counts[split][video_dir.name] = count

    for split in ["train", "val", "test"]:
        counts = list(face_counts[split].values())

        if not counts:
            continue

        print(f"\n{split.upper()}")
        print(f"Videos with extracted faces: {len(counts)}")
        print(f"Min faces/video : {min(counts)}")
        print(f"Max faces/video : {max(counts)}")
        print(f"Avg faces/video : {sum(counts) / len(counts):.2f}")

        top = sorted(
            face_counts[split].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        print("Top 5 videos by face count:")
        for video_id, count in top:
            print(f"  {video_id:<20} {count}")

    print("\n" + "=" * 70)
    print("Diagnosis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()