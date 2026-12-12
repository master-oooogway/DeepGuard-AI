from pathlib import Path
from datasets import load_dataset, Audio
from collections import Counter
import hashlib

NAME = "MoaazTalab/ASVspoof_2021_DF_Balanced_Normalized"
ROOT = Path("data/raw/audio_v1")

LIMITS = {
    "train": 300,
    "validation": 50,
    "test": 100,
}

LABELS = {0: "fake", 1: "real"}
seen = set()

for split, limit in LIMITS.items():
    counts = Counter()

    ds = load_dataset(
        NAME,
        split=split,
        streaming=True
    )

    ds = ds.cast_column("audio", Audio(decode=False))

    for sample in ds.shuffle(seed=42, buffer_size=500):
        label = LABELS[int(sample["label"])]

        if counts[label] >= limit:
            continue

        audio = sample["audio"]
        content = audio["bytes"]

        if not content:
            continue

        digest = hashlib.sha256(content).hexdigest()

        if digest in seen:
            continue

        seen.add(digest)

        folder = ROOT / split / label
        folder.mkdir(parents=True, exist_ok=True)

        suffix = Path(audio["path"] or "").suffix or ".audio"
        path = folder / (digest + suffix)
        path.write_bytes(content)

        counts[label] += 1

        if sum(counts.values()) % 50 == 0:
            print(split, dict(counts), flush=True)

        if all(counts[k] >= limit for k in LABELS.values()):
            break

    print("Completed:", split, dict(counts))

print("Audio dataset ready.")
