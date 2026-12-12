from pathlib import Path
from collections import defaultdict
import random
import shutil
import csv
import cv2

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/processed/faces_v2"
TARGET = ROOT / "data/processed/faces_v4"
RAW = ROOT / "data/raw/faceforensics"
LIMIT = 100
MAX_FACES = 12

cv2.setNumThreads(2)

def source_ids(split):
    return {
        source_id
        for category in (SOURCE / split).iterdir()
        if category.is_dir()
        for video in category.iterdir()
        if video.is_dir()
        for source_id in video.name.split("_")
    }

train_ids = source_ids("train")
val_ids = source_ids("val")
test_ids = source_ids("test")

assert not train_ids & val_ids
assert not train_ids & test_ids
assert not val_ids & test_ids

graph = defaultdict(set)

for video in (RAW / "manipulated_sequences").rglob("*.mp4"):
    ids = video.stem.split("_")
    for a in ids:
        graph[a].update(ids)

def connected(ids):
    visited = set(ids)
    stack = list(ids)
    while stack:
        current = stack.pop()
        for other in graph[current]:
            if other not in visited:
                visited.add(other)
                stack.append(other)
    return visited

blocked = connected(val_ids | test_ids)
excluded = blocked | train_ids

candidates = sorted(
    p for p in
    (RAW / "original_sequences/youtube").rglob("*.mp4")
    if p.stem not in excluded
)

random.Random(42).shuffle(candidates)

print("Existing training source IDs:", len(train_ids))
print("Blocked validation/test IDs:", len(blocked))
print("Eligible new original videos:", len(candidates))

if len(candidates) < LIMIT:
    raise RuntimeError("Insufficient eligible original videos.")

if TARGET.exists():
    raise RuntimeError("faces_v4 already exists. Inspect before rerunning.")

print("Copying V2 dataset...")
shutil.copytree(SOURCE, TARGET)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

assert not detector.empty()

total = 0
successful = 0
records = []

for video in candidates:
    if successful >= LIMIT:
        break

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        cap.release()
        continue

    out = TARGET / "train/original" / video.stem

    if out.exists():
        cap.release()
        continue

    out.mkdir(parents=True)

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(15, frame_count // 24)

    saved = 0
    frame_no = 0

    while saved < MAX_FACES:
        ok, frame = cap.read()

        if not ok:
            break

        if frame_no % interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = detector.detectMultiScale(
                gray, 1.1, 5, minSize=(60, 60)
            )

            if len(faces):
                x, y, w, h = max(
                    faces, key=lambda r: r[2] * r[3]
                )

                margin = int(max(w, h) * 0.2)

                face = frame[
                    max(0, y-margin):min(frame.shape[0], y+h+margin),
                    max(0, x-margin):min(frame.shape[1], x+w+margin)
                ]

                if face.size:
                    face = cv2.resize(face, (224, 224))

                    if cv2.imwrite(
                        str(out / f"{frame_no:06d}.jpg"),
                        face
                    ):
                        saved += 1

        frame_no += 1

    cap.release()

    if saved:
        successful += 1
        total += saved
        records.append({
            "video_id": video.stem,
            "path": video.relative_to(ROOT).as_posix(),
            "faces": saved
        })

        print(f"[{successful}/{LIMIT}] {video.stem}: {saved} faces")
    else:
        out.rmdir()

assert not {r["video_id"] for r in records} & blocked

with (TARGET / "added_originals.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=["video_id", "path", "faces"]
    )
    writer.writeheader()
    writer.writerows(records)

print("\nV4 DATASET READY")
print("Additional original videos:", successful)
print("Additional genuine faces:", total)
print("Validation/test source overlap: ZERO by known video IDs")
print("Dataset:", TARGET)
