from pathlib import Path
import csv
import cv2


ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data/processed/manifest.csv"
OUT = ROOT / "data/processed/faces"

INTERVAL = 15
SIZE = 224


def main():
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        videos = list(csv.DictReader(f))

    total = 0
    failed = 0

    for i, v in enumerate(videos, 1):

        video = ROOT / v["path"]

        cap = cv2.VideoCapture(str(video))

        if not cap.isOpened():
            print(f"[{i}/250] FAILED: {video.name}")
            failed += 1
            continue

        out_dir = (
            OUT /
            v["split"] /
            v["category"] /
            v["video_id"]
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        frame_no = 0
        saved = 0

        while True:
            ok, frame = cap.read()

            if not ok:
                break

            if frame_no % INTERVAL == 0:

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = face_detector.detectMultiScale(
                    gray,
                    1.1,
                    5,
                    minSize=(60, 60)
                )

                if len(faces):
                    x, y, w, h = max(
                        faces,
                        key=lambda r: r[2] * r[3]
                    )

                    margin = int(max(w, h) * 0.2)

                    x1 = max(0, x - margin)
                    y1 = max(0, y - margin)
                    x2 = min(
                        frame.shape[1],
                        x + w + margin
                    )
                    y2 = min(
                        frame.shape[0],
                        y + h + margin
                    )

                    face = frame[y1:y2, x1:x2]

                    if face.size:
                        face = cv2.resize(
                            face,
                            (SIZE, SIZE)
                        )

                        cv2.imwrite(
                            str(
                                out_dir /
                                f"{frame_no:06d}.jpg"
                            ),
                            face
                        )

                        saved += 1

            frame_no += 1

        cap.release()

        total += saved

        print(
            f"[{i:3d}/250] "
            f"{v['category']:16s} "
            f"{v['video_id']:>7s} "
            f"-> {saved:3d}"
        )

    print("\nDone.")
    print(f"Videos : {len(videos)}")
    print(f"Faces  : {total}")
    print(f"Failed : {failed}")


if __name__ == "__main__":
    main()