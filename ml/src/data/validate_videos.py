from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "faceforensics"
)

DATASET_CATEGORIES = {
    "original": DATASET_DIR / "original_sequences" / "youtube" / "c23" / "videos",
    "Deepfakes": DATASET_DIR / "manipulated_sequences" / "Deepfakes" / "c23" / "videos",
    "Face2Face": DATASET_DIR / "manipulated_sequences" / "Face2Face" / "c23" / "videos",
    "FaceSwap": DATASET_DIR / "manipulated_sequences" / "FaceSwap" / "c23" / "videos",
    "NeuralTextures": DATASET_DIR / "manipulated_sequences" / "NeuralTextures" / "c23" / "videos",
}


def validate_video(video_path: Path) -> dict:
    result = {
        "file": video_path.name,
        "valid": False,
        "frames": 0,
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "duration": 0.0,
        "error": "",
    }

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        result["error"] = "Could not open video"
        return result

    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        result["frames"] = frames
        result["fps"] = fps
        result["width"] = width
        result["height"] = height

        if fps > 0:
            result["duration"] = frames / fps

        # Actually decode one frame.
        success, frame = cap.read()

        if not success or frame is None:
            result["error"] = "Could not decode first frame"
            return result

        result["valid"] = True

    except Exception as exc:
        result["error"] = str(exc)

    finally:
        cap.release()

    return result


def main():
    total_videos = 0
    valid_videos = 0
    invalid_videos = 0

    print("=" * 70)
    print("DeepGuard AI - FaceForensics++ Video Validation")
    print("=" * 70)

    for category, directory in DATASET_CATEGORIES.items():
        print(f"\n[{category}]")
        print(f"Directory: {directory}")

        videos = sorted(directory.glob("*.mp4"))

        print(f"Found: {len(videos)} videos")

        category_valid = 0
        category_invalid = 0

        for video_path in videos:
            total_videos += 1

            result = validate_video(video_path)

            if result["valid"]:
                valid_videos += 1
                category_valid += 1
            else:
                invalid_videos += 1
                category_invalid += 1

                print(
                    f"  INVALID: {video_path.name}"
                    f" -> {result['error']}"
                )

        print(
            f"Result: {category_valid} valid, "
            f"{category_invalid} invalid"
        )

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Total videos : {total_videos}")
    print(f"Valid videos : {valid_videos}")
    print(f"Invalid      : {invalid_videos}")

    if invalid_videos == 0:
        print("\nAll videos passed validation.")
    else:
        print("\nSome videos failed validation. See errors above.")


if __name__ == "__main__":
    main()