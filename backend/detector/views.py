import os
import sys
import tempfile

from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@api_view(["GET"])
def health(request):
    return Response({
        "status": "ok",
        "service": "DeepGuard AI",
    })


@api_view(["POST"])
def predict(request):
    if "image" not in request.FILES:
        return Response(
            {
                "error": "No image uploaded.",
                "expected_field": "image",
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    uploaded_file = request.FILES["image"]

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if uploaded_file.content_type not in allowed_types:
        return Response(
            {
                "error": "Unsupported image type.",
                "allowed": list(allowed_types),
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    if uploaded_file.size > 10 * 1024 * 1024:
        return Response(
            {"error": "Image exceeds 10 MB limit."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    temp_path = None

    try:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:
            for chunk in uploaded_file.chunks():
                temp_file.write(chunk)
            temp_path = temp_file.name

        from ml.src.inference.predict import predict_image
        result = predict_image(temp_path)

        from ml.src.explainability.gradcam import generate_gradcam
        target_class = {
            "REAL": 0,
            "FAKE": 1,
        }.get(result["label"])

        explanation = generate_gradcam(
            temp_path,
            target_class=target_class,
        ) if result.get("face_detected") else {
            "heatmap": None,
            "target_class": None,
        }

        return Response({
            "success": True,
            "filename": uploaded_file.name,
            "assessment": result["label"],
            "confidence": result["confidence"],
            "real_probability": result["real_probability"],
            "fake_probability": result["fake_probability"],
            "model": result["model"],
            "heatmap": explanation["heatmap"],
            "heatmap_target_class": explanation["target_class"],
        })

    except Exception as exc:
        return Response(
            {
                "success": False,
                "error": str(exc),
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@api_view(["POST"])
def predict_video(request):
    if "video" not in request.FILES:
        return Response(
            {
                "error": "No video uploaded.",
                "expected_field": "video",
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    uploaded_file = request.FILES["video"]

    allowed_types = {
        ".mp4",
        ".webm",
        ".mov",
        ".avi",
    }
    
    extension = os.path.splitext(uploaded_file.name)[1].lower()
    
    if extension not in allowed_types:
        return Response(
            {
                "error": "Unsupported video type.",
                "allowed": sorted(allowed_types),
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    if uploaded_file.size > 100 * 1024 * 1024:
        return Response(
            {"error": "Video exceeds 100 MB limit."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    temp_path = None

    try:
        suffix = os.path.splitext(
            uploaded_file.name
        )[1].lower()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:
            for chunk in uploaded_file.chunks():
                temp_file.write(chunk)
            temp_path = temp_file.name

        from ml.src.inference.video_predict import predict_video

        result = predict_video(temp_path)

        return Response({
            "success": True,
            "filename": uploaded_file.name,
            **result,
            "model": "efficientnet-b0-v3",
        })

    except Exception as exc:
        return Response(
            {
                "success": False,
                "error": str(exc),
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
@api_view(["POST"])
def predict_audio(request):
    uploaded_file = request.FILES.get("audio")

    if not uploaded_file:
        return Response(
            {"error": "No audio uploaded."},
            status=400
        )

    extension = os.path.splitext(uploaded_file.name)[1].lower()

    if extension not in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm"}:
        return Response(
            {"error": "Unsupported audio format."},
            status=400
        )

    if uploaded_file.size > 20 * 1024 * 1024:
        return Response(
            {"error": "Audio exceeds 20 MB limit."},
            status=400
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:
            temp_path = temp_file.name

            for chunk in uploaded_file.chunks():
                temp_file.write(chunk)

        from ml.src.inference.audio_predict import predict_audio as infer_audio

        result = infer_audio(temp_path)

        return Response({
            "success": True,
            "filename": uploaded_file.name,
            **result
        })

    except ValueError as exc:
        return Response({"error": str(exc)}, status=400)

    except Exception:
        return Response(
            {"error": "Unable to analyze audio."},
            status=500
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
