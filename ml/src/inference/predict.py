from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "v3"
    / "deepguard_efficientnet_b0.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REAL_THRESHOLD = 0.55
FAKE_THRESHOLD = 0.90

def classify_score(fake_probability):
    if fake_probability >= FAKE_THRESHOLD:
        return "FAKE"
    if fake_probability <= REAL_THRESHOLD:
        return "REAL"
    return "UNCERTAIN"



# ---------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


# ---------------------------------------------------------
# Face detector
# ---------------------------------------------------------

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

_face_detector = cv2.CascadeClassifier(CASCADE_PATH)


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------

_model = None


def load_model():
    global _model

    if _model is not None:
        return _model

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 2),
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    _model = model

    return _model


# ---------------------------------------------------------
# Face extraction
# ---------------------------------------------------------

def detect_largest_face(image):
    """
    Detect the largest face in an image.

    Returns:
        PIL.Image
        or None if no face is detected.
    """

    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR,
    )

    gray = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2GRAY,
    )

    faces = _face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    if len(faces) == 0:
        return None

    # Select largest face by area
    largest_face = max(
        faces,
        key=lambda box: box[2] * box[3],
    )

    x, y, w, h = largest_face

    # Same 20% margin used during dataset preprocessing
    margin_x = margin_y = int(max(w, h) * 0.20)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)

    x2 = min(image.shape[1], x + w + margin_x)
    y2 = min(image.shape[0], y + h + margin_y)

    face_crop = image[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None

    return Image.fromarray(cv2.resize(face_crop, (224, 224)))


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------

def predict_image(image_path):
    model = load_model()

    image = Image.open(image_path).convert("RGB")

    # Convert PIL -> numpy
    image_np = __import__("numpy").array(image)

    # IMPORTANT:
    # Training used face crops, therefore inference must
    # also use a face crop.
    face = detect_largest_face(image_np)

    if face is None:
        return {
            "label": "UNCERTAIN",
            "confidence": 0.0,
            "real_probability": 0.0,
            "fake_probability": 0.0,
            "model": "efficientnet-b0-v3",
            "device": str(DEVICE),
            "face_detected": False,
            "message": "No detectable face found in the image.",
        }

    tensor = _transform(face).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1,
        )[0]

    real_probability = float(
        probabilities[0].item()
    )

    fake_probability = float(
        probabilities[1].item()
    )

    # -----------------------------------------------------
    # Conservative decision threshold
    # -----------------------------------------------------
    #
    # We do NOT want a borderline prediction to become
    # FAKE automatically.
    #
    # This is temporary until proper calibration is added.
    # -----------------------------------------------------

    label = classify_score(fake_probability)
    confidence = (
        real_probability if label == "REAL"
        else fake_probability if label == "FAKE"
        else max(real_probability, fake_probability)
    )

    return {
        "label": label,
        "confidence": confidence,
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "model": "efficientnet-b0-v3",
        "device": str(DEVICE),
        "face_detected": True,
    }