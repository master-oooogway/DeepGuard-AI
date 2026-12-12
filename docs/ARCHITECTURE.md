# DeepGuard AI - System Architecture

## Client Layer

- React website
- Chrome browser extension

## Backend Layer

- Django REST Framework
- Media validation
- Image, video and audio processing
- JSON response generation

## Machine Learning Layer

- EfficientNet-B0 for image and video detection
- Grad-CAM for image explainability
- Random Forest for audio detection
- MFCC and spectral feature extraction

## Deployment Layer

- Render Static Site for frontend
- Render Web Service for backend
- GitHub for version control

## Processing Flow

    User Upload
        |
    Django REST API
        |
    Media Validation
        |
    Media Preprocessing
        |
    Model Inference
        |
    AI Assessment
        |
    Result Visualization

## Limitations

The system is an experimental research prototype.
Further training and independent evaluation are required.
