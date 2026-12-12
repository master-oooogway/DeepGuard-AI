# DeepGuard AI

An Explainable Multimodal Deepfake Detection Framework for Images, Videos and Audio.

## Project Status

Version 1.0 - Experimental Research Prototype

DeepGuard AI is a final-year Computer Science and Engineering academic project developed at Shri Shankaracharya Institute of Professional Management and Technology, Raipur.

## Live Deployment

- Website: https://deepguard-ai-nghs.onrender.com
- Backend: https://deepguard-ai-api-trhz.onrender.com
- Health API: https://deepguard-ai-api-trhz.onrender.com/api/health/

## Features

- Image deepfake detection
- Video deepfake detection through sampled frames
- Audio deepfake detection
- Grad-CAM visual explanations
- Suspicious video frame identification
- Real, Fake and Uncertain assessments
- Chrome browser extension
- REST API integration
- Cloud deployment

## Technology Stack

### Machine Learning

- Python
- PyTorch
- EfficientNet-B0
- OpenCV
- Grad-CAM
- Scikit-learn
- Random Forest
- Librosa
- MFCC feature extraction
- FFmpeg

### Backend

- Django
- Django REST Framework
- Gunicorn
- WhiteNoise

### Frontend

- React
- Vite
- Axios
- CSS

### Deployment

- Render
- GitHub
- Chrome Manifest V3

## System Architecture

    React Website / Chrome Extension
                  |
             REST API
                  |
           Django Backend
                  |
        Media Processing Layer
           /       |       \
        Image    Video     Audio
          |        |         |
      EfficientNet-B0    Random Forest
          |        |         |
       Grad-CAM  Frames    MFCC Features
           \       |       /
            AI Assessment

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/health/ | Service health |
| POST | /api/predict/ | Image analysis |
| POST | /api/predict-video/ | Video analysis |
| POST | /api/predict-audio/ | Audio analysis |

## Project Structure

    DeepGuard-AI/
    |-- backend/
    |-- frontend/
    |-- extension/
    |-- ml/
    |   |-- models/
    |   |-- src/
    |       |-- data/
    |       |-- training/
    |       |-- inference/
    |       |-- explainability/
    |-- docs/
    |-- requirements-deploy.txt
    |-- start.sh
    |-- start_deepguard.bat

## Experimental Results

### Visual Detection Model V2

| Metric | Result |
|--------|--------|
| Final training accuracy | 84.40% |
| Final validation accuracy | 82.50% |
| Test accuracy | 72.08% |
| Test balanced accuracy | 59.51% |
| Test macro F1-score | 58.88% |
| Real class recall | 38.54% |
| Fake class recall | 80.47% |

### Audio Detection Model

The audio classifier uses statistical MFCC and spectral features with a Random Forest classifier.

| Metric | Result |
|--------|--------|
| Usable audio samples | 559 |
| Internal validation accuracy | 98.81% |
| Internal test accuracy | 100% |

Audio results are based on a small internal sample-level split and have not been independently validated. Speaker and source leakage cannot be ruled out.

## Local Execution

Activate the Python virtual environment and run:

    start_deepguard.bat

The backend runs on port 8000 and the frontend runs on port 5173.

## Chrome Extension

1. Open chrome://extensions/
2. Enable Developer Mode.
3. Select Load unpacked.
4. Select the extension directory.
5. Open DeepGuard AI and upload an image.

The extension is configured to communicate with the deployed backend.

## Limitations

- Limited training dataset diversity.
- Visual model bias towards manipulated media.
- High false-positive rate for genuine visual media.
- Limited generalization to unseen manipulation methods.
- Audio model requires independent evaluation.
- Model scores are not calibrated probabilities.
- Video analysis uses sampled frames rather than every frame.
- Audio analysis uses a limited initial segment.
- Cloud resource limitations may increase inference time.
- Grad-CAM explanations do not establish forensic proof.

## Future Scope

- Larger and more balanced training datasets.
- Improved visual model architecture and training.
- Speaker-independent audio evaluation.
- Cross-dataset generalization experiments.
- Confidence calibration.
- Multimodal feature fusion.
- Real-time browser-based detection.
- Improved cloud inference performance.

## Research Disclaimer

DeepGuard AI is an experimental academic research prototype. Its predictions should not be treated as definitive evidence of authenticity or manipulation.

Dataset and trained model redistribution permissions must be verified before unrestricted public distribution.

## Final Visual Model Update

The final experimental visual model is EfficientNet-B0 V3.

The earlier V2 results are retained as historical baseline
results. V3 uses balanced sampling, separate image and video
decision thresholds, aligned face preprocessing, and
Grad-CAM explanations.

The final exploratory video evaluation achieved 21 correct,
9 incorrect and 10 uncertain assessments across 40 videos.

See [Experimental Results](docs/EXPERIMENTAL_RESULTS.md)
for model comparisons, methodology and limitations.

