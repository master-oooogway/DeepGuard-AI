# DeepGuard AI - Experimental Results

## Visual Model Baseline V1

- Accuracy: 59.85%
- Precision: 69.03%
- Recall: 81.25%
- F1-score: 74.64%

Confusion matrix:

    [[3, 105],
     [54, 234]]

Historical training demonstrated substantial overfitting.

## Identified Problems

- Source identity overlap between dataset splits.
- Imbalanced training dataset.
- Poor genuine media classification.
- Insufficient generalization.
- Unverified baseline checkpoint provenance.

## Visual Model V2

Improvements:

- Source-group-aware dataset splitting.
- Zero source ID overlap between splits.
- Independent EfficientNet-B0 training.
- Transfer learning.
- Weighted cross-entropy loss.
- Data augmentation.
- Increased dropout.
- Early stopping mechanism.
- Validation macro F1-based checkpoint selection.

Results:

- Final training accuracy: 84.40%
- Final validation accuracy: 82.50%
- Test accuracy: 72.08%
- Test balanced accuracy: 59.51%
- Test macro F1-score: 58.88%

Confusion matrix:

    [[37, 59],
     [75, 309]]

Real recall: 38.54%
Fake recall: 80.47%

The V1 and V2 evaluations used different dataset splits.
Their results are descriptive and should not be presented
as a controlled comparative benchmark.

The V2 binary test accuracy is below the 80% majority-class
accuracy baseline. Its balanced accuracy exceeds the 50%
majority-class balanced accuracy baseline.

## Audio Model

- Classifier: Random Forest
- Feature extraction: MFCC and spectral statistics
- Feature vector size: 128
- Usable samples: 559
- Training samples: 391
- Validation samples: 84
- Internal test samples: 84
- Internal validation accuracy: 98.81%
- Internal test accuracy: 100%

The audio evaluation uses an internal sample-level split.
Independent evaluation and speaker-disjoint testing remain
future work.

## Conclusion

The system demonstrates successful implementation and
deployment of a multimodal deepfake detection prototype.

Further model training, dataset expansion, calibration
and independent benchmarking are necessary before
reliable real-world forensic application.

## Final Visual Model Selection — V3

Five visual model versions were investigated during development.

| Model | Test Accuracy | Balanced Accuracy | Macro F1 | Real Recall | Fake Recall |
|---|---:|---:|---:|---:|---:|
| V2 | 72.08% | 59.51% | 58.88% | 38.54% | 80.47% |
| V3 | 71.04% | 63.15% | 60.84% | 50.00% | 76.30% |
| V4 | 26.67% | 54.17% | 25.34% | 100.00% | 8.33% |
| V5 | 60.63% | 60.16% | 54.43% | 59.38% | 60.94% |

These frame-level results use binary classification before
the final uncertainty threshold optimization.

### Final Configuration

- Architecture: EfficientNet-B0 V3
- Training: Balanced sampling and low learning rate fine-tuning
- Image REAL threshold: Fake score <= 0.55
- Image FAKE threshold: Fake score >= 0.90
- Video REAL threshold: Mean fake score <= 0.50
- Video FAKE threshold: Mean fake score >= 0.75
- Intermediate scores: UNCERTAIN
- Video aggregation: Arithmetic mean
- Explainability: Grad-CAM
- Audio model: Random Forest with MFCC-based features

### Video Evaluation

40 raw videos were evaluated, including eight genuine videos
and 32 manipulated videos.

| Metric | Before Video Threshold Optimization | After |
|---|---:|---:|
| Correct predictions | 13 | 21 |
| Incorrect predictions | 9 | 9 |
| Uncertain predictions | 18 | 10 |
| Correct prediction rate | 32.50% | 52.50% |
| Decision coverage | 55.00% | 75.00% |
| Accuracy among decisive predictions | 59.09% | 70.00% |
| Genuine recall | 50.00% | 50.00% |
| Fake recall | 28.13% | 53.13% |
| Processing errors | 0 | 0 |

### Limitations

- Genuine video false positives increased from one to two
  after video threshold optimization.
- Evaluation datasets are small and class-imbalanced.
- The test split was examined repeatedly during development.
- Results represent exploratory experimental performance,
  not an independent final benchmark.
- Model scores are not calibrated probabilities.
- V4 exhibited severe generalization problems despite
  additional genuine training samples.
- V5 reduced feature-extractor training but did not
  outperform V3 overall.
- Additional diverse training data and independent
  validation are required for real-world reliability.
- The audio model requires independent speaker-disjoint
  and source-disjoint evaluation.

