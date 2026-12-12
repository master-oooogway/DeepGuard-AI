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
