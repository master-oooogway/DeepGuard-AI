export default function Disclaimer() {
  return (
    <div className="research-disclaimer">
      <strong>Experimental Research Prototype</strong>
      <p>
        DeepGuard AI is an academic research project. Predictions
        may contain false positives and false negatives due to
        limited training data and model generalization.
      </p>
      <p>
        Model scores are not calibrated probabilities of authenticity.
        Visual explanations highlight regions influencing predictions
        and do not establish proof of manipulation.
      </p>
      <p>
        Further training, independent evaluation and optimization
        are required before real-world forensic use.
      </p>
    </div>
  );
}
