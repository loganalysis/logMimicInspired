from arbitration.selective_ensemble import SelectiveEnsemble
from detectors.base import BaseDetector


class DummyDetector(BaseDetector):
    def __init__(self, name, label, confidence):
        super().__init__(name, {})
        self.label = label
        self.prediction_confidence = confidence

    def fit(self, support_set):
        self._fitted = True

    def predict(self, log_sequence):
        return self.label, self.prediction_confidence


def test_ensemble_candidate_history_updates_even_when_fallback_is_used():
    detectors = [
        DummyDetector("normal_detector", 0, 0.1),
        DummyDetector("anomaly_detector", 1, 0.9),
    ]
    ensemble = SelectiveEnsemble(detectors, {"min_samples_for_ensemble": 20})

    _, _, details = ensemble.arbitrate(["log"])
    assert details["strategy"] == "single_normal_detector"

    ensemble.feedback(1, details)

    assert ensemble.ensemble_history["total"] == 1
    assert ensemble.ensemble_history["correct"] == 1


def test_warmup_counts_queries_not_detector_votes():
    detectors = [
        DummyDetector("d1", 1, 0.9),
        DummyDetector("d2", 1, 0.8),
        DummyDetector("d3", 0, 0.1),
    ]
    ensemble = SelectiveEnsemble(detectors, {"min_samples_for_ensemble": 20})

    for _ in range(7):
        _, _, details = ensemble.arbitrate(["log"])
        ensemble.feedback(1, details)

    assert ensemble.detector_history["d1"]["total"] == 7
    assert not ensemble.should_use_ensemble()
