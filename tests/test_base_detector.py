import pytest
from detectors.base import BaseDetector


class DummyDetector(BaseDetector):
    def fit(self, support_set):
        self._fitted = True

    def predict(self, log_sequence):
        return 0, 0.5


def test_base_detector_init():
    detector = DummyDetector(name="dummy", config={"lr": 0.01})
    assert detector.name == "dummy"
    assert detector.confidence == 1.0
    assert detector.heterogeneity == 1.0


def test_base_detector_update_confidence_correct():
    detector = DummyDetector(name="dummy", config={})
    detector.update_confidence(is_correct=True, decay=0.9)
    assert detector.confidence == pytest.approx(1.0, abs=0.01)


def test_base_detector_update_confidence_wrong():
    detector = DummyDetector(name="dummy", config={})
    detector.update_confidence(is_correct=False, decay=0.9)
    assert detector.confidence == pytest.approx(0.9, abs=0.01)


def test_base_detector_predict():
    detector = DummyDetector(name="dummy", config={})
    label, conf = detector.predict(["log line 1", "log line 2"])
    assert label == 0
    assert conf == 0.5
