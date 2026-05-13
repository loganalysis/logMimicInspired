import pytest
from unittest.mock import Mock
from arbitration.mimic_arbitration import MimicArbitration
from detectors.base import BaseDetector


def test_mimic_arbitration_init():
    detector = Mock(spec=BaseDetector)
    detector.name = "dummy"
    detector.confidence = 1.0
    detector.heterogeneity = 1.0

    arbitration = MimicArbitration(detectors=[detector], config={})
    assert len(arbitration.detectors) == 1


def test_mimic_arbitration_arbitrate():
    detector1 = Mock(spec=BaseDetector)
    detector1.name = "d1"
    detector1.confidence = 1.0
    detector1.heterogeneity = 1.0
    detector1.predict = Mock(return_value=(1, 0.9))
    detector1.get_weight = Mock(return_value=1.0)

    detector2 = Mock(spec=BaseDetector)
    detector2.name = "d2"
    detector2.confidence = 1.0
    detector2.heterogeneity = 1.0
    detector2.predict = Mock(return_value=(1, 0.8))
    detector2.get_weight = Mock(return_value=1.0)

    arbitration = MimicArbitration(detectors=[detector1, detector2], config={})
    label, conf, details = arbitration.arbitrate(["log1", "log2"], {})

    assert label == 1
    assert "results" in details
    assert len(details["results"]) == 2


def test_mimic_arbitration_feedback():
    detector = Mock(spec=BaseDetector)
    detector.name = "d1"
    detector.confidence = 1.0
    detector.heterogeneity = 1.0
    detector.predict = Mock(return_value=(1, 0.9))
    detector.get_weight = Mock(return_value=1.0)
    detector.update_confidence = Mock()

    arbitration = MimicArbitration(detectors=[detector], config={})
    _, _, details = arbitration.arbitrate(["log1"], {})

    arbitration.feedback(ground_truth=0, details=details)
    detector.update_confidence.assert_called_once()
