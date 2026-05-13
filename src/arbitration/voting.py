from typing import List, Dict, Tuple, Any
import numpy as np
from detectors.base import BaseDetector


class WeightedVoting:
    def vote(
        self, results: List[Dict], heterogeneity_scores: Dict[str, float] = None
    ) -> Tuple[int, float]:
        if not results:
            return 0, 0.0

        normal_weight = 0.0
        anomaly_weight = 0.0
        total_weight = 0.0

        for r in results:
            detector_name = r["detector"]
            base_weight = r["weight"]
            confidence = r["confidence"]

            hetero_factor = 1.0
            if heterogeneity_scores and detector_name in heterogeneity_scores:
                hetero_factor = 1.0 + heterogeneity_scores[detector_name]

            calibrated_conf = self._calibrate_confidence(confidence)
            w = base_weight * calibrated_conf * hetero_factor

            total_weight += w
            if r["label"] == 1:
                anomaly_weight += w
            else:
                normal_weight += w

        if total_weight == 0:
            return 0, 0.0

        final_label = 1 if anomaly_weight > normal_weight else 0
        final_confidence = max(anomaly_weight, normal_weight) / total_weight

        return final_label, final_confidence

    def _calibrate_confidence(self, confidence: float) -> float:
        return confidence**0.5


class MajorityVoting:
    def vote(
        self, results: List[Dict], heterogeneity_scores: Dict[str, float] = None
    ) -> Tuple[int, float]:
        if not results:
            return 0, 0.0

        normal_count = sum(1 for r in results if r["label"] == 0)
        anomaly_count = len(results) - normal_count

        final_label = 1 if anomaly_count > normal_count else 0
        final_confidence = max(normal_count, anomaly_count) / len(results)

        return final_label, final_confidence


class DynamicWeightedVoting:
    def __init__(self, alpha: float = 0.7, beta: float = 0.3):
        self.alpha = alpha
        self.beta = beta
        self.performance_history: Dict[str, List[bool]] = {}

    def update_performance(self, detector_name: str, is_correct: bool):
        if detector_name not in self.performance_history:
            self.performance_history[detector_name] = []
        self.performance_history[detector_name].append(is_correct)
        if len(self.performance_history[detector_name]) > 100:
            self.performance_history[detector_name] = self.performance_history[
                detector_name
            ][-100:]

    def get_dynamic_weight(self, detector_name: str, base_weight: float) -> float:
        if (
            detector_name not in self.performance_history
            or not self.performance_history[detector_name]
        ):
            return base_weight

        recent = self.performance_history[detector_name][-20:]
        accuracy = sum(recent) / len(recent)

        dynamic_weight = self.alpha * base_weight + self.beta * accuracy
        return dynamic_weight

    def vote(
        self, results: List[Dict], heterogeneity_scores: Dict[str, float] = None
    ) -> Tuple[int, float]:
        if not results:
            return 0, 0.0

        normal_weight = 0.0
        anomaly_weight = 0.0
        total_weight = 0.0

        for r in results:
            detector_name = r["detector"]
            base_weight = r["weight"]
            confidence = r["confidence"]

            dynamic_weight = self.get_dynamic_weight(detector_name, base_weight)

            hetero_factor = 1.0
            if heterogeneity_scores and detector_name in heterogeneity_scores:
                hetero_factor = 1.0 + heterogeneity_scores[detector_name] * 0.5

            w = dynamic_weight * confidence * hetero_factor

            total_weight += w
            if r["label"] == 1:
                anomaly_weight += w
            else:
                normal_weight += w

        if total_weight == 0:
            return 0, 0.0

        final_label = 1 if anomaly_weight > normal_weight else 0
        final_confidence = max(anomaly_weight, normal_weight) / total_weight

        return final_label, final_confidence
