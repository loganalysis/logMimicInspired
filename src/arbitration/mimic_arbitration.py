from typing import List, Dict, Tuple, Any, Optional
import numpy as np
from detectors.base import BaseDetector
from arbitration.voting import WeightedVoting, MajorityVoting, DynamicWeightedVoting


class MimicArbitration:
    def __init__(self, detectors: List[BaseDetector], config: Dict[str, Any]):
        self.detectors = detectors
        self.config = config

        voting_strategy = config.get("voting_strategy", "dynamic")
        if voting_strategy == "weighted":
            self.voting = WeightedVoting()
        elif voting_strategy == "dynamic":
            self.voting = DynamicWeightedVoting()
        else:
            self.voting = MajorityVoting()

        self.confidence_decay = config.get("confidence_decay", 0.9)
        self.heterogeneity_weight = config.get("heterogeneity_weight", 0.5)
        self.consensus_threshold = config.get("consensus_threshold", 0.8)
        self.disagreement_penalty = config.get("disagreement_penalty", 0.3)

        self.heterogeneity_scores: Dict[str, float] = {}
        self._compute_initial_heterogeneity()

        self.arbitration_history: List[Dict] = []
        self.correct_predictions: Dict[str, int] = {d.name: 0 for d in detectors}
        self.total_predictions: Dict[str, int] = {d.name: 0 for d in detectors}

    def _compute_initial_heterogeneity(self):
        for i, d1 in enumerate(self.detectors):
            max_diff = 0.0
            for j, d2 in enumerate(self.detectors):
                if i != j:
                    diff = self._compute_detector_difference(d1, d2)
                    max_diff = max(max_diff, diff)
            self.heterogeneity_scores[d1.name] = max_diff * self.heterogeneity_weight

    def _compute_detector_difference(self, d1: BaseDetector, d2: BaseDetector) -> float:
        arch_diff = 0.0
        if type(d1) != type(d2):
            arch_diff = 1.0

        param_diff = abs(d1.get_weight() - d2.get_weight())

        return 0.7 * arch_diff + 0.3 * param_diff

    def arbitrate(
        self,
        log_sequence: List[str],
        prototypes: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[int, float, Dict]:
        results = []
        for detector in self.detectors:
            label, conf = detector.predict(log_sequence)
            results.append(
                {
                    "detector": detector.name,
                    "label": label,
                    "confidence": conf,
                    "weight": detector.get_weight(),
                }
            )

        agreement_score = self._compute_agreement(results)
        adjusted_hetero = self._adjust_heterogeneity(agreement_score)

        final_label, final_confidence = self.voting.vote(results, adjusted_hetero)

        final_confidence = self._apply_consensus_bonus(
            final_label, final_confidence, results, agreement_score
        )

        details = {
            "results": results,
            "heterogeneity_scores": adjusted_hetero,
            "agreement_score": agreement_score,
            "num_detectors": len(self.detectors),
            "voting_strategy": type(self.voting).__name__,
        }

        return final_label, final_confidence, details

    def _compute_agreement(self, results: List[Dict]) -> float:
        if not results:
            return 0.0

        labels = [r["label"] for r in results]
        anomaly_ratio = sum(labels) / len(labels)
        agreement = 1.0 - 2.0 * abs(anomaly_ratio - 0.5)

        return agreement

    def _adjust_heterogeneity(self, agreement_score: float) -> Dict[str, float]:
        adjusted = {}
        for name, score in self.heterogeneity_scores.items():
            adjustment = 1.0 + (1.0 - agreement_score) * 0.5
            adjusted[name] = score * adjustment
        return adjusted

    def _apply_consensus_bonus(
        self,
        final_label: int,
        confidence: float,
        results: List[Dict],
        agreement_score: float,
    ) -> float:
        if agreement_score >= self.consensus_threshold:
            all_agree = all(r["label"] == final_label for r in results)
            if all_agree:
                confidence = min(1.0, confidence + 0.1)

        return confidence

    def feedback(self, ground_truth: int, details: Dict) -> None:
        for result in details["results"]:
            detector_name = result["detector"]
            detector = next(
                (d for d in self.detectors if d.name == detector_name), None
            )
            if detector is not None:
                is_correct = result["label"] == ground_truth
                detector.update_confidence(is_correct, self.confidence_decay)

                self.total_predictions[detector_name] += 1
                if is_correct:
                    self.correct_predictions[detector_name] += 1

                if hasattr(self.voting, "update_performance"):
                    self.voting.update_performance(detector_name, is_correct)

        self._update_heterogeneity_dynamics(ground_truth, details)

    def _update_heterogeneity_dynamics(self, ground_truth: int, details: Dict):
        for result in details["results"]:
            detector_name = result["detector"]
            is_correct = result["label"] == ground_truth

            if not is_correct:
                current_hetero = self.heterogeneity_scores.get(detector_name, 0.0)
                self.heterogeneity_scores[detector_name] = min(
                    1.0, current_hetero + 0.05
                )

    def add_detector(self, detector: BaseDetector) -> None:
        self.detectors.append(detector)
        self.correct_predictions[detector.name] = 0
        self.total_predictions[detector.name] = 0
        self._compute_initial_heterogeneity()

    def remove_detector(self, name: str) -> None:
        self.detectors = [d for d in self.detectors if d.name != name]
        if name in self.correct_predictions:
            del self.correct_predictions[name]
        if name in self.total_predictions:
            del self.total_predictions[name]
        self._compute_initial_heterogeneity()

    def get_detector_weights(self) -> Dict[str, float]:
        return {d.name: d.get_weight() for d in self.detectors}

    def get_detector_accuracies(self) -> Dict[str, float]:
        accuracies = {}
        for name in self.correct_predictions:
            total = self.total_predictions[name]
            if total > 0:
                accuracies[name] = self.correct_predictions[name] / total
            else:
                accuracies[name] = 0.0
        return accuracies

    def get_heterogeneity_scores(self) -> Dict[str, float]:
        return self.heterogeneity_scores.copy()
