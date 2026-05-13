"""
选择性集成裁决。
核心思想：
1. 在 warm-up 阶段优先使用近期表现较好的单检测器
2. 基于历史表现决定是否启用集成输出
3. 通过回退逻辑降低劣质集成拖累整体结果的风险
"""

import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from detectors.base import BaseDetector
from collections import defaultdict


class SelectiveEnsemble:
    """基于历史表现和回退逻辑的选择性裁决。"""

    def __init__(self, detectors: List[BaseDetector], config: Dict[str, Any] = None):
        self.detectors = detectors
        self.config = config or {}

        self.detector_history = {
            d.name: {"correct": 0, "total": 0, "recent": []} for d in detectors
        }
        self.ensemble_history = {"correct": 0, "total": 0, "recent": []}

        self.recent_window = self.config.get("recent_window", 20)
        self.min_samples_for_ensemble = self.config.get("min_samples_for_ensemble", 20)
        self.ensemble_margin = self.config.get("ensemble_margin", 0.03)

        self.current_strategy = "best_single"

    def get_detector_accuracy(self, name: str) -> float:
        hist = self.detector_history[name]
        if hist["total"] == 0:
            return 0.5
        return hist["correct"] / hist["total"]

    def get_recent_accuracy(self, name: str, window: int = None) -> float:
        window = window or self.recent_window
        recent = self.detector_history[name]["recent"][-window:]
        if not recent:
            return 0.5
        return sum(recent) / len(recent)

    def get_ensemble_accuracy(self) -> float:
        if self.ensemble_history["total"] == 0:
            return 0.5
        return self.ensemble_history["correct"] / self.ensemble_history["total"]

    def get_recent_ensemble_accuracy(self, window: int = None) -> float:
        window = window or self.recent_window
        recent = self.ensemble_history["recent"][-window:]
        if not recent:
            return 0.5
        return sum(recent) / len(recent)

    def get_best_detector(self) -> Tuple[str, float]:
        best_name = None
        best_acc = 0.0
        for d in self.detectors:
            acc = self.get_recent_accuracy(d.name)
            if acc > best_acc:
                best_acc = acc
                best_name = d.name
        return best_name, best_acc

    def should_use_ensemble(self) -> bool:
        processed_samples = max(
            (h["total"] for h in self.detector_history.values()), default=0
        )
        if processed_samples < self.min_samples_for_ensemble:
            return False

        ensemble_acc = self.get_recent_ensemble_accuracy()
        best_single_acc = self.get_best_detector()[1]

        return ensemble_acc > best_single_acc + self.ensemble_margin

    def get_ensemble_prediction(self, results: List[Dict]) -> Tuple[int, float]:
        """加权投票"""
        return self._ensemble_vote(results)

    def arbitrate(
        self, log_sequence: List[str], feedback_data: Optional[Dict] = None
    ) -> Tuple[int, float, Dict]:
        results = []
        for detector in self.detectors:
            label, conf = detector.predict(log_sequence)
            results.append(
                {"detector": detector.name, "label": label, "confidence": conf}
            )

        ensemble_label, ensemble_conf = self._ensemble_vote(results)
        use_ensemble = self.should_use_ensemble()

        if use_ensemble:

            best_name, best_acc = self.get_best_detector()
            best_result = next(
                (r for r in results if r["detector"] == best_name), results[0]
            )

            ensemble_acc = self.get_recent_ensemble_accuracy()

            if ensemble_acc > best_acc + self.ensemble_margin:
                final_label = ensemble_label
                final_conf = ensemble_conf
                self.current_strategy = "ensemble"
            else:
                final_label = best_result["label"]
                final_conf = best_result["confidence"]
                self.current_strategy = f"single_{best_name}"
        else:
            best_name, best_acc = self.get_best_detector()
            best_result = next(
                (r for r in results if r["detector"] == best_name), results[0]
            )
            final_label = best_result["label"]
            final_conf = best_result["confidence"]
            self.current_strategy = f"single_{best_name}"

        details = {
            "results": results,
            "ensemble_candidate": {
                "label": ensemble_label,
                "confidence": ensemble_conf,
            },
            "strategy": self.current_strategy,
            "should_ensemble": use_ensemble,
        }

        return final_label, final_conf, details

    def _ensemble_vote(self, results: List[Dict]) -> Tuple[int, float]:
        """加权投票"""
        normal_weight = 0.0
        anomaly_weight = 0.0

        for r in results:
            acc = self.get_recent_accuracy(r["detector"])
            w = max(0.1, acc) * r["confidence"]

            if r["label"] == 1:
                anomaly_weight += w
            else:
                normal_weight += w

        total = normal_weight + anomaly_weight
        if total == 0:
            return 0, 0.5

        final_label = 1 if anomaly_weight > normal_weight else 0
        final_conf = max(anomaly_weight, normal_weight) / total

        return final_label, final_conf

    def feedback(self, ground_truth: int, details: Dict):
        """更新历史记录"""
        for r in details["results"]:
            name = r["detector"]
            is_correct = r["label"] == ground_truth

            self.detector_history[name]["total"] += 1
            if is_correct:
                self.detector_history[name]["correct"] += 1
            self.detector_history[name]["recent"].append(is_correct)
            if len(self.detector_history[name]["recent"]) > 50:
                self.detector_history[name]["recent"] = self.detector_history[name][
                    "recent"
                ][-50:]

        self.ensemble_history["total"] += 1
        if details["results"]:
            ensemble_label = self._get_ensemble_label_from_details(details)
            is_correct = ensemble_label == ground_truth
            if is_correct:
                self.ensemble_history["correct"] += 1
            self.ensemble_history["recent"].append(is_correct)
            if len(self.ensemble_history["recent"]) > 50:
                self.ensemble_history["recent"] = self.ensemble_history["recent"][-50:]

    def _get_ensemble_label_from_details(self, details: Dict) -> int:
        candidate = details.get("ensemble_candidate")
        if candidate is not None:
            return int(candidate["label"])

        results = details["results"]
        normal_w = sum(r["confidence"] for r in results if r["label"] == 0)
        anomaly_w = sum(r["confidence"] for r in results if r["label"] == 1)
        return 1 if anomaly_w > normal_w else 0


class OracleEnsemble:
    """Oracle集成 - 后验最优选择（用于分析上界）"""

    def __init__(self, detectors: List[BaseDetector], config: Dict[str, Any] = None):
        self.detectors = detectors
        self.config = config or {}
        self.predictions_history = []
        self.labels_history = []

    def arbitrate(
        self, log_sequence: List[str], feedback_data: Optional[Dict] = None
    ) -> Tuple[int, float, Dict]:
        results = []
        for detector in self.detectors:
            label, conf = detector.predict(log_sequence)
            results.append(
                {"detector": detector.name, "label": label, "confidence": conf}
            )

        self.predictions_history.append(results)

        final_label, final_conf = self._oracle_decision(results)

        return final_label, final_conf, {"results": results}

    def _oracle_decision(self, results: List[Dict]) -> Tuple[int, float]:
        """Oracle决策 - 选择历史最优"""
        if len(self.labels_history) < 10:
            return self._weighted_vote(results)

        best_name = self._get_best_detector_name()
        best_result = next(
            (r for r in results if r["detector"] == best_name), results[0]
        )
        return best_result["label"], best_result["confidence"]

    def _get_best_detector_name(self) -> str:
        best_name = self.detectors[0].name
        best_acc = 0.0

        for d in self.detectors:
            correct = 0
            total = 0
            for i, preds in enumerate(
                self.predictions_history[: len(self.labels_history)]
            ):
                for p in preds:
                    if p["detector"] == d.name:
                        if p["label"] == self.labels_history[i]:
                            correct += 1
                        total += 1
                        break

            if total > 0:
                acc = correct / total
                if acc > best_acc:
                    best_acc = acc
                    best_name = d.name

        return best_name

    def _weighted_vote(self, results: List[Dict]) -> Tuple[int, float]:
        normal_w = sum(r["confidence"] for r in results if r["label"] == 0)
        anomaly_w = sum(r["confidence"] for r in results if r["label"] == 1)
        total = normal_w + anomaly_w

        if total == 0:
            return 0, 0.5

        final_label = 1 if anomaly_w > normal_w else 0
        final_conf = max(normal_w, anomaly_w) / total
        return final_label, final_conf

    def feedback(self, ground_truth: int, details: Dict):
        self.labels_history.append(ground_truth)


class BoostingEnsemble:
    """Boosting风格集成 - 关注难样本"""

    def __init__(self, detectors: List[BaseDetector], config: Dict[str, Any] = None):
        self.detectors = detectors
        self.config = config or {}

        self.detector_weights = {d.name: 1.0 / len(detectors) for d in detectors}
        self.sample_weights = []
        self.learning_rate = 0.1

    def arbitrate(
        self, log_sequence: List[str], feedback_data: Optional[Dict] = None
    ) -> Tuple[int, float, Dict]:
        results = []
        for detector in self.detectors:
            label, conf = detector.predict(log_sequence)
            results.append(
                {
                    "detector": detector.name,
                    "label": label,
                    "confidence": conf,
                    "weight": self.detector_weights[detector.name],
                }
            )

        final_label, final_conf = self._boosting_vote(results)

        return final_label, final_conf, {"results": results}

    def _boosting_vote(self, results: List[Dict]) -> Tuple[int, float]:
        normal_weight = 0.0
        anomaly_weight = 0.0

        for r in results:
            w = r["weight"] * r["confidence"]
            if r["label"] == 1:
                anomaly_weight += w
            else:
                normal_weight += w

        total = normal_weight + anomaly_weight
        if total == 0:
            return 0, 0.5

        final_label = 1 if anomaly_weight > normal_weight else 0
        final_conf = max(anomaly_weight, normal_weight) / total

        return final_label, final_conf

    def feedback(self, ground_truth: int, details: Dict):
        """Boosting权重更新"""
        for r in details["results"]:
            name = r["detector"]
            is_correct = r["label"] == ground_truth

            if is_correct:
                self.detector_weights[name] *= np.exp(-self.learning_rate)
            else:
                self.detector_weights[name] *= np.exp(self.learning_rate)

        total = sum(self.detector_weights.values())
        for name in self.detector_weights:
            self.detector_weights[name] /= total
