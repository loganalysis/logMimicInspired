"""
改进的裁决机制。
核心思想：
1. 自适应权重学习
2. 置信度校准
3. 多样性奖励
4. 探索不同裁决策略在日志异常检测中的适用性
"""

import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from detectors.base import BaseDetector


class AdaptiveArbitration:
    """自适应裁决 - 动态选择最优策略"""

    def __init__(self, detectors: List[BaseDetector], config: Dict[str, Any] = None):
        self.detectors = detectors
        self.config = config or {}

        self.detector_weights = {d.name: 1.0 for d in detectors}
        self.detector_performance = {d.name: [] for d in detectors}
        self.calibration_params = {
            d.name: {"alpha": 1.0, "beta": 0.0} for d in detectors
        }

        self.ensemble_strategy = "adaptive"
        self.diversity_bonus = self.config.get("diversity_bonus", 0.1)
        self.min_weight = 0.1

    def calibrate_confidence(self, detector_name: str, confidence: float) -> float:
        """置信度校准 - 使用Platt Scaling思想"""
        params = self.calibration_params.get(detector_name, {"alpha": 1.0, "beta": 0.0})
        calibrated = params["alpha"] * confidence + params["beta"]
        return np.clip(calibrated, 0.0, 1.0)

    def update_calibration(
        self, detector_name: str, predictions: List[int], labels: List[int]
    ):
        """基于历史表现更新校准参数"""
        if len(predictions) < 10:
            return

        correct = sum(1 for p, l in zip(predictions[-20:], labels[-20:]) if p == l)
        accuracy = correct / min(20, len(predictions))

        self.calibration_params[detector_name]["alpha"] = 0.5 + 0.5 * accuracy
        self.calibration_params[detector_name]["beta"] = 0.1 * (1 - accuracy)

    def compute_diversity(self, results: List[Dict]) -> float:
        """计算检测器多样性"""
        if len(results) < 2:
            return 0.0

        labels = [r["label"] for r in results]
        disagreements = 0
        total_pairs = 0

        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if labels[i] != labels[j]:
                    disagreements += 1
                total_pairs += 1

        return disagreements / total_pairs if total_pairs > 0 else 0.0

    def arbitrate(
        self, log_sequence: List[str], feedback_data: Optional[Dict] = None
    ) -> Tuple[int, float, Dict]:
        """核心裁决逻辑"""
        results = []
        for detector in self.detectors:
            label, conf = detector.predict(log_sequence)
            calibrated_conf = self.calibrate_confidence(detector.name, conf)
            results.append(
                {
                    "detector": detector.name,
                    "label": label,
                    "confidence": calibrated_conf,
                    "raw_confidence": conf,
                    "weight": self.detector_weights[detector.name],
                }
            )

        diversity = self.compute_diversity(results)

        if diversity > 0.5:
            final_label, final_conf = self._weighted_vote_with_diversity(
                results, diversity
            )
        else:
            final_label, final_conf = self._confidence_weighted_vote(results)

        final_conf = self._apply_diversity_bonus(final_conf, diversity)

        details = {
            "results": results,
            "diversity": diversity,
            "strategy": "diversity_weighted"
            if diversity > 0.5
            else "confidence_weighted",
        }

        return final_label, final_conf, details

    def _weighted_vote_with_diversity(
        self, results: List[Dict], diversity: float
    ) -> Tuple[int, float]:
        """多样性加权投票 - 当检测器意见不一致时使用"""
        normal_weight = 0.0
        anomaly_weight = 0.0

        for r in results:
            w = r["weight"] * r["confidence"]
            w *= 1.0 + self.diversity_bonus * diversity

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

    def _confidence_weighted_vote(self, results: List[Dict]) -> Tuple[int, float]:
        """置信度加权投票 - 当检测器意见一致时使用"""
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

    def _apply_diversity_bonus(self, confidence: float, diversity: float) -> float:
        """多样性奖励 - 高多样性时增加置信度"""
        if diversity > 0.3:
            bonus = self.diversity_bonus * diversity
            confidence = min(1.0, confidence + bonus)
        return confidence

    def feedback(self, ground_truth: int, details: Dict):
        """反馈学习 - 更新权重和校准参数"""
        for r in details["results"]:
            detector_name = r["detector"]
            is_correct = r["label"] == ground_truth

            self.detector_performance[detector_name].append(is_correct)

            recent = self.detector_performance[detector_name][-20:]
            accuracy = sum(recent) / len(recent)

            old_weight = self.detector_weights[detector_name]
            if is_correct:
                self.detector_weights[detector_name] = min(2.0, old_weight + 0.05)
            else:
                self.detector_weights[detector_name] = max(
                    self.min_weight, old_weight - 0.1
                )

            if accuracy > 0.7:
                self.calibration_params[detector_name]["alpha"] = min(
                    1.5, self.calibration_params[detector_name]["alpha"] + 0.02
                )

    def get_best_single_detector(self) -> Tuple[str, float]:
        """获取当前最佳单检测器"""
        best_name = None
        best_acc = 0.0

        for name, perf in self.detector_performance.items():
            if perf:
                acc = sum(perf[-20:]) / len(perf[-20:])
                if acc > best_acc:
                    best_acc = acc
                    best_name = name

        return best_name, best_acc


class StackingArbitration:
    """Stacking集成 - 学习最优组合"""

    def __init__(self, detectors: List[BaseDetector], config: Dict[str, Any] = None):
        self.detectors = detectors
        self.config = config or {}
        self.meta_weights = np.ones(len(detectors)) / len(detectors)
        self.training_data = []
        self.training_labels = []
        self.is_trained = False

    def arbitrate(
        self, log_sequence: List[str], feedback_data: Optional[Dict] = None
    ) -> Tuple[int, float, Dict]:
        results = []
        for detector in self.detectors:
            label, conf = detector.predict(log_sequence)
            results.append(
                {"detector": detector.name, "label": label, "confidence": conf}
            )

        if self.is_trained:
            final_label, final_conf = self._meta_predict(results)
        else:
            final_label, final_conf = self._weighted_vote(results)

        return final_label, final_conf, {"results": results}

    def _meta_predict(self, results: List[Dict]) -> Tuple[int, float]:
        """使用学习到的元权重预测"""
        weighted_sum = 0.0
        total_weight = 0.0

        for i, r in enumerate(results):
            w = self.meta_weights[i]
            weighted_sum += r["label"] * r["confidence"] * w
            total_weight += r["confidence"] * w

        if total_weight == 0:
            return 0, 0.5

        score = weighted_sum / total_weight
        final_label = 1 if score > 0.5 else 0
        final_conf = abs(score - 0.5) * 2

        return final_label, final_conf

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
        """收集训练数据"""
        features = []
        for r in details["results"]:
            features.extend([r["label"], r["confidence"]])

        self.training_data.append(features)
        self.training_labels.append(ground_truth)

        if len(self.training_data) >= 50:
            self._train_meta_weights()

    def _train_meta_weights(self):
        """训练元权重"""
        X = np.array(self.training_data)
        y = np.array(self.training_labels)

        n_detectors = len(self.detectors)
        best_weights = self.meta_weights.copy()
        best_acc = 0.0

        for _ in range(100):
            weights = np.random.dirichlet(np.ones(n_detectors))

            correct = 0
            for i in range(len(X)):
                pred = self._predict_with_weights(X[i], weights)
                if pred == y[i]:
                    correct += 1

            acc = correct / len(X)
            if acc > best_acc:
                best_acc = acc
                best_weights = weights

        self.meta_weights = best_weights
        self.is_trained = True

    def _predict_with_weights(self, features: np.ndarray, weights: np.ndarray) -> int:
        n_detectors = len(self.detectors)
        anomaly_score = 0.0
        total_weight = 0.0

        for i in range(n_detectors):
            label = int(features[i * 2])
            conf = features[i * 2 + 1]
            w = weights[i]

            if label == 1:
                anomaly_score += conf * w
            total_weight += conf * w

        if total_weight == 0:
            return 0

        return 1 if anomaly_score / total_weight > 0.5 else 0
