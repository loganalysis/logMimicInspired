from typing import Dict, List
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def compute_metrics(
    y_true: List[int], y_pred: List[int], y_prob: List[float] = None
) -> Dict[str, float]:
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        try:
            metrics["auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc"] = 0.0

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    total = tp + fp + fn + tn
    if total > 0:
        metrics["accuracy"] = (tp + tn) / total
        metrics["false_alarm_rate"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return metrics


def compute_detection_latency(
    timestamps_pred: List[float], timestamps_true: List[float]
) -> float:
    if not timestamps_pred or not timestamps_true:
        return 0.0
    latencies = [abs(p - t) for p, t in zip(timestamps_pred, timestamps_true)]
    return float(np.mean(latencies))
