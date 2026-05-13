"""
验证平衡检测器在HDFS数据集上的改进效果
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Any
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.common import set_seed, load_config
from data.loader import LogDataLoader
from detectors.balanced_detectors import (
    BalancedBiLSTMDetector,
    BalancedCNNDetector,
    BalancedProtoNetDetector,
)
from detectors.sota_baselines import DeepLog, LogAnomaly, LogRobust
from arbitration.selective_ensemble import SelectiveEnsemble
from utils.metrics import compute_metrics


class BalancedSampler:
    @staticmethod
    def create_balanced_support(sequences, labels, k_shot=5, seed=42):
        np.random.seed(seed)
        normal_indices = [i for i, l in enumerate(labels) if l == 0]
        anomaly_indices = [i for i, l in enumerate(labels) if l == 1]

        support_set = []
        k_normal = min(k_shot, len(normal_indices))
        k_anomaly = min(k_shot, len(anomaly_indices))

        selected_normal = list(
            np.random.choice(normal_indices, k_normal, replace=False)
        )
        selected_anomaly = list(
            np.random.choice(anomaly_indices, k_anomaly, replace=False)
        )

        for idx in selected_normal:
            support_set.append((sequences[idx], 0))
        for idx in selected_anomaly:
            support_set.append((sequences[idx], 1))

        if k_anomaly < k_shot and len(anomaly_indices) > 0:
            anomaly_seqs = [sequences[i] for i in anomaly_indices]
            for _ in range(k_shot - k_anomaly):
                idx = np.random.randint(0, len(anomaly_seqs))
                aug_seq = anomaly_seqs[idx][:]
                if len(aug_seq) > 5:
                    pos = np.random.randint(0, len(aug_seq))
                    aug_seq = aug_seq[:pos] + aug_seq[pos + 1 :]
                support_set.append((aug_seq, 1))

        return support_set

    @staticmethod
    def create_balanced_test(sequences, labels, test_size=200, seed=42):
        np.random.seed(seed)
        normal_indices = [i for i, l in enumerate(labels) if l == 0]
        anomaly_indices = [i for i, l in enumerate(labels) if l == 1]

        half_size = test_size // 2

        if len(normal_indices) >= half_size and len(anomaly_indices) >= half_size:
            selected_normal = list(
                np.random.choice(normal_indices, half_size, replace=False)
            )
            selected_anomaly = list(
                np.random.choice(anomaly_indices, half_size, replace=False)
            )
        else:
            min_size = min(len(normal_indices), len(anomaly_indices))
            selected_normal = list(
                np.random.choice(normal_indices, min_size, replace=False)
            )
            selected_anomaly = list(
                np.random.choice(anomaly_indices, min_size, replace=False)
            )

        test_indices = selected_normal + selected_anomaly
        np.random.shuffle(test_indices)

        test_seqs = [sequences[i] for i in test_indices]
        test_labels = [labels[i] for i in test_indices]

        return test_seqs, test_labels


def run_experiment(config, dataset, k_shot, seed, test_size=200, use_balanced=True):
    set_seed(seed)

    dataset_path = Path(config["dataset"]["path"]).parent / dataset
    loader = LogDataLoader(str(dataset_path), window_size=20, stride=10)

    if dataset == "HDFS":
        sequences, labels, ids = loader.load_hdfs()
    elif dataset == "BGL":
        sequences, labels, ids = loader.load_bgl()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset}, Total sequences: {len(sequences)}")
    print(
        f"Normal: {sum(1 for l in labels if l == 0)}, Anomaly: {sum(1 for l in labels if l == 1)}"
    )
    print(f"k-shot: {k_shot}, seed: {seed}, use_balanced: {use_balanced}")
    print(f"{'=' * 60}\n")

    (train_seqs, train_labels), (test_seqs_full, test_labels_full) = (
        loader.split_train_test(sequences, labels, test_ratio=0.3, seed=seed)
    )

    support_set = BalancedSampler.create_balanced_support(
        train_seqs, train_labels, k_shot, seed
    )
    train_class_counts = {
        0: sum(1 for label in train_labels if label == 0),
        1: sum(1 for label in train_labels if label == 1),
    }
    test_seqs, test_labels = BalancedSampler.create_balanced_test(
        test_seqs_full, test_labels_full, test_size, seed
    )

    results = {
        "dataset": dataset,
        "k_shot": k_shot,
        "seed": seed,
        "test_size": len(test_seqs),
        "use_balanced": use_balanced,
        "train_class_counts": train_class_counts,
        "baselines": {},
        "our_method": {},
    }

    print("[SOTA Baselines]")
    sota_detectors = [
        ("DeepLog", DeepLog),
        ("LogAnomaly", LogAnomaly),
        ("LogRobust", LogRobust),
    ]

    for name, cls in sota_detectors:
        print(f"\n  Training {name}...")
        try:
            detector = cls(name.lower(), {})
            detector.fit(support_set)

            predictions = []
            for seq in test_seqs:
                label, conf = detector.predict(seq)
                predictions.append(label)

            metrics = compute_metrics(test_labels, predictions)
            results["baselines"][name] = metrics
            print(
                f"    {name}: F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}"
            )
        except Exception as e:
            print(f"    {name}: Error - {str(e)[:50]}")
            results["baselines"][name] = {
                "f1": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "accuracy": 0.0,
            }

    print(f"\n[Our Method: {'Balanced' if use_balanced else 'Original'} Detectors]")
    if use_balanced:
        our_detectors = []
        balanced_config = {
            "use_focal": True,
            "augment_minority": True,
            "class_counts": train_class_counts,
            "focal_alpha": 0.6,
            "max_class_weight": 2.0,
            "max_augments_per_sample": 1,
        }
        for name, cls in [
            ("balanced_protonet", BalancedProtoNetDetector),
            ("balanced_bilstm", BalancedBiLSTMDetector),
            ("balanced_cnn", BalancedCNNDetector),
        ]:
            detector = cls(name, balanced_config)
            detector.fit(support_set)
            our_detectors.append(detector)
    else:
        from detectors import ProtoNetDetector, BiLSTMDetector, CNNDetector

        our_detectors = []
        for name, cls in [
            ("protonet", ProtoNetDetector),
            ("bilstm", BiLSTMDetector),
            ("cnn", CNNDetector),
        ]:
            detector = cls(name, {})
            detector.fit(support_set)
            our_detectors.append(detector)

    print("\n  Single Detectors:")
    single_results = {}
    for detector in our_detectors:
        predictions = []
        for seq in test_seqs:
            label, conf = detector.predict(seq)
            predictions.append(label)
        metrics = compute_metrics(test_labels, predictions)
        single_results[detector.name] = metrics
        print(f"    {detector.name}: F1={metrics['f1']:.4f}")

    results["our_method"]["single_detectors"] = single_results

    best_single_f1 = max(m["f1"] for m in single_results.values())
    best_single_name = max(single_results.keys(), key=lambda k: single_results[k]["f1"])
    results["our_method"]["best_single"] = {
        "name": best_single_name,
        "f1": best_single_f1,
    }

    print("\n  Selective Ensemble:")
    selective = SelectiveEnsemble(our_detectors)
    predictions = []

    for i, seq in enumerate(test_seqs):
        label, conf, details = selective.arbitrate(seq, {})
        predictions.append(label)
        selective.feedback(test_labels[i], details)

    selective_metrics = compute_metrics(test_labels, predictions)
    results["our_method"]["selective_ensemble"] = selective_metrics
    print(f"    Selective: F1={selective_metrics['f1']:.4f}")

    best_sota_f1 = (
        max(m["f1"] for m in results["baselines"].values())
        if results["baselines"]
        else 0
    )
    best_sota_name = (
        max(results["baselines"].keys(), key=lambda k: results["baselines"][k]["f1"])
        if results["baselines"]
        else "N/A"
    )

    print(f"\n[Comparison]")
    print(f"  Best SOTA:      {best_sota_name} F1={best_sota_f1:.4f}")
    print(f"  Our Selective:  F1={selective_metrics['f1']:.4f}")
    print(f"  Improvement:    {selective_metrics['f1'] - best_sota_f1:+.4f}")

    results["comparison"] = {
        "best_sota_f1": best_sota_f1,
        "best_sota_name": best_sota_name,
        "improvement_vs_sota": selective_metrics["f1"] - best_sota_f1,
    }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="src/config/config.yaml")
    parser.add_argument("--dataset", default="HDFS")
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--output", default="outputs/balanced_hdfs_results.json")
    args = parser.parse_args()

    config = load_config(args.config)

    print("\n" + "=" * 60)
    print("实验1: 原始检测器 (无平衡策略)")
    print("=" * 60)
    original_results = []
    for seed in args.seeds:
        result = run_experiment(
            config, args.dataset, args.k_shot, seed, args.test_size, use_balanced=False
        )
        original_results.append(result)

    print("\n" + "=" * 60)
    print("实验2: 平衡检测器 (Focal Loss + 数据增强)")
    print("=" * 60)
    balanced_results = []
    for seed in args.seeds:
        result = run_experiment(
            config, args.dataset, args.k_shot, seed, args.test_size, use_balanced=True
        )
        balanced_results.append(result)

    original_f1s = [
        r["our_method"]["selective_ensemble"]["f1"] for r in original_results
    ]
    balanced_f1s = [
        r["our_method"]["selective_ensemble"]["f1"] for r in balanced_results
    ]
    original_improvements = [
        r["comparison"]["improvement_vs_sota"] for r in original_results
    ]
    balanced_improvements = [
        r["comparison"]["improvement_vs_sota"] for r in balanced_results
    ]

    print("\n" + "=" * 60)
    print("最终对比结果")
    print("=" * 60)
    print(f"{'方法':<20} {'F1 Score':<20} {'vs SOTA':<15}")
    print("-" * 55)
    print(
        f"{'原始检测器':<20} {np.mean(original_f1s):.4f} ± {np.std(original_f1s):.4f}   {np.mean(original_improvements):+.4f}"
    )
    print(
        f"{'平衡检测器':<20} {np.mean(balanced_f1s):.4f} ± {np.std(balanced_f1s):.4f}   {np.mean(balanced_improvements):+.4f}"
    )
    print("-" * 55)
    improvement = np.mean(balanced_f1s) - np.mean(original_f1s)
    print(f"平衡策略提升: {improvement:+.4f}")

    all_results = {
        "original": {
            "f1_mean": np.mean(original_f1s),
            "f1_std": np.std(original_f1s),
            "improvement_mean": np.mean(original_improvements),
            "details": original_results,
        },
        "balanced": {
            "f1_mean": np.mean(balanced_f1s),
            "f1_std": np.std(balanced_f1s),
            "improvement_mean": np.mean(balanced_improvements),
            "details": balanced_results,
        },
        "improvement_from_balanced": improvement,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n结果已保存到 {args.output}")


if __name__ == "__main__":
    main()
