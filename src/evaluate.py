import argparse
import json
from pathlib import Path
from typing import List, Dict
from utils.common import set_seed, load_config
from data.loader import LogDataLoader
from detectors import ProtoNetDetector, BiLSTMDetector, CNNDetector
from arbitration import MimicArbitration
from utils.metrics import compute_metrics


def run_ablation(
    detectors_config: Dict,
    arbitration_config: Dict,
    support_set: List,
    test_seqs: List,
    test_labels: List,
) -> Dict:
    results = {}

    for detector_name, detector_class in [
        ("protonet", ProtoNetDetector),
        ("bilstm", BiLSTMDetector),
        ("cnn", CNNDetector),
    ]:
        if detectors_config.get(detector_name, {}).get("enabled", False):
            detector = detector_class(detector_name, detectors_config[detector_name])
            detector.fit(support_set)

            predictions = []
            for seq in test_seqs[:100]:
                label, conf = detector.predict(seq)
                predictions.append(label)

            metrics = compute_metrics(test_labels[:100], predictions)
            results[f"single_{detector_name}"] = metrics

    enabled_detectors = []
    for detector_name, detector_class in [
        ("protonet", ProtoNetDetector),
        ("bilstm", BiLSTMDetector),
        ("cnn", CNNDetector),
    ]:
        if detectors_config.get(detector_name, {}).get("enabled", False):
            detector = detector_class(detector_name, detectors_config[detector_name])
            detector.fit(support_set)
            enabled_detectors.append(detector)

    if len(enabled_detectors) > 1:
        arbitration = MimicArbitration(enabled_detectors, arbitration_config)

        predictions = []
        confidences = []
        for seq in test_seqs[:100]:
            label, conf, _ = arbitration.arbitrate(seq, {})
            predictions.append(label)
            confidences.append(conf)

        metrics = compute_metrics(test_labels[:100], predictions, confidences)
        results["full_arbitration"] = metrics

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate and Run Ablation Studies")
    parser.add_argument("--config", type=str, default="src/config/config.yaml")
    parser.add_argument("--dataset", type=str, default="HDFS")
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="outputs/ablation_results.json")
    args = parser.parse_args()

    set_seed(args.seed)
    config = load_config(args.config)

    print(f"Loading {args.dataset} dataset...")
    dataset_path = Path(config["dataset"]["path"]).parent / args.dataset
    loader = LogDataLoader(
        str(dataset_path),
        window_size=config["dataset"]["window_size"],
        stride=config["dataset"]["stride"],
    )

    if args.dataset == "HDFS":
        sequences, labels, ids = loader.load_hdfs()
    elif args.dataset == "BGL":
        sequences, labels, ids = loader.load_bgl()
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    (train_seqs, train_labels), (test_seqs, test_labels) = loader.split_train_test(
        sequences, labels, test_ratio=0.3, seed=args.seed
    )

    support_set = loader.create_support_set(
        train_seqs, train_labels, k_shot=args.k_shot
    )

    print("Running ablation studies...")
    results = run_ablation(
        config["detectors"], config["arbitration"], support_set, test_seqs, test_labels
    )

    print("\n=== Ablation Results ===")
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1']:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
