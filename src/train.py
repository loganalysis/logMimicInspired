import argparse
import torch
import json
import time
from pathlib import Path
from utils.common import set_seed, load_config, ensure_dir
from data.loader import LogDataLoader
from detectors import ProtoNetDetector, BiLSTMDetector, CNNDetector
from arbitration import MimicArbitration
from utils.metrics import compute_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Mimic Arbitration System")
    parser.add_argument("--config", type=str, default="src/config/config.yaml")
    parser.add_argument("--dataset", type=str, default="HDFS")
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=int, default=200)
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

    print(f"Loaded {len(sequences)} sequences")

    (train_seqs, train_labels), (test_seqs, test_labels) = loader.split_train_test(
        sequences, labels, test_ratio=0.3, seed=args.seed
    )

    support_set = loader.create_support_set(
        train_seqs, train_labels, k_shot=args.k_shot
    )
    print(f"Created support set with {len(support_set)} samples")

    print("Initializing detectors...")
    detectors = []

    protonet_config = config["detectors"]["protonet"].copy()
    protonet_config["num_epochs"] = config["training"].get("num_epochs", 30)
    protonet_config["learning_rate"] = config["training"].get("learning_rate", 1e-3)
    if protonet_config["enabled"]:
        detector = ProtoNetDetector("protonet", protonet_config)
        detectors.append(detector)

    bilstm_config = config["detectors"]["bilstm"].copy()
    bilstm_config["num_epochs"] = config["training"].get("num_epochs", 30)
    bilstm_config["learning_rate"] = config["training"].get("learning_rate", 1e-3)
    if bilstm_config["enabled"]:
        detector = BiLSTMDetector("bilstm", bilstm_config)
        detectors.append(detector)

    cnn_config = config["detectors"]["cnn"].copy()
    cnn_config["num_epochs"] = config["training"].get("num_epochs", 30)
    cnn_config["learning_rate"] = config["training"].get("learning_rate", 1e-3)
    if cnn_config["enabled"]:
        detector = CNNDetector("cnn", cnn_config)
        detectors.append(detector)

    print(f"Initialized {len(detectors)} detectors")

    print("Training detectors on support set...")
    for detector in detectors:
        print(f"  Training {detector.name}...")
        detector.fit(support_set)
        print(f"  - {detector.name} trained")

    arbitration_config = config["arbitration"].copy()
    arbitration_config["voting_strategy"] = "dynamic"
    arbitration = MimicArbitration(detectors, arbitration_config)

    print(f"Evaluating on test set ({args.test_size} samples)...")
    predictions = []
    confidences = []

    start_time = time.time()
    for i, seq in enumerate(test_seqs[: args.test_size]):
        label, conf, details = arbitration.arbitrate(seq, {})
        predictions.append(label)
        confidences.append(conf)

        if details.get("results"):
            ground_truth = test_labels[i]
            arbitration.feedback(ground_truth, details)

    inference_time = time.time() - start_time

    metrics = compute_metrics(test_labels[: args.test_size], predictions, confidences)
    metrics["inference_time"] = inference_time

    print("\n=== Results ===")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1']:.4f}")
    print(f"Accuracy: {metrics.get('accuracy', 0):.4f}")
    print(f"Inference Time: {inference_time:.2f}s")

    print("\n=== Detector Accuracies ===")
    accuracies = arbitration.get_detector_accuracies()
    for name, acc in accuracies.items():
        print(f"  {name}: {acc:.4f}")

    print("\n=== Heterogeneity Scores ===")
    hetero_scores = arbitration.get_heterogeneity_scores()
    for name, score in hetero_scores.items():
        print(f"  {name}: {score:.4f}")

    output_dir = ensure_dir("outputs")
    results = {
        "dataset": args.dataset,
        "k_shot": args.k_shot,
        "seed": args.seed,
        "metrics": metrics,
        "detector_accuracies": accuracies,
        "heterogeneity_scores": hetero_scores,
    }
    with open(output_dir / "train_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
