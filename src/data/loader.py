import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import defaultdict


class LogDataLoader:
    def __init__(self, dataset_path: str, window_size: int = 20, stride: int = 10):
        self.dataset_path = Path(dataset_path)
        self.window_size = window_size
        self.stride = stride

    def load_hdfs(self) -> Tuple[List[List[str]], List[int], List[str]]:
        log_file = self.dataset_path / "HDFS.log"
        label_file = self.dataset_path / "preprocessed" / "anomaly_label.csv"

        if not log_file.exists():
            raise FileNotFoundError(f"Log file not found: {log_file}")

        block_logs: Dict[str, List[str]] = defaultdict(list)

        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    block_id = None
                    for part in parts:
                        if part.startswith("blk_"):
                            block_id = part
                            break
                    if block_id:
                        block_logs[block_id].append(line)

        labels_df = pd.read_csv(label_file)
        label_map = dict(zip(labels_df["BlockId"], labels_df["Label"]))

        sequences = []
        labels = []
        block_ids = []

        for block_id, logs in block_logs.items():
            if block_id in label_map:
                sequences.append(logs[: self.window_size])
                label_str = label_map[block_id]
                labels.append(1 if label_str == "Anomaly" else 0)
                block_ids.append(block_id)

        return sequences, labels, block_ids

    def load_bgl(self) -> Tuple[List[List[str]], List[int], List[str]]:
        log_file = self.dataset_path / "BGL.log"

        if not log_file.exists():
            raise FileNotFoundError(f"Log file not found: {log_file}")

        sequences = []
        labels = []
        seq_ids = []

        current_window = []
        seq_counter = 0

        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                # In BGL, "-" marks non-alert messages; other tags are alerts.
                label = 0 if len(parts) > 0 and parts[0] == "-" else 1

                current_window.append(line)

                if len(current_window) >= self.window_size:
                    sequences.append(current_window[-self.window_size :])
                    labels.append(label)
                    seq_ids.append(f"bgl_{seq_counter}")
                    seq_counter += 1
                    current_window = current_window[self.stride :]

        return sequences, labels, seq_ids

    def create_support_set(
        self,
        sequences: List[List[str]],
        labels: List[int],
        k_shot: int = 5,
        seed: int = 42,
    ) -> List[Tuple[List[str], int]]:
        np.random.seed(seed)

        normal_indices = [i for i, l in enumerate(labels) if l == 0]
        anomaly_indices = [i for i, l in enumerate(labels) if l == 1]

        support_set = []

        if normal_indices:
            selected_normal = np.random.choice(
                normal_indices, min(k_shot, len(normal_indices)), replace=False
            )
            for idx in selected_normal:
                support_set.append((sequences[idx], 0))

        if anomaly_indices:
            selected_anomaly = np.random.choice(
                anomaly_indices, min(k_shot, len(anomaly_indices)), replace=False
            )
            for idx in selected_anomaly:
                support_set.append((sequences[idx], 1))

        return support_set

    def split_train_test(
        self,
        sequences: List[List[str]],
        labels: List[int],
        test_ratio: float = 0.3,
        seed: int = 42,
    ) -> Tuple:
        np.random.seed(seed)
        indices = np.random.permutation(len(sequences))
        test_size = int(len(sequences) * test_ratio)

        test_indices = indices[:test_size]
        train_indices = indices[test_size:]

        train_seqs = [sequences[i] for i in train_indices]
        train_labels = [labels[i] for i in train_indices]
        test_seqs = [sequences[i] for i in test_indices]
        test_labels = [labels[i] for i in test_indices]

        return (train_seqs, train_labels), (test_seqs, test_labels)

    def load_openstack(self) -> Tuple[List[List[str]], List[int], List[str]]:
        """Load OpenStack logs from normal and abnormal files"""
        parent_path = self.dataset_path.parent
        normal_files = [
            parent_path / "openstack_normal1.log",
            parent_path / "openstack_normal2.log",
        ]
        abnormal_file = parent_path / "openstack_abnormal.log"

        sequences = []
        labels = []
        seq_ids = []

        current_window = []
        seq_counter = 0

        for normal_file in normal_files:
            if normal_file.exists():
                with open(normal_file, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        current_window.append(line)
                        if len(current_window) >= self.window_size:
                            sequences.append(current_window[-self.window_size :])
                            labels.append(0)
                            seq_ids.append(f"openstack_normal_{seq_counter}")
                            seq_counter += 1
                            current_window = current_window[self.stride :]

        current_window = []
        if abnormal_file.exists():
            with open(abnormal_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    current_window.append(line)
                    if len(current_window) >= self.window_size:
                        sequences.append(current_window[-self.window_size :])
                        labels.append(1)
                        seq_ids.append(f"openstack_abnormal_{seq_counter}")
                        seq_counter += 1
                        current_window = current_window[self.stride :]

        return sequences, labels, seq_ids

    def load_hadoop(self) -> Tuple[List[List[str]], List[int], List[str]]:
        """Load Hadoop/YARN application logs from application_* directories"""
        sequences = []
        labels = []
        seq_ids = []

        parent_path = self.dataset_path.parent
        app_dirs = sorted(parent_path.glob("application_*"))
        seq_counter = 0

        normal_apps = {
            "application_1445087491445_0005",
            "application_1445087491445_0007",
            "application_1445175094696_0005",
            "application_1445062781478_0011",
            "application_1445062781478_0016",
            "application_1445062781478_0019",
            "application_1445076437777_0002",
            "application_1445076437777_0005",
            "application_1445144423722_0021",
            "application_1445144423722_0024",
            "application_1445182159119_0012",
        }

        for app_dir in app_dirs[:50]:
            app_name = app_dir.name
            is_normal = app_name in normal_apps

            log_files = list(app_dir.glob("*.log"))

            for log_file in log_files:
                current_window = []
                try:
                    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            current_window.append(line)
                            if len(current_window) >= self.window_size:
                                sequences.append(current_window[-self.window_size :])
                                labels.append(0 if is_normal else 1)
                                seq_ids.append(f"hadoop_{seq_counter}")
                                seq_counter += 1
                                current_window = current_window[self.stride :]
                except Exception:
                    continue

        return sequences, labels, seq_ids
