"""
平衡检测器 - 针对极端不平衡数据集的改进版本
改进点：
1. Focal Loss：降低简单样本权重，关注困难样本
2. 类别权重：对少数类赋予更高权重
3. 数据增强：对少数类样本进行增强
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from detectors.base import BaseDetector


class FocalLoss(nn.Module):
    """Focal Loss - 关注困难样本"""

    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class BalancedLoss(nn.Module):
    """平衡损失 - 结合Focal Loss和类别权重"""

    def __init__(
        self,
        num_normal: int,
        num_anomaly: int,
        use_focal: bool = True,
        focal_alpha: float = 0.6,
        focal_gamma: float = 2.0,
        max_class_weight: float = 2.0,
    ):
        super().__init__()
        self.use_focal = use_focal

        total = num_normal + num_anomaly
        raw_weight_normal = total / (2 * num_normal) if num_normal > 0 else 1.0
        raw_weight_anomaly = total / (2 * num_anomaly) if num_anomaly > 0 else 1.0
        weight_normal = float(np.sqrt(raw_weight_normal))
        weight_anomaly = float(np.sqrt(raw_weight_anomaly))
        weight_normal = min(max_class_weight, max(1 / max_class_weight, weight_normal))
        weight_anomaly = min(
            max_class_weight, max(1 / max_class_weight, weight_anomaly)
        )

        self.class_weights = torch.tensor([weight_normal, weight_anomaly])
        if num_normal < num_anomaly:
            alpha_values = [focal_alpha, 1 - focal_alpha]
        elif num_anomaly < num_normal:
            alpha_values = [1 - focal_alpha, focal_alpha]
        else:
            alpha_values = [0.5, 0.5]
        self.focal_alpha = torch.tensor(alpha_values)
        self.focal_gamma = focal_gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weights = self.class_weights.to(inputs.device)

        if self.use_focal:
            ce_loss = F.cross_entropy(inputs, targets, weight=weights, reduction="none")
            pt = torch.exp(-ce_loss)
            focal_alpha = self.focal_alpha.to(inputs.device)[targets]
            focal_loss = focal_alpha * (1 - pt) ** self.focal_gamma * ce_loss
            return focal_loss.mean()
        else:
            return F.cross_entropy(inputs, targets, weight=weights)


class DataAugmenter:
    """数据增强器 - 对少数类样本进行增强"""

    @staticmethod
    def augment_sequence(sequence: List[str], num_augments: int = 2) -> List[List[str]]:
        """对日志序列进行增强"""
        augmented = [sequence]

        for _ in range(num_augments):
            aug_seq = sequence[:]

            if len(aug_seq) > 5:
                strategy = np.random.choice(["delete", "swap", "duplicate"])

                if strategy == "delete":
                    pos = np.random.randint(0, len(aug_seq))
                    aug_seq = aug_seq[:pos] + aug_seq[pos + 1 :]

                elif strategy == "swap" and len(aug_seq) > 1:
                    pos1, pos2 = np.random.choice(len(aug_seq), 2, replace=False)
                    aug_seq[pos1], aug_seq[pos2] = aug_seq[pos2], aug_seq[pos1]

                elif strategy == "duplicate":
                    pos = np.random.randint(0, len(aug_seq))
                    aug_seq = aug_seq[:pos] + [aug_seq[pos]] + aug_seq[pos:]

            augmented.append(aug_seq)

        return augmented


def _get_count(class_counts: Dict[Any, Any], label: int) -> int:
    for key in (label, str(label), "normal" if label == 0 else "anomaly"):
        if key in class_counts:
            return int(class_counts[key])
    return 0


def resolve_distribution_counts(
    labels: List[int], config: Dict[str, Any]
) -> Tuple[int, int]:
    class_counts = config.get("class_counts")
    if class_counts:
        num_normal = _get_count(class_counts, 0)
        num_anomaly = _get_count(class_counts, 1)
        if num_normal > 0 or num_anomaly > 0:
            return num_normal, num_anomaly

    return sum(1 for label in labels if label == 0), sum(1 for label in labels if label == 1)


def minority_label(num_normal: int, num_anomaly: int) -> Optional[int]:
    if num_normal == num_anomaly:
        return None
    return 0 if num_normal < num_anomaly else 1


def maybe_augment_minority(
    support_set: List[Tuple[List[str], int]],
    num_normal: int,
    num_anomaly: int,
    config: Dict[str, Any],
) -> List[Tuple[List[str], int]]:
    minority_class = minority_label(num_normal, num_anomaly)
    if minority_class is None:
        return support_set

    minority_count = min(num_normal, num_anomaly)
    majority_count = max(num_normal, num_anomaly)
    if minority_count <= 0:
        return support_set

    imbalance_ratio = majority_count / minority_count
    threshold = config.get("imbalance_threshold", 1.5)
    if imbalance_ratio < threshold:
        return support_set

    minority_samples = [s for s in support_set if s[1] == minority_class]
    if not minority_samples:
        return support_set

    max_augments = config.get("max_augments_per_sample", 1)
    num_augments = min(max_augments, max(1, int(np.ceil(imbalance_ratio)) - 1))

    augmented_set = list(support_set)
    for seq, label in minority_samples:
        aug_seqs = DataAugmenter.augment_sequence(seq, num_augments)
        for aug_seq in aug_seqs[1:]:
            augmented_set.append((aug_seq, label))

    return augmented_set


class BalancedBiLSTMDetector(BaseDetector):
    """平衡版BiLSTM检测器 - 针对不平衡数据优化"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.vocab_size = config.get("vocab_size", 10000)
        self.embedding_dim = config.get("embedding_dim", 128)
        self.hidden_size = config.get("hidden_size", 256)
        self.num_layers = config.get("num_layers", 2)
        self.num_classes = config.get("num_classes", 2)
        self.max_length = config.get("max_length", 100)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.batch_size = config.get("batch_size", 16)
        self.use_focal = config.get("use_focal", True)
        self.augment_minority = config.get("augment_minority", True)

        self._model = None
        self._optimizer = None
        self._criterion = None
        self._word_to_idx: Dict[str, int] = {}

    def _build_vocab(self, support_set: List[Tuple[List[str], int]]):
        self._word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        idx_counter = 2
        for seq, _ in support_set:
            for log in seq:
                for word in log.lower().split():
                    if word not in self._word_to_idx:
                        self._word_to_idx[word] = idx_counter
                        idx_counter = min(idx_counter + 1, self.vocab_size - 1)

    def _tokenize_batch(
        self, sequences: List[List[str]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_tokens = []
        max_len = 0
        for seq in sequences:
            tokens = []
            for log in seq[: self.max_length]:
                for word in log.lower().split():
                    tokens.append(self._word_to_idx.get(word, 1))
            batch_tokens.append(tokens)
            max_len = max(max_len, len(tokens))

        max_len = max(max_len, 1)
        padded = torch.zeros(len(sequences), max_len, dtype=torch.long)
        mask = torch.zeros(len(sequences), max_len, dtype=torch.bool)
        for i, tokens in enumerate(batch_tokens):
            if tokens:
                padded[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
                mask[i, : len(tokens)] = True

        return padded, mask

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        self._build_vocab(support_set)

        labels = [s[1] for s in support_set]
        dist_normal, dist_anomaly = resolve_distribution_counts(labels, self.config)

        if self.augment_minority:
            support_set = maybe_augment_minority(
                support_set, dist_normal, dist_anomaly, self.config
            )

        self._model = BiLSTMAttention(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_classes=self.num_classes,
        )
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        self._criterion = BalancedLoss(
            dist_normal,
            dist_anomaly,
            use_focal=self.use_focal,
            focal_alpha=self.config.get("focal_alpha", 0.6),
            max_class_weight=self.config.get("max_class_weight", 2.0),
        )

        sequences = [s[0] for s in support_set]
        labels_tensor = torch.tensor([s[1] for s in support_set], dtype=torch.long)

        for epoch in range(self.num_epochs):
            self._model.train()
            total_loss = 0.0

            indices = torch.randperm(len(sequences))
            for i in range(0, len(sequences), self.batch_size):
                batch_idx = indices[i : i + self.batch_size]
                batch_seqs = [sequences[j] for j in batch_idx]
                batch_labels = labels_tensor[batch_idx]

                padded, mask = self._tokenize_batch(batch_seqs)

                self._optimizer.zero_grad()
                logits = self._model(padded, mask)
                loss = self._criterion(logits, batch_labels)
                loss.backward()
                self._optimizer.step()

                total_loss += loss.item()

        self._fitted = True

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or self._model is None:
            return 0, 0.5

        self._model.eval()
        padded, mask = self._tokenize_batch([log_sequence])

        with torch.no_grad():
            logits = self._model(padded, mask)
            probs = torch.softmax(logits, dim=-1)
            pred_label = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_label].item()

        return int(pred_label), float(confidence)


class BalancedCNNDetector(BaseDetector):
    """平衡版CNN检测器 - 针对不平衡数据优化"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.vocab_size = config.get("vocab_size", 10000)
        self.embedding_dim = config.get("embedding_dim", 128)
        self.num_filters = config.get("num_filters", 128)
        self.filter_sizes = config.get("filter_sizes", [3, 4, 5])
        self.num_classes = config.get("num_classes", 2)
        self.max_length = config.get("max_length", 100)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.batch_size = config.get("batch_size", 16)
        self.use_focal = config.get("use_focal", True)
        self.augment_minority = config.get("augment_minority", True)

        self._model = None
        self._optimizer = None
        self._criterion = None
        self._word_to_idx: Dict[str, int] = {}

    def _build_vocab(self, support_set: List[Tuple[List[str], int]]):
        self._word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        idx_counter = 2
        for seq, _ in support_set:
            for log in seq:
                for word in log.lower().split():
                    if word not in self._word_to_idx:
                        self._word_to_idx[word] = idx_counter
                        idx_counter = min(idx_counter + 1, self.vocab_size - 1)

    def _tokenize_batch(self, sequences: List[List[str]]) -> torch.Tensor:
        batch_tokens = []
        max_len = 0
        for seq in sequences:
            tokens = []
            for log in seq[: self.max_length]:
                for word in log.lower().split():
                    tokens.append(self._word_to_idx.get(word, 1))
            batch_tokens.append(tokens)
            max_len = max(max_len, len(tokens))

        max_len = max(max_len, max(self.filter_sizes))
        padded = torch.zeros(len(sequences), max_len, dtype=torch.long)
        for i, tokens in enumerate(batch_tokens):
            if tokens:
                padded[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)

        return padded

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        self._build_vocab(support_set)

        labels = [s[1] for s in support_set]
        dist_normal, dist_anomaly = resolve_distribution_counts(labels, self.config)

        if self.augment_minority:
            support_set = maybe_augment_minority(
                support_set, dist_normal, dist_anomaly, self.config
            )

        self._model = TextCNN(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            num_filters=self.num_filters,
            filter_sizes=self.filter_sizes,
            num_classes=self.num_classes,
        )
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        self._criterion = BalancedLoss(
            dist_normal,
            dist_anomaly,
            use_focal=self.use_focal,
            focal_alpha=self.config.get("focal_alpha", 0.6),
            max_class_weight=self.config.get("max_class_weight", 2.0),
        )

        sequences = [s[0] for s in support_set]
        labels_tensor = torch.tensor([s[1] for s in support_set], dtype=torch.long)

        for epoch in range(self.num_epochs):
            self._model.train()
            total_loss = 0.0

            indices = torch.randperm(len(sequences))
            for i in range(0, len(sequences), self.batch_size):
                batch_idx = indices[i : i + self.batch_size]
                batch_seqs = [sequences[j] for j in batch_idx]
                batch_labels = labels_tensor[batch_idx]

                padded = self._tokenize_batch(batch_seqs)

                self._optimizer.zero_grad()
                logits = self._model(padded)
                loss = self._criterion(logits, batch_labels)
                loss.backward()
                self._optimizer.step()

                total_loss += loss.item()

        self._fitted = True

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or self._model is None:
            return 0, 0.5

        self._model.eval()
        padded = self._tokenize_batch([log_sequence])

        with torch.no_grad():
            logits = self._model(padded)
            probs = torch.softmax(logits, dim=-1)
            pred_label = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_label].item()

        return int(pred_label), float(confidence)


class BalancedProtoNetDetector(BaseDetector):
    """平衡版ProtoNet检测器 - 针对不平衡数据优化"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.embedding_dim = config.get("embedding_dim", 128)
        self.hidden_dim = config.get("hidden_dim", 256)
        self.prototype_dim = config.get("prototype_dim", 256)
        self.vocab_size = config.get("vocab_size", 10000)
        self.max_length = config.get("max_length", 100)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.augment_minority = config.get("augment_minority", True)

        self.encoder = LogEncoder(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
        )
        self.prototype_layer = nn.Linear(self.hidden_dim * 2, self.prototype_dim)
        self.prototypes: Dict[int, torch.Tensor] = {}
        self.prototype_counts: Dict[int, int] = {}
        self.prototype_weights: Dict[int, float] = {}
        self.optimizer = None
        self._word_to_idx: Dict[str, int] = {}

    def _build_vocab(self, support_set: List[Tuple[List[str], int]]):
        self._word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        idx_counter = 2
        for seq, _ in support_set:
            for log in seq:
                for word in log.lower().split():
                    if word not in self._word_to_idx:
                        self._word_to_idx[word] = idx_counter
                        idx_counter = min(idx_counter + 1, self.vocab_size - 1)

    def _tokenize(self, log_sequence: List[str]) -> torch.Tensor:
        tokens = []
        for log in log_sequence[: self.max_length]:
            words = log.lower().split()
            for word in words:
                if word in self._word_to_idx:
                    tokens.append(self._word_to_idx[word])
        if not tokens:
            tokens = [0]
        return torch.tensor(tokens, dtype=torch.long)

    def _encode_batch(self, sequences: List[List[str]]) -> torch.Tensor:
        batch_tokens = []
        max_len = 0
        for seq in sequences:
            tokens = self._tokenize(seq)
            batch_tokens.append(tokens)
            max_len = max(max_len, len(tokens))

        padded = torch.zeros(len(sequences), max_len, dtype=torch.long)
        mask = torch.zeros(len(sequences), max_len, dtype=torch.bool)
        for i, tokens in enumerate(batch_tokens):
            padded[i, : len(tokens)] = tokens
            mask[i, : len(tokens)] = True

        return self.encoder(padded, mask)

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        self._build_vocab(support_set)

        labels = [s[1] for s in support_set]
        dist_normal, dist_anomaly = resolve_distribution_counts(labels, self.config)

        if self.augment_minority:
            support_set = maybe_augment_minority(
                support_set, dist_normal, dist_anomaly, self.config
            )

        sequences = [s[0] for s in support_set]
        labels = [s[1] for s in support_set]

        embeddings = self._encode_batch(sequences)

        embeddings_by_label: Dict[int, List[torch.Tensor]] = {}
        for emb, label in zip(embeddings, labels):
            label_val = int(label)
            if label_val not in embeddings_by_label:
                embeddings_by_label[label_val] = []
            embeddings_by_label[label_val].append(emb)

        total_samples = dist_normal + dist_anomaly
        distribution_counts = {0: dist_normal, 1: dist_anomaly}
        with torch.no_grad():
            for label, embs in embeddings_by_label.items():
                proto = torch.stack(embs).mean(dim=0)
                proto = self.prototype_layer(proto)
                self.prototypes[label] = proto
                self.prototype_counts[label] = len(embs)
                count = max(1, distribution_counts.get(label, len(embs)))
                self.prototype_weights[label] = total_samples / (2 * count)

        self._train_prototypes(support_set)
        self._fitted = True

    def _train_prototypes(self, support_set: List[Tuple[List[str], int]]):
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.prototype_layer.parameters()),
            lr=self.lr,
        )

        sequences = [s[0] for s in support_set]
        labels = torch.tensor([s[1] for s in support_set], dtype=torch.long)

        for epoch in range(self.num_epochs):
            self.encoder.train()
            self.prototype_layer.train()

            self.optimizer.zero_grad()

            embeddings = self._encode_batch(sequences)
            projected = self.prototype_layer(embeddings)

            loss = torch.tensor(0.0, requires_grad=True)
            for i, (emb, label) in enumerate(zip(projected, labels)):
                label_val = label.item()
                weight = self.prototype_weights.get(label_val, 1.0)

                for cls, proto in self.prototypes.items():
                    dist = F.mse_loss(emb, proto, reduction="sum")
                    if cls == label_val:
                        loss = loss + dist * 0.1 * weight
                    else:
                        loss = loss + F.relu(1.0 - dist) * 0.05

            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                for label_val in set(labels.tolist()):
                    mask = labels == label_val
                    class_embs = projected[mask]
                    if len(class_embs) > 0:
                        self.prototypes[label_val] = class_embs.mean(dim=0)

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or not self.prototypes:
            return 0, 0.5

        self.encoder.eval()
        self.prototype_layer.eval()

        with torch.no_grad():
            embedding = self._encode_batch([log_sequence])[0]
            projected = self.prototype_layer(embedding)

            distances = {}
            weighted_distances = {}
            for label, proto in self.prototypes.items():
                dist = F.mse_loss(projected, proto, reduction="sum").item()
                distances[label] = dist
                weight = self.prototype_weights.get(label, 1.0)
                weighted_distances[label] = dist / weight

            if not distances:
                return 0, 0.5

            best_label = min(weighted_distances, key=weighted_distances.get)
            min_dist = distances[best_label]
            max_dist = max(distances.values())
            confidence = 1.0 - (min_dist / (max_dist + 1e-6))
            confidence = max(0.0, min(1.0, confidence))

        return int(best_label), float(confidence)


class BiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        embedded = self.embedding(x)
        outputs, _ = self.lstm(embedded)

        attn_weights = self.attention(outputs).squeeze(-1)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(~mask, float("-inf"))
        attn_weights = F.softmax(attn_weights, dim=-1)

        context = torch.bmm(attn_weights.unsqueeze(1), outputs).squeeze(1)
        logits = self.classifier(context)
        return logits


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_filters: int,
        filter_sizes: List[int],
        num_classes: int,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=k) for k in filter_sizes]
        )
        self.classifier = nn.Sequential(
            nn.Linear(num_filters * len(filter_sizes), 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)

        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)

        concat = torch.cat(conv_outputs, dim=1)
        logits = self.classifier(concat)
        return logits


class LogEncoder(nn.Module):
    def __init__(
        self, vocab_size: int = 10000, embedding_dim: int = 128, hidden_dim: int = 256
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        embedded = self.embedding(x)
        outputs, _ = self.lstm(embedded)
        attn_weights = self.attention(outputs).squeeze(-1)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(~mask, float("-inf"))
        attn_weights = F.softmax(attn_weights, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), outputs).squeeze(1)
        return context
