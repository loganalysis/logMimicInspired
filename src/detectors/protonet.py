import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from detectors.base import BaseDetector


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


class ProtoNetDetector(BaseDetector):
    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.embedding_dim = config.get("embedding_dim", 128)
        self.hidden_dim = config.get("hidden_dim", 256)
        self.prototype_dim = config.get("prototype_dim", 256)
        self.vocab_size = config.get("vocab_size", 10000)
        self.max_length = config.get("max_length", 100)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)

        self.encoder = LogEncoder(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
        )
        self.prototype_layer = nn.Linear(self.hidden_dim * 2, self.prototype_dim)
        self.prototypes: Dict[int, torch.Tensor] = {}
        self.prototype_counts: Dict[int, int] = {}
        self.optimizer = None
        self._word_to_idx: Dict[str, int] = {}
        self._idx_counter = 1

    def _tokenize(self, log_sequence: List[str]) -> torch.Tensor:
        tokens = []
        for log in log_sequence[: self.max_length]:
            words = log.lower().split()
            for word in words:
                if word not in self._word_to_idx:
                    self._word_to_idx[word] = self._idx_counter
                    self._idx_counter = min(self._idx_counter + 1, self.vocab_size - 1)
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

        sequences = [s[0] for s in support_set]
        labels = [s[1] for s in support_set]

        embeddings = self._encode_batch(sequences)

        embeddings_by_label: Dict[int, List[torch.Tensor]] = {}
        for emb, label in zip(embeddings, labels):
            label_val = int(label)
            if label_val not in embeddings_by_label:
                embeddings_by_label[label_val] = []
            embeddings_by_label[label_val].append(emb)

        with torch.no_grad():
            for label, embs in embeddings_by_label.items():
                proto = torch.stack(embs).mean(dim=0)
                proto = self.prototype_layer(proto)
                self.prototypes[label] = proto
                self.prototype_counts[label] = len(embs)

        self._train_prototypes(support_set)

        self._fitted = True

    def _build_vocab(self, support_set: List[Tuple[List[str], int]]):
        self._word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        self._idx_counter = 2
        for seq, _ in support_set:
            for log in seq:
                for word in log.lower().split():
                    if word not in self._word_to_idx:
                        self._word_to_idx[word] = self._idx_counter
                        self._idx_counter = min(
                            self._idx_counter + 1, self.vocab_size - 1
                        )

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
                for cls, proto in self.prototypes.items():
                    dist = F.mse_loss(emb, proto, reduction="sum")
                    if cls == label_val:
                        loss = loss + dist * 0.1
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
            for label, proto in self.prototypes.items():
                dist = F.mse_loss(projected, proto, reduction="sum").item()
                distances[label] = dist

            if not distances:
                return 0, 0.5

            best_label = min(distances, key=distances.get)
            min_dist = distances[best_label]

            max_dist = max(distances.values())
            confidence = 1.0 - (min_dist / (max_dist + 1e-6))
            confidence = max(0.0, min(1.0, confidence))

        return int(best_label), float(confidence)

    def get_embedding(self, log_sequence: List[str]) -> np.ndarray:
        self.encoder.eval()
        with torch.no_grad():
            embedding = self._encode_batch([log_sequence])[0]
            projected = self.prototype_layer(embedding)
        return projected.numpy()

    def compute_heterogeneity(self, other_prototypes: Dict[int, torch.Tensor]) -> float:
        if not self.prototypes or not other_prototypes:
            return 1.0

        heterogeneity_scores = []
        for label in self.prototypes:
            if label in other_prototypes:
                sim = F.cosine_similarity(
                    self.prototypes[label].unsqueeze(0),
                    other_prototypes[label].unsqueeze(0),
                ).item()
                heterogeneity_scores.append(1 - abs(sim))

        return float(np.mean(heterogeneity_scores)) if heterogeneity_scores else 1.0
