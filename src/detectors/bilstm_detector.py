import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from detectors.base import BaseDetector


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


class BiLSTMDetector(BaseDetector):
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

        self._model = None
        self._optimizer = None
        self._word_to_idx: Dict[str, int] = {}
        self._idx_counter = 1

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

        self._model = BiLSTMAttention(
            vocab_size=self.vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_classes=self.num_classes,
        )
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        sequences = [s[0] for s in support_set]
        labels = torch.tensor([s[1] for s in support_set], dtype=torch.long)

        for epoch in range(self.num_epochs):
            self._model.train()
            total_loss = 0.0

            indices = torch.randperm(len(sequences))
            for i in range(0, len(sequences), self.batch_size):
                batch_idx = indices[i : i + self.batch_size]
                batch_seqs = [sequences[j] for j in batch_idx]
                batch_labels = labels[batch_idx]

                padded, mask = self._tokenize_batch(batch_seqs)

                self._optimizer.zero_grad()
                logits = self._model(padded, mask)
                loss = F.cross_entropy(logits, batch_labels)
                loss.backward()
                self._optimizer.step()

                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / (len(sequences) // self.batch_size + 1)
                print(
                    f"  BiLSTM Epoch {epoch + 1}/{self.num_epochs}, Loss: {avg_loss:.4f}"
                )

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

    def get_embedding(self, log_sequence: List[str]) -> np.ndarray:
        if not self._fitted or self._model is None:
            return np.zeros(self.hidden_size * 2, dtype=np.float32)

        self._model.eval()
        padded, mask = self._tokenize_batch([log_sequence])

        with torch.no_grad():
            embedded = self._model.embedding(padded)
            outputs, _ = self._model.lstm(embedded)
            attn_weights = self._model.attention(outputs).squeeze(-1)
            attn_weights = attn_weights.masked_fill(~mask, float("-inf"))
            attn_weights = F.softmax(attn_weights, dim=-1)
            context = torch.bmm(attn_weights.unsqueeze(1), outputs).squeeze(1)

        return context.numpy()
