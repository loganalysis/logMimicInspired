"""
SOTA基线方法实现：DeepLog, LogAnomaly, LogRobust
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from collections import Counter
from detectors.base import BaseDetector


class DeepLog(BaseDetector):
    """DeepLog: 基于LSTM的日志异常检测（模板预测方法）"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.hidden_size = config.get("hidden_size", 128)
        self.num_layers = config.get("num_layers", 2)
        self.num_candidates = config.get("num_candidates", 9)
        self.embedding_dim = config.get("embedding_dim", 64)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.window_size = config.get("window_size", 10)

        self.template_to_idx: Dict[str, int] = {}
        self.idx_to_template: Dict[int, str] = {}
        self.vocab_size = 1
        self.model: Optional[nn.Module] = None
        self._fitted = False

    def _extract_template(self, log: str) -> str:
        """提取日志模板（简化版）"""
        import re

        template = log.lower()
        template = re.sub(r"\d+", "<NUM>", template)
        template = re.sub(r"0x[0-9a-f]+", "<HEX>", template)
        template = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "<EMAIL>", template)
        template = re.sub(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "<IP>", template)
        words = template.split()[:10]
        return " ".join(words)

    def _build_vocab(self, sequences: List[List[str]]):
        """构建模板词汇表"""
        template_counter = Counter()
        for seq in sequences:
            for log in seq:
                template = self._extract_template(log)
                template_counter[template] += 1

        self.template_to_idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx_to_template = {0: "<PAD>", 1: "<UNK>"}

        for template, _ in template_counter.most_common(9998):
            idx = len(self.template_to_idx)
            self.template_to_idx[template] = idx
            self.idx_to_template[idx] = template

        self.vocab_size = len(self.template_to_idx)

    def _encode_sequence(self, seq: List[str]) -> List[int]:
        """将日志序列编码为模板索引序列"""
        indices = []
        for log in seq:
            template = self._extract_template(log)
            idx = self.template_to_idx.get(template, 1)
            indices.append(idx)
        return indices

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        sequences = [s[0] for s in support_set]
        self._build_vocab(sequences)

        class _DeepLogModel(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_size, num_layers):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(
                    embed_dim, hidden_size, num_layers, batch_first=True, dropout=0.1
                )
                self.fc = nn.Linear(hidden_size, vocab_size)

            def forward(self, x):
                embedded = self.embedding(x)
                output, _ = self.lstm(embedded)
                logits = self.fc(output[:, -1, :])
                return logits

        self.model = _DeepLogModel(
            self.vocab_size, self.embedding_dim, self.hidden_size, self.num_layers
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        train_data = []
        for seq in sequences:
            indices = self._encode_sequence(seq)
            for i in range(len(indices) - self.window_size):
                window = indices[i : i + self.window_size]
                target = indices[i + self.window_size]
                train_data.append((window, target))

        if len(train_data) < 10:
            for _ in range(10):
                for seq in sequences:
                    indices = self._encode_sequence(seq)
                    for i in range(max(0, len(indices) - self.window_size)):
                        start = i
                        end = min(i + self.window_size, len(indices) - 1)
                        if end > start:
                            window = indices[start:end]
                            target = indices[end] if end < len(indices) else 0
                            train_data.append((window, target))

        if not train_data:
            self._fitted = True
            return

        for epoch in range(self.num_epochs):
            self.model.train()
            total_loss = 0
            np.random.shuffle(train_data)

            batch_size = min(32, len(train_data))
            for i in range(0, len(train_data), batch_size):
                batch = train_data[i : i + batch_size]
                windows = [torch.tensor(b[0], dtype=torch.long) for b in batch]
                targets = torch.tensor([b[1] for b in batch], dtype=torch.long)

                max_len = max(len(w) for w in windows)
                padded = torch.zeros(len(windows), max_len, dtype=torch.long)
                for j, w in enumerate(windows):
                    padded[j, : len(w)] = w

                optimizer.zero_grad()
                logits = self.model(padded)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        self._fitted = True

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or self.model is None:
            return 0, 0.5

        self.model.eval()
        indices = self._encode_sequence(log_sequence)

        if len(indices) < self.window_size + 1:
            return 0, 0.5

        with torch.no_grad():
            window = torch.tensor(
                [indices[-self.window_size - 1 : -1]], dtype=torch.long
            )
            logits = self.model(window)
            probs = F.softmax(logits, dim=-1)

            top_k = torch.topk(probs[0], min(self.num_candidates, self.vocab_size))
            predicted_templates = set(top_k.indices.tolist())

            actual_template = indices[-1] if indices else 0

            if actual_template in predicted_templates:
                return 0, float(top_k.values[0].item())
            else:
                return 1, 1.0 - float(probs[0, actual_template].item())


class LogAnomaly(BaseDetector):
    """LogAnomaly: 基于模板嵌入的异常检测"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.embedding_dim = config.get("embedding_dim", 64)
        self.hidden_size = config.get("hidden_size", 128)
        self.window_size = config.get("window_size", 10)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.threshold = config.get("threshold", 0.5)

        self.template_to_idx: Dict[str, int] = {}
        self.vocab_size = 1
        self.model: Optional[nn.Module] = None
        self._fitted = False

    def _extract_template(self, log: str) -> str:
        import re

        template = log.lower()
        template = re.sub(r"\d+", "<NUM>", template)
        template = re.sub(r"0x[0-9a-f]+", "<HEX>", template)
        words = template.split()[:8]
        return " ".join(words)

    def _build_vocab(self, sequences: List[List[str]]):
        template_counter = Counter()
        for seq in sequences:
            for log in seq:
                template = self._extract_template(log)
                template_counter[template] += 1

        self.template_to_idx = {"<PAD>": 0, "<UNK>": 1}
        for template, _ in template_counter.most_common(9998):
            self.template_to_idx[template] = len(self.template_to_idx)
        self.vocab_size = len(self.template_to_idx)

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        sequences = [s[0] for s in support_set]
        labels = [s[1] for s in support_set]
        self._build_vocab(sequences)

        class _LogAnomalyModel(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_size):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(
                    embed_dim, hidden_size, batch_first=True, bidirectional=True
                )
                self.fc = nn.Linear(hidden_size * 2, 2)

            def forward(self, x):
                embedded = self.embedding(x)
                output, (h_n, _) = self.lstm(embedded)
                h_cat = torch.cat([h_n[0], h_n[1]], dim=1)
                logits = self.fc(h_cat)
                return logits

        self.model = _LogAnomalyModel(
            self.vocab_size, self.embedding_dim, self.hidden_size
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        train_data = []
        for seq, label in zip(sequences, labels):
            indices = [
                self.template_to_idx.get(self._extract_template(log), 1) for log in seq
            ]
            if indices:
                train_data.append((indices, label))

        if not train_data:
            self._fitted = True
            return

        for epoch in range(self.num_epochs):
            self.model.train()
            total_loss = 0

            for indices, label in train_data:
                x = torch.tensor([indices], dtype=torch.long)
                y = torch.tensor([label], dtype=torch.long)

                optimizer.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        self._fitted = True

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or self.model is None:
            return 0, 0.5

        self.model.eval()
        indices = [
            self.template_to_idx.get(self._extract_template(log), 1)
            for log in log_sequence
        ]

        if not indices:
            return 0, 0.5

        with torch.no_grad():
            x = torch.tensor([indices], dtype=torch.long)
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred].item()

        return pred, confidence


class LogRobust(BaseDetector):
    """LogRobust: 基于注意力机制的日志异常检测"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.embedding_dim = config.get("embedding_dim", 128)
        self.hidden_size = config.get("hidden_size", 256)
        self.num_heads = config.get("num_heads", 4)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.max_length = config.get("max_length", 100)

        self._word_to_idx: Dict[str, int] = {}
        self.vocab_size = 1
        self.model: Optional[nn.Module] = None
        self._fitted = False

    def _build_vocab(self, sequences: List[List[str]]):
        word_counter = Counter()
        for seq in sequences:
            for log in seq:
                for word in log.lower().split():
                    word_counter[word] += 1

        self._word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        for word, _ in word_counter.most_common(9998):
            self._word_to_idx[word] = len(self._word_to_idx)
        self.vocab_size = len(self._word_to_idx)

    def _encode_log(self, log: str) -> List[int]:
        words = log.lower().split()[: self.max_length]
        return [self._word_to_idx.get(w, 1) for w in words]

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        sequences = [s[0] for s in support_set]
        labels = [s[1] for s in support_set]
        self._build_vocab(sequences)

        class _LogRobustModel(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_size, num_heads):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.attention = nn.MultiheadAttention(
                    embed_dim, num_heads, batch_first=True
                )
                self.fc1 = nn.Linear(embed_dim, hidden_size)
                self.fc2 = nn.Linear(hidden_size, 2)
                self.dropout = nn.Dropout(0.1)

            def forward(self, x, mask=None):
                embedded = self.embedding(x)
                attn_out, _ = self.attention(
                    embedded, embedded, embedded, key_padding_mask=mask
                )
                pooled = attn_out.mean(dim=1)
                h = F.relu(self.fc1(pooled))
                h = self.dropout(h)
                logits = self.fc2(h)
                return logits

        self.model = _LogRobustModel(
            self.vocab_size, self.embedding_dim, self.hidden_size, self.num_heads
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        train_data = []
        for seq, label in zip(sequences, labels):
            log_text = " ".join(seq)
            indices = self._encode_log(log_text)
            if indices:
                train_data.append((indices, label))

        if not train_data:
            self._fitted = True
            return

        for epoch in range(self.num_epochs):
            self.model.train()
            total_loss = 0

            for indices, label in train_data:
                x = torch.tensor([indices], dtype=torch.long)
                y = torch.tensor([label], dtype=torch.long)

                optimizer.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        self._fitted = True

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or self.model is None:
            return 0, 0.5

        self.model.eval()
        log_text = " ".join(log_sequence)
        indices = self._encode_log(log_text)

        if not indices:
            return 0, 0.5

        with torch.no_grad():
            x = torch.tensor([indices], dtype=torch.long)
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred].item()

        return pred, confidence


class PLELog(BaseDetector):
    """PLELog: 基于概率标签嵌入的日志异常检测"""

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.embedding_dim = config.get("embedding_dim", 128)
        self.hidden_size = config.get("hidden_size", 256)
        self.lr = config.get("learning_rate", 1e-3)
        self.num_epochs = config.get("num_epochs", 50)
        self.max_length = config.get("max_length", 100)

        self._word_to_idx: Dict[str, int] = {}
        self.vocab_size = 1
        self.model: Optional[nn.Module] = None
        self.prototype_normal: Optional[torch.Tensor] = None
        self.prototype_anomaly: Optional[torch.Tensor] = None
        self._fitted = False

    def _build_vocab(self, sequences: List[List[str]]):
        word_counter = Counter()
        for seq in sequences:
            for log in seq:
                for word in log.lower().split():
                    word_counter[word] += 1

        self._word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        for word, _ in word_counter.most_common(9998):
            self._word_to_idx[word] = len(self._word_to_idx)
        self.vocab_size = len(self._word_to_idx)

    def _encode_log(self, log: str) -> List[int]:
        words = log.lower().split()[: self.max_length]
        return [self._word_to_idx.get(w, 1) for w in words]

    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        sequences = [s[0] for s in support_set]
        labels = [s[1] for s in support_set]
        self._build_vocab(sequences)

        class _Encoder(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_size):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(
                    embed_dim, hidden_size, batch_first=True, bidirectional=True
                )

            def forward(self, x):
                embedded = self.embedding(x)
                output, (h_n, _) = self.lstm(embedded)
                h_cat = torch.cat([h_n[0], h_n[1]], dim=1)
                return h_cat

        self.model = _Encoder(self.vocab_size, self.embedding_dim, self.hidden_size)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        embeddings_normal = []
        embeddings_anomaly = []

        for seq, label in zip(sequences, labels):
            log_text = " ".join(seq)
            indices = self._encode_log(log_text)
            if indices:
                x = torch.tensor([indices], dtype=torch.long)
                with torch.no_grad():
                    emb = self.model(x)
                if label == 0:
                    embeddings_normal.append(emb)
                else:
                    embeddings_anomaly.append(emb)

        if embeddings_normal:
            self.prototype_normal = torch.cat(embeddings_normal, dim=0).mean(
                dim=0, keepdim=True
            )
        if embeddings_anomaly:
            self.prototype_anomaly = torch.cat(embeddings_anomaly, dim=0).mean(
                dim=0, keepdim=True
            )

        for epoch in range(self.num_epochs):
            self.model.train()
            total_loss = 0

            for seq, label in zip(sequences, labels):
                log_text = " ".join(seq)
                indices = self._encode_log(log_text)
                if not indices:
                    continue

                x = torch.tensor([indices], dtype=torch.long)
                emb = self.model(x)

                if (
                    self.prototype_normal is not None
                    and self.prototype_anomaly is not None
                ):
                    dist_normal = F.mse_loss(emb, self.prototype_normal)
                    dist_anomaly = F.mse_loss(emb, self.prototype_anomaly)

                    target_dist = 0.0 if label == 0 else 1.0
                    pred_dist = torch.sigmoid(dist_anomaly - dist_normal)
                    loss = F.binary_cross_entropy(
                        pred_dist, torch.tensor([target_dist])
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

        self._fitted = True

    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        if not self._fitted or self.model is None:
            return 0, 0.5

        if self.prototype_normal is None or self.prototype_anomaly is None:
            return 0, 0.5

        self.model.eval()
        log_text = " ".join(log_sequence)
        indices = self._encode_log(log_text)

        if not indices:
            return 0, 0.5

        with torch.no_grad():
            x = torch.tensor([indices], dtype=torch.long)
            emb = self.model(x)

            dist_normal = F.mse_loss(emb, self.prototype_normal).item()
            dist_anomaly = F.mse_loss(emb, self.prototype_anomaly).item()

            if dist_normal < dist_anomaly:
                return 0, 1.0 - dist_normal / (dist_normal + dist_anomaly + 1e-6)
            else:
                return 1, 1.0 - dist_anomaly / (dist_normal + dist_anomaly + 1e-6)
