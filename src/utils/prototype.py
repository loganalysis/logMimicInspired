import numpy as np
from typing import List, Dict


class PrototypeBuilder:
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        self.prototypes: Dict[str, np.ndarray] = {}

    def build_prototypes(
        self, embeddings: List[np.ndarray], labels: List[int]
    ) -> Dict[int, np.ndarray]:
        prototypes = {}
        for label in set(labels):
            label_embeddings = [emb for emb, l in zip(embeddings, labels) if l == label]
            if label_embeddings:
                prototypes[label] = np.mean(label_embeddings, axis=0)
        return prototypes

    def compute_similarity(
        self, embedding: np.ndarray, prototypes: Dict[int, np.ndarray]
    ) -> Dict[int, float]:
        similarities = {}
        for label, proto in prototypes.items():
            sim = self._cosine_similarity(embedding, proto)
            similarities[label] = sim
        return similarities

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def add_prototype(self, name: str, prototype: np.ndarray) -> None:
        self.prototypes[name] = prototype

    def get_prototype(self, name: str) -> np.ndarray:
        return self.prototypes.get(name, np.zeros(self.embedding_dim))
