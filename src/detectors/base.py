from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any


class BaseDetector(ABC):
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self.confidence = 1.0
        self.heterogeneity = 1.0
        self._fitted = False

    @abstractmethod
    def fit(self, support_set: List[Tuple[List[str], int]]) -> None:
        pass

    @abstractmethod
    def predict(self, log_sequence: List[str]) -> Tuple[int, float]:
        pass

    def update_confidence(self, is_correct: bool, decay: float = 0.9) -> None:
        if is_correct:
            self.confidence = min(
                1.0, self.confidence + (1.0 - decay) * (1.0 - self.confidence)
            )
        else:
            self.confidence = max(0.1, self.confidence * decay)

    def set_heterogeneity(self, heterogeneity: float) -> None:
        self.heterogeneity = max(0.1, min(1.0, heterogeneity))

    def get_weight(self) -> float:
        return self.confidence * self.heterogeneity
