from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np

class BaseModel(ABC):

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def fit(self, X, y, **kwargs):
        """Train the model."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        """Return predicted delays in minutes."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path):
        """Save the trained model."""
        raise NotImplementedError

    @abstractmethod
    def load(self, path: str | Path):
        """Load a trained model."""
        raise NotImplementedError

    