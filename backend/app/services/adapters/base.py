from abc import ABC, abstractmethod

import numpy as np


class ModelAdapter(ABC):
    """Uniform interface over any classification model used for XAI."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability matrix of shape (n_samples, n_classes)."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class indices of shape (n_samples,)."""

    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Return ordered list of input feature names."""

    @abstractmethod
    def get_background_data(self) -> np.ndarray:
        """Return raw (unscaled) background dataset used by SHAP/LIME."""

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Number of output classes."""
