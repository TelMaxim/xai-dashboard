from abc import ABC, abstractmethod

import numpy as np


class ModelAdapter(ABC):
    """Единый интерфейс для любой классификационной модели, используемой в XAI."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает матрицу вероятностей формы (n_samples, n_classes)."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает индексы предсказанных классов формы (n_samples,)."""

    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Возвращает упорядоченный список имён входных признаков."""

    @abstractmethod
    def get_background_data(self) -> np.ndarray:
        """Возвращает сырые (без нормализации) фоновые данные для SHAP/LIME."""

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Количество выходных классов."""
