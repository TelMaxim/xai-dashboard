import numpy as np

from app.services.adapters.base import ModelAdapter


class SklearnAdapter(ModelAdapter):
    """Оборачивает любой sklearn-совместимый классификатор (с методом predict_proba)."""

    def __init__(
        self,
        model,
        feature_names: list[str],
        background_data: np.ndarray,
    ) -> None:
        self._model = model
        self._feature_names = feature_names
        self._background_data = background_data
        # Определяем num_classes из одного пробного предсказания
        sample = background_data[:1]
        self._num_classes: int = self._model.predict_proba(sample).shape[1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def get_feature_names(self) -> list[str]:
        return self._feature_names

    def get_background_data(self) -> np.ndarray:
        return self._background_data

    @property
    def num_classes(self) -> int:
        return self._num_classes
