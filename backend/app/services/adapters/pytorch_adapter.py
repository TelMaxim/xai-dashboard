import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from app.models.mlp import TabularMLP
from app.services.adapters.base import ModelAdapter


class PyTorchTabularAdapter(ModelAdapter):
    """Оборачивает TabularMLP + StandardScaler для использования с SHAP/LIME."""

    def __init__(
        self,
        model: TabularMLP,
        scaler: StandardScaler,
        feature_names: list[str],
        background_data: np.ndarray,
    ) -> None:
        self._model = model
        self._scaler = scaler
        self._feature_names = feature_names
        self._background_data = background_data
        self._num_classes: int = model.net[-1].out_features

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self._scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            logits = self._model(torch.from_numpy(X_scaled))
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def get_feature_names(self) -> list[str]:
        return self._feature_names

    def get_background_data(self) -> np.ndarray:
        return self._background_data

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def get_torch_model(self) -> TabularMLP:
        """Возвращает базовую модель PyTorch (режим eval)."""
        self._model.eval()
        return self._model

    def get_scaler(self):
        """Возвращает обученный StandardScaler."""
        return self._scaler

    def clone_with_model(self, model: TabularMLP) -> "PyTorchTabularAdapter":
        """Возвращает новый адаптер, использующий общие скейлер/признаки/фон, но другую модель."""
        return PyTorchTabularAdapter(
            model=model,
            scaler=self._scaler,
            feature_names=self._feature_names,
            background_data=self._background_data,
        )
