import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer

from app.models.mlp import TabularMLP
from app.services.adapters.pytorch_adapter import PyTorchTabularAdapter

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"

_cache: dict = {}


def load_all_models() -> None:
    _load_tabular_model()
    _load_image_model()


def _load_tabular_model() -> None:
    model_path = ARTIFACTS_DIR / "tabular_model.pt"
    scaler_path = ARTIFACTS_DIR / "scaler.pkl"
    feature_names_path = ARTIFACTS_DIR / "feature_names.pkl"

    if not model_path.exists():
        logger.warning(
            "Артефакт табличной модели не найден по пути %s. "
            "Запустите `python scripts/train_tabular_model.py` из директории backend.",
            model_path,
        )
        return

    with open(feature_names_path, "rb") as f:
        feature_names: list[str] = pickle.load(f)

    model = TabularMLP(input_dim=len(feature_names))
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    background_data = load_breast_cancer().data.astype(np.float32)
    adapter = PyTorchTabularAdapter(model, scaler, feature_names, background_data)

    _cache["tabular_model"] = model
    _cache["scaler"] = scaler
    _cache["feature_names"] = feature_names
    _cache["tabular_adapter"] = adapter
    logger.info("Табличная модель загружена (%d признаков).", len(feature_names))


def _load_image_model() -> None:
    try:
        import torchvision.models as tv_models

        model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        model.eval()
        _cache["image_model"] = model
        logger.info("Имиджевая модель (ResNet18) загружена.")
    except Exception as exc:
        logger.warning("Не удалось загрузить имиджевую модель: %s", exc)


# --- Геттеры ---

def get_tabular_model() -> TabularMLP:
    return _cache["tabular_model"]


def get_scaler():
    return _cache["scaler"]


def get_feature_names() -> list[str]:
    return _cache["feature_names"]


def get_tabular_adapter() -> PyTorchTabularAdapter:
    return _cache["tabular_adapter"]


def get_image_model():
    if "image_model" not in _cache:
        _load_image_model()
    return _cache["image_model"]


def models_loaded() -> dict[str, bool]:
    return {
        "tabular": "tabular_model" in _cache,
        "image": "image_model" in _cache,
    }
