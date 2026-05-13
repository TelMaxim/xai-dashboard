import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import shap
import torch

from app.schemas.global_shap import GlobalSHAPResponse
from app.services.adapters.pytorch_adapter import PyTorchTabularAdapter

logger = logging.getLogger(__name__)

_N_SAMPLES = 100  # фоновые образцы для GradientExplainer
_shap_bg_cache: dict[int, Any] = {}


def _gradient_bg(adapter: PyTorchTabularAdapter) -> torch.Tensor:
    key = id(adapter)
    if key not in _shap_bg_cache:
        bg_raw = adapter.get_background_data()
        scaler = adapter.get_scaler()
        bg_scaled = scaler.transform(bg_raw).astype(np.float32)
        _shap_bg_cache[key] = torch.from_numpy(bg_scaled)
        logger.info("Фоновые данные GradientExplainer подготовлены (%d образцов).", len(bg_raw))
    return _shap_bg_cache[key]


def compute_global_shap(
    adapter: PyTorchTabularAdapter,
    pred_class: int,
    n_samples: int = _N_SAMPLES,
    on_stage: Callable[[str], None] | None = None,
) -> GlobalSHAPResponse:
    def _stage(name: str) -> None:
        logger.info("%s", name)
        if on_stage:
            on_stage(name)

    _stage("Подготовка фоновых данных")
    bg_tensor = _gradient_bg(adapter)
    model = adapter.get_torch_model()
    scaler = adapter.get_scaler()
    feature_names = adapter.get_feature_names()

    _stage("Построение GradientExplainer")
    explainer = shap.GradientExplainer(model, bg_tensor)

    _stage("Выбор образцов для объяснения")
    bg_raw = adapter.get_background_data()
    rng = np.random.default_rng(42)
    indices = rng.choice(len(bg_raw), size=min(n_samples, len(bg_raw)), replace=False)
    sample_raw = bg_raw[indices]
    sample_scaled = scaler.transform(sample_raw).astype(np.float32)
    sample_tensor = torch.from_numpy(sample_scaled)

    _stage("Вычисление значений SHAP")
    shap_raw = explainer.shap_values(sample_tensor)

    # GradientExplainer возвращает либо:
    #   список массивов -> (n_classes, n_samples, n_features) после asarray, либо
    #   один массив    -> (n_samples, n_features, n_classes)  в новых версиях SHAP.
    # Используем n_features для определения оси признаков и правильной нарезки по классу.
    arr = np.asarray(shap_raw)
    n_feats = len(feature_names)
    if arr.ndim == 3:
        if arr.shape[1] == n_feats:
            # (n_samples, n_features, n_classes) — нарезка по последней оси
            shap_matrix = arr[:, :, pred_class]
        else:
            # (n_classes, n_samples, n_features) — нарезка по первой оси
            shap_matrix = arr[pred_class]
    else:
        shap_matrix = arr               # (n_samples, n_features)

    _stage("Вычисление ожидаемого значения")
    with torch.no_grad():
        logits = model(bg_tensor)
        probs = torch.softmax(logits, dim=1).numpy()
    expected_value = float(probs[:, pred_class].mean())

    _stage("Завершение")

    # Предсказанный класс на основе наиболее частого предсказания по фону
    with torch.no_grad():
        sample_logits = model(sample_tensor)
        sample_probs = torch.softmax(sample_logits, dim=1).numpy()
    prediction = int(sample_probs.mean(axis=0).argmax())
    class_names = ["malignant", "benign"]

    return GlobalSHAPResponse(
        feature_names=feature_names,
        shap_matrix=[[round(float(v), 6) for v in row] for row in shap_matrix],
        feature_matrix=[[round(float(v), 6) for v in row] for row in sample_raw],
        expected_value=round(expected_value, 4),
        n_samples=len(sample_raw),
        predicted_class=class_names[pred_class],
        prediction=pred_class,
    )
