import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from app.schemas.tabular import (
    AgreementMetrics,
    FeatureDetail,
    FeatureImportance,
    TabularAnalysisResponse,
)
from app.services.adapters.base import ModelAdapter
from app.utils.metrics import compute_agreement as _compute_agreement_impl
from app.utils.metrics import verdict as _verdict_fn

logger = logging.getLogger(__name__)

_CLASS_NAMES = ["malignant", "benign"]
_TOP_K = 5

# Кэш фонового распределения SHAP на уровне модуля (ключ — id адаптера)
_shap_background_cache: dict[int, Any] = {}


def _shap_background(adapter: ModelAdapter) -> Any:
    key = id(adapter)
    if key not in _shap_background_cache:
        bg = adapter.get_background_data()
        _shap_background_cache[key] = shap.kmeans(bg, 10)
        logger.info("Фоновое распределение SHAP подготовлено (%d образцов).", len(bg))
    return _shap_background_cache[key]


def _compute_shap(
    x_raw: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
    nsamples: int = 100,
) -> np.ndarray:
    shap_bg = _shap_background(adapter)

    def _predict_single(X: np.ndarray) -> np.ndarray:
        return adapter.predict_proba(X)[:, pred_class]

    explainer = shap.KernelExplainer(_predict_single, shap_bg)
    raw_values = explainer.shap_values(x_raw.reshape(1, -1), nsamples=nsamples, silent=True)

    arr = np.asarray(raw_values)
    values: np.ndarray = arr[0] if arr.ndim == 2 else arr
    return values.astype(np.float32)


def _compute_lime(
    x_raw: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
    num_samples: int = 500,
    random_state: int = 42,
) -> np.ndarray:
    feature_names = adapter.get_feature_names()
    background_raw = adapter.get_background_data()
    explainer = LimeTabularExplainer(
        training_data=background_raw,
        feature_names=feature_names,
        class_names=_CLASS_NAMES,
        mode="classification",
        random_state=random_state,
    )
    exp = explainer.explain_instance(
        x_raw,
        adapter.predict_proba,
        num_features=len(feature_names),
        num_samples=num_samples,
        labels=[pred_class],
    )
    lime_values = np.zeros(len(feature_names), dtype=np.float32)
    for idx, weight in exp.local_exp[pred_class]:
        lime_values[idx] = weight
    return lime_values


def _compute_agreement(
    shap_vals: np.ndarray, lime_vals: np.ndarray, k: int = _TOP_K
) -> AgreementMetrics:
    r = _compute_agreement_impl(shap_vals, lime_vals, k)
    return AgreementMetrics(
        spearman_correlation=r.spearman_correlation,
        top_k_overlap=r.top_k_overlap,
        k=r.k,
    )


def _verdict(agreement: AgreementMetrics) -> str:
    return _verdict_fn(agreement.spearman_correlation, agreement.top_k_overlap)


def _sorted_features(
    values: np.ndarray, feature_names: list[str]
) -> list[FeatureImportance]:
    order = np.abs(values).argsort()[::-1]
    return [
        FeatureImportance(feature=feature_names[i], importance=round(float(values[i]), 6))
        for i in order
    ]


def analyze(
    x_raw: np.ndarray,
    adapter: ModelAdapter,
    on_stage: Callable[[str], None] | None = None,
) -> TabularAnalysisResponse:
    def _stage(name: str) -> None:
        logger.info("%s", name)
        if on_stage:
            on_stage(name)

    feature_names = adapter.get_feature_names()

    _stage("Выполнение предсказания")
    probs = adapter.predict_proba(x_raw.reshape(1, -1))[0]
    pred_class = int(probs.argmax())

    _stage("Вычисление значений SHAP")
    shap_vals = _compute_shap(x_raw, adapter, pred_class)

    _stage("Вычисление значений LIME")
    lime_vals = _compute_lime(x_raw, adapter, pred_class)

    _stage("Вычисление метрик согласованности")
    background = adapter.get_background_data()
    expected_value = float(adapter.predict_proba(background)[:, pred_class].mean())
    feature_details = [
        FeatureDetail(
            feature=feature_names[i],
            value=round(float(x_raw[i]), 6),
            p5=round(float(np.percentile(background[:, i], 5)), 6),
            p95=round(float(np.percentile(background[:, i], 95)), 6),
        )
        for i in range(len(feature_names))
    ]

    if len(shap_vals) != len(feature_names) or len(lime_vals) != len(feature_names):
        logger.error(
            "Несоответствие длин векторов — SHAP: %d, LIME: %d, признаков: %d",
            len(shap_vals), len(lime_vals), len(feature_names),
        )
        raise ValueError(
            f"Несоответствие длин векторов SHAP/LIME "
            f"(shap={len(shap_vals)}, lime={len(lime_vals)}, features={len(feature_names)}). "
            "Невозможно вычислить метрики согласованности."
        )
    agreement = _compute_agreement(shap_vals, lime_vals)
    verdict = _verdict(agreement)

    return TabularAnalysisResponse(
        prediction=pred_class,
        predicted_class=_CLASS_NAMES[pred_class],
        probabilities={
            _CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(_CLASS_NAMES))
        },
        shap_features=_sorted_features(shap_vals, feature_names),
        lime_features=_sorted_features(lime_vals, feature_names),
        agreement=agreement,
        verdict=verdict,
        expected_value=round(expected_value, 4),
        feature_details=feature_details,
    )
