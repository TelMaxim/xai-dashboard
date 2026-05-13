"""
Анализ устойчивости объяснений SHAP и LIME.

Вычисляются три метрики (Alvarez-Melis & Jaakkola 2018):

  CV (коэффициент вариации)
    Запускаем метод объяснения n_repeats раз на одном входе с разными
    случайными зёрнами. Для каждого признака i: CV_i = std_i / (|mean_i| + eps).
    cv_mean — среднее по всем признакам. Меньше = устойчивее.

  Оценка Липшица
    Генерируем n_perturbations зашумлённых копий x' входа (шум ~ N(0, sigma^2 * Sigma),
    где Sigma = diag(std фонового распределения)). Вычисляем:
      L = max_k  ||e(x') - e(x)||_2 / ||x' - x||_2
    Меньше = устойчивее.

  Среднее косинусное сходство
    cos(e(x'), e(x)), усреднённое по n_perturbations возмущениям.
    Больше = устойчивее (направление объяснения сохраняется).
"""
from collections.abc import Callable
from typing import Any

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from app.schemas.stability import MethodStability, StabilityResponse
from app.services.adapters.base import ModelAdapter

_CLASS_NAMES = ["malignant", "benign"]

# Кэш фоновых данных SHAP по id адаптера (общий между вызовами)
_shap_bg_cache: dict[int, Any] = {}

_SHAP_NSAMPLES = 50   # меньше выборок -> быстрее; достаточно для анализа устойчивости
_LIME_NSAMPLES = 200


def _get_shap_bg(adapter: ModelAdapter) -> Any:
    key = id(adapter)
    if key not in _shap_bg_cache:
        _shap_bg_cache[key] = shap.kmeans(adapter.get_background_data(), 10)
    return _shap_bg_cache[key]


def _shap_once(
    x_raw: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
    seed: int | None = None,
) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)
    shap_bg = _get_shap_bg(adapter)

    def _predict(X: np.ndarray) -> np.ndarray:
        return adapter.predict_proba(X)[:, pred_class]

    explainer = shap.KernelExplainer(_predict, shap_bg)
    raw = explainer.shap_values(x_raw.reshape(1, -1), nsamples=_SHAP_NSAMPLES, silent=True)
    arr = np.asarray(raw)
    return (arr[0] if arr.ndim == 2 else arr).astype(np.float32)


def _lime_once(
    x_raw: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
    random_state: int = 42,
) -> np.ndarray:
    feature_names = adapter.get_feature_names()
    background = adapter.get_background_data()
    explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=feature_names,
        class_names=_CLASS_NAMES,
        mode="classification",
        random_state=random_state,
    )
    exp = explainer.explain_instance(
        x_raw,
        adapter.predict_proba,
        num_features=len(feature_names),
        num_samples=_LIME_NSAMPLES,
        labels=[pred_class],
    )
    vals = np.zeros(len(feature_names), dtype=np.float32)
    for idx, weight in exp.local_exp[pred_class]:
        vals[idx] = weight
    return vals


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-10 else 0.0


def _stability_metrics(
    base_vals: np.ndarray,
    repeat_vals: list[np.ndarray],
    perturb_vals: list[np.ndarray],
    perturb_deltas: list[np.ndarray],
) -> MethodStability:
    # ── CV (из повторных запусков) ───────────────────────────────────────────
    mat = np.array(repeat_vals)           # (n_repeats, n_features)
    means = mat.mean(axis=0)
    stds = mat.std(axis=0)
    cv_per = (stds / (np.abs(means) + 1e-8)).tolist()
    cv_mean = float(np.mean(cv_per))

    # ── Липшиц + косинус (из возмущений) ────────────────────────────────────
    lip_values: list[float] = []
    cos_values: list[float] = []
    for e_k, delta in zip(perturb_vals, perturb_deltas):
        input_dist = float(np.linalg.norm(delta))
        if input_dist > 1e-10:
            lip_values.append(float(np.linalg.norm(e_k - base_vals)) / input_dist)
        cos_values.append(_cosine(base_vals, e_k))

    return MethodStability(
        lipschitz_estimate=round(max(lip_values) if lip_values else 0.0, 4),
        mean_cosine_similarity=round(float(np.mean(cos_values)) if cos_values else 0.0, 4),
        cv_mean=round(cv_mean, 4),
        cv_per_feature=[round(float(v), 6) for v in cv_per],
    )


def compute_stability(
    x_raw: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
    n_repeats: int = 5,
    n_perturbations: int = 5,
    sigma: float = 0.1,
    on_stage: Callable[[str], None] | None = None,
) -> StabilityResponse:
    rng = np.random.default_rng(42)
    feature_names = adapter.get_feature_names()
    background = adapter.get_background_data()
    feature_stds = background.std(axis=0)

    def _stage(name: str) -> None:
        if on_stage:
            on_stage(name)

    # ── Базовое объяснение (seed=42) ─────────────────────────────────────────
    _stage("Вычисление базового объяснения SHAP")
    shap_base = _shap_once(x_raw, adapter, pred_class, seed=42)

    _stage("Вычисление базового объяснения LIME")
    lime_base = _lime_once(x_raw, adapter, pred_class, random_state=42)

    # ── Повторные запуски (CV) ───────────────────────────────────────────────
    shap_repeats: list[np.ndarray] = []
    lime_repeats: list[np.ndarray] = []
    for i in range(n_repeats):
        _stage(f"Устойчивость SHAP — повтор {i + 1}/{n_repeats}")
        shap_repeats.append(_shap_once(x_raw, adapter, pred_class, seed=i * 7 + 1))
    for i in range(n_repeats):
        _stage(f"Устойчивость LIME — повтор {i + 1}/{n_repeats}")
        lime_repeats.append(_lime_once(x_raw, adapter, pred_class, random_state=i * 7 + 1))

    # ── Возмущения (Липшиц + косинус) ───────────────────────────────────────
    shap_perturb: list[np.ndarray] = []
    lime_perturb: list[np.ndarray] = []
    deltas: list[np.ndarray] = []
    for i in range(n_perturbations):
        delta = rng.normal(0.0, sigma * np.maximum(feature_stds, 1e-8)).astype(np.float32)
        x_p = x_raw + delta
        deltas.append(delta)

        _stage(f"Устойчивость SHAP — возмущение {i + 1}/{n_perturbations}")
        shap_perturb.append(_shap_once(x_p, adapter, pred_class, seed=42))
        _stage(f"Устойчивость LIME — возмущение {i + 1}/{n_perturbations}")
        lime_perturb.append(_lime_once(x_p, adapter, pred_class, random_state=42))

    shap_metrics = _stability_metrics(shap_base, shap_repeats, shap_perturb, deltas)
    lime_metrics = _stability_metrics(lime_base, lime_repeats, lime_perturb, deltas)

    return StabilityResponse(
        prediction=pred_class,
        predicted_class=_CLASS_NAMES[pred_class],
        n_features=len(feature_names),
        feature_names=feature_names,
        n_repeats=n_repeats,
        n_perturbations=n_perturbations,
        shap=shap_metrics,
        lime=lime_metrics,
    )
