"""
Вспомогательные функции для метрик — только numpy + scipy, без Pydantic/torch/shap.
Используются сервисами и тестами.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

_TOP_K = 5


@dataclass
class AgreementResult:
    """Лёгкий датакласс, возвращаемый compute_agreement (без зависимости от Pydantic)."""
    spearman_correlation: float
    top_k_overlap: float
    k: int


def compute_agreement(
    shap_vals: np.ndarray,
    lime_vals: np.ndarray,
    k: int = _TOP_K,
) -> AgreementResult:
    shap_abs = np.abs(shap_vals)
    lime_abs = np.abs(lime_vals)

    shap_ranks = shap_abs.argsort()[::-1].argsort()
    lime_ranks = lime_abs.argsort()[::-1].argsort()
    corr, _ = spearmanr(shap_ranks, lime_ranks)

    shap_top_k = set(shap_abs.argsort()[-k:])
    lime_top_k = set(lime_abs.argsort()[-k:])
    overlap = len(shap_top_k & lime_top_k) / k

    return AgreementResult(
        spearman_correlation=round(float(corr), 4),
        top_k_overlap=round(float(overlap), 4),
        k=k,
    )


_HIGH_RHO = 0.7
_HIGH_OVL = 0.6
_MOD_RHO  = 0.4
_MOD_OVL  = 0.4


def verdict(rho: float, top_k_overlap: float) -> str:
    if rho >= _HIGH_RHO and top_k_overlap >= _HIGH_OVL:
        return "Высокая согласованность методов"
    if rho >= _MOD_RHO and top_k_overlap >= _MOD_OVL:
        return "Умеренная согласованность методов"
    return "Методы расходятся в оценке важности признаков"


def faithfulness_auc(probs: list[float]) -> float:
    """Трапециевидный AUC по равномерно распределённым шагам из [0, 1]."""
    steps = np.linspace(0.0, 1.0, len(probs))
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trapz(probs, x=steps))


def faithfulness_baseline(
    strategy: str,
    x_raw: np.ndarray,
    background: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if strategy == "zero":
        return np.zeros(len(x_raw), dtype=np.float32)
    if strategy == "mean":
        return background.mean(axis=0).astype(np.float32)
    if strategy == "gaussian":
        mu = background.mean(axis=0)
        sigma = background.std(axis=0)
        return rng.normal(mu, np.maximum(sigma, 1e-8)).astype(np.float32)
    if strategy == "median":
        return np.median(background, axis=0).astype(np.float32)
    raise ValueError(f"Неизвестная стратегия baseline: {strategy!r}")
