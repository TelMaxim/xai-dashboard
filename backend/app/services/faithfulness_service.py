"""
Оценка достоверности (faithfulness) через кривые включения/исключения (Petsiuk et al. 2018).

Для каждой базовой стратегии вычисляются две кривые по доле раскрытых (включение)
или удалённых (исключение) признаков:
  - включение: начинаем с полностью замаскированного образца, раскрываем признаки
    в порядке убывания |важности| по одному, записываем P(pred_class) на каждом шаге.
  - исключение: начинаем с полного образца, маскируем признаки в том же порядке.

AUC вычисляется методом трапеций по шагам из [0, 1].
Высокий AUC включения и низкий AUC исключения указывают на более точное объяснение.
"""
from collections.abc import Callable

import numpy as np

from app.schemas.faithfulness import FaithfulnessCurve, FaithfulnessResponse
from app.services.adapters.base import ModelAdapter
from app.utils.metrics import faithfulness_auc as _auc_impl
from app.utils.metrics import faithfulness_baseline as _make_baseline_impl

_CLASS_NAMES = ["malignant", "benign"]
_BASELINES = ["zero", "mean", "gaussian", "median"]


def _make_baseline(
    strategy: str,
    x_raw: np.ndarray,
    background: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    return _make_baseline_impl(strategy, x_raw, background, rng)


def _curves(
    x_raw: np.ndarray,
    order: np.ndarray,
    baseline: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
) -> tuple[list[float], list[float]]:
    """Возвращает (insertion_probs, deletion_probs), каждый длиной n_features+1."""
    n = len(x_raw)
    x_ins = baseline.copy()
    x_del = x_raw.copy()
    ins, dele = [], []
    for k in range(n + 1):
        if k > 0:
            idx = order[k - 1]
            x_ins[idx] = x_raw[idx]
            x_del[idx] = baseline[idx]
        ins.append(float(adapter.predict_proba(x_ins.reshape(1, -1))[0, pred_class]))
        dele.append(float(adapter.predict_proba(x_del.reshape(1, -1))[0, pred_class]))
    return ins, dele


def _auc(probs: list[float]) -> float:
    return _auc_impl(probs)


def compute_faithfulness(
    x_raw: np.ndarray,
    shap_vals: np.ndarray,
    lime_vals: np.ndarray,
    adapter: ModelAdapter,
    pred_class: int,
    on_stage: Callable[[str], None] | None = None,
) -> FaithfulnessResponse:
    rng = np.random.default_rng(42)
    background = adapter.get_background_data()
    n = len(x_raw)
    steps = [round(k / n, 6) for k in range(n + 1)]

    shap_order = np.abs(shap_vals).argsort()[::-1].copy()
    lime_order = np.abs(lime_vals).argsort()[::-1].copy()

    def _build_curves(order: np.ndarray, method_label: str) -> list[FaithfulnessCurve]:
        result = []
        for strategy in _BASELINES:
            if on_stage:
                on_stage(f"Faithfulness — {method_label} × {strategy}")
            baseline = _make_baseline(strategy, x_raw, background, rng)
            ins, dele = _curves(x_raw, order, baseline, adapter, pred_class)
            result.append(
                FaithfulnessCurve(
                    baseline=strategy,
                    insertion_auc=round(_auc(ins), 4),
                    deletion_auc=round(_auc(dele), 4),
                    insertion_curve=[round(p, 4) for p in ins],
                    deletion_curve=[round(p, 4) for p in dele],
                    steps=steps,
                )
            )
        return result

    return FaithfulnessResponse(
        prediction=pred_class,
        predicted_class=_CLASS_NAMES[pred_class],
        n_features=n,
        shap_baselines=_build_curves(shap_order, "SHAP"),
        lime_baselines=_build_curves(lime_order, "LIME"),
    )
