"""
Faithfulness evaluation via insertion / deletion curves (Petsiuk et al. 2018).

For each baseline strategy the service computes two curves over the fraction
of features revealed (insertion) or removed (deletion):
  - insertion: start from a fully-masked sample, reveal features in order of
    descending |importance| one at a time, record P(pred_class) at each step.
  - deletion: start from the full sample, mask features in the same order.

AUC is computed with the trapezoidal rule over steps ∈ [0, 1].
Higher insertion-AUC and lower deletion-AUC indicate a more faithful explanation.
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
    """Return (insertion_probs, deletion_probs), each of length n_features+1."""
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
