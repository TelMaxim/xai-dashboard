"""
Sanity checks for SHAP and LIME (Adebayo et al. 2018).

Two tests are performed:

  Parameter randomization (cascade)
    Progressively re-initialize the MLP's layers from output to input using
    Kaiming uniform / uniform bias.  At each step, compute SHAP and LIME on
    the modified model and measure similarity to the original explanations.
    An explanation method that is truly model-dependent should show decreasing
    similarity as more layers are randomized.

    Cascade steps for our 3-layer MLP (30→64→32→2):
      0  Original (baseline)
      1  Output layer (32→2) re-initialized
      2  Hidden layer 2 (64→32) also re-initialized
      3  All layers re-initialized

  Data randomization
    Train a fresh model on label-permuted breast_cancer data (same architecture
    + scaler from the original).  Compute SHAP and LIME on the scrambled model
    and compare to the original explanations.  Low similarity confirms that the
    explanation method is sensitive to what the model has actually learned.
"""
import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import shap
import torch
import torch.nn as nn
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer

from app.models.mlp import TabularMLP
from app.schemas.sanity import CascadeStep, MethodSanity, SanityResponse
from app.services.adapters.pytorch_adapter import PyTorchTabularAdapter

_CLASS_NAMES = ["malignant", "benign"]
SANITY_SEED = 42

# Indices of layers WITH learnable parameters inside model.net (output → input)
_PARAM_LAYER_INDICES = [4, 2, 0]
_STEP_LABELS = [
    "Original",
    "Output layer (32→2) randomized",
    "Hidden layers 2 & output randomized",
    "All layers randomized",
]

# Fewer samples → faster; acceptable for sanity checks
_SHAP_NSAMPLES = 50
_LIME_NSAMPLES = 200

# Cached SHAP backgrounds keyed by adapter id
_shap_bg_cache: dict[int, Any] = {}


def _get_shap_bg(adapter: PyTorchTabularAdapter) -> Any:
    key = id(adapter)
    if key not in _shap_bg_cache:
        np.random.seed(SANITY_SEED)  # kmeans uses numpy global state
        _shap_bg_cache[key] = shap.kmeans(adapter.get_background_data(), 10)
    return _shap_bg_cache[key]


def _shap_once(x_raw: np.ndarray, adapter: PyTorchTabularAdapter, pred_class: int) -> np.ndarray:
    shap_bg = _get_shap_bg(adapter)

    def _predict(X: np.ndarray) -> np.ndarray:
        return adapter.predict_proba(X)[:, pred_class]

    explainer = shap.KernelExplainer(_predict, shap_bg)
    np.random.seed(SANITY_SEED)  # SHAP reads numpy global state at call time, not construction
    raw = explainer.shap_values(x_raw.reshape(1, -1), nsamples=_SHAP_NSAMPLES, silent=True)
    arr = np.asarray(raw)
    return (arr[0] if arr.ndim == 2 else arr).astype(np.float32)


def _lime_once(x_raw: np.ndarray, adapter: PyTorchTabularAdapter, pred_class: int) -> np.ndarray:
    feature_names = adapter.get_feature_names()
    background = adapter.get_background_data()
    explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=feature_names,
        class_names=_CLASS_NAMES,
        mode="classification",
        random_state=42,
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


def _compare(label: str, orig: np.ndarray, other: np.ndarray, k: int = 5) -> CascadeStep:
    orig_ranks = np.abs(orig).argsort()[::-1].argsort()
    other_ranks = np.abs(other).argsort()[::-1].argsort()
    spearman, _ = spearmanr(orig_ranks, other_ranks)
    orig_top = set(np.abs(orig).argsort()[-k:])
    other_top = set(np.abs(other).argsort()[-k:])
    overlap = len(orig_top & other_top) / k
    return CascadeStep(
        label=label,
        cosine_similarity=round(_cosine(orig, other), 4),
        spearman_correlation=round(float(spearman), 4),
        top5_overlap=round(float(overlap), 4),
    )


def _reinit_layer(layer: nn.Linear, seed: int = SANITY_SEED) -> None:
    """Kaiming uniform weight init (default PyTorch Linear init)."""
    torch.manual_seed(seed)  # pin PyTorch RNG so weights are reproducible
    nn.init.kaiming_uniform_(layer.weight, a=np.sqrt(5))
    if layer.bias is not None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
        bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(layer.bias, -bound, bound)


def _train_scrambled_model(adapter: PyTorchTabularAdapter, rng: np.random.Generator) -> TabularMLP:
    """Train a fresh MLP on label-permuted breast_cancer (same scaler as original)."""
    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.copy()
    rng.shuffle(y)
    y = y.astype(np.int64)

    X_scaled = adapter._scaler.transform(X).astype(np.float32)

    torch.manual_seed(SANITY_SEED)  # covers both weight init and training-loop randperm
    scrambled = TabularMLP(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(scrambled.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.from_numpy(X_scaled)
    y_t = torch.from_numpy(y)

    scrambled.train()
    for _ in range(50):  # 50 epochs — enough to overfit scrambled labels
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), 32):
            idx = perm[i: i + 32]
            optimizer.zero_grad()
            criterion(scrambled(X_t[idx]), y_t[idx]).backward()
            optimizer.step()
    scrambled.eval()
    return scrambled


def compute_sanity(
    x_raw: np.ndarray,
    adapter: PyTorchTabularAdapter,
    pred_class: int,
    on_stage: Callable[[str], None] | None = None,
) -> SanityResponse:
    rng = np.random.default_rng(42)

    def _stage(name: str) -> None:
        if on_stage:
            on_stage(name)

    # ── Original explanations (baseline for all comparisons) ────────────────
    _stage("Computing original SHAP explanation")
    orig_shap = _shap_once(x_raw, adapter, pred_class)
    _stage("Computing original LIME explanation")
    orig_lime = _lime_once(x_raw, adapter, pred_class)

    # Step 0 is always perfect similarity (explanation vs itself)
    baseline_step_shap = CascadeStep(label="Original", cosine_similarity=1.0, spearman_correlation=1.0, top5_overlap=1.0)
    baseline_step_lime = CascadeStep(label="Original", cosine_similarity=1.0, spearman_correlation=1.0, top5_overlap=1.0)

    # ── Parameter randomization cascade ─────────────────────────────────────
    rand_model = copy.deepcopy(adapter._model)
    rand_model.eval()

    cascade_shap: list[CascadeStep] = [baseline_step_shap]
    cascade_lime: list[CascadeStep] = [baseline_step_lime]

    n_steps = len(_PARAM_LAYER_INDICES)
    for step_i, layer_idx in enumerate(_PARAM_LAYER_INDICES):
        _reinit_layer(rand_model.net[layer_idx], seed=SANITY_SEED + step_i)
        rand_model.eval()
        label = _STEP_LABELS[step_i + 1]
        rand_adapter = adapter.clone_with_model(rand_model)

        _stage(f"Parameter randomization — SHAP ({step_i + 1}/{n_steps}): {label}")
        rand_shap = _shap_once(x_raw, rand_adapter, pred_class)
        cascade_shap.append(_compare(label, orig_shap, rand_shap))

        _stage(f"Parameter randomization — LIME ({step_i + 1}/{n_steps}): {label}")
        rand_lime = _lime_once(x_raw, rand_adapter, pred_class)
        cascade_lime.append(_compare(label, orig_lime, rand_lime))

    # ── Data randomization ───────────────────────────────────────────────────
    _stage("Training model on permuted labels")
    scrambled_model = _train_scrambled_model(adapter, rng)
    scrambled_adapter = adapter.clone_with_model(scrambled_model)

    _stage("Data randomization — SHAP")
    scr_shap = _shap_once(x_raw, scrambled_adapter, pred_class)
    data_rand_shap = _compare("Scrambled labels", orig_shap, scr_shap)

    _stage("Data randomization — LIME")
    scr_lime = _lime_once(x_raw, scrambled_adapter, pred_class)
    data_rand_lime = _compare("Scrambled labels", orig_lime, scr_lime)

    return SanityResponse(
        prediction=pred_class,
        predicted_class=_CLASS_NAMES[pred_class],
        shap=MethodSanity(parameter_randomization=cascade_shap, data_randomization=data_rand_shap),
        lime=MethodSanity(parameter_randomization=cascade_lime, data_randomization=data_rand_lime),
    )
