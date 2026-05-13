"""
Проверка адекватности объяснений SHAP и LIME (Adebayo et al. 2018).

Выполняются два теста:

  Рандомизация параметров (каскад)
    Последовательно реинициализируем слои MLP от выхода к входу методом
    Kaiming uniform / равномерная инициализация смещений. На каждом шаге
    вычисляем SHAP и LIME на изменённой модели и измеряем сходство с
    исходными объяснениями. Метод, действительно зависящий от модели, должен
    показывать снижение сходства по мере рандомизации всё большего числа слоёв.

    Шаги каскада для MLP с 3 слоями (30->64->32->2):
      0  Оригинал (базовый уровень)
      1  Выходной слой (32->2) реинициализирован
      2  Скрытый слой 2 (64->32) также реинициализирован
      3  Все слои реинициализированы

  Рандомизация данных
    Обучаем новую модель на данных breast_cancer с перемешанными метками
    (та же архитектура и скейлер, что у оригинала). Вычисляем SHAP и LIME
    на этой «испорченной» модели и сравниваем с оригинальными объяснениями.
    Низкое сходство подтверждает, что метод чувствителен к тому, что
    модель реально выучила.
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

# Индексы слоёв с обучаемыми параметрами внутри model.net (от выхода к входу)
_PARAM_LAYER_INDICES = [4, 2, 0]
_STEP_LABELS = [
    "Оригинал",
    "Выходной слой (32->2) рандомизирован",
    "Скрытые слои 2 и выход рандомизированы",
    "Все слои рандомизированы",
]

# Меньше выборок -> быстрее; достаточно для проверки адекватности
_SHAP_NSAMPLES = 50
_LIME_NSAMPLES = 200

# Кэш фоновых данных SHAP по id адаптера
_shap_bg_cache: dict[int, Any] = {}


def _get_shap_bg(adapter: PyTorchTabularAdapter) -> Any:
    key = id(adapter)
    if key not in _shap_bg_cache:
        np.random.seed(SANITY_SEED)  # kmeans использует глобальное состояние numpy
        _shap_bg_cache[key] = shap.kmeans(adapter.get_background_data(), 10)
    return _shap_bg_cache[key]


def _shap_once(x_raw: np.ndarray, adapter: PyTorchTabularAdapter, pred_class: int) -> np.ndarray:
    shap_bg = _get_shap_bg(adapter)

    def _predict(X: np.ndarray) -> np.ndarray:
        return adapter.predict_proba(X)[:, pred_class]

    explainer = shap.KernelExplainer(_predict, shap_bg)
    np.random.seed(SANITY_SEED)  # SHAP читает глобальное состояние numpy в момент вызова, не при создании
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
    """Инициализация весов методом Kaiming uniform (стандартная для nn.Linear в PyTorch)."""
    torch.manual_seed(seed)  # фиксируем RNG PyTorch для воспроизводимости весов
    nn.init.kaiming_uniform_(layer.weight, a=np.sqrt(5))
    if layer.bias is not None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
        bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(layer.bias, -bound, bound)


def _train_scrambled_model(adapter: PyTorchTabularAdapter, rng: np.random.Generator) -> TabularMLP:
    """Обучаем новый MLP на breast_cancer с перемешанными метками (тот же скейлер, что у оригинала)."""
    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.copy()
    rng.shuffle(y)
    y = y.astype(np.int64)

    X_scaled = adapter._scaler.transform(X).astype(np.float32)

    torch.manual_seed(SANITY_SEED)  # охватывает инициализацию весов и randperm в цикле обучения
    scrambled = TabularMLP(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(scrambled.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.from_numpy(X_scaled)
    y_t = torch.from_numpy(y)

    scrambled.train()
    for _ in range(50):  # 50 эпох — достаточно для переобучения на перемешанных метках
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

    # ── Исходные объяснения (база для всех сравнений) ───────────────────────
    _stage("Вычисление исходного объяснения SHAP")
    orig_shap = _shap_once(x_raw, adapter, pred_class)
    _stage("Вычисление исходного объяснения LIME")
    orig_lime = _lime_once(x_raw, adapter, pred_class)

    # Шаг 0 всегда имеет идеальное сходство (объяснение сравнивается с самим собой)
    baseline_step_shap = CascadeStep(label="Оригинал", cosine_similarity=1.0, spearman_correlation=1.0, top5_overlap=1.0)
    baseline_step_lime = CascadeStep(label="Оригинал", cosine_similarity=1.0, spearman_correlation=1.0, top5_overlap=1.0)

    # ── Каскад рандомизации параметров ──────────────────────────────────────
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

        _stage(f"Рандомизация параметров — SHAP ({step_i + 1}/{n_steps}): {label}")
        rand_shap = _shap_once(x_raw, rand_adapter, pred_class)
        cascade_shap.append(_compare(label, orig_shap, rand_shap))

        _stage(f"Рандомизация параметров — LIME ({step_i + 1}/{n_steps}): {label}")
        rand_lime = _lime_once(x_raw, rand_adapter, pred_class)
        cascade_lime.append(_compare(label, orig_lime, rand_lime))

    # ── Рандомизация данных ──────────────────────────────────────────────────
    _stage("Обучение модели на перемешанных метках")
    scrambled_model = _train_scrambled_model(adapter, rng)
    scrambled_adapter = adapter.clone_with_model(scrambled_model)

    _stage("Рандомизация данных — SHAP")
    scr_shap = _shap_once(x_raw, scrambled_adapter, pred_class)
    data_rand_shap = _compare("Перемешанные метки", orig_shap, scr_shap)

    _stage("Рандомизация данных — LIME")
    scr_lime = _lime_once(x_raw, scrambled_adapter, pred_class)
    data_rand_lime = _compare("Перемешанные метки", orig_lime, scr_lime)

    return SanityResponse(
        prediction=pred_class,
        predicted_class=_CLASS_NAMES[pred_class],
        shap=MethodSanity(parameter_randomization=cascade_shap, data_randomization=data_rand_shap),
        lime=MethodSanity(parameter_randomization=cascade_lime, data_randomization=data_rand_lime),
    )
