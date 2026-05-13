"""
Юнит-тесты для чистых логических функций, не требующих загрузки моделей.
Запускать из директории backend/: pytest
"""
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sklearn.datasets import load_breast_cancer

from app.api.tabular import _parse_csv
from app.schemas.tabular import AgreementMetrics
from app.services.tabular_service import _compute_agreement, _verdict


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def feature_names() -> list[str]:
    return list(load_breast_cancer().feature_names)


def _make_csv(cols: list[str]) -> bytes:
    return pd.DataFrame([{c: 1.0 for c in cols}]).to_csv(index=False).encode()


# ── Verdict ───────────────────────────────────────────────────────────────────

def test_verdict_high():
    m = AgreementMetrics(spearman_correlation=0.8, top_k_overlap=0.8, k=5)
    assert _verdict(m) == "Высокая согласованность методов"


def test_verdict_moderate():
    m = AgreementMetrics(spearman_correlation=0.5, top_k_overlap=0.5, k=5)
    assert _verdict(m) == "Умеренная согласованность методов"


def test_verdict_low():
    m = AgreementMetrics(spearman_correlation=0.1, top_k_overlap=0.2, k=5)
    assert _verdict(m) == "Методы расходятся в оценке важности признаков"


def test_verdict_high_requires_both_thresholds():
    # Высокий Spearman, но низкое совпадение топа — НЕ должен давать "высокую" согласованность
    m = AgreementMetrics(spearman_correlation=0.9, top_k_overlap=0.4, k=5)
    assert _verdict(m) != "Высокая согласованность методов"


def test_verdict_boundary_high():
    m = AgreementMetrics(spearman_correlation=0.7, top_k_overlap=0.6, k=5)
    assert _verdict(m) == "Высокая согласованность методов"


def test_verdict_boundary_moderate():
    m = AgreementMetrics(spearman_correlation=0.4, top_k_overlap=0.4, k=5)
    assert _verdict(m) == "Умеренная согласованность методов"


# ── Agreement metrics ─────────────────────────────────────────────────────────

def test_agreement_perfect():
    vals = np.array([0.5, 0.4, 0.3, 0.2, 0.1] + [0.0] * 25, dtype=np.float32)
    m = _compute_agreement(vals, vals, k=5)
    assert m.spearman_correlation == pytest.approx(1.0, abs=1e-4)
    assert m.top_k_overlap == pytest.approx(1.0)


def test_agreement_inverse_ranking():
    shap = np.arange(1, 11, dtype=np.float32)
    lime = shap[::-1].copy()
    m = _compute_agreement(shap, lime, k=5)
    assert m.spearman_correlation < 0


def test_agreement_no_overlap():
    # Top-5 of shap are indices 0-4, top-5 of lime are indices 5-9
    shap = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    lime = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    m = _compute_agreement(shap, lime, k=5)
    assert m.top_k_overlap == pytest.approx(0.0)


def test_agreement_k_stored():
    vals = np.ones(10, dtype=np.float32)
    m = _compute_agreement(vals, vals, k=3)
    assert m.k == 3


def test_agreement_partial_overlap():
    # Top-5 share 3 features → overlap = 3/5 = 0.6
    shap = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    lime = np.array([1.0, 0.9, 0.8, 0.1, 0.1, 0.1, 0.7, 0.6, 0.1, 0.1], dtype=np.float32)
    m = _compute_agreement(shap, lime, k=5)
    assert m.top_k_overlap == pytest.approx(0.6)


# ── CSV validation ────────────────────────────────────────────────────────────

def test_csv_valid(feature_names):
    x = _parse_csv(_make_csv(feature_names), feature_names)
    assert x.shape == (len(feature_names),)
    assert x.dtype == np.float32


def test_csv_missing_columns_raises_400(feature_names):
    with pytest.raises(HTTPException) as exc_info:
        _parse_csv(_make_csv(["wrong_column"]), feature_names)
    assert exc_info.value.status_code == 400
    assert "отсутствует" in exc_info.value.detail.lower()


def test_csv_headers_only_raises_400(feature_names):
    # CSV с правильными столбцами, но без строк данных
    content = pd.DataFrame(columns=feature_names).to_csv(index=False).encode()
    with pytest.raises(HTTPException) as exc_info:
        _parse_csv(content, feature_names)
    assert exc_info.value.status_code == 400


def test_csv_column_order_independent(feature_names):
    # Столбцы в обратном порядке должны давать корректный массив
    reversed_names = list(reversed(feature_names))
    x = _parse_csv(_make_csv(reversed_names), feature_names)
    # Все значения равны 1.0 независимо от порядка столбцов
    assert np.all(x == pytest.approx(1.0))
