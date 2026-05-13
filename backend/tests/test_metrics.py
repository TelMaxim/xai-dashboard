"""
Юнит-тесты для чистых метрических функций всех XAI-сервисов.

Импортируют только из app.utils.metrics (numpy + scipy) и
вспомогательных функций benchmark.py (только stdlib). Torch/shap/lime не нужны.

Запуск: pytest tests/test_metrics.py -v
"""
from __future__ import annotations

import csv

import numpy as np
import pytest

N_FEATURES = 10


# ── Fixtures ────────────────────────────────────────────────────────────────────

@pytest.fixture
def descending_shap() -> np.ndarray:
    return np.arange(N_FEATURES, 0, -1, dtype=np.float32)


@pytest.fixture
def ascending_lime() -> np.ndarray:
    return np.arange(1, N_FEATURES + 1, dtype=np.float32)


# ── Agreement ────────────────────────────────────────────────────────────────────

class TestAgreement:
    def test_perfect_agreement(self, descending_shap):
        from app.utils.metrics import compute_agreement
        m = compute_agreement(descending_shap, descending_shap, k=5)
        assert m.spearman_correlation == pytest.approx(1.0, abs=1e-4)
        assert m.top_k_overlap == pytest.approx(1.0)

    def test_opposite_ranking(self, descending_shap, ascending_lime):
        from app.utils.metrics import compute_agreement
        m = compute_agreement(descending_shap, ascending_lime, k=5)
        assert m.spearman_correlation < 0
        assert m.top_k_overlap == pytest.approx(0.0)

    def test_partial_overlap(self):
        from app.utils.metrics import compute_agreement
        shap = np.array([0.1]*5 + [1.0, 0.9, 0.8, 0.7, 0.6], dtype=np.float32)
        lime = shap.copy()
        m = compute_agreement(shap, lime, k=5)
        assert m.top_k_overlap == pytest.approx(1.0)

    def test_k_stored_correctly(self, descending_shap):
        from app.utils.metrics import compute_agreement
        m = compute_agreement(descending_shap, descending_shap, k=3)
        assert m.k == 3

    def test_values_rounded_to_4dp(self, descending_shap):
        from app.utils.metrics import compute_agreement
        m = compute_agreement(descending_shap, descending_shap, k=5)
        assert round(m.spearman_correlation, 4) == m.spearman_correlation
        assert round(m.top_k_overlap, 4) == m.top_k_overlap

    def test_no_overlap(self):
        from app.utils.metrics import compute_agreement
        shap = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
        lime = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.9, 0.8, 0.7, 0.6], dtype=np.float32)
        m = compute_agreement(shap, lime, k=5)
        assert m.top_k_overlap == pytest.approx(0.0)


# ── Verdict ───────────────────────────────────────────────────────────────────

class TestVerdict:
    def test_high(self):
        from app.utils.metrics import verdict
        assert verdict(0.9, 0.8) == "High consistency between methods"

    def test_moderate(self):
        from app.utils.metrics import verdict
        assert verdict(0.5, 0.5) == "Moderate consistency between methods"

    def test_disagree(self):
        from app.utils.metrics import verdict
        assert verdict(0.1, 0.1) == "Methods disagree on feature importance"

    def test_high_requires_both_thresholds(self):
        from app.utils.metrics import verdict
        assert verdict(0.9, 0.3) != "High consistency between methods"
        assert verdict(0.3, 0.9) != "High consistency between methods"

    def test_boundary_high(self):
        from app.utils.metrics import verdict
        assert verdict(0.7, 0.6) == "High consistency between methods"

    def test_boundary_moderate(self):
        from app.utils.metrics import verdict
        assert verdict(0.4, 0.4) == "Moderate consistency between methods"

    def test_just_below_high_falls_to_moderate(self):
        from app.utils.metrics import verdict
        v = verdict(0.69, 0.6)
        assert v in ("Moderate consistency between methods", "Methods disagree on feature importance")


# ── Faithfulness AUC and baseline helpers ────────────────────────────────────

class TestFaithfulnessAUC:
    def test_flat_curve(self):
        from app.utils.metrics import faithfulness_auc
        assert faithfulness_auc([0.5] * 11) == pytest.approx(0.5, abs=1e-4)

    def test_linear_ramp(self):
        from app.utils.metrics import faithfulness_auc
        probs = list(np.linspace(0.0, 1.0, 11))
        auc = faithfulness_auc(probs)
        assert 0.4 < auc < 0.6

    def test_auc_within_0_1(self):
        from app.utils.metrics import faithfulness_auc
        probs = list(np.random.default_rng(0).uniform(0, 1, 31))
        assert 0.0 <= faithfulness_auc(probs) <= 1.0

    def test_constant_one_gives_auc_one(self):
        from app.utils.metrics import faithfulness_auc
        assert faithfulness_auc([1.0] * 11) == pytest.approx(1.0, abs=1e-4)


class TestFaithfulnessBaseline:
    _BG = np.arange(N_FEATURES * 20, dtype=np.float32).reshape(20, N_FEATURES)
    _X = np.ones(N_FEATURES, dtype=np.float32)
    _RNG = np.random.default_rng(0)

    def test_all_strategies_return_correct_shape(self):
        from app.utils.metrics import faithfulness_baseline
        for s in ("zero", "mean", "gaussian", "median"):
            b = faithfulness_baseline(s, self._X, self._BG, self._RNG)
            assert b.shape == (N_FEATURES,)
            assert b.dtype == np.float32

    def test_zero_baseline(self):
        from app.utils.metrics import faithfulness_baseline
        b = faithfulness_baseline("zero", self._X, self._BG, self._RNG)
        assert np.all(b == 0.0)

    def test_mean_baseline(self):
        from app.utils.metrics import faithfulness_baseline
        b = faithfulness_baseline("mean", self._X, self._BG, self._RNG)
        np.testing.assert_allclose(b, self._BG.mean(axis=0), rtol=1e-5)

    def test_median_baseline(self):
        from app.utils.metrics import faithfulness_baseline
        b = faithfulness_baseline("median", self._X, self._BG, self._RNG)
        np.testing.assert_allclose(b, np.median(self._BG, axis=0), rtol=1e-5)

    def test_unknown_strategy_raises(self):
        from app.utils.metrics import faithfulness_baseline
        with pytest.raises(ValueError, match="Неизвестная стратегия baseline"):
            faithfulness_baseline("invalid", self._X, self._BG, self._RNG)


# ── Stability metric helpers (pure numpy) ────────────────────────────────────

class TestStabilityHelpers:
    def _matrix(self, n_repeats: int = 5, noise: float = 0.0) -> np.ndarray:
        base = np.arange(1, N_FEATURES + 1, dtype=np.float32)
        mat = np.tile(base, (n_repeats, 1))
        if noise > 0:
            mat += np.random.default_rng(0).normal(0, noise, mat.shape).astype(np.float32)
        return mat

    def test_cv_zero_for_identical_repeats(self):
        mat = self._matrix(noise=0.0)
        cv = mat.std(axis=0) / (np.abs(mat.mean(axis=0)) + 1e-8)
        assert cv.mean() == pytest.approx(0.0, abs=1e-6)

    def test_cv_increases_with_noise(self):
        cv_low  = self._matrix(noise=0.01).std(axis=0).mean()
        cv_high = self._matrix(noise=1.00).std(axis=0).mean()
        assert cv_high > cv_low

    def test_cosine_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.5, 1.0], dtype=np.float32)
        cos = float(np.dot(v, v) / (np.linalg.norm(v) ** 2))
        assert cos == pytest.approx(1.0, abs=1e-6)

    def test_cosine_orthogonal_vectors(self):
        a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert cos == pytest.approx(0.0, abs=1e-6)

    def test_lipschitz_non_negative(self):
        x   = np.ones(N_FEATURES, dtype=np.float32)
        xp  = x + np.random.default_rng(0).normal(0, 0.1, N_FEATURES).astype(np.float32)
        e   = np.arange(N_FEATURES, dtype=np.float32)
        ep  = e + 0.01
        L = np.linalg.norm(ep - e) / (np.linalg.norm(xp - x) + 1e-8)
        assert L >= 0.0


# ── Sanity check constants ────────────────────────────────────────────────────

class TestSanityConstants:
    def test_cosine_self_is_one(self):
        e = np.array([0.3, -0.1, 0.5, 0.2], dtype=np.float32)
        cos = float(np.dot(e, e) / (np.linalg.norm(e) ** 2 + 1e-8))
        assert cos == pytest.approx(1.0, abs=1e-5)

    def test_cosine_negated_is_minus_one(self):
        e = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        cos = float(np.dot(e, -e) / (np.linalg.norm(e) * np.linalg.norm(-e) + 1e-8))
        assert cos == pytest.approx(-1.0, abs=1e-5)

    def test_step_labels_count(self):
        # Каскад должен иметь ровно 4 шага: оригинал + 3 уровня рандомизации
        STEP_LABELS = [
            "Оригинал",
            "Выходной слой (32->2) рандомизирован",
            "Скрытые слои 2 и выход рандомизированы",
            "Все слои рандомизированы",
        ]
        assert len(STEP_LABELS) == 4
        assert STEP_LABELS[0] == "Оригинал"
        assert "рандомизирован" in STEP_LABELS[-1].lower()


# ── Benchmark CLI helpers ─────────────────────────────────────────────────────

def _make_sample_metrics(n: int = 5):
    from benchmark import SampleMetrics
    results = []
    for i in range(n):
        m = SampleMetrics(
            sample_idx=i,
            predicted_class="benign",
            prediction=1,
            shap_time_s=1.0 + i * 0.1,
            lime_time_s=2.0 + i * 0.1,
            spearman_corr=0.7 + i * 0.01,
            top_k_overlap=0.6,
            verdict="High consistency between methods",
        )
        results.append(m)
    return results


class TestBenchmarkHelpers:
    def test_summary_has_expected_keys(self):
        from benchmark import _compute_summary
        results = _make_sample_metrics(5)
        summary = _compute_summary(results)
        assert "shap_time_s" in summary
        assert "spearman_corr" in summary
        assert "verdict_counts" in summary
        assert "class_counts" in summary

    def test_summary_mean_in_range(self):
        from benchmark import _compute_summary
        summary = _compute_summary(_make_sample_metrics(5))
        mean_shap = summary["shap_time_s"]["mean"]
        assert 1.0 <= mean_shap <= 1.5

    def test_empty_input_returns_empty(self):
        from benchmark import _compute_summary
        assert _compute_summary([]) == {}

    def test_per_sample_csv_roundtrip(self, tmp_path):
        from benchmark import _write_per_sample_csv
        results = _make_sample_metrics(3)
        path = tmp_path / "per_sample.csv"
        _write_per_sample_csv(results, path)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3
        assert rows[0]["predicted_class"] == "benign"
        assert float(rows[0]["shap_time_s"]) == pytest.approx(1.0)

    def test_summary_csv_contains_shap_and_spearman(self, tmp_path):
        from benchmark import _compute_summary, _write_summary_csv
        summary = _compute_summary(_make_sample_metrics(3))
        path = tmp_path / "summary.csv"
        _write_summary_csv(summary, path)
        with open(path) as f:
            metrics = {r["metric"] for r in csv.DictReader(f)}
        assert "shap_time_s" in metrics
        assert "spearman_corr" in metrics

    def test_verdict_counts_distribution(self):
        from benchmark import _compute_summary
        results = _make_sample_metrics(5)
        summary = _compute_summary(results)
        counts = summary["verdict_counts"]
        assert counts.get("High consistency between methods") == 5

    def test_class_counts_distribution(self):
        from benchmark import _compute_summary
        results = _make_sample_metrics(5)
        summary = _compute_summary(results)
        counts = summary["class_counts"]
        assert counts.get("benign") == 5
