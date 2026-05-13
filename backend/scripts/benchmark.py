"""
Экспериментальный бенчмарк CLI
===============================

Запускает SHAP, LIME и опциональные анализы (устойчивость, достоверность, адекватность)
на N случайных образцах из датасета breast cancer и записывает результаты
в машиночитаемый формат и человекочитаемую сводную таблицу.

Использование (из директории backend/):
    python scripts/benchmark.py --n-samples 20 --out results/
    python scripts/benchmark.py --n-samples 5 --sanity --verbose
    python scripts/benchmark.py --help
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import logging
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Добавляем backend/ в путь для запуска как скрипта
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import load_breast_cancer

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger("benchmark")

# -- Структуры данных -----------------------------------------------------------

@dataclass
class SampleMetrics:
    sample_idx: int
    predicted_class: str
    prediction: int

    # Время (секунды)
    shap_time_s: float = 0.0
    lime_time_s: float = 0.0
    stability_time_s: float = 0.0
    faithfulness_time_s: float = 0.0
    sanity_time_s: float = 0.0

    # Согласованность
    spearman_corr: float = float("nan")
    top_k_overlap: float = float("nan")
    verdict: str = ""

    # Устойчивость — SHAP
    shap_cv_mean: float = float("nan")
    shap_lipschitz: float = float("nan")
    shap_cosine: float = float("nan")

    # Устойчивость — LIME
    lime_cv_mean: float = float("nan")
    lime_lipschitz: float = float("nan")
    lime_cosine: float = float("nan")

    # Достоверность (Faithfulness) — среднее AUC включения по всем базам
    shap_insertion_auc_mean: float = float("nan")
    shap_deletion_auc_mean: float = float("nan")
    lime_insertion_auc_mean: float = float("nan")
    lime_deletion_auc_mean: float = float("nan")

    # Адекватность (Sanity) — финальное косинусное сходство SHAP (все слои рандомизированы)
    shap_sanity_final_cosine: float = float("nan")
    shap_sanity_data_rand_cosine: float = float("nan")
    lime_sanity_final_cosine: float = float("nan")
    lime_sanity_data_rand_cosine: float = float("nan")


@dataclass
class BenchmarkConfig:
    n_samples: int
    seed: int
    shap_samples: int
    lime_samples: int
    run_stability: bool
    run_faithfulness: bool
    run_sanity: bool
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


# -- Основной запускатель -------------------------------------------------------

class BenchmarkRunner:
    def __init__(self, cfg: BenchmarkConfig, adapter: "Any") -> None:
        self.cfg = cfg
        self.adapter = adapter
        self.rng = np.random.default_rng(cfg.seed)

    def _sample_rows(self) -> tuple[np.ndarray, np.ndarray]:
        data = load_breast_cancer()
        X = data.data.astype(np.float32)
        y = data.target
        indices = self.rng.choice(len(X), size=self.cfg.n_samples, replace=False)
        return X[indices], y[indices], indices

    def run(self) -> list[SampleMetrics]:
        X_samples, y_true, indices = self._sample_rows()
        results: list[SampleMetrics] = []

        for pos, (x_raw, true_label, idx) in enumerate(zip(X_samples, y_true, indices)):
            label = f"[{pos+1}/{self.cfg.n_samples}] sample #{idx}"
            print(f"  {label}", end="", flush=True)
            m = self._run_sample(int(idx), x_raw)
            results.append(m)
            print(
                f"  -> {m.predicted_class:<10} "
                f"shap={m.shap_time_s:.1f}s  lime={m.lime_time_s:.1f}s  "
                f"rho={m.spearman_corr:.3f}  overlap={m.top_k_overlap:.2f}"
            )

        return results

    def _run_sample(self, idx: int, x_raw: np.ndarray) -> SampleMetrics:
        from app.services.tabular_service import (
            _compute_shap,
            _compute_lime,
            _compute_agreement,
            _verdict,
            _CLASS_NAMES,
        )

        # Предсказание
        probs = self.adapter.predict_proba(x_raw.reshape(1, -1))[0]
        pred_class = int(probs.argmax())
        predicted_class = _CLASS_NAMES[pred_class]

        m = SampleMetrics(
            sample_idx=idx,
            predicted_class=predicted_class,
            prediction=pred_class,
        )

        # -- SHAP -----------------------------------------------------------
        t0 = time.perf_counter()
        shap_vals = _compute_shap(x_raw, self.adapter, pred_class, nsamples=self.cfg.shap_samples)
        m.shap_time_s = time.perf_counter() - t0

        # -- LIME -----------------------------------------------------------
        t0 = time.perf_counter()
        lime_vals = _compute_lime(x_raw, self.adapter, pred_class, num_samples=self.cfg.lime_samples)
        m.lime_time_s = time.perf_counter() - t0

        # -- Согласованность ------------------------------------------------
        agreement = _compute_agreement(shap_vals, lime_vals)
        m.spearman_corr = agreement.spearman_correlation
        m.top_k_overlap = agreement.top_k_overlap
        m.verdict = _verdict(agreement)

        # -- Устойчивость ---------------------------------------------------
        if self.cfg.run_stability:
            from app.services.stability_service import compute_stability
            t0 = time.perf_counter()
            stab = compute_stability(x_raw, self.adapter, pred_class, n_repeats=3, n_perturbations=3)
            m.stability_time_s = time.perf_counter() - t0
            m.shap_cv_mean = stab.shap.cv_mean
            m.shap_lipschitz = stab.shap.lipschitz_estimate
            m.shap_cosine = stab.shap.mean_cosine_similarity
            m.lime_cv_mean = stab.lime.cv_mean
            m.lime_lipschitz = stab.lime.lipschitz_estimate
            m.lime_cosine = stab.lime.mean_cosine_similarity

        # -- Достоверность (Faithfulness) -----------------------------------------
        if self.cfg.run_faithfulness:
            from app.services.faithfulness_service import compute_faithfulness
            t0 = time.perf_counter()
            faith = compute_faithfulness(x_raw, shap_vals, lime_vals, self.adapter, pred_class)
            m.faithfulness_time_s = time.perf_counter() - t0
            m.shap_insertion_auc_mean = float(np.mean([c.insertion_auc for c in faith.shap_baselines]))
            m.shap_deletion_auc_mean = float(np.mean([c.deletion_auc for c in faith.shap_baselines]))
            m.lime_insertion_auc_mean = float(np.mean([c.insertion_auc for c in faith.lime_baselines]))
            m.lime_deletion_auc_mean = float(np.mean([c.deletion_auc for c in faith.lime_baselines]))

        # -- Адекватность (Sanity) ------------------------------------------
        if self.cfg.run_sanity:
            from app.services.sanity_service import compute_sanity
            t0 = time.perf_counter()
            san = compute_sanity(x_raw, self.adapter, pred_class)
            m.sanity_time_s = time.perf_counter() - t0
            shap_pr = san.shap.parameter_randomization
            lime_pr = san.lime.parameter_randomization
            m.shap_sanity_final_cosine = shap_pr[-1].cosine_similarity
            m.lime_sanity_final_cosine = lime_pr[-1].cosine_similarity
            m.shap_sanity_data_rand_cosine = san.shap.data_randomization.cosine_similarity
            m.lime_sanity_data_rand_cosine = san.lime.data_randomization.cosine_similarity

        return m


# -- Вспомогательные функции вывода --------------------------------------------

def _write_per_sample_csv(results: list[SampleMetrics], path: Path) -> None:
    if not results:
        return
    rows = [asdict(m) for m in results]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _compute_summary(results: list[SampleMetrics]) -> dict[str, Any]:
    if not results:
        return {}

    def _stats(values: list[float]) -> dict[str, float]:
        clean = [v for v in values if v == v]  # отбрасываем NaN
        if not clean:
            return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
        arr = np.array(clean)
        return {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    numeric_fields = [
        f for f in SampleMetrics.__dataclass_fields__
        if f not in ("sample_idx", "predicted_class", "prediction", "verdict")
    ]

    summary: dict[str, Any] = {}
    for field_name in numeric_fields:
        values = [getattr(r, field_name) for r in results]
        summary[field_name] = _stats(values)

    # Распределение вердиктов
    from collections import Counter
    summary["verdict_counts"] = dict(Counter(r.verdict for r in results))

    # Распределение классов
    summary["class_counts"] = dict(Counter(r.predicted_class for r in results))

    return summary


def _write_summary_csv(summary: dict[str, Any], path: Path) -> None:
    rows = []
    for metric, stats in summary.items():
        if isinstance(stats, dict) and "mean" in stats:
            rows.append({"metric": metric, **stats})
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "std", "min", "max"])
        writer.writeheader()
        writer.writerows(rows)


def _print_summary_table(results: list[SampleMetrics], summary: dict[str, Any], cfg: BenchmarkConfig) -> None:
    def _fmt(v: float, decimals: int = 3) -> str:
        return f"{v:.{decimals}f}" if v == v else "-"

    sep = "-" * 72
    print(f"\n{'='*72}")
    print(f"  Сводка бенчмарка XAI  |  n={cfg.n_samples}  seed={cfg.seed}")
    print(f"{'='*72}")

    def _row(label: str, field_name: str, decimals: int = 3) -> None:
        s = summary.get(field_name, {})
        mean = _fmt(s.get("mean", float("nan")), decimals)
        std  = _fmt(s.get("std",  float("nan")), decimals)
        mn   = _fmt(s.get("min",  float("nan")), decimals)
        mx   = _fmt(s.get("max",  float("nan")), decimals)
        print(f"  {label:<36} {mean:>8}  +/-{std:<8}  [{mn}, {mx}]")

    print(f"\n  {'Метрика':<36} {'mean':>8}  {'+/-std':<9}  [min, max]")
    print(f"  {sep}")

    print("  - Время -")
    _row("SHAP time (s)", "shap_time_s", 2)
    _row("LIME time (s)", "lime_time_s", 2)
    if cfg.run_stability:
        _row("Stability time (s)", "stability_time_s", 2)
    if cfg.run_faithfulness:
        _row("Faithfulness time (s)", "faithfulness_time_s", 2)
    if cfg.run_sanity:
        _row("Sanity time (s)", "sanity_time_s", 2)

    print("  - Согласованность -")
    _row("Spearman rho (SHAP vs LIME)", "spearman_corr")
    _row("Top-k overlap", "top_k_overlap")

    if cfg.run_stability:
        print("  - Устойчивость -")
        _row("SHAP CV mean", "shap_cv_mean")
        _row("SHAP Lipschitz estimate", "shap_lipschitz")
        _row("SHAP cosine similarity", "shap_cosine")
        _row("LIME CV mean", "lime_cv_mean")
        _row("LIME Lipschitz estimate", "lime_lipschitz")
        _row("LIME cosine similarity", "lime_cosine")

    if cfg.run_faithfulness:
        print("  - Достоверность (Faithfulness) -")
        _row("SHAP insertion AUC (mean over baselines)", "shap_insertion_auc_mean")
        _row("SHAP deletion AUC (mean over baselines)", "shap_deletion_auc_mean")
        _row("LIME insertion AUC (mean over baselines)", "lime_insertion_auc_mean")
        _row("LIME deletion AUC (mean over baselines)", "lime_deletion_auc_mean")

    if cfg.run_sanity:
        print("  - Адекватность (Adebayo et al. 2018) -")
        _row("SHAP final cosine (all layers rand.)", "shap_sanity_final_cosine")
        _row("SHAP data rand. cosine", "shap_sanity_data_rand_cosine")
        _row("LIME final cosine (all layers rand.)", "lime_sanity_final_cosine")
        _row("LIME data rand. cosine", "lime_sanity_data_rand_cosine")

    # Распределение вердиктов
    verdict_counts = summary.get("verdict_counts", {})
    if verdict_counts:
        print("\n  - Распределение вердиктов -")
        for v, cnt in sorted(verdict_counts.items()):
            pct = cnt / cfg.n_samples * 100
            print(f"    {v:<44} {cnt:>3}  ({pct:.0f}%)")

    # Распределение предсказанных классов
    class_counts = summary.get("class_counts", {})
    if class_counts:
        print("\n  - Распределение предсказанных классов -")
        for cls, cnt in sorted(class_counts.items()):
            pct = cnt / cfg.n_samples * 100
            print(f"    {cls:<44} {cnt:>3}  ({pct:.0f}%)")

    total_time = sum(
        r.shap_time_s + r.lime_time_s + r.stability_time_s
        + r.faithfulness_time_s + r.sanity_time_s
        for r in results
    )
    print(f"\n  Суммарное время: {total_time:.1f}s")
    print(f"{'='*72}\n")


# -- Бенчмарк изображений -------------------------------------------------------

IMAGE_METHODS = ["gradcam", "gradcam_pp", "guided_bp"]
IMAGE_BASELINES = ["zero", "mean", "gaussian_blur"]
IMAGE_METHOD_LABELS = {"gradcam": "Grad-CAM", "gradcam_pp": "Grad-CAM++", "guided_bp": "Guided BP"}
_IMAGE_STAGE_LABELS = [
    "Оригинал", "fc рандомизирован", "fc+layer4 рандомизированы",
    "fc+layer4+layer3 рандомизированы", "fc+layer4+3+2 рандомизированы", "Все слои рандомизированы",
]


def _is_nan(v: Any) -> bool:
    try:
        return v != v
    except TypeError:
        return False


def _stats_clean(values: list) -> dict:
    clean = [float(v) for v in values if not _is_nan(v)]
    if not clean:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    arr = np.array(clean)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=0)), 4), "n": len(clean)}


def _write_image_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _get_git_hash() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=str(repo_root),
        )
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _get_pkg_versions() -> dict[str, str]:
    import importlib.metadata
    pkgs = ["torch", "torchvision", "grad-cam", "shap",
            "scikit-learn", "scipy", "scikit-image", "matplotlib", "tqdm"]
    out: dict[str, str] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = "unknown"
    return out


def _write_summary_faithfulness(rows: list[dict], path: Path) -> None:
    from collections import defaultdict
    grouped: dict = defaultdict(list)
    for r in rows:
        grouped[(r["method"], r["baseline"])].append(r)
    out_rows = []
    for method in IMAGE_METHODS:
        for baseline in IMAGE_BASELINES:
            group = grouped.get((method, baseline), [])
            ins = _stats_clean([r["insertion_auc"] for r in group])
            del_ = _stats_clean([r["deletion_auc"] for r in group])
            out_rows.append({
                "method": method, "baseline": baseline,
                "insertion_auc_mean": ins["mean"], "insertion_auc_std": ins["std"],
                "deletion_auc_mean": del_["mean"], "deletion_auc_std": del_["std"],
                "n_images": ins["n"],
            })
    _write_image_csv(out_rows, path, [
        "method", "baseline", "insertion_auc_mean", "insertion_auc_std",
        "deletion_auc_mean", "deletion_auc_std", "n_images",
    ])


def _write_summary_sanity(rows: list[dict], path: Path) -> None:
    from collections import defaultdict
    grouped: dict = defaultdict(list)
    for r in rows:
        grouped[r["method"]].append(r)
    out_rows = []
    for method in IMAGE_METHODS:
        group = grouped.get(method, [])
        ssim = _stats_clean([r["ssim_final"] for r in group])
        pearson = _stats_clean([r["pearson_final"] for r in group])
        spearman = _stats_clean([r["spearman_final"] for r in group])
        passed = sum(1 for r in group if not _is_nan(r["ssim_final"]) and float(r["ssim_final"]) < 0.3)
        out_rows.append({
            "method": method,
            "ssim_final_mean": ssim["mean"], "ssim_final_std": ssim["std"],
            "pearson_final_mean": pearson["mean"], "pearson_final_std": pearson["std"],
            "spearman_final_mean": spearman["mean"], "spearman_final_std": spearman["std"],
            "verdict_passed_count": passed, "n_images": ssim["n"],
        })
    _write_image_csv(out_rows, path, [
        "method", "ssim_final_mean", "ssim_final_std",
        "pearson_final_mean", "pearson_final_std",
        "spearman_final_mean", "spearman_final_std",
        "verdict_passed_count", "n_images",
    ])


def _plot_faithfulness_by_method(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import defaultdict

    data: dict = {m: {b: {"ins": [], "del": []} for b in IMAGE_BASELINES} for m in IMAGE_METHODS}
    for r in rows:
        if not _is_nan(r["insertion_auc"]):
            data[r["method"]][r["baseline"]]["ins"].append(float(r["insertion_auc"]))
            data[r["method"]][r["baseline"]]["del"].append(float(r["deletion_auc"]))

    baseline_colors = {"zero": "#2563eb", "mean": "#16a34a", "gaussian_blur": "#ea580c"}
    baseline_labels = {"zero": "Чёрный (zero)", "mean": "Среднее ImageNet", "gaussian_blur": "Блур"}
    x = np.arange(len(IMAGE_METHODS))
    bar_width = 0.22
    offsets = [-bar_width, 0.0, bar_width]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric_key, title in [
        (axes[0], "ins", "AUC включения (выше = лучше)"),
        (axes[1], "del", "AUC исключения (ниже = лучше)"),
    ]:
        for b_idx, baseline in enumerate(IMAGE_BASELINES):
            means, stds = [], []
            for method in IMAGE_METHODS:
                vals = data[method][baseline][metric_key]
                means.append(float(np.mean(vals)) if vals else float("nan"))
                stds.append(float(np.std(vals)) if vals else 0.0)
            ax.bar(x + offsets[b_idx], means, bar_width,
                   label=baseline_labels[baseline], color=baseline_colors[baseline],
                   alpha=0.8, yerr=stds, capsize=4, error_kw={"elinewidth": 1})
        ax.set_xticks(x)
        ax.set_xticklabels([IMAGE_METHOD_LABELS[m] for m in IMAGE_METHODS])
        ax.set_ylabel("Среднее AUC +/- std")
        ax.set_title(title)
        ax.legend(title="Baseline", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Достоверность изображений: AUC включения/исключения по методу и базе", y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_sanity_cascade_mean(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict = {m: {i: [] for i in range(6)} for m in IMAGE_METHODS}
    for r in rows:
        if not _is_nan(r["ssim"]):
            data[r["method"]][int(r["stage_idx"])].append(float(r["ssim"]))

    styles = {
        "gradcam":    {"color": "#2563eb", "ls": "-"},
        "gradcam_pp": {"color": "#ea580c", "ls": "--"},
        "guided_bp":  {"color": "#16a34a", "ls": ":"},
    }
    x_labels = ["Original", "fc", "fc+L4", "fc+L4+L3", "fc+L4+3+2", "All"]
    xs = list(range(6))

    fig, ax = plt.subplots(figsize=(9, 5))
    for method in IMAGE_METHODS:
        means = np.array([np.mean(data[method][i]) if data[method][i] else np.nan for i in xs])
        stds  = np.array([np.std(data[method][i])  if data[method][i] else 0.0    for i in xs])
        s = styles[method]
        ax.plot(xs, means, label=IMAGE_METHOD_LABELS[method],
                color=s["color"], linestyle=s["ls"], marker="o", linewidth=2)
        ax.fill_between(xs, means - stds, means + stds, alpha=0.15, color=s["color"])

    ax.axhline(0.3, color="gray", linestyle="--", alpha=0.5, linewidth=1, label="SSIM = 0.3 (порог)")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Этап рандомизации")
    ax.set_ylabel("Среднее SSIM (по изображениям) +/- std")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Проверка адекватности — SSIM-каскад (Adebayo et al. 2018)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_sanity_final_distribution(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict = {m: [] for m in IMAGE_METHODS}
    for r in rows:
        if not _is_nan(r["ssim_final"]):
            data[r["method"]].append(float(r["ssim_final"]))

    colors = {"gradcam": "#2563eb", "gradcam_pp": "#ea580c", "guided_bp": "#16a34a"}
    positions = list(range(len(IMAGE_METHODS)))

    fig, ax = plt.subplots(figsize=(7, 5))
    boxes = ax.boxplot(
        [data[m] for m in IMAGE_METHODS],
        positions=positions, patch_artist=True,
        medianprops={"color": "white", "linewidth": 2},
        widths=0.4,
    )
    for patch, method in zip(boxes["boxes"], IMAGE_METHODS):
        patch.set_facecolor(colors[method])
        patch.set_alpha(0.7)

    rng = np.random.default_rng(42)
    for pos, method in zip(positions, IMAGE_METHODS):
        vals = data[method]
        n = len(vals)
        jitter = rng.uniform(-0.08, 0.08, size=n) if n > 1 else [0.0]
        ax.scatter([pos + j for j in jitter], vals,
                   color=colors[method], s=35, alpha=0.9, zorder=5)

    ax.axhline(0.3, color="gray", linestyle="--", alpha=0.5, linewidth=1, label="SSIM = 0.3 (порог)")
    ax.set_xticks(positions)
    ax.set_xticklabels([IMAGE_METHOD_LABELS[m] for m in IMAGE_METHODS])
    ax.set_ylabel("SSIM при полной рандомизации (этап 5)")
    ax.set_title("Проверка адекватности — распределение финального SSIM по методам")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _print_image_summary(faith_rows: list[dict], sanity_wide_rows: list[dict]) -> None:
    sep = "=" * 72
    print(f"\n{sep}")
    print("  Бенчмарк изображений -- Итоговая сводка")
    print(sep)

    if faith_rows:
        print("\n  - Достоверность (insertion_auc, среднее по изображениям) -")
        print(f"  {'Метод':<14} {'Baseline':<16} {'Ins. AUC':>9}  {'Del. AUC':>9}")
        print(f"  {sep}")
        for method in IMAGE_METHODS:
            for baseline in IMAGE_BASELINES:
                group = [r for r in faith_rows if r["method"] == method and r["baseline"] == baseline]
                ins = _stats_clean([r["insertion_auc"] for r in group])
                del_ = _stats_clean([r["deletion_auc"] for r in group])
                ins_s = f"{ins['mean']:.4f} +/-{ins['std']:.4f}" if not _is_nan(ins["mean"]) else "-"
                del_s = f"{del_['mean']:.4f} +/-{del_['std']:.4f}" if not _is_nan(del_["mean"]) else "-"
                print(f"  {IMAGE_METHOD_LABELS[method]:<14} {baseline:<16} {ins_s:>14}  {del_s:>14}")

    if sanity_wide_rows:
        print("\n  - Адекватность (ssim_final, среднее по изображениям) -")
        print(f"  {'Метод':<14} {'SSIM[5] mean+/-std':>18}  {'Прошли (SSIM<0.3)':>18}")
        print(f"  {sep}")
        for method in IMAGE_METHODS:
            group = [r for r in sanity_wide_rows if r["method"] == method]
            ssim = _stats_clean([r["ssim_final"] for r in group])
            passed = sum(1 for r in group if not _is_nan(r["ssim_final"]) and float(r["ssim_final"]) < 0.3)
            ssim_s = f"{ssim['mean']:.4f} +/-{ssim['std']:.4f}" if not _is_nan(ssim["mean"]) else "-"
            print(f"  {IMAGE_METHOD_LABELS[method]:<14} {ssim_s:>18}  {passed}/{ssim['n']:>16}")

    print(f"{'='*72}\n")


def run_image_benchmark(args: argparse.Namespace, out_dir: Path) -> None:
    images_dir: Path = (
        args.images_dir
        if args.images_dir
        else Path(__file__).resolve().parents[1] / "sample_data" / "images"
    )

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if images_dir.exists() else []

    if not image_paths:
        print(f"\n  Изображений не найдено в: {images_dir}")
        print("  Поместите туда тестовые изображения (рекомендуется: 5-10 разных классов ImageNet).")
        print("  Поддерживаемые форматы: .jpg, .jpeg, .png")
        return

    run_faith = not args.no_faithfulness_images
    run_sanity = not args.no_sanity_images
    n_images = len(image_paths)
    est_s = (n_images * len(IMAGE_METHODS) * len(IMAGE_BASELINES) * 8 if run_faith else 0) + \
            (n_images * len(IMAGE_METHODS) * 25 if run_sanity else 0)
    est_min = max(1, round(est_s / 60))

    print(f"\n{'='*72}")
    print("  Бенчмарк изображений")
    print(f"{'='*72}")
    print(f"  Папка изображений : {images_dir}")
    print(f"  Изображения ({n_images}) : {', '.join(p.name for p in image_paths)}")
    print(f"  Методы            : {', '.join(IMAGE_METHODS)}")
    print(f"  Faithfulness      : {'yes (' + ', '.join(IMAGE_BASELINES) + ')' if run_faith else 'пропущено (--no-faithfulness-images)'}")
    print(f"  Sanity            : {'yes (каскад, 6 этапов)' if run_sanity else 'пропущено (--no-sanity-images)'}")
    print(f"\n  Проход обработает {n_images} изображений x {len(IMAGE_METHODS)} методов "
          f"x ({len(IMAGE_BASELINES)} базы Faithfulness + 1 Sanity).")
    print(f"  Примерное время на CPU: ~{est_min} мин. Продолжить? [y/N]")

    if not args.yes:
        resp = input("  ").strip().lower()
        if resp != "y":
            print("  Отменено.")
            return
    else:
        print("  Подтверждено автоматически (--yes).")

    # Загружаем ResNet18 в кэш один раз
    print("\n  Загрузка ResNet18...", end=" ", flush=True)
    from app.services.model_loader import _load_image_model, _cache as _model_cache
    if "image_model" not in _model_cache:
        _load_image_model()
    print("done.")

    # -- Data collection -------------------------------------------------------
    faith_rows: list[dict] = []
    sanity_long_rows: list[dict] = []
    sanity_wide_rows: list[dict] = []
    timing_rows: list[dict] = []
    nan_count = 0
    wall_start = time.perf_counter()

    for img_idx, img_path in enumerate(image_paths):
        img_name = img_path.name
        img_bytes = img_path.read_bytes()
        print(f"\n  [{img_idx+1}/{n_images}] {img_name}", flush=True)

        for method in IMAGE_METHODS:
            # Достоверность (Faithfulness)
            if run_faith:
                for baseline in IMAGE_BASELINES:
                    try:
                        from app.services.image_faithfulness import compute_faithfulness
                        t0 = time.perf_counter()
                        res = compute_faithfulness(
                            img_bytes, method=method, layer="layer4",
                            baseline=baseline, n_steps=50,
                        )
                        rt = (time.perf_counter() - t0) * 1000
                        faith_rows.append({
                            "image": img_name, "method": method, "baseline": baseline,
                            "insertion_auc": res.insertion_auc,
                            "deletion_auc": res.deletion_auc,
                        })
                        timing_rows.append({
                            "image": img_name, "method": method,
                            "task": f"faithfulness_{baseline}", "runtime_ms": round(rt, 1),
                        })
                        print(f"    {IMAGE_METHOD_LABELS[method]:<12} faith({baseline:<12}) "
                              f"ins={res.insertion_auc:.4f}  del={res.deletion_auc:.4f}  "
                              f"({rt/1000:.1f}s)", flush=True)
                    except Exception as exc:
                        logger.warning("Faith failed %s/%s/%s: %s", img_name, method, baseline, exc)
                        faith_rows.append({
                            "image": img_name, "method": method, "baseline": baseline,
                            "insertion_auc": float("nan"), "deletion_auc": float("nan"),
                        })
                        timing_rows.append({
                            "image": img_name, "method": method,
                            "task": f"faithfulness_{baseline}", "runtime_ms": float("nan"),
                        })
                        nan_count += 1

            # Адекватность (Sanity)
            if run_sanity:
                try:
                    from app.services.image_sanity import run_image_sanity_cascade
                    t0 = time.perf_counter()
                    san = run_image_sanity_cascade(
                        img_bytes, method=method, target_layer="layer4",
                    )
                    rt = (time.perf_counter() - t0) * 1000
                    for s_idx, (s_label, ssim_v, pearson_v, spearman_v) in enumerate(
                        zip(san.stages, san.ssim, san.pearson, san.spearman)
                    ):
                        sanity_long_rows.append({
                            "image": img_name, "method": method,
                            "stage_idx": s_idx, "stage_label": s_label,
                            "ssim": ssim_v, "pearson": pearson_v, "spearman": spearman_v,
                        })
                    sanity_wide_rows.append({
                        "image": img_name, "method": method,
                        "ssim_final": san.ssim[-1],
                        "pearson_final": san.pearson[-1],
                        "spearman_final": san.spearman[-1],
                        "runtime_ms": round(rt, 1),
                    })
                    timing_rows.append({
                        "image": img_name, "method": method,
                        "task": "sanity", "runtime_ms": round(rt, 1),
                    })
                    print(f"    {IMAGE_METHOD_LABELS[method]:<12} sanity       "
                          f"SSIM[5]={san.ssim[-1]:.4f}  ({rt/1000:.1f}s)", flush=True)
                except Exception as exc:
                    logger.warning("Sanity failed %s/%s: %s", img_name, method, exc)
                    for s_idx, s_label in enumerate(_IMAGE_STAGE_LABELS):
                        sanity_long_rows.append({
                            "image": img_name, "method": method,
                            "stage_idx": s_idx, "stage_label": s_label,
                            "ssim": float("nan"), "pearson": float("nan"), "spearman": float("nan"),
                        })
                    sanity_wide_rows.append({
                        "image": img_name, "method": method,
                        "ssim_final": float("nan"), "pearson_final": float("nan"),
                        "spearman_final": float("nan"), "runtime_ms": float("nan"),
                    })
                    timing_rows.append({
                        "image": img_name, "method": method,
                        "task": "sanity", "runtime_ms": float("nan"),
                    })
                    nan_count += 1

        gc.collect()

    wall_total = time.perf_counter() - wall_start

    # -- Запись выходных файлов ------------------------------------------------
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _write_image_csv(faith_rows, out_dir / "per_image_faithfulness.csv",
                     ["image", "method", "baseline", "insertion_auc", "deletion_auc"])

    _write_image_csv(sanity_long_rows, out_dir / "per_image_sanity.csv",
                     ["image", "method", "stage_idx", "stage_label", "ssim", "pearson", "spearman"])

    _write_image_csv(sanity_wide_rows, out_dir / "per_image_sanity_wide.csv",
                     ["image", "method", "ssim_final", "pearson_final", "spearman_final", "runtime_ms"])

    _write_image_csv(timing_rows, out_dir / "per_image_timing.csv",
                     ["image", "method", "task", "runtime_ms"])

    if faith_rows:
        _write_summary_faithfulness(faith_rows, out_dir / "summary_faithfulness.csv")
    if sanity_wide_rows:
        _write_summary_sanity(sanity_wide_rows, out_dir / "summary_sanity.csv")

    if faith_rows:
        try:
            _plot_faithfulness_by_method(faith_rows, plots_dir / "faithfulness_by_method.png")
        except Exception as exc:
            logger.warning("Plot faithfulness_by_method failed: %s", exc)
    if sanity_long_rows:
        try:
            _plot_sanity_cascade_mean(sanity_long_rows, plots_dir / "sanity_cascade_mean.png")
        except Exception as exc:
            logger.warning("Plot sanity_cascade_mean failed: %s", exc)
    if sanity_wide_rows:
        try:
            _plot_sanity_final_distribution(sanity_wide_rows, plots_dir / "sanity_final_distribution.png")
        except Exception as exc:
            logger.warning("Plot sanity_final_distribution failed: %s", exc)

    # Конфигурация бенчмарка
    config = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "images_dir": str(images_dir),
        "image_files": [p.name for p in image_paths],
        "methods": IMAGE_METHODS,
        "baselines": IMAGE_BASELINES,
        "run_faithfulness": run_faith,
        "run_sanity": run_sanity,
        "n_steps_faithfulness": 50,
        "wall_time_s": round(wall_total, 1),
        "nan_count": nan_count,
        "git_commit": _get_git_hash(),
        "python_version": sys.version,
        "packages": _get_pkg_versions(),
    }
    (out_dir / "benchmark_config.json").write_text(json.dumps(config, indent=2))

    # Статистический отчёт через statistical_tests.py
    try:
        st_path = Path(__file__).parent / "statistical_tests.py"
        spec = importlib.util.spec_from_file_location("statistical_tests", st_path)
        st = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(st)  # type: ignore[union-attr]
        st.run_image_tests(out_dir)
    except Exception as exc:
        logger.warning("Statistical report failed: %s", exc)

    print(f"\n  Выходные файлы в: {out_dir}")
    for f in sorted(out_dir.rglob("*")):
        if f.is_file():
            print(f"    {f.relative_to(out_dir)}")

    print(f"\n  Время: {wall_total:.1f}s ({wall_total/60:.1f} мин)  NaN-комбинаций: {nan_count}")

    _print_image_summary(faith_rows, sanity_wide_rows)


# -- Точка входа CLI ------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--n-samples", type=int, default=None, metavar="N",
        help="Количество случайных табличных образцов (по умолчанию: 20; 0 при --images only)",
    )
    p.add_argument(
        "--out", type=Path, default=None, metavar="DIR",
        help="Выходная директория (по умолчанию: benchmark_results/<ts>/ или results/images/<ts>/)",
    )
    p.add_argument("--seed", type=int, default=42, help="Случайное зерно (по умолчанию: 42)")
    p.add_argument(
        "--shap-samples", type=int, default=50, metavar="N",
        help="Число возмущений SHAP KernelExplainer на вызов (по умолчанию: 50)",
    )
    p.add_argument(
        "--lime-samples", type=int, default=200, metavar="N",
        help="Число возмущений LIME на вызов (по умолчанию: 200)",
    )
    p.add_argument(
        "--no-stability", action="store_true",
        help="Пропустить анализ устойчивости",
    )
    p.add_argument(
        "--no-faithfulness", action="store_true",
        help="Пропустить кривые достоверности для табличных данных",
    )
    p.add_argument(
        "--sanity", action="store_true",
        help="Включить проверки адекватности для табличных данных",
    )
    # Флаги бенчмарка изображений
    p.add_argument(
        "--images", action="store_true",
        help="Включить бенчмарк изображений (Faithfulness + Sanity по всем изображениям в --images-dir)",
    )
    p.add_argument(
        "--images-dir", type=Path, default=None, metavar="DIR",
        help="Директория с тестовыми изображениями (по умолчанию: backend/sample_data/images/)",
    )
    p.add_argument(
        "--no-sanity-images", action="store_true",
        help="Пропустить каскад проверки адекватности для изображений",
    )
    p.add_argument(
        "--no-faithfulness-images", action="store_true",
        help="Пропустить faithfulness включения/исключения для изображений",
    )
    p.add_argument(
        "--yes", action="store_true",
        help="Автоматически подтверждать все запросы (неинтерактивный режим)",
    )
    p.add_argument("--verbose", action="store_true", help="Включить DEBUG-логирование")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # -- Значение n_samples зависит от режима ---------------------------------
    n_samples: int = args.n_samples if args.n_samples is not None else (0 if args.images else 20)

    # -- Выходная директория ---------------------------------------------------
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out:
        out_dir: Path = args.out
    elif args.images and n_samples == 0:
        out_dir = Path(__file__).resolve().parents[1] / "results" / "images" / ts
    else:
        out_dir = Path(__file__).resolve().parents[1] / "benchmark_results" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Табличный бенчмарк (пропускается при --images only) ------------------
    if n_samples > 0:
        cfg = BenchmarkConfig(
            n_samples=n_samples,
            seed=args.seed,
            shap_samples=args.shap_samples,
            lime_samples=args.lime_samples,
            run_stability=not args.no_stability,
            run_faithfulness=not args.no_faithfulness,
            run_sanity=args.sanity,
        )

        print("Загрузка артефактов модели...", flush=True)
        from app.services.model_loader import _load_tabular_model, _cache
        from app.services.adapters.pytorch_adapter import PyTorchTabularAdapter

        _load_tabular_model()
        if "tabular_adapter" not in _cache:
            print("ОШИБКА: артефакты табличной модели не найдены.")
            print("Запустите: python scripts/train_tabular_model.py")
            sys.exit(1)
        adapter: PyTorchTabularAdapter = _cache["tabular_adapter"]

        config_path = out_dir / "benchmark_config.json"
        config_path.write_text(json.dumps(asdict(cfg), indent=2))
        print(f"Конфигурация сохранена -> {config_path}")

        runner = BenchmarkRunner(cfg, adapter)
        wall_start = time.perf_counter()
        print(f"\nОбработка {cfg.n_samples} табличных образцов...")
        results = runner.run()
        wall_total = time.perf_counter() - wall_start

        per_sample_path = out_dir / "per_sample.csv"
        _write_per_sample_csv(results, per_sample_path)
        print(f"Данные по образцам -> {per_sample_path}")

        summary = _compute_summary(results)
        summary_path = out_dir / "summary.csv"
        _write_summary_csv(summary, summary_path)
        print(f"Сводная статистика -> {summary_path}")

        full_report_path = out_dir / "report.json"
        full_report_path.write_text(
            json.dumps(
                {"config": asdict(cfg), "wall_time_s": round(wall_total, 2),
                 "summary": summary, "samples": [asdict(r) for r in results]},
                indent=2,
                default=lambda v: None if v != v else v,
            )
        )
        print(f"Полный отчёт   -> {full_report_path}")
        _print_summary_table(results, summary, cfg)

    # -- Бенчмарк изображений --------------------------------------------------
    if args.images:
        run_image_benchmark(args, out_dir)


if __name__ == "__main__":
    main()
