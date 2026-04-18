"""
Experimental Benchmark CLI
==========================

Runs SHAP, LIME, and optional downstream analyses (stability, faithfulness,
sanity) on N random samples from the breast cancer dataset and writes
machine-readable results alongside a human-readable summary table.

Usage (from backend/ directory):
    python scripts/benchmark.py --n-samples 20 --out results/
    python scripts/benchmark.py --n-samples 5 --sanity --verbose
    python scripts/benchmark.py --help
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Allow `python scripts/benchmark.py` from the backend/ directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import load_breast_cancer

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger("benchmark")

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class SampleMetrics:
    sample_idx: int
    predicted_class: str
    prediction: int

    # Timing (seconds)
    shap_time_s: float = 0.0
    lime_time_s: float = 0.0
    stability_time_s: float = 0.0
    faithfulness_time_s: float = 0.0
    sanity_time_s: float = 0.0

    # Agreement
    spearman_corr: float = float("nan")
    top_k_overlap: float = float("nan")
    verdict: str = ""

    # Stability — SHAP
    shap_cv_mean: float = float("nan")
    shap_lipschitz: float = float("nan")
    shap_cosine: float = float("nan")

    # Stability — LIME
    lime_cv_mean: float = float("nan")
    lime_lipschitz: float = float("nan")
    lime_cosine: float = float("nan")

    # Faithfulness — insertion AUC mean across baselines
    shap_insertion_auc_mean: float = float("nan")
    shap_deletion_auc_mean: float = float("nan")
    lime_insertion_auc_mean: float = float("nan")
    lime_deletion_auc_mean: float = float("nan")

    # Sanity — SHAP final cosine (all layers randomized)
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


# ── Core runner ────────────────────────────────────────────────────────────────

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
                f"  → {m.predicted_class:<10} "
                f"shap={m.shap_time_s:.1f}s  lime={m.lime_time_s:.1f}s  "
                f"ρ={m.spearman_corr:.3f}  overlap={m.top_k_overlap:.2f}"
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

        # Prediction
        probs = self.adapter.predict_proba(x_raw.reshape(1, -1))[0]
        pred_class = int(probs.argmax())
        predicted_class = _CLASS_NAMES[pred_class]

        m = SampleMetrics(
            sample_idx=idx,
            predicted_class=predicted_class,
            prediction=pred_class,
        )

        # ── SHAP ────────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        shap_vals = _compute_shap(x_raw, self.adapter, pred_class, nsamples=self.cfg.shap_samples)
        m.shap_time_s = time.perf_counter() - t0

        # ── LIME ────────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        lime_vals = _compute_lime(x_raw, self.adapter, pred_class, num_samples=self.cfg.lime_samples)
        m.lime_time_s = time.perf_counter() - t0

        # ── Agreement ───────────────────────────────────────────────────────
        agreement = _compute_agreement(shap_vals, lime_vals)
        m.spearman_corr = agreement.spearman_correlation
        m.top_k_overlap = agreement.top_k_overlap
        m.verdict = _verdict(agreement)

        # ── Stability ───────────────────────────────────────────────────────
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

        # ── Faithfulness ────────────────────────────────────────────────────
        if self.cfg.run_faithfulness:
            from app.services.faithfulness_service import compute_faithfulness
            t0 = time.perf_counter()
            faith = compute_faithfulness(x_raw, shap_vals, lime_vals, self.adapter, pred_class)
            m.faithfulness_time_s = time.perf_counter() - t0
            m.shap_insertion_auc_mean = float(np.mean([c.insertion_auc for c in faith.shap_baselines]))
            m.shap_deletion_auc_mean = float(np.mean([c.deletion_auc for c in faith.shap_baselines]))
            m.lime_insertion_auc_mean = float(np.mean([c.insertion_auc for c in faith.lime_baselines]))
            m.lime_deletion_auc_mean = float(np.mean([c.deletion_auc for c in faith.lime_baselines]))

        # ── Sanity ──────────────────────────────────────────────────────────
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


# ── Output helpers ─────────────────────────────────────────────────────────────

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
        clean = [v for v in values if v == v]  # drop NaN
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

    # Verdict distribution
    from collections import Counter
    summary["verdict_counts"] = dict(Counter(r.verdict for r in results))

    # Class distribution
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
        return f"{v:.{decimals}f}" if v == v else "—"

    sep = "─" * 72
    print(f"\n{'═'*72}")
    print(f"  XAI Benchmark Summary  |  n={cfg.n_samples}  seed={cfg.seed}")
    print(f"{'═'*72}")

    def _row(label: str, field_name: str, decimals: int = 3) -> None:
        s = summary.get(field_name, {})
        mean = _fmt(s.get("mean", float("nan")), decimals)
        std  = _fmt(s.get("std",  float("nan")), decimals)
        mn   = _fmt(s.get("min",  float("nan")), decimals)
        mx   = _fmt(s.get("max",  float("nan")), decimals)
        print(f"  {label:<36} {mean:>8}  ±{std:<8}  [{mn}, {mx}]")

    print(f"\n  {'Metric':<36} {'mean':>8}  {'±std':<9}  [min, max]")
    print(f"  {sep}")

    print("  — Timing —")
    _row("SHAP time (s)", "shap_time_s", 2)
    _row("LIME time (s)", "lime_time_s", 2)
    if cfg.run_stability:
        _row("Stability time (s)", "stability_time_s", 2)
    if cfg.run_faithfulness:
        _row("Faithfulness time (s)", "faithfulness_time_s", 2)
    if cfg.run_sanity:
        _row("Sanity time (s)", "sanity_time_s", 2)

    print("  — Agreement —")
    _row("Spearman ρ (SHAP vs LIME)", "spearman_corr")
    _row("Top-k overlap", "top_k_overlap")

    if cfg.run_stability:
        print("  — Stability —")
        _row("SHAP CV mean", "shap_cv_mean")
        _row("SHAP Lipschitz estimate", "shap_lipschitz")
        _row("SHAP cosine similarity", "shap_cosine")
        _row("LIME CV mean", "lime_cv_mean")
        _row("LIME Lipschitz estimate", "lime_lipschitz")
        _row("LIME cosine similarity", "lime_cosine")

    if cfg.run_faithfulness:
        print("  — Faithfulness —")
        _row("SHAP insertion AUC (mean over baselines)", "shap_insertion_auc_mean")
        _row("SHAP deletion AUC (mean over baselines)", "shap_deletion_auc_mean")
        _row("LIME insertion AUC (mean over baselines)", "lime_insertion_auc_mean")
        _row("LIME deletion AUC (mean over baselines)", "lime_deletion_auc_mean")

    if cfg.run_sanity:
        print("  — Sanity (Adebayo et al. 2018) —")
        _row("SHAP final cosine (all layers rand.)", "shap_sanity_final_cosine")
        _row("SHAP data rand. cosine", "shap_sanity_data_rand_cosine")
        _row("LIME final cosine (all layers rand.)", "lime_sanity_final_cosine")
        _row("LIME data rand. cosine", "lime_sanity_data_rand_cosine")

    # Verdict distribution
    verdict_counts = summary.get("verdict_counts", {})
    if verdict_counts:
        print("\n  — Verdict distribution —")
        for v, cnt in sorted(verdict_counts.items()):
            pct = cnt / cfg.n_samples * 100
            print(f"    {v:<44} {cnt:>3}  ({pct:.0f}%)")

    # Class distribution
    class_counts = summary.get("class_counts", {})
    if class_counts:
        print("\n  — Predicted class distribution —")
        for cls, cnt in sorted(class_counts.items()):
            pct = cnt / cfg.n_samples * 100
            print(f"    {cls:<44} {cnt:>3}  ({pct:.0f}%)")

    total_time = sum(
        r.shap_time_s + r.lime_time_s + r.stability_time_s
        + r.faithfulness_time_s + r.sanity_time_s
        for r in results
    )
    print(f"\n  Total wall time: {total_time:.1f}s")
    print(f"{'═'*72}\n")


# ── CLI entry point ────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--n-samples", type=int, default=20, metavar="N",
        help="Number of random samples to benchmark (default: 20)",
    )
    p.add_argument(
        "--out", type=Path, default=None, metavar="DIR",
        help="Output directory. Defaults to benchmark_results/<timestamp>/",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument(
        "--shap-samples", type=int, default=50, metavar="N",
        help="SHAP KernelExplainer perturbation samples per call (default: 50)",
    )
    p.add_argument(
        "--lime-samples", type=int, default=200, metavar="N",
        help="LIME perturbation samples per call (default: 200)",
    )
    p.add_argument(
        "--no-stability", action="store_true",
        help="Skip stability analysis (saves ~10-30s per sample)",
    )
    p.add_argument(
        "--no-faithfulness", action="store_true",
        help="Skip faithfulness curves (saves ~5-15s per sample)",
    )
    p.add_argument(
        "--sanity", action="store_true",
        help="Include sanity checks — very slow: retrains model per sample",
    )
    p.add_argument("--verbose", action="store_true", help="Emit DEBUG logs")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Output directory ─────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir: Path = args.out or (Path(__file__).resolve().parents[1] / "benchmark_results" / ts)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = BenchmarkConfig(
        n_samples=args.n_samples,
        seed=args.seed,
        shap_samples=args.shap_samples,
        lime_samples=args.lime_samples,
        run_stability=not args.no_stability,
        run_faithfulness=not args.no_faithfulness,
        run_sanity=args.sanity,
    )

    # ── Load model ───────────────────────────────────────────────────────────
    print("Loading model artifacts…", flush=True)
    from app.services.model_loader import _load_tabular_model, _cache
    from app.services.adapters.pytorch_adapter import PyTorchTabularAdapter

    _load_tabular_model()
    if "tabular_adapter" not in _cache:
        print("ERROR: tabular model artifacts not found.")
        print("Run: python scripts/train_tabular_model.py")
        sys.exit(1)
    adapter: PyTorchTabularAdapter = _cache["tabular_adapter"]

    # ── Save config ──────────────────────────────────────────────────────────
    config_path = out_dir / "benchmark_config.json"
    config_path.write_text(json.dumps(asdict(cfg), indent=2))
    print(f"Config saved → {config_path}")

    # ── Run ──────────────────────────────────────────────────────────────────
    runner = BenchmarkRunner(cfg, adapter)
    wall_start = time.perf_counter()

    print(f"\nRunning {cfg.n_samples} samples…")
    results = runner.run()

    wall_total = time.perf_counter() - wall_start

    # ── Write outputs ─────────────────────────────────────────────────────────
    per_sample_path = out_dir / "per_sample.csv"
    _write_per_sample_csv(results, per_sample_path)
    print(f"Per-sample data → {per_sample_path}")

    summary = _compute_summary(results)

    summary_path = out_dir / "summary.csv"
    _write_summary_csv(summary, summary_path)
    print(f"Summary stats  → {summary_path}")

    full_report_path = out_dir / "report.json"
    full_report_path.write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "wall_time_s": round(wall_total, 2),
                "summary": summary,
                "samples": [asdict(r) for r in results],
            },
            indent=2,
            default=lambda v: None if v != v else v,  # NaN → null
        )
    )
    print(f"Full report    → {full_report_path}")

    # ── Print table ──────────────────────────────────────────────────────────
    _print_summary_table(results, summary, cfg)


if __name__ == "__main__":
    main()
