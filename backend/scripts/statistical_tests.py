"""
Статистические тесты для результатов бенчмарка XAI изображений.

Критерии знаковых рангов Вилкоксона с поправкой Холма-Бонферрони
для всех попарных сравнений методов (faithfulness + sanity).

Использование в режиме скрипта:
    python scripts/statistical_tests.py --results-dir results/images_dryrun/

Вызывается автоматически из benchmark.py --images в конце прохода.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon as _scipy_wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_METHODS = ["gradcam", "gradcam_pp", "guided_bp"]
_METHOD_LABELS = {"gradcam": "Grad-CAM", "gradcam_pp": "Grad-CAM++", "guided_bp": "Guided BP"}
_BASELINES = ["zero", "mean", "gaussian_blur"]
_METHOD_PAIRS = [
    ("gradcam", "gradcam_pp"),
    ("gradcam", "guided_bp"),
    ("gradcam_pp", "guided_bp"),
]


def _parse_float(s: str) -> float:
    if s in ("nan", "NaN", "", "None", "inf", "-inf"):
        return float("nan")
    return float(s)


def _is_nan(v: Any) -> bool:
    try:
        return v != v
    except TypeError:
        return False


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Возвращает скорректированные по Холму-Бонферрони p-значения (в том же порядке, что и входные)."""
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i] if not _is_nan(p_values[i]) else 1.0)
    adjusted = [float("nan")] * n
    prev = 0.0
    for rank, idx in enumerate(order):
        if _is_nan(p_values[idx]):
            adjusted[idx] = float("nan")
        else:
            adj = min(1.0, max(prev, p_values[idx] * (n - rank)))
            adjusted[idx] = adj
            prev = adj
    return adjusted


def _wilcoxon_pair(a: list[float], b: list[float]) -> tuple[float, float, int]:
    """Парный критерий знаковых рангов Вилкоксона. Возвращает (mean_diff, p_value, n_pairs)."""
    pairs = [(ai, bi) for ai, bi in zip(a, b) if not _is_nan(ai) and not _is_nan(bi)]
    n = len(pairs)
    if n < 4:
        return float("nan"), float("nan"), n
    a_c = [p[0] for p in pairs]
    b_c = [p[1] for p in pairs]
    mean_diff = float(np.mean(a_c)) - float(np.mean(b_c))
    diffs = np.array(a_c) - np.array(b_c)
    if np.all(diffs == 0):
        return mean_diff, 1.0, n
    try:
        _, p = _scipy_wilcoxon(a_c, b_c, alternative="two-sided")
        return mean_diff, float(p), n
    except Exception:
        return mean_diff, float("nan"), n


def run_image_tests(out_dir: Path) -> str:
    """
    Читает CSV-файлы бенчмарка, проводит тесты Вилкоксона с поправкой Холма-Бонферрони,
    записывает statistical_report.md в out_dir. Возвращает текст отчёта.
    """
    faith_path = out_dir / "per_image_faithfulness.csv"
    sanity_path = out_dir / "per_image_sanity_wide.csv"

    if not faith_path.exists() or not sanity_path.exists():
        raise FileNotFoundError(f"Required CSVs not found in {out_dir}")

    with open(faith_path, newline="") as f:
        faith_rows = list(csv.DictReader(f))
    with open(sanity_path, newline="") as f:
        sanity_rows = list(csv.DictReader(f))

    images = sorted({r["image"] for r in faith_rows})
    n_images = len(images)

    # ── Формирование набора тестов ────────────────────────────────────────────
    tests: list[dict] = []

    # Faithfulness: insertion_auc, по каждому baseline и паре методов
    for baseline in _BASELINES:
        for m_a, m_b in _METHOD_PAIRS:
            a_vals, b_vals = [], []
            for img in images:
                ra = next((r for r in faith_rows if r["image"] == img and r["method"] == m_a and r["baseline"] == baseline), None)
                rb = next((r for r in faith_rows if r["image"] == img and r["method"] == m_b and r["baseline"] == baseline), None)
                a_vals.append(_parse_float(ra["insertion_auc"]) if ra else float("nan"))
                b_vals.append(_parse_float(rb["insertion_auc"]) if rb else float("nan"))
            mean_diff, p, n = _wilcoxon_pair(a_vals, b_vals)
            tests.append({
                "comparison": f"{_METHOD_LABELS[m_a]} vs {_METHOD_LABELS[m_b]}",
                "metric": f"insertion_auc ({baseline})",
                "mean_diff": mean_diff, "p": p, "n": n,
            })

    # Sanity: ssim_final, по каждой паре методов
    for m_a, m_b in _METHOD_PAIRS:
        a_vals, b_vals = [], []
        for img in images:
            ra = next((r for r in sanity_rows if r["image"] == img and r["method"] == m_a), None)
            rb = next((r for r in sanity_rows if r["image"] == img and r["method"] == m_b), None)
            a_vals.append(_parse_float(ra["ssim_final"]) if ra else float("nan"))
            b_vals.append(_parse_float(rb["ssim_final"]) if rb else float("nan"))
        mean_diff, p, n = _wilcoxon_pair(a_vals, b_vals)
        tests.append({
            "comparison": f"{_METHOD_LABELS[m_a]} vs {_METHOD_LABELS[m_b]}",
            "metric": "ssim_final (sanity)",
            "mean_diff": mean_diff, "p": p, "n": n,
        })

    # ── Поправка Холма-Бонферрони ─────────────────────────────────────────────
    raw_p = [t["p"] for t in tests]
    adj_p = _holm_bonferroni(raw_p)
    alpha = 0.05

    # ── Markdown-отчёт ───────────────────────────────────────────────────────
    def _fp(v: float) -> str:
        if _is_nan(v): return "--"
        return "<0.001" if v < 0.001 else f"{v:.4f}"

    def _fd(v: float) -> str:
        return f"{v:+.4f}" if not _is_nan(v) else "--"

    lines: list[str] = [
        "# Image XAI Method Comparison -- Statistical Report",
        "",
        f"> Generated by `benchmark.py --images` | "
        f"n = {n_images} images | seed = 42 | alpha = {alpha} (Holm-Bonferroni corrected)",
        "",
        "## Methods",
        "- **Faithfulness**: Insertion/Deletion AUC -- pixel-level, Petsiuk et al. (BMVC 2018)",
        "- **Sanity Check**: Parameter randomization cascade, Adebayo et al. (NeurIPS 2018)",
        "- **Statistical test**: Wilcoxon signed-rank, paired by image, two-tailed",
        "- **Correction**: Holm-Bonferroni across all pairwise comparisons",
        "",
        f"> **Power note**: With n = {n_images} images, statistical power is limited. "
        "Interpret effect sizes (Mean Delta) alongside p-values.",
        "",
        f"## Table 4.X -- Wilcoxon signed-rank test for XAI method comparison",
        f"(n = {n_images} images, alpha = {alpha}, Holm-Bonferroni corrected)",
        "",
        "| Comparison | Metric | Mean Delta | p | p_corrected | Significant |",
        "|------------|--------|--------|---|-------------|-------------|",
    ]

    for test, p_adj in zip(tests, adj_p):
        sig = "**Yes**" if (not _is_nan(p_adj) and p_adj <= alpha) else "No"
        lines.append(
            f"| {test['comparison']} | {test['metric']} "
            f"| {_fd(test['mean_diff'])} | {_fp(test['p'])} | {_fp(p_adj)} | {sig} |"
        )

    # Сводная таблица Faithfulness
    lines += [
        "",
        "## Faithfulness Summary (mean +/- std across images)",
        "",
        "| Method | Baseline | Insertion AUC | Deletion AUC |",
        "|--------|----------|---------------|--------------|",
    ]
    for m in _METHODS:
        for b in _BASELINES:
            group = [r for r in faith_rows if r["method"] == m and r["baseline"] == b]
            ins = [_parse_float(r["insertion_auc"]) for r in group if not _is_nan(_parse_float(r["insertion_auc"]))]
            del_ = [_parse_float(r["deletion_auc"]) for r in group if not _is_nan(_parse_float(r["deletion_auc"]))]
            ins_s = f"{np.mean(ins):.4f} +/- {np.std(ins):.4f}" if ins else "--"
            del_s = f"{np.mean(del_):.4f} +/- {np.std(del_):.4f}" if del_ else "--"
            lines.append(f"| {_METHOD_LABELS[m]} | {b} | {ins_s} | {del_s} |")

    # Сводная таблица Sanity
    lines += [
        "",
        "## Sanity Check Summary (mean +/- std across images)",
        "",
        "| Method | SSIM Final (mean +/- std) | Passed (SSIM < 0.3) |",
        "|--------|------------------------|----------------------|",
    ]
    for m in _METHODS:
        group = [r for r in sanity_rows if r["method"] == m]
        vals = [_parse_float(r["ssim_final"]) for r in group if not _is_nan(_parse_float(r["ssim_final"]))]
        passed = sum(1 for v in vals if v < 0.3)
        ssim_s = f"{np.mean(vals):.4f} +/- {np.std(vals):.4f}" if vals else "--"
        lines.append(f"| {_METHOD_LABELS[m]} | {ssim_s} | {passed}/{len(vals)} |")

    lines += [
        "",
        "## References",
        "- Petsiuk et al. 2018 *RISE: Randomized Input Sampling for Explanation of "
        "Black-box Models* (BMVC 2018)",
        "- Adebayo et al. 2018 *Sanity Checks for Saliency Maps* (NeurIPS 2018)",
        "- Holm 1979 *A Simple Sequentially Rejective Multiple Test Procedure* "
        "(Scandinavian Journal of Statistics)",
        "",
    ]

    report = "\n".join(lines)
    report_path = out_dir / "statistical_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n  Statistical report -> {report_path}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True,
                   help="Directory containing per_image_faithfulness.csv and per_image_sanity_wide.csv")
    args = p.parse_args()
    report = run_image_tests(args.results_dir)
    print("\n" + report[:2000])


if __name__ == "__main__":
    main()
