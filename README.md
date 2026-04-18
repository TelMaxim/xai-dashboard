# XAI Dashboard

A scientifically rigorous web application for explaining and evaluating AI model decisions using
SHAP, LIME, Grad-CAM, and Grad-CAM++.  Built as a master's thesis artefact.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Quick Start — Docker](#quick-start--docker)
4. [Quick Start — Local Dev](#quick-start--local-dev)
5. [Project Structure](#project-structure)
6. [API Reference](#api-reference)
7. [XAI Methods](#xai-methods)
8. [Evaluation Metrics](#evaluation-metrics)
9. [Benchmark CLI](#benchmark-cli)
10. [Test Suite](#test-suite)
11. [Tech Stack](#tech-stack)

---

## Overview

The dashboard provides two analysis domains:

| Domain | Model | Explanation methods |
|--------|-------|---------------------|
| **Tabular** | PyTorch MLP trained on Wisconsin Breast Cancer (30 features, 2 classes) | SHAP KernelExplainer, LIME, Global SHAP beeswarm (GradientExplainer), SHAP waterfall, What-If sliders |
| **Image** | ResNet18 pre-trained on ImageNet (1 000 classes) | Grad-CAM, Grad-CAM++ with layer selector and opacity slider |

Each explanation is evaluated along four scientific dimensions:

| Dimension | Method | Reference |
|-----------|--------|-----------|
| **Faithfulness** | Insertion / deletion AUC, 4 baseline strategies | Petsiuk et al. (2018) |
| **Stability** | CV, Lipschitz estimate, cosine similarity | Alvarez-Melis & Jaakkola (2018) |
| **Sanity** | Parameter randomization cascade, data randomization | Adebayo et al. (2018) |
| **Agreement** | Spearman ρ, Top-k overlap (SHAP vs LIME) | — |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Browser  (React + Vite + TypeScript + Tailwind + Plotly.js)    │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP / REST
                    ┌────────▼────────┐
                    │  nginx  :80      │  Static files + API proxy
                    └────────┬────────┘
                             │
                    ┌────────▼────────────────┐
                    │  FastAPI  :8000          │  REST endpoints
                    │  ├── POST /api/tabular/* │
                    │  ├── POST /api/image/*   │
                    │  └── GET  /api/tasks/*   │
                    └────────┬────────────────┘
                             │ Celery tasks
              ┌──────────────▼──────────────────┐
              │  Celery Worker  (--pool=solo)    │
              │  ├── tabular_task               │
              │  ├── image_task                 │
              │  ├── faithfulness_task          │
              │  ├── stability_task             │
              │  ├── sanity_task                │
              │  └── global_shap_task           │
              └──────────────┬──────────────────┘
                             │ broker + backend
                    ┌────────▼────────┐
                    │  Redis  :6379    │
                    └─────────────────┘
```

All long-running analyses are submitted as Celery tasks and polled via
`GET /api/tasks/{task_id}`.  Every endpoint also accepts `?sync=true` to run
inline (useful for development without Redis).

---

## Quick Start — Docker

**Prerequisites:** Docker Desktop, ~5 GB disk (PyTorch image)

```bash
git clone <repo-url>
cd xai-dashboard

# 1 — Generate model artifacts (one-time)
cd backend
python scripts/train_tabular_model.py
cd ..

# 2 — Build and start all services
docker compose up --build

# Open http://localhost:3000
```

Services started:

| Service | Port | Notes |
|---------|------|-------|
| `frontend` | 3000 | nginx, proxies `/api` to backend |
| `backend` | 8000 | FastAPI + Uvicorn |
| `worker` | — | Celery, `--pool=solo` (Windows-safe) |
| `redis` | 6379 | Task broker + result backend |

Artifacts are mounted at `./backend/artifacts` and shared between
`backend` and `worker` so the model is loaded once.

---

## Quick Start — Local Dev

**Prerequisites:** Python 3.11, Node.js 18+, Redis running on localhost:6379

### Backend

```bash
cd backend

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Generate model artifacts (run once)
python scripts/train_tabular_model.py

# Start API server
uvicorn app.main:app --reload
# → http://localhost:8000/docs  (Swagger UI)
```

### Celery worker (separate terminal, same venv)

```bash
cd backend
source .venv/bin/activate
celery -A app.worker worker --loglevel=info --pool=solo
```

> `--pool=solo` is required on Windows.  On Linux/macOS you may omit it.

### Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

The Vite dev server proxies `/api` requests to `localhost:8000`
(configured in `vite.config.ts`).

---

## Project Structure

```
xai-dashboard/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, CORS, middleware, error handlers
│   │   ├── worker.py                # Celery app definition + worker_ready signal
│   │   ├── api/
│   │   │   ├── health.py            # GET  /health
│   │   │   ├── tabular.py           # POST /api/tabular/analyze
│   │   │   ├── image.py             # POST /api/image/analyze
│   │   │   ├── tasks.py             # GET  /api/tasks/{task_id}
│   │   │   ├── faithfulness.py      # POST /api/tabular/faithfulness
│   │   │   ├── stability.py         # POST /api/tabular/stability
│   │   │   ├── sanity.py            # POST /api/tabular/sanity-checks
│   │   │   ├── global_shap.py       # POST /api/tabular/global-shap
│   │   │   └── predict_proba.py     # POST /api/tabular/predict-proba  (sync)
│   │   ├── tasks/
│   │   │   ├── tabular_task.py
│   │   │   ├── image_task.py
│   │   │   ├── faithfulness_task.py
│   │   │   ├── stability_task.py
│   │   │   ├── sanity_task.py
│   │   │   └── global_shap_task.py
│   │   ├── services/
│   │   │   ├── model_loader.py      # Model cache, loaded at startup
│   │   │   ├── tabular_service.py   # SHAP + LIME + agreement
│   │   │   ├── image_service.py     # Grad-CAM / Grad-CAM++
│   │   │   ├── faithfulness_service.py
│   │   │   ├── stability_service.py
│   │   │   ├── sanity_service.py
│   │   │   ├── global_shap_service.py  # GradientExplainer (fast neural-net SHAP)
│   │   │   └── adapters/
│   │   │       ├── base.py          # ModelAdapter ABC
│   │   │       └── pytorch_adapter.py
│   │   ├── models/
│   │   │   └── mlp.py               # TabularMLP (30→64→32→2)
│   │   ├── schemas/
│   │   │   ├── tabular.py
│   │   │   ├── image.py
│   │   │   ├── faithfulness.py
│   │   │   ├── stability.py
│   │   │   ├── sanity.py
│   │   │   ├── global_shap.py
│   │   │   └── tasks.py
│   │   └── utils/
│   │       ├── logging.py
│   │       └── metrics.py           # Pure-logic helpers (numpy/scipy only)
│   ├── scripts/
│   │   ├── train_tabular_model.py   # Trains MLP, saves artifacts/
│   │   └── benchmark.py             # Experimental benchmark CLI
│   ├── tests/
│   │   ├── test_logic.py            # CSV parsing, verdict, agreement
│   │   └── test_metrics.py          # 37 pure-logic tests (no heavy deps)
│   ├── artifacts/                   # Generated by train script (gitignored)
│   │   ├── tabular_model.pt
│   │   ├── scaler.pkl
│   │   └── feature_names.pkl
│   ├── sample_data/
│   │   └── sample_breast_cancer.csv
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/
│       │   ├── TabularTab.tsx       # Main tabular analysis tab
│       │   ├── ImageTab.tsx         # Image analysis tab
│       │   ├── FeatureChart.tsx     # Horizontal bar chart
│       │   ├── FaithfulnessCard.tsx # Insertion/deletion curves
│       │   ├── StabilityCard.tsx    # CV + Lipschitz + cosine
│       │   ├── SanityCard.tsx       # Cascade + data-rand results
│       │   ├── GlobalSHAPCard.tsx   # Beeswarm scatter plot
│       │   ├── WaterfallChart.tsx   # SHAP waterfall
│       │   └── WhatIfCard.tsx       # Interactive what-if sliders
│       └── services/
│           └── api.ts               # Axios client + TypeScript types
├── docker-compose.yml
└── README.md
```

---

## API Reference

All endpoints return JSON.  Async endpoints return `{"task_id": "...", "status": "PENDING"}`;
poll with `GET /api/tasks/{task_id}` until `status` is `"SUCCESS"` or `"FAILURE"`.
Append `?sync=true` to run synchronously (no Celery required).

### Health

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service status and model load state |

### Tabular

| Method | Path | Body / Params | Description |
|--------|------|---------------|-------------|
| `POST` | `/api/tabular/analyze` | `file` (CSV, optional) | SHAP + LIME + agreement + waterfall data |
| `POST` | `/api/tabular/faithfulness` | `file` (CSV, optional) | Insertion / deletion AUC, 4 baselines |
| `POST` | `/api/tabular/stability` | `file` (CSV, optional) | CV, Lipschitz estimate, cosine similarity |
| `POST` | `/api/tabular/sanity-checks` | `file` (CSV, optional) | Cascade randomization + data randomization |
| `POST` | `/api/tabular/global-shap` | `pred_class`, `n_samples` | Population-level SHAP beeswarm (GradientExplainer) |
| `POST` | `/api/tabular/predict-proba` | JSON `{"features": {...}}` | Synchronous forward pass, returns probabilities |

### Image

| Method | Path | Body / Params | Description |
|--------|------|---------------|-------------|
| `POST` | `/api/image/analyze` | `file` (JPEG/PNG), `method`, `layer` | CAM heatmap overlay + prediction |

**Query params for `/api/image/analyze`:**

| Param | Values | Default | Notes |
|-------|--------|---------|-------|
| `method` | `gradcam` \| `gradcam_pp` | `gradcam` | Grad-CAM++ sharpens small objects |
| `layer` | `layer1` \| `layer2` \| `layer3` \| `layer4` | `layer4` | Earlier layers → texture features |
| `sync` | `true` \| `false` | `false` | Bypass Celery |

### Tasks

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/tasks/{task_id}` | Poll task state (`PENDING` / `STARTED` / `PROGRESS` / `SUCCESS` / `FAILURE`) |

**Task status response:**

```json
{
  "task_id": "abc123",
  "status": "PROGRESS",
  "stage": "Computing SHAP values",
  "result": null,
  "error": null
}
```

---

## XAI Methods

### SHAP — SHapley Additive exPlanations (local)

Grounded in cooperative game theory.  The Shapley value for feature $i$ is the
weighted average of its marginal contributions across all feature coalitions
$S \subseteq F \setminus \{i\}$:

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}
\bigl[f(S \cup \{i\}) - f(S)\bigr]$$

**Implementation:** `shap.KernelExplainer` with a 10-point k-means summary of the
training set as background.  100 perturbation samples per explanation.

### SHAP Waterfall

Decomposes the model output from a baseline expected value $E[f(x)]$ to the
predicted probability $\hat{p}$:

$$\hat{p} = E[f(x)] + \sum_{i=1}^{n} \phi_i$$

Rendered as a horizontal Plotly waterfall chart, top-10 features by |SHAP|.

### Global SHAP Beeswarm

Uses `shap.GradientExplainer` (backpropagation-based) to explain 100 background
samples simultaneously.  Each dot encodes one sample; x-axis = SHAP value;
color = normalized feature value (blue = low, red = high).  Features ranked by
mean $|\phi_i|$.

### LIME — Local Interpretable Model-Agnostic Explanations

Fits a sparse linear surrogate $g$ in the local neighbourhood of a single input:

$$\xi(x) = \arg\min_{g \in G}\; \mathcal{L}(f,\, g,\, \pi_x) + \Omega(g)$$

where $\pi_x$ is an exponential kernel weighting perturbed samples by proximity
to $x$, and $\Omega(g)$ penalizes complexity.  500 perturbation samples,
Ridge regression solver.

### What-If Analysis

Sliders for the top-10 SHAP features, range = [p5, p95] of the training
distribution.  On every slider change a debounced (400 ms) call to
`POST /api/tabular/predict-proba` updates the live prediction.

### Grad-CAM

Class-discriminative importance weight for convolutional feature map $k$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{ij}}$$

Localization map:

$$L^c = \text{ReLU}\!\left(\sum_k \alpha_k^c\, A^k\right)$$

### Grad-CAM++

Replaces the global-average gradient with a pixel-wise weighted sum, giving
sharper attribution for images with multiple object instances:

$$\alpha_k^c = \sum_{i,j} w_k^{ij} \cdot \text{ReLU}\!\left(
\frac{\partial y^c}{\partial A^k_{ij}}\right)$$

where $w_k^{ij} = \frac{(\partial^2 y^c / \partial (A^k_{ij})^2)}{2(\partial^2
y^c / \partial (A^k_{ij})^2) + \sum_{a,b} A^k_{ab}\,(\partial^3 y^c /
\partial (A^k_{ij})^3)}$.

---

## Evaluation Metrics

### Faithfulness (Petsiuk et al. 2018)

Features are ranked by $|\phi_i|$.  Two curves are computed for each of
four baseline strategies (zero / mean / Gaussian / median):

- **Insertion curve** — start from a fully masked input, reveal features one by one
  in importance order.  $P(\hat{y})$ should rise rapidly if the explanation is faithful.
- **Deletion curve** — start from the full input, remove features one by one.
  $P(\hat{y})$ should drop rapidly.

Area Under the Curve (trapezoidal):

$$\text{AUC} = \int_0^1 P(k/n)\, dk \approx \sum_{k=0}^{n-1}
\frac{P(k/n) + P((k+1)/n)}{2} \cdot \frac{1}{n}$$

Higher insertion AUC and lower deletion AUC indicate better faithfulness.

### Stability (Alvarez-Melis & Jaakkola 2018)

Three metrics computed over $n_{\text{repeats}} = 5$ and $n_{\text{perturb}} = 5$:

| Metric | Formula | Ideal |
|--------|---------|-------|
| **CV** (per feature) | $\sigma_i / (\|\mu_i\| + \varepsilon)$ | → 0 |
| **Lipschitz estimate** | $\hat{L} = \max_k \|\mathbf{e}(x') - \mathbf{e}(x)\|_2 / \|x' - x\|_2$ | → 0 |
| **Mean cosine similarity** | $\text{mean}_k\, \cos(\mathbf{e}(x'), \mathbf{e}(x))$ | → 1 |

Perturbations $x' = x + \delta$, where $\delta_i \sim \mathcal{N}(0,\, (0.1 \cdot \sigma_i^{\text{bg}})^2)$.

### Sanity Checks (Adebayo et al. 2018)

**Test 1 — Parameter randomization (cascade)**

MLP layers are re-initialized from output to input using Kaiming uniform /
uniform bias.  At each step, the similarity between the re-initialized model's
explanation and the original is measured via cosine similarity, Spearman $\rho$,
and top-5 overlap.  A model-sensitive explanation should show monotonically
decreasing similarity.

Cascade steps for the 30→64→32→2 MLP:

| Step | Layers randomized |
|------|------------------|
| 0 | None (original) |
| 1 | Output layer (32→2) |
| 2 | + Hidden layer 2 (64→32) |
| 3 | + Hidden layer 1 (30→64) — fully random |

**Test 2 — Data randomization**

A fresh model is trained for 50 epochs on label-permuted data (same architecture
and scaler).  Low similarity between the original and scrambled-model
explanations confirms the method is sensitive to learned patterns, not just
input statistics.

Pass criterion (Test 1): cosine similarity after full randomization < 0.5.

### SHAP–LIME Agreement

| Metric | Formula | Thresholds |
|--------|---------|------------|
| **Spearman ρ** | Rank correlation of $\|\phi_i\|$ vs $\|w_i^{\text{LIME}}\|$ | ≥ 0.7 → High |
| **Top-k overlap** | $\|S_{\text{SHAP}}^{(k)} \cap S_{\text{LIME}}^{(k)}\| / k$, $k=5$ | ≥ 0.6 → High |

Both thresholds must be satisfied for a **High consistency** verdict.

---

## Benchmark CLI

Run all XAI analyses in batch across $N$ random samples from the breast cancer
dataset.  Writes machine-readable reports and a summary table to stdout.

```bash
cd backend
source .venv/bin/activate          # or activate .venv\Scripts\activate on Windows

# Default: 20 samples, all metrics except sanity
python scripts/benchmark.py

# Faster run: skip faithfulness + stability
python scripts/benchmark.py --n-samples 10 --no-stability --no-faithfulness

# Full run with sanity checks (slow: retrains model per sample)
python scripts/benchmark.py --n-samples 5 --sanity

# Custom output directory and seed
python scripts/benchmark.py --n-samples 50 --out results/run1 --seed 0
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--n-samples N` | 20 | Number of random samples |
| `--out DIR` | `benchmark_results/<timestamp>/` | Output directory |
| `--seed N` | 42 | Random seed |
| `--shap-samples N` | 50 | SHAP KernelExplainer perturbations per call |
| `--lime-samples N` | 200 | LIME perturbation samples per call |
| `--no-stability` | — | Skip stability analysis |
| `--no-faithfulness` | — | Skip faithfulness analysis |
| `--sanity` | — | Include sanity checks (very slow) |
| `--verbose` | — | Enable DEBUG logs |

### Output files

| File | Description |
|------|-------------|
| `per_sample.csv` | One row per sample: prediction, timing, agreement, stability, faithfulness, sanity metrics |
| `summary.csv` | Mean / std / min / max for every numeric metric |
| `benchmark_config.json` | Exact configuration used for reproducibility |
| `report.json` | Full structured report (config + summary + per-sample data) |

### Example summary table

```
════════════════════════════════════════════════════════════════════════
  XAI Benchmark Summary  |  n=20  seed=42
════════════════════════════════════════════════════════════════════════

  Metric                                  mean      ±std       [min, max]
  ────────────────────────────────────────────────────────────────────────
  — Timing —
  SHAP time (s)                          18.34  ±2.11      [14.20, 23.50]
  LIME time (s)                           4.87  ±0.63      [ 3.92,  6.10]
  — Agreement —
  Spearman ρ (SHAP vs LIME)               0.721  ±0.098     [0.498, 0.891]
  Top-k overlap                           0.640  ±0.107     [0.400, 0.800]
  — Stability —
  SHAP CV mean                            0.142  ±0.031     [0.091, 0.208]
  SHAP Lipschitz estimate                 0.873  ±0.214     [0.412, 1.341]
  SHAP cosine similarity                  0.961  ±0.022     [0.912, 0.994]
```

---

## Test Suite

The test suite covers pure-logic metric functions only — no model artifacts or
network access required.

```bash
cd backend
pip install pytest numpy scipy
pytest -v
```

Tests run on the global Python 3.11 installation (no virtual environment needed
for the test suite).

| Test file | Coverage |
|-----------|----------|
| `tests/test_logic.py` | CSV parsing, verdict thresholds, agreement metrics (15 tests) |
| `tests/test_metrics.py` | Agreement, verdict, faithfulness AUC, baseline strategies, stability math, sanity constants, benchmark helpers (37 tests) |

Expected output: **52 passed** in < 2 s.

---

## Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Backend API | FastAPI + Uvicorn | 0.111 / 0.29 |
| Task queue | Celery + Redis | 5.3.6 / 5.0.1 |
| Tabular model | PyTorch MLP (30→64→32→2) | 2.3.0 |
| Image model | ResNet18 (ImageNet, pre-trained) | torchvision 0.18 |
| Local SHAP | `shap.KernelExplainer` (k-means bg) | 0.45.1 |
| Global SHAP | `shap.GradientExplainer` (backprop) | 0.45.1 |
| LIME | `lime.LimeTabularExplainer` | 0.2.0.1 |
| Grad-CAM / ++ | `pytorch_grad_cam` | 1.5.4 |
| Frontend | React 18 + Vite + TypeScript | — |
| Styling | Tailwind CSS | — |
| Charts | Plotly.js / react-plotly.js | — |
| HTTP client | Axios | — |
| Containerization | Docker + docker-compose | — |

---

## References

- Lundberg & Lee (2017). *A unified approach to interpreting model predictions.*
  NeurIPS 2017.
- Ribeiro et al. (2016). *"Why should I trust you?": Explaining the predictions
  of any classifier.* KDD 2016.
- Selvaraju et al. (2017). *Grad-CAM: Visual explanations from deep networks.*
  ICCV 2017.
- Chattopadhay et al. (2018). *Grad-CAM++: Generalized gradient-based visual
  explanations.* WACV 2018.
- Petsiuk et al. (2018). *RISE: Randomized input sampling for explanation.*
  BMVC 2018.  *(insertion / deletion AUC protocol)*
- Alvarez-Melis & Jaakkola (2018). *On the robustness of interpretability
  methods.* ICML Workshop 2018.  *(stability / Lipschitz)*
- Adebayo et al. (2018). *Sanity checks for saliency maps.* NeurIPS 2018.
