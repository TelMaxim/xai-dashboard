# Reproducibility Guide

This document provides the exact steps needed to reproduce every experiment and
result reported in the thesis, starting from a clean machine.

---

## 1. Environment

### System requirements

| Requirement | Minimum | Tested on |
|-------------|---------|-----------|
| OS | Linux, macOS, or Windows 10+ | Windows 11 Pro 10.0.26100 |
| Python | 3.11 | 3.11.9 |
| Node.js | 18 | 18 LTS |
| RAM | 4 GB | 16 GB |
| Disk | 5 GB | — |
| GPU | not required | CPU-only |

### Python dependencies (pinned)

All dependencies are pinned in [`backend/requirements.txt`](backend/requirements.txt):

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.1
python-multipart==0.0.9
scikit-learn==1.4.2
torch==2.3.0
torchvision==0.18.0
shap==0.45.1
lime==0.2.0.1
grad-cam==1.5.4
numpy==1.26.4
pandas==2.2.2
pillow==10.3.0
scipy==1.13.0
celery==5.3.6
redis==5.0.1
```

Install into a dedicated virtual environment:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Dataset

The breast cancer dataset is loaded directly from scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
# 569 samples, 30 features, 2 classes (0=malignant, 1=benign)
```

No external data download is required.

---

## 3. Model Training

Train the MLP and generate all artifacts with a fixed random seed:

```bash
cd backend
python scripts/train_tabular_model.py
```

**Reproducibility parameters (hard-coded in script):**

| Parameter | Value |
|-----------|-------|
| Seed | 42 |
| Train / test split | 80 / 20, stratified |
| Architecture | 30→64→32→2, ReLU activations |
| Optimizer | Adam, lr=0.001 |
| Loss | CrossEntropyLoss |
| Epochs | 100 |
| Batch size | 32 |

**Expected output:**

```
Epoch  20/100  loss=3.2841
Epoch  40/100  loss=1.1203
Epoch  60/100  loss=0.5872
Epoch  80/100  loss=0.3614
Epoch 100/100  loss=0.2490
Test accuracy: 0.9912
Artifacts saved to .../backend/artifacts
```

Exact test accuracy may differ by ±0.5 % across hardware due to floating-point
non-determinism in PyTorch on CPU.

**Generated artifacts:**

```
backend/artifacts/
├── tabular_model.pt     # PyTorch state dict
├── scaler.pkl           # Fitted StandardScaler (mean + std of training set)
└── feature_names.pkl    # Ordered list of 30 feature names
```

---

## 4. Running the Test Suite

Verify that the pure-logic metric functions are correct (no virtual environment
required — only `numpy` and `scipy`):

```bash
cd backend
pip install pytest numpy scipy   # if not already installed globally
pytest tests/test_metrics.py -v
```

Expected: **37 passed** in < 1 s.

To also run the CSV and agreement tests (requires `fastapi`, `pydantic`,
`scikit-learn`):

```bash
source .venv/bin/activate
pytest -v
```

Expected: **52 passed** (15 in `test_logic.py` + 37 in `test_metrics.py`).

---

## 5. Starting the Full Application

### Option A — Docker (recommended)

```bash
docker compose up --build
```

Wait for all services to report healthy, then open http://localhost:3000.

### Option B — Local processes

**Terminal 1 — Redis:**

```bash
# Linux / macOS
redis-server

# Windows (requires WSL or Redis for Windows)
redis-server.exe
```

**Terminal 2 — Backend API:**

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 3 — Celery worker:**

```bash
cd backend
source .venv/bin/activate
celery -A app.worker worker --loglevel=info --pool=solo
```

**Terminal 4 — Frontend:**

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

---

## 6. Reproducing the Benchmark Results

The benchmark CLI runs all XAI analyses in a controlled loop and writes
machine-readable CSV reports.

### Standard benchmark (agreement + stability + faithfulness, 20 samples)

```bash
cd backend
source .venv/bin/activate
python scripts/benchmark.py \
    --n-samples 20 \
    --seed 42 \
    --shap-samples 50 \
    --lime-samples 200 \
    --out results/standard
```

Runtime: approximately 10–20 minutes on a modern CPU.

### Minimal benchmark (agreement only, 5 samples — fast sanity check)

```bash
python scripts/benchmark.py \
    --n-samples 5 \
    --seed 42 \
    --no-stability \
    --no-faithfulness \
    --out results/minimal
```

Runtime: approximately 2–5 minutes.

### Full benchmark (including sanity checks)

```bash
python scripts/benchmark.py \
    --n-samples 20 \
    --seed 42 \
    --sanity \
    --out results/full
```

Runtime: approximately 30–60 minutes (sanity checks retrain the model per sample).

### Output structure

```
results/standard/
├── benchmark_config.json    # Exact config — use this to reproduce the run
├── per_sample.csv           # One row per sample with all metrics
├── summary.csv              # Mean / std / min / max for every metric
└── report.json              # Full structured report
```

To reproduce a previous run exactly, pass the same `--seed` and check that
`benchmark_config.json` matches.

---

## 7. Reproducing a Single Sample Explanation

The `/api/tabular/analyze?sync=true` endpoint can be called directly without
the browser:

```bash
# Analyze the built-in default sample (first row of breast_cancer dataset)
curl -X POST http://localhost:8000/api/tabular/analyze?sync=true

# Analyze a custom CSV row
curl -X POST http://localhost:8000/api/tabular/analyze?sync=true \
     -F "file=@backend/sample_data/sample_breast_cancer.csv"
```

The `sample_breast_cancer.csv` file contains two representative rows (one
malignant, one benign) from the dataset.

---

## 8. Reproducing Global SHAP

```bash
curl -X POST "http://localhost:8000/api/tabular/global-shap?sync=true&pred_class=0&n_samples=100"
```

This runs `shap.GradientExplainer` over 100 background samples and returns the
full SHAP matrix.  The result is deterministic (fixed seed in the service layer).

---

## 9. Known Non-Determinism Sources

| Source | Effect | Mitigation |
|--------|--------|-----------|
| PyTorch CPU floating-point | ±0.5 % in test accuracy | Accept; use `torch.manual_seed(42)` |
| SHAP KernelExplainer | Small variance across runs | Fixed `np.random.seed` per call in stability/sanity |
| LIME | Variance from sampling | Fixed `random_state=42` |
| Sanity data-randomization | Label shuffle varies | Fixed `np.random.seed(42)` in service |
| Benchmark sampling | Which samples are chosen | Controlled by `--seed` flag |

For the thesis tables, all numbers were generated with `--seed 42` and the
model trained with `SEED=42` (default in `train_tabular_model.py`).

---

## 10. Verifying Artifact Integrity

After training, verify the artifacts load and produce the expected prediction on
the default sample:

```bash
cd backend
source .venv/bin/activate
python - <<'EOF'
from app.services.model_loader import _load_tabular_model, _cache
from sklearn.datasets import load_breast_cancer
import numpy as np

_load_tabular_model()
adapter = _cache["tabular_adapter"]
x = load_breast_cancer().data[0].astype(np.float32)
probs = adapter.predict_proba(x.reshape(1, -1))[0]
pred = probs.argmax()
print(f"Sample 0 — prediction: {'benign' if pred == 1 else 'malignant'}")
print(f"Probabilities: malignant={probs[0]:.4f}  benign={probs[1]:.4f}")
EOF
```

Expected output (exact probabilities may differ slightly across hardware):

```
Sample 0 — prediction: malignant
Probabilities: malignant=0.97xx  benign=0.02xx
```

---

## 11. Version Control

All source code, pinned dependencies, and training scripts are committed to the
repository.  The `artifacts/` directory is intentionally excluded from version
control (generated by `train_tabular_model.py`).

To reproduce the full artefact set from scratch on a fresh clone:

```bash
git clone <repo-url>
cd xai-dashboard/backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_tabular_model.py
cd ..
docker compose up --build
```
