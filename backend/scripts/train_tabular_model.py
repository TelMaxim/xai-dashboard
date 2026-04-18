"""
Train a minimal PyTorch MLP on sklearn breast_cancer and save artifacts.

Run from the backend/ directory:
    python scripts/train_tabular_model.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Make sure app/ is importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.mlp import TabularMLP

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

EPOCHS = 100
LR = 1e-3
BATCH_SIZE = 32
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# ── data ─────────────────────────────────────────────────────────────────────
data = load_breast_cancer()
X, y = data.data.astype(np.float32), data.target.astype(np.int64)
feature_names: list[str] = list(data.feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

# ── model ────────────────────────────────────────────────────────────────────
model = TabularMLP(input_dim=X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

X_train_t = torch.from_numpy(X_train)
y_train_t = torch.from_numpy(y_train)

model.train()
for epoch in range(1, EPOCHS + 1):
    permutation = torch.randperm(len(X_train_t))
    epoch_loss = 0.0
    for i in range(0, len(X_train_t), BATCH_SIZE):
        idx = permutation[i : i + BATCH_SIZE]
        xb, yb = X_train_t[idx], y_train_t[idx]
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={epoch_loss:.4f}")

# ── evaluate ─────────────────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    logits = model(torch.from_numpy(X_test))
    preds = logits.argmax(dim=1).numpy()
accuracy = (preds == y_test).mean()
print(f"Test accuracy: {accuracy:.4f}")

# ── save artifacts ────────────────────────────────────────────────────────────
torch.save(model.state_dict(), ARTIFACTS_DIR / "tabular_model.pt")

with open(ARTIFACTS_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open(ARTIFACTS_DIR / "feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

print(f"Artifacts saved to {ARTIFACTS_DIR}")
