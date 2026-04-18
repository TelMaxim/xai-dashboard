import io
import logging
from typing import Optional, Union

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from sklearn.datasets import load_breast_cancer

from app.schemas.faithfulness import FaithfulnessResponse
from app.schemas.tasks import TaskSubmitResponse
from app.services.model_loader import get_feature_names, get_tabular_adapter, models_loaded

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tabular", tags=["tabular-faithfulness"])


def _require_tabular_model() -> None:
    if not models_loaded().get("tabular"):
        raise HTTPException(
            status_code=503,
            detail="Tabular model not loaded. Run scripts/train_tabular_model.py first.",
        )


def _parse_csv(contents: bytes, expected_features: list[str]) -> np.ndarray:
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")
    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file is empty.")
    missing = [f for f in expected_features if f not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"CSV is missing {len(missing)} required feature column(s): "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}."
            ),
        )
    try:
        x = df[expected_features].iloc[0].to_numpy(dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not convert CSV values to float: {exc}")
    if np.any(np.isnan(x)):
        raise HTTPException(status_code=400, detail="CSV row contains NaN values.")
    return x


@router.post("/faithfulness")
async def faithfulness(
    file: Optional[UploadFile] = File(None),
    sync: bool = Query(default=False, description="Run synchronously (no Celery required)"),
) -> Union[FaithfulnessResponse, TaskSubmitResponse]:
    _require_tabular_model()
    feature_names = get_feature_names()

    if file is not None:
        if file.filename and not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV files are supported.")
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        x_raw = _parse_csv(contents, feature_names)
    else:
        data = load_breast_cancer()
        x_raw = data.data[0].astype(np.float32)

    if sync:
        from app.services.faithfulness_service import compute_faithfulness
        from app.services.tabular_service import _compute_lime, _compute_shap

        adapter = get_tabular_adapter()
        probs = adapter.predict_proba(x_raw.reshape(1, -1))[0]
        pred_class = int(probs.argmax())
        shap_vals = _compute_shap(x_raw, adapter, pred_class)
        lime_vals = _compute_lime(x_raw, adapter, pred_class)
        return compute_faithfulness(x_raw, shap_vals, lime_vals, adapter, pred_class)

    from app.tasks.faithfulness_task import run_faithfulness_analysis
    task = run_faithfulness_analysis.delay(x_raw.tolist())
    return TaskSubmitResponse(task_id=task.id)
