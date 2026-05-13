import io
import logging
from typing import Optional, Union

import numpy as np
import pandas as pd

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from sklearn.datasets import load_breast_cancer

from app.schemas.tabular import TabularAnalysisResponse
from app.schemas.tasks import TaskSubmitResponse
from app.services import tabular_service
from app.services.model_loader import get_feature_names, get_tabular_adapter, models_loaded

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tabular", tags=["tabular"])


def _require_tabular_model() -> None:
    if not models_loaded().get("tabular"):
        raise HTTPException(
            status_code=503,
            detail="Табличная модель не загружена. Запустите scripts/train_tabular_model.py.",
        )


def _parse_csv(contents: bytes, expected_features: list[str]) -> np.ndarray:
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось распарсить CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV-файл пустой.")

    missing = [f for f in expected_features if f not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"В CSV отсутствует {len(missing)} обязательных столбцов: "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}. "
                f"Ожидаемые столбцы: {expected_features}."
            ),
        )

    try:
        x = df[expected_features].iloc[0].to_numpy(dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось привести значения CSV к float: {exc}")

    if np.any(np.isnan(x)):
        raise HTTPException(status_code=400, detail="Строка CSV содержит NaN-значения.")

    return x


@router.post("/analyze")
async def analyze_tabular(
    file: Optional[UploadFile] = File(None),
    sync: bool = Query(default=False, description="Синхронный режим (без Celery)"),
) -> Union[TabularAnalysisResponse, TaskSubmitResponse]:
    _require_tabular_model()

    feature_names = get_feature_names()

    if file is not None:
        if file.filename and not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Поддерживаются только CSV-файлы.")
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Загруженный файл пустой.")
        x_raw = _parse_csv(contents, feature_names)
        logger.info("Анализ загруженного CSV-образца.")
    else:
        data = load_breast_cancer()
        x_raw = data.data[0].astype(np.float32)
        logger.info("Анализ встроенного образца breast_cancer (индекс 0).")

    if sync:
        adapter = get_tabular_adapter()
        return tabular_service.analyze(x_raw, adapter)

    from app.tasks.tabular_task import run_tabular_analysis
    task = run_tabular_analysis.delay(x_raw.tolist())
    return TaskSubmitResponse(task_id=task.id)
