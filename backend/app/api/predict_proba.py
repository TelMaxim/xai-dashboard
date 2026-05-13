from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/tabular", tags=["predict-proba"])

_CLASS_NAMES = ["malignant", "benign"]


class PredictProbaRequest(BaseModel):
    features: dict[str, float]


class PredictProbaResponse(BaseModel):
    prediction: int
    predicted_class: str
    probabilities: dict[str, float]


@router.post("/predict-proba", response_model=PredictProbaResponse)
def predict_proba(body: PredictProbaRequest) -> PredictProbaResponse:
    import numpy as np

    from app.services.model_loader import get_tabular_adapter

    adapter = get_tabular_adapter()
    feature_names = adapter.get_feature_names()

    missing = [f for f in feature_names if f not in body.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Отсутствуют признаки: {missing}")

    x_raw = np.array([body.features[f] for f in feature_names], dtype=np.float32)
    probs = adapter.predict_proba(x_raw.reshape(1, -1))[0]
    pred_class = int(probs.argmax())

    return PredictProbaResponse(
        prediction=pred_class,
        predicted_class=_CLASS_NAMES[pred_class],
        probabilities={_CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(_CLASS_NAMES))},
    )
