from pydantic import BaseModel


class FaithfulnessCurve(BaseModel):
    baseline: str
    insertion_auc: float
    deletion_auc: float
    insertion_curve: list[float]
    deletion_curve: list[float]
    steps: list[float]


class FaithfulnessResponse(BaseModel):
    prediction: int
    predicted_class: str
    n_features: int
    shap_baselines: list[FaithfulnessCurve]
    lime_baselines: list[FaithfulnessCurve]
