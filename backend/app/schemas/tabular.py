from pydantic import BaseModel


class FeatureImportance(BaseModel):
    feature: str
    importance: float


class FeatureDetail(BaseModel):
    feature: str
    value: float    # raw (unscaled) value for the analyzed sample
    p5: float       # 5th percentile of this feature in background data
    p95: float      # 95th percentile — defines What-If slider range


class AgreementMetrics(BaseModel):
    spearman_correlation: float
    top_k_overlap: float
    k: int


class TabularAnalysisResponse(BaseModel):
    prediction: int
    predicted_class: str
    probabilities: dict[str, float]
    shap_features: list[FeatureImportance]
    lime_features: list[FeatureImportance]
    agreement: AgreementMetrics
    verdict: str
    expected_value: float           # E[P(pred_class)] over background — used for SHAP waterfall
    feature_details: list[FeatureDetail]  # per-feature value + slider range
