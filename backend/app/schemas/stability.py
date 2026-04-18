from pydantic import BaseModel


class MethodStability(BaseModel):
    lipschitz_estimate: float
    mean_cosine_similarity: float
    cv_mean: float
    cv_per_feature: list[float]


class StabilityResponse(BaseModel):
    prediction: int
    predicted_class: str
    n_features: int
    feature_names: list[str]
    n_repeats: int
    n_perturbations: int
    shap: MethodStability
    lime: MethodStability
