from pydantic import BaseModel


class GlobalSHAPResponse(BaseModel):
    feature_names: list[str]
    shap_matrix: list[list[float]]      # (n_samples, n_features)
    feature_matrix: list[list[float]]   # raw feature values for beeswarm coloring
    expected_value: float               # E[f(x)] for pred_class over background
    n_samples: int
    predicted_class: str
    prediction: int
