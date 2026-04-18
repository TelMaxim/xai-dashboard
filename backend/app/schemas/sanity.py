from pydantic import BaseModel


class CascadeStep(BaseModel):
    label: str
    cosine_similarity: float
    spearman_correlation: float
    top5_overlap: float


class MethodSanity(BaseModel):
    # Progressive layer-randomization: each entry has one more layer scrambled
    parameter_randomization: list[CascadeStep]
    # Explanations from a model trained on randomly permuted labels
    data_randomization: CascadeStep


class SanityResponse(BaseModel):
    prediction: int
    predicted_class: str
    shap: MethodSanity
    lime: MethodSanity
