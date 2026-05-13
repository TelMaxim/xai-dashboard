from pydantic import BaseModel


class CascadeStep(BaseModel):
    label: str
    cosine_similarity: float
    spearman_correlation: float
    top5_overlap: float


class MethodSanity(BaseModel):
    # Каскадная рандомизация: каждая запись добавляет ещё один перемешанный слой
    parameter_randomization: list[CascadeStep]
    # Объяснения для модели, обученной на перемешанных метках
    data_randomization: CascadeStep


class SanityResponse(BaseModel):
    prediction: int
    predicted_class: str
    shap: MethodSanity
    lime: MethodSanity
