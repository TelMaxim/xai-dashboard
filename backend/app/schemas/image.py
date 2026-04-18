from pydantic import BaseModel


class ImageAnalysisResponse(BaseModel):
    original_image: str   # base64-encoded PNG
    overlay_image: str    # base64-encoded PNG with CAM heatmap
    predicted_class: str
    class_index: int
    confidence: float
    method: str           # 'gradcam' | 'gradcam_pp' | 'guided_bp'
    layer: str            # 'layer1' | 'layer2' | 'layer3' | 'layer4'


class InsertionDeletionPoint(BaseModel):
    fraction: float
    probability: float


class ImageFaithfulnessResponse(BaseModel):
    insertion_curve: list[InsertionDeletionPoint]
    deletion_curve: list[InsertionDeletionPoint]
    insertion_auc: float
    deletion_auc: float
    baseline: str   # 'zero' | 'mean' | 'gaussian_blur'
    method: str
    predicted_class: str
    class_index: int


class ImageSanityResult(BaseModel):
    method: str
    target_layer: str
    stages: list[str]
    ssim: list[float]
    pearson: list[float]
    spearman: list[float]
    heatmaps_base64: list[str]
    seed: int
