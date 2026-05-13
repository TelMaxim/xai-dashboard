import base64
import logging
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.guided_backprop import GuidedBackpropReLUModel
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms
from torchvision.models import ResNet18_Weights

from app.schemas.image import ImageAnalysisResponse
from app.services.model_loader import get_image_model

logger = logging.getLogger(__name__)

_CATEGORIES: list[str] = ResNet18_Weights.DEFAULT.meta["categories"]

_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

_CAM_CLASSES = {"gradcam": GradCAM, "gradcam_pp": GradCAMPlusPlus}
_VALID_METHODS = {"gradcam", "gradcam_pp", "guided_bp"}
_VALID_LAYERS = {"layer1", "layer2", "layer3", "layer4"}


def _to_base64(img_array: np.ndarray) -> str:
    img = Image.fromarray(img_array.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _get_target_layer(model, layer: str):
    layer_map = {
        "layer1": model.layer1,
        "layer2": model.layer2,
        "layer3": model.layer3,
        "layer4": model.layer4,
    }
    return [layer_map[layer][-1]]


def get_heatmap_and_image(
    image_bytes: bytes,
    method: str = "gradcam",
    layer: str = "layer4",
) -> tuple[np.ndarray, np.ndarray, int, float, str]:
    """Возвращает (img_np, heatmap, pred_class, confidence, class_name).

    img_np  : (224, 224, 3) float32 [0, 1]
    heatmap : (224, 224)    float32 [0, 1], большее значение = большая атрибуция
    """
    if method not in _VALID_METHODS:
        raise ValueError(f"Неизвестный метод '{method}'. Допустимые значения: {sorted(_VALID_METHODS)}")
    if method != "guided_bp" and layer not in _VALID_LAYERS:
        raise ValueError(f"Неизвестный слой '{layer}'. Допустимые значения: {sorted(_VALID_LAYERS)}")

    img_pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_resized = img_pil.resize((224, 224), Image.Resampling.BILINEAR)
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    input_tensor: torch.Tensor = _TRANSFORM(img_resized).unsqueeze(0)

    model = get_image_model()

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_class = int(probs.argmax(dim=1).item())
        confidence = float(probs[0, pred_class].item())

    if method == "guided_bp":
        gbp = GuidedBackpropReLUModel(model, torch.device("cpu"))
        guided_grads = gbp(input_tensor, target_category=pred_class)  # (H, W, 3) — градиенты
        abs_grads = np.abs(guided_grads)
        heatmap = abs_grads.max(axis=2)
        if heatmap.max() > 1e-8:
            heatmap = heatmap / heatmap.max()
    else:
        target_layers = _get_target_layer(model, layer)
        targets = [ClassifierOutputTarget(pred_class)]
        cam_cls = _CAM_CLASSES[method]
        with cam_cls(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        heatmap = grayscale_cam[0]  # (224, 224) float32 [0, 1] — тепловая карта

    return img_np, heatmap, pred_class, confidence, _CATEGORIES[pred_class]


def analyze(
    image_bytes: bytes,
    method: str = "gradcam",
    layer: str = "layer4",
) -> ImageAnalysisResponse:
    img_np, heatmap, pred_class, confidence, class_name = get_heatmap_and_image(
        image_bytes, method, layer
    )
    logger.info(
        "Предсказание изображения: class=%d (%s)  confidence=%.4f  method=%s  layer=%s",
        pred_class, class_name, confidence, method, layer,
    )
    overlay: np.ndarray = show_cam_on_image(img_np, heatmap, use_rgb=True)
    original_uint8 = (img_np * 255).astype(np.uint8)

    return ImageAnalysisResponse(
        original_image=_to_base64(original_uint8),
        overlay_image=_to_base64(overlay),
        predicted_class=class_name,
        class_index=pred_class,
        confidence=round(confidence, 4),
        method=method,
        layer=layer,
    )
