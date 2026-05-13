import base64
import copy
import logging
from io import BytesIO

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.guided_backprop import GuidedBackpropReLUModel
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from torchvision import transforms

from app.schemas.image import ImageSanityResult
from app.services.model_loader import get_image_model

logger = logging.getLogger(__name__)

IMAGE_SANITY_SEED = 42

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_CAM_CLASSES = {"gradcam": GradCAM, "gradcam_pp": GradCAMPlusPlus}

STAGE_NAMES = [
    "Оригинал",
    "fc рандомизирован",
    "fc+layer4 рандомизированы",
    "fc+layer4+layer3 рандомизированы",
    "fc+layer4+3+2 рандомизированы",
    "Все слои рандомизированы",
]

# Новые слои для реинициализации на каждом шаге каскада (от выхода к входу)
_INCREMENTAL_LAYERS = [
    [],                              # Шаг 0: без изменений
    ["fc"],                          # Шаг 1
    ["layer4"],                      # Шаг 2
    ["layer3"],                      # Шаг 3
    ["layer2"],                      # Шаг 4
    ["layer1", "conv1", "bn1"],      # Шаг 5
]


def _reinit_module(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.normal_(m.weight)
            nn.init.zeros_(m.bias)
            if hasattr(m, "running_mean"):
                m.running_mean.zero_()
            if hasattr(m, "running_var"):
                m.running_var.fill_(1.0)
            if hasattr(m, "num_batches_tracked"):
                m.num_batches_tracked.zero_()


def _compute_heatmap(
    model: nn.Module,
    img_np: np.ndarray,
    input_tensor: torch.Tensor,
    method: str,
    layer: str,
    pred_class: int,
) -> np.ndarray:
    if method == "guided_bp":
        gbp = GuidedBackpropReLUModel(model, torch.device("cpu"))
        guided_grads = gbp(input_tensor, target_category=pred_class)
        abs_grads = np.abs(guided_grads)
        heatmap = abs_grads.max(axis=2)
        if heatmap.max() > 1e-8:
            heatmap = heatmap / heatmap.max()
    else:
        layer_map = {
            "layer1": model.layer1,
            "layer2": model.layer2,
            "layer3": model.layer3,
            "layer4": model.layer4,
        }
        target_layers = [layer_map[layer][-1]]
        targets = [ClassifierOutputTarget(pred_class)]
        cam_cls = _CAM_CLASSES[method]
        with cam_cls(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        heatmap = grayscale_cam[0]
    return heatmap.astype(np.float32)


def _heatmap_to_base64(img_np: np.ndarray, heatmap: np.ndarray) -> str:
    overlay = show_cam_on_image(img_np, heatmap, use_rgb=True)
    img = Image.fromarray(overlay.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _ssim(h0: np.ndarray, hs: np.ndarray) -> float:
    return float(structural_similarity(h0, hs, data_range=1.0))


def _pearson(h0: np.ndarray, hs: np.ndarray) -> float:
    a = h0.flatten().astype(np.float64)
    b = hs.flatten().astype(np.float64)
    if b.std() < 1e-8:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if np.isnan(r) else r


def _spearman(h0: np.ndarray, hs: np.ndarray) -> float:
    a = h0.flatten().astype(np.float64)
    b = hs.flatten().astype(np.float64)
    if b.std() < 1e-8:
        return 0.0
    res = spearmanr(a, b)
    val = float(res.statistic if hasattr(res, "statistic") else res.correlation)
    return 0.0 if np.isnan(val) else val


def run_image_sanity_cascade(
    image_bytes: bytes,
    method: str = "gradcam",
    target_layer: str = "layer4",
    on_stage=None,
) -> ImageSanityResult:
    img_pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_resized = img_pil.resize((224, 224), Image.Resampling.BILINEAR)
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    input_tensor: torch.Tensor = _TRANSFORM(img_resized).unsqueeze(0)

    # Независимая копия — не затрагивает общую кэшированную модель
    model = copy.deepcopy(get_image_model())
    model.eval()

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_class = int(probs.argmax(dim=1).item())

    ssim_vals: list[float] = []
    pearson_vals: list[float] = []
    spearman_vals: list[float] = []
    heatmaps_b64: list[str] = []
    H_0: np.ndarray | None = None

    for stage_idx in range(6):
        if on_stage:
            on_stage(stage_idx)

        if stage_idx > 0:
            torch.manual_seed(IMAGE_SANITY_SEED + stage_idx)
            for layer_name in _INCREMENTAL_LAYERS[stage_idx]:
                _reinit_module(getattr(model, layer_name))

        heatmap = _compute_heatmap(model, img_np, input_tensor, method, target_layer, pred_class)

        if stage_idx == 0:
            H_0 = heatmap.copy()
            ssim_vals.append(1.0)
            pearson_vals.append(1.0)
            spearman_vals.append(1.0)
        else:
            ssim_vals.append(_ssim(H_0, heatmap))
            pearson_vals.append(_pearson(H_0, heatmap))
            spearman_vals.append(_spearman(H_0, heatmap))

        heatmaps_b64.append(_heatmap_to_base64(img_np, heatmap))

    logger.info(
        "Sanity изображения: method=%s layer=%s ssim=%s",
        method, target_layer, [round(v, 3) for v in ssim_vals],
    )

    return ImageSanityResult(
        method=method,
        target_layer=target_layer,
        stages=STAGE_NAMES,
        ssim=[round(v, 4) for v in ssim_vals],
        pearson=[round(v, 4) for v in pearson_vals],
        spearman=[round(v, 4) for v in spearman_vals],
        heatmaps_base64=heatmaps_b64,
        seed=IMAGE_SANITY_SEED,
    )
