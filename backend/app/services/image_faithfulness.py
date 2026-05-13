import logging

import numpy as np
import torch

from app.schemas.image import ImageFaithfulnessResponse, InsertionDeletionPoint
from app.services.image_service import get_heatmap_and_image
from app.services.model_loader import get_image_model

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

_VALID_BASELINES = {"zero", "mean", "gaussian_blur"}


def _np_to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """(H,W,3) float32 [0,1] -> (1,3,H,W) нормализованный тензор."""
    img = (img_np - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)


def _make_baseline(img_np: np.ndarray, baseline: str) -> np.ndarray:
    if baseline == "zero":
        return np.zeros_like(img_np)
    if baseline == "mean":
        return np.full_like(img_np, _IMAGENET_MEAN)
    if baseline == "gaussian_blur":
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(img_np, sigma=[30, 30, 0]).astype(np.float32)
    raise ValueError(f"Неизвестный baseline '{baseline}'. Допустимые значения: {sorted(_VALID_BASELINES)}")


def _get_prob(model, img_np: np.ndarray, class_idx: int) -> float:
    tensor = _np_to_tensor(img_np)
    with torch.no_grad():
        logits = model(tensor)
        prob = torch.softmax(logits, dim=1)[0, class_idx].item()
    return float(prob)


def compute_image_insertion_deletion(
    model,
    img_np: np.ndarray,
    heatmap: np.ndarray,
    baseline_np: np.ndarray,
    class_idx: int,
    n_steps: int,
) -> tuple[list[float], list[float], list[float]]:
    """Возвращает (fractions, insertion_probs, deletion_probs)."""
    h, w = heatmap.shape
    n_pixels = h * w
    pixel_order = heatmap.flatten().argsort()[::-1].copy()  # наиболее важные пиксели первыми

    step_sizes = np.linspace(0, n_pixels, n_steps + 1, dtype=int)

    fractions: list[float] = []
    ins_probs: list[float] = []
    del_probs: list[float] = []

    img_flat = img_np.reshape(-1, 3)
    base_flat = baseline_np.reshape(-1, 3)

    ins_canvas = base_flat.copy()
    del_canvas = img_flat.copy()

    for k in step_sizes:
        if k > 0:
            idx = pixel_order[:k]
            ins_canvas[idx] = img_flat[idx]
            del_canvas[idx] = base_flat[idx]

        frac = k / n_pixels
        fractions.append(float(frac))
        ins_probs.append(_get_prob(model, ins_canvas.reshape(h, w, 3), class_idx))
        del_probs.append(_get_prob(model, del_canvas.reshape(h, w, 3), class_idx))

    return fractions, ins_probs, del_probs


def compute_faithfulness(
    image_bytes: bytes,
    method: str = "gradcam",
    layer: str = "layer4",
    baseline: str = "zero",
    n_steps: int = 50,
) -> ImageFaithfulnessResponse:
    if baseline not in _VALID_BASELINES:
        raise ValueError(f"Неизвестный baseline '{baseline}'. Допустимые значения: {sorted(_VALID_BASELINES)}")

    img_np, heatmap, pred_class, _conf, class_name = get_heatmap_and_image(
        image_bytes, method=method, layer=layer
    )
    baseline_np = _make_baseline(img_np, baseline)
    model = get_image_model()

    fractions, ins_probs, del_probs = compute_image_insertion_deletion(
        model, img_np, heatmap, baseline_np, pred_class, n_steps
    )

    fracs_arr = np.array(fractions, dtype=np.float64)
    ins_arr = np.array(ins_probs, dtype=np.float64)
    del_arr = np.array(del_probs, dtype=np.float64)

    insertion_auc = float(_trapz(ins_arr, fracs_arr))
    deletion_auc = float(_trapz(del_arr, fracs_arr))

    logger.info(
        "Faithfulness изображения: method=%s layer=%s baseline=%s ins_auc=%.4f del_auc=%.4f",
        method, layer, baseline, insertion_auc, deletion_auc,
    )

    return ImageFaithfulnessResponse(
        insertion_curve=[InsertionDeletionPoint(fraction=f, probability=p) for f, p in zip(fractions, ins_probs)],
        deletion_curve=[InsertionDeletionPoint(fraction=f, probability=p) for f, p in zip(fractions, del_probs)],
        insertion_auc=round(insertion_auc, 4),
        deletion_auc=round(deletion_auc, 4),
        baseline=baseline,
        method=method,
        predicted_class=class_name,
        class_index=pred_class,
    )
