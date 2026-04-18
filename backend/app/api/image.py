import base64
import logging
from pathlib import Path
from typing import Union

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.schemas.image import ImageAnalysisResponse, ImageFaithfulnessResponse, ImageSanityResult
from app.schemas.tasks import TaskSubmitResponse
from app.services import image_service
from app.services.model_loader import models_loaded

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/image", tags=["image"])

_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}


def _require_image_model() -> None:
    if not models_loaded().get("image"):
        raise HTTPException(
            status_code=503,
            detail="Image model not loaded. Check server startup logs.",
        )


def _validate_file(file: UploadFile) -> None:
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").split(";")[0].strip()

    valid_ext = ext in _ALLOWED_EXTENSIONS
    valid_type = content_type in _ALLOWED_CONTENT_TYPES

    if not valid_ext and not valid_type:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file format. "
                f"Got extension='{ext or '(none)'}', content_type='{content_type or '(none)'}'. "
                f"Only JPEG and PNG images are accepted."
            ),
        )


@router.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    method: str = Query(default="gradcam", description="CAM method: 'gradcam', 'gradcam_pp', or 'guided_bp'"),
    layer: str = Query(default="layer4", description="Target layer: layer1–layer4 (ignored for guided_bp)"),
    sync: bool = Query(default=False, description="Run synchronously (no Celery required)"),
) -> Union[ImageAnalysisResponse, TaskSubmitResponse]:
    _require_image_model()
    _validate_file(file)

    if method not in {"gradcam", "gradcam_pp", "guided_bp"}:
        raise HTTPException(status_code=422, detail="method must be 'gradcam', 'gradcam_pp', or 'guided_bp'")
    if method != "guided_bp" and layer not in {"layer1", "layer2", "layer3", "layer4"}:
        raise HTTPException(status_code=422, detail="layer must be one of layer1, layer2, layer3, layer4")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if sync:
        try:
            return image_service.analyze(contents, method=method, layer=layer)
        except Exception as exc:
            logger.exception("Image analysis failed.")
            raise HTTPException(status_code=400, detail=f"Could not process image: {exc}")

    from app.tasks.image_task import run_image_analysis
    image_b64 = base64.b64encode(contents).decode("ascii")
    task = run_image_analysis.delay(image_b64, method=method, layer=layer)
    return TaskSubmitResponse(task_id=task.id)


@router.post("/faithfulness")
async def image_faithfulness(
    file: UploadFile = File(...),
    method: str = Query(default="gradcam", description="CAM method: 'gradcam', 'gradcam_pp', or 'guided_bp'"),
    layer: str = Query(default="layer4", description="Target layer: layer1–layer4 (ignored for guided_bp)"),
    baseline: str = Query(default="zero", description="Baseline: 'zero', 'mean', or 'gaussian_blur'"),
    n_steps: int = Query(default=50, ge=10, le=200, description="Number of steps for insertion/deletion curves"),
    sync: bool = Query(default=False, description="Run synchronously (no Celery required)"),
) -> Union[ImageFaithfulnessResponse, TaskSubmitResponse]:
    _require_image_model()
    _validate_file(file)

    if method not in {"gradcam", "gradcam_pp", "guided_bp"}:
        raise HTTPException(status_code=422, detail="method must be 'gradcam', 'gradcam_pp', or 'guided_bp'")
    if method != "guided_bp" and layer not in {"layer1", "layer2", "layer3", "layer4"}:
        raise HTTPException(status_code=422, detail="layer must be one of layer1, layer2, layer3, layer4")
    if baseline not in {"zero", "mean", "gaussian_blur"}:
        raise HTTPException(status_code=422, detail="baseline must be 'zero', 'mean', or 'gaussian_blur'")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if sync:
        try:
            from app.services.image_faithfulness import compute_faithfulness
            return compute_faithfulness(contents, method=method, layer=layer, baseline=baseline, n_steps=n_steps)
        except Exception as exc:
            logger.exception("Image faithfulness failed.")
            raise HTTPException(status_code=400, detail=f"Could not compute faithfulness: {exc}")

    from app.tasks.image_faithfulness_task import run_image_faithfulness
    image_b64 = base64.b64encode(contents).decode("ascii")
    task = run_image_faithfulness.delay(image_b64, method=method, layer=layer, baseline=baseline, n_steps=n_steps)
    return TaskSubmitResponse(task_id=task.id)


@router.post("/sanity")
async def image_sanity(
    file: UploadFile = File(...),
    method: str = Query(default="gradcam", description="CAM method: 'gradcam', 'gradcam_pp', or 'guided_bp'"),
    target_layer: str = Query(default="layer4", description="Target layer: layer1–layer4 (ignored for guided_bp)"),
    sync: bool = Query(default=False, description="Run synchronously (no Celery required)"),
) -> Union[ImageSanityResult, TaskSubmitResponse]:
    _require_image_model()
    _validate_file(file)

    if method not in {"gradcam", "gradcam_pp", "guided_bp"}:
        raise HTTPException(status_code=422, detail="method must be 'gradcam', 'gradcam_pp', or 'guided_bp'")
    if method != "guided_bp" and target_layer not in {"layer1", "layer2", "layer3", "layer4"}:
        raise HTTPException(status_code=422, detail="target_layer must be one of layer1, layer2, layer3, layer4")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if sync:
        try:
            from app.services.image_sanity import run_image_sanity_cascade
            return run_image_sanity_cascade(contents, method=method, target_layer=target_layer)
        except Exception as exc:
            logger.exception("Image sanity check failed.")
            raise HTTPException(status_code=400, detail=f"Sanity check failed: {exc}")

    from app.tasks.image_sanity_task import run_image_sanity
    image_b64 = base64.b64encode(contents).decode("ascii")
    task = run_image_sanity.delay(image_b64, method=method, target_layer=target_layer)
    return TaskSubmitResponse(task_id=task.id)
