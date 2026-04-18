from fastapi import APIRouter, Query

from app.schemas.global_shap import GlobalSHAPResponse
from app.schemas.tasks import TaskSubmitResponse

router = APIRouter(prefix="/api/tabular", tags=["global-shap"])


@router.post("/global-shap", response_model=GlobalSHAPResponse | TaskSubmitResponse)
def run_global_shap_endpoint(
    pred_class: int = Query(default=0, ge=0, le=1),
    n_samples: int = Query(default=100, ge=10, le=500),
    sync: bool = Query(default=False),
):
    if sync:
        from app.services.global_shap_service import compute_global_shap
        from app.services.model_loader import get_tabular_adapter

        adapter = get_tabular_adapter()
        return compute_global_shap(adapter, pred_class=pred_class, n_samples=n_samples)

    from app.tasks.global_shap_task import run_global_shap

    task = run_global_shap.delay(pred_class=pred_class, n_samples=n_samples)
    return TaskSubmitResponse(task_id=task.id)
