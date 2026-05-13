import logging

from celery.result import AsyncResult
from fastapi import APIRouter

from app.schemas.tasks import TaskStatusResponse
from app.worker import celery_app

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskStatusResponse)
def get_task_status(task_id: str) -> TaskStatusResponse:
    result: AsyncResult = AsyncResult(task_id, app=celery_app)
    status = result.state  # PENDING | STARTED | PROGRESS | SUCCESS | FAILURE — состояние задачи

    stage: str | None = None
    task_result: dict | None = None
    error: str | None = None

    if status == "PROGRESS":
        info = result.info
        stage = info.get("stage") if isinstance(info, dict) else None
    elif status == "SUCCESS":
        task_result = result.result
    elif status == "FAILURE":
        error = str(result.result) if result.result is not None else "Задача завершилась с ошибкой"

    return TaskStatusResponse(
        task_id=task_id,
        status=status,
        stage=stage,
        result=task_result,
        error=error,
    )
