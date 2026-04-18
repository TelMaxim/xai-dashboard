from pydantic import BaseModel


class TaskSubmitResponse(BaseModel):
    task_id: str
    status: str = "PENDING"


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    stage: str | None = None
    result: dict | None = None
    error: str | None = None
