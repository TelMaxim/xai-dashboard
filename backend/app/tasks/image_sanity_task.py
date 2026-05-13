import base64

from app.worker import celery_app

_STAGE_LABELS = [
    "Построение исходной тепловой карты...",
    "Рандомизация fc (1/5)...",
    "Рандомизация fc+layer4 (2/5)...",
    "Рандомизация fc+layer4+layer3 (3/5)...",
    "Рандомизация fc+layer4+3+2 (4/5)...",
    "Рандомизация всех слоёв (5/5)...",
]


@celery_app.task(bind=True, name="app.tasks.image_sanity_task.run_image_sanity")
def run_image_sanity(
    self,
    image_b64: str,
    method: str = "gradcam",
    target_layer: str = "layer4",
) -> dict:
    from app.services.image_sanity import run_image_sanity_cascade

    self.update_state(state="PROGRESS", meta={"stage": "Загрузка копии ResNet18..."})

    contents = base64.b64decode(image_b64)

    def on_stage(stage_idx: int) -> None:
        self.update_state(state="PROGRESS", meta={"stage": _STAGE_LABELS[stage_idx]})

    result = run_image_sanity_cascade(
        contents, method=method, target_layer=target_layer, on_stage=on_stage
    )
    return result.model_dump()
