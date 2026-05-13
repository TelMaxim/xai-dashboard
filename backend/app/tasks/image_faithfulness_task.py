import base64

from app.worker import celery_app


@celery_app.task(bind=True, name="app.tasks.image_faithfulness_task.run_image_faithfulness")
def run_image_faithfulness(
    self,
    image_b64: str,
    method: str = "gradcam",
    layer: str = "layer4",
    baseline: str = "zero",
    n_steps: int = 50,
) -> dict:
    from app.services.image_faithfulness import compute_faithfulness

    self.update_state(state="PROGRESS", meta={"stage": "Построение тепловой карты атрибуций"})
    contents = base64.b64decode(image_b64)

    self.update_state(state="PROGRESS", meta={"stage": f"Включение/исключение пикселей (baseline: {baseline})"})
    result = compute_faithfulness(contents, method=method, layer=layer, baseline=baseline, n_steps=n_steps)

    self.update_state(state="PROGRESS", meta={"stage": "Вычисление AUC"})
    return result.model_dump()
