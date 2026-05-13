import base64

from app.worker import celery_app


@celery_app.task(bind=True, name="app.tasks.image_task.run_image_analysis")
def run_image_analysis(self, image_b64: str, method: str = "gradcam", layer: str = "layer4") -> dict:
    from app.services.image_service import analyze

    self.update_state(state="PROGRESS", meta={"stage": "Предобработка изображения"})
    contents = base64.b64decode(image_b64)

    self.update_state(state="PROGRESS", meta={"stage": f"ResNet18 + {method.upper()} ({layer})"})
    result = analyze(contents, method=method, layer=layer)

    self.update_state(state="PROGRESS", meta={"stage": "Кодирование результата"})
    return result.model_dump()
