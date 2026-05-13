import numpy as np

from app.worker import celery_app


@celery_app.task(bind=True, name="app.tasks.sanity_task.run_sanity_checks")
def run_sanity_checks(self, x_raw_list: list) -> dict:
    from app.services.model_loader import get_tabular_adapter
    from app.services.sanity_service import compute_sanity

    x_raw = np.array(x_raw_list, dtype=np.float32)
    adapter = get_tabular_adapter()

    self.update_state(state="PROGRESS", meta={"stage": "Выполнение предсказания"})
    probs = adapter.predict_proba(x_raw.reshape(1, -1))[0]
    pred_class = int(probs.argmax())

    def on_stage(name: str) -> None:
        self.update_state(state="PROGRESS", meta={"stage": name})

    result = compute_sanity(x_raw, adapter, pred_class, on_stage=on_stage)
    return result.model_dump()
