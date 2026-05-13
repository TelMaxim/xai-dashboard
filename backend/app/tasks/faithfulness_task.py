import numpy as np

from app.worker import celery_app


@celery_app.task(bind=True, name="app.tasks.faithfulness_task.run_faithfulness_analysis")
def run_faithfulness_analysis(self, x_raw_list: list) -> dict:
    from app.services.faithfulness_service import compute_faithfulness
    from app.services.model_loader import get_tabular_adapter
    from app.services.tabular_service import _compute_lime, _compute_shap

    x_raw = np.array(x_raw_list, dtype=np.float32)
    adapter = get_tabular_adapter()

    self.update_state(state="PROGRESS", meta={"stage": "Выполнение предсказания"})
    probs = adapter.predict_proba(x_raw.reshape(1, -1))[0]
    pred_class = int(probs.argmax())

    self.update_state(state="PROGRESS", meta={"stage": "Вычисление значений SHAP"})
    shap_vals = _compute_shap(x_raw, adapter, pred_class)

    self.update_state(state="PROGRESS", meta={"stage": "Вычисление значений LIME"})
    lime_vals = _compute_lime(x_raw, adapter, pred_class)

    def on_stage(name: str) -> None:
        self.update_state(state="PROGRESS", meta={"stage": name})

    result = compute_faithfulness(x_raw, shap_vals, lime_vals, adapter, pred_class, on_stage)
    return result.model_dump()
