from app.worker import celery_app


@celery_app.task(bind=True, name="app.tasks.global_shap_task.run_global_shap")
def run_global_shap(self, pred_class: int = 0, n_samples: int = 100) -> dict:
    from app.services.global_shap_service import compute_global_shap
    from app.services.model_loader import get_tabular_adapter

    adapter = get_tabular_adapter()

    def on_stage(name: str) -> None:
        self.update_state(state="PROGRESS", meta={"stage": name})

    result = compute_global_shap(adapter, pred_class=pred_class, n_samples=n_samples, on_stage=on_stage)
    return result.model_dump()
