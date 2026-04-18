import numpy as np

from app.worker import celery_app


@celery_app.task(bind=True, name="app.tasks.tabular_task.run_tabular_analysis")
def run_tabular_analysis(self, x_raw_list: list) -> dict:
    from app.services.model_loader import get_tabular_adapter
    from app.services.tabular_service import analyze

    x_raw = np.array(x_raw_list, dtype=np.float32)
    adapter = get_tabular_adapter()

    def on_stage(name: str) -> None:
        self.update_state(state="PROGRESS", meta={"stage": name})

    result = analyze(x_raw, adapter, on_stage=on_stage)
    return result.model_dump()
