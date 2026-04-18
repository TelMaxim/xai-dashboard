import os

from celery import Celery
from celery.signals import worker_process_init

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "xai_dashboard",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=[
        "app.tasks.tabular_task",
        "app.tasks.image_task",
        "app.tasks.faithfulness_task",
        "app.tasks.stability_task",
        "app.tasks.sanity_task",
        "app.tasks.global_shap_task",
        "app.tasks.image_faithfulness_task",
        "app.tasks.image_sanity_task",
    ],
)

celery_app.conf.update(
    task_track_started=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    worker_pool_restarts=True,
)


@worker_process_init.connect
def on_worker_process_init(sender, **kwargs):
    from app.services.model_loader import load_all_models
    load_all_models()
