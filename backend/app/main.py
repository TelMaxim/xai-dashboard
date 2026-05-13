import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import faithfulness
from app.api import global_shap
from app.api import health
from app.api import image
from app.api import predict_proba
from app.api import sanity
from app.api import stability
from app.api import tabular
from app.api import tasks
from app.services.model_loader import load_all_models
from app.utils.logging import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Запуск сервера — загрузка моделей...")
    load_all_models()
    logger.info("Сервер готов к работе.")
    yield
    logger.info("Завершение работы сервера.")


app = FastAPI(title="XAI Dashboard API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    logger.info(
        "%s %s → %d  (%.3fs)",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Необработанная ошибка: %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Внутренняя ошибка сервера."})


app.include_router(health.router)
app.include_router(tabular.router)
app.include_router(image.router)
app.include_router(tasks.router)
app.include_router(faithfulness.router)
app.include_router(stability.router)
app.include_router(sanity.router)
app.include_router(global_shap.router)
app.include_router(predict_proba.router)
