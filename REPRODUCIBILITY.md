# Руководство по воспроизводимости

Данный документ содержит точные шаги для воспроизведения всех экспериментов и
результатов, представленных в диссертации, начиная с чистой машины.

---

## 1. Окружение

### Системные требования

| Требование | Минимум | Протестировано на |
|------------|---------|-------------------|
| ОС | Linux, macOS или Windows 10+ | Windows 11 Pro 10.0.26100 |
| Python | 3.11 | 3.11.9 |
| Node.js | 18 | 18 LTS |
| ОЗУ | 4 ГБ | 16 ГБ |
| Диск | 5 ГБ | — |
| GPU | не требуется | только CPU |

### Python-зависимости (зафиксированные версии)

Все зависимости зафиксированы в [`backend/requirements.txt`](backend/requirements.txt):

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.1
python-multipart==0.0.9
scikit-learn==1.4.2
torch==2.3.0
torchvision==0.18.0
shap==0.45.1
lime==0.2.0.1
grad-cam==1.5.4
numpy==1.26.4
pandas==2.2.2
pillow==10.3.0
scipy==1.13.0
scikit-image==0.24.0
celery==5.3.6
redis==5.0.1
matplotlib==3.9.0
```

Установка в отдельное виртуальное окружение:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Датасет

Датасет Breast Cancer загружается напрямую из scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
# 569 сэмплов, 30 признаков, 2 класса (0=malignant, 1=benign)
```

Внешняя загрузка данных не требуется.

Для имиджевого бенчмарка используются 6 тестовых изображений из
`backend/sample_data/images/`: `bicycle.jpg`, `car.jpg`, `cat.jpg`,
`flyyy.jpg`, `labrador_main_m.png`, `wallclock.jpg`.

---

## 3. Обучение модели

Обучение MLP и генерация всех артефактов с фиксированным seed:

```bash
cd backend
python scripts/train_tabular_model.py
```

**Параметры воспроизводимости (зашиты в скрипт):**

| Параметр | Значение |
|----------|----------|
| Seed | 42 |
| Train / test split | 80 / 20, стратифицированный |
| Архитектура | 30->64->32->2, ReLU активации |
| Оптимизатор | Adam, lr=0.001 |
| Loss | CrossEntropyLoss |
| Эпох | 100 |
| Batch size | 32 |

**Ожидаемый вывод:**

```
Epoch  20/100  loss=3.2841
Epoch  40/100  loss=1.1203
Epoch  60/100  loss=0.5872
Epoch  80/100  loss=0.3614
Epoch 100/100  loss=0.2490
Test accuracy: 0.9912
Artifacts saved to .../backend/artifacts
```

Точное значение test accuracy может отличаться на ±0.5% на разном железе из-за
особенностей floating-point в PyTorch на CPU.

**Сгенерированные артефакты:**

```
backend/artifacts/
+-- tabular_model.pt     # PyTorch state dict
+-- scaler.pkl           # Обученный StandardScaler
+-- feature_names.pkl    # Упорядоченный список 30 признаков
```

---

## 4. Запуск тестового набора

Проверка корректности чистой логики метрик (виртуальное окружение не обязательно —
нужны только `numpy` и `scipy`):

```bash
cd backend
pip install pytest numpy scipy   # если ещё не установлено глобально
pytest tests/test_metrics.py -v
```

Ожидается: **37 passed** менее чем за 1 с.

Для запуска CSV и agreement тестов (требуется `fastapi`, `pydantic`, `scikit-learn`):

```bash
source .venv/bin/activate
pytest -v
```

Ожидается: **52 passed** (15 в `test_logic.py` + 37 в `test_metrics.py`).

---

## 5. Запуск полного приложения

### Вариант А — Docker (рекомендуется)

```bash
docker compose up --build
```

Дождитесь, пока все сервисы сообщат о готовности, затем откройте http://localhost:3000.

### Вариант Б — Локальные процессы

**Терминал 1 — Redis:**

```bash
# Linux / macOS
redis-server

# Windows (требуется WSL или Redis for Windows)
redis-server.exe
```

**Терминал 2 — Backend API:**

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Терминал 3 — Celery worker:**

```bash
cd backend
source .venv/bin/activate
celery -A app.worker worker --loglevel=info --pool=solo
```

**Терминал 4 — Фронтенд:**

```bash
cd frontend
npm install
npm run dev
```

Открыть http://localhost:5173.

---

## 6. Воспроизведение табличного бенчмарка

### Стандартный прогон (agreement + stability + faithfulness, 20 сэмплов)

```bash
cd backend
source .venv/bin/activate
python scripts/benchmark.py \
    --n-samples 20 \
    --seed 42 \
    --shap-samples 50 \
    --lime-samples 200 \
    --out results/standard
```

Время выполнения: около 10–20 минут на современном CPU.

### Минимальный прогон (только agreement, 5 сэмплов — быстрая проверка)

```bash
python scripts/benchmark.py \
    --n-samples 5 \
    --seed 42 \
    --no-stability \
    --no-faithfulness \
    --out results/minimal
```

Время выполнения: около 2–5 минут.

### Полный прогон (включая sanity checks)

```bash
python scripts/benchmark.py \
    --n-samples 20 \
    --seed 42 \
    --sanity \
    --out results/full
```

Время выполнения: около 30–60 минут (sanity переобучает модель на каждый сэмпл).

### Структура вывода

```
results/standard/
+-- benchmark_config.json    # Точная конфигурация для воспроизведения
+-- per_sample.csv           # Одна строка на сэмпл со всеми метриками
+-- summary.csv              # Mean / std / min / max для каждой метрики
+-- report.json              # Полный структурированный отчёт
```

---

## 7. Воспроизведение имиджевого бенчмарка

### Полный прогон (6 изображений × 3 метода × 3 базовые стратегии + sanity)

```bash
cd backend
source .venv/bin/activate
python scripts/benchmark.py \
    --images \
    --seed 42 \
    --yes \
    --out results/images_run
```

Время выполнения: около 90 секунд на CPU (все 6 изображений).

### Частичный прогон (только faithfulness)

```bash
python scripts/benchmark.py \
    --images \
    --no-sanity-images \
    --yes \
    --seed 42 \
    --out results/img_faith_only
```

### Частичный прогон (только sanity)

```bash
python scripts/benchmark.py \
    --images \
    --no-faithfulness-images \
    --yes \
    --seed 42 \
    --out results/img_sanity_only
```

### Структура вывода

```
results/images_run/
+-- benchmark_config.json
+-- per_image_faithfulness.csv     # image, method, baseline, insertion_auc, deletion_auc
+-- per_image_sanity.csv           # image, method, stage_idx, stage_label, ssim, pearson, spearman
+-- per_image_sanity_wide.csv      # Финальные метрики + runtime_ms
+-- per_image_timing.csv           # Замеры времени
+-- summary_faithfulness.csv       # Mean +/- std по методу и baseline
+-- summary_sanity.csv             # Mean +/- std SSIM по методу
+-- plots/
|   +-- faithfulness_by_method.png
|   +-- sanity_cascade_mean.png
|   +-- sanity_final_distribution.png
+-- statistical_report.md          # Wilcoxon тесты + Holm-Bonferroni поправка
```

### Проверка воспроизводимости (diff)

Два запуска с одинаковым `--seed` должны давать идентичные CSV:

```bash
python scripts/benchmark.py --images --yes --seed 42 --out results/run_a
python scripts/benchmark.py --images --yes --seed 42 --out results/run_b

diff results/run_a/per_image_faithfulness.csv results/run_b/per_image_faithfulness.csv
diff results/run_a/per_image_sanity.csv       results/run_b/per_image_sanity.csv
# Оба diff должны вернуть пустой вывод (идентично)
```

### Запуск только статистических тестов (на готовых CSV)

```bash
python scripts/statistical_tests.py --results-dir results/images_run
# Записывает results/images_run/statistical_report.md
```

---

## 8. Воспроизведение одного объяснения (табличный)

Endpoint `/api/tabular/analyze?sync=true` можно вызвать напрямую без браузера:

```bash
# Анализ встроенного сэмпла по умолчанию
curl -X POST http://localhost:8000/api/tabular/analyze?sync=true

# Анализ кастомного CSV-файла
curl -X POST http://localhost:8000/api/tabular/analyze?sync=true \
     -F "file=@backend/sample_data/sample_breast_cancer.csv"
```

Файл `sample_breast_cancer.csv` содержит две репрезентативные строки
(одна malignant, одна benign).

---

## 9. Воспроизведение Global SHAP

```bash
curl -X POST "http://localhost:8000/api/tabular/global-shap?sync=true&pred_class=0&n_samples=100"
```

Использует `shap.GradientExplainer` на 100 фоновых сэмплах. Результат детерминирован
(фиксированный seed в сервисном слое).

---

## 10. Воспроизведение имиджевого объяснения (через API)

```bash
# Grad-CAM, слой layer4
curl -X POST "http://localhost:8000/api/image/analyze?sync=true&method=gradcam&layer=layer4" \
     -F "file=@backend/sample_data/images/cat.jpg"

# Faithfulness для изображения (gaussian_blur baseline)
curl -X POST "http://localhost:8000/api/image/faithfulness?sync=true&method=gradcam&baseline=gaussian_blur" \
     -F "file=@backend/sample_data/images/cat.jpg"

# Sanity check для изображения
curl -X POST "http://localhost:8000/api/image/sanity?sync=true&method=gradcam&target_layer=layer4" \
     -F "file=@backend/sample_data/images/cat.jpg"
```

---

## 11. Известные источники недетерминизма

| Источник | Эффект | Меры |
|----------|--------|------|
| PyTorch CPU floating-point | ±0.5% в test accuracy | Принять; использовать `torch.manual_seed(42)` |
| SHAP KernelExplainer | Небольшая дисперсия между запусками | Фиксированный `np.random.seed` в stability/sanity |
| LIME | Дисперсия из-за сэмплирования | Фиксированный `random_state=42` |
| Sanity data-randomization | Вариация перемешивания меток | Фиксированный `np.random.seed(42)` в сервисе |
| Benchmark sampling | Выбор сэмплов | Управляется флагом `--seed` |
| Image sanity cascade | Порядок рандомизации | `torch.manual_seed(42 + stage_idx)` на каждой стадии |
| Image faithfulness | Нет случайности | Полностью детерминировано (чистая математика) |

Все числа для таблиц диссертации получены с `--seed 42` и моделью,
обученной с `SEED=42` (по умолчанию в `train_tabular_model.py`).

---

## 12. Проверка целостности артефактов

После обучения проверьте, что артефакты загружаются и дают ожидаемое предсказание:

```bash
cd backend
source .venv/bin/activate
python - <<'EOF'
from app.services.model_loader import _load_tabular_model, _cache
from sklearn.datasets import load_breast_cancer
import numpy as np

_load_tabular_model()
adapter = _cache["tabular_adapter"]
x = load_breast_cancer().data[0].astype(np.float32)
probs = adapter.predict_proba(x.reshape(1, -1))[0]
pred = probs.argmax()
print(f"Sample 0 -- prediction: {'benign' if pred == 1 else 'malignant'}")
print(f"Probabilities: malignant={probs[0]:.4f}  benign={probs[1]:.4f}")
EOF
```

Ожидаемый вывод (точные вероятности могут незначительно отличаться на разном железе):

```
Sample 0 -- prediction: malignant
Probabilities: malignant=0.97xx  benign=0.02xx
```

---

## 13. Контроль версий

Весь исходный код, зафиксированные зависимости и скрипты обучения хранятся в
репозитории. Директория `artifacts/` исключена из версионного контроля
(генерируется скриптом `train_tabular_model.py`).

Для полного воспроизведения на чистом клоне:

```bash
git clone <repo-url>
cd xai-dashboard/backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_tabular_model.py
cd ..
docker compose up --build
```
