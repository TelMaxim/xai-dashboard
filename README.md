# XAI Dashboard

Научно обоснованное веб-приложение для объяснения и оценки решений моделей машинного обучения с использованием SHAP, LIME, Grad-CAM, Grad-CAM++ и Guided Backpropagation. Разработано в качестве артефакта магистерской диссертации.

---

## Содержание

1. [Обзор](#обзор)
2. [Архитектура](#архитектура)
3. [Быстрый старт — Docker](#быстрый-старт--docker)
4. [Быстрый старт — Локальная разработка](#быстрый-старт--локальная-разработка)
5. [Структура проекта](#структура-проекта)
6. [API Reference](#api-reference)
7. [Методы XAI](#методы-xai)
8. [Метрики оценки](#метрики-оценки)
9. [Benchmark CLI](#benchmark-cli)
10. [Тестовый набор](#тестовый-набор)
11. [Технологический стек](#технологический-стек)
12. [Список литературы](#список-литературы)

---

## Обзор

Дашборд предоставляет два домена анализа:

| Домен | Модель | Методы объяснения |
|-------|--------|-------------------|
| **Табличные данные** | PyTorch MLP, обученная на Wisconsin Breast Cancer (30 признаков, 2 класса) | SHAP KernelExplainer, LIME, Global SHAP beeswarm (GradientExplainer), SHAP waterfall, What-If слайдеры |
| **Изображения** | ResNet18, предобученная на ImageNet (1 000 классов) | Grad-CAM, Grad-CAM++, Guided Backpropagation; выбор слоя и регулировка прозрачности |

Каждое объяснение оценивается по четырём научным измерениям:

| Измерение | Метод | Ссылка |
|-----------|-------|--------|
| **Faithfulness** | Insertion / Deletion AUC, 3 базовые стратегии | Petsiuk et al. (2018) |
| **Stability** | CV, оценка Липшица, косинусное сходство | Alvarez-Melis & Jaakkola (2018) |
| **Sanity** | Каскадная рандомизация параметров | Adebayo et al. (2018) |
| **Agreement** | Спирман ρ, Top-k перекрытие (SHAP vs LIME) | — |

---

## Архитектура

```
+------------------------------------------------------------------+
|  Браузер  (React + Vite + TypeScript + Tailwind + Plotly.js)     |
+------------------------------+-----------------------------------+
                               | HTTP / REST
                      +--------v--------+
                      |  nginx  :80      |  Статика + API прокси
                      +--------+--------+
                               |
                      +--------v------------------------+
                      |  FastAPI  :8000                 |  REST endpoints
                      |  +-- POST /api/tabular/*        |
                      |  +-- POST /api/image/*          |
                      |  +-- GET  /api/tasks/*          |
                      +--------+------------------------+
                               | Celery задачи
              +----------------v------------------+
              |  Celery Worker  (--pool=solo)      |
              |  +-- tabular_task                  |
              |  +-- image_task                    |
              |  +-- image_faithfulness_task        |
              |  +-- image_sanity_task              |
              |  +-- faithfulness_task              |
              |  +-- stability_task                 |
              |  +-- sanity_task                    |
              |  +-- global_shap_task               |
              +----------------+------------------+
                               | брокер + бэкенд
                      +--------v--------+
                      |  Redis  :6379    |
                      +-----------------+
```

Все долгосрочные вычисления запускаются как задачи Celery и опрашиваются через
`GET /api/tasks/{task_id}`. Каждый endpoint также поддерживает `?sync=true` для
синхронного выполнения (без Redis, для разработки).

---

## Быстрый старт — Docker

**Требования:** Docker Desktop, ~5 ГБ свободного места (образ PyTorch)

```bash
git clone <repo-url>
cd xai-dashboard

# 1 — Генерация артефактов модели (один раз)
cd backend
python scripts/train_tabular_model.py
cd ..

# 2 — Сборка и запуск всех сервисов
docker compose up --build

# Открыть http://localhost:3000
```

Запущенные сервисы:

| Сервис | Порт | Примечание |
|--------|------|------------|
| `frontend` | 3000 | nginx, проксирует `/api` на бэкенд |
| `backend` | 8000 | FastAPI + Uvicorn |
| `worker` | — | Celery, `--pool=solo` (совместим с Windows) |
| `redis` | 6379 | Брокер задач + хранилище результатов |

Артефакты монтируются из `./backend/artifacts` и используются совместно
сервисами `backend` и `worker`.

---

## Быстрый старт — Локальная разработка

**Требования:** Python 3.11, Node.js 18+, Redis на localhost:6379

### Бэкенд

```bash
cd backend

# Создать и активировать виртуальное окружение
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Генерация артефактов модели (один раз)
python scripts/train_tabular_model.py

# Запуск API сервера
uvicorn app.main:app --reload
# -> http://localhost:8000/docs  (Swagger UI)
```

### Celery worker (отдельный терминал, то же venv)

```bash
cd backend
source .venv/bin/activate
celery -A app.worker worker --loglevel=info --pool=solo
```

> `--pool=solo` обязателен на Windows. На Linux/macOS можно опустить.

### Фронтенд

```bash
cd frontend
npm install
npm run dev
# -> http://localhost:5173
```

Vite dev server проксирует запросы `/api` на `localhost:8000`
(настроено в `vite.config.ts`).

---

## Структура проекта

```
xai-dashboard/
+-- backend/
|   +-- app/
|   |   +-- main.py                     # FastAPI приложение, CORS, middleware
|   |   +-- worker.py                   # Celery + сигнал worker_process_init
|   |   +-- api/
|   |   |   +-- health.py               # GET  /health
|   |   |   +-- tabular.py              # POST /api/tabular/analyze
|   |   |   +-- image.py                # POST /api/image/analyze|faithfulness|sanity
|   |   |   +-- tasks.py                # GET  /api/tasks/{task_id}
|   |   |   +-- faithfulness.py         # POST /api/tabular/faithfulness
|   |   |   +-- stability.py            # POST /api/tabular/stability
|   |   |   +-- sanity.py               # POST /api/tabular/sanity-checks
|   |   |   +-- global_shap.py          # POST /api/tabular/global-shap
|   |   |   +-- predict_proba.py        # POST /api/tabular/predict-proba (sync)
|   |   +-- tasks/
|   |   |   +-- tabular_task.py
|   |   |   +-- image_task.py
|   |   |   +-- image_faithfulness_task.py
|   |   |   +-- image_sanity_task.py
|   |   |   +-- faithfulness_task.py
|   |   |   +-- stability_task.py
|   |   |   +-- sanity_task.py
|   |   |   +-- global_shap_task.py
|   |   +-- services/
|   |   |   +-- model_loader.py         # Кэш моделей, загружается при старте
|   |   |   +-- tabular_service.py      # SHAP + LIME + agreement
|   |   |   +-- image_service.py        # Grad-CAM / Grad-CAM++ / Guided BP
|   |   |   +-- image_faithfulness.py   # Insertion/Deletion для изображений
|   |   |   +-- image_sanity.py         # Каскадная рандомизация для изображений
|   |   |   +-- faithfulness_service.py
|   |   |   +-- stability_service.py
|   |   |   +-- sanity_service.py
|   |   |   +-- global_shap_service.py  # GradientExplainer (быстрый SHAP)
|   |   |   +-- adapters/
|   |   |       +-- base.py             # ModelAdapter ABC
|   |   |       +-- pytorch_adapter.py
|   |   +-- models/
|   |   |   +-- mlp.py                  # TabularMLP (30->64->32->2)
|   |   +-- schemas/
|   |   |   +-- tabular.py
|   |   |   +-- image.py
|   |   |   +-- faithfulness.py
|   |   |   +-- stability.py
|   |   |   +-- sanity.py
|   |   |   +-- global_shap.py
|   |   |   +-- tasks.py
|   |   +-- utils/
|   |       +-- logging.py
|   |       +-- metrics.py              # Вспомогательные функции (numpy/scipy)
|   +-- scripts/
|   |   +-- train_tabular_model.py      # Обучение MLP, сохранение artifacts/
|   |   +-- benchmark.py               # Benchmark CLI (табличные + изображения)
|   |   +-- statistical_tests.py       # Wilcoxon + Holm-Bonferroni, отчёт
|   +-- tests/
|   |   +-- test_logic.py              # CSV парсинг, verdict, agreement (15 тестов)
|   |   +-- test_metrics.py            # Чистая логика метрик (37 тестов)
|   +-- artifacts/                     # Генерируется train script (gitignored)
|   |   +-- tabular_model.pt
|   |   +-- scaler.pkl
|   |   +-- feature_names.pkl
|   +-- sample_data/
|   |   +-- sample_breast_cancer.csv
|   |   +-- images/                    # 6 тестовых изображений для benchmark
|   |       +-- bicycle.jpg
|   |       +-- car.jpg
|   |       +-- cat.jpg
|   |       +-- flyyy.jpg
|   |       +-- labrador_main_m.png
|   |       +-- wallclock.jpg
|   +-- Dockerfile
|   +-- requirements.txt
+-- frontend/
|   +-- src/
|       +-- components/
|       |   +-- TabularTab.tsx          # Основная вкладка табличного анализа
|       |   +-- ImageTab.tsx            # Вкладка анализа изображений
|       |   +-- FeatureChart.tsx        # Горизонтальная столбчатая диаграмма
|       |   +-- FaithfulnessCard.tsx    # Кривые Insertion/Deletion
|       |   +-- StabilityCard.tsx       # CV + Lipschitz + cosine
|       |   +-- SanityCard.tsx          # Каскадные результаты sanity check
|       |   +-- GlobalSHAPCard.tsx      # Beeswarm scatter plot
|       |   +-- WaterfallChart.tsx      # SHAP waterfall
|       |   +-- WhatIfCard.tsx          # What-If слайдеры
|       +-- services/
|           +-- api.ts                  # Axios клиент + TypeScript типы
+-- docker-compose.yml
+-- README.md
+-- REPRODUCIBILITY.md
```

---

## API Reference

Все endpoints возвращают JSON. Асинхронные endpoints возвращают
`{"task_id": "...", "status": "PENDING"}` — опрашивать через
`GET /api/tasks/{task_id}` до получения `"SUCCESS"` или `"FAILURE"`.
Добавьте `?sync=true` для синхронного выполнения (Celery не нужен).

### Health

| Метод | Путь | Описание |
|-------|------|----------|
| `GET` | `/health` | Статус сервиса и состояние загрузки модели |

### Табличные данные

| Метод | Путь | Тело / Параметры | Описание |
|-------|------|-----------------|----------|
| `POST` | `/api/tabular/analyze` | `file` (CSV, опционально) | SHAP + LIME + agreement + waterfall |
| `POST` | `/api/tabular/faithfulness` | `file` (CSV, опционально) | Insertion / Deletion AUC, 4 базовые стратегии |
| `POST` | `/api/tabular/stability` | `file` (CSV, опционально) | CV, оценка Липшица, косинусное сходство |
| `POST` | `/api/tabular/sanity-checks` | `file` (CSV, опционально) | Каскадная + data рандомизация |
| `POST` | `/api/tabular/global-shap` | `pred_class`, `n_samples` | Population SHAP beeswarm (GradientExplainer) |
| `POST` | `/api/tabular/predict-proba` | JSON `{"features": {...}}` | Синхронный прямой проход, вероятности классов |

### Изображения

| Метод | Путь | Тело / Параметры | Описание |
|-------|------|-----------------|----------|
| `POST` | `/api/image/analyze` | `file` (JPEG/PNG), `method`, `layer` | CAM тепловая карта + предсказание |
| `POST` | `/api/image/faithfulness` | `file`, `method`, `layer`, `baseline`, `n_steps` | Insertion/Deletion AUC для изображения |
| `POST` | `/api/image/sanity` | `file`, `method`, `target_layer` | Каскадная рандомизация параметров ResNet18 |

**Параметры запроса `/api/image/analyze`:**

| Параметр | Значения | По умолчанию | Примечание |
|----------|----------|-------------|------------|
| `method` | `gradcam` \| `gradcam_pp` \| `guided_bp` | `gradcam` | Grad-CAM++ точнее для мелких объектов |
| `layer` | `layer1` \| `layer2` \| `layer3` \| `layer4` | `layer4` | Ранние слои — текстурные признаки |
| `sync` | `true` \| `false` | `false` | Обойти Celery |

**Параметры запроса `/api/image/faithfulness`:**

| Параметр | Значения | По умолчанию |
|----------|----------|-------------|
| `method` | `gradcam` \| `gradcam_pp` \| `guided_bp` | `gradcam` |
| `layer` | `layer1` ... `layer4` | `layer4` |
| `baseline` | `zero` \| `mean` \| `gaussian_blur` | `zero` |
| `n_steps` | целое число | `50` |

### Задачи

| Метод | Путь | Описание |
|-------|------|----------|
| `GET` | `/api/tasks/{task_id}` | Опрос состояния задачи (`PENDING` / `STARTED` / `PROGRESS` / `SUCCESS` / `FAILURE`) |

**Ответ на опрос задачи:**

```json
{
  "task_id": "abc123",
  "status": "PROGRESS",
  "stage": "Computing SHAP values",
  "result": null,
  "error": null
}
```

---

## Методы XAI

### SHAP — SHapley Additive exPlanations (локальный)

Основан на кооперативной теории игр. Значение Шепли для признака $i$ —
взвешенное среднее его предельных вкладов по всем коалициям $S \subseteq F \setminus \{i\}$:

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}
\bigl[f(S \cup \{i\}) - f(S)\bigr]$$

**Реализация:** `shap.KernelExplainer` с 10-точечным k-means резюме обучающей
выборки в качестве фона. 100 perturbation-сэмплов на объяснение.

### SHAP Waterfall

Раскладывает выход модели от базового ожидаемого значения $E[f(x)]$ до
предсказанной вероятности $\hat{p}$:

$$\hat{p} = E[f(x)] + \sum_{i=1}^{n} \phi_i$$

Отображается как горизонтальный waterfall-график (Plotly), топ-10 признаков по $|\phi_i|$.

### Global SHAP Beeswarm

Использует `shap.GradientExplainer` (на основе обратного распространения) для
объяснения 100 фоновых сэмплов одновременно. Каждая точка — один сэмпл;
ось X = значение SHAP; цвет = нормализованное значение признака (синий = низкое,
красный = высокое). Признаки ранжированы по среднему $|\phi_i|$.

### LIME — Local Interpretable Model-Agnostic Explanations

Аппроксимирует разреженную линейную суррогатную модель $g$ в локальной окрестности входа:

$$\xi(x) = \arg\min_{g \in G}\; \mathcal{L}(f,\, g,\, \pi_x) + \Omega(g)$$

где $\pi_x$ — экспоненциальное ядро, взвешивающее сэмплы по близости к $x$,
а $\Omega(g)$ штрафует сложность. 500 perturbation-сэмплов, Ridge-регрессия.

### What-If анализ

Слайдеры для топ-10 признаков по SHAP, диапазон = [p5, p95] обучающего распределения.
При каждом изменении слайдера дебаунсированный (400 мс) вызов
`POST /api/tabular/predict-proba` обновляет предсказание в реальном времени.

### Grad-CAM

Вес важности для карты признаков $k$ слоя конволюции:

$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{ij}}$$

Карта локализации:

$$L^c = \text{ReLU}\!\left(\sum_k \alpha_k^c\, A^k\right)$$

### Grad-CAM++

Заменяет глобально усреднённый градиент попиксельной взвешенной суммой, давая
более чёткую атрибуцию для изображений с несколькими объектами:

$$\alpha_k^c = \sum_{i,j} w_k^{ij} \cdot \text{ReLU}\!\left(
\frac{\partial y^c}{\partial A^k_{ij}}\right)$$

где $w_k^{ij}$ определяется через вторые и третьи производные $y^c$ по $A^k_{ij}$.

### Guided Backpropagation

Модифицированное обратное распространение, где ReLU при backprop пропускает
только положительные градиенты. Чувствителен к входным паттернам, но
**нечувствителен к параметрам модели** (Adebayo et al., 2018) — при рандомизации
параметров карты почти не меняются.

---

## Метрики оценки

### Faithfulness — табличные данные (Petsiuk et al. 2018)

Признаки ранжируются по $|\phi_i|$. Для каждой из 4 базовых стратегий
(zero / mean / Gaussian / median) вычисляются две кривые:

- **Insertion curve** — начинаем с замаскированного входа, добавляем признаки
  по убыванию важности. $P(\hat{y})$ должна расти быстро.
- **Deletion curve** — начинаем с полного входа, удаляем признаки. $P(\hat{y})$
  должна падать быстро.

Площадь под кривой (трапеции):

$$\text{AUC} = \int_0^1 P(k/n)\, dk \approx \sum_{k=0}^{n-1}
\frac{P(k/n) + P((k+1)/n)}{2} \cdot \frac{1}{n}$$

Выше Insertion AUC и ниже Deletion AUC — лучше.

### Faithfulness — изображения (Petsiuk et al. 2018)

Пиксели ранжируются по атрибуции тепловой карты. Базовые стратегии:
`zero` (чёрное), `mean` (среднее по каналам ImageNet), `gaussian_blur` (sigma=30).
Вычисляются те же Insertion / Deletion кривые на уровне пикселей.

### Stability (Alvarez-Melis & Jaakkola 2018)

Три метрики по $n_{\text{repeats}} = 5$ и $n_{\text{perturb}} = 5$:

| Метрика | Формула | Идеал |
|---------|---------|-------|
| **CV** (по признаку) | $\sigma_i / (\|\mu_i\| + \varepsilon)$ | -> 0 |
| **Оценка Липшица** | $\hat{L} = \max_k \|\mathbf{e}(x') - \mathbf{e}(x)\|_2 / \|x' - x\|_2$ | -> 0 |
| **Среднее косинусное сходство** | $\text{mean}_k\, \cos(\mathbf{e}(x'), \mathbf{e}(x))$ | -> 1 |

Возмущения $x' = x + \delta$, где $\delta_i \sim \mathcal{N}(0,\, (0.1 \cdot \sigma_i^{\text{bg}})^2)$.

### Sanity Checks — табличные данные (Adebayo et al. 2018)

**Тест 1 — Каскадная рандомизация параметров**

Слои MLP переинициализируются от выходного к входному (Kaiming uniform / uniform
bias). На каждом шаге измеряется сходство объяснения с оригиналом через
косинусное сходство, Спирман ρ и top-5 перекрытие.

Шаги каскада (30->64->32->2):

| Шаг | Рандомизированные слои |
|-----|----------------------|
| 0 | Нет (оригинал) |
| 1 | Выходной слой (32->2) |
| 2 | + Скрытый слой 2 (64->32) |
| 3 | + Скрытый слой 1 (30->64) — полная рандомизация |

**Тест 2 — Data randomization**

Новая модель обучается 50 эпох на данных с перемешанными метками.
Низкое сходство подтверждает чувствительность метода к выученным паттернам.

Критерий прохождения (Тест 1): косинусное сходство после полной рандомизации < 0.5.

### Sanity Checks — изображения (Adebayo et al. 2018)

Параметры ResNet18 рандомизируются прогрессивно от последнего к первому слою
(6 стадий, seed=42). На каждой стадии измеряется SSIM, Pearson и Спирман ρ
тепловой карты относительно оригинала (стадия 0).

Стадии каскада:

| Стадия | Рандомизированные слои |
|--------|----------------------|
| 0 | Нет (оригинал) |
| 1 | fc |
| 2 | fc + layer4 |
| 3 | fc + layer4 + layer3 |
| 4 | fc + layer4 + layer3 + layer2 |
| 5 | Все слои (полная рандомизация) |

Критерий прохождения: SSIM[5] < 0.3. Grad-CAM и GuidedBP ожидаемо проходят;
Grad-CAM++ показывает высокое SSIM даже после полной рандомизации.

### SHAP–LIME Agreement

| Метрика | Формула | Пороги |
|---------|---------|--------|
| **Спирман ρ** | Ранговая корреляция $\|\phi_i\|$ vs $\|w_i^{\text{LIME}}\|$ | >= 0.7 -> Высокое |
| **Top-k перекрытие** | $\|S_{\text{SHAP}}^{(k)} \cap S_{\text{LIME}}^{(k)}\| / k$, $k=5$ | >= 0.6 -> Высокое |

Оба порога должны быть выполнены для вердикта **High consistency**.

---

## Benchmark CLI

Запускает все XAI-анализы в пакетном режиме. Поддерживает как табличный, так и
имиджевый бенчмарк.

### Табличный бенчмарк

```bash
cd backend
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# По умолчанию: 20 сэмплов, agreement + stability + faithfulness
python scripts/benchmark.py

# Быстрый запуск
python scripts/benchmark.py --n-samples 10 --no-stability --no-faithfulness

# С sanity checks (медленно: переобучение модели на каждый сэмпл)
python scripts/benchmark.py --n-samples 5 --sanity

# Кастомная директория и seed
python scripts/benchmark.py --n-samples 50 --out results/run1 --seed 0
```

### Имиджевый бенчмарк

```bash
# Полный прогон: 6 изображений x 3 метода x 3 базовые стратегии + sanity
python scripts/benchmark.py --images --yes --seed 42 --out results/images_run

# Только faithfulness
python scripts/benchmark.py --images --no-sanity-images --yes --out results/img_faith

# Только sanity
python scripts/benchmark.py --images --no-faithfulness-images --yes --out results/img_sanity

# Кастомная директория с изображениями
python scripts/benchmark.py --images --images-dir /path/to/images --yes
```

Статистический отчёт генерируется автоматически: Wilcoxon signed-rank тест с
поправкой Холма-Бонферрони для всех попарных сравнений методов.

### Флаги

| Флаг | По умолчанию | Описание |
|------|-------------|----------|
| `--n-samples N` | 20 | Количество случайных сэмплов (табличный) |
| `--images` | — | Включить имиджевый бенчмарк |
| `--images-dir DIR` | `sample_data/images/` | Папка с изображениями |
| `--no-faithfulness-images` | — | Пропустить faithfulness (изображения) |
| `--no-sanity-images` | — | Пропустить sanity (изображения) |
| `--yes` | — | Подтвердить запуск без интерактивного вопроса |
| `--out DIR` | `benchmark_results/<timestamp>/` | Директория вывода |
| `--seed N` | 42 | Random seed |
| `--shap-samples N` | 50 | SHAP KernelExplainer perturbations |
| `--lime-samples N` | 200 | LIME perturbation samples |
| `--no-stability` | — | Пропустить stability (табличный) |
| `--no-faithfulness` | — | Пропустить faithfulness (табличный) |
| `--sanity` | — | Включить sanity checks (табличный, медленно) |
| `--verbose` | — | Логирование DEBUG |

### Выходные файлы

**Табличный бенчмарк:**

| Файл | Описание |
|------|----------|
| `per_sample.csv` | Одна строка на сэмпл: предсказание, тайминг, agreement, stability, faithfulness |
| `summary.csv` | Mean / std / min / max для каждой числовой метрики |
| `benchmark_config.json` | Точная конфигурация для воспроизводимости |
| `report.json` | Полный структурированный отчёт |

**Имиджевый бенчмарк:**

| Файл | Описание |
|------|----------|
| `per_image_faithfulness.csv` | image, method, baseline, insertion_auc, deletion_auc |
| `per_image_sanity.csv` | image, method, stage_idx, stage_label, ssim, pearson, spearman |
| `per_image_sanity_wide.csv` | Финальные метрики sanity + runtime_ms |
| `per_image_timing.csv` | Замеры времени по каждой операции |
| `summary_faithfulness.csv` | Mean +/- std по методу и baseline |
| `summary_sanity.csv` | Mean +/- std SSIM по методу |
| `plots/faithfulness_by_method.png` | Сгруппированная столбчатая диаграмма |
| `plots/sanity_cascade_mean.png` | Линейный график каскада (с error bands) |
| `plots/sanity_final_distribution.png` | Box plot финальных SSIM |
| `statistical_report.md` | Wilcoxon тесты + Holm-Bonferroni поправка |

---

## Тестовый набор

Тесты охватывают только чистую логику метрик — артефакты модели и сетевой
доступ не требуются.

```bash
cd backend
pip install pytest numpy scipy
pytest -v
```

| Файл | Покрытие |
|------|----------|
| `tests/test_logic.py` | CSV парсинг, пороги verdict, agreement (15 тестов) |
| `tests/test_metrics.py` | Agreement, verdict, faithfulness AUC, базовые стратегии, stability, sanity, benchmark (37 тестов) |

Ожидаемый результат: **52 passed** менее чем за 2 с.

---

## Технологический стек

| Слой | Технология | Версия |
|------|-----------|--------|
| Backend API | FastAPI + Uvicorn | 0.111 / 0.29 |
| Очередь задач | Celery + Redis | 5.3.6 / 5.0.1 |
| Табличная модель | PyTorch MLP (30->64->32->2) | 2.3.0 |
| Имиджевая модель | ResNet18 (ImageNet, pretrained) | torchvision 0.18 |
| Локальный SHAP | `shap.KernelExplainer` (k-means bg) | 0.45.1 |
| Глобальный SHAP | `shap.GradientExplainer` (backprop) | 0.45.1 |
| LIME | `lime.LimeTabularExplainer` | 0.2.0.1 |
| Grad-CAM / ++ | `pytorch_grad_cam` | 1.5.4 |
| Статистические тесты | `scipy.stats` (Wilcoxon) | 1.13.0 |
| Фронтенд | React 18 + Vite + TypeScript | — |
| Стилизация | Tailwind CSS | — |
| Графики | Plotly.js / react-plotly.js | — |
| HTTP клиент | Axios | — |
| Контейнеризация | Docker + docker-compose | — |

---

## Список литературы

- Lundberg & Lee (2017). *A unified approach to interpreting model predictions.* NeurIPS 2017.
- Ribeiro et al. (2016). *"Why should I trust you?": Explaining the predictions of any classifier.* KDD 2016.
- Selvaraju et al. (2017). *Grad-CAM: Visual explanations from deep networks.* ICCV 2017.
- Chattopadhay et al. (2018). *Grad-CAM++: Generalized gradient-based visual explanations.* WACV 2018.
- Springenberg et al. (2015). *Striving for simplicity: The all convolutional net.* ICLR Workshop 2015. *(Guided Backpropagation)*
- Petsiuk et al. (2018). *RISE: Randomized input sampling for explanation.* BMVC 2018. *(Insertion / Deletion AUC)*
- Alvarez-Melis & Jaakkola (2018). *On the robustness of interpretability methods.* ICML Workshop 2018. *(stability / Lipschitz)*
- Adebayo et al. (2018). *Sanity checks for saliency maps.* NeurIPS 2018.
- Holm (1979). *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics.
