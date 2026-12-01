# GuideML

A local-and-cloud AutoML web application and Python package that automates the end-to-end Machine Learning lifecycle for tabular data. Upload a CSV, choose your target column, algorithms, and reproducible run settings, and GuideML profiles, trains, tunes, tracks, ranks, explains, and exports the best model from a browser UI.

**Live deployment:** [https://project-guideml.onrender.com](https://project-guideml.onrender.com)

## Purpose

GuideML automates the early and intermediate phases of the tabular Machine Learning lifecycle with an emphasis on **clean software architecture**, **reproducibility**, **diagnostic depth**, and **production reliability**.

Built around a **Modular, Object-Oriented core** decoupled from the Flask UI, GuideML captures deterministic `ExperimentConfig` snapshots and dataset SHA-256 fingerprints, persists job metadata and leaderboards in SQL (SQLAlchemy + Alembic), logs runs and artifacts to MLflow, and executes training asynchronously in a bounded worker pool managed by `JobManager`.

## Technical Highlights

- **Architecture (OOP + SOLID):** The `core_recommender/` package is decoupled from Flask. All estimators inherit from [`BaseModel`](core_recommender/modeling/base_model.py), which enforces `preprocess()`, `fit()`, `calculate_metrics()`, and `get_diagnostic_data()`, while optional hooks (`get_tailored_diagnostics()`, `get_parameter_descriptions()`, `get_tuned_params()`) expose algorithm-specific insights cleanly.
- **Registry Pattern (OCP/DIP):** A `@register_model` decorator populates a global registry (`core_recommender/modeling/registry.py`). Adding a new model requires zero modifications to `ModelExecutor`.
- **Reproducible Experiment Configurations:** `ExperimentConfig` (`core_recommender/config.py`) validates run settings (`task_type`, `test_size`, `random_state`, `cv_folds`, `n_trials`, `n_jobs`, `leakage_threshold`), generates canonical SHA-256 `config_hash` values and dataset fingerprints, seeds Optuna `TPESampler` studies, and saves `experiment_config.json` per job.
- **SQL Persistence & Migrations:** `ExperimentRepository` (`core_recommender/storage.py`) persists jobs (`experiment_jobs`), ranked model benchmarks (`model_runs`), and pipeline step logs (`job_logs`) in SQLite (default) or PostgreSQL via SQLAlchemy 2.0 and Alembic migrations (`migrations/`).
- **MLflow Experiment Tracking:** Thread-safe `MLflowTracker` (`core_recommender/tracking.py`) uses `MlflowClient` (avoiding global active-run races) to log parent experiment runs, nested child runs per candidate model, sanitized metrics, visualizations, config snapshots, and serialized scikit-learn pipelines.
- **Resilient Background Job Lifecycle:** `JobManager` (`interface/job_manager.py`) executes jobs in a bounded `ThreadPoolExecutor`, isolates artifacts per job under `interface/static/jobs/<job_id>/`, supports cooperative cancellation (`POST /jobs/<job_id>/cancel`), recovers stale jobs after restarts, enforces timeout watchdogs, and prunes expired artifacts via TTL cleanup.
- **Memory-Safe Preprocessing & Cloud Tuning:** Caps high-cardinality categorical expansion (`OneHotEncoder(..., max_categories=25)`), bounds serialized SVM support-vector payloads, closes Matplotlib figures immediately after saving, and configures single-worker Gunicorn execution in `render.yaml` to stay within 512 MB cloud memory limits.
- **Intelligent Profiling & Leakage Detection:** `DataProfiler` (`core_recommender/profiling.py`) flags sample-to-feature ratios, sparsity, Shapiro-Wilk normality, linearity, and class imbalance; `ModelExecutor._detect_and_drop_leakage()` checks target correlation (`> 0.95`), multiplicative identities (`A * B = target`), and 1:1 categorical/proxy-name mappings.
- **Diagnostics, Explainability & Docs:** Generates correlation heatmaps, feature histograms, SHAP summary plots, ROC curves (binary classification), Confusion Matrices, Residual plots, Predicted vs. Actual plots, and Feature Importance / Coefficient charts, plus a built-in `/docs` view rendering `docs/docs.md`.

## Directory Structure

```
Project-GuideML/
├── .github/
│   └── workflows/
│       └── ci.yml           # GitHub Actions CI (Alembic migrations + pytest)
├── core_recommender/        # Main ML package
│   ├── modeling/            # Model implementations + registry
│   │   ├── __init__.py
│   │   ├── base_model.py    # BaseModel ABC + concrete helpers
│   │   ├── registry.py      # @register_model decorator + get_registered_models()
│   │   ├── decision_trees.py
│   │   ├── knn.py
│   │   ├── linear_regression.py
│   │   ├── logistic_regression.py
│   │   ├── naive_bayes.py
│   │   ├── pca.py           # Experimental PCA helper (not registered in pipeline)
│   │   ├── random_forest.py
│   │   └── svms.py
│   ├── __init__.py
│   ├── config.py            # ExperimentConfig + SHA-256 dataset/config fingerprinting
│   ├── data_handling.py     # Standalone encoding helpers
│   ├── evaluation.py        # Classification & regression metrics
│   ├── exceptions.py        # Custom GuideMLError hierarchy
│   ├── execution.py         # ModelExecutor: end-to-end pipeline orchestrator
│   ├── knowledge_base.py    # MODEL_KNOWLEDGE dict for dashboard descriptions
│   ├── logger.py            # Centralized console + file logging (logs/)
│   ├── preprocessing.py     # Scikit-learn transformer factories
│   ├── profiling.py         # DataProfiler: heuristic dataset analysis
│   ├── storage.py           # SQLAlchemy 2.0 ORM models + ExperimentRepository
│   ├── tracking.py          # Thread-safe MLflowTracker (MlflowClient)
│   ├── tuning.py            # Optuna + sklearn search wrappers
│   └── visualization.py     # Non-interactive Matplotlib/Seaborn/SHAP plots
├── interface/               # Flask web application & CLI
│   ├── __init__.py
│   ├── app.py               # Routes: /, /process, /job_status/<id>, /jobs/<id>/cancel,
│   │                        #   /jobs/<id>/artifacts/<file>, /api/experiments,
│   │                        #   /api/experiments/<id>, /dashboard, /download_model, /docs
│   ├── cli.py               # guideml CLI entry point (auto-opens browser)
│   ├── job_manager.py       # Bounded ThreadPoolExecutor job manager + SQL/MLflow integration
│   ├── static/              # CSS, JS, runtime uploads, and per-job artifacts (jobs/<id>/)
│   └── templates/           # Jinja2 HTML templates (index.html, dashboard.html, docs.html)
├── migrations/              # Alembic migration scripts
│   ├── env.py
│   ├── script.py.mako
│   └── versions/
│       └── 0001_initial_schema.py
├── tests/
│   ├── conftest.py          # Isolated temp DB / joblib setup for pytest
│   ├── test_recommender.py  # Smoke-level tests
│   ├── unit/                # 13 unit test modules:
│   │                        #   test_config, test_data_handling, test_evaluation,
│   │                        #   test_exceptions, test_execution, test_job_manager,
│   │                        #   test_knowledge_base, test_models, test_preprocessing,
│   │                        #   test_profiling, test_registry, test_storage, test_tracking
│   └── integration/         # 2 integration test modules:
│                            #   test_flask_routes, test_pipeline
├── docs/
│   ├── docs.md              # Canonical technical documentation (served at /docs)
│   ├── Techniques.md        # Per-model preprocessing and tuning breakdown
│   ├── API_REFERENCE.md     # API specifications
│   └── CODEBASE_API_REFERENCE.md
├── uml_generator/           # PlantUML generation scripts (generate_uml.py, render_existing_puml.py)
├── scripts/                 # Reserved for utility scripts
├── data/                    # Sample datasets
├── logs/                    # Runtime log files (guideml.log, error.log)
├── alembic.ini              # Alembic configuration
├── render.yaml              # Render.com deployment config (Gunicorn, Python 3.11)
├── requirements.txt
├── setup.py
└── pytest.ini
```

## Documentation Index

- **[Canonical Technical Documentation](docs/docs.md)** — User Guide, ML Theory, Frontend architecture, Codebase walkthrough, Workflows, and Update log. Also served live at `/docs` in the running app.
- **[Techniques Guide](docs/Techniques.md)** — Breakdown of preprocessing, tuning, and evaluation techniques used per model.
- **[API Reference](docs/API_REFERENCE.md)** — Technical specifications for core functions and routes.

---

## What It Does: Pipeline Steps

1. **Upload, Config & Validation:** Accepts a `.csv` upload (max 50 MB), validates `target_column`, selected models, and `ExperimentConfig` parameters (`random_state`, `cv_folds`, `n_trials`, `test_size`, etc.), and writes a queued job row to SQL.
2. **Background Execution:** `JobManager` schedules the job in a bounded `ThreadPoolExecutor`, returns HTTP `202 Accepted`, and isolates outputs inside `interface/static/jobs/<job_id>/`. The UI polls `/job_status/<job_id>` (with transient retry handling) and supports cancelling via `/jobs/<job_id>/cancel`.
3. **EDA Visuals:** Generates a correlation heatmap (`heatmap.png`) and numeric feature histograms (`histograms.png`).
4. **Task Inference:** Automatically detects `classification` vs. `regression` via dtype and unique-value heuristics (threshold: `< 20` unique integers = classification), unless overridden in `ExperimentConfig`.
5. **Cleaning, Profiling & Leakage Detection:** Removes target IQR outliers (regression only, when enabled), runs `DataProfiler`, and drops leaky features via `_detect_and_drop_leakage()`.
6. **Model Training & Tuning:** Splits data (80/20 default, stratified for classification) and runs `preprocess -> fit -> calculate_metrics` sequentially across selected models:
   - **Optuna (`TPESampler`, seeded):** Random Forest, KNN, SVM
   - **GridSearchCV:** Logistic Regression, Linear Regression (ElasticNet), Naive Bayes
   - **RandomizedSearchCV:** Decision Tree
7. **Ranking:** Classification ranked by **Weighted F1 Score** (higher is better); Regression ranked by **RMSE** (lower is better).
8. **Diagnostics & Export:** Generates SHAP summary, ROC curve (binary classification only), Confusion Matrix / Residual / Predicted-vs-Actual, and Feature Importance / Coefficient plots, and exports the best model to `best_model.pkl` (downloadable via `/download_model?job_id=<id>`).
9. **Persistence & MLflow Tracking:** Persists sanitized summaries, `model_runs`, and `job_logs` in SQL and (when enabled) logs parent + nested child runs and artifacts to MLflow.

---

## Supported Models

| Model | Classification | Regression |
|---|---|---|
| K-Nearest Neighbors | Yes | Yes |
| Support Vector Machine | Yes | Yes |
| Decision Tree | Yes | Yes |
| Random Forest | Yes | Yes |
| Linear Regression (ElasticNet) | No | Yes |
| Logistic Regression | Yes | No |
| Naive Bayes | Yes | No |

> **Note:** 11 registered model implementations across 7 architectures (`6` classification, `5` regression). `PCAModel` exists in `core_recommender/modeling/pca.py` as an experimental helper and is **not** registered in the training pipeline.

---

## Project Boundaries (Explicit Exclusions)

- **Deep Learning:** No TensorFlow, PyTorch, or Neural Networks.
- **Multi-User / Authentication:** No user accounts or authentication; runs are tracked by `job_id` in SQL and Flask session state.
- **Feature Engineering:** Preprocessing uses imputation (`SimpleImputer`), capped One-Hot / Ordinal encoding (`max_categories=25` for One-Hot), scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), and optional model-specific selection/reduction; outlier removal applies an IQR filter to the regression target only.
- **Execution Model:** The top-level loop across candidate models is sequential, and `ExperimentConfig` defaults to `n_jobs=1` to avoid nested `loky` worker overhead and memory spikes in constrained containers (override with `n_jobs=-1` for multi-core local runs on large datasets).

---

## Setup and Execution

### Prerequisites

- Python >= 3.8 (tested and deployed with **Python 3.11**)
- Dependencies (in `requirements.txt` and `setup.py`):
  - `pandas`, `numpy`, `scipy`, `scikit-learn`
  - `joblib >= 1.3.0`, `optuna`, `shap`
  - `matplotlib`, `seaborn`, `Pillow`
  - `Flask`, `markdown`, `PyYAML >= 6.0`
  - `SQLAlchemy >= 2.0.0`, `alembic >= 1.13.0`
  - `mlflow >= 2.10.0`
  - `gunicorn` (production WSGI server)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/SaiVenkataTej/Project-GuideML.git
cd Project-GuideML

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.\.venv\Scripts\Activate.ps1     # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Apply SQL schema migrations explicitly
alembic upgrade head
```

*(Database tables are also auto-created on startup via `ExperimentRepository.init_db()`.)*

### Running the Application

**Option A — Direct (local development):**
```bash
python interface/app.py
```
Open `http://127.0.0.1:5000` in your browser.

**Option B — CLI entry point (after `pip install -e .`):**
```bash
guideml                    # starts server on 127.0.0.1:5000 and auto-opens browser
guideml --port 8080        # custom port
guideml --no-browser       # skip auto-open
```

**Option C — Gunicorn (production / Render):**
```bash
gunicorn --chdir interface app:app --bind 0.0.0.0:5000 --workers 1 --threads 2 --timeout 300
```

**Viewing MLflow Runs Locally (optional):**
```bash
python -m mlflow ui --backend-store-uri sqlite:///instance/mlflow.db --port 5001
```
Open `http://127.0.0.1:5001`.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GUIDEML_DATABASE_URL` / `DATABASE_URL` | `sqlite:///instance/guideml.db` | SQLAlchemy database URL (supports SQLite and PostgreSQL) |
| `MLFLOW_TRACKING_URI` | `sqlite:///instance/mlflow.db` | MLflow tracking backend URI |
| `GUIDEML_MLFLOW_ENABLED` | `true` locally (`false` if `RENDER` is set) | Enable or disable MLflow experiment tracking |
| `GUIDEML_MAX_WORKERS` | `2` locally (`1` if `RENDER` is set) | Max concurrent background training jobs |
| `GUIDEML_JOB_TIMEOUT` | `1800` | Maximum job execution time in seconds |
| `GUIDEML_ARTIFACT_TTL_SECONDS` | `86400` | Retention window before expired job artifact folders are pruned |
| `FLASK_ENV` | `production` | Set to `development` to enable Flask debug mode |

---

## Running Tests & CI

```bash
# Run full suite (391 tests)
pytest

# Unit tests only
pytest tests/unit/

# Integration tests only (async Flask routes + full pipeline)
pytest tests/integration/

# With coverage report
pytest --cov=core_recommender --cov=interface --cov-report=term-missing
```

The test suite (configured in `pytest.ini` and isolated via `tests/conftest.py`) covers:
- **Unit (`tests/unit/`):** `config`, `data_handling`, `evaluation`, `exceptions`, `execution`, `job_manager`, `knowledge_base`, `models` (all concrete classes), `preprocessing`, `profiling`, `registry`, `storage` (including Alembic upgrade/downgrade), and `tracking` (MLflow).
- **Integration (`tests/integration/` & `tests/test_recommender.py`):** Async HTTP `202` Flask workflow, artifact serving, SQL experiment APIs, `.pkl` download, and end-to-end `ModelExecutor` pipelines.
- **CI (`.github/workflows/ci.yml`):** Automatically validates Alembic migrations (`upgrade head` &rarr; `downgrade base` &rarr; `upgrade head`) and runs the full Pytest suite with coverage on push and pull requests to `main`/`master`.

---

## Deployment

A [`render.yaml`](render.yaml) blueprint is included for [Render.com](https://render.com) (live demo: **[https://project-guideml.onrender.com](https://project-guideml.onrender.com)**):

- **Runtime:** Python 3.11
- **Start command:** `gunicorn --chdir interface app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 300 --max-requests 100 --max-requests-jitter 20`
- **Memory & Concurrency Env Vars:** `WEB_CONCURRENCY=1`, `GUIDEML_MAX_WORKERS=1`, `GUIDEML_MLFLOW_ENABLED=false`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `FLASK_ENV=production`, and auto-generated `SECRET_KEY`.

> **Free-tier cloud note:** Render's free tier provides 512 MB RAM and ephemeral local disk. While categorical expansion and SVM diagnostics are bounded to fit safely within memory limits, selecting **1–2 models at a time** on large datasets is still recommended on the free instance; run **locally** for unrestricted multi-model runs and persistent SQL/MLflow history.

---

## Final Deliverables

- **Source Code** (this repository)
- **System Architecture Diagram** (in `docs/docs.md` and `uml_generator/`)
- **Reproducible Experiment Metadata & Exported Best Model** (`experiment_config.json`, SQL/MLflow run history, and `best_model_<id>.pkl` downloadable from the dashboard)
