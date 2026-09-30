# GuideML

A local-and-cloud AutoML web application that automates the initial phases of the Machine Learning lifecycle for tabular data. Upload a CSV, pick your target column and models, and GuideML trains, evaluates, ranks, and explains them — all from a browser UI.

**Live deployment:** [https://project-guideml.onrender.com](https://project-guideml.onrender.com)

## Purpose

GuideML is a single-session web application that automates the early phases of the Machine Learning lifecycle. It is engineered with a focus on **software architecture** and **diagnostic depth**, serving as a practical tool for quickly identifying the best-performing traditional ML model for a given tabular dataset.

The application is built around a **Modular, Object-Oriented design** and uses **Bayesian Hyperparameter Optimization (Optuna, TPE sampler)** to tune models efficiently. Training runs in a **non-blocking background thread** managed by `JobManager`, so the browser never hangs regardless of dataset size.

## Technical Highlights
gunicorn>=21.2.0
- **Architecture (OOP + SOLID):** A core package (`core_recommender/`) is fully decoupled from the Flask UI. All models inherit from a **`BaseModel` abstract class** that enforces a standard contract via four abstract methods: `preprocess()`, `fit()`, `calculate_metrics()`, and `get_diagnostic_data()`. An optional `get_tailored_diagnostics()` hook (ISP) lets each model expose algorithm-specific insights without polluting the base contract.
- **Registry Pattern (OCP/DIP):** A `@register_model` decorator populates a global registry. Adding a new model requires zero changes to `ModelExecutor` — it discovers models automatically via the registry.
- **Non-Blocking Execution:** `JobManager` (`interface/job_manager.py`) runs the pipeline in a daemon thread and tracks `status`, `progress`, and `error`. The `/process` route returns HTTP `202 Accepted` immediately; the frontend polls `/job_status/<job_id>`.
- **Bayesian Hyperparameter Optimization:** `tuning.py` wraps Optuna (TPE sampler) and is called inside each model's `fit()`. `GridSearchCV`, `RandomizedSearchCV`, and `HalvingGridSearchCV` wrappers are also available.
- **Intelligent Profiling:** `DataProfiler` generates heuristic warnings for: dataset size vs. complexity, high dimensionality (p > n), Gaussian distribution (Shapiro-Wilk), linearity, and class imbalance.
- **Leakage Detection:** `ModelExecutor._detect_and_drop_leakage()` runs three checks — correlation threshold (>0.95), mathematical identity (A x B = target), and categorical 1:1 mapping — and auto-drops flagged columns before training.
- **Diagnostics and Explainability:** Generates SHAP summary plots, ROC curves (binary only), Confusion Matrix, Residual plots, Predicted vs Actual, Feature Importance, and Coefficient bar charts using non-interactive Matplotlib backends.
- **Built-in `/docs` route:** Renders `docs/docs.md` as an HTML page inside the app (via the `markdown` library).

## Directory Structure

```
Project-GuideML/
├── core_recommender/        # Main ML package
│   ├── modeling/            # Model implementations + registry
│   │   ├── base_model.py    # BaseModel ABC (4 abstract methods)
│   │   ├── registry.py      # @register_model decorator + get_registered_models()
│   │   ├── decision_trees.py
│   │   ├── knn.py
│   │   ├── linear_regression.py
│   │   ├── logistic_regression.py
│   │   ├── naive_bayes.py
│   │   ├── pca.py           # PCA helper (not registered in training pipeline)
│   │   ├── random_forest.py
│   │   └── svms.py
│   ├── data_handling.py
│   ├── evaluation.py
│   ├── exceptions.py        # Custom exception hierarchy
│   ├── execution.py         # ModelExecutor: end-to-end pipeline orchestrator
│   ├── knowledge_base.py    # MODEL_KNOWLEDGE dict for dashboard descriptions
│   ├── logger.py
│   ├── preprocessing.py
│   ├── profiling.py         # DataProfiler: heuristic dataset analysis
│   ├── tuning.py            # Optuna + sklearn search wrappers
│   └── visualization.py     # All Matplotlib/SHAP plot functions
├── interface/               # Flask web application
│   ├── app.py               # Routes: /, /process, /job_status/<id>, /dashboard, /download_model, /docs
│   ├── cli.py               # guideml CLI entry point (auto-opens browser)
│   ├── job_manager.py       # Thread-safe background job manager
│   ├── static/              # CSS, JS, uploaded CSVs, generated PNGs, model .pkl
│   └── templates/           # Jinja2 HTML templates
├── tests/
│   ├── test_recommender.py  # Smoke-level integration tests
│   ├── unit/                # 11 unit test modules:
│   │                        #   test_data_handling, test_evaluation, test_exceptions,
│   │                        #   test_execution, test_job_manager, test_knowledge_base,
│   │                        #   test_models, test_preprocessing, test_profiling,
│   │                        #   test_registry, test_tuning (via pytest)
│   └── integration/         # 2 integration test modules:
│                            #   test_flask_routes, test_pipeline
├── docs/
│   ├── docs.md              # Canonical technical documentation (served at /docs)
│   ├── Techniques.md        # Per-model preprocessing and tuning breakdown
│   └── API_REFERENCE.md     # API specifications
├── uml_generator/           # PlantUML generation scripts (generate_uml.py, render_existing_puml.py)
├── scripts/                 # (empty — reserved for future utility scripts)
├── data/                    # Sample datasets
├── logs/                    # Runtime log files
├── render.yaml              # Render.com deployment config (Gunicorn, Python 3.11)
├── requirements.txt
├── setup.py
└── pytest.ini
```

## Documentation Index

- **[Canonical Technical Documentation](docs/docs.md)** — User Guide, ML Theory, Frontend architecture, Codebase walkthrough, Workflows, and Update log. Also served live at `/docs` in the running app.
- **[Techniques Guide](docs/Techniques.md)** — Full breakdown of every preprocessing, tuning, and evaluation technique used per model.
- **[API Reference](docs/API_REFERENCE.md)** — Technical specifications for every function and route.

---

## What It Does: Pipeline Steps

1. **Upload and Validate:** Accepts a CSV (max 50 MB). Rejects non-CSV files and missing target columns upfront.
2. **Background Execution:** A `JobManager` daemon thread takes over immediately; the browser polls `/job_status/<job_id>` for progress (HTTP 202 flow).
3. **EDA Visuals:** Generates a correlation heatmap and feature histograms before training.
4. **Task Inference:** Determines `classification` vs. `regression` automatically via dtype and unique-value heuristics (threshold: 20 unique integers).
5. **Profiling and Leakage Detection:** `DataProfiler` warns about dataset characteristics; `_detect_and_drop_leakage()` removes suspect features.
6. **Outlier Removal (Regression only):** IQR filter applied to the target variable only; no feature-level outlier handling.
7. **Sequential Model Training:** Each selected model runs `preprocess -> fit -> calculate_metrics` in a loop. Optuna Bayesian tuning runs inside each model's `fit()`. Training is not parallelized across models.
8. **Ranking:** Classification ranked by **F1 Score** (higher is better); Regression ranked by **RMSE** (lower is better).
9. **Diagnostics:** SHAP summary, ROC curve (binary classification only), Confusion Matrix / Residual / Predicted-vs-Actual plots generated for the best model.
10. **Export:** Best model serialized to `best_model.pkl` via `/download_model`.

---

## Supported Models

| Model | Classification | Regression |
|---|---|---|
| K-Nearest Neighbors | Yes | Yes |
| Support Vector Machine | Yes | Yes |
| Decision Tree | Yes | Yes |
| Random Forest | Yes | Yes |
| Linear Regression | No | Yes |
| Logistic Regression | Yes | No |
| Naive Bayes | Yes | No |

> **Note:** `PCAModel` exists in `core_recommender/modeling/pca.py` but is **not** registered in the training pipeline and is not surfaced to users.

---

## Project Boundaries (Explicit Exclusions)

- **Deep Learning:** No TensorFlow, PyTorch, or Neural Networks.
- **Multi-User / Authentication:** No user accounts or session isolation beyond the in-process `RESULT_STORE` dict.
- **Advanced Feature Engineering:** Preprocessing is limited to standard scaling, one-hot encoding, and basic imputation. Outlier removal applies only an IQR filter on the target variable for regression.
- **Parallel Model Training:** The top-level training loop is sequential. `n_jobs=-1` is passed to individual sklearn estimators and Optuna's per-trial `cross_val_score`, but models are not trained concurrently. On the free-tier Render deployment, selecting too many models at once can exhaust available memory — **select one model at a time** when using the live site.

---

## Setup and Execution

### Prerequisites

- Python >= 3.8 (deployed with Python 3.11 on Render.com)
- Dependencies (all in `requirements.txt` and `setup.py`):
  - `pandas`, `numpy`
  - `scikit-learn`
  - `joblib >= 1.3.0`
  - `flask`, `markdown`
  - `optuna`
  - `shap`
  - `matplotlib`, `seaborn
Pillow`
  - `scipy`
  - `gunicorn` (production WSGI server)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/SaiVenkataTej/Project-GuideML.git
cd Project-GuideML

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the Application

**Option A — Direct (development):**
```bash
python interface/app.py
```
Open `http://127.0.0.1:5000` in your browser.

**Option B — CLI entry point (after `pip install -e .`):**
```bash
guideml                    # starts server and auto-opens browser
guideml --port 8080        # custom port
guideml --no-browser       # skip auto-open
```

**Option C — Gunicorn (production / Render):**
```bash
gunicorn --chdir interface app:app --bind 0.0.0.0:5000 --timeout 300
```

---

## Running Tests

```bash
# All tests
pytest

# Unit tests only
pytest tests/unit/

# Integration tests only (Flask client + full pipeline)
pytest tests/integration/

# With coverage report
pytest --cov=core_recommender --cov-report=term-missing
```

The test suite (configured via `pytest.ini`) covers: `data_handling`, `evaluation`, `exceptions`, `execution`, `job_manager`, `knowledge_base`, `models` (all concrete classes), `preprocessing`, `profiling`, `registry`, Flask routes, and end-to-end pipeline integration.

---

## Deployment

A `render.yaml` is included for deployment to [Render.com](https://render.com). The app is live at **[https://project-guideml.onrender.com](https://project-guideml.onrender.com)**.

- **Runtime:** Python 3.11
- **Start command:** `gunicorn --chdir interface app:app --bind 0.0.0.0:$PORT --timeout 300`
- **Auto-generated secret key** and `FLASK_ENV=production` set via environment variables.

> **Known limitation on the live deployment:** Selecting a **single model** works reliably. Selecting multiple models (especially SVM, KNN, or Random Forest on larger datasets) can exhaust the memory or CPU budget of the free Render instance, causing the job to fail or time out. For full multi-model runs, run the application **locally** where all system resources are available.

---

## Final Deliverables

- **Source Code** (this repository)
- **System Architecture Diagram** (in the main documentation and `uml_generator/`)
- **Best Model Artifact** (`best_model.pkl`, downloadable from the dashboard)
