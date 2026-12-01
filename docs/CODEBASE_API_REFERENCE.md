# 📖 GuideML Codebase Reference & Full API Documentation

> **Project:** GuideML (Tabular AutoML System)  
> **Repository Root:** `c:/Users/SAI VENKAT TEJA S/Desktop/Folder1`  
> **Generated Documentation:** Comprehensive High-Level Overview & Exhaustive API Reference of all classes, functions, and methods across the codebase.

---

## 📑 Table of Contents
1. [Architecture & System Overview](#1-architecture--system-overview)
2. [`core_recommender/` (Core ML Engine)](#2-core_recommender-core-ml-engine)
   - [`execution.py` — ModelExecutor](#executionpy--modelexecutor)
   - [`preprocessing.py` — Transformers & Feature Engineering](#preprocessingpy--transformers--feature-engineering)
   - [`data_handling.py` — Standalone Categorical & Target Encoders](#data_handlingpy--standalone-categorical--target-encoders)
   - [`profiling.py` — DataProfiler](#profilingpy--dataprofiler)
   - [`tuning.py` — Hyperparameter Optimization & Optuna](#tuningpy--hyperparameter-optimization--optuna)
   - [`evaluation.py` — Metrics & Diagnostics](#evaluationpy--metrics--diagnostics)
   - [`visualization.py` — Plotting & SHAP Explainability](#visualizationpy--plotting--shap-explainability)
   - [`exceptions.py` — Centralized Exception Hierarchy](#exceptionspy--centralized-exception-hierarchy)
   - [`knowledge_base.py` — Domain Knowledge & Storytelling](#knowledge_basepy--domain-knowledge--storytelling)
   - [`logger.py` — Logging Infrastructure](#loggerpy--logging-infrastructure)
3. [`core_recommender/modeling/` (Model Architecture & Registry)](#3-core_recommendermodeling-model-architecture--registry)
   - [`base_model.py` — BaseModel (Abstract Base Class)](#base_modelpy--basemodel-abstract-base-class)
   - [`registry.py` — Plugin Model Registry](#registrypy--plugin-model-registry)
   - [`decision_trees.py` — DecisionTreeModel](#decision_treespy--decisiontreemodel)
   - [`knn.py` — KNNModel](#knnpy--knnmodel)
   - [`linear_regression.py` — LinearRegressionModel](#linear_regressionpy--linearregressionmodel)
   - [`logistic_regression.py` — LogisticRegressionModel](#logistic_regressionpy--logisticregressionmodel)
   - [`naive_bayes.py` — NaiveBayesModel](#naive_bayespy--naivebayesmodel)
   - [`pca.py` — PCAModel (Unsupervised)](#pcapy--pcamodel-unsupervised)
   - [`random_forest.py` — RandomForestModel](#random_forestpy--randomforestmodel)
   - [`svms.py` — SVMModel](#svmspy--svmmodel)
4. [`interface/` (Web Application & Concurrency)](#4-interface-web-application--concurrency)
   - [`job_manager.py` — Threaded Background Job Manager](#job_managerpy--threaded-background-job-manager)
   - [`app.py` — Flask Web Server & API Endpoints](#apppy--flask-web-server--api-endpoints)
   - [`cli.py` — Command-Line Interface](#clipy--command-line-interface)
5. [`uml_generator/` & Utility Scripts](#5-uml_generator--utility-scripts)

---

# 1. Architecture & System Overview

GuideML is an automated Machine Learning (AutoML) system for tabular data that automates data profiling, leak detection, preprocessing, hyperparameter search via Bayesian Optimization (Optuna), model evaluation, leaderboard ranking, and model explainability (SHAP).

```
 ┌──────────────────────────────────────────────────────────┐
 │                       User / Browser                     │
 └─────────────┬──────────────────────────────▲─────────────┘
               │ HTTP POST /process           │ Polling /job_status
               ▼                              │ Dashboard /dashboard
 ┌──────────────────────────────────────────────────────────┐
 │                   Flask Web App (app.py)                 │
 └─────────────────────────────┬────────────────────────────┘
                               │ Dispatches Job
                               ▼
 ┌──────────────────────────────────────────────────────────┐
 │            JobManager (interface/job_manager.py)         │
 │           Non-blocking Daemon Thread Execution           │
 └─────────────────────────────┬────────────────────────────┘
                               │ Runs Pipeline
                               ▼
 ┌──────────────────────────────────────────────────────────┐
 │         ModelExecutor (core_recommender/execution.py)    │
 ├──────────────────────────────────────────────────────────┤
 │ 1. Task Inference (Classification vs Regression)         │
 │ 2. Data Cleaning & Outlier Removal (IQR)                 │
 │ 3. Data Profiling & Heuristics (DataProfiler)            │
 │ 4. Automated Leakage Detection & Dropping                │
 │ 5. Train / Test Split (Stratified if Classification)     │
 │ 6. Registry-based Model Discovery (registry.py)          │
 │ 7. Parallel Bayesian Hyperparameter Tuning (Optuna)      │
 │ 8. Leaderboard Ranking & Metric Evaluation               │
 │ 9. Model Diagnostics & SHAP Global Feature Impact        │
 │ 10. Pipeline Serialization (best_model.pkl)              │
 └──────────────────────────────────────────────────────────┘
```

---

# 2. `core_recommender/` (Core ML Engine)

### `execution.py` — ModelExecutor
*File Path:* [`core_recommender/execution.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/execution.py)

The central orchestrator that executes the end-to-end AutoML pipeline.

#### Class: `ModelExecutor`
*Defined at:* [`execution.py:L44`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/execution.py#L44)

- **`__init__(task_type: str = 'auto', n_jobs: int = -1, random_state: int = 42) -> None`**  
  Initializes executor state, results list, pipeline logs, and random seeds.
- **`_log_step(step: str, details: str, icon: str = "fas fa-info-circle") -> None`**  
  Appends structured progress checkpoints with timestamps and icons to `self.pipeline_log`.
- **`_infer_task_type(y: pd.Series) -> str`**  
  Inspects target column dtypes and cardinality (`nunique()`) to distinguish `'classification'` from `'regression'`.
- **`_detect_and_drop_leakage(df: pd.DataFrame, target_column: str, threshold: float = 0.95) -> pd.DataFrame`**  
  Detects and drops data leakage features:
  - Correlation-based (> 0.95 with target)
  - Mathematical identity checks ($A \times B = \text{target}$)
  - Categorical 1:1 contingency mapping and suspicious column names (`"target"`, `"label"`, `"outcome"`).
- **`_handle_outliers(df: pd.DataFrame, target_column: str) -> pd.DataFrame`**  
  Uses Interquartile Range ($Q_1 - 1.5 \times \text{IQR}$, $Q_3 + 1.5 \times \text{IQR}$) on numeric continuous targets in regression tasks to filter out extreme target values.
- **`_get_candidate_models(task_type: str, include_models: Optional[List[str]] = None) -> List[BaseModel]`**  
  Queries the global model registry for models matching `task_type` and filters them by user whitelist.
- **`_train_single_model(model: BaseModel, X_train: pd.DataFrame, y_train: Union[pd.Series, np.ndarray], X_test: pd.DataFrame, y_test: Union[pd.Series, np.ndarray], progress_callback: Optional[Callable] = None) -> Dict[str, Any]`**  
  Preprocesses, fits, and calculates test metrics and diagnostics on a single model instance. Catches and logs errors gracefully.
- **`_get_feature_names(column_transformer: ColumnTransformer) -> List[str]`**  
  Extracts transformed column names from fitted `ColumnTransformer` instances.
- **`run(df: pd.DataFrame, target_column: str, progress_callback: Optional[Callable] = None, include_models: Optional[List[str]] = None, shap_output_path: Optional[str] = None) -> Dict[str, Any]`**  
  Public entry point. Executes the entire pipeline, builds the leaderboard, ranks models, generates diagnostics and SHAP plots, and returns a summary dict.

---

### `preprocessing.py` — Transformers & Feature Engineering
*File Path:* [`core_recommender/preprocessing.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/preprocessing.py)

Pure factory functions returning configured scikit-learn transformers.

- **`get_imputer(strategy: Literal['mean', 'median', 'most_frequent', 'constant'] = 'median', fill_value: Optional[Any] = None) -> SimpleImputer`**  
  Creates a `SimpleImputer` for handling missing data.
- **`get_one_hot_encoder(handle_unknown: Literal['error', 'ignore'] = 'ignore', sparse_output: bool = False) -> OneHotEncoder`**  
  Creates a dense `OneHotEncoder` for nominal categorical features.
- **`get_ordinal_encoder(handle_unknown: Literal['error', 'use_encoded_value'] = 'use_encoded_value', unknown_value: int = -1) -> OrdinalEncoder`**  
  Creates an `OrdinalEncoder` for ordinal features.
- **`get_standard_scaler() -> StandardScaler`**  
  Creates a `StandardScaler` (Mean = 0, Variance = 1).
- **`get_minmax_scaler() -> MinMaxScaler`**  
  Creates a `MinMaxScaler` mapping values into $[0, 1]$.
- **`get_robust_scaler() -> RobustScaler`**  
  Creates a `RobustScaler` using median and interquartile range.
- **`get_log_transformer() -> FunctionTransformer`**  
  Creates a logarithmic transformer applying $\log(1 + x)$ (`np.log1p`).
- **`get_box_cox_transformer() -> PowerTransformer`**  
  Creates a `PowerTransformer(method='box-cox')` for positive-only features.
- **`get_yeo_johnson_transformer() -> PowerTransformer`**  
  Creates a `PowerTransformer(method='yeo-johnson')` supporting negative and zero values.
- **`get_variance_threshold(threshold: float = 0.0) -> VarianceThreshold`**  
  Creates a filter to drop zero- or low-variance constant features.
- **`get_select_k_best(k: int = 10, score_func: Union[str, Callable] = 'f_regression') -> SelectKBest`**  
  Creates a univariate feature selector using `f_regression`, `f_classif`, `chi2`, or `mutual_info_classif`.
- **`get_rfe_selector(estimator: BaseEstimator, n_features_to_select: Union[int, float] = 10, step: Union[int, float] = 1) -> RFE`**  
  Creates a Recursive Feature Elimination (RFE) wrapper.
- **`get_select_from_model(estimator: BaseEstimator, threshold: Union[str, float] = 'median') -> SelectFromModel`**  
  Creates an importance-based feature selector based on model weights or tree importances.
- **`get_pca_reducer(n_components: Union[int, float, None] = 0.95) -> PCA`**  
  Creates a Principal Component Analysis dimensionality reduction transformer.
- **`get_nca_reducer(n_components: Optional[int] = None, random_state: Optional[int] = None) -> NCA`**  
  Creates a Neighborhood Components Analysis transformer.

---

### `data_handling.py` — Standalone Categorical & Target Encoders
*File Path:* [`core_recommender/data_handling.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/data_handling.py)

Standalone utilities for feature and target encoding outside pipeline wrappers.

- **`apply_one_hot_encoder(data: pd.DataFrame, drop_first: bool = False, handle_unknown_param: Literal['error', 'ignore'] = 'ignore') -> pd.DataFrame`**  
  Applies one-hot encoding returning a DataFrame with preserved indices and generated feature names.
- **`apply_ordinal_encoder(data: pd.DataFrame, categories: Union[Literal['auto'], List[List[str]], List[str]] = 'auto') -> pd.DataFrame`**  
  Applies integer ordinal encoding with support for flat or nested category order lists.
- **`apply_label_encoder_target(target_series: pd.Series) -> pd.Series`**  
  Applies scikit-learn's `LabelEncoder` to convert classification target series into integers $(0, 1, \dots)$.

---

### `profiling.py` — DataProfiler
*File Path:* [`core_recommender/profiling.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/profiling.py)

Computes statistical properties and heuristics for dataset health.

#### Class: `DataProfiler`
*Defined at:* [`profiling.py:L9`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/profiling.py#L9)

- **`__init__() -> None`**  
  Initializes `suggestions` and `profile` containers.
- **`analyze(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]`**  
  Calculates sample count, feature count, sample-to-feature ratio, sparsity ratio, normality test (Shapiro-Wilk test on sampled numeric columns), linearity score with target (`corrwith`), and triggers rule generation.
- **`_generate_rules(y: pd.Series) -> None`**  
  Evaluates heuristics:
  - Dataset size vs complexity ($n > 20{,}000$)
  - High dimensionality ($p > n$)
  - Gaussian distribution alerts
  - Linear signal strength ($|r| > 0.7$ or $< 0.2$)
  - Class imbalance alert (minority class $< 10\%$).

---

### `tuning.py` — Hyperparameter Optimization & Optuna
*File Path:* [`core_recommender/tuning.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/tuning.py)

Tuning wrappers for exhaustive grid search, randomized search, halving grid search, and Bayesian optimization.

- **`get_grid_search_tuner(estimator: BaseEstimator, param_grid: Dict[str, List[Any]], cv: Any, scoring: str, n_jobs: int = -1, verbose: int = 1) -> GridSearchCV`**  
  Returns configured `GridSearchCV`.
- **`get_random_search_tuner(estimator: BaseEstimator, param_distributions: Dict[str, Any], cv: Any, scoring: str, n_iter: int = 10, n_jobs: int = -1, verbose: int = 1, random_state: int = 42) -> RandomizedSearchCV`**  
  Returns configured `RandomizedSearchCV`.
- **`get_halving_grid_search_tuner(estimator: BaseEstimator, param_grid: Dict[str, List[Any]], cv: Any, scoring: str, factor: int = 3, n_jobs: int = -1, verbose: int = 1, random_state: int = 42) -> Any`**  
  Returns configured `HalvingGridSearchCV`.
- **`run_optuna_optimization(estimator_class: Any, param_space_func: Callable[[optuna.Trial], Dict[str, Any]], X: np.ndarray, y: np.ndarray, cv: Any, scoring: str, n_trials: int = 20, timeout: Optional[int] = None, n_jobs: int = -1, random_state: int = 42) -> BaseEstimator`**  
  Runs Bayesian optimization using Optuna's Tree-structured Parzen Estimator (TPE) sampler over $K$-fold cross-validation. Refits the best estimator on the full dataset and attaches the study to `.study_`.

---

### `evaluation.py` — Metrics & Diagnostics
*File Path:* [`core_recommender/evaluation.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/evaluation.py)

Mathematical metric evaluators and model inspection helpers.

#### Regression Metrics
- **`calculate_rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float`** — Root Mean Squared Error $\sqrt{\frac{1}{n}\sum(y-\hat{y})^2}$.
- **`calculate_mae(y_true: ArrayLike, y_pred: ArrayLike) -> float`** — Mean Absolute Error $\frac{1}{n}\sum|y-\hat{y}|$.
- **`calculate_r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float`** — Coefficient of Determination $R^2$.
- **`calculate_adjusted_r2(y_true: ArrayLike, y_pred: ArrayLike, n_samples: int, n_features: int) -> float`** — $1 - (1-R^2)\frac{n-1}{n-p-1}$.

#### Classification Metrics
- **`calculate_accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float`** — Correct predictions fraction.
- **`calculate_f1_score(y_true: ArrayLike, y_pred: ArrayLike, average: Literal['micro', 'macro', 'samples', 'weighted', 'binary'] = 'weighted') -> float`** — Weighted F1 score.
- **`calculate_roc_auc_score(y_true: ArrayLike, y_proba: ArrayLike, multi_class_strategy: Literal['raise', 'ovo', 'ovr'] = 'ovr', average: Optional[Literal['weighted', 'macro', 'micro']] = 'weighted') -> float`** — Area Under the ROC Curve.
- **`calculate_precision(y_true: ArrayLike, y_pred: ArrayLike, average: Literal['micro', 'macro', 'samples', 'weighted', 'binary'] = 'weighted') -> float`** — Precision score.
- **`calculate_log_loss(y_true: ArrayLike, y_proba: ArrayLike) -> float`** — Cross-entropy loss.
- **`calculate_precision_recall_score(y_true: ArrayLike, y_pred: ArrayLike, average: Literal['micro', 'macro', 'samples', 'weighted', 'binary'] = 'weighted') -> Tuple[float, float]`** — Computes (precision, recall).

#### Model Diagnostics
- **`get_oob_score(model_instance: Any) -> Optional[float]`** — Extracts Out-of-Bag score from ensemble models.
- **`get_tree_depth(model_instance: Any) -> Optional[int]`** — Extracts max depth of single trees or mean depth of tree ensembles.
- **`get_leaf_count(model_instance: Any) -> Optional[int]`** — Extracts leaf node count of single trees or mean count of ensembles.
- **`measure_prediction_latency(model_instance: Any, X_test: np.ndarray, n_runs: int = 100) -> float`** — Warm-up and benchmark inference latency in seconds over $n$ runs.

---

### `visualization.py` — Plotting & SHAP Explainability
*File Path:* [`core_recommender/visualization.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/visualization.py)

Thread-safe plotting using Matplotlib (`Agg` backend), Seaborn, and SHAP.

- **`_save_and_resize(fig: Figure, save_path: str, target_size: Tuple[int, int] = (800, 600)) -> None`**  
  Saves the Matplotlib figure with transparent background and resizes it via Pillow with aspect-ratio preservation.
- **`plot_correlation_heatmap(df: pd.DataFrame, target_column: str, save_path: Optional[str] = None) -> Figure`**  
  Generates correlation matrix heatmap focused on the top correlated features.
- **`plot_feature_histograms(df: pd.DataFrame, features: List[str], save_path: Optional[str] = None) -> Figure`**  
  Generates subplots showing KDE feature distribution histograms.
- **`plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, model_name: str, save_path: Optional[str] = None) -> Figure`**  
  Plots the Receiver Operating Characteristic curve against the chance diagonal.
- **`plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray, model_name: str, save_path: Optional[str] = None) -> Figure`**  
  Generates annotated heatmap of true vs predicted classes.
- **`plot_feature_importance(feature_names: List[str], importances: np.ndarray, model_name: str, top_n: int = 15, save_path: Optional[str] = None) -> Figure`**  
  Horizontal bar plot for tree Gini/gain feature importances.
- **`plot_coefficient_bar_chart(feature_names: List[str], coefficients: np.ndarray, model_name: str, is_odds_ratio: bool = False, top_n: int = 15, save_path: Optional[str] = None) -> Figure`**  
  Plots regression coefficients or odds ratios ($\exp(\beta)$).
- **`plot_shap_summary(model: Any, X: pd.DataFrame, model_name: str, save_path: str) -> None`**  
  Computes SHAP values using `shap.Explainer` and generates a global impact bar summary plot.
- **`plot_predicted_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, save_path: Optional[str] = None) -> Figure`**  
  Scatter plot with $y=x$ ideal line for regression evaluation.
- **`plot_residual_plot(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, save_path: Optional[str] = None) -> Figure`**  
  Residuals ($y - \hat{y}$) plotted against predicted values.
- **`plot_qq_plot(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, save_path: Optional[str] = None) -> Figure`**  
  Quantile-Quantile plot of residuals against a standard normal distribution.
- **`plot_precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray, model_name: str, save_path: Optional[str] = None) -> Figure`**  
  Precision-Recall curve with Average Precision (AP) score.

---

### `exceptions.py` — Centralized Exception Hierarchy
*File Path:* [`core_recommender/exceptions.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/exceptions.py)

Typed exceptions inheriting from a single root `GuideMLError`:

```
GuideMLError
├── DataValidationError
│   └── InsufficientDataError
├── ModelTrainingError
│   ├── ModelNotFittedError
│   └── ModelExportError
├── ConfigurationError
│   └── RegistryError
├── PipelineError
└── VisualisationError
```

- **`GuideMLError(message: str, **context)`** — Root class storing human-readable message and context dict.
- **`DataValidationError(message: str, column: Optional[str] = None, **context)`** — Invalid input data, missing targets, or type errors.
- **`InsufficientDataError(message: str, **context)`** — Insufficient samples for CV or empty DataFrames.
- **`ModelTrainingError(message: str, model_name: Optional[str] = None, **context)`** — Convergence or estimator fit failures.
- **`ModelNotFittedError(message: str, **context)`** — Method called prior to `fit()`.
- **`ModelExportError(message: str, **context)`** — Joblib serialization failure.
- **`ConfigurationError(message: str, **context)`** — Invalid hyperparameter or task name.
- **`RegistryError(message: str, **context)`** — Registry decorator or model lookup error.
- **`PipelineError(message: str, **context)`** — Fatal overall pipeline failure.
- **`VisualisationError(message: str, **context)`** — Plot generation or file write failure.

---

### `knowledge_base.py` — Domain Knowledge & Storytelling
*File Path:* [`core_recommender/knowledge_base.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/knowledge_base.py)

Contains the `MODEL_KNOWLEDGE` dictionary mapping model names (`"KNN"`, `"Random Forest"`, `"Decision Tree"`, `"SVM"`, `"Naive Bayes"`, `"Logistic Regression"`, `"Linear Regression"`) to:
- `title`: Model title
- `story`: Intuitive analogy explaining how the model thinks
- `how_it_works`: Algorithmic summary
- `pros`: List of key strengths
- `cons`: List of key limitations
- `best_for`: Ideal dataset characteristics.

---

### `logger.py` — Logging Infrastructure
*File Path:* [`core_recommender/logger.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/logger.py)

- **`get_logger(name: str, level: Optional[int] = None, log_to_file: bool = True) -> logging.Logger`**  
  Factory creating standard console and rotating file handlers (`logs/guideml.log`, `logs/error.log`).
- **`set_log_level(level: int) -> None`**  
  Updates global logging level.
- **`class ProgressLogHandler(logging.Handler)`**  
  Custom log handler that extracts `record.progress_percent` and invokes a progress callback.
- **`log_progress(logger: logging.Logger, percent: int, message: str) -> None`**  
  Emits a structured progress log record with custom attributes.

---

# 3. `core_recommender/modeling/` (Model Architecture & Registry)

### `base_model.py` — BaseModel (Abstract Base Class)
*File Path:* [`core_recommender/modeling/base_model.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/base_model.py)

#### Class: `BaseModel(ABC)`
*Defined at:* [`base_model.py:L17`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/base_model.py#L17)

- **`__init__(name: str, config: Dict[str, Any], **kwargs) -> None`**  
  Stores model name, configuration dict, and initializes `self.model`, `self.best_estimator`, and `self.metrics`.
- **`preprocess(X: pd.DataFrame, y: Optional[pd.Series] = None) -> Any`** *(abstract)*  
  Builds and fits feature transformers specifically for this algorithm.
- **`fit(X_train: Union[pd.DataFrame, np.ndarray], y_train: np.ndarray) -> None`** *(abstract)*  
  Executes training and hyperparameter search on training data.
- **`calculate_metrics(X_test: Union[pd.DataFrame, np.ndarray], y_test: np.ndarray) -> Dict[str, float]`** *(abstract)*  
  Evaluates the trained model on test data and returns a metric score dictionary.
- **`get_diagnostic_data(X_test: Union[pd.DataFrame, np.ndarray], y_test: np.ndarray) -> Dict[str, Any]`** *(abstract)*  
  Extracts prediction arrays, probabilities, and evaluation artifacts for visualization.
- **`get_tailored_diagnostics() -> Dict[str, Any]`** *(optional hook)*  
  Returns model-specific details (tree depth, support vectors, coefficients, OOB scores).
- **`get_parameter_descriptions() -> Dict[str, Dict[str, str]]`** *(optional hook)*  
  Returns descriptions of tuned hyperparameters.
- **`export(filepath: str) -> None`** *(concrete)*  
  Serializes the fitted model pipeline to a `.pkl` file via `joblib.dump`.

---

### `registry.py` — Plugin Model Registry
*File Path:* [`core_recommender/modeling/registry.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/registry.py)

- **`register_model(task: str)`**  
  Class decorator registering a model class into `_REGISTRY['classification']` or `_REGISTRY['regression']` (or `'both'`).
- **`get_registered_models(task: str) -> List[Type[BaseModel]]`**  
  Returns all registered model classes supporting the specified task.
- **`clear_registry() -> None`**  
  Clears the registry (used in unit tests).

---

### Concrete Model Implementations

| File | Class | Supported Tasks | Preprocessing & Tuning Strategy |
|---|---|---|---|
| [`decision_trees.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/decision_trees.py) | **`DecisionTreeModel`** | Classification & Regression | Median imputation, OneHot/Ordinal encoding, Variance/SelectKBest selection; tuned via `RandomizedSearchCV`. Extracts DOT graphviz data and tree depths. |
| [`knn.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/knn.py) | **`KNNModel`** | Classification & Regression | Median imputation, OneHot encoding, MinMax/Standard scaling, PCA/NCA dimensionality reduction; tuned via `optuna` (TPE). |
| [`linear_regression.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/linear_regression.py) | **`LinearRegressionModel`** | Regression | ElasticNet estimator ($L_1 + L_2$ penalty). Box-Cox/Yeo-Johnson/Log transforms, Standard/Robust scaling; tuned via `GridSearchCV`. |
| [`logistic_regression.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/logistic_regression.py) | **`LogisticRegressionModel`** | Classification | Balanced class weight, SAGA solver ($L_1, L_2, \text{ElasticNet}$). Standard scaling, RFE/Model-based selection; tuned via `GridSearchCV`. |
| [`naive_bayes.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/naive_bayes.py) | **`NaiveBayesModel`** | Classification | Supports GaussianNB (with Yeo-Johnson + variance smoothing tuning) and MultinomialNB (with MinMax scaling + alpha smoothing tuning). |
| [`pca.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/pca.py) | **`PCAModel`** | Unsupervised | Mean imputation + Standard scaling + PCA component variance decomposition. |
| [`random_forest.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/random_forest.py) | **`RandomForestModel`** | Classification & Regression | Tree ensemble with balanced subsample weights, OOB scoring, Gini/Permutation importances; tuned via `optuna` (TPE). |
| [`svms.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/core_recommender/modeling/svms.py) | **`SVMModel`** | Classification & Regression | SVC (with probability calibration) and SVR. Standard/MinMax scaling, PCA reduction, linear/RBF/polynomial kernels; tuned via `optuna` (TPE). |

Each concrete class implements the complete `BaseModel` contract:
- `__init__(is_classification: bool, config: Dict[str, Any])`
- `preprocess(X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray, ColumnTransformer]`
- `fit(X_train: pd.DataFrame, y_train: np.ndarray) -> None`
- `calculate_metrics(X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, float]`
- `get_diagnostic_data(X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]`
- `get_tailored_diagnostics() -> Dict[str, Any]`
- `get_parameter_descriptions() -> Dict[str, Dict[str, str]]`

---

# 4. `interface/` (Web Application & Concurrency)

### `job_manager.py` — Threaded Background Job Manager
*File Path:* [`interface/job_manager.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/interface/job_manager.py)

#### Class: `JobManager`
*Defined at:* [`job_manager.py:L25`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/interface/job_manager.py#L25)

- **`__init__(max_stored_jobs: int = 30, job_timeout_seconds: Optional[int] = None)`**  
  Initializes thread locks, job dictionaries, and timeout limits (default: 1800 seconds).
- **`start_job(filepath: str, target_column: str, selected_models: Optional[List[str]], image_folder: str, model_folder: str) -> str`**  
  Spawns a background daemon thread running `_run_pipeline_worker` and returns a UUID4 `job_id`.
- **`get_job(job_id: str) -> Optional[Dict[str, Any]]`**  
  Thread-safe retrieval of job progress and status records.
- **`_update_job(job_id: str, **kwargs)`**  
  Thread-safe updates to job state dictionaries.
- **`_run_pipeline_worker(job_id: str, filepath: str, target_column: str, selected_models: Optional[List[str]], image_folder: str, model_folder: str)`**  
  Thread worker routine: loads CSV, generates EDA plots (heatmap, histograms), instantiates `ModelExecutor`, executes training, generates diagnostics plots (ROC, confusion matrix, residuals, feature importance), exports `best_model.pkl`, and updates job state.

---

### `app.py` — Flask Web Server & API Endpoints
*File Path:* [`interface/app.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/interface/app.py)

Flask routes and application configuration:

- **`GET /` (`home()`)**  
  Renders upload and configuration view (`templates/index.html`).
- **`POST /process` (`process()`)**  
  Validates uploaded CSV (format, file size $\le 50\text{ MB}$), extracts target column and selected models, dispatches background job via `job_manager.start_job`, and immediately returns HTTP `202 Accepted` with JSON `{job_id, status: 'started'}`.
- **`GET /job_status/<job_id>` (`job_status(job_id: str)`)**  
  Returns JSON status payload `{job_id, status, progress, step, error}` for frontend polling.
- **`GET /dashboard` (`dashboard()`)**  
  Reads completed job results from `job_manager` or `RESULT_STORE` and renders the rich dashboard view (`templates/dashboard.html`).
- **`GET /download_model` (`download_model()`)**  
  Serves the exported `best_model.pkl` file as a download attachment.
- **`GET /docs` (`docs()`)**  
  Converts `docs/docs.md` to HTML using Python's `markdown` library and renders `templates/docs.html`.

---

### `cli.py` — Command-Line Interface
*File Path:* [`interface/cli.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/interface/cli.py)

- **`main()`**  
  Parses command line arguments (`--port`, `--host`, `--no-browser`), launches the local Flask application server, and auto-opens the browser in a separate thread.

---

# 5. `uml_generator/` & Utility Scripts

### `pack_code.py`
*File Path:* [`pack_code.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/pack_code.py)

Utility script to bundle Python and HTML files into a single structured text dump (`packed_code.txt`), ignoring `__pycache__`, virtual environments, and data directories.

### `uml_generator/generate_uml.py`
*File Path:* [`uml_generator/generate_uml.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/uml_generator/generate_uml.py)

- **`parse_python_file(file_path: str) -> Dict[str, Any]`** — Uses Python `ast` to parse classes, inheritance, docstrings, and methods.
- **`generate_plantuml_class_diagram(package_dir: str, output_path: str)`** — Emits PlantUML `.puml` class diagrams.
- **`generate_plantuml_sequence_diagram(output_path: str)`** — Emits PlantUML sequence diagrams for the AutoML lifecycle.
- **`render_plantuml_local(puml_file: str, jar_path: str = "plantuml.jar")`** — Invokes local PlantUML Java renderer.
- **`main()`** — CLI driver for diagram generation.

### `uml_generator/render_existing_puml.py`
*File Path:* [`uml_generator/render_existing_puml.py`](file:///c:/Users/SAI%20VENKAT%20TEJA%20S/Desktop/Folder1/uml_generator/render_existing_puml.py)

- **`render_puml_file(puml_path: str, jar_path: str = "plantuml.jar")`** — Renders pre-existing `.puml` diagram files into `.png` images.
