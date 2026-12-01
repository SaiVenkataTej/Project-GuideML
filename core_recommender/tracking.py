"""
MLflow Experiment Tracking — core_recommender/tracking.py

Provides a thread-safe MLflowTracker built on MlflowClient so concurrent
background jobs can log parent experiment runs, nested candidate model runs,
hyperparameters, evaluation metrics, diagnostic plots, and sklearn pipelines
without global active-run race conditions.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from core_recommender.logger import get_logger
from core_recommender.storage import to_json_safe

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MLFLOW_DB = PROJECT_ROOT / "instance" / "mlflow.db"
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "instance" / "mlartifacts"

_INVALID_METRIC_CHARS = re.compile(r"[^A-Za-z0-9_\-. :/]")


def get_mlflow_tracking_uri(tracking_uri: Optional[str] = None) -> str:
    """Resolve MLflow tracking URI from argument, environment, or local SQLite store."""
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    DEFAULT_MLFLOW_DB.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_MLFLOW_DB.as_posix()}"


def is_mlflow_enabled(flag: Optional[bool] = None) -> bool:
    """Determine whether MLflow logging is enabled via explicit flag or env var."""
    if flag is not None:
        return bool(flag)
    raw = os.environ.get("GUIDEML_MLFLOW_ENABLED")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    if os.environ.get("RENDER"):
        return False
    return True


def sanitize_metric_name(name: str) -> str:
    """Convert display metric names (e.g., 'Prediction Latency (s)') into MLflow-safe names."""
    cleaned = _INVALID_METRIC_CHARS.sub("", str(name)).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or "metric"


class MLflowTracker:
    """Thread-safe MLflow logger using MlflowClient (zero shared active-run state)."""

    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        experiment_name: str = "GuideML",
        enabled: Optional[bool] = None,
    ) -> None:
        self.tracking_uri = get_mlflow_tracking_uri(tracking_uri)
        self.experiment_name = experiment_name
        self.enabled = is_mlflow_enabled(enabled)

    def log_job_run(
        self,
        job_id: str,
        results: Dict[str, Any],
        candidate_results: Optional[List[Dict[str, Any]]] = None,
        artifact_dir: Optional[str] = None,
        model_path: Optional[str] = None,
        dataset_filename: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Log a complete AutoML job as a parent MLflow run with nested child runs per model."""
        if not self.enabled:
            logger.debug("MLflow tracking disabled; skipping run logging.")
            return None

        try:
            import mlflow
            import mlflow.sklearn
            from mlflow.tracking import MlflowClient
        except ImportError:
            logger.warning("mlflow package not installed; skipping MLflow experiment logging.")
            return None

        try:
            client = MlflowClient(tracking_uri=self.tracking_uri)
            exp_id = self._ensure_experiment(client, self.experiment_name)

            config = results.get("config") or {}
            fingerprint = results.get("dataset_fingerprint") or {}
            best_model = results.get("best_model") or {}
            task_type = results.get("task_type") or "unknown"

            parent_tags = {
                "guideml.job_id": job_id,
                "guideml.task_type": str(task_type),
                "guideml.config_hash": str(results.get("config_hash") or ""),
                "guideml.dataset_sha256": str(fingerprint.get("sha256") or ""),
                "guideml.best_model": str(best_model.get("name") or ""),
            }
            if dataset_filename:
                parent_tags["guideml.dataset_filename"] = str(dataset_filename)

            parent_run = client.create_run(
                experiment_id=exp_id,
                run_name=f"guideml-{job_id[:8]}",
                tags=parent_tags,
            )
            parent_run_id = parent_run.info.run_id

            # Log experiment config and dataset summary parameters on parent run
            self._log_params_safe(
                client,
                parent_run_id,
                {
                    "target_column": config.get("target_column"),
                    "task_type": task_type,
                    "test_size": config.get("test_size"),
                    "random_state": config.get("random_state"),
                    "cv_folds": config.get("cv_folds"),
                    "n_trials": config.get("n_trials"),
                    "leakage_threshold": config.get("leakage_threshold"),
                    "n_rows": fingerprint.get("n_rows"),
                    "n_cols": fingerprint.get("n_cols"),
                    "dropped_leaky_features": results.get("dropped_leaky_features", 0),
                },
            )

            best_metrics = best_model.get("metrics") or {}
            primary_key = "F1 Score" if task_type == "classification" else "RMSE"
            parent_metrics: Dict[str, float] = {
                "total_time_sec": float(results.get("total_time") or 0.0),
                "n_models_evaluated": float(len(results.get("leaderboard") or [])),
            }
            if primary_key in best_metrics and best_metrics[primary_key] is not None:
                parent_metrics[f"best_{sanitize_metric_name(primary_key)}"] = float(best_metrics[primary_key])
            self._log_metrics_safe(client, parent_run_id, parent_metrics)

            # Log nested child runs for every candidate model
            child_run_ids: Dict[str, str] = {}
            entries = candidate_results if candidate_results is not None else results.get("leaderboard", [])
            best_name = best_model.get("name")

            for entry in entries:
                model_name = entry.get("model_name") or entry.get("name") or "unknown_model"
                status = entry.get("status", "unknown")
                is_best = (model_name == best_name and status == "success")

                child_run = client.create_run(
                    experiment_id=exp_id,
                    run_name=model_name,
                    tags={
                        "mlflow.parentRunId": parent_run_id,
                        "guideml.job_id": job_id,
                        "guideml.is_best": str(is_best).lower(),
                        "guideml.status": str(status),
                    },
                )
                child_id = child_run.info.run_id
                child_run_ids[model_name] = child_id

                self._log_params_safe(client, child_id, entry.get("best_params") or {})

                metrics_payload = dict(entry.get("metrics") or {})
                if entry.get("duration_sec") is not None:
                    metrics_payload["duration_sec"] = entry["duration_sec"]
                self._log_metrics_safe(client, child_id, metrics_payload)

                model_inst = entry.get("model_instance")
                if status == "success" and model_inst is not None and getattr(model_inst, "best_estimator", None) is not None:
                    self._log_sklearn_pipeline(client, child_id, model_inst.best_estimator, mlflow.sklearn)

                client.set_terminated(child_id, status="FINISHED" if status == "success" else "FAILED")

            # Log config snapshot & artifact files on the parent run
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_path = Path(tmpdir) / "experiment_config.json"
                cfg_path.write_text(json.dumps(to_json_safe(config), indent=2), encoding="utf-8")
                client.log_artifact(parent_run_id, str(cfg_path))

            if artifact_dir and os.path.isdir(artifact_dir):
                for fname in sorted(os.listdir(artifact_dir)):
                    fpath = os.path.join(artifact_dir, fname)
                    if os.path.isfile(fpath) and fname.endswith((".png", ".json")):
                        client.log_artifact(parent_run_id, fpath, artifact_path="visualizations")

            if model_path and os.path.isfile(model_path):
                client.log_artifact(parent_run_id, model_path, artifact_path="exported_model")

            client.set_terminated(parent_run_id, status="FINISHED")
            logger.info(f"📈 Logged job {job_id} to MLflow (experiment={exp_id}, parent_run={parent_run_id})")
            return {
                "experiment_id": exp_id,
                "parent_run_id": parent_run_id,
                "child_run_ids": child_run_ids,
            }
        except Exception as exc:
            logger.warning(f"⚠️ MLflow logging failed for job {job_id}: {exc}", exc_info=True)
            return None

    def _ensure_experiment(self, client: Any, name: str) -> str:
        exp = client.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        if self.tracking_uri.startswith("sqlite:///"):
            db_part = self.tracking_uri[len("sqlite:///"):]
            if db_part and db_part != ":memory:":
                artifact_dir = Path(db_part).resolve().parent / "mlartifacts"
            else:
                artifact_dir = DEFAULT_ARTIFACT_ROOT
            artifact_dir.mkdir(parents=True, exist_ok=True)
            return client.create_experiment(name, artifact_location=artifact_dir.as_uri())
        return client.create_experiment(name)

    @staticmethod
    def _log_params_safe(client: Any, run_id: str, params: Dict[str, Any]) -> None:
        for k, v in params.items():
            if v is None:
                continue
            key = sanitize_metric_name(str(k))[:250]
            val = str(v)[:500]
            try:
                client.log_param(run_id, key, val)
            except Exception as exc:
                logger.debug(f"Skipping MLflow param {key}: {exc}")

    @staticmethod
    def _log_metrics_safe(client: Any, run_id: str, metrics: Dict[str, Any]) -> None:
        for k, v in metrics.items():
            if v is None or isinstance(v, bool):
                continue
            try:
                num = float(v)
            except (TypeError, ValueError):
                continue
            if math.isnan(num) or math.isinf(num):
                continue
            key = sanitize_metric_name(str(k))[:250]
            try:
                client.log_metric(run_id, key, num)
            except Exception as exc:
                logger.debug(f"Skipping MLflow metric {key}: {exc}")

    @staticmethod
    def _log_sklearn_pipeline(client: Any, run_id: str, estimator: Any, mlflow_sklearn: Any) -> None:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                model_dir = os.path.join(tmpdir, "model")
                fmt = getattr(mlflow_sklearn, "SERIALIZATION_FORMAT_CLOUDPICKLE", "cloudpickle")
                mlflow_sklearn.save_model(
                    sk_model=estimator,
                    path=model_dir,
                    serialization_format=fmt,
                )
                client.log_artifacts(run_id, model_dir, artifact_path="model")
        except Exception as exc:
            logger.warning(f"Skipping MLflow sklearn model serialization for run {run_id}: {exc}")
