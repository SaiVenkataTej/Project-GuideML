"""
Job Manager Module
==================
Manages non-blocking background execution of the AutoML pipeline with:
- Bounded ThreadPoolExecutor concurrency
- Per-job isolated artifact workspaces (no shared PNG/PKL clobbering)
- Cooperative cancellation & timeout watchdogs
- SQL persistence & crash recovery via ExperimentRepository
- MLflow experiment/child-run logging via MLflowTracker
- TTL-based artifact cleanup
"""

from __future__ import annotations

import gc
import os
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core_recommender.config import ExperimentConfig, compute_dataset_fingerprint
from core_recommender.exceptions import DataValidationError, GuideMLError, JobCancelledError
from core_recommender.execution import ModelExecutor
from core_recommender.logger import get_logger
from core_recommender.storage import ExperimentRepository, sanitize_summary_for_storage
from core_recommender.tracking import MLflowTracker

logger = get_logger(__name__)

TERMINAL_STATUSES = ("completed", "failed", "cancelled", "timed_out")


class JobManager:
    """Thread-safe, SQL-backed manager for background AutoML execution jobs."""

    def __init__(
        self,
        max_stored_jobs: int = 5,
        job_timeout_seconds: Optional[int] = None,
        max_workers: Optional[int] = None,
        artifact_ttl_seconds: Optional[int] = None,
        repository: Optional[ExperimentRepository] = None,
        tracker: Optional[MLflowTracker] = None,
    ) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._futures: Dict[str, Future] = {}
        self._lock = threading.Lock()

        self.max_stored_jobs = max_stored_jobs
        self.job_timeout_seconds = (
            job_timeout_seconds
            if job_timeout_seconds is not None
            else int(os.environ.get("GUIDEML_JOB_TIMEOUT", 1800))
        )
        default_workers = 1 if os.environ.get("RENDER") else 2
        self.max_workers = (
            max_workers
            if max_workers is not None
            else max(1, int(os.environ.get("GUIDEML_MAX_WORKERS", default_workers)))
        )
        self.artifact_ttl_seconds = (
            artifact_ttl_seconds
            if artifact_ttl_seconds is not None
            else int(os.environ.get("GUIDEML_ARTIFACT_TTL_SECONDS", 86400))
        )

        self.repository = repository or ExperimentRepository()
        self.tracker = tracker or MLflowTracker()
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="guideml-job",
        )

        # Recover any jobs stranded in queued/running state from a prior crash
        try:
            recovered = self.repository.mark_stale_jobs_failed()
            if recovered:
                logger.warning(f"🛠️ Recovered {recovered} stale job(s) left active from a prior server session.")
        except Exception as exc:
            logger.warning(f"Could not perform startup stale-job recovery: {exc}")

    def start_job(
        self,
        filepath: str,
        target_column: str,
        selected_models: Optional[List[str]],
        image_folder: str,
        model_folder: str,
        experiment_config: Optional[ExperimentConfig] = None,
        dataset_filename: Optional[str] = None,
        job_root_dir: Optional[str] = None,
    ) -> str:
        """Queue a new AutoML pipeline job in an isolated workspace and bounded worker pool."""
        job_id = str(uuid.uuid4())
        exp_config = experiment_config or ExperimentConfig(
            target_column=target_column,
            selected_models=selected_models,
        )

        # Per-job isolated directory prevents concurrent runs from overwriting plots or models
        base_jobs_dir = job_root_dir or os.path.join(os.path.dirname(os.path.abspath(image_folder)), "jobs")
        job_artifact_dir = os.path.join(base_jobs_dir, job_id)
        job_image_dir = os.path.join(job_artifact_dir, "images")
        job_model_path = os.path.join(job_artifact_dir, "best_model.pkl")
        os.makedirs(job_image_dir, exist_ok=True)

        cancel_event = threading.Event()
        now = time.time()

        job_record: Dict[str, Any] = {
            "id": job_id,
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "current_step": "Queued for execution...",
            "results": None,
            "error": None,
            "dataset_filename": dataset_filename or os.path.basename(filepath),
            "target_column": exp_config.target_column,
            "config": exp_config.to_dict(),
            "config_hash": exp_config.config_hash(),
            "artifact_dir": job_artifact_dir,
            "image_dir": job_image_dir,
            "model_path": None,
            "mlflow_experiment_id": None,
            "mlflow_run_id": None,
            "start_time": now,
            "created_at": now,
            "started_at": None,
            "end_time": None,
        }

        self.repository.create_job(
            job_id=job_id,
            target_column=exp_config.target_column,
            status="queued",
            progress=5,
            current_step="Queued for execution...",
            dataset_filename=job_record["dataset_filename"],
            config_dict=exp_config.to_dict(),
            config_hash=exp_config.config_hash(),
            artifact_dir=job_artifact_dir,
        )

        with self._lock:
            if len(self._jobs) >= self.max_stored_jobs:
                oldest_job_id = next(iter(self._jobs))
                del self._jobs[oldest_job_id]
                self._cancel_events.pop(oldest_job_id, None)
                self._futures.pop(oldest_job_id, None)

            self._jobs[job_id] = job_record
            self._cancel_events[job_id] = cancel_event
            future = self._executor.submit(
                self._run_pipeline_worker,
                job_id,
                filepath,
                exp_config,
                job_artifact_dir,
                job_image_dir,
                job_model_path,
                cancel_event,
                job_record["dataset_filename"],
            )
            self._futures[job_id] = future

        logger.info(f"🚀 Queued background job {job_id} for target '{exp_config.target_column}'")
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a job record from in-memory cache or fall back to SQL storage."""
        with self._lock:
            cached = self._jobs.get(job_id)
            if cached is not None:
                return dict(cached)

        persisted = self.repository.get_job(job_id)
        if persisted is not None and persisted.get("artifact_dir"):
            persisted["image_dir"] = os.path.join(persisted["artifact_dir"], "images")
        return persisted

    def list_jobs(self, limit: int = 25, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return recent experiment jobs from SQL storage."""
        return self.repository.list_jobs(limit=limit, status=status)

    def cancel_job(self, job_id: str) -> Tuple[bool, str]:
        """Request cooperative cancellation of a queued or running job."""
        with self._lock:
            job = self._jobs.get(job_id)
            cancel_event = self._cancel_events.get(job_id)
            future = self._futures.get(job_id)

        if job is None:
            persisted = self.repository.get_job(job_id)
            if persisted is None:
                return False, "not_found"
            return False, persisted["status"]

        if job["status"] in TERMINAL_STATUSES:
            return False, job["status"]

        if cancel_event is not None:
            cancel_event.set()

        if future is not None and future.cancel():
            now = time.time()
            self._update_job(
                job_id,
                status="cancelled",
                error="Job cancelled before execution started.",
                current_step="Cancelled by user.",
                end_time=now,
                completed_at=now,
            )
            return True, "cancelled"

        self._update_job(job_id, current_step="Cancellation requested...")
        return True, "cancelling"

    def cleanup_expired_jobs(self, max_age_seconds: Optional[int] = None) -> int:
        """Delete expired per-job artifact directories from disk while preserving SQL metadata."""
        ttl = self.artifact_ttl_seconds if max_age_seconds is None else max_age_seconds
        if ttl <= 0:
            return 0
        cutoff = time.time() - ttl
        expired = self.repository.list_expired_artifact_jobs(cutoff)
        cleaned_count = 0
        for job in expired:
            art_dir = job.get("artifact_dir")
            if art_dir and os.path.isdir(art_dir):
                shutil.rmtree(art_dir, ignore_errors=True)
            self.repository.mark_artifacts_cleaned(job["job_id"])
            cleaned_count += 1
        return cleaned_count

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully shut down the worker pool and database connection."""
        self._executor.shutdown(wait=wait)
        self.repository.close()

    def _update_job(self, job_id: str, **kwargs: Any) -> None:
        """Update job state in both the in-memory cache and SQL repository."""
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)
        try:
            self.repository.update_job(job_id, **kwargs)
        except Exception as exc:
            logger.debug(f"Non-fatal SQL status update error for job {job_id}: {exc}")

    def _run_pipeline_worker(
        self,
        job_id: str,
        filepath: str,
        exp_config: ExperimentConfig,
        job_artifact_dir: str,
        job_image_dir: str,
        job_model_path: str,
        cancel_event: threading.Event,
        dataset_filename: str,
    ) -> None:
        """Worker executing in the bounded thread pool."""
        start_time = time.time()

        def check_cancelled() -> None:
            if cancel_event.is_set():
                raise JobCancelledError("Pipeline execution was cancelled by user.")

        def progress_callback(progress_pct: int, message: str) -> None:
            check_cancelled()
            if (time.time() - start_time) > self.job_timeout_seconds:
                raise TimeoutError(
                    f"Job exceeded maximum processing limit of {self.job_timeout_seconds} seconds."
                )
            self._update_job(job_id, progress=progress_pct, current_step=message)

        try:
            check_cancelled()
            self._update_job(
                job_id,
                status="running",
                progress=8,
                current_step="Initializing pipeline & loading data...",
                started_at=start_time,
            )

            # Opportunistically clean expired artifacts from older jobs
            try:
                self.cleanup_expired_jobs()
            except Exception as cleanup_exc:
                logger.debug(f"TTL artifact cleanup skipped: {cleanup_exc}")

            # Save reproducible experiment configuration snapshot
            config_file = os.path.join(job_artifact_dir, "experiment_config.json")
            with open(config_file, "w", encoding="utf-8") as cfg_fh:
                cfg_fh.write(exp_config.to_json())

            # 1. Load and clean DataFrame
            self._update_job(job_id, progress=10, current_step="Ingesting dataset...")
            df = pd.read_csv(filepath)
            df.columns = df.columns.str.strip()
            target_column = exp_config.target_column.strip()

            if target_column not in df.columns:
                raise DataValidationError(
                    f"Target column '{target_column}' not found in dataset.",
                    column=target_column,
                )

            fingerprint = compute_dataset_fingerprint(df=df, filepath=filepath)
            self._update_job(
                job_id,
                dataset_sha256=fingerprint["sha256"],
                n_rows=fingerprint["n_rows"],
                n_cols=fingerprint["n_cols"],
            )

            check_cancelled()

            # 2. EDA visual generation into isolated job directory
            self._update_job(job_id, progress=15, current_step="Generating feature correlation & histograms...")
            from core_recommender.visualization import (
                plot_coefficient_bar_chart,
                plot_confusion_matrix,
                plot_correlation_heatmap,
                plot_feature_histograms,
                plot_feature_importance,
                plot_predicted_vs_actual,
                plot_residual_plot,
                plot_roc_curve,
            )

            heatmap_path = os.path.join(job_image_dir, "heatmap.png")
            plot_correlation_heatmap(df, target_column, save_path=heatmap_path)

            hist_path = os.path.join(job_image_dir, "histograms.png")
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            if target_column in numeric_cols:
                numeric_cols.remove(target_column)
            if numeric_cols:
                plot_feature_histograms(df, numeric_cols[:6], save_path=hist_path)

            check_cancelled()

            # 3. ModelExecutor setup & run
            self._update_job(job_id, progress=20, current_step="Configuring model architectures...")
            executor = ModelExecutor(config=exp_config)
            shap_path = os.path.join(job_image_dir, "shap_summary.png")

            results = executor.run(
                df,
                target_column,
                include_models=exp_config.selected_models,
                progress_callback=progress_callback,
                shap_output_path=shap_path,
                config=exp_config,
                cancel_event=cancel_event,
            )

            check_cancelled()

            # 4. Generate diagnostics plots into isolated job directory
            self._update_job(job_id, progress=92, current_step="Rendering model diagnostic charts...")
            task_type = results["task_type"]
            best_model_data = results["best_model"]
            diagnostics = best_model_data["diagnostics"]

            if task_type == "classification":
                n_classes = len(np.unique(diagnostics.get("y_true", []))) if "y_true" in diagnostics else 0
                if "y_proba" in diagnostics and diagnostics["y_proba"] is not None and n_classes == 2:
                    plot_roc_curve(
                        np.asarray(diagnostics["y_true"]),
                        np.asarray(diagnostics["y_proba"]),
                        best_model_data["name"],
                        save_path=os.path.join(job_image_dir, "roc_curve.png"),
                    )

                if "y_pred" in diagnostics:
                    classes = results.get("classes")
                    if classes is None:
                        classes = np.unique(diagnostics["y_true"]).astype(str)
                    plot_confusion_matrix(
                        np.asarray(diagnostics["y_true"]),
                        np.asarray(diagnostics["y_pred"]),
                        np.asarray(classes),
                        best_model_data["name"],
                        save_path=os.path.join(job_image_dir, "confusion_matrix.png"),
                    )
            else:
                if "y_pred" in diagnostics:
                    plot_predicted_vs_actual(
                        np.asarray(diagnostics["y_true"]),
                        np.asarray(diagnostics["y_pred"]),
                        best_model_data["name"],
                        save_path=os.path.join(job_image_dir, "predicted_vs_actual.png"),
                    )
                    plot_residual_plot(
                        np.asarray(diagnostics["y_true"]),
                        np.asarray(diagnostics["y_pred"]),
                        best_model_data["name"],
                        save_path=os.path.join(job_image_dir, "residuals.png"),
                    )

            tailored = best_model_data.get("tailored_diagnostics", {})
            feature_names = best_model_data.get("feature_names", [])

            if "feature_importances_mdi" in tailored or "feature_importances" in tailored:
                importances = tailored.get("feature_importances_mdi") or tailored.get("feature_importances", [])
                if importances and len(feature_names) == len(importances):
                    plot_feature_importance(
                        feature_names,
                        importances,
                        best_model_data["name"],
                        save_path=os.path.join(job_image_dir, "feature_importance.png"),
                    )
            elif "coefficients" in tailored:
                coefs = tailored["coefficients"]
                if coefs and len(feature_names) == len(coefs):
                    plot_coefficient_bar_chart(
                        feature_names,
                        coefs,
                        best_model_data["name"],
                        save_path=os.path.join(job_image_dir, "coefficients.png"),
                    )

            # 5. Export best model artifact into isolated job directory
            self._update_job(job_id, progress=96, current_step="Exporting best model artifact...")
            exported_model_path: Optional[str] = None
            if executor.best_model_instance:
                executor.best_model_instance.export(job_model_path)
                exported_model_path = job_model_path

            # 6. Log experiment and nested runs to MLflow
            mlflow_info: Optional[Dict[str, Any]] = None
            if exp_config.enable_mlflow and self.tracker.enabled:
                self._update_job(job_id, progress=98, current_step="Logging experiment to MLflow...")
                tracker = (
                    self.tracker
                    if exp_config.mlflow_experiment_name == self.tracker.experiment_name
                    else MLflowTracker(
                        tracking_uri=self.tracker.tracking_uri,
                        experiment_name=exp_config.mlflow_experiment_name,
                        enabled=True,
                    )
                )
                mlflow_info = tracker.log_job_run(
                    job_id=job_id,
                    results=results,
                    candidate_results=executor.results,
                    artifact_dir=job_image_dir,
                    model_path=exported_model_path,
                    dataset_filename=dataset_filename,
                )

            # 7. Persist final results & leaderboard to SQL and update memory cache
            sanitized_results = sanitize_summary_for_storage(results)
            self.repository.save_run_results(
                job_id=job_id,
                results=results,
                artifact_dir=job_artifact_dir,
                model_path=exported_model_path,
                mlflow_info=mlflow_info,
            )

            end_ts = time.time()
            persisted_job = self.repository.get_job(job_id)
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].update(
                        {
                            "status": "completed",
                            "progress": 100,
                            "current_step": "Pipeline execution complete.",
                            "results": sanitized_results,
                            "task_type": results.get("task_type"),
                            "best_model_name": results.get("best_model", {}).get("name"),
                            "model_path": exported_model_path,
                            "mlflow_experiment_id": (mlflow_info or {}).get("experiment_id"),
                            "mlflow_run_id": (mlflow_info or {}).get("parent_run_id"),
                            "model_runs": (persisted_job or {}).get("model_runs", []),
                            "end_time": end_ts,
                            "completed_at": end_ts,
                        }
                    )

            logger.info(f"✅ Job {job_id} completed successfully in {end_ts - start_time:.2f}s")

        except JobCancelledError as e:
            logger.info(f"🛑 Job {job_id} cancelled: {e}")
            now = time.time()
            self._update_job(
                job_id,
                status="cancelled",
                error=str(e),
                current_step="Cancelled by user.",
                end_time=now,
                completed_at=now,
            )
        except TimeoutError as e:
            logger.warning(f"⏱️ Job {job_id} timed out: {e}")
            now = time.time()
            self._update_job(
                job_id,
                status="timed_out",
                error=str(e),
                current_step=f"Timed out: {str(e)}",
                end_time=now,
                completed_at=now,
            )
        except (GuideMLError, DataValidationError) as e:
            logger.warning(f"⚠️ Job {job_id} failed with expected error: {e}")
            now = time.time()
            self._update_job(
                job_id,
                status="failed",
                error=str(e),
                current_step=f"Failed: {str(e)}",
                end_time=now,
                completed_at=now,
            )
        except Exception as e:
            err_msg = traceback.format_exc()
            logger.error(f"❌ Job {job_id} encountered unhandled exception:\n{err_msg}")
            now = time.time()
            self._update_job(
                job_id,
                status="failed",
                error=f"Unexpected pipeline error: {str(e)}",
                current_step=f"Failed: {str(e)}",
                end_time=now,
                completed_at=now,
            )
        finally:
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
            except Exception as clean_err:
                logger.debug(f"Could not remove temp upload {filepath}: {clean_err}")
            gc.collect()


# Global singleton instance
job_manager = JobManager()
