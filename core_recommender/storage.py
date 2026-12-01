"""
SQL Persistence Layer — core_recommender/storage.py

Provides SQLAlchemy 2.0 ORM models and a thread-safe ExperimentRepository for
persisting job status, reproducible experiment configurations, ranked model runs,
and pipeline execution logs.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    event,
    select,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from core_recommender.exceptions import StorageError
from core_recommender.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "instance" / "guideml.db"


def get_database_url(database_url: Optional[str] = None) -> str:
    """Resolve database URL from argument, environment, or default local SQLite path."""
    url = (
        database_url
        or os.environ.get("GUIDEML_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
    )
    if url:
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql://", 1)
        return url

    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def to_json_safe(value: Any) -> Any:
    """Recursively convert numpy/scientific objects into JSON-serializable primitives."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_safe(v) for v in value]
    return str(value)


def sanitize_summary_for_storage(results: Dict[str, Any]) -> Dict[str, Any]:
    """Build a JSON-safe summary payload preserving all dashboard data without model binaries."""
    best = results.get("best_model", {}) or {}
    payload = {
        "task_type": results.get("task_type"),
        "total_time": results.get("total_time"),
        "classes": results.get("classes"),
        "config": results.get("config"),
        "config_hash": results.get("config_hash"),
        "dataset_fingerprint": results.get("dataset_fingerprint"),
        "dropped_leaky_features": results.get("dropped_leaky_features", 0),
        "profile": results.get("profile", {}),
        "leaderboard": results.get("leaderboard", []),
        "best_model": {
            "name": best.get("name"),
            "metrics": best.get("metrics", {}),
            "best_params": best.get("best_params", {}),
            "classes": best.get("classes"),
            "feature_names": best.get("feature_names", []),
            "tailored_diagnostics": best.get("tailored_diagnostics", {}),
            "explainability": best.get("explainability", {}),
            "pipeline_log": best.get("pipeline_log", []),
        },
    }
    return to_json_safe(payload)


class Base(DeclarativeBase):
    """Declarative base for GuideML ORM models."""
    pass


class ExperimentJob(Base):
    """Persisted record of an AutoML training job and its reproducible configuration."""

    __tablename__ = "experiment_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)
    current_step: Mapped[str] = mapped_column(String(512), default="")
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    dataset_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    dataset_sha256: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    n_rows: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    n_cols: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    target_column: Mapped[str] = mapped_column(String(255), nullable=False)
    task_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    config_hash: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    config_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    best_model_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    primary_metric_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    primary_metric_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    artifact_dir: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    model_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    mlflow_experiment_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    mlflow_run_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    summary_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    artifacts_cleaned: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[float] = mapped_column(Float, index=True, default=time.time)
    started_at: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    completed_at: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    model_runs: Mapped[List["ModelRun"]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="ModelRun.rank",
    )
    logs: Mapped[List["JobLogEntry"]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="JobLogEntry.id",
    )


class ModelRun(Base):
    """Persisted benchmark result for an individual candidate model within a job."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("experiment_jobs.job_id", ondelete="CASCADE"),
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="success")
    is_best: Mapped[bool] = mapped_column(Boolean, default=False)
    primary_metric: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    duration_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    best_params_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mlflow_run_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    job: Mapped[ExperimentJob] = relationship(back_populates="model_runs")


class JobLogEntry(Base):
    """Persisted structured pipeline log step associated with a job."""

    __tablename__ = "job_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("experiment_jobs.job_id", ondelete="CASCADE"),
        index=True,
    )
    step: Mapped[str] = mapped_column(String(128), nullable=False)
    details: Mapped[str] = mapped_column(Text, nullable=False)
    icon: Mapped[str] = mapped_column(String(64), default="fas fa-info-circle")
    timestamp: Mapped[str] = mapped_column(String(32), default="")
    created_at: Mapped[float] = mapped_column(Float, default=time.time)

    job: Mapped[ExperimentJob] = relationship(back_populates="logs")


def _configure_sqlite_pragmas(dbapi_conn: Any, is_memory: bool) -> None:
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    if not is_memory:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


class ExperimentRepository:
    """Thread-safe repository managing SQL persistence for GuideML jobs and runs."""

    def __init__(self, database_url: Optional[str] = None, auto_create: bool = True) -> None:
        self.database_url = get_database_url(database_url)
        is_sqlite = self.database_url.startswith("sqlite")
        is_memory = ":memory:" in self.database_url

        connect_args = {"check_same_thread": False} if is_sqlite else {}
        self.engine: Engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            pool_pre_ping=True,
            future=True,
        )

        if is_sqlite:
            event.listen(
                self.engine,
                "connect",
                lambda conn, _rec: _configure_sqlite_pragmas(conn, is_memory),
            )

        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, class_=Session)
        if auto_create:
            self.init_db()

    def init_db(self) -> None:
        """Create database tables if they do not already exist."""
        try:
            Base.metadata.create_all(self.engine)
        except Exception as exc:
            raise StorageError(f"Failed to initialize database schema: {exc}") from exc

    def close(self) -> None:
        """Dispose database connection pool cleanly."""
        self.engine.dispose()

    def create_job(
        self,
        job_id: str,
        target_column: str,
        status: str = "queued",
        progress: int = 0,
        current_step: str = "Queued for execution...",
        dataset_filename: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        config_hash: Optional[str] = None,
        artifact_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Insert a new ExperimentJob row and return its serialized representation."""
        try:
            with self.SessionLocal() as session:
                job = ExperimentJob(
                    job_id=job_id,
                    status=status,
                    progress=progress,
                    current_step=current_step,
                    target_column=target_column,
                    dataset_filename=dataset_filename,
                    config_hash=config_hash,
                    config_json=json.dumps(to_json_safe(config_dict)) if config_dict else None,
                    artifact_dir=artifact_dir,
                    created_at=time.time(),
                )
                session.add(job)
                session.commit()
                return self._serialize_job(job)
        except Exception as exc:
            raise StorageError(f"Failed to create job '{job_id}': {exc}") from exc

    def update_job(self, job_id: str, **fields: Any) -> None:
        """Update columns on an existing ExperimentJob row."""
        allowed = {f.name for f in ExperimentJob.__table__.columns}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        try:
            with self.SessionLocal() as session:
                stmt = (
                    update(ExperimentJob)
                    .where(ExperimentJob.job_id == job_id)
                    .values(**updates)
                )
                session.execute(stmt)
                session.commit()
        except Exception as exc:
            raise StorageError(f"Failed to update job '{job_id}': {exc}") from exc

    def save_run_results(
        self,
        job_id: str,
        results: Dict[str, Any],
        artifact_dir: Optional[str] = None,
        model_path: Optional[str] = None,
        mlflow_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist completed pipeline summary, ranked model runs, and pipeline logs atomically."""
        task_type = results.get("task_type")
        primary_metric_name = "F1 Score" if task_type == "classification" else "RMSE"
        best_model = results.get("best_model", {}) or {}
        best_name = best_model.get("name")
        primary_metric_value = (best_model.get("metrics") or {}).get(primary_metric_name)
        fingerprint = results.get("dataset_fingerprint") or {}
        mlflow_info = mlflow_info or {}
        child_runs = mlflow_info.get("child_run_ids", {}) or {}

        sanitized_summary = sanitize_summary_for_storage(results)
        try:
            with self.SessionLocal() as session:
                job = session.get(ExperimentJob, job_id)
                if job is None:
                    raise StorageError(f"Cannot save results for unknown job '{job_id}'.")

                job.status = "completed"
                job.progress = 100
                job.current_step = "Pipeline execution complete."
                job.task_type = task_type
                job.dataset_sha256 = fingerprint.get("sha256") or job.dataset_sha256
                job.n_rows = fingerprint.get("n_rows") or job.n_rows
                job.n_cols = fingerprint.get("n_cols") or job.n_cols
                job.config_hash = results.get("config_hash") or job.config_hash
                if results.get("config"):
                    job.config_json = json.dumps(to_json_safe(results["config"]))
                job.best_model_name = best_name
                job.primary_metric_name = primary_metric_name
                job.primary_metric_value = (
                    float(primary_metric_value) if primary_metric_value is not None else None
                )
                job.artifact_dir = artifact_dir or job.artifact_dir
                job.model_path = model_path or job.model_path
                job.mlflow_experiment_id = mlflow_info.get("experiment_id")
                job.mlflow_run_id = mlflow_info.get("parent_run_id")
                job.summary_json = json.dumps(sanitized_summary)
                job.completed_at = time.time()

                session.execute(delete(ModelRun).where(ModelRun.job_id == job_id))
                for idx, entry in enumerate(results.get("leaderboard", []), start=1):
                    m_name = entry.get("name") or entry.get("model") or f"model_{idx}"
                    metrics = entry.get("metrics") or {}
                    p_val = metrics.get(primary_metric_name)
                    session.add(
                        ModelRun(
                            job_id=job_id,
                            model_name=m_name,
                            rank=idx,
                            status=entry.get("status", "unknown"),
                            is_best=(m_name == best_name and entry.get("status") == "success"),
                            primary_metric=float(p_val) if p_val is not None else None,
                            duration_sec=entry.get("duration_sec"),
                            metrics_json=json.dumps(to_json_safe(metrics)),
                            best_params_json=json.dumps(to_json_safe(entry.get("best_params") or {})),
                            error=entry.get("error"),
                            mlflow_run_id=child_runs.get(m_name),
                            created_at=time.time(),
                        )
                    )

                session.execute(delete(JobLogEntry).where(JobLogEntry.job_id == job_id))
                for log_item in best_model.get("pipeline_log", []):
                    session.add(
                        JobLogEntry(
                            job_id=job_id,
                            step=str(log_item.get("step", "")),
                            details=str(log_item.get("details", "")),
                            icon=str(log_item.get("icon", "fas fa-info-circle")),
                            timestamp=str(log_item.get("timestamp", "")),
                            created_at=time.time(),
                        )
                    )

                session.commit()
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Failed to persist run results for '{job_id}': {exc}") from exc

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a job record along with parsed summary and model runs."""
        with self.SessionLocal() as session:
            job = session.get(ExperimentJob, job_id)
            if job is None:
                return None
            return self._serialize_job(job, include_children=True)

    def list_jobs(self, limit: int = 25, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """List recent jobs ordered newest first."""
        with self.SessionLocal() as session:
            stmt = select(ExperimentJob).order_by(ExperimentJob.created_at.desc()).limit(limit)
            if status:
                stmt = stmt.where(ExperimentJob.status == status)
            jobs = session.scalars(stmt).all()
            return [self._serialize_job(j, include_children=False) for j in jobs]

    def mark_stale_jobs_failed(
        self,
        reason: str = "Server restarted before background job completed.",
    ) -> int:
        """Recover orphaned queued/running jobs left over after an ungraceful shutdown."""
        now = time.time()
        with self.SessionLocal() as session:
            stmt = (
                update(ExperimentJob)
                .where(ExperimentJob.status.in_(["queued", "running"]))
                .values(
                    status="failed",
                    error=reason,
                    current_step=f"Failed: {reason}",
                    completed_at=now,
                )
            )
            result = session.execute(stmt)
            session.commit()
            return int(result.rowcount or 0)

    def list_expired_artifact_jobs(self, older_than_timestamp: float) -> List[Dict[str, Any]]:
        """Return finished jobs whose artifacts are older than the given cutoff timestamp."""
        with self.SessionLocal() as session:
            stmt = select(ExperimentJob).where(
                ExperimentJob.artifacts_cleaned.is_(False),
                ExperimentJob.artifact_dir.is_not(None),
                ExperimentJob.completed_at.is_not(None),
                ExperimentJob.completed_at < older_than_timestamp,
            )
            return [self._serialize_job(j, include_children=False) for j in session.scalars(stmt).all()]

    def mark_artifacts_cleaned(self, job_id: str) -> None:
        """Record that on-disk artifacts for a job have been pruned."""
        self.update_job(job_id, artifacts_cleaned=True, model_path=None)

    @staticmethod
    def _serialize_job(job: ExperimentJob, include_children: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "id": job.job_id,
            "job_id": job.job_id,
            "status": job.status,
            "progress": job.progress,
            "current_step": job.current_step,
            "error": job.error,
            "dataset_filename": job.dataset_filename,
            "dataset_sha256": job.dataset_sha256,
            "n_rows": job.n_rows,
            "n_cols": job.n_cols,
            "target_column": job.target_column,
            "task_type": job.task_type,
            "config_hash": job.config_hash,
            "config": json.loads(job.config_json) if job.config_json else None,
            "best_model_name": job.best_model_name,
            "primary_metric_name": job.primary_metric_name,
            "primary_metric_value": job.primary_metric_value,
            "artifact_dir": job.artifact_dir,
            "model_path": job.model_path,
            "mlflow_experiment_id": job.mlflow_experiment_id,
            "mlflow_run_id": job.mlflow_run_id,
            "artifacts_cleaned": job.artifacts_cleaned,
            "start_time": job.started_at or job.created_at,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "end_time": job.completed_at,
            "completed_at": job.completed_at,
            "results": json.loads(job.summary_json) if job.summary_json else None,
        }
        if include_children:
            data["model_runs"] = [
                {
                    "id": r.id,
                    "model_name": r.model_name,
                    "rank": r.rank,
                    "status": r.status,
                    "is_best": r.is_best,
                    "primary_metric": r.primary_metric,
                    "duration_sec": r.duration_sec,
                    "metrics": json.loads(r.metrics_json) if r.metrics_json else {},
                    "best_params": json.loads(r.best_params_json) if r.best_params_json else {},
                    "error": r.error,
                    "mlflow_run_id": r.mlflow_run_id,
                }
                for r in job.model_runs
            ]
            data["logs"] = [
                {
                    "step": entry.step,
                    "details": entry.details,
                    "icon": entry.icon,
                    "timestamp": entry.timestamp,
                }
                for entry in job.logs
            ]
        return data
