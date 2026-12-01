"""initial experiment_jobs, model_runs, and job_logs schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-01
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "experiment_jobs",
        sa.Column("job_id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("progress", sa.Integer(), nullable=False),
        sa.Column("current_step", sa.String(length=512), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("dataset_filename", sa.String(length=255), nullable=True),
        sa.Column("dataset_sha256", sa.String(length=64), nullable=True),
        sa.Column("n_rows", sa.Integer(), nullable=True),
        sa.Column("n_cols", sa.Integer(), nullable=True),
        sa.Column("target_column", sa.String(length=255), nullable=False),
        sa.Column("task_type", sa.String(length=32), nullable=True),
        sa.Column("config_hash", sa.String(length=64), nullable=True),
        sa.Column("config_json", sa.Text(), nullable=True),
        sa.Column("best_model_name", sa.String(length=255), nullable=True),
        sa.Column("primary_metric_name", sa.String(length=64), nullable=True),
        sa.Column("primary_metric_value", sa.Float(), nullable=True),
        sa.Column("artifact_dir", sa.String(length=512), nullable=True),
        sa.Column("model_path", sa.String(length=512), nullable=True),
        sa.Column("mlflow_experiment_id", sa.String(length=64), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=True),
        sa.Column("summary_json", sa.Text(), nullable=True),
        sa.Column("artifacts_cleaned", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("started_at", sa.Float(), nullable=True),
        sa.Column("completed_at", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("job_id"),
    )
    op.create_index("ix_experiment_jobs_status", "experiment_jobs", ["status"])
    op.create_index("ix_experiment_jobs_dataset_sha256", "experiment_jobs", ["dataset_sha256"])
    op.create_index("ix_experiment_jobs_config_hash", "experiment_jobs", ["config_hash"])
    op.create_index("ix_experiment_jobs_created_at", "experiment_jobs", ["created_at"])

    op.create_table(
        "model_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("is_best", sa.Boolean(), nullable=False),
        sa.Column("primary_metric", sa.Float(), nullable=True),
        sa.Column("duration_sec", sa.Float(), nullable=True),
        sa.Column("metrics_json", sa.Text(), nullable=True),
        sa.Column("best_params_json", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["experiment_jobs.job_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_runs_job_id", "model_runs", ["job_id"])

    op.create_table(
        "job_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.String(length=64), nullable=False),
        sa.Column("step", sa.String(length=128), nullable=False),
        sa.Column("details", sa.Text(), nullable=False),
        sa.Column("icon", sa.String(length=64), nullable=False),
        sa.Column("timestamp", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["experiment_jobs.job_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_job_logs_job_id", "job_logs", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_job_logs_job_id", table_name="job_logs")
    op.drop_table("job_logs")
    op.drop_index("ix_model_runs_job_id", table_name="model_runs")
    op.drop_table("model_runs")
    op.drop_index("ix_experiment_jobs_created_at", table_name="experiment_jobs")
    op.drop_index("ix_experiment_jobs_config_hash", table_name="experiment_jobs")
    op.drop_index("ix_experiment_jobs_dataset_sha256", table_name="experiment_jobs")
    op.drop_index("ix_experiment_jobs_status", table_name="experiment_jobs")
    op.drop_table("experiment_jobs")
