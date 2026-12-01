"""
Unit Tests — core_recommender/storage.py and Alembic Migrations
"""

import os
import tempfile
import time
import unittest
from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig

from core_recommender.storage import ExperimentRepository, to_json_safe


class TestExperimentRepository(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_guideml.db"
        self.db_url = f"sqlite:///{self.db_path.as_posix()}"
        self.repo = ExperimentRepository(database_url=self.db_url)

    def tearDown(self):
        self.repo.close()
        self.tmpdir.cleanup()

    def test_create_save_and_retrieve_job(self):
        self.repo.create_job(
            job_id="job-123",
            target_column="price",
            dataset_filename="houses.csv",
            config_dict={"target_column": "price", "random_state": 42},
            config_hash="abc123",
            artifact_dir="/tmp/job-123",
        )

        results = {
            "task_type": "regression",
            "total_time": 1.25,
            "classes": None,
            "config": {"target_column": "price", "random_state": 42},
            "config_hash": "abc123",
            "dataset_fingerprint": {"sha256": "deadbeef", "n_rows": 100, "n_cols": 5},
            "leaderboard": [
                {
                    "name": "Random Forest (Regression)",
                    "model": "Random Forest (Regression)",
                    "metrics": {"RMSE": 3.14},
                    "best_params": {"n_estimators": 50},
                    "duration_sec": 0.9,
                    "status": "success",
                }
            ],
            "best_model": {
                "name": "Random Forest (Regression)",
                "metrics": {"RMSE": 3.14},
                "best_params": {"n_estimators": 50},
                "feature_names": ["f0", "f1"],
                "tailored_diagnostics": {"oob_score": 0.85},
                "explainability": {"parameters": {}, "has_shap": False},
                "pipeline_log": [
                    {"step": "Init", "details": "Loaded", "icon": "fas fa-db", "timestamp": "12:00:00"}
                ],
            },
        }

        self.repo.save_run_results(
            job_id="job-123",
            results=results,
            artifact_dir="/tmp/job-123",
            model_path="/tmp/job-123/best_model.pkl",
            mlflow_info={"experiment_id": "1", "parent_run_id": "run-parent", "child_run_ids": {"Random Forest (Regression)": "run-child"}},
        )

        fetched = self.repo.get_job("job-123")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["status"], "completed")
        self.assertEqual(fetched["best_model_name"], "Random Forest (Regression)")
        self.assertAlmostEqual(fetched["primary_metric_value"], 3.14)
        self.assertEqual(fetched["mlflow_run_id"], "run-parent")
        self.assertEqual(len(fetched["model_runs"]), 1)
        self.assertEqual(fetched["model_runs"][0]["mlflow_run_id"], "run-child")
        self.assertEqual(len(fetched["logs"]), 1)

    def test_mark_stale_jobs_failed(self):
        self.repo.create_job(job_id="stale-1", target_column="y", status="running")
        self.repo.create_job(job_id="stale-2", target_column="y", status="queued")
        self.repo.create_job(job_id="ok-1", target_column="y", status="completed")

        recovered = self.repo.mark_stale_jobs_failed("Crash recovery")
        self.assertEqual(recovered, 2)
        self.assertEqual(self.repo.get_job("stale-1")["status"], "failed")
        self.assertEqual(self.repo.get_job("stale-2")["status"], "failed")
        self.assertEqual(self.repo.get_job("ok-1")["status"], "completed")

    def test_to_json_safe_handles_nan_and_numpy(self):
        import numpy as np

        cleaned = to_json_safe({"x": np.float64(1.5), "bad": float("nan"), "arr": np.array([1, 2])})
        self.assertEqual(cleaned["x"], 1.5)
        self.assertIsNone(cleaned["bad"])
        self.assertEqual(cleaned["arr"], [1, 2])


class TestAlembicMigrations(unittest.TestCase):
    def test_alembic_upgrade_and_downgrade_head(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "alembic_test.db"
            db_url = f"sqlite:///{db_path.as_posix()}"
            alembic_ini = Path(__file__).resolve().parents[2] / "alembic.ini"
            cfg = AlembicConfig(str(alembic_ini))
            cfg.set_main_option("sqlalchemy.url", db_url)
            command.upgrade(cfg, "head")

            repo = ExperimentRepository(database_url=db_url, auto_create=False)
            repo.create_job(job_id="mig-job", target_column="y")
            self.assertEqual(len(repo.list_jobs()), 1)
            repo.close()

            command.downgrade(cfg, "base")
            command.upgrade(cfg, "head")


if __name__ == "__main__":
    unittest.main()
