"""
Unit tests for JobManager: async execution, SQL fallback, artifact isolation,
cooperative cancellation, and TTL artifact cleanup.
"""

import os
import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from core_recommender.config import ExperimentConfig
from core_recommender.storage import ExperimentRepository
from core_recommender.tracking import MLflowTracker
from interface.app import app
from interface.job_manager import JobManager


class TestJobManager(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.temp_dir = self.tmpdir.name
        self.image_dir = os.path.join(self.temp_dir, "images")
        self.model_dir = os.path.join(self.temp_dir, "models")
        self.jobs_dir = os.path.join(self.temp_dir, "jobs")
        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.jobs_dir, exist_ok=True)

        db_url = f"sqlite:///{(Path(self.temp_dir) / 'jobs.db').as_posix()}"
        self.repo = ExperimentRepository(database_url=db_url)
        self.tracker = MLflowTracker(enabled=False)

        self.csv_path_1 = os.path.join(self.temp_dir, "test1.csv")
        self.csv_path_2 = os.path.join(self.temp_dir, "test2.csv")
        df = pd.DataFrame({
            "x1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 5,
            "x2": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] * 5,
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 5,
        })
        df.to_csv(self.csv_path_1, index=False)
        df.to_csv(self.csv_path_2, index=False)

    def tearDown(self):
        self.repo.close()
        self.tmpdir.cleanup()

    def _wait_terminal(self, manager: JobManager, job_id: str, timeout: float = 20.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = manager.get_job(job_id)
            if job and job["status"] in ("completed", "failed", "cancelled", "timed_out"):
                return job
            time.sleep(0.2)
        return manager.get_job(job_id)

    def test_job_manager_lifecycle_and_sql_fallback(self):
        """Job finishes cleanly, writes isolated artifacts, and reloads from SQL if memory cache is cleared."""
        manager = JobManager(
            max_stored_jobs=5,
            job_timeout_seconds=60,
            repository=self.repo,
            tracker=self.tracker,
        )
        try:
            cfg = ExperimentConfig(
                target_column="target",
                selected_models=["Decision Tree"],
                cv_folds=2,
                n_trials=2,
                enable_shap=False,
                enable_mlflow=False,
            )
            job_id = manager.start_job(
                filepath=self.csv_path_1,
                target_column="target",
                selected_models=["Decision Tree"],
                image_folder=self.image_dir,
                model_folder=self.model_dir,
                experiment_config=cfg,
                job_root_dir=self.jobs_dir,
            )
            self.assertIsNotNone(job_id)
            job = manager.get_job(job_id)
            self.assertIn(job["status"], ["queued", "running", "completed"])

            final_job = self._wait_terminal(manager, job_id)
            self.assertEqual(final_job["status"], "completed")
            self.assertIsNotNone(final_job["results"])
            self.assertEqual(final_job["progress"], 100)
            self.assertTrue(os.path.exists(final_job["model_path"]))

            # Simulate process restart / LRU cache eviction: clear in-memory dict and read from SQL
            with manager._lock:
                manager._jobs.clear()
            persisted = manager.get_job(job_id)
            self.assertIsNotNone(persisted)
            self.assertEqual(persisted["status"], "completed")
            self.assertEqual(persisted["results"]["best_model"]["name"], final_job["results"]["best_model"]["name"])
        finally:
            manager.shutdown()

    def test_concurrent_jobs_have_isolated_artifacts(self):
        """Two jobs running in parallel keep separate PNG and PKL artifacts."""
        manager = JobManager(
            max_workers=2,
            repository=self.repo,
            tracker=self.tracker,
        )
        try:
            cfg = ExperimentConfig(
                target_column="target",
                selected_models=["Decision Tree"],
                cv_folds=2,
                n_trials=2,
                enable_shap=False,
                enable_mlflow=False,
            )
            j1 = manager.start_job(
                filepath=self.csv_path_1,
                target_column="target",
                selected_models=["Decision Tree"],
                image_folder=self.image_dir,
                model_folder=self.model_dir,
                experiment_config=cfg,
                job_root_dir=self.jobs_dir,
            )
            j2 = manager.start_job(
                filepath=self.csv_path_2,
                target_column="target",
                selected_models=["Decision Tree"],
                image_folder=self.image_dir,
                model_folder=self.model_dir,
                experiment_config=cfg,
                job_root_dir=self.jobs_dir,
            )
            r1 = self._wait_terminal(manager, j1)
            r2 = self._wait_terminal(manager, j2)
            self.assertEqual(r1["status"], "completed")
            self.assertEqual(r2["status"], "completed")
            self.assertNotEqual(r1["artifact_dir"], r2["artifact_dir"])
            self.assertTrue(os.path.exists(r1["model_path"]))
            self.assertTrue(os.path.exists(r2["model_path"]))
            self.assertTrue(os.path.exists(os.path.join(r1["artifact_dir"], "images", "heatmap.png")))
            self.assertTrue(os.path.exists(os.path.join(r2["artifact_dir"], "images", "heatmap.png")))
        finally:
            manager.shutdown()

    def test_cancel_queued_or_running_job(self):
        """Cancelling a queued job prevents execution and sets status='cancelled'."""
        manager = JobManager(
            max_workers=1,
            repository=self.repo,
            tracker=self.tracker,
        )
        try:
            cfg = ExperimentConfig(
                target_column="target",
                selected_models=["Decision Tree"],
                cv_folds=2,
                n_trials=2,
                enable_shap=False,
                enable_mlflow=False,
            )
            j1 = manager.start_job(
                filepath=self.csv_path_1,
                target_column="target",
                selected_models=["Decision Tree"],
                image_folder=self.image_dir,
                model_folder=self.model_dir,
                experiment_config=cfg,
                job_root_dir=self.jobs_dir,
            )
            j2 = manager.start_job(
                filepath=self.csv_path_2,
                target_column="target",
                selected_models=["Decision Tree"],
                image_folder=self.image_dir,
                model_folder=self.model_dir,
                experiment_config=cfg,
                job_root_dir=self.jobs_dir,
            )
            ok, state = manager.cancel_job(j2)
            self.assertTrue(ok)
            self.assertIn(state, ("cancelled", "cancelling"))

            r1 = self._wait_terminal(manager, j1)
            r2 = self._wait_terminal(manager, j2)
            self.assertEqual(r1["status"], "completed")
            self.assertEqual(r2["status"], "cancelled")
        finally:
            manager.shutdown()

    def test_ttl_artifact_cleanup(self):
        manager = JobManager(
            repository=self.repo,
            tracker=self.tracker,
            artifact_ttl_seconds=3600,
        )
        try:
            cfg = ExperimentConfig(
                target_column="target",
                selected_models=["Decision Tree"],
                cv_folds=2,
                n_trials=2,
                enable_shap=False,
                enable_mlflow=False,
            )
            job_id = manager.start_job(
                filepath=self.csv_path_1,
                target_column="target",
                selected_models=["Decision Tree"],
                image_folder=self.image_dir,
                model_folder=self.model_dir,
                experiment_config=cfg,
                job_root_dir=self.jobs_dir,
            )
            final_job = self._wait_terminal(manager, job_id)
            self.assertTrue(os.path.isdir(final_job["artifact_dir"]))

            # Force completed_at in the past and trigger cleanup
            self.repo.update_job(job_id, completed_at=time.time() - 7200)
            pruned = manager.cleanup_expired_jobs(max_age_seconds=3600)
            self.assertEqual(pruned, 1)
            self.assertFalse(os.path.exists(final_job["artifact_dir"]))
            self.assertTrue(self.repo.get_job(job_id)["artifacts_cleaned"])
        finally:
            manager.shutdown()

    def test_job_manager_not_found(self):
        manager = JobManager(repository=self.repo, tracker=self.tracker)
        try:
            self.assertIsNone(manager.get_job("non-existent-id"))
        finally:
            manager.shutdown()

    def test_flask_job_status_endpoint(self):
        with app.test_client() as client:
            res = client.get("/job_status/nonexistent-id")
            self.assertEqual(res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
