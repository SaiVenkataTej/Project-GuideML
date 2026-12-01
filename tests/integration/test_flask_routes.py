"""
Integration Tests — Flask Web Application (interface/app.py)
=============================================================
Tests the async HTTP 202 job flow and API endpoints:
  GET  /                         — renders upload page
  POST /process                  — queues job and returns 202 + job_id
  GET  /job_status/<job_id>      — returns progress & completion state
  POST /jobs/<job_id>/cancel     — cooperative cancellation API
  GET  /dashboard?job_id=<id>    — renders dashboard for completed job
  GET  /jobs/<id>/artifacts/...  — serves per-job PNGs
  GET  /download_model           — serves best_model.pkl
  GET  /api/experiments          — returns SQL-backed experiment list
"""

import io
import os
import shutil
import sys
import tempfile
import time
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def _make_csv_bytes(n=150, task="classification"):
    """Return CSV bytes with synthetic data."""
    if task == "classification":
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=n, n_features=5, n_classes=2, random_state=42)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
        df["target"] = y
    else:
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=n, n_features=5, random_state=42)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
        df["target"] = y.astype(float)
    return df.to_csv(index=False).encode("utf-8")


def _wait_for_job(client, job_id, timeout=30.0):
    """Poll /job_status/<job_id> until reaching a terminal status."""
    deadline = time.time() + timeout
    last_payload = None
    while time.time() < deadline:
        res = client.get(f"/job_status/{job_id}")
        if res.status_code == 200:
            last_payload = res.get_json()
            if last_payload["status"] in ("completed", "failed", "cancelled", "timed_out"):
                return last_payload
        time.sleep(0.2)
    return last_payload


class TestFlaskRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from interface.app import app
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls._orig_jobs_folder = app.config["JOBS_FOLDER"]
        cls._jobs_tmpdir = tempfile.mkdtemp(prefix="guideml_flask_jobs_")
        app.config["JOBS_FOLDER"] = cls._jobs_tmpdir
        cls.client = app.test_client()
        cls.app = app

    @classmethod
    def tearDownClass(cls):
        cls.app.config["JOBS_FOLDER"] = cls._orig_jobs_folder
        shutil.rmtree(cls._jobs_tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # GET /
    # ------------------------------------------------------------------ #

    def test_index_route_returns_200(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_index_contains_html(self):
        response = self.client.get("/")
        content = response.data.decode("utf-8")
        self.assertIn("<", content)

    def test_index_contains_upload_element(self):
        response = self.client.get("/")
        content = response.data.decode("utf-8")
        self.assertTrue("file" in content.lower() or "upload" in content.lower())

    # ------------------------------------------------------------------ #
    # POST /process (Async 202 + Validation)
    # ------------------------------------------------------------------ #

    def test_process_without_file_redirects(self):
        response = self.client.post("/process", data={"target_column": "target"})
        self.assertIn(response.status_code, [200, 302, 400])

    def test_process_with_invalid_extension_redirects(self):
        fake_file = (io.BytesIO(b"not a csv"), "data.txt")
        response = self.client.post(
            "/process",
            data={"file": fake_file, "target_column": "target"},
            content_type="multipart/form-data",
        )
        self.assertIn(response.status_code, [200, 302, 400])

    def test_process_invalid_config_returns_400_json(self):
        csv_bytes = _make_csv_bytes(n=80, task="classification")
        fake_file = (io.BytesIO(csv_bytes), "bad_cfg.csv")
        response = self.client.post(
            "/process",
            data={
                "file": fake_file,
                "target_column": "target",
                "models": ["Decision Tree"],
                "cv_folds": "1",
            },
            headers={"Accept": "application/json"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_process_classification_async_flow(self):
        csv_bytes = _make_csv_bytes(n=150, task="classification")
        fake_file = (io.BytesIO(csv_bytes), "clf_data.csv")
        response = self.client.post(
            "/process",
            data={
                "file": fake_file,
                "target_column": "target",
                "models": ["Decision Tree"],
                "n_trials": "2",
                "cv_folds": "2",
                "enable_mlflow": "false",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 202)
        payload = response.get_json()
        self.assertIn("job_id", payload)
        self.assertIn("config_hash", payload)

        status_data = _wait_for_job(self.client, payload["job_id"])
        self.assertEqual(status_data["status"], "completed")

    def test_process_regression_async_flow(self):
        csv_bytes = _make_csv_bytes(n=150, task="regression")
        fake_file = (io.BytesIO(csv_bytes), "reg_data.csv")
        response = self.client.post(
            "/process",
            data={
                "file": fake_file,
                "target_column": "target",
                "models": ["Linear Regression"],
                "cv_folds": "2",
                "enable_mlflow": "false",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 202)
        job_id = response.get_json()["job_id"]
        status_data = _wait_for_job(self.client, job_id)
        self.assertEqual(status_data["status"], "completed")

    def test_process_missing_target_column_fails_gracefully(self):
        csv_bytes = _make_csv_bytes(n=150)
        fake_file = (io.BytesIO(csv_bytes), "data.csv")
        response = self.client.post(
            "/process",
            data={
                "file": fake_file,
                "target_column": "nonexistent_column",
                "models": ["Decision Tree"],
                "enable_mlflow": "false",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 202)
        job_id = response.get_json()["job_id"]
        status_data = _wait_for_job(self.client, job_id)
        self.assertEqual(status_data["status"], "failed")
        self.assertIn("nonexistent_column", status_data["error"])

    # ------------------------------------------------------------------ #
    # GET /dashboard, /jobs/<id>/artifacts, /api/experiments
    # ------------------------------------------------------------------ #

    def test_dashboard_before_run_does_not_crash(self):
        response = self.client.get("/dashboard")
        self.assertNotEqual(response.status_code, 500)

    def test_dashboard_after_run_returns_200_and_contains_model_name(self):
        csv_bytes = _make_csv_bytes(n=150)
        fake_file = (io.BytesIO(csv_bytes), "clf_data.csv")
        post_res = self.client.post(
            "/process",
            data={
                "file": fake_file,
                "target_column": "target",
                "models": ["Decision Tree"],
                "n_trials": "2",
                "cv_folds": "2",
                "enable_mlflow": "false",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(post_res.status_code, 202)
        job_id = post_res.get_json()["job_id"]
        status_data = _wait_for_job(self.client, job_id)
        self.assertEqual(status_data["status"], "completed")

        response = self.client.get(f"/dashboard?job_id={job_id}")
        self.assertEqual(response.status_code, 200)
        content = response.data.decode("utf-8").lower()
        self.assertIn("decision tree", content)

        # Isolated artifact endpoint should serve the job's heatmap
        art_res = self.client.get(f"/jobs/{job_id}/artifacts/heatmap.png")
        self.assertEqual(art_res.status_code, 200)

        # SQL-backed experiment APIs should expose this job
        exp_res = self.client.get(f"/api/experiments/{job_id}")
        self.assertEqual(exp_res.status_code, 200)
        exp_json = exp_res.get_json()
        self.assertEqual(exp_json["status"], "completed")
        self.assertEqual(len(exp_json["model_runs"]), 1)

        list_res = self.client.get("/api/experiments?limit=5")
        self.assertEqual(list_res.status_code, 200)
        self.assertIn("experiments", list_res.get_json())

    # ------------------------------------------------------------------ #
    # GET /download_model
    # ------------------------------------------------------------------ #

    def test_download_model_before_run_is_graceful(self):
        response = self.client.get("/download_model?job_id=missing-id")
        self.assertNotEqual(response.status_code, 500)

    def test_download_model_after_run_returns_file(self):
        csv_bytes = _make_csv_bytes(n=150)
        fake_file = (io.BytesIO(csv_bytes), "clf_data.csv")
        post_res = self.client.post(
            "/process",
            data={
                "file": fake_file,
                "target_column": "target",
                "models": ["Decision Tree"],
                "n_trials": "2",
                "cv_folds": "2",
                "enable_mlflow": "false",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(post_res.status_code, 202)
        job_id = post_res.get_json()["job_id"]
        status_data = _wait_for_job(self.client, job_id)
        self.assertEqual(status_data["status"], "completed")

        response = self.client.get(f"/download_model?job_id={job_id}")
        self.assertEqual(response.status_code, 200)
        self.assertGreater(len(response.data), 0)
        cd = response.headers.get("Content-Disposition", "")
        self.assertIn(".pkl", cd)


class TestFlaskErrorHandling(unittest.TestCase):
    """Tests that the app handles error scenarios gracefully."""

    @classmethod
    def setUpClass(cls):
        from interface.app import app
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_invalid_route_returns_404(self):
        response = self.client.get("/does_not_exist")
        self.assertEqual(response.status_code, 404)

    def test_cancel_missing_job_returns_404(self):
        response = self.client.post("/jobs/does-not-exist/cancel")
        self.assertEqual(response.status_code, 404)

    def test_post_to_index_is_not_500(self):
        response = self.client.post("/")
        self.assertIn(response.status_code, [200, 302, 405])


if __name__ == "__main__":
    unittest.main()
