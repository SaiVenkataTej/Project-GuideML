"""
Unit Tests — core_recommender/tracking.py (MLflowTracker)
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from core_recommender.config import ExperimentConfig
from core_recommender.execution import ModelExecutor
from core_recommender.tracking import MLflowTracker, is_mlflow_enabled, sanitize_metric_name


class TestMLflowTracker(unittest.TestCase):
    def test_sanitize_metric_name(self):
        self.assertEqual(sanitize_metric_name("Prediction Latency (s)"), "Prediction_Latency_s")
        self.assertEqual(sanitize_metric_name("F1 Score"), "F1_Score")

    def test_render_env_disables_mlflow_by_default(self):
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"RENDER": "true"}, clear=False):
            env_copy = dict(os.environ)
            env_copy.pop("GUIDEML_MLFLOW_ENABLED", None)
            with patch.dict(os.environ, env_copy, clear=True):
                self.assertFalse(is_mlflow_enabled())

    def test_disabled_tracker_returns_none(self):
        tracker = MLflowTracker(enabled=False)
        self.assertIsNone(tracker.log_job_run("job-1", {}))

    def test_logs_parent_and_nested_child_runs(self):
        from mlflow.tracking import MlflowClient

        X, y = make_classification(
            n_samples=100, n_features=5, n_informative=3, n_classes=2, random_state=42
        )
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
        df["target"] = y

        cfg = ExperimentConfig(
            target_column="target",
            selected_models=["Decision Tree"],
            cv_folds=2,
            n_trials=2,
            enable_shap=False,
        )
        executor = ModelExecutor(config=cfg)
        summary = executor.run(df, "target")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            art_dir = Path(tmpdir) / "artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            dummy_png = art_dir / "heatmap.png"
            dummy_png.write_bytes(b"\x89PNG\r\n\x1a\n")

            tracking_uri = f"sqlite:///{(Path(tmpdir) / 'mlflow.db').as_posix()}"
            tracker = MLflowTracker(
                tracking_uri=tracking_uri,
                experiment_name="GuideML-Test",
                enabled=True,
            )
            info = tracker.log_job_run(
                job_id="job-mlflow-1",
                results=summary,
                candidate_results=executor.results,
                artifact_dir=str(art_dir),
                dataset_filename="synth.csv",
            )

            self.assertIsNotNone(info)
            self.assertIn("parent_run_id", info)
            self.assertEqual(len(info["child_run_ids"]), 1)

            client = MlflowClient(tracking_uri=tracking_uri)
            parent_run = client.get_run(info["parent_run_id"])
            self.assertEqual(parent_run.data.tags["guideml.job_id"], "job-mlflow-1")
            self.assertIn("n_models_evaluated", parent_run.data.metrics)
            parent_artifacts = [a.path for a in client.list_artifacts(info["parent_run_id"])]
            self.assertIn("experiment_config.json", parent_artifacts)

            child_id = next(iter(info["child_run_ids"].values()))
            child_run = client.get_run(child_id)
            self.assertEqual(child_run.data.tags["mlflow.parentRunId"], info["parent_run_id"])
            self.assertIn("F1_Score", child_run.data.metrics)
            child_artifacts = [a.path for a in client.list_artifacts(child_id)]
            self.assertIn("model", child_artifacts)


if __name__ == "__main__":
    unittest.main()
