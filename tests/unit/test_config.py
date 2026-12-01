"""
Unit Tests — core_recommender/config.py (ExperimentConfig & Fingerprinting)
"""

import unittest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from core_recommender.config import ExperimentConfig, compute_dataset_fingerprint
from core_recommender.exceptions import ConfigurationError
from core_recommender.execution import ModelExecutor


class TestExperimentConfig(unittest.TestCase):
    def test_defaults_and_normalization(self):
        cfg = ExperimentConfig(
            target_column=" target ",
            selected_models=["Random Forest, KNN", "KNN"],
        )
        self.assertEqual(cfg.target_column, "target")
        self.assertEqual(cfg.selected_models, ["Random Forest", "KNN"])
        self.assertEqual(cfg.random_state, 42)
        self.assertEqual(cfg.test_size, 0.2)

    def test_validation_errors(self):
        with self.assertRaises(ConfigurationError):
            ExperimentConfig(target_column="   ")
        with self.assertRaises(ConfigurationError):
            ExperimentConfig(target_column="y", task_type="clustering")
        with self.assertRaises(ConfigurationError):
            ExperimentConfig(target_column="y", test_size=1.2)
        with self.assertRaises(ConfigurationError):
            ExperimentConfig(target_column="y", cv_folds=1)
        with self.assertRaises(ConfigurationError):
            ExperimentConfig(target_column="y", n_trials=0)

    def test_json_and_yaml_round_trip(self):
        cfg = ExperimentConfig(
            target_column="label",
            task_type="classification",
            selected_models=["Random Forest", "SVM"],
            random_state=123,
            cv_folds=4,
            n_trials=5,
            model_overrides={"RandomForest": {"max_depth": [5, 10]}},
        )
        from_json = ExperimentConfig.from_json(cfg.to_json())
        from_yaml = ExperimentConfig.from_yaml(cfg.to_yaml())
        self.assertEqual(from_json, cfg)
        self.assertEqual(from_yaml, cfg)
        self.assertEqual(from_json.config_hash(), cfg.config_hash())

    def test_config_hash_order_invariant_for_models(self):
        c1 = ExperimentConfig(target_column="y", selected_models=["KNN", "Random Forest"])
        c2 = ExperimentConfig(target_column="y", selected_models=["Random Forest", "KNN"])
        c3 = ExperimentConfig(target_column="y", selected_models=["KNN", "Random Forest"], random_state=99)
        self.assertEqual(c1.config_hash(), c2.config_hash())
        self.assertNotEqual(c1.config_hash(), c3.config_hash())

    def test_dataset_fingerprint_determinism(self):
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        df2 = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        df3 = pd.DataFrame({"a": [1, 2, 4], "b": ["x", "y", "z"]})
        fp1 = compute_dataset_fingerprint(df1)
        fp2 = compute_dataset_fingerprint(df2)
        fp3 = compute_dataset_fingerprint(df3)
        self.assertEqual(fp1["sha256"], fp2["sha256"])
        self.assertNotEqual(fp1["sha256"], fp3["sha256"])

    def test_seeded_optuna_reproducibility(self):
        X, y = make_classification(
            n_samples=120, n_features=6, n_informative=4, n_classes=2, random_state=7
        )
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
        df["target"] = y

        cfg = ExperimentConfig(
            target_column="target",
            selected_models=["Random Forest", "KNN"],
            random_state=77,
            cv_folds=2,
            n_trials=3,
            enable_mlflow=False,
        )
        s1 = ModelExecutor(config=cfg).run(df, "target")
        s2 = ModelExecutor(config=cfg).run(df, "target")

        self.assertEqual(s1["config_hash"], s2["config_hash"])
        self.assertEqual(s1["best_model"]["name"], s2["best_model"]["name"])
        self.assertEqual(s1["best_model"]["best_params"], s2["best_model"]["best_params"])
        self.assertAlmostEqual(
            s1["best_model"]["metrics"]["F1 Score"],
            s2["best_model"]["metrics"]["F1 Score"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
