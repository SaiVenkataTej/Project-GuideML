"""
Experiment Configuration & Reproducibility — core_recommender/config.py

Provides a validated, serializable ExperimentConfig schema and deterministic
fingerprinting utilities for datasets and experiment settings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from core_recommender.exceptions import ConfigurationError

VALID_TASK_TYPES = ("auto", "classification", "regression")


@dataclass
class ExperimentConfig:
    """Validated, reproducible configuration for a GuideML training experiment."""

    target_column: str
    task_type: str = "auto"
    selected_models: Optional[List[str]] = None
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 3
    n_trials: int = 10
    n_jobs: int = 1
    leakage_threshold: float = 0.95
    remove_target_outliers: bool = True
    enable_shap: bool = True
    enable_mlflow: bool = True
    mlflow_experiment_name: str = "GuideML"
    model_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    config_version: str = "2.0"

    def __post_init__(self) -> None:
        if not isinstance(self.target_column, str) or not self.target_column.strip():
            raise ConfigurationError("target_column must be a non-empty string.")
        self.target_column = self.target_column.strip()

        if self.task_type not in VALID_TASK_TYPES:
            raise ConfigurationError(
                f"Invalid task_type '{self.task_type}'. Expected one of {VALID_TASK_TYPES}."
            )

        if self.selected_models is not None:
            cleaned: List[str] = []
            for item in self.selected_models:
                if not isinstance(item, str):
                    raise ConfigurationError("Each entry in selected_models must be a string.")
                for part in item.split(","):
                    name = part.strip()
                    if name and name not in cleaned:
                        cleaned.append(name)
            self.selected_models = cleaned if cleaned else None

        if not (0.0 < float(self.test_size) < 1.0):
            raise ConfigurationError(
                f"test_size must be strictly between 0 and 1, got {self.test_size}."
            )
        self.test_size = float(self.test_size)

        if not isinstance(self.random_state, int) or isinstance(self.random_state, bool):
            raise ConfigurationError(f"random_state must be an integer, got {self.random_state!r}.")

        if not isinstance(self.cv_folds, int) or isinstance(self.cv_folds, bool) or self.cv_folds < 2:
            raise ConfigurationError(f"cv_folds must be an integer >= 2, got {self.cv_folds!r}.")

        if not isinstance(self.n_trials, int) or isinstance(self.n_trials, bool) or self.n_trials < 1:
            raise ConfigurationError(f"n_trials must be an integer >= 1, got {self.n_trials!r}.")

        if not isinstance(self.n_jobs, int) or isinstance(self.n_jobs, bool) or (self.n_jobs < -1 or self.n_jobs == 0):
            raise ConfigurationError(f"n_jobs must be -1 or a positive integer, got {self.n_jobs!r}.")

        if not (0.0 < float(self.leakage_threshold) <= 1.0):
            raise ConfigurationError(
                f"leakage_threshold must be in (0, 1], got {self.leakage_threshold}."
            )
        self.leakage_threshold = float(self.leakage_threshold)

        if not isinstance(self.mlflow_experiment_name, str) or not self.mlflow_experiment_name.strip():
            raise ConfigurationError("mlflow_experiment_name must be a non-empty string.")
        self.mlflow_experiment_name = self.mlflow_experiment_name.strip()

        if self.model_overrides is None:
            self.model_overrides = {}
        elif not isinstance(self.model_overrides, dict):
            raise ConfigurationError("model_overrides must be a dictionary.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize configuration to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_yaml(self) -> str:
        """Serialize configuration to YAML."""
        return yaml.safe_dump(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        """Reconstruct and validate ExperimentConfig from a dictionary."""
        if not isinstance(data, dict):
            raise ConfigurationError("ExperimentConfig payload must be a dictionary.")
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, payload: str) -> "ExperimentConfig":
        """Reconstruct ExperimentConfig from a JSON string."""
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON experiment config: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_yaml(cls, payload: str) -> "ExperimentConfig":
        """Reconstruct ExperimentConfig from a YAML string."""
        try:
            data = yaml.safe_load(payload)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML experiment config: {exc}") from exc
        return cls.from_dict(data)

    def config_hash(self) -> str:
        """Return a deterministic SHA-256 hash representing this experiment configuration."""
        payload = self.to_dict()
        if payload.get("selected_models") is not None:
            payload["selected_models"] = sorted(payload["selected_models"])
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def build_model_config(
        self,
        base_config: Dict[str, Any],
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Merge global reproducibility settings and per-model overrides onto a model CONFIG."""
        merged = dict(base_config or {})
        merged["random_state"] = self.random_state
        merged["cv_folds"] = self.cv_folds
        merged["n_trials"] = self.n_trials
        merged["n_iter"] = self.n_trials
        merged["n_jobs"] = self.n_jobs
        if model_name:
            for key, override in self.model_overrides.items():
                if key.lower() == model_name.lower() or key.lower() in model_name.lower():
                    merged.update(override)
        return merged


def compute_dataset_fingerprint(
    df: Optional[pd.DataFrame] = None,
    filepath: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint and schema summary for a dataset."""
    sha256 = hashlib.sha256()

    if filepath:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        if df is None:
            df = pd.read_csv(filepath)
    elif df is not None:
        schema_sig = json.dumps(
            {
                "columns": [str(c) for c in df.columns],
                "dtypes": [str(dt) for dt in df.dtypes],
                "shape": list(df.shape),
            },
            sort_keys=True,
        ).encode("utf-8")
        sha256.update(schema_sig)
        row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
        sha256.update(row_hashes.tobytes())
    else:
        raise ConfigurationError("Either df or filepath must be provided to compute_dataset_fingerprint.")

    return {
        "sha256": sha256.hexdigest(),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(dt) for c, dt in df.dtypes.items()},
    }
