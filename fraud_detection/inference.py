from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import skops.io as skops_io

from fraud_detection.feature_schema import FEATURE_COLUMNS, validate_feature_frame


def validate_model_trusted_types(trusted_types: Sequence[str]) -> list[str]:
    resolved_types = list(trusted_types)
    unexpected_types = [
        type_name
        for type_name in resolved_types
        if not type_name.startswith(("imblearn.", "sklearn.", "xgboost."))
        and type_name != "fraud_detection.preprocessing.FraudPreprocessor"
    ]
    if unexpected_types:
        raise ValueError(f"Types de modele non approuves : {sorted(unexpected_types)}")
    return resolved_types


def default_tracking_uri() -> str:
    project_root = Path(__file__).resolve().parents[1]
    return f"sqlite:///{(project_root / 'mlflow.db').as_posix()}"


class FraudPredictor:
    def __init__(self, model: Any, threshold: float, model_uri: str) -> None:
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Le seuil de decision doit etre compris entre 0 et 1.")
        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Le modele doit exposer predict_proba.")
        self.model = model
        self.threshold = float(threshold)
        self.model_uri = model_uri

    @classmethod
    def from_mlflow(
        cls,
        model_uri: str,
        tracking_uri: str | None = None,
    ) -> FraudPredictor:
        import mlflow
        from mlflow.tracking import MlflowClient

        uri_parts = model_uri.split("/", maxsplit=2)
        if len(uri_parts) != 3 or uri_parts[0] != "runs:" or uri_parts[2] != "model":
            raise ValueError("model_uri doit respecter le format runs:/<run_id>/model.")

        resolved_tracking_uri = tracking_uri or os.environ.get(
            "MLFLOW_TRACKING_URI", default_tracking_uri()
        )
        mlflow.set_tracking_uri(resolved_tracking_uri)
        client = MlflowClient(tracking_uri=resolved_tracking_uri)
        run = client.get_run(uri_parts[1])
        if run.info.status != "FINISHED":
            raise ValueError("Le run MLflow du modele n'est pas termine avec succes.")
        if run.data.tags.get("model_type") != "end_to_end_fraud_pipeline":
            raise ValueError(
                "Le run ne contient pas un pipeline pret pour l'inference "
                "(pretraitement et modele)."
            )
        threshold_value = run.data.params.get("decision_threshold")
        if threshold_value is None:
            raise ValueError("Le seuil de decision manque dans les parametres du run MLflow.")

        model = mlflow.sklearn.load_model(model_uri)
        return cls(model, float(threshold_value), model_uri)

    @classmethod
    def from_local_bundle(cls, bundle_path: str | Path) -> FraudPredictor:
        resolved_path = Path(bundle_path).resolve()
        metadata_path = resolved_path / "fraud_model_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Les metadonnees du bundle sont absentes : {metadata_path}"
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_type") != "end_to_end_fraud_pipeline":
            raise ValueError("Le bundle local ne contient pas un pipeline d'inference.")
        if metadata.get("feature_columns") != list(FEATURE_COLUMNS):
            raise ValueError("Le schema du bundle local ne correspond pas au contrat API.")

        threshold = metadata.get("decision_threshold")
        model_path = resolved_path / "model.skops"
        if not model_path.is_file():
            raise FileNotFoundError(f"Le modele skops est absent : {model_path}")
        trusted_types = validate_model_trusted_types(
            skops_io.get_untrusted_types(file=model_path)
        )
        model = skops_io.load(model_path, trusted=trusted_types)
        model_uri = f"local:{resolved_path}"
        return cls(model, float(threshold), model_uri)

    def predict(self, transactions: pd.DataFrame) -> pd.DataFrame:
        features = validate_feature_frame(transactions)
        probabilities = np.asarray(self.model.predict_proba(features), dtype=np.float64)
        if probabilities.shape != (len(features), 2):
            raise ValueError("Le modele doit renvoyer deux probabilites par transaction.")

        fraud_probabilities = probabilities[:, 1]
        if not np.isfinite(fraud_probabilities).all():
            raise ValueError("Le modele a renvoye des probabilites non finies.")
        if ((fraud_probabilities < 0) | (fraud_probabilities > 1)).any():
            raise ValueError("Le modele a renvoye des probabilites hors de l'intervalle [0, 1].")

        return pd.DataFrame(
            {
                "fraud_probability": fraud_probabilities,
                "decision_threshold": self.threshold,
                "is_fraud": fraud_probabilities >= self.threshold,
            },
            index=features.index,
        )


def score_csv(
    input_path: str | Path,
    output_path: str | Path,
    predictor: FraudPredictor,
) -> int:
    source_path = Path(input_path).resolve()
    destination_path = Path(output_path).resolve()
    if source_path == destination_path:
        raise ValueError("Le fichier de sortie ne peut pas ecraser le fichier d'entree.")

    input_frame = pd.read_csv(source_path)
    predictions = predictor.predict(input_frame)
    output_frame = pd.concat(
        [input_frame.reset_index(drop=True), predictions.reset_index(drop=True)],
        axis=1,
    )

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination_path.with_name(
        f".{destination_path.name}.{uuid4().hex}.tmp"
    )
    try:
        output_frame.to_csv(temporary_path, index=False)
        verified_output = pd.read_csv(temporary_path)
        if len(verified_output) != len(output_frame):
            raise OSError("Le nombre de lignes exportees ne correspond pas aux predictions.")
        if verified_output["fraud_probability"].isna().any():
            raise OSError("Le fichier exporte contient des probabilites manquantes.")
        temporary_path.replace(destination_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return len(output_frame)
