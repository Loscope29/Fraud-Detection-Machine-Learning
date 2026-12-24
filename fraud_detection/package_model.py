from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import mlflow
from mlflow.models import infer_signature
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import skops.io as skops_io

from fraud_detection.feature_schema import FEATURE_COLUMNS
from fraud_detection.inference import default_tracking_uri, validate_model_trusted_types
from fraud_detection.preprocessing import FraudPreprocessor

TARGET = "Class"
EXPERIMENT_NAME = "fraud-detection-baseline"
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


@dataclass(frozen=True)
class DevelopmentPartitions:
    train_features: pd.DataFrame
    train_labels: pd.Series
    validation_features: pd.DataFrame
    validation_labels: pd.Series
    processed_validation_features: pd.DataFrame
    raw_pointer: Path
    processed_pointer: Path


def load_development_partitions(project_root: Path) -> DevelopmentPartitions:
    raw_path = project_root / "data" / "raw" / "creditcard.csv"
    raw_pointer = project_root / "data" / "raw" / "creditcard.csv.dvc"
    processed_path = project_root / "data" / "processed" / "validation.csv"
    processed_pointer = project_root / "data" / "processed.dvc"
    for required_path in (raw_path, raw_pointer, processed_path, processed_pointer):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"{required_path} est absent. Restaure les donnees versionnees avec DVC."
            )

    raw_frame = pd.read_csv(raw_path)
    required_columns = ["Time", *FEATURE_COLUMNS, TARGET]
    missing_columns = sorted(set(required_columns) - set(raw_frame.columns))
    if missing_columns:
        raise ValueError(f"Colonnes manquantes dans la source brute : {missing_columns}")
    if raw_frame[required_columns].isna().any().any():
        raise ValueError("La source brute contient des valeurs manquantes.")
    if set(raw_frame[TARGET].unique()) != {0, 1}:
        raise ValueError("La cible doit contenir exactement les classes 0 et 1.")

    deduplicated_frame = raw_frame.drop_duplicates(keep="first").copy()
    ratios = (TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO)
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Les ratios train/validation/test doivent totaliser 1.")

    train_validation_frame, _reserved_test_frame = train_test_split(
        deduplicated_frame,
        test_size=TEST_RATIO,
        random_state=RANDOM_STATE,
        stratify=deduplicated_frame[TARGET],
    )
    validation_fraction = VALIDATION_RATIO / (TRAIN_RATIO + VALIDATION_RATIO)
    train_frame, validation_frame = train_test_split(
        train_validation_frame,
        test_size=validation_fraction,
        random_state=RANDOM_STATE,
        stratify=train_validation_frame[TARGET],
    )

    train_features = train_frame.loc[:, FEATURE_COLUMNS].copy()
    train_labels = train_frame[TARGET].astype(int).copy()
    validation_features = validation_frame.loc[:, FEATURE_COLUMNS].copy()
    validation_labels = validation_frame[TARGET].astype(int).copy()

    processed_validation = pd.read_csv(processed_path)
    if len(processed_validation) != len(validation_features):
        raise ValueError(
            "La validation DVC et la validation reconstruite depuis le brut "
            "n'ont pas le meme nombre de lignes."
        )
    if not np.array_equal(
        processed_validation[TARGET].to_numpy(dtype=int),
        validation_labels.to_numpy(dtype=int),
    ):
        raise ValueError(
            "La validation DVC ne correspond pas au split stratifie reconstruit."
        )

    return DevelopmentPartitions(
        train_features=train_features,
        train_labels=train_labels,
        validation_features=validation_features,
        validation_labels=validation_labels,
        processed_validation_features=processed_validation.loc[:, FEATURE_COLUMNS],
        raw_pointer=raw_pointer,
        processed_pointer=processed_pointer,
    )


def _selected_source_runs(client: MlflowClient, experiment_id: str):
    threshold_runs = client.search_runs(
        [experiment_id],
        filter_string=(
            "tags.run_type = 'threshold_calibration' "
            "and tags.selected_candidate = 'true'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not threshold_runs:
        raise ValueError("Aucun seuil retenu n'est reference dans MLflow.")

    threshold_run = threshold_runs[0]
    source_model_run_id = threshold_run.data.tags.get("source_model_run_id")
    if not source_model_run_id:
        raise ValueError("Le run de seuil ne reference aucun modele source.")
    model_run = client.get_run(source_model_run_id)
    model_name = model_run.data.tags.get("mlflow.runName")
    if model_name != "xgboost__none":
        raise ValueError(
            f"Le pipeline de production attend xgboost__none; candidat trouve : {model_name}."
        )
    if threshold_run.data.params.get("source_model_run_name") != model_name:
        raise ValueError("Le run de seuil et le run du modele source ne correspondent pas.")
    if model_run.info.experiment_id != experiment_id:
        raise ValueError("Le run du modele source appartient a une autre experience.")
    return model_run, threshold_run


def _data_fingerprint(
    raw_pointer: Path,
    processed_pointer: Path,
    source_model_run_id: str,
    threshold_run_id: str,
) -> str:
    digest = hashlib.sha256()
    for path in (
        raw_pointer,
        processed_pointer,
        Path(__file__),
        Path(__file__).with_name("preprocessing.py"),
        Path(__file__).with_name("feature_schema.py"),
    ):
        digest.update(path.read_bytes())
    digest.update(source_model_run_id.encode("utf-8"))
    digest.update(threshold_run_id.encode("utf-8"))
    return digest.hexdigest()[:16]


def _export_runtime_bundle(
    project_root: Path,
    model_uri: str,
    run_id: str,
    threshold: float,
) -> Path:
    bundle_path = project_root / "docker" / "model"
    bundle_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fraud-model-export-") as temp_dir:
        downloaded_path = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=model_uri,
                dst_path=temp_dir,
            )
        )
        if not (downloaded_path / "MLmodel").is_file():
            nested_model_path = Path(temp_dir) / "model"
            if (nested_model_path / "MLmodel").is_file():
                downloaded_path = nested_model_path
            else:
                raise FileNotFoundError(
                    f"Le bundle telecharge ne contient pas MLmodel : {downloaded_path}"
                )
        shutil.copytree(downloaded_path, bundle_path, dirs_exist_ok=True)

    runtime_packages = {"numpy", "pandas", "scipy", "scikit-learn", "skops", "xgboost"}
    model_requirements_path = bundle_path / "requirements.txt"
    runtime_requirements = []
    for requirement in model_requirements_path.read_text(encoding="utf-8").splitlines():
        package_name, separator, _version = requirement.partition("==")
        normalized_name = package_name.lower().replace("_", "-")
        if separator and normalized_name in runtime_packages:
            runtime_requirements.append(requirement)
            runtime_packages.remove(normalized_name)
    if runtime_packages:
        raise ValueError(
            "Le bundle MLflow ne declare pas toutes les dependances runtime : "
            f"{sorted(runtime_packages)}."
        )
    (bundle_path / "runtime-requirements.txt").write_text(
        "\n".join(runtime_requirements) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "model_type": "end_to_end_fraud_pipeline",
        "model_run_id": run_id,
        "model_uri": model_uri,
        "decision_threshold": threshold,
        "feature_columns": list(FEATURE_COLUMNS),
    }
    metadata_path = bundle_path / "fraud_model_metadata.json"
    temporary_metadata_path = bundle_path / ".fraud_model_metadata.json.tmp"
    temporary_metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    temporary_metadata_path.replace(metadata_path)
    return bundle_path


def package_selected_model(project_root: Path | None = None) -> str:
    resolved_root = project_root or Path(__file__).resolve().parents[1]
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", default_tracking_uri())
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"Experience MLflow introuvable : {EXPERIMENT_NAME}")

    partitions = load_development_partitions(resolved_root)
    source_model_run, threshold_run = _selected_source_runs(
        client, experiment.experiment_id
    )
    source_pointer = Path(
        client.download_artifacts(
            source_model_run.info.run_id,
            "data-version/processed.dvc",
        )
    )
    if source_pointer.read_bytes() != partitions.processed_pointer.read_bytes():
        raise ValueError(
            "Le modele MLflow selectionne ne reference pas la version DVC "
            "actuelle des donnees preparees."
        )
    threshold = float(threshold_run.data.params["prediction_threshold"])
    fingerprint = _data_fingerprint(
        partitions.raw_pointer,
        partitions.processed_pointer,
        source_model_run.info.run_id,
        threshold_run.info.run_id,
    )
    run_name = f"production_bundle__xgboost__none__{fingerprint}"

    existing_runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.pipeline_fingerprint = '{fingerprint}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if existing_runs and existing_runs[0].info.status == "FINISHED":
        client.download_artifacts(existing_runs[0].info.run_id, "model")
        model_uri = f"runs:/{existing_runs[0].info.run_id}/model"
        bundle_path = _export_runtime_bundle(
            resolved_root,
            model_uri,
            existing_runs[0].info.run_id,
            threshold,
        )
        print(f"Bundle Docker exporte : {bundle_path}")
        print(f"Pipeline deja empaquete : {model_uri}")
        return model_uri

    source_model = mlflow.sklearn.load_model(
        f"runs:/{source_model_run.info.run_id}/model"
    )
    if not hasattr(source_model, "named_steps") or "classifier" not in source_model.named_steps:
        raise TypeError("Le run source ne contient pas l'etape classifier attendue.")

    fitted_preprocessor = FraudPreprocessor().fit(
        partitions.train_features, partitions.train_labels
    )
    production_pipeline = Pipeline(
        steps=[
            ("preprocessing", fitted_preprocessor),
            ("classifier", source_model.named_steps["classifier"]),
        ]
    )

    preprocessed_validation = production_pipeline.named_steps[
        "preprocessing"
    ].transform(partitions.validation_features)
    if not np.allclose(
        preprocessed_validation.to_numpy(),
        partitions.processed_validation_features.to_numpy(),
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError(
            "Le pretraitement empaquete ne reproduit pas les variables de la "
            "validation DVC; le packaging est interrompu."
        )

    source_probabilities = source_model.predict_proba(
        partitions.processed_validation_features
    )[:, 1]
    production_probabilities = production_pipeline.predict_proba(
        partitions.validation_features
    )[:, 1]
    if not np.allclose(
        source_probabilities,
        production_probabilities,
        rtol=0,
        atol=1e-12,
    ):
        maximum_difference = float(
            np.max(np.abs(source_probabilities - production_probabilities))
        )
        raise ValueError(
            "Le pipeline empaquete ne reproduit pas les scores du modele source "
            f"(ecart maximal {maximum_difference:.3g})."
        )

    predictions = (production_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        partitions.validation_labels,
        predictions,
        labels=[0, 1],
    ).ravel()
    metrics = {
        "validation_average_precision": average_precision_score(
            partitions.validation_labels, production_probabilities
        ),
        "validation_roc_auc": roc_auc_score(
            partitions.validation_labels, production_probabilities
        ),
        "validation_accuracy": accuracy_score(
            partitions.validation_labels, predictions
        ),
        "validation_precision": precision_score(
            partitions.validation_labels, predictions, zero_division=0
        ),
        "validation_recall": recall_score(
            partitions.validation_labels, predictions, zero_division=0
        ),
        "validation_f1": f1_score(
            partitions.validation_labels, predictions, zero_division=0
        ),
        "validation_tn": int(tn),
        "validation_fp": int(fp),
        "validation_fn": int(fn),
        "validation_tp": int(tp),
    }

    input_example = partitions.train_features.head(5)
    signature = infer_signature(input_example, production_pipeline.predict(input_example))
    serialized_model = skops_io.dumps(production_pipeline)
    trusted_types = validate_model_trusted_types(
        skops_io.get_untrusted_types(data=serialized_model)
    )

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=run_name,
        tags={
            "run_type": "production_bundle",
            "model_type": "end_to_end_fraud_pipeline",
            "model_name": "xgboost__none",
            "source_model_run_id": source_model_run.info.run_id,
            "threshold_calibration_run_id": threshold_run.info.run_id,
            "split_protocol": "stratified_70_15_15",
            "test_evaluation_performed": "false",
            "pipeline_fingerprint": fingerprint,
        },
    ) as bundle_run:
        mlflow.log_params(
            {
                "decision_threshold": threshold,
                "threshold_selection_metric": "F1",
                "feature_count": len(FEATURE_COLUMNS),
                "random_state": RANDOM_STATE,
                "amount_iqr_lower_bound": float(
                    production_pipeline.named_steps["preprocessing"].amount_lower_bound_
                ),
                "amount_iqr_upper_bound": float(
                    production_pipeline.named_steps["preprocessing"].amount_upper_bound_
                ),
                "source_model_run_id": source_model_run.info.run_id,
                "threshold_calibration_run_id": threshold_run.info.run_id,
            }
        )
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        mlflow.log_artifact(str(partitions.raw_pointer), artifact_path="data-version")
        mlflow.log_artifact(
            str(partitions.processed_pointer), artifact_path="data-version"
        )
        mlflow.sklearn.log_model(
            sk_model=production_pipeline,
            name="model",
            input_example=input_example,
            signature=signature,
            skops_trusted_types=trusted_types,
        )

    model_uri = f"runs:/{bundle_run.info.run_id}/model"
    bundle_path = _export_runtime_bundle(
        resolved_root,
        model_uri,
        bundle_run.info.run_id,
        threshold,
    )
    print(f"Pipeline empaquete : {model_uri}")
    print(f"Bundle Docker exporte : {bundle_path}")
    print(f"Seuil de decision : {threshold:.10f}")
    print(
        "Validation : "
        f"AP={metrics['validation_average_precision']:.4f}, "
        f"F1={metrics['validation_f1']:.4f}, "
        f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
    )
    return model_uri


def main() -> None:
    package_selected_model()


if __name__ == "__main__":
    main()
