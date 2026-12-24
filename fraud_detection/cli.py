from __future__ import annotations

import argparse
import os
from pathlib import Path

from fraud_detection.inference import FraudPredictor, default_tracking_uri, score_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud-predict",
        description="Scorer un fichier CSV avec le pipeline de fraude empaquete.",
    )
    parser.add_argument("--input", required=True, type=Path, help="CSV avec les 29 variables.")
    parser.add_argument("--output", required=True, type=Path, help="CSV de predictions.")
    parser.add_argument(
        "--model-uri",
        default=os.environ.get("FRAUD_MODEL_URI"),
        help="URI runs:/<run_id>/model; peut aussi etre defini par FRAUD_MODEL_URI.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", default_tracking_uri()),
        help="Tracking MLflow; par defaut la base SQLite locale du projet.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()
    if not arguments.model_uri:
        parser.error("--model-uri ou FRAUD_MODEL_URI est requis.")

    predictor = FraudPredictor.from_mlflow(
        arguments.model_uri,
        arguments.tracking_uri,
    )
    row_count = score_csv(arguments.input, arguments.output, predictor)
    print(f"{row_count} transactions scorees -> {arguments.output.resolve()}")


if __name__ == "__main__":
    main()
