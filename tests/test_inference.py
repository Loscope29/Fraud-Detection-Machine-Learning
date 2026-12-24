import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from fraud_detection import inference
from fraud_detection.api import create_app
from fraud_detection.feature_schema import FEATURE_COLUMNS
from fraud_detection.inference import FraudPredictor, score_csv


class ExampleModel:
    def predict_proba(self, features):
        positive_probability = np.clip(features["V1"].to_numpy(), 0, 1)
        return np.column_stack((1 - positive_probability, positive_probability))


def sample_features() -> pd.DataFrame:
    return pd.DataFrame(
        [{column: (0.8 if column == "V1" else 0.0) for column in FEATURE_COLUMNS}]
    )


@pytest.fixture
def predictor():
    return FraudPredictor(ExampleModel(), threshold=0.5, model_uri="test")


def test_predictor_applies_the_calibrated_threshold(predictor):
    results = predictor.predict(sample_features())

    assert results.loc[0, "fraud_probability"] == pytest.approx(0.8)
    assert results.loc[0, "decision_threshold"] == pytest.approx(0.5)
    assert bool(results.loc[0, "is_fraud"])


def test_local_bundle_loads_the_exported_threshold(monkeypatch, tmp_path):
    metadata_path = tmp_path / "fraud_model_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_type": "end_to_end_fraud_pipeline",
                "feature_columns": list(FEATURE_COLUMNS),
                "decision_threshold": 0.3,
            }
        ),
        encoding="utf-8",
    )
    model_path = tmp_path / "model.skops"
    model_path.write_bytes(b"serialized model")
    monkeypatch.setattr(
        inference,
        "skops_io",
        SimpleNamespace(
            get_untrusted_types=lambda file: [
                "fraud_detection.preprocessing.FraudPreprocessor"
            ],
            load=lambda file, trusted: ExampleModel(),
        ),
    )

    loaded_predictor = FraudPredictor.from_local_bundle(tmp_path)
    prediction = loaded_predictor.predict(sample_features())

    assert loaded_predictor.threshold == pytest.approx(0.3)
    assert prediction.loc[0, "is_fraud"]


def test_local_bundle_rejects_untrusted_model_types(monkeypatch, tmp_path):
    metadata_path = tmp_path / "fraud_model_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_type": "end_to_end_fraud_pipeline",
                "feature_columns": list(FEATURE_COLUMNS),
                "decision_threshold": 0.3,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.skops").write_bytes(b"serialized model")
    monkeypatch.setattr(
        inference,
        "skops_io",
        SimpleNamespace(
            get_untrusted_types=lambda file: ["builtins.eval"],
            load=lambda file, trusted: pytest.fail("untrusted model types must not load"),
        ),
    )

    with pytest.raises(ValueError, match="non approuves"):
        FraudPredictor.from_local_bundle(tmp_path)


def test_batch_scoring_writes_features_and_predictions(predictor, tmp_path):
    input_path = tmp_path / "transactions.csv"
    output_path = tmp_path / "scored" / "transactions_scored.csv"
    sample_features().to_csv(input_path, index=False)

    count = score_csv(input_path, output_path, predictor)

    output = pd.read_csv(output_path)
    assert count == 1
    assert len(output) == 1
    assert output.loc[0, "is_fraud"]


def test_batch_scoring_does_not_overwrite_input(predictor, tmp_path):
    input_path = tmp_path / "transactions.csv"
    sample_features().to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="ecraser"):
        score_csv(input_path, input_path, predictor)


def test_api_health_and_prediction(predictor):
    with TestClient(create_app(predictor)) as client:
        health = client.get("/health")
        prediction = client.post(
            "/predict",
            json={"transactions": sample_features().to_dict(orient="records")},
        )

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert prediction.status_code == 200
    assert prediction.json()["predictions"][0]["is_fraud"] is True


def test_api_rejects_invalid_feature_schema(predictor):
    transaction = sample_features().drop(columns="V1").to_dict(orient="records")
    with TestClient(create_app(predictor)) as client:
        response = client.post("/predict", json={"transactions": transaction})

    assert response.status_code == 422
