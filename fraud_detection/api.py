from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.inference import FraudPredictor, default_tracking_uri

MAX_API_BATCH_SIZE = 1000


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transactions: Annotated[
        list[dict[str, float]],
        Field(min_length=1, max_length=MAX_API_BATCH_SIZE),
    ]


class Prediction(BaseModel):
    fraud_probability: float
    decision_threshold: float
    is_fraud: bool


class PredictionResponse(BaseModel):
    predictions: list[Prediction]


def create_app(predictor: FraudPredictor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        model_path = os.environ.get("FRAUD_MODEL_PATH")
        if predictor is not None:
            app.state.predictor = predictor
        elif model_path:
            app.state.predictor = FraudPredictor.from_local_bundle(model_path)
        else:
            model_uri = os.environ.get("FRAUD_MODEL_URI")
            if not model_uri:
                raise RuntimeError(
                    "Definir FRAUD_MODEL_PATH (bundle Docker) ou FRAUD_MODEL_URI "
                    "(tracking MLflow local)."
                )
            tracking_uri = os.environ.get(
                "MLFLOW_TRACKING_URI", default_tracking_uri()
            )
            app.state.predictor = FraudPredictor.from_mlflow(model_uri, tracking_uri)
        yield

    app = FastAPI(
        title="Fraud Detection API",
        description="Scoring local de transactions avec le pipeline MLflow versionne.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if not hasattr(request.app.state, "predictor"):
            raise HTTPException(status_code=503, detail="Le modele n'est pas charge.")
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        predictor_instance: FraudPredictor = request.app.state.predictor
        try:
            prediction_frame = predictor_instance.predict(
                pd.DataFrame(payload.transactions)
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return PredictionResponse(
            predictions=prediction_frame.to_dict(orient="records")
        )

    return app


app = create_app()
