"""FastAPI application for ReviewLens Malaysia."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import ValidationError

from . import PACKAGE_VERSION, PROJECT_NAME
from .inference import InferenceEngine
from .schemas import (
    AnalyseResponse,
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReviewInput,
)
from .service import ReviewLensService

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def create_app(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> FastAPI:
    """Create an application with configurable artifact paths for tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_model = model_path or Path(os.getenv("REVIEWLENS_MODEL_PATH", "artifacts/model.joblib"))
        resolved_metadata = metadata_path or Path(
            os.getenv("REVIEWLENS_METADATA_PATH", "artifacts/model_metadata.json")
        )
        app.state.service = ReviewLensService(InferenceEngine(resolved_model, resolved_metadata))
        yield

    application = FastAPI(
        title=PROJECT_NAME,
        version=PACKAGE_VERSION,
        description="Batch sentiment analysis and review triage for mobile app feedback.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Confirm that the application and model loaded successfully."""
        return HealthResponse(status="ready", model_loaded=hasattr(request.app.state, "service"))

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info(request: Request) -> ModelInfoResponse:
        """Return safe model metadata."""
        return ModelInfoResponse(**request.app.state.service.engine.safe_model_info())

    @application.post("/api/v1/predict", response_model=PredictResponse)
    def predict(
        payload: ReviewInput | BatchPredictRequest,
        request: Request,
    ) -> PredictResponse:
        """Predict one review or a small JSON batch."""
        reviews = payload.reviews if isinstance(payload, BatchPredictRequest) else [payload]
        return PredictResponse(results=request.app.state.service.predict_reviews(reviews))

    @application.post("/api/v1/analyse", response_model=AnalyseResponse)
    async def analyse(
        request: Request,
        file: Annotated[UploadFile, File(description="CSV with required text column")],
    ) -> AnalyseResponse:
        """Analyse a CSV upload without retaining its contents."""
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="CSV exceeds the 5 MB upload limit.")
        try:
            frame = pd.read_csv(BytesIO(content))
            return request.app.state.service.analyse_frame(frame)
        except (pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=422, detail="Upload is not a readable UTF-8 CSV.") from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return application


app = create_app()
