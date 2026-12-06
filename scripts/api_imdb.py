"""HTTP API for IMDb rating predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.pipeline import Pipeline


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "modelo_imdb.joblib"
WEB_PAGE_PATH = Path(__file__).resolve().parents[1] / "static" / "index.html"


class PredictionRequest(BaseModel):
    """Movie or series features accepted by the prediction endpoint."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    title_type: Literal["movie", "tvMovie", "tvSeries", "tvMiniSeries"] = Field(
        alias="titleType"
    )
    start_year: int = Field(alias="startYear", ge=1888, le=2100)
    runtime_minutes: int = Field(alias="runtimeMinutes", ge=1, le=600)
    genres: list[str] = Field(min_length=1, max_length=5)

    @field_validator("genres")
    @classmethod
    def normalize_genres(cls, genres: list[str]) -> list[str]:
        normalized = [genre.strip() for genre in genres]
        if any(not genre for genre in normalized):
            raise ValueError("Cada genero deve conter texto.")
        return list(dict.fromkeys(normalized))


class PredictionResponse(BaseModel):
    """IMDb rating estimate returned by the prediction endpoint."""

    model_config = ConfigDict(populate_by_name=True)

    estimated_rating: float = Field(alias="estimatedRating")
    rating_scale: str = Field(default="IMDb 1-10", alias="ratingScale")


def create_app(
    model_path: Path = MODEL_PATH, model: Pipeline | None = None
) -> FastAPI:
    """Create the API and load the trained artifact when the service starts."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        loaded_model = model
        if loaded_model is None:
            if not model_path.is_file():
                raise RuntimeError(
                    f"Modelo nao encontrado em {model_path}. "
                    "Execute `python -m scripts.treinar_modelo_campeao` antes "
                    "de iniciar a API."
                )
            loaded_model = joblib.load(model_path)

        vectorizer = loaded_model.named_steps["preprocessamento"].named_transformers_[
            "generos"
        ]
        application.state.model = loaded_model
        application.state.genres = set(vectorizer.get_feature_names_out())
        yield

    application = FastAPI(
        title="Previsao de Nota IMDb",
        description="Estima a nota IMDb de filmes e series a partir de seus dados.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(WEB_PAGE_PATH)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/genres")
    def genres(request: Request) -> dict[str, list[str]]:
        return {"genres": sorted(request.app.state.genres)}

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest, request: Request
    ) -> PredictionResponse:
        supported_genres = request.app.state.genres
        normalized_genres = [genre.lower() for genre in payload.genres]
        unsupported_genres = sorted(
            {genre for genre in normalized_genres if genre not in supported_genres}
        )
        if unsupported_genres:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Genero nao encontrado no conjunto de treino.",
                    "unsupportedGenres": unsupported_genres,
                    "useEndpoint": "/genres",
                },
            )

        features = pd.DataFrame(
            [
                {
                    "startYear": payload.start_year,
                    "runtimeMinutes": payload.runtime_minutes,
                    "genres": ",".join(normalized_genres),
                    "titleType": payload.title_type,
                }
            ]
        )
        rating = request.app.state.model.predict(features)[0]
        return PredictionResponse(estimated_rating=round(float(rating), 2))

    return application


app = create_app()
