"""HTTP API and Portuguese web interface for IMDb rating predictions."""

from __future__ import annotations

import json
from bisect import bisect_left
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.pipeline import Pipeline

from scripts.model_features import UNAVAILABLE_CATEGORY_TOKEN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "modelo_imdb.joblib"
PEOPLE_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_people.csv"
TITLES_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_titles.csv"
WEB_PAGE_PATH = PROJECT_ROOT / "static" / "index.html"


class PredictionRequest(BaseModel):
    """Movie or series features accepted by the prediction endpoint."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    title_type: Literal["movie", "tvMovie", "tvSeries", "tvMiniSeries"] = Field(
        alias="titleType"
    )
    start_year: int = Field(alias="startYear", ge=1888, le=2100)
    runtime_minutes: int = Field(alias="runtimeMinutes", ge=1, le=600)
    genres: list[str] = Field(min_length=1, max_length=5)
    countries: list[str] = Field(default_factory=list, max_length=5)
    languages: list[str] = Field(default_factory=list, max_length=5)
    directors: list[str] = Field(default_factory=list, max_length=5)
    writers: list[str] = Field(default_factory=list, max_length=10)
    cast: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("genres")
    @classmethod
    def normalize_genres(cls, genres: list[str]) -> list[str]:
        normalized = [genre.strip().lower() for genre in genres]
        if any(not genre for genre in normalized):
            raise ValueError("Cada genero deve conter texto.")
        return list(dict.fromkeys(normalized))

    @field_validator("countries", "languages")
    @classmethod
    def normalize_categories(cls, values: list[str]) -> list[str]:
        normalized = [value.strip().lower() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Cada opcao deve conter texto.")
        return list(dict.fromkeys(normalized))

    @field_validator("directors", "writers", "cast")
    @classmethod
    def normalize_people(cls, values: list[str]) -> list[str]:
        normalized = [person_id.strip() for person_id in values]
        if any(not person_id for person_id in normalized):
            raise ValueError("Cada pessoa deve ser selecionada da busca.")
        return list(dict.fromkeys(normalized))


class FeatureExplanation(BaseModel):
    feature: str
    estimated_effect: float = Field(alias="estimatedEffect")
    direction: Literal["aumenta", "reduz", "neutro"]
    reference: str


class PredictionResponse(BaseModel):
    """IMDb rating estimate and approximate tree-dispersion interval."""

    model_config = ConfigDict(populate_by_name=True)

    estimated_rating: float = Field(alias="estimatedRating")
    lower_bound: float = Field(alias="lowerBound")
    upper_bound: float = Field(alias="upperBound")
    rating_scale: str = Field(default="IMDb 1-10", alias="ratingScale")
    uncertainty_method: str = Field(alias="uncertaintyMethod")
    explanations: list[FeatureExplanation]


def _read_people(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    if not path.is_file():
        raise RuntimeError(
            f"Cadastro de pessoas nao encontrado em {path}. "
            "Execute `python -m scripts.preparar_dados_imdb` novamente."
        )
    data = pd.read_csv(path, dtype="string").dropna(subset=["nconst", "primaryName"])
    records = [
        {"id": str(person_id), "name": str(name)}
        for person_id, name in data[["nconst", "primaryName"]].itertuples(
            index=False, name=None
        )
    ]
    return {person["id"]: person["name"] for person in records}, records


def _read_title_catalog(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    data = pd.read_csv(
        path,
        usecols=[
            "tconst",
            "primaryTitle",
            "titleType",
            "startYear",
            "averageRating",
            "numVotes",
        ],
        dtype={
            "tconst": "string",
            "primaryTitle": "string",
            "titleType": "string",
            "startYear": "Int16",
            "averageRating": "float32",
            "numVotes": "Int64",
        },
    ).dropna(
        subset=[
            "tconst",
            "primaryTitle",
            "titleType",
            "startYear",
            "averageRating",
            "numVotes",
        ]
    )
    data["searchTitle"] = data["primaryTitle"].str.casefold()
    return data


def _supported_categories(model: Pipeline, transformer_name: str) -> set[str]:
    vectorizer = model.named_steps["preprocessamento"].named_transformers_[
        transformer_name
    ]
    return set(vectorizer.get_feature_names_out()) - {UNAVAILABLE_CATEGORY_TOKEN}


def _feature_frame(payload: PredictionRequest) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "startYear": payload.start_year,
                "runtimeMinutes": payload.runtime_minutes,
                "genres": ",".join(payload.genres),
                "titleType": payload.title_type,
                "decade": payload.start_year // 10 * 10,
                "genreCount": len(payload.genres),
                "countries": ",".join(payload.countries),
                "languages": ",".join(payload.languages),
                "directors": ",".join(payload.directors),
                "writers": ",".join(payload.writers),
                "cast": ",".join(payload.cast),
            }
        ]
    )


def _tree_interval(model: Pipeline, features: pd.DataFrame) -> tuple[float, float]:
    regressor = model.named_steps["regressor"]
    if not hasattr(regressor, "estimators_"):
        raise RuntimeError("O modelo carregado nao fornece dispersao entre arvores.")
    transformed = model.named_steps["preprocessamento"].transform(features)
    tree_predictions = np.asarray(
        [tree.predict(transformed)[0] for tree in regressor.estimators_],
        dtype=float,
    )
    lower, upper = np.percentile(tree_predictions, [10, 90])
    return float(np.clip(lower, 1, 10)), float(np.clip(upper, 1, 10))


def _explain_prediction(model: Pipeline, features: pd.DataFrame) -> list[dict]:
    prediction = float(model.predict(features)[0])
    references = {
        "startYear": ("ano", 2020, "ano de referência: 2020"),
        "runtimeMinutes": ("duração", 100, "duração de referência: 100 min"),
        "titleType": ("tipo do título", "movie", "filme de cinema"),
        "genres": ("gêneros", "drama", "gênero de referência: drama"),
        "countries": ("países", "us", "país de referência: US"),
        "languages": ("idiomas", "en", "idioma de referência: EN"),
        "directors": ("histórico da direção", "", "sem direção informada"),
        "writers": ("histórico do roteiro", "", "sem roteiro informado"),
        "cast": ("histórico do elenco", "", "sem elenco informado"),
    }
    effects = []
    for column, (label, reference_value, description) in references.items():
        reference = features.copy()
        reference.loc[:, column] = reference_value
        if column in {"startYear", "genres"}:
            reference.loc[:, "decade"] = (
                int(reference_value) // 10 * 10
                if column == "startYear"
                else int(features.iloc[0]["decade"])
            )
        if column == "genres":
            reference.loc[:, "genreCount"] = 1
        reference_prediction = float(model.predict(reference)[0])
        effect = prediction - reference_prediction
        effects.append(
            {
                "feature": label,
                "estimatedEffect": round(effect, 2),
                "direction": (
                    "aumenta" if effect > 0.01 else "reduz" if effect < -0.01 else "neutro"
                ),
                "reference": description,
            }
        )
    return sorted(
        effects,
        key=lambda item: abs(item["estimatedEffect"]),
        reverse=True,
    )[:5]


def create_app(
    model_path: Path = MODEL_PATH,
    model: Pipeline | None = None,
    metadata_path: Path | None = None,
    people_path: Path | None = None,
    model_metadata: dict | None = None,
    titles_path: Path | None = None,
) -> FastAPI:
    """Create the API and load the trained artifact and supporting metadata."""
    metadata_file = metadata_path or model_path.with_suffix(".metadata.json")
    people_file = people_path or PEOPLE_PATH
    titles_file = titles_path or TITLES_PATH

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
            if not metadata_file.is_file():
                raise RuntimeError(
                    f"Metadados do modelo nao encontrados em {metadata_file}. "
                    "Execute `python -m scripts.treinar_modelo_campeao` novamente."
                )
            loaded_model = joblib.load(model_path)
            with metadata_file.open("r", encoding="utf-8") as file:
                loaded_metadata = json.load(file)
            known_people, people_records = _read_people(people_file)
        else:
            loaded_metadata = model_metadata
            if loaded_metadata is None:
                raise RuntimeError("Testes com modelo injetado precisam fornecer metadados.")
            if people_file.is_file():
                known_people, people_records = _read_people(people_file)
            else:
                known_people, people_records = {}, []

        application.state.model = loaded_model
        application.state.model_metadata = loaded_metadata
        application.state.genres = _supported_categories(loaded_model, "generos")
        application.state.countries = _supported_categories(loaded_model, "paises")
        application.state.languages = _supported_categories(loaded_model, "idiomas")
        application.state.people = known_people
        application.state.people_records = people_records
        people_records.sort(key=lambda person: (person["name"].casefold(), person["id"]))
        application.state.people_search_keys = [
            person["name"].casefold() for person in people_records
        ]
        application.state.title_catalog = _read_title_catalog(titles_file)
        yield

    application = FastAPI(
        title="Previsao de Nota IMDb",
        description="Estima notas IMDb com recursos de titulo e historico de profissionais.",
        version="2.0.0",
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

    @application.get("/feature-options")
    def feature_options(request: Request) -> dict[str, list[str]]:
        return {
            "countries": sorted(request.app.state.countries),
            "languages": sorted(request.app.state.languages),
        }

    @application.get("/people")
    def search_people(
        request: Request,
        q: str = Query(min_length=2, max_length=100),
        limit: int = Query(default=10, ge=1, le=20),
    ) -> dict[str, list[dict[str, str]]]:
        query = q.strip().casefold()
        if len(query) < 2:
            raise HTTPException(status_code=422, detail="Digite ao menos duas letras.")
        records = request.app.state.people_records
        keys = request.app.state.people_search_keys
        matches = []
        seen_ids = set()
        index = bisect_left(keys, query)
        while index < len(records) and keys[index].startswith(query):
            person = records[index]
            matches.append(person)
            seen_ids.add(person["id"])
            index += 1
            if len(matches) == limit:
                break
        if len(matches) < limit:
            for person, name in zip(records, keys, strict=True):
                if query in name and person["id"] not in seen_ids:
                    matches.append(person)
                    if len(matches) == limit:
                        break
        return {"people": matches[:limit]}

    @application.get("/titles")
    def search_titles(
        request: Request,
        q: str = Query(min_length=2, max_length=100),
        limit: int = Query(default=10, ge=1, le=20),
    ) -> dict[str, list[dict[str, str | int | float]]]:
        catalog = request.app.state.title_catalog
        if catalog is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Busca de títulos indisponível: prepare os dados com "
                    "`python -m scripts.preparar_dados_imdb`."
                ),
            )

        query = q.strip().casefold()
        if query.startswith("tt"):
            matches = catalog[catalog["tconst"].str.casefold() == query]
        else:
            matches = catalog[
                catalog["searchTitle"].str.contains(query, regex=False, na=False)
            ]
        matches = matches.sort_values(
            ["numVotes", "primaryTitle"], ascending=[False, True]
        ).head(limit)
        titles = [
            {
                "id": str(title_id),
                "title": str(title),
                "titleType": str(title_type),
                "startYear": int(start_year),
                "rating": round(float(rating), 1),
                "numVotes": int(num_votes),
            }
            for title_id, title, title_type, start_year, rating, num_votes in matches[
                [
                    "tconst",
                    "primaryTitle",
                    "titleType",
                    "startYear",
                    "averageRating",
                    "numVotes",
                ]
            ].itertuples(index=False, name=None)
        ]
        return {"titles": titles}

    @application.get("/model-info")
    def model_info(request: Request) -> dict:
        return request.app.state.model_metadata

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest, request: Request
    ) -> PredictionResponse:
        state = request.app.state
        unsupported = {
            "genres": sorted(set(payload.genres) - state.genres),
            "countries": sorted(set(payload.countries) - state.countries),
            "languages": sorted(set(payload.languages) - state.languages),
            "people": sorted(
                (set(payload.directors) | set(payload.writers) | set(payload.cast))
                - set(state.people)
            ),
        }
        unsupported = {key: values for key, values in unsupported.items() if values}
        if unsupported:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Uma ou mais opcoes nao estao disponiveis no modelo.",
                    "unsupported": unsupported,
                    "useEndpoints": ["/genres", "/feature-options", "/people"],
                },
            )

        features = _feature_frame(payload)
        basic_profile = state.model_metadata.get("featureProfile") == "basico"
        if basic_profile:
            features["countries"] = UNAVAILABLE_CATEGORY_TOKEN
            features["languages"] = UNAVAILABLE_CATEGORY_TOKEN
        rating = float(state.model.predict(features)[0])
        lower, upper = _tree_interval(state.model, features)
        explanations = _explain_prediction(state.model, features)
        if basic_profile:
            explanations = [
                explanation
                for explanation in explanations
                if explanation["feature"] not in {"países", "idiomas"}
            ]
        return PredictionResponse(
            estimatedRating=round(float(np.clip(rating, 1, 10)), 2),
            lowerBound=round(lower, 2),
            upperBound=round(upper, 2),
            uncertaintyMethod="Percentis 10-90 das previsoes individuais das arvores; intervalo aproximado, nao calibrado.",
            explanations=explanations,
        )

    return application


app = create_app()
