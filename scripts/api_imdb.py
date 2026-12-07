"""HTTP API and Portuguese web interface for IMDb rating predictions."""

from __future__ import annotations

import hashlib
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
    countries: list[str] = Field(default_factory=list, max_length=100)
    languages: list[str] = Field(default_factory=list, max_length=100)
    directors: list[str] = Field(default_factory=list, max_length=100)
    writers: list[str] = Field(default_factory=list, max_length=100)
    cast: list[str] = Field(default_factory=list, max_length=100)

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
    """Exact IMDb record rating or model estimate with tree dispersion."""

    model_config = ConfigDict(populate_by_name=True)

    estimated_rating: float = Field(alias="estimatedRating")
    lower_bound: float = Field(alias="lowerBound")
    upper_bound: float = Field(alias="upperBound")
    rating_scale: str = Field(default="IMDb 1-10", alias="ratingScale")
    uncertainty_method: str = Field(alias="uncertaintyMethod")
    explanations: list[FeatureExplanation]
    result_type: Literal["model_estimate", "exact_match"] = Field(
        default="model_estimate", alias="resultType"
    )
    matched_title: str | None = Field(default=None, alias="matchedTitle")
    matched_title_id: str | None = Field(default=None, alias="matchedTitleId")
    ignored_options: dict[str, list[str]] = Field(
        default_factory=dict, alias="ignoredOptions"
    )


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


def _normalized_tokens(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        values = value
    elif pd.isna(value):
        return ()
    else:
        values = str(value).split(",")
    return tuple(
        sorted(
            {
                str(token).strip().casefold()
                for token in values
                if token is not None
                and str(token).strip()
                and str(token) not in {"\\N", UNAVAILABLE_CATEGORY_TOKEN}
            }
        )
    )


def _feature_signature(
    title_type: str,
    start_year: int,
    runtime_minutes: int,
    genres: object,
    countries: object,
    languages: object,
    directors: object,
    writers: object,
    cast: object,
) -> bytes:
    signature = (
        title_type.strip().casefold(),
        int(start_year),
        int(runtime_minutes),
        _normalized_tokens(genres),
        _normalized_tokens(countries),
        _normalized_tokens(languages),
        _normalized_tokens(directors),
        _normalized_tokens(writers),
        _normalized_tokens(cast),
    )
    serialized = json.dumps(signature, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).digest()


def _read_exact_feature_matches(
    path: Path,
) -> tuple[
    dict[bytes, tuple[int, str | None, str | None, float | None]] | None,
    set[str],
    set[str],
]:
    if not path.is_file():
        return None, set(), set()

    columns = [
        "tconst",
        "primaryTitle",
        "titleType",
        "startYear",
        "runtimeMinutes",
        "genres",
        "countries",
        "languages",
        "directors",
        "writers",
        "cast",
        "averageRating",
    ]
    exact_matches: dict[
        bytes, tuple[int, str | None, str | None, float | None]
    ] = {}
    countries: set[str] = set()
    languages: set[str] = set()
    for chunk in pd.read_csv(
        path,
        usecols=columns,
        dtype={
            "tconst": "string",
            "primaryTitle": "string",
            "titleType": "string",
            "startYear": "Int16",
            "runtimeMinutes": "Int16",
            "genres": "string",
            "countries": "string",
            "languages": "string",
            "directors": "string",
            "writers": "string",
            "cast": "string",
            "averageRating": "float32",
        },
        chunksize=10_000,
    ):
        for (
            title_id,
            title,
            title_type,
            start_year,
            runtime_minutes,
            genres,
            row_countries,
            row_languages,
            directors,
            writers,
            cast,
            rating,
        ) in chunk[columns].itertuples(index=False, name=None):
            country_tokens = _normalized_tokens(row_countries)
            language_tokens = _normalized_tokens(row_languages)
            countries.update(
                token for token in country_tokens if token != UNAVAILABLE_CATEGORY_TOKEN
            )
            languages.update(
                token for token in language_tokens if token != UNAVAILABLE_CATEGORY_TOKEN
            )
            signature = _feature_signature(
                title_type,
                start_year,
                runtime_minutes,
                genres,
                row_countries,
                row_languages,
                directors,
                writers,
                cast,
            )
            previous = exact_matches.get(signature)
            if previous is None:
                exact_matches[signature] = (
                    1,
                    str(title_id),
                    str(title),
                    float(rating),
                )
            else:
                exact_matches[signature] = (previous[0] + 1, None, None, None)

    return exact_matches, countries, languages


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
        application.state.model_countries = _supported_categories(loaded_model, "paises")
        application.state.model_languages = _supported_categories(loaded_model, "idiomas")
        application.state.people = known_people
        application.state.people_records = people_records
        people_records.sort(key=lambda person: (person["name"].casefold(), person["id"]))
        application.state.people_search_keys = [
            person["name"].casefold() for person in people_records
        ]
        (
            application.state.exact_feature_matches,
            catalog_countries,
            catalog_languages,
        ) = _read_exact_feature_matches(titles_file)
        if loaded_metadata.get("featureProfile") == "basico":
            application.state.countries = set()
            application.state.languages = set()
        else:
            application.state.countries = (
                application.state.model_countries | catalog_countries
            )
            application.state.languages = (
                application.state.model_languages | catalog_languages
            )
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

    @application.get("/model-info")
    def model_info(request: Request) -> dict:
        return request.app.state.model_metadata

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest, request: Request
    ) -> PredictionResponse:
        state = request.app.state
        basic_profile = state.model_metadata.get("featureProfile") == "basico"
        match_countries = (
            [UNAVAILABLE_CATEGORY_TOKEN] if basic_profile else payload.countries
        )
        match_languages = (
            [UNAVAILABLE_CATEGORY_TOKEN] if basic_profile else payload.languages
        )
        match_directors = [] if basic_profile else payload.directors
        match_writers = [] if basic_profile else payload.writers
        match_cast = [] if basic_profile else payload.cast
        signature = _feature_signature(
            payload.title_type,
            payload.start_year,
            payload.runtime_minutes,
            payload.genres,
            match_countries,
            match_languages,
            match_directors,
            match_writers,
            match_cast,
        )
        exact_match = (
            state.exact_feature_matches.get(signature)
            if state.exact_feature_matches is not None
            else None
        )
        if (
            not basic_profile
            and exact_match is not None
            and exact_match[0] == 1
            and exact_match[1] is not None
            and exact_match[2] is not None
            and exact_match[3] is not None
        ):
            _, title_id, title, rating = exact_match
            return PredictionResponse(
                estimatedRating=round(rating, 1),
                lowerBound=round(rating, 1),
                upperBound=round(rating, 1),
                uncertaintyMethod="Correspondencia única e exata com um registro do dataset IMDb.",
                explanations=[],
                resultType="exact_match",
                matchedTitle=title,
                matchedTitleId=title_id,
            )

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
        if basic_profile:
            features["countries"] = UNAVAILABLE_CATEGORY_TOKEN
            features["languages"] = UNAVAILABLE_CATEGORY_TOKEN
        else:
            ignored_options = {
                "countries": sorted(
                    set(payload.countries) - state.model_countries
                ),
                "languages": sorted(
                    set(payload.languages) - state.model_languages
                ),
            }
            features["countries"] = ",".join(
                sorted(set(payload.countries) & state.model_countries)
            )
            features["languages"] = ",".join(
                sorted(set(payload.languages) & state.model_languages)
            )
            ignored_options = {
                key: values for key, values in ignored_options.items() if values
            }
        if basic_profile:
            ignored_options = {}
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
            resultType="model_estimate",
            ignoredOptions=ignored_options,
        )

    return application


app = create_app()
