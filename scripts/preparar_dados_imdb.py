"""Download and prepare the public IMDb title and ratings datasets."""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

from scripts.model_features import UNAVAILABLE_CATEGORY_TOKEN


DATASET_URL = "https://datasets.imdbws.com"
TITLE_TYPES = {"movie", "tvMovie", "tvSeries", "tvMiniSeries"}
MAX_RUNTIME_MINUTES = 600
BASIC_COLUMNS = [
    "tconst",
    "titleType",
    "primaryTitle",
    "isAdult",
    "startYear",
    "runtimeMinutes",
    "genres",
]
OUTPUT_COLUMNS = [
    "tconst",
    "titleType",
    "primaryTitle",
    "startYear",
    "runtimeMinutes",
    "genres",
    "averageRating",
    "numVotes",
]
ENRICHMENT_FILES = (
    "title.crew.tsv.gz",
    "title.principals.tsv.gz",
    "title.akas.tsv.gz",
    "name.basics.tsv.gz",
)
ENRICHED_COLUMNS = [
    "decade",
    "genreCount",
    "countries",
    "languages",
    "directors",
    "writers",
    "cast",
]


def download_dataset(filename: str, destination: Path, force: bool) -> None:
    """Download an IMDb TSV file unless a local copy already exists."""
    if destination.exists() and not force:
        print(f"Usando arquivo existente: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    url = f"{DATASET_URL}/{filename}"
    print(f"Baixando {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with temporary_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def clean_chunk(
    basics: pd.DataFrame, ratings: pd.DataFrame, min_votes: int
) -> pd.DataFrame:
    """Select eligible IMDb titles and return modeling-ready columns."""
    eligible = basics.loc[
        basics["titleType"].isin(TITLE_TYPES)
        & basics["isAdult"].eq("0")
        & basics["primaryTitle"].notna()
        & basics["startYear"].notna()
        & basics["runtimeMinutes"].notna()
        & basics["genres"].notna()
        & basics["genres"].ne("\\N")
    ].copy()

    eligible["startYear"] = pd.to_numeric(eligible["startYear"], errors="coerce")
    eligible["runtimeMinutes"] = pd.to_numeric(
        eligible["runtimeMinutes"], errors="coerce"
    )
    merged = eligible.merge(ratings, on="tconst", how="inner")
    merged = merged.loc[
        merged["startYear"].notna()
        & merged["runtimeMinutes"].gt(0)
        & merged["runtimeMinutes"].le(MAX_RUNTIME_MINUTES)
        & merged["numVotes"].ge(min_votes)
        & merged["averageRating"].between(0, 10)
    ]
    return merged[OUTPUT_COLUMNS]


def build_dataset(raw_dir: Path, output_path: Path, min_votes: int) -> int:
    """Join IMDb basics and ratings in chunks and atomically write a CSV."""
    basics_path = raw_dir / "title.basics.tsv.gz"
    ratings_path = raw_dir / "title.ratings.tsv.gz"
    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "averageRating", "numVotes"],
        dtype={"tconst": "string"},
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    rows_written = 0
    try:
        for basics_chunk in pd.read_csv(
            basics_path,
            sep="\t",
            na_values="\\N",
            usecols=BASIC_COLUMNS,
            dtype={column: "string" for column in BASIC_COLUMNS},
            chunksize=200_000,
        ):
            cleaned = clean_chunk(basics_chunk, ratings, min_votes)
            if not cleaned.empty:
                cleaned.to_csv(
                    temporary_path,
                    mode="a",
                    header=rows_written == 0,
                    index=False,
                )
                rows_written += len(cleaned)
            print(f"Titulos processados: {rows_written:,}", end="\r")
        if rows_written == 0:
            raise ValueError(
                "Nenhum titulo passou pelos criterios. Verifique os arquivos "
                "baixados e o limite de votos."
            )
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"\nBase salva em {output_path} ({rows_written:,} titulos)")
    return rows_written


def prepare_quick_dataset(raw_dir: Path, output_path: Path, min_votes: int) -> int:
    """Prepare a basic-only dataset without downloading the enrichment files."""
    rows_written = build_dataset(raw_dir, output_path, min_votes)
    data = pd.read_csv(output_path)
    data["decade"] = (data["startYear"] // 10 * 10).astype("int16")
    data["genreCount"] = data["genres"].str.split(",").str.len().astype("int8")
    data["countries"] = UNAVAILABLE_CATEGORY_TOKEN
    data["languages"] = UNAVAILABLE_CATEGORY_TOKEN
    data["directors"] = ""
    data["writers"] = ""
    data["cast"] = ""
    data = data[OUTPUT_COLUMNS + ENRICHED_COLUMNS]

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    people_path = output_path.parent / "imdb_people.csv"
    people_temporary_path = people_path.with_suffix(people_path.suffix + ".tmp")
    try:
        data.to_csv(temporary_path, index=False)
        pd.DataFrame(columns=["nconst", "primaryName"]).to_csv(
            people_temporary_path, index=False
        )
        os.replace(temporary_path, output_path)
        os.replace(people_temporary_path, people_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
        if people_temporary_path.exists():
            people_temporary_path.unlink()
    print(
        "Perfil rapido: sem datasets de elenco, equipe, paises e idiomas. "
        f"Cadastro de pessoas vazio em {people_path}"
    )
    return rows_written


def _read_people_features(raw_dir: Path, title_ids: set[str]) -> tuple[dict, dict, dict]:
    directors_by_title: dict[str, set[str]] = defaultdict(set)
    writers_by_title: dict[str, set[str]] = defaultdict(set)
    cast_by_title: dict[str, set[str]] = defaultdict(set)

    crew_path = raw_dir / "title.crew.tsv.gz"
    for chunk in pd.read_csv(
        crew_path,
        sep="\t",
        usecols=["tconst", "directors", "writers"],
        dtype="string",
        chunksize=250_000,
    ):
        selected = chunk.loc[chunk["tconst"].isin(title_ids)]
        for title_id, directors, writers in selected.itertuples(index=False, name=None):
            if pd.notna(directors) and directors != "\\N":
                directors_by_title[title_id].update(directors.split(","))
            if pd.notna(writers) and writers != "\\N":
                writers_by_title[title_id].update(writers.split(","))

    principals_path = raw_dir / "title.principals.tsv.gz"
    for chunk in pd.read_csv(
        principals_path,
        sep="\t",
        usecols=["tconst", "nconst", "category", "ordering"],
        dtype="string",
        chunksize=500_000,
    ):
        ordering = pd.to_numeric(chunk["ordering"], errors="coerce")
        selected = chunk.loc[
            chunk["tconst"].isin(title_ids)
            & chunk["category"].isin(["actor", "actress"])
            & ordering.le(10)
        ].sort_values(["tconst", "ordering"])
        for title_id, person_id in selected[["tconst", "nconst"]].itertuples(
            index=False, name=None
        ):
            if pd.notna(person_id) and person_id != "\\N":
                cast_by_title[title_id].add(person_id)

    return directors_by_title, writers_by_title, cast_by_title


def _read_alias_features(
    raw_dir: Path, title_ids: set[str]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    countries_by_title: dict[str, set[str]] = defaultdict(set)
    languages_by_title: dict[str, set[str]] = defaultdict(set)
    aliases_path = raw_dir / "title.akas.tsv.gz"
    for chunk in pd.read_csv(
        aliases_path,
        sep="\t",
        usecols=["titleId", "region", "language", "isOriginalTitle"],
        dtype="string",
        chunksize=500_000,
    ):
        selected = chunk.loc[
            chunk["titleId"].isin(title_ids)
            & chunk["isOriginalTitle"].str.strip().eq("1")
        ]
        for title_id, region, language in selected[
            ["titleId", "region", "language"]
        ].itertuples(index=False, name=None):
            if pd.notna(region) and region != "\\N":
                countries_by_title[title_id].add(region.lower())
            if pd.notna(language) and language != "\\N":
                languages_by_title[title_id].add(language.lower())
    return countries_by_title, languages_by_title


def _write_relevant_people(
    raw_dir: Path, output_path: Path, person_ids: set[str]
) -> None:
    people_path = raw_dir / "name.basics.tsv.gz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    remaining_ids = set(person_ids)
    rows: list[pd.DataFrame] = []
    try:
        for chunk in pd.read_csv(
            people_path,
            sep="\t",
            usecols=["nconst", "primaryName"],
            dtype="string",
            chunksize=500_000,
        ):
            selected = chunk.loc[chunk["nconst"].isin(remaining_ids)]
            if not selected.empty:
                rows.append(selected)
                remaining_ids.difference_update(selected["nconst"])
            if not remaining_ids:
                break
        people = (
            pd.concat(rows, ignore_index=True)
            if rows
            else pd.DataFrame(columns=["nconst", "primaryName"])
        )
        people.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def enrich_dataset(raw_dir: Path, output_path: Path) -> int:
    """Add pre-release title features and IMDb person names to the processed data."""
    data = pd.read_csv(output_path, dtype={"tconst": "string"})
    title_ids = set(data["tconst"].dropna())

    directors, writers, cast = _read_people_features(raw_dir, title_ids)
    countries, languages = _read_alias_features(raw_dir, title_ids)

    def joined_values(values: dict[str, set[str]], title_id: str) -> str:
        return ",".join(sorted(values.get(title_id, set())))

    def joined_category_values(values: dict[str, set[str]], title_id: str) -> str:
        return joined_values(values, title_id) or UNAVAILABLE_CATEGORY_TOKEN

    data["decade"] = (data["startYear"] // 10 * 10).astype("int16")
    data["genreCount"] = data["genres"].str.split(",").str.len().astype("int8")
    data["countries"] = data["tconst"].map(
        lambda title_id: joined_category_values(countries, title_id)
    )
    data["languages"] = data["tconst"].map(
        lambda title_id: joined_category_values(languages, title_id)
    )
    data["directors"] = data["tconst"].map(
        lambda title_id: joined_values(directors, title_id)
    )
    data["writers"] = data["tconst"].map(
        lambda title_id: joined_values(writers, title_id)
    )
    data["cast"] = data["tconst"].map(lambda title_id: joined_values(cast, title_id))
    data = data[OUTPUT_COLUMNS + ENRICHED_COLUMNS]

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        data.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    relevant_people = set()
    for column in ("directors", "writers", "cast"):
        relevant_people.update(
            person_id
            for value in data[column]
            for person_id in value.split(",")
            if person_id
        )
    _write_relevant_people(
        raw_dir, output_path.parent / "imdb_people.csv", relevant_people
    )
    return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir", type=Path, default=Path("data/raw"), help="Pasta dos TSVs"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/imdb_titles.csv"),
        help="Caminho do CSV processado",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=100,
        help="Numero minimo de votos IMDb por titulo",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Baixa novamente os TSVs mesmo que ja existam",
    )
    parser.add_argument(
        "--perfil",
        choices=("completo", "rapido"),
        default="completo",
        help="Perfil completo (mais dados) ou rapido (apenas titulos e notas)",
    )
    args = parser.parse_args()
    if args.min_votes < 1:
        parser.error("--min-votes deve ser maior que zero")

    filenames = ["title.basics.tsv.gz", "title.ratings.tsv.gz"]
    if args.perfil == "completo":
        filenames.extend(ENRICHMENT_FILES)
    for filename in filenames:
        download_dataset(filename, args.raw_dir / filename, args.force_download)
    if args.perfil == "rapido":
        rows = prepare_quick_dataset(args.raw_dir, args.output, args.min_votes)
        print(f"Base rapida salva em {args.output} ({rows:,} titulos)")
    else:
        build_dataset(args.raw_dir, args.output, args.min_votes)
        enriched_rows = enrich_dataset(args.raw_dir, args.output)
        print(f"Caracteristicas IMDb enriquecidas: {enriched_rows:,} titulos")


if __name__ == "__main__":
    main()
