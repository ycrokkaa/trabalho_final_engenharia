"""Download and prepare the public IMDb title and ratings datasets."""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from pathlib import Path

import pandas as pd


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
    args = parser.parse_args()
    if args.min_votes < 1:
        parser.error("--min-votes deve ser maior que zero")

    for filename in ("title.basics.tsv.gz", "title.ratings.tsv.gz"):
        download_dataset(filename, args.raw_dir / filename, args.force_download)
    build_dataset(args.raw_dir, args.output, args.min_votes)


if __name__ == "__main__":
    main()
