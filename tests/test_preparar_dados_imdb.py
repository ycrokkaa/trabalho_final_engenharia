import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.preparar_dados_imdb import (
    build_dataset,
    clean_chunk,
    enrich_dataset,
    main as preparar_main,
    prepare_quick_dataset,
)
from scripts.model_features import UNAVAILABLE_CATEGORY_TOKEN


class CleanChunkTests(unittest.TestCase):
    def test_keeps_eligible_titles_and_excludes_invalid_rows(self):
        basics = pd.DataFrame(
            [
                ["tt1", "movie", "Film", "0", "2020", "100", "Drama"],
                ["tt2", "tvSeries", "Series", "0", "2021", "45", "Comedy"],
                ["tt3", "short", "Short", "0", "2020", "10", "Drama"],
                ["tt4", "movie", "Adult", "1", "2020", "90", "Drama"],
                ["tt5", "movie", "No genre", "0", "2020", "90", "\\N"],
                ["tt6", "movie", "No runtime", "0", "2020", "\\N", "Drama"],
                ["tt7", "movie", "Implausible runtime", "0", "2020", "601", "Drama"],
                ["tt8", "movie", "Ten-hour film", "0", "2020", "600", "Drama"],
            ],
            columns=[
                "tconst",
                "titleType",
                "primaryTitle",
                "isAdult",
                "startYear",
                "runtimeMinutes",
                "genres",
            ],
        )
        ratings = pd.DataFrame(
            [
                ["tt1", 7.5, 120],
                ["tt2", 8.0, 99],
                ["tt3", 6.0, 500],
                ["tt4", 5.0, 500],
                ["tt5", 6.0, 500],
                ["tt6", 6.0, 500],
                ["tt7", 7.0, 500],
                ["tt8", 7.0, 500],
            ],
            columns=["tconst", "averageRating", "numVotes"],
        )

        result = clean_chunk(basics, ratings, min_votes=100)

        self.assertEqual(result["tconst"].tolist(), ["tt1", "tt8"])
        self.assertFalse(result["runtimeMinutes"].gt(600).any())
        self.assertEqual(
            result.columns.tolist(),
            [
                "tconst",
                "titleType",
                "primaryTitle",
                "startYear",
                "runtimeMinutes",
                "genres",
                "averageRating",
                "numVotes",
            ],
        )

    def test_build_dataset_reads_tsv_files_and_writes_processed_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            basics = pd.DataFrame(
                [
                    ["tt1", "movie", "Film", "0", "2020", "100", "Drama"],
                    ["tt2", "short", "Short", "0", "2020", "10", "Drama"],
                ],
                columns=[
                    "tconst",
                    "titleType",
                    "primaryTitle",
                    "isAdult",
                    "startYear",
                    "runtimeMinutes",
                    "genres",
                ],
            )
            ratings = pd.DataFrame(
                [["tt1", 7.5, 120], ["tt2", 6.0, 500]],
                columns=["tconst", "averageRating", "numVotes"],
            )
            basics.to_csv(
                raw_dir / "title.basics.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            ratings.to_csv(
                raw_dir / "title.ratings.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            output_path = root / "processed" / "titles.csv"

            rows_written = build_dataset(raw_dir, output_path, min_votes=100)

            result = pd.read_csv(output_path)
            self.assertEqual(rows_written, 1)
            self.assertEqual(result["tconst"].tolist(), ["tt1"])
            self.assertEqual(result["averageRating"].tolist(), [7.5])

    def test_enrichment_adds_pre_release_features_and_person_names(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            processed_path = root / "processed" / "titles.csv"
            processed_path.parent.mkdir()
            pd.DataFrame(
                [
                    ["tt1", "movie", "Film", 2020, 100, "Drama,Comedy", 7.5, 120],
                    ["tt2", "movie", "Film Two", 2019, 90, "Drama", 6.5, 110],
                ],
                columns=[
                    "tconst",
                    "titleType",
                    "primaryTitle",
                    "startYear",
                    "runtimeMinutes",
                    "genres",
                    "averageRating",
                    "numVotes",
                ],
            ).to_csv(processed_path, index=False)
            pd.DataFrame(
                [["tt1", "nm1", "nm2"]],
                columns=["tconst", "directors", "writers"],
            ).to_csv(
                raw_dir / "title.crew.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            pd.DataFrame(
                [["tt1", "nm3", "actor", 1], ["tt1", "nm4", "actress", 2]],
                columns=["tconst", "nconst", "category", "ordering"],
            ).to_csv(
                raw_dir / "title.principals.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            pd.DataFrame(
                [["tt1", "US", "en", 1], ["tt1", "FR", "fr", 0]],
                columns=["titleId", "region", "language", "isOriginalTitle"],
            ).to_csv(
                raw_dir / "title.akas.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            pd.DataFrame(
                [
                    ["nm1", "Director One"],
                    ["nm2", "Writer Two"],
                    ["nm3", "Actor Three"],
                    ["nm4", "Actor Four"],
                ],
                columns=["nconst", "primaryName"],
            ).to_csv(
                raw_dir / "name.basics.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )

            enriched_rows = enrich_dataset(raw_dir, processed_path)

            result = pd.read_csv(processed_path)
            people = pd.read_csv(processed_path.parent / "imdb_people.csv")
            self.assertEqual(enriched_rows, 2)
            self.assertEqual(result.loc[0, "decade"], 2020)
            self.assertEqual(result.loc[0, "genreCount"], 2)
            self.assertEqual(result.loc[0, "countries"], "us")
            self.assertEqual(result.loc[0, "languages"], "en")
            self.assertEqual(result.loc[0, "directors"], "nm1")
            self.assertEqual(result.loc[0, "writers"], "nm2")
            self.assertEqual(result.loc[0, "cast"], "nm3,nm4")
            self.assertEqual(result.loc[1, "countries"], UNAVAILABLE_CATEGORY_TOKEN)
            self.assertEqual(result.loc[1, "languages"], UNAVAILABLE_CATEGORY_TOKEN)
            self.assertEqual(set(people["nconst"]), {"nm1", "nm2", "nm3", "nm4"})

    def test_quick_profile_needs_only_basics_and_ratings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            pd.DataFrame(
                [["tt1", "movie", "Film", "0", "2020", "100", "Drama"]],
                columns=[
                    "tconst",
                    "titleType",
                    "primaryTitle",
                    "isAdult",
                    "startYear",
                    "runtimeMinutes",
                    "genres",
                ],
            ).to_csv(
                raw_dir / "title.basics.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            pd.DataFrame(
                [["tt1", 7.5, 120]],
                columns=["tconst", "averageRating", "numVotes"],
            ).to_csv(
                raw_dir / "title.ratings.tsv.gz",
                sep="\t",
                index=False,
                compression="gzip",
            )
            output_path = root / "processed" / "titles.csv"

            rows_written = prepare_quick_dataset(raw_dir, output_path, min_votes=100)

            result = pd.read_csv(output_path)
            people = pd.read_csv(output_path.parent / "imdb_people.csv")
            self.assertEqual(rows_written, 1)
            self.assertEqual(result.loc[0, "countries"], UNAVAILABLE_CATEGORY_TOKEN)
            self.assertEqual(result.loc[0, "languages"], UNAVAILABLE_CATEGORY_TOKEN)
            self.assertTrue(
                result.loc[0, ["directors", "writers", "cast"]].isna().all()
            )
            self.assertEqual(people.columns.tolist(), ["nconst", "primaryName"])
            self.assertTrue(people.empty)

    def test_quick_cli_downloads_only_basic_title_and_rating_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_dir = root / "raw"
            output_path = root / "processed" / "titles.csv"
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "preparar_dados_imdb",
                        "--raw-dir",
                        str(raw_dir),
                        "--output",
                        str(output_path),
                        "--perfil",
                        "rapido",
                    ],
                ),
                patch("scripts.preparar_dados_imdb.download_dataset") as download,
                patch(
                    "scripts.preparar_dados_imdb.prepare_quick_dataset",
                    return_value=1,
                ),
            ):
                preparar_main()

        downloaded_files = {call.args[0] for call in download.call_args_list}
        self.assertEqual(
            downloaded_files,
            {"title.basics.tsv.gz", "title.ratings.tsv.gz"},
        )


if __name__ == "__main__":
    unittest.main()
