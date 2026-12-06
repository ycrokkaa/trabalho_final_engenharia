import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.analisar_dados_imdb import gerar_relatorio


class GerarRelatorioTests(unittest.TestCase):
    def test_reports_quality_and_distribution_summaries(self):
        dados = pd.DataFrame(
            [
                ["tt1", "movie", "Film", 2020, 100, "Drama,Comedy", 7.5, 120],
                ["tt2", "tvSeries", "Series", 2021, 45, "Comedy", 8.0, 500],
                ["tt3", "movie", "Long Film", 2019, 700, "Documentary", 6.0, 150],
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
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "titles.csv"
            dados.to_csv(csv_path, index=False)

            report = gerar_relatorio(csv_path)

        self.assertIn("Titulos analisados: 3", report)
        self.assertIn("IDs de titulo duplicados: 0", report)
        self.assertIn("Titulos com duracao acima de 600 minutos: 1", report)
        self.assertIn("Drama: 1", report)


if __name__ == "__main__":
    unittest.main()
