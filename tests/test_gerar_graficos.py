import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.gerar_graficos import gerar_graficos


class GerarGraficosTests(unittest.TestCase):
    def test_creates_three_plots_and_type_error_summary(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_path = root / "titles.csv"
            predictions_path = root / "predictions.csv"
            output_dir = root / "reports" / "figures"
            pd.DataFrame(
                {"averageRating": [4.0, 6.0, 8.0, 9.0]}
            ).to_csv(data_path, index=False)
            pd.DataFrame(
                [
                    ["movie", 6.0, 5.5, "Modelo A"],
                    ["movie", 8.0, 7.0, "Modelo A"],
                    ["tvSeries", 7.0, 6.5, "Modelo A"],
                    ["tvSeries", 9.0, 8.0, "Modelo A"],
                ],
                columns=["titleType", "averageRating", "predictedRating", "model"],
            ).to_csv(predictions_path, index=False)

            paths = gerar_graficos(data_path, predictions_path, output_dir)

            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.is_file() for path in paths.values()))
            summary = pd.read_csv(root / "reports" / "erro_por_tipo_titulo.csv")
            self.assertEqual(set(summary["titleType"]), {"Filme", "Série"})
            self.assertTrue(summary["mae"].gt(0).all())


if __name__ == "__main__":
    unittest.main()
