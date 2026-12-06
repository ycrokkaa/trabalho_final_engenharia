import unittest

import pandas as pd

from scripts.avaliar_modelos import comparar_modelos


class CompararModelosTests(unittest.TestCase):
    def test_compares_candidates_on_a_held_out_split(self):
        data = pd.DataFrame(
            [
                {
                    "startYear": 1980 + index,
                    "runtimeMinutes": 80 + index,
                    "genres": "Drama,Comedy" if index % 2 else "Action",
                    "titleType": "movie" if index % 3 else "tvSeries",
                    "averageRating": 4.0 + index % 6,
                    "numVotes": 100 + index,
                }
                for index in range(40)
            ]
        )

        results = comparar_modelos(data)

        self.assertEqual(len(results), 3)
        self.assertEqual(
            set(results["modelo"]),
            {"Baseline (media)", "Regressao Ridge", "Random Forest"},
        )
        self.assertEqual(results.columns.tolist(), ["modelo", "mae", "rmse", "r2"])
        self.assertTrue(results["mae"].is_monotonic_increasing)
        self.assertTrue(results[["mae", "rmse", "r2"]].notna().all().all())

    def test_rejects_missing_model_features(self):
        data = pd.DataFrame({"startYear": [2020], "averageRating": [7.0]})

        with self.assertRaisesRegex(ValueError, "Colunas obrigatorias ausentes"):
            comparar_modelos(data)


if __name__ == "__main__":
    unittest.main()
