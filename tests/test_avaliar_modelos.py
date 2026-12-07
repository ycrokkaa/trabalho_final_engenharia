import unittest

import pandas as pd

from scripts.avaliar_modelos import avaliar_modelos, comparar_modelos


class CompararModelosTests(unittest.TestCase):
    def test_compares_candidates_with_cv_and_temporal_predictions(self):
        data = pd.DataFrame(
            [
                {
                    "tconst": f"tt{index}",
                    "startYear": 1980 + index,
                    "runtimeMinutes": 80 + index,
                    "genres": "Drama,Comedy" if index % 2 else "Action",
                    "titleType": "movie" if index % 3 else "tvSeries",
                    "decade": (1980 + index) // 10 * 10,
                    "genreCount": 2 if index % 2 else 1,
                    "countries": "us" if index % 2 else "gb",
                    "languages": "en",
                    "directors": f"nm{index % 5:07d}",
                    "writers": f"nm{index % 7:07d}",
                    "cast": f"nm{index % 11:07d}",
                    "averageRating": 4.0 + index % 6,
                    "numVotes": 100 + index,
                }
                for index in range(40)
            ]
        )
        data.loc[0, ["countries", "languages", "directors", "writers", "cast"]] = None

        results, predictions = avaliar_modelos(data, cv_sample_limit=40)

        self.assertEqual(
            set(results["modelo"]),
            {
                "Baseline (media)",
                "Regressao Ridge",
                "Random Forest (20/5)",
                "HistGradientBoosting",
                "Random Forest (busca)",
            },
        )
        self.assertIn("validacao_cruzada_3_folds", set(results["avaliacao"]))
        self.assertIn("holdout_temporal", set(results["avaliacao"]))
        self.assertIn("cv_mae_media", results.columns)
        cv_results = results.loc[
            results["avaliacao"].eq("validacao_cruzada_3_folds")
        ]
        self.assertTrue(cv_results[["mae", "rmse", "r2"]].notna().all().all())
        self.assertTrue(predictions["predictedRating"].between(1, 10).all())
        self.assertTrue(predictions["averageRating"].between(0, 10).all())

    def test_rejects_missing_model_features(self):
        data = pd.DataFrame({"startYear": [2020], "averageRating": [7.0]})

        with self.assertRaisesRegex(ValueError, "Colunas obrigatorias ausentes"):
            comparar_modelos(data)


if __name__ == "__main__":
    unittest.main()
