import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from scripts.model_features import UNAVAILABLE_CATEGORY_TOKEN
from scripts.treinar_modelo_campeao import treinar_modelo_campeao


class TreinarModeloCampeaoTests(unittest.TestCase):
    def test_trains_on_all_rows_and_saves_a_predictive_pipeline(self):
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
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "models" / "model.joblib"

            rows_trained = treinar_modelo_campeao(data, model_path)

            loaded_model = joblib.load(model_path)
            prediction = loaded_model.predict(data.iloc[:1])
            metadata = model_path.with_suffix(".metadata.json")
            self.assertTrue(metadata.is_file())
            metadata_contents = json.loads(metadata.read_text(encoding="utf-8"))
            self.assertEqual(metadata_contents["trainingRows"], len(data))
            self.assertEqual(metadata_contents["modelVersion"], "2.0.0")
            self.assertEqual(metadata_contents["trainingMode"], "completo")

        self.assertEqual(rows_trained, len(data))
        self.assertEqual(len(prediction), 1)
        self.assertGreaterEqual(prediction[0], 1.0)
        self.assertLessEqual(prediction[0], 10.0)

    def test_trains_when_every_country_and_language_value_is_missing(self):
        data = pd.DataFrame(
            [
                {
                    "startYear": 1980 + index,
                    "runtimeMinutes": 80 + index,
                    "genres": "Drama" if index % 2 else "Comedy",
                    "titleType": "movie",
                    "decade": (1980 + index) // 10 * 10,
                    "genreCount": 1,
                    "countries": None,
                    "languages": None,
                    "directors": "",
                    "writers": "",
                    "cast": "",
                    "averageRating": 4.0 + index % 6,
                }
                for index in range(40)
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "model.joblib"

            rows_trained = treinar_modelo_campeao(data, model_path, rapido=True)

            model = joblib.load(model_path)
            metadata = json.loads(
                model_path.with_suffix(".metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(rows_trained, len(data))
        self.assertEqual(metadata["featureProfile"], "basico")
        for column in ("paises", "idiomas"):
            vocabulary = model.named_steps["preprocessamento"].named_transformers_[
                column
            ].get_feature_names_out()
            self.assertEqual(vocabulary.tolist(), [UNAVAILABLE_CATEGORY_TOKEN])

    def test_quick_mode_uses_sample_and_marks_basic_profile_without_metrics(self):
        data = pd.DataFrame(
            [
                {
                    "startYear": 1980 + index,
                    "runtimeMinutes": 80 + index,
                    "genres": "Drama" if index % 2 else "Comedy",
                    "titleType": "movie",
                    "decade": (1980 + index) // 10 * 10,
                    "genreCount": 1,
                    "countries": UNAVAILABLE_CATEGORY_TOKEN,
                    "languages": UNAVAILABLE_CATEGORY_TOKEN,
                    "directors": "",
                    "writers": "",
                    "cast": "",
                    "averageRating": 4.0 + index % 6,
                    "numVotes": 100 + index,
                }
                for index in range(40)
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "model.joblib"

            rows_trained = treinar_modelo_campeao(data, model_path, rapido=True)

            metadata = json.loads(
                model_path.with_suffix(".metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(rows_trained, len(data))
        self.assertEqual(metadata["trainingRows"], len(data))
        self.assertEqual(metadata["availableRows"], len(data))
        self.assertEqual(metadata["trainingMode"], "rapido")
        self.assertEqual(metadata["featureProfile"], "basico")
        self.assertIsNone(metadata["validationMetrics"])
        self.assertEqual(metadata["randomForestParameters"]["n_estimators"], 25)


if __name__ == "__main__":
    unittest.main()
