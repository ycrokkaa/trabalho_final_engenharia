import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from scripts.treinar_modelo_campeao import treinar_modelo_campeao


class TreinarModeloCampeaoTests(unittest.TestCase):
    def test_trains_on_all_rows_and_saves_a_predictive_pipeline(self):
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
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "models" / "model.joblib"

            rows_trained = treinar_modelo_campeao(data, model_path)

            loaded_model = joblib.load(model_path)
            prediction = loaded_model.predict(data.iloc[:1])

        self.assertEqual(rows_trained, len(data))
        self.assertEqual(len(prediction), 1)
        self.assertGreaterEqual(prediction[0], 1.0)
        self.assertLessEqual(prediction[0], 10.0)


if __name__ == "__main__":
    unittest.main()
