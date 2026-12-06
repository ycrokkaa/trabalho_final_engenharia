import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from scripts.api_imdb import create_app
from scripts.avaliar_modelos import criar_pipeline, criar_random_forest


class ApiIMDbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = pd.DataFrame(
            [
                {
                    "startYear": 1980 + index,
                    "runtimeMinutes": 80 + index,
                    "genres": "Drama,Comedy" if index % 2 else "Action",
                    "titleType": "movie" if index % 3 else "tvSeries",
                    "averageRating": 4.0 + index % 6,
                }
                for index in range(40)
            ]
        )
        cls.model = criar_pipeline(criar_random_forest())
        cls.model.fit(
            data[["startYear", "runtimeMinutes", "genres", "titleType"]],
            data["averageRating"],
        )
        cls.client = TestClient(create_app(model=cls.model))
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_health_and_genre_endpoints(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        genres = self.client.get("/genres").json()["genres"]
        self.assertIn("drama", genres)
        self.assertIn("comedy", genres)

    def test_homepage_serves_the_portuguese_prediction_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Estime a nota de um título", response.text)
        self.assertIn('fetch("/predict"', response.text)

    def test_predict_returns_a_rating_for_supported_input(self):
        response = self.client.post(
            "/predict",
            json={
                "titleType": "movie",
                "startYear": 2026,
                "runtimeMinutes": 110,
                "genres": ["Drama", "Comedy", "Drama"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("estimatedRating", response.json())
        self.assertGreaterEqual(response.json()["estimatedRating"], 1.0)
        self.assertLessEqual(response.json()["estimatedRating"], 10.0)

    def test_predict_rejects_unknown_genre_and_invalid_runtime(self):
        payload = {
            "titleType": "movie",
            "startYear": 2026,
            "runtimeMinutes": 110,
            "genres": ["UnknownGenre"],
        }
        unknown_genre_response = self.client.post("/predict", json=payload)
        invalid_runtime_response = self.client.post(
            "/predict",
            json={**payload, "genres": ["Drama"], "runtimeMinutes": 0},
        )

        self.assertEqual(unknown_genre_response.status_code, 422)
        self.assertEqual(invalid_runtime_response.status_code, 422)

    def test_startup_explains_how_to_create_a_missing_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_model_path = Path(temporary_directory) / "missing.joblib"
            client = TestClient(create_app(model_path=missing_model_path))

            with self.assertRaisesRegex(RuntimeError, "treinar_modelo_campeao"):
                client.__enter__()


if __name__ == "__main__":
    unittest.main()
