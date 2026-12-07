import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from scripts.api_imdb import create_app
from scripts.avaliar_modelos import criar_pipeline, criar_random_forest
from scripts.model_features import UNAVAILABLE_CATEGORY_TOKEN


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
                    "decade": (1980 + index) // 10 * 10,
                    "genreCount": 2 if index % 2 else 1,
                    "countries": "us" if index % 2 else "gb",
                    "languages": "en",
                    "directors": f"nm{index % 5:07d}",
                    "writers": f"nm{index % 7:07d}",
                    "cast": f"nm{index % 11:07d}",
                    "averageRating": 4.0 + index % 6,
                }
                for index in range(40)
            ]
        )
        cls.model = criar_pipeline(criar_random_forest())
        cls.model.fit(data.drop(columns=["averageRating"]), data["averageRating"])
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.people_path = Path(cls.temporary_directory.name) / "imdb_people.csv"
        pd.DataFrame(
            [
                ["nm0000000", "Test Director"],
                ["nm0000001", "Test Writer"],
                ["nm0000002", "Test Actor"],
            ],
            columns=["nconst", "primaryName"],
        ).to_csv(cls.people_path, index=False)
        cls.titles_path = Path(cls.temporary_directory.name) / "imdb_titles.csv"
        pd.DataFrame(
            [
                ["tt0111161", "The Shawshank Redemption", "movie", 1994, 9.3, 3271401],
                ["tt9999999", "Sample Redemption", "movie", 2000, 7.2, 100],
            ],
            columns=[
                "tconst",
                "primaryTitle",
                "titleType",
                "startYear",
                "averageRating",
                "numVotes",
            ],
        ).to_csv(cls.titles_path, index=False)
        cls.client = TestClient(
            create_app(
                model=cls.model,
                people_path=cls.people_path,
                titles_path=cls.titles_path,
                model_metadata={
                    "modelVersion": "test",
                    "modelName": "Test Random Forest",
                    "trainedAt": "2026-12-06T00:00:00+00:00",
                    "trainingRows": 40,
                    "validationMetrics": [],
                },
            )
        )
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.temporary_directory.cleanup()

    def test_health_and_genre_endpoints(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        genres = self.client.get("/genres").json()["genres"]
        self.assertIn("drama", genres)
        self.assertIn("comedy", genres)
        self.assertIn("us", self.client.get("/feature-options").json()["countries"])

    def test_model_info_and_people_search(self):
        info = self.client.get("/model-info")
        people = self.client.get("/people", params={"q": "Test"})

        self.assertEqual(info.status_code, 200)
        self.assertEqual(info.json()["modelVersion"], "test")
        self.assertEqual(people.json()["people"][0]["name"], "Test Actor")

    def test_title_lookup_returns_recorded_rating_by_title_or_imdb_id(self):
        by_title = self.client.get("/titles", params={"q": "Shawshank Redemption"})
        by_id = self.client.get("/titles", params={"q": "tt0111161"})
        not_found = self.client.get("/titles", params={"q": "not-a-real-film"})

        self.assertEqual(by_title.status_code, 200)
        self.assertEqual(by_title.json()["titles"][0]["rating"], 9.3)
        self.assertEqual(by_title.json()["titles"][0]["numVotes"], 3271401)
        self.assertEqual(by_id.json()["titles"][0]["id"], "tt0111161")
        self.assertEqual(by_id.json()["titles"][0]["rating"], 9.3)
        self.assertEqual(not_found.json()["titles"], [])

    def test_title_lookup_explains_when_processed_data_is_missing(self):
        missing_catalog = Path(self.temporary_directory.name) / "missing.csv"
        with TestClient(
            create_app(
                model=self.model,
                people_path=self.people_path,
                titles_path=missing_catalog,
                model_metadata={"modelVersion": "test"},
            )
        ) as client:
            response = client.get("/titles", params={"q": "Shawshank"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("prepare os dados", response.json()["detail"])

    def test_homepage_serves_the_portuguese_prediction_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Estime a nota de um título", response.text)
        self.assertIn('fetch("/predict"', response.text)
        self.assertIn('fetch("/model-info")', response.text)
        self.assertIn('fetch("/titles?q="', response.text)
        self.assertIn('id="result-interval"', response.text)

    def test_predict_returns_a_rating_for_supported_input(self):
        response = self.client.post(
            "/predict",
            json={
                "titleType": "movie",
                "startYear": 2026,
                "runtimeMinutes": 110,
                "genres": ["Drama", "Comedy", "Drama"],
                "countries": ["US"],
                "languages": ["EN"],
                "directors": ["nm0000000"],
                "writers": ["nm0000001"],
                "cast": ["nm0000002"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("estimatedRating", response.json())
        self.assertLessEqual(response.json()["lowerBound"], response.json()["upperBound"])
        self.assertTrue(response.json()["explanations"])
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

    def test_predict_rejects_person_id_not_in_lookup(self):
        response = self.client.post(
            "/predict",
            json={
                "titleType": "movie",
                "startYear": 2026,
                "runtimeMinutes": 110,
                "genres": ["Drama"],
                "directors": ["nm-unknown"],
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_basic_profile_hides_unavailable_options_and_explanations(self):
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
                }
                for index in range(40)
            ]
        )
        basic_model = criar_pipeline(criar_random_forest())
        basic_model.fit(data.drop(columns=["averageRating"]), data["averageRating"])
        with tempfile.TemporaryDirectory() as temporary_directory:
            people_path = Path(temporary_directory) / "imdb_people.csv"
            pd.DataFrame(columns=["nconst", "primaryName"]).to_csv(
                people_path, index=False
            )
            with TestClient(
                create_app(
                    model=basic_model,
                    people_path=people_path,
                    titles_path=Path(temporary_directory) / "missing-titles.csv",
                    model_metadata={"featureProfile": "basico"},
                )
            ) as client:
                options = client.get("/feature-options").json()
                prediction = client.post(
                    "/predict",
                    json={
                        "titleType": "movie",
                        "startYear": 2026,
                        "runtimeMinutes": 110,
                        "genres": ["Drama"],
                    },
                )

        self.assertEqual(options["countries"], [])
        self.assertEqual(options["languages"], [])
        self.assertEqual(prediction.status_code, 200)
        explained_features = {
            explanation["feature"] for explanation in prediction.json()["explanations"]
        }
        self.assertNotIn("países", explained_features)
        self.assertNotIn("idiomas", explained_features)

    def test_startup_explains_how_to_create_a_missing_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_model_path = Path(temporary_directory) / "missing.joblib"
            client = TestClient(create_app(model_path=missing_model_path))

            with self.assertRaisesRegex(RuntimeError, "treinar_modelo_campeao"):
                client.__enter__()


if __name__ == "__main__":
    unittest.main()
