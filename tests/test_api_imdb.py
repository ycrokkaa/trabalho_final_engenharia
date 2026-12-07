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
        cls.title_rows = [
            {
                "tconst": "tt0111161",
                "primaryTitle": "The Shawshank Redemption",
                "titleType": "movie",
                "startYear": 1994,
                "runtimeMinutes": 142,
                "genres": "Drama",
                "countries": "br,ca,fr,gb,us,za",
                "languages": "en,es,fr,ja,ru,sv",
                "directors": "nm0000000",
                "writers": "nm0000001",
                "cast": "nm0000002",
                "averageRating": 9.3,
            },
            {
                "tconst": "tt9999999",
                "primaryTitle": "Sample Redemption",
                "titleType": "movie",
                "startYear": 2000,
                "runtimeMinutes": 100,
                "genres": "Drama",
                "countries": "us",
                "languages": "en",
                "directors": "nm0000000",
                "writers": "nm0000001",
                "cast": "nm0000002",
                "averageRating": 7.2,
            },
        ]
        pd.DataFrame(cls.title_rows).to_csv(cls.titles_path, index=False)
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

    def test_exact_input_match_returns_the_recorded_imdb_rating(self):
        response = self.client.post(
            "/predict",
            json={
                "titleType": "movie",
                "startYear": 1994,
                "runtimeMinutes": 142,
                "genres": ["Drama"],
                "countries": ["US", "GB", "FR", "CA", "BR", "ZA"],
                "languages": ["SV", "RU", "JA", "FR", "ES", "EN"],
                "directors": ["nm0000000"],
                "writers": ["nm0000001"],
                "cast": ["nm0000002"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["resultType"], "exact_match")
        self.assertEqual(response.json()["estimatedRating"], 9.3)
        self.assertEqual(response.json()["matchedTitle"], "The Shawshank Redemption")
        self.assertEqual(response.json()["matchedTitleId"], "tt0111161")
        self.assertEqual(response.json()["lowerBound"], 9.3)
        self.assertEqual(response.json()["upperBound"], 9.3)
        self.assertEqual(response.json()["explanations"], [])

    def test_duplicate_feature_matches_fall_back_to_model_estimate(self):
        duplicate_path = Path(self.temporary_directory.name) / "duplicate_titles.csv"
        duplicate_rows = [
            *self.title_rows,
            {
                **self.title_rows[0],
                "tconst": "tt0111162",
                "primaryTitle": "Another title with same features",
                "averageRating": 8.1,
            },
        ]
        pd.DataFrame(duplicate_rows).to_csv(duplicate_path, index=False)
        with TestClient(
            create_app(
                model=self.model,
                people_path=self.people_path,
                titles_path=duplicate_path,
                model_metadata={"modelVersion": "test"},
            )
        ) as client:
            response = client.post(
                "/predict",
                json={
                    "titleType": "movie",
                    "startYear": 1994,
                    "runtimeMinutes": 142,
                    "genres": ["Drama"],
                    "countries": ["US", "GB", "FR", "CA", "BR", "ZA"],
                    "languages": ["SV", "RU", "JA", "FR", "ES", "EN"],
                    "directors": ["nm0000000"],
                    "writers": ["nm0000001"],
                    "cast": ["nm0000002"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["resultType"], "model_estimate")
        self.assertIsNone(response.json()["matchedTitle"])

    def test_missing_country_and_language_values_match_empty_inputs(self):
        unknown_categories_path = Path(self.temporary_directory.name) / "unknown_categories.csv"
        row = {
            **self.title_rows[1],
            "tconst": "tt9999998",
            "primaryTitle": "Unknown categories",
            "countries": UNAVAILABLE_CATEGORY_TOKEN,
            "languages": UNAVAILABLE_CATEGORY_TOKEN,
        }
        pd.DataFrame([row]).to_csv(unknown_categories_path, index=False)
        with TestClient(
            create_app(
                model=self.model,
                people_path=self.people_path,
                titles_path=unknown_categories_path,
                model_metadata={"modelVersion": "test"},
            )
        ) as client:
            response = client.post(
                "/predict",
                json={
                    "titleType": "movie",
                    "startYear": 2000,
                    "runtimeMinutes": 100,
                    "genres": ["Drama"],
                    "directors": ["nm0000000"],
                    "writers": ["nm0000001"],
                    "cast": ["nm0000002"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["resultType"], "exact_match")
        self.assertEqual(response.json()["estimatedRating"], 7.2)

    def test_prediction_still_works_without_processed_data(self):
        missing_catalog = Path(self.temporary_directory.name) / "missing.csv"
        with TestClient(
            create_app(
                model=self.model,
                people_path=self.people_path,
                titles_path=missing_catalog,
                model_metadata={"modelVersion": "test"},
            )
        ) as client:
            response = client.post(
                "/predict",
                json={
                    "titleType": "movie",
                    "startYear": 2026,
                    "runtimeMinutes": 110,
                    "genres": ["Drama"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["resultType"], "model_estimate")

    def test_homepage_serves_the_portuguese_prediction_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Estime a nota de um título", response.text)
        self.assertIn('fetch("/predict"', response.text)
        self.assertIn('fetch("/model-info")', response.text)
        self.assertIn('resultType === "exact_match"', response.text)
        self.assertIn('metadata.featureProfile === "basico"', response.text)
        self.assertIn("até dez atores ou atrizes principais", response.text)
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
        self.assertEqual(response.json()["resultType"], "model_estimate")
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
