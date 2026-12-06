"""Compare regression candidates for IMDb ratings on a held-out test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = ["startYear", "runtimeMinutes", "genres", "titleType"]
TARGET_COLUMN = "averageRating"
RANDOM_STATE = 42


def criar_pipeline(regressor: RegressorMixin) -> Pipeline:
    """Create preprocessing and regression steps without fitting on test data."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("generos", CountVectorizer(token_pattern=r"[^,]+"), "genres"),
            ("numericas", StandardScaler(), ["startYear", "runtimeMinutes"]),
            (
                "tipo",
                OneHotEncoder(handle_unknown="ignore"),
                ["titleType"],
            ),
        ]
    )
    return Pipeline(
        [("preprocessamento", preprocessor), ("regressor", regressor)]
    )


def criar_random_forest() -> RandomForestRegressor:
    """Return the candidate configuration selected for final training."""
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def comparar_modelos(dados: pd.DataFrame) -> pd.DataFrame:
    """Train candidates on a fixed split and return held-out regression metrics."""
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(dados.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatorias ausentes: {', '.join(missing_columns)}")
    if dados.empty:
        raise ValueError("A base de dados esta vazia.")
    if dados[required_columns].isna().any().any():
        raise ValueError("As colunas usadas no modelo contem valores ausentes.")

    features = dados[FEATURE_COLUMNS]
    target = dados[TARGET_COLUMN]
    features_train, features_test, target_train, target_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE
    )
    candidates = [
        ("Baseline (media)", DummyRegressor(strategy="mean")),
        ("Regressao Ridge", Ridge(alpha=1.0)),
        ("Random Forest", criar_random_forest()),
    ]

    results = []
    for name, regressor in candidates:
        pipeline = criar_pipeline(regressor)
        pipeline.fit(features_train, target_train)
        predictions = pipeline.predict(features_test)
        results.append(
            {
                "modelo": name,
                "mae": mean_absolute_error(target_test, predictions),
                "rmse": mean_squared_error(target_test, predictions) ** 0.5,
                "r2": r2_score(target_test, predictions),
            }
        )

    return pd.DataFrame(results).sort_values("mae").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/imdb_titles.csv"),
        help="CSV processado pelo pipeline de dados",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/comparacao_modelos.csv"),
        help="Arquivo CSV para salvar as metricas",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Arquivo nao encontrado: {args.input}")

    data = pd.read_csv(args.input, usecols=FEATURE_COLUMNS + [TARGET_COLUMN])
    results = comparar_modelos(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResultados salvos em {args.output}")


if __name__ == "__main__":
    main()
