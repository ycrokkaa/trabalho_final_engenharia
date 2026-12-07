"""Compare regression candidates with random, temporal, and CV evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from scripts.gerar_graficos import gerar_graficos
from scripts.model_features import (
    HistoricalPersonFeatures,
    normalize_optional_features,
)


FEATURE_COLUMNS = [
    "startYear",
    "runtimeMinutes",
    "genres",
    "titleType",
    "decade",
    "genreCount",
    "countries",
    "languages",
    "directors",
    "writers",
    "cast",
]
TARGET_COLUMN = "averageRating"
RANDOM_STATE = 42
CV_SAMPLE_LIMIT = 20_000
HOLDOUT_SAMPLE_LIMIT = 50_000
TUNING_GRID = {
    "regressor__max_depth": [15, 20],
    "regressor__min_samples_leaf": [3, 5],
}


def _to_dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else matrix


def criar_pipeline(regressor) -> Pipeline:
    """Create preprocessing and regression steps without fitting on test data."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "generos",
                CountVectorizer(token_pattern=r"[^,]+", max_features=50),
                "genres",
            ),
            (
                "paises",
                CountVectorizer(token_pattern=r"[^,]+", max_features=50),
                "countries",
            ),
            (
                "idiomas",
                CountVectorizer(token_pattern=r"[^,]+", max_features=30),
                "languages",
            ),
            (
                "numericas",
                StandardScaler(),
                ["startYear", "runtimeMinutes", "decade", "genreCount"],
            ),
            ("tipo", OneHotEncoder(handle_unknown="ignore"), ["titleType"]),
            (
                "historico_pessoas",
                HistoricalPersonFeatures(),
                ["startYear", "directors", "writers", "cast"],
            ),
        ]
    )
    steps = [("preprocessamento", preprocessor)]
    if isinstance(regressor, HistGradientBoostingRegressor):
        steps.append(
            ("densificar", FunctionTransformer(_to_dense, accept_sparse=True))
        )
    steps.append(("regressor", regressor))
    return Pipeline(steps)


def criar_random_forest(
    max_depth: int = 20, min_samples_leaf: int = 5, n_estimators: int = 100
) -> RandomForestRegressor:
    """Return a reproducible Random Forest candidate."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def criar_hist_gradient_boosting() -> HistGradientBoostingRegressor:
    """Return the histogram gradient boosting candidate."""
    return HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )


def _validar_dados(dados: pd.DataFrame) -> None:
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(dados.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatorias ausentes: {', '.join(missing_columns)}")
    if dados.empty:
        raise ValueError("A base de dados esta vazia.")
    if dados[required_columns].isna().any().any():
        raise ValueError("As colunas usadas no modelo contem valores ausentes.")
    if len(dados) < 10:
        raise ValueError("Sao necessarios pelo menos 10 titulos para avaliar modelos.")


def _metricas(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _divisao_temporal(dados: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    years = np.sort(dados["startYear"].astype(int).unique())
    if len(years) < 2:
        raise ValueError("A divisao temporal exige titulos de pelo menos dois anos.")
    cutoff_index = min(max(int(len(years) * 0.8), 1), len(years) - 1)
    cutoff = int(years[cutoff_index])
    train = dados.loc[dados["startYear"] < cutoff]
    test = dados.loc[dados["startYear"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Nao foi possivel formar uma divisao temporal nao vazia.")
    return train, test, cutoff


def _avaliar_holdout(
    name: str,
    pipeline: Pipeline,
    train: pd.DataFrame,
    test: pd.DataFrame,
    split_name: str,
) -> tuple[dict, pd.DataFrame]:
    pipeline.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    predictions = pipeline.predict(test[FEATURE_COLUMNS])
    result = {
        "modelo": name,
        "avaliacao": split_name,
        **_metricas(test[TARGET_COLUMN], predictions),
    }
    detailed = pd.DataFrame(
        {
            "tconst": test["tconst"].to_numpy(),
            "titleType": test["titleType"].to_numpy(),
            "averageRating": test[TARGET_COLUMN].to_numpy(),
            "predictedRating": predictions,
            "model": name,
        }
    )
    return result, detailed


def avaliar_modelos(
    dados: pd.DataFrame,
    cv_sample_limit: int = CV_SAMPLE_LIMIT,
    holdout_sample_limit: int = HOLDOUT_SAMPLE_LIMIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate models on random and recent-year holdouts plus cross-validation."""
    dados = normalize_optional_features(dados)
    _validar_dados(dados)
    holdout_data = dados.sample(
        n=min(holdout_sample_limit, len(dados)), random_state=RANDOM_STATE
    )
    random_train, random_test = train_test_split(
        holdout_data, test_size=0.2, random_state=RANDOM_STATE
    )
    temporal_train, temporal_test, cutoff = _divisao_temporal(holdout_data)
    sample_size = min(cv_sample_limit, len(holdout_data))
    cv_data = holdout_data.sample(n=sample_size, random_state=RANDOM_STATE)
    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    candidates = [
        ("Baseline (media)", DummyRegressor(strategy="mean")),
        ("Regressao Ridge", Ridge(alpha=1.0)),
        ("Random Forest (20/5)", criar_random_forest()),
        ("HistGradientBoosting", criar_hist_gradient_boosting()),
    ]
    results: list[dict] = []
    predictions: list[pd.DataFrame] = []

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    for name, regressor in candidates:
        pipeline = criar_pipeline(regressor)
        cv_scores = cross_validate(
            pipeline,
            cv_data[FEATURE_COLUMNS],
            cv_data[TARGET_COLUMN],
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        cv_metrics = {
            "cv_mae_media": float(-cv_scores["test_mae"].mean()),
            "cv_mae_desvio": float(cv_scores["test_mae"].std()),
        }
        results.append(
            {
                "modelo": name,
                "avaliacao": "validacao_cruzada_3_folds",
                "mae": cv_metrics["cv_mae_media"],
                "rmse": float(-cv_scores["test_rmse"].mean()),
                "r2": float(cv_scores["test_r2"].mean()),
                **cv_metrics,
                "parametros": "",
            }
        )

        for split_name, train, test in (
            ("holdout_aleatorio", random_train, random_test),
            ("holdout_temporal", temporal_train, temporal_test),
        ):
            holdout_result, detailed = _avaliar_holdout(
                name, criar_pipeline(regressor), train, test, split_name
            )
            results.append({**holdout_result, **cv_metrics, "parametros": ""})
            if split_name == "holdout_temporal":
                predictions.append(detailed)
    search_sample = cv_data.sample(
        n=min(20_000, len(cv_data)), random_state=RANDOM_STATE
    )
    search = GridSearchCV(
        criar_pipeline(criar_random_forest(n_estimators=80)),
        param_grid=TUNING_GRID,
        scoring=scoring,
        refit="mae",
        cv=cv,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(search_sample[FEATURE_COLUMNS], search_sample[TARGET_COLUMN])
    best_index = int(search.best_index_)
    tuned_cv = {
        "cv_mae_media": float(-search.best_score_),
        "cv_mae_desvio": float(search.cv_results_["std_test_mae"][best_index]),
        "cv_rmse_media": float(-search.cv_results_["mean_test_rmse"][best_index]),
        "cv_r2_media": float(search.cv_results_["mean_test_r2"][best_index]),
    }
    best_parameters = {
        name.replace("regressor__", ""): value
        for name, value in search.best_params_.items()
    }
    tuned_regressor = criar_random_forest(
        **best_parameters,
        n_estimators=100,
    )
    tuned_name = "Random Forest (busca)"
    results.append(
        {
            "modelo": tuned_name,
            "avaliacao": "validacao_cruzada_3_folds",
            "mae": tuned_cv["cv_mae_media"],
            "rmse": tuned_cv["cv_rmse_media"],
            "r2": tuned_cv["cv_r2_media"],
            **tuned_cv,
            "parametros": str(best_parameters),
        }
    )
    for split_name, train, test in (
        ("holdout_aleatorio", random_train, random_test),
        ("holdout_temporal", temporal_train, temporal_test),
    ):
        holdout_result, detailed = _avaliar_holdout(
            tuned_name,
            criar_pipeline(tuned_regressor),
            train,
            test,
            split_name,
        )
        results.append(
            {
                **holdout_result,
                **tuned_cv,
                "parametros": str(best_parameters),
            }
        )
        if split_name == "holdout_temporal":
            predictions.append(detailed)

    results_frame = pd.DataFrame(results)
    results_frame.attrs["temporal_cutoff_year"] = cutoff
    results_frame["temporalCutoffYear"] = cutoff
    results_frame["holdoutSampleRows"] = len(holdout_data)
    results_frame["crossValidationSampleRows"] = len(cv_data)
    return results_frame, pd.concat(predictions, ignore_index=True)


def comparar_modelos(
    dados: pd.DataFrame, cv_sample_limit: int = CV_SAMPLE_LIMIT
) -> pd.DataFrame:
    """Return the metrics table while keeping prediction export optional."""
    metrics, _ = avaliar_modelos(dados, cv_sample_limit=cv_sample_limit)
    return metrics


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
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/predicoes_temporais.csv"),
        help="Arquivo CSV para salvar as previsoes do holdout temporal",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Arquivo nao encontrado: {args.input}")

    data = pd.read_csv(args.input)
    results, predictions = avaliar_modelos(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.predictions_output, index=False)
    graph_paths = gerar_graficos(
        args.input,
        args.predictions_output,
        args.output.parent / "figures",
    )
    print(f"Ano inicial do teste temporal: {results.attrs['temporal_cutoff_year']}")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nMetricas salvas em {args.output}")
    print(f"Previsoes temporais salvas em {args.predictions_output}")
    for path in graph_paths.values():
        print(f"Grafico salvo em {path}")


if __name__ == "__main__":
    main()
