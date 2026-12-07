"""Fit the selected IMDb rating model on all available training data."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd

from scripts.avaliar_modelos import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    criar_pipeline,
    criar_random_forest,
)
from scripts.model_features import (
    UNAVAILABLE_CATEGORY_TOKEN,
    normalize_optional_features,
)


QUICK_SAMPLE_SIZE = 30_000
QUICK_FOREST_PARAMETERS = {"max_depth": 12, "min_samples_leaf": 8}
QUICK_TREE_COUNT = 25


def _best_forest_parameters(metrics_path: Path) -> tuple[dict[str, int], str]:
    default_parameters = {"max_depth": 20, "min_samples_leaf": 5}
    if not metrics_path.is_file():
        return default_parameters, "configured_default_no_metrics_file"
    metrics = pd.read_csv(metrics_path)
    required = {"modelo", "avaliacao", "mae", "parametros"}
    if not required.issubset(metrics.columns):
        return default_parameters, "configured_default_no_temporal_metrics"

    forest_rows = metrics.loc[
        metrics["avaliacao"].eq("holdout_temporal")
        & metrics["modelo"].astype(str).str.startswith("Random Forest")
    ].dropna(subset=["mae"])
    if forest_rows.empty:
        return default_parameters, "configured_default_no_temporal_forest_result"

    best = forest_rows.sort_values("mae").iloc[0]
    raw_parameters = str(best["parametros"]).strip()
    if not raw_parameters or raw_parameters == "nan":
        return default_parameters, "configured_default_fixed_candidate_won"
    parameters = ast.literal_eval(raw_parameters)
    return {
        "max_depth": int(parameters["max_depth"]),
        "min_samples_leaf": int(parameters["min_samples_leaf"]),
    }, "best_temporal_random_forest"


def treinar_modelo_campeao(
    dados: pd.DataFrame,
    caminho_modelo: Path,
    caminho_metricas: Path = Path("reports/comparacao_modelos.csv"),
    rapido: bool = False,
) -> int:
    """Fit the selected pipeline on all rows and save it as a joblib artifact."""
    dados = normalize_optional_features(dados)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(dados.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatorias ausentes: {', '.join(missing_columns)}")
    if dados.empty:
        raise ValueError("A base de dados esta vazia.")
    if dados[required_columns].isna().any().any():
        raise ValueError("As colunas usadas no modelo contem valores ausentes.")

    available_rows = len(dados)
    if rapido:
        dados = dados.sample(
            n=min(QUICK_SAMPLE_SIZE, len(dados)), random_state=RANDOM_STATE
        )
        forest_parameters = QUICK_FOREST_PARAMETERS
        tree_count = QUICK_TREE_COUNT
        config_source = "quick_sampled_training"
        validation_metrics = None
    else:
        forest_parameters, config_source = _best_forest_parameters(caminho_metricas)
        tree_count = 100
        validation_metrics = _read_validation_metrics(caminho_metricas)

    basic_features_only = (
        dados["countries"].eq(UNAVAILABLE_CATEGORY_TOKEN).all()
        and dados["languages"].eq(UNAVAILABLE_CATEGORY_TOKEN).all()
        and dados[["directors", "writers", "cast"]].eq("").all().all()
    )
    feature_profile = "basico" if basic_features_only else "completo"
    modelo = criar_pipeline(
        criar_random_forest(n_estimators=tree_count, **forest_parameters)
    )
    modelo.fit(dados[FEATURE_COLUMNS], dados[TARGET_COLUMN])

    caminho_modelo.parent.mkdir(parents=True, exist_ok=True)
    caminho_temporario = caminho_modelo.with_suffix(
        caminho_modelo.suffix + ".tmp"
    )
    try:
        joblib.dump(modelo, caminho_temporario, compress=3)
        os.replace(caminho_temporario, caminho_modelo)
    finally:
        if caminho_temporario.exists():
            caminho_temporario.unlink()

    metadata = {
        "modelVersion": "2.0.0",
        "modelName": "Random Forest IMDb",
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "trainingRows": int(len(dados)),
        "featureColumns": FEATURE_COLUMNS,
        "targetColumn": TARGET_COLUMN,
        "randomForestParameters": {
            **forest_parameters,
            "n_estimators": tree_count,
        },
        "configurationSource": config_source,
        "trainingMode": "rapido" if rapido else "completo",
        "availableRows": int(available_rows),
        "featureProfile": feature_profile,
        "validationMetrics": validation_metrics,
    }
    metadata_path = caminho_modelo.with_suffix(".metadata.json")
    metadata_temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    try:
        with metadata_temporary.open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
        os.replace(metadata_temporary, metadata_path)
    finally:
        if metadata_temporary.exists():
            metadata_temporary.unlink()
    return len(dados)


def _read_validation_metrics(metrics_path: Path) -> list[dict] | None:
    if not metrics_path.is_file():
        return None
    metrics = pd.read_csv(metrics_path)
    required = {"modelo", "avaliacao", "mae", "rmse", "r2"}
    if not required.issubset(metrics.columns):
        return None
    temporal = metrics.loc[metrics["avaliacao"].eq("holdout_temporal")]
    if temporal.empty:
        return None
    return temporal[
        ["modelo", "avaliacao", "mae", "rmse", "r2"]
    ].to_dict(orient="records")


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
        default=Path("models/modelo_imdb.joblib"),
        help="Caminho para salvar o modelo treinado",
    )
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Treina com ate 30 mil titulos e 25 arvores para demonstracao",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Arquivo nao encontrado: {args.input}")

    data = pd.read_csv(args.input, usecols=FEATURE_COLUMNS + [TARGET_COLUMN])
    rows_trained = treinar_modelo_campeao(data, args.output, rapido=args.rapido)
    mode = "rapido" if args.rapido else "completo"
    print(f"Modelo ({mode}) treinado com {rows_trained:,} titulos e salvo em {args.output}")
    print(f"Metadados salvos em {args.output.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
