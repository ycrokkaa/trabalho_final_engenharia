"""Fit the selected IMDb rating model on all available training data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd

from scripts.avaliar_modelos import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    criar_pipeline,
    criar_random_forest,
)


def treinar_modelo_campeao(
    dados: pd.DataFrame, caminho_modelo: Path
) -> int:
    """Fit the selected pipeline on all rows and save it as a joblib artifact."""
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(dados.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatorias ausentes: {', '.join(missing_columns)}")
    if dados.empty:
        raise ValueError("A base de dados esta vazia.")
    if dados[required_columns].isna().any().any():
        raise ValueError("As colunas usadas no modelo contem valores ausentes.")

    modelo = criar_pipeline(criar_random_forest())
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
    return len(dados)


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
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Arquivo nao encontrado: {args.input}")

    data = pd.read_csv(args.input, usecols=FEATURE_COLUMNS + [TARGET_COLUMN])
    rows_trained = treinar_modelo_campeao(data, args.output)
    print(f"Modelo treinado com {rows_trained:,} titulos e salvo em {args.output}")


if __name__ == "__main__":
    main()
