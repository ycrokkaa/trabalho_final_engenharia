"""Generate a concise exploratory report for the processed IMDb dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def gerar_relatorio(caminho_csv: Path) -> str:
    """Return data quality and distribution summaries for the processed CSV."""
    dados = pd.read_csv(caminho_csv)
    linhas = [
        f"Titulos analisados: {len(dados):,}",
        f"Colunas: {', '.join(dados.columns)}",
        f"IDs de titulo duplicados: {dados['tconst'].duplicated().sum():,}",
        "Valores ausentes por coluna:",
    ]
    linhas.extend(
        f"  - {coluna}: {quantidade:,}"
        for coluna, quantidade in dados.isna().sum().items()
    )

    linhas.append("Titulos por tipo:")
    linhas.extend(
        f"  - {tipo}: {quantidade:,}"
        for tipo, quantidade in dados["titleType"].value_counts().items()
    )
    linhas.extend(
        [
            f"Intervalo de anos: {int(dados['startYear'].min())} a "
            f"{int(dados['startYear'].max())}",
            "Nota IMDb: "
            f"media {dados['averageRating'].mean():.2f}, "
            f"mediana {dados['averageRating'].median():.2f}, "
            f"minimo {dados['averageRating'].min():.1f}, "
            f"maximo {dados['averageRating'].max():.1f}",
            "Duracao em minutos: "
            f"mediana {dados['runtimeMinutes'].median():.0f}, "
            f"percentil 95 {dados['runtimeMinutes'].quantile(0.95):.0f}, "
            f"maximo {dados['runtimeMinutes'].max():.0f}",
            "Titulos com duracao acima de 600 minutos: "
            f"{dados['runtimeMinutes'].gt(600).sum():,}",
        ]
    )

    generos = dados["genres"].str.split(",").explode().value_counts().head(10)
    linhas.append("10 generos mais frequentes:")
    linhas.extend(
        f"  - {genero}: {quantidade:,}" for genero, quantidade in generos.items()
    )
    return "\n".join(linhas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=Path("data/processed/imdb_titles.csv"),
        help="Caminho da base processada",
    )
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error(f"Arquivo nao encontrado: {args.csv}")
    print(gerar_relatorio(args.csv))


if __name__ == "__main__":
    main()
