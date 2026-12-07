"""Generate plots from the IMDb rating data and temporal holdout predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


TITLE_TYPE_LABELS = {
    "movie": "Filme",
    "tvMovie": "Filme para TV",
    "tvSeries": "Série",
    "tvMiniSeries": "Minissérie",
}


def gerar_graficos(
    caminho_dados: Path,
    caminho_previsoes: Path,
    pasta_saida: Path = Path("reports/figures"),
) -> dict[str, Path]:
    """Create the rating distribution, type error, and actual-vs-predicted plots."""
    data = pd.read_csv(caminho_dados, usecols=["averageRating"])
    predictions = pd.read_csv(
        caminho_previsoes,
        usecols=["titleType", "averageRating", "predictedRating", "model"],
    )
    if data.empty or predictions.empty:
        raise ValueError("A base e as previsoes temporais precisam conter linhas.")

    required = {"averageRating", "predictedRating", "titleType", "model"}
    if not required.issubset(predictions.columns):
        raise ValueError("O arquivo de previsoes nao possui todas as colunas necessarias.")

    error_by_model = predictions.assign(
        absoluteError=(predictions["averageRating"] - predictions["predictedRating"]).abs()
    ).groupby("model")["absoluteError"].mean()
    best_model = str(error_by_model.idxmin())
    selected = predictions.loc[predictions["model"].eq(best_model)].copy()
    if selected.empty:
        raise ValueError("Nao ha previsoes temporais para o melhor modelo.")

    pasta_saida.mkdir(parents=True, exist_ok=True)
    paths = {
        "rating_distribution": pasta_saida / "distribuicao_notas.png",
        "error_by_title_type": pasta_saida / "erro_por_tipo.png",
        "predicted_vs_actual": pasta_saida / "previsto_vs_real.png",
    }

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(data["averageRating"], bins=20, color="#f5c518", edgecolor="#262626")
    axis.set(title="Distribuição das notas IMDb", xlabel="Nota IMDb", ylabel="Quantidade")
    axis.set_xlim(0, 10)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(paths["rating_distribution"], dpi=160)
    plt.close(fig)

    selected["erroAbsoluto"] = (
        selected["averageRating"] - selected["predictedRating"]
    ).abs()
    type_summary = (
        selected.groupby("titleType")["erroAbsoluto"]
        .agg(["count", "mean", "median"])
        .rename(columns={"count": "quantidade", "mean": "mae", "median": "mediana_erro"})
    )
    type_summary.index = [
        TITLE_TYPE_LABELS.get(title_type, title_type) for title_type in type_summary.index
    ]
    type_summary.index.name = "titleType"
    type_summary.to_csv(pasta_saida.parent / "erro_por_tipo_titulo.csv")

    grouped_errors = [
        group["erroAbsoluto"].to_numpy()
        for _, group in selected.groupby("titleType", sort=True)
    ]
    labels = [
        TITLE_TYPE_LABELS.get(title_type, title_type)
        for title_type in sorted(selected["titleType"].unique())
    ]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.boxplot(grouped_errors, tick_labels=labels, showfliers=False)
    axis.set(title=f"Erro absoluto por tipo — {best_model}", ylabel="Erro absoluto (pontos IMDb)")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(paths["error_by_title_type"], dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(
        selected["averageRating"],
        selected["predictedRating"],
        alpha=0.28,
        s=14,
        color="#3157d5",
        edgecolors="none",
    )
    axis.plot([0, 10], [0, 10], linestyle="--", color="#f5c518", label="Previsão perfeita")
    axis.set(
        title=f"Notas previstas e reais — {best_model}",
        xlabel="Nota real",
        ylabel="Nota prevista",
        xlim=(0, 10),
        ylim=(0, 10),
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(paths["predicted_vs_actual"], dpi=160)
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/imdb_titles.csv"),
        help="Base de dados processada",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("reports/predicoes_temporais.csv"),
        help="Previsoes do holdout temporal",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Pasta para os graficos",
    )
    args = parser.parse_args()
    for path in (args.data, args.predictions):
        if not path.is_file():
            parser.error(f"Arquivo nao encontrado: {path}")
    paths = gerar_graficos(args.data, args.predictions, args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
