"""Tablas y figuras de la evaluacion final, a partir de lo ya guardado."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from src.config import ENCODERS, LATENT_DIMS, RESULTS_DIR, SEARCH_SEED
from src.data import load_faces, load_or_create_split
from src.models import load_autoencoder

GROUP = ["encoder", "latent_dim", "classifier"]
CLASSIFIER_STYLE = {"cnn1d": ("CNN 1D", "#257de0", -0.1), "fcn": ("FCN", "#f47230", 0.1)}


def _load_runs(dataset: str) -> pd.DataFrame:
    paths = sorted((RESULTS_DIR / "final" / dataset).glob("*/s*/metrics.json"))
    if not paths:
        raise FileNotFoundError(f"No hay resultados finales de '{dataset}'.")
    runs = pd.DataFrame([json.loads(path.read_text("utf-8")) for path in paths])
    runs["encoder"] = pd.Categorical(runs["encoder"], ENCODERS, ordered=True)
    return runs.sort_values([*GROUP, "seed"]).reset_index(drop=True)


def _summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Media y desviacion entre semillas, una fila por combinacion."""

    measures = [
        "test_macro_f1",
        "test_accuracy",
        "test_mse",
        "val_macro_f1",
        "val_macro_f1_base",
        "encoder_seconds",
        "classifier_seconds",
    ]
    grouped = runs.groupby(GROUP, observed=True)
    table = grouped[measures].agg(["mean", "std"])
    table.columns = [f"{name}_{stat}" for name, stat in table.columns]
    table["encoder_parameters"] = grouped["encoder_parameters"].first()
    table["classifier_parameters"] = grouped["classifier_parameters"].first()
    table["seeds"] = grouped.size()
    return table.reset_index()


def _latex(summary: pd.DataFrame) -> str:
    """Tabla principal lista para copiar en el informe."""

    def cell(row: pd.Series, name: str, digits: int) -> str:
        mean, std = row[f"{name}_mean"], row[f"{name}_std"]
        return f"${mean:.{digits}f} \\pm {std:.{digits}f}$".replace(".", "{,}")

    lines = [
        r"\begin{tabular}{llccccc}",
        r"\hline",
        r"Encoder & $d$ & Clasificador & Macro-F1 & Accuracy & MSE & Tiempo (s) \\",
        r"\hline",
    ]
    for _, row in summary.iterrows():
        seconds = row["encoder_seconds_mean"] + row["classifier_seconds_mean"]
        lines.append(
            f"{row['encoder'].upper()} & {row['latent_dim']} & "
            f"{CLASSIFIER_STYLE[row['classifier']][0]} & "
            f"{cell(row, 'test_macro_f1', 3)} & {cell(row, 'test_accuracy', 3)} & "
            f"{cell(row, 'test_mse', 4)} & {seconds:.0f} \\\\"
        )
    return "\n".join([*lines, r"\hline", r"\end{tabular}", ""])


def _search_table(dataset: str) -> pd.DataFrame:
    """Que hizo Optuna en cada estudio: ganador y pruebas podadas."""

    paths = sorted((RESULTS_DIR / "search" / dataset).glob("*/summary.json"))
    rows = [json.loads(path.read_text("utf-8")) for path in paths]
    keep = [*GROUP, "trials", "complete", "pruned", "failed"]
    return pd.DataFrame(
        {
            **{key: row[key] for key in keep},
            "best_trial": row["best_trial"],
            "best_val_macro_f1": row["best_val_macro_f1"],
            "seconds": row["seconds"],
            **row["best_config"],
        }
        for row in rows
    )


def _plot_comparison(summary: pd.DataFrame, dataset: str, path: Path) -> None:
    """Macro-F1 en TEST: media y desviacion de cada combinacion."""

    fig, axes = plt.subplots(
        1, len(LATENT_DIMS), figsize=(9, 3.8), sharey=True, layout="constrained"
    )
    for ax, dim in zip(axes, LATENT_DIMS):
        for classifier, (label, color, shift) in CLASSIFIER_STYLE.items():
            rows = summary[
                (summary["latent_dim"] == dim) & (summary["classifier"] == classifier)
            ]
            x = [ENCODERS.index(name) + shift for name in rows["encoder"]]
            means = rows["test_macro_f1_mean"]
            ax.errorbar(
                x,
                means,
                yerr=rows["test_macro_f1_std"],
                fmt="o",
                ms=8,
                lw=2,
                capsize=4,
                color=color,
                label=label,
            )
            side = 1 if shift > 0 else -1
            for position, value in zip(x, means):
                ax.annotate(
                    f"{value:.2f}".replace(".", ","),
                    (position, value),
                    xytext=(9 * side, 0),
                    textcoords="offset points",
                    ha="left" if side > 0 else "right",
                    va="center",
                    fontsize=9,
                )
        ax.set_xticks(range(len(ENCODERS)), [name.upper() for name in ENCODERS])
        ax.set(xlim=(-0.6, len(ENCODERS) - 0.4), ylim=(0, 1.05), title=f"d = {dim}")
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro-F1 en TEST")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="outside lower center", ncols=2)
    seeds = int(summary["seeds"].min())
    fig.suptitle(f"{dataset} · media ± desviación de {seeds} semillas", fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_confusion(predictions: pd.DataFrame, classes: int, title: str, path: Path) -> None:
    """Matriz de confusion por fila: 1 en la diagonal es acertar siempre."""

    matrix = np.zeros((classes, classes))
    np.add.at(matrix, (predictions["real"], predictions["prediccion"]), 1)
    matrix /= matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="Persona predicha", ylabel="Persona real", title=title)
    fig.colorbar(image, label="Fracción de las fotos de cada persona")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _load_encoders(dataset: str, dim: int) -> dict[str, torch.nn.Module]:
    folder = RESULTS_DIR / "autoencoders" / dataset
    return {
        name: load_autoencoder(folder / f"{name}_d{dim}_s{SEARCH_SEED}" / "model.pt")
        for name in ENCODERS
    }


@torch.no_grad()
def _plot_rebuilt(encoders: dict, images: np.ndarray, title: str, path: Path) -> None:
    """Las mismas fotos de TEST reconstruidas por cada encoder."""

    rows = {"Original": images}
    for name, model in encoders.items():
        rows[name.upper()] = model(torch.from_numpy(images)).numpy()
    fig, axes = plt.subplots(
        len(rows),
        len(images),
        figsize=(1.4 * len(images), 1.55 * len(rows)),
        layout="constrained",
        squeeze=False,
    )
    for line, (label, photos) in zip(axes, rows.items()):
        for ax, photo in zip(line, photos):
            ax.imshow(photo[0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        line[0].set_title(label, fontsize=9, loc="left")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def _plot_codes(
    encoders: dict, images: np.ndarray, labels: np.ndarray, title: str, path: Path
) -> None:
    """
    Codigos de TEST en 2D (PCA), con el numero de cada persona.

    Es exploratoria: dos ejes muestran solo parte de la informacion, asi que
    ver personas mezcladas o separadas aqui no demuestra nada por si solo.
    """

    fig, axes = plt.subplots(
        1, len(encoders), figsize=(5 * len(encoders), 4.6), layout="constrained"
    )
    for ax, (name, model) in zip(axes, encoders.items()):
        pca = PCA(n_components=2, random_state=0)
        points = pca.fit_transform(model.encode(torch.from_numpy(images)).numpy())
        ax.scatter(*points.T, s=0)  # solo fija los limites de los ejes
        for (x, y), label in zip(points, labels):
            ax.text(x, y, str(label), ha="center", va="center", fontsize=9)
        kept = f"{pca.explained_variance_ratio_.sum():.0%}"
        ax.set(title=f"{name.upper()} ({kept} de la varianza)", xlabel="Eje 1")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Eje 2")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(dataset: str) -> Path:
    """Reune la evaluacion final de una base en results/reports/<base>/."""

    output = RESULTS_DIR / "reports" / dataset
    output.mkdir(parents=True, exist_ok=True)
    runs = _load_runs(dataset)
    summary = _summary(runs)
    runs.drop(columns="config").to_csv(output / "ejecuciones.csv", index=False)
    summary.to_csv(output / "resumen.csv", index=False)
    (output / "resumen.tex").write_text(_latex(summary), "utf-8")
    _search_table(dataset).to_csv(output / "optuna.csv", index=False)
    _plot_comparison(summary, dataset, output / "comparacion.png")

    data = load_faces(dataset)
    test = load_or_create_split(data).test
    for encoder, dim, classifier in summary[GROUP].itertuples(index=False):
        name = f"{encoder}_d{dim}_{classifier}"
        folder = RESULTS_DIR / "final" / dataset / name
        # Se suman las tres semillas: un error que se repite se nota mas.
        predictions = pd.concat(
            pd.read_csv(path) for path in folder.glob("s*/predicciones_test.csv")
        )
        title = f"{CLASSIFIER_STYLE[classifier][0]} sobre {encoder.upper()} · {dataset} · d={dim}"
        _plot_confusion(
            predictions, data.num_classes, title, output / f"confusion_{name}.png"
        )

    first_photo = np.unique(data.labels[test], return_index=True)[1]
    few_people = test[data.labels[test] < 10]
    if len(few_people) > 120:  # en LFW hay personas con mas de cien fotos
        few_people = np.concatenate(
            [test[data.labels[test] == person][:10] for person in range(10)]
        )
    for dim in LATENT_DIMS:
        encoders = _load_encoders(dataset, dim)
        title = f"{dataset} · TEST · d={dim}"
        _plot_rebuilt(
            encoders,
            data.images[test[first_photo[:8]]],
            title,
            output / f"reconstrucciones_d{dim}.png",
        )
        _plot_codes(
            encoders,
            data.images[few_people],
            data.labels[few_people],
            f"{title} · primeras 10 personas",
            output / f"codigos_2d_d{dim}.png",
        )
    return output
