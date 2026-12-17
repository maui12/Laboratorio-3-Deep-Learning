"""Tablas y figuras que documentan los experimentos."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # guarda figuras sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import FaceData, Split


def identity_table(data: FaceData, split: Split) -> pd.DataFrame:
    """Fotos por identidad en cada particion (una fila por persona)."""

    table = pd.DataFrame(
        {
            name: np.bincount(data.labels[indices], minlength=data.num_classes)
            for name, indices in split.items()
        }
    )
    table.insert(0, "nombre", data.identity_names)
    table["total"] = table[["train", "val", "test"]].sum(axis=1)
    table.index.name = "id"
    return table


def plot_samples(
    data: FaceData, split: Split, path: Path, people: int = 6, photos: int = 6
) -> None:
    """Guarda una grilla de fotos de TRAIN: una persona por fila."""

    fig, axes = plt.subplots(people, photos, figsize=(1.5 * photos, 1.6 * people))
    for row, identity in zip(axes, range(people)):
        chosen = split.train[data.labels[split.train] == identity][:photos]
        for ax, index in zip(row, chosen):
            ax.imshow(data.images[index, 0], cmap="gray", vmin=0, vmax=1)
        for ax in row:
            ax.axis("off")
        row[0].set_title(data.identity_names[identity], fontsize=8, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(history: pd.DataFrame, best_epoch: int, title: str, path: Path) -> None:
    """
    Curvas de TRAIN y VAL de un autoencoder, con la epoca elegida.

    Cada medida va en su propio panel: estan en escalas distintas y conviene
    ver por separado si el modelo reconstruye y si ordena sus codigos.
    """

    # (medida, etiqueta, valor si el discriminador no distingue los codigos)
    panels = [
        ("mse", "MSE por píxel", None),
        ("kl", "KL por foto", None),
        ("loss_d", "Pérdida del discriminador", 2 * np.log(2)),
        ("loss_adv", "Pérdida adversarial del encoder", np.log(2)),
        ("d_accuracy", "Aciertos del discriminador", 0.5),
    ]
    shown = [panel for panel in panels if f"train_{panel[0]}" in history]
    columns = min(len(shown), 2)
    rows = -(-len(shown) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(6 * columns, 3.6 * rows),
        squeeze=False,
        layout="constrained",
    )
    for ax, (name, label, balance) in zip(axes.flat, shown):
        ax.plot(history["epoch"], history[f"train_{name}"], label="TRAIN")
        if f"val_{name}" in history:
            ax.plot(history["epoch"], history[f"val_{name}"], label="VAL")
        if balance is not None:
            ax.axhline(balance, color="black", ls=":", lw=1, label="Equilibrio")
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"Mejor: {best_epoch}")
        ax.set(xlabel="Época", ylabel=label)
        ax.legend()
    axes[0, 0].set_yscale("log")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reconstructions(
    originals: np.ndarray, reconstructions: np.ndarray, title: str, path: Path
) -> None:
    """Fotos originales (arriba) y su reconstruccion (abajo)."""

    fig, axes = plt.subplots(
        2, len(originals), figsize=(1.4 * len(originals), 3.7), layout="constrained"
    )
    for row, images in zip(axes, (originals, reconstructions)):
        for ax, image in zip(row, images):
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
    axes[0, 0].set_title("Original", fontsize=9, loc="left")
    axes[1, 0].set_title("Reconstrucción", fontsize=9, loc="left")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_classifier_history(
    history: pd.DataFrame, best_epoch: int, title: str, path: Path
) -> None:
    """Perdida en TRAIN y VAL (izquierda) y aciertos en VAL (derecha)."""

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    left.plot(history["epoch"], history["train_loss"], label="TRAIN")
    left.plot(history["epoch"], history["val_loss"], label="VAL")
    left.set(xlabel="Época", ylabel="Entropía cruzada")
    right.plot(history["epoch"], history["val_macro_f1"], label="Macro-F1 VAL")
    right.plot(history["epoch"], history["val_accuracy"], label="Accuracy VAL")
    right.set(xlabel="Época", ylabel="Valor", ylim=(0, 1))
    for ax in (left, right):
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"Mejor: {best_epoch}")
        ax.legend()
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_search(trials: pd.DataFrame, title: str, path: Path) -> None:
    """Macro-F1 de VAL de cada prueba de Optuna y el mejor acumulado."""

    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    score = trials["best_val_macro_f1"]
    for state, label, marker, color in (
        ("COMPLETE", "Completa", "o", "tab:blue"),
        ("PRUNED", "Podada", "x", "tab:red"),
    ):
        shown = trials["state"] == state
        if shown.any():
            ax.scatter(
                trials["trial"][shown],
                score[shown],
                marker=marker,
                color=color,
                label=label,
                zorder=3,
            )
    best = score.where(trials["state"] == "COMPLETE").cummax().ffill()
    ax.step(trials["trial"], best, where="post", color="gray", lw=1, label="Mejor")
    ax.set(xlabel="Prueba", ylabel="Macro-F1 en VAL", title=title)
    ax.set_xticks(trials["trial"])
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regularization(
    table: pd.DataFrame, parameter: str, chosen: float, title: str, path: Path
) -> None:
    """Reconocimiento y reconstruccion en VAL segun beta o lambda."""

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    measures = (("val_macro_f1", "Macro-F1 en VAL"), ("val_mse", "MSE en VAL"))
    for ax, (name, label) in zip(axes, measures):
        for (dim, rows), color in zip(
            table.groupby("latent_dim"), ("#257de0", "#f47230")
        ):
            stats = rows.groupby(parameter)[name].agg(["mean", "std"])
            ax.errorbar(
                stats.index,
                stats["mean"],
                yerr=stats["std"].fillna(0),
                marker="o",
                lw=2,
                capsize=4,
                color=color,
                label=f"d={dim}",
            )
        ax.axvline(chosen, color="gray", ls="--", lw=1, label=f"Elegido: {chosen:g}")
        ax.set(xscale="log", xlabel=parameter, ylabel=label)
        ax.legend()
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
