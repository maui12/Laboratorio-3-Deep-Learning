"""
Punto de entrada del Laboratorio 03: codificacion y reconocimiento de rostros.

Ejemplo:
    python main.py data                   # prepara Olivetti y LFW
    python main.py data --dataset olivetti
    python main.py autoencoder --dataset olivetti --encoder cae --dim 32
    python main.py classifier --dataset olivetti --encoder cae --dim 32 \\
        --classifier cnn1d
    python main.py search --dataset olivetti --encoder cae
    python main.py all                    # todo el laboratorio, ambas bases
"""

from __future__ import annotations

import argparse
import itertools

from src.config import (
    DATASETS,
    LATENT_DIMS,
    RESULTS_DIR,
    SEARCH_SEED,
    ClassifierConfig,
)
from src.data import load_faces, load_or_create_split
from src.experiment import (
    autoencoder_dir,
    classifier_dir,
    encoder_config,
    run_autoencoder,
    run_classifier,
    run_search,
)
from src.models import AUTOENCODERS, CLASSIFIER_BUILDERS
from src.pipeline import run_dataset
from src.reporting.final import write_report
from src.reporting.reports import identity_table, plot_samples


#Cargar datasets
def prepare_data(dataset_names: tuple[str, ...]) -> None:
    """Descarga cada base, fija sus particiones y documenta el resultado."""

    output_dir = RESULTS_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in dataset_names:
        print(f"[{name}] cargando (la primera vez se descarga)...")
        data = load_faces(name)
        split = load_or_create_split(data)

        table = identity_table(data, split)
        table.to_csv(output_dir / f"{name}_identidades.csv", encoding="utf-8")
        plot_samples(data, split, output_dir / f"{name}_muestras.png")

        total = len(data.labels)
        sizes = ", ".join(
            f"{part.upper()} {len(idx)} ({len(idx) / total:.0%})"
            for part, idx in split.items()
        )
        print(f"  {total} fotos de {data.num_classes} personas, {data.images.shape}")
        print(f"  {sizes}")
        print(
            f"  Fotos por persona: min {table['total'].min()}, "
            f"mediana {table['total'].median():.0f}, max {table['total'].max()}"
        )
        print(
            "  Minimo por persona en TRAIN/VAL/TEST: "
            f"{table['train'].min()}/{table['val'].min()}/{table['test'].min()}"
        )


def train_one_autoencoder(args: argparse.Namespace) -> None:
    """Entrena un autoencoder, salvo que ya exista (usar --force para repetir)."""

    output = autoencoder_dir(args.dataset, args.encoder, args.dim, args.seed)
    if (output / "model.pt").exists() and not args.force:
        print(f"Ya existe {output}. Use --force para entrenarlo de nuevo.")
        return

    print(f"[{args.dataset}] entrenando {args.encoder} con d={args.dim}...")
    config = encoder_config(args.dataset, args.encoder, args.dim)
    summary = run_autoencoder(args.dataset, args.encoder, config, args.seed)
    print(
        f"  MSE de VAL {summary['val_mse']:.5f} en la epoca {summary['best_epoch']} "
        f"(se ejecutaron {summary['epochs_run']}), {summary['seconds']:.0f} s, "
        f"{summary['parameters']:,} parametros"
    )
    print(f"  Guardado en {output}")


def train_one_classifier(args: argparse.Namespace) -> None:
    """Entrena un clasificador con la configuracion base, sin Optuna."""

    combination = (args.dataset, args.encoder, args.dim, args.classifier)
    output = classifier_dir(*combination, args.seed)
    if (output / "model.pt").exists() and not args.force:
        print(f"Ya existe {output}. Use --force para entrenarlo de nuevo.")
        return

    print(f"[{args.dataset}] {args.classifier} sobre {args.encoder} d={args.dim}...")
    summary = run_classifier(*combination, ClassifierConfig(), args.seed)
    print(
        f"  VAL: macro-F1 {summary['val_macro_f1']:.3f}, "
        f"accuracy {summary['val_accuracy']:.3f} en la epoca "
        f"{summary['best_epoch']} (se ejecutaron {summary['epochs_run']}), "
        f"{summary['seconds']:.1f} s, {summary['parameters']:,} parametros"
    )
    print(f"  Guardado en {output}")


def search_classifiers(args: argparse.Namespace) -> None:
    """Ejecuta un estudio de Optuna por cada combinacion pedida."""

    dims = (args.dim,) if args.dim else LATENT_DIMS
    classifiers = (args.classifier,) if args.classifier else tuple(CLASSIFIER_BUILDERS)
    for dim, classifier in itertools.product(dims, classifiers):
        print(f"[{args.dataset}] Optuna: {classifier} sobre {args.encoder} d={dim}")
        summary = run_search(args.dataset, args.encoder, dim, classifier)
        print(
            f"  Mejor: prueba {summary['best_trial']} con macro-F1 de VAL "
            f"{summary['best_val_macro_f1']:.3f} | {summary['complete']} completas, "
            f"{summary['pruned']} podadas, {summary['failed']} fallidas | "
            f"{summary['seconds']:.0f} s"
        )
        print(f"  Configuracion: {summary['best_config']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="Descargar bases y fijar particiones.")
    data.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")

    auto = commands.add_parser("autoencoder", help="Entrenar un autoencoder.")
    auto.add_argument("--dataset", choices=DATASETS, required=True)
    auto.add_argument("--encoder", choices=tuple(AUTOENCODERS), required=True)
    auto.add_argument("--dim", type=int, choices=LATENT_DIMS, required=True)
    auto.add_argument("--seed", type=int, default=SEARCH_SEED)
    auto.add_argument("--force", action="store_true", help="Repetir si ya existe.")

    clf = commands.add_parser("classifier", help="Entrenar un clasificador.")
    clf.add_argument("--dataset", choices=DATASETS, required=True)
    clf.add_argument("--encoder", choices=tuple(AUTOENCODERS), required=True)
    clf.add_argument("--dim", type=int, choices=LATENT_DIMS, required=True)
    clf.add_argument("--classifier", choices=tuple(CLASSIFIER_BUILDERS), required=True)
    clf.add_argument("--seed", type=int, default=SEARCH_SEED)
    clf.add_argument("--force", action="store_true", help="Repetir si ya existe.")

    search = commands.add_parser("search", help="Buscar hiperparametros con Optuna.")
    search.add_argument("--dataset", choices=DATASETS, required=True)
    search.add_argument("--encoder", choices=tuple(AUTOENCODERS), required=True)
    search.add_argument("--dim", type=int, choices=LATENT_DIMS, help="Ambas si se omite.")
    search.add_argument(
        "--classifier", choices=tuple(CLASSIFIER_BUILDERS), help="Ambos si se omite."
    )

    everything = commands.add_parser(
        "all", help="Laboratorio completo: de los datos a los reportes."
    )
    everything.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")

    report = commands.add_parser("report", help="Rehacer tablas y figuras finales.")
    report.add_argument("--dataset", choices=DATASETS, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "data":
        prepare_data(DATASETS if args.dataset == "all" else (args.dataset,))
    elif args.command == "autoencoder":
        train_one_autoencoder(args)
    elif args.command == "classifier":
        train_one_classifier(args)
    elif args.command == "search":
        search_classifiers(args)
    elif args.command == "all":
        names = DATASETS if args.dataset == "all" else (args.dataset,)
        prepare_data(names)
        for name in names:
            run_dataset(name)
    elif args.command == "report":
        print(f"Reportes guardados en {write_report(args.dataset)}")


if __name__ == "__main__":
    main()
