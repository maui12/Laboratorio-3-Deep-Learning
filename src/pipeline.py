"""
Pasos que completan el laboratorio: regularizacion, evaluacion final y todo.

Cada paso guarda su resultado al terminar y se salta lo que ya existe. Si la
ejecucion se corta, basta con repetir el mismo comando.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from src.config import (
    CLASSIFIERS,
    ENCODERS,
    FINAL_SEEDS,
    LATENT_DIMS,
    REGULARIZATION,
    RESULTS_DIR,
    SEARCH_SEED,
    TUNING_SEEDS,
    ClassifierConfig,
)
from src.data import load_faces, load_or_create_split, make_loader, make_tensor_loader
from src.evaluation import classification_metrics, predict, reconstruction_mse
from src.experiment import (
    autoencoder_dir,
    encode_splits,
    encoder_config,
    prepare_codes,
    regularization_dir,
    run_autoencoder,
    run_search,
    search_dir,
)
from src.models import build_autoencoder, load_autoencoder, save_classifier
from src.reporting.final import write_report
from src.reporting.reports import plot_regularization
from src.tasks import build_task
from src.training import extract_codes, fit_classifier, train_autoencoder
from src.utils import describe_device, resolve_device, set_seed


def tune_regularization(dataset: str, encoder: str) -> dict:
    """
    Elige beta (CVAE) o lambda_adv (CAAE) para una base, sin usar TEST.

    Regla fijada de antemano: gana el valor con mayor macro-F1 promedio en VAL
    de la CNN 1D con su configuracion base, sobre ambas dimensiones y todas las
    semillas. Se elige por reconocimiento, y no por MSE, porque reconocer es el
    objetivo del laboratorio. El mismo valor se usa despues para 32 y 64.
    """

    parameter, values = REGULARIZATION[encoder]
    output = regularization_dir(dataset)
    output.mkdir(parents=True, exist_ok=True)
    table_path = output / f"{encoder}.csv"
    rows = pd.read_csv(table_path).to_dict("records") if table_path.exists() else []
    done = {(row["latent_dim"], row[parameter], row["seed"]) for row in rows}

    device = resolve_device()
    data = load_faces(dataset)
    split = load_or_create_split(data)
    for dim, value, seed in itertools.product(LATENT_DIMS, values, TUNING_SEEDS):
        if (dim, value, seed) in done:
            continue
        config = replace(encoder_config(dataset, encoder, dim), **{parameter: value})
        set_seed(seed)
        model = build_autoencoder(encoder, dim).to(device)
        row = {"latent_dim": dim, parameter: value, "seed": seed}
        try:
            result = train_autoencoder(
                build_task(encoder, model, config),
                make_loader(data, split.train, config.batch_size, True, seed),
                make_loader(data, split.val, config.batch_size),
                device,
            )
            codes = encode_splits(model, data, split, device)
            scores = [
                fit_classifier("cnn1d", ClassifierConfig(), codes, s, device)[1]
                for s in TUNING_SEEDS
            ]
            best_row = result.history[result.best_epoch - 1]
            row |= {
                "val_macro_f1": sum(s.best_value for s in scores) / len(scores),
                **{key: best_row[key] for key in best_row if key != "epoch"},
                "best_epoch": result.best_epoch,
                "epochs_run": len(result.history),
                "seconds": round(result.seconds, 2),
            }
            note = f"MSE {result.best_value:.5f} macro-F1 {row['val_macro_f1']:.3f}"
        except RuntimeError as error:
            # Un valor que desestabiliza el entrenamiento cuenta como el peor
            # resultado posible, sin detener la comparacion con los demas.
            row |= {"val_macro_f1": 0.0, "error": str(error)}
            note = f"FALLO: {error}"
        rows.append(row)
        pd.DataFrame(rows).to_csv(table_path, index=False)
        print(
            f"    d={dim} {parameter}={value:<5} semilla {seed:<4} {note}", flush=True
        )

    table = pd.DataFrame(rows)
    means = table.groupby(parameter)["val_macro_f1"].mean()
    if means.max() <= 0:
        raise RuntimeError(f"Fallaron todos los valores de {parameter}: ver {table_path}")
    choice = {
        "parameter": parameter,
        "value": float(means.idxmax()),
        "val_macro_f1": float(means.max()),
        "seeds": list(TUNING_SEEDS),
        "rule": "mayor macro-F1 promedio en VAL de la CNN 1D base",
    }
    (output / f"{encoder}.json").write_text(json.dumps(choice, indent=2), "utf-8")
    plot_regularization(
        table, parameter, choice["value"], f"{encoder.upper()} · {dataset}",
        output / f"{encoder}.png",
    )
    return choice


def final_dir(
    dataset: str, encoder: str, latent_dim: int, classifier: str, seed: int
) -> Path:
    name = f"{encoder}_d{latent_dim}_{classifier}"
    return RESULTS_DIR / "final" / dataset / name / f"s{seed}"


def run_final(
    dataset: str, encoder: str, latent_dim: int, classifier: str, seed: int
) -> dict:
    """
    Entrena la configuracion ganadora con una semilla y la evalua en TEST.

    Es el unico lugar del proyecto que usa TEST. Si la ejecucion ya tiene
    resultado no se repite: cada modelo final se evalua una sola vez.
    """

    output = final_dir(dataset, encoder, latent_dim, classifier, seed)
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text("utf-8"))

    search_path = search_dir(dataset, encoder, latent_dim, classifier) / "summary.json"
    if not search_path.exists():
        raise FileNotFoundError(f"Falta {search_path}. Ejecute antes 'search'.")
    best_config = json.loads(search_path.read_text("utf-8"))["best_config"]
    config = ClassifierConfig(**best_config)

    # CNN 1D y FCN comparten el encoder de cada semilla.
    encoder_path = autoencoder_dir(dataset, encoder, latent_dim, seed)
    if not (encoder_path / "model.pt").exists():
        run_autoencoder(
            dataset, encoder, encoder_config(dataset, encoder, latent_dim), seed
        )
    encoder_summary = json.loads((encoder_path / "summary.json").read_text("utf-8"))

    device = resolve_device()
    data = load_faces(dataset)
    split = load_or_create_split(data)
    codes = prepare_codes(data, split, encoder, latent_dim, seed, device)
    model, result = fit_classifier(classifier, config, codes, seed, device)
    # La configuracion base solo se mide en VAL: muestra cuanto aporto Optuna.
    _, base = fit_classifier(classifier, ClassifierConfig(), codes, seed, device)

    # A partir de aqui ya no se decide nada: se abre TEST.
    frozen = load_autoencoder(encoder_path / "model.pt").to(device)
    photos = make_loader(data, split.test, batch_size=256)
    test_inputs = codes.normalizer(extract_codes(frozen, photos, device))
    test_labels = data.labels[split.test]
    test_loader = make_tensor_loader(test_inputs, test_labels, batch_size=256)
    test = classification_metrics(model, test_loader, device)
    confidence, predicted = predict(model, test_loader, device)[0].softmax(1).max(1)

    output.mkdir(parents=True, exist_ok=True)
    save_classifier(
        model,
        classifier,
        latent_dim,
        data.num_classes,
        config,
        codes.normalizer.mean,
        codes.normalizer.std,
        output / "model.pt",
    )
    pd.DataFrame(
        {
            "foto": split.test,
            "real": test_labels,
            "prediccion": predicted.numpy(),
            "confianza": confidence.numpy().round(4),
        }
    ).to_csv(output / "predicciones_test.csv", index=False)
    metrics = {
        "dataset": dataset,
        "encoder": encoder,
        "latent_dim": latent_dim,
        "classifier": classifier,
        "seed": seed,
        "test_macro_f1": test["macro_f1"],
        "test_accuracy": test["accuracy"],
        "test_mse": reconstruction_mse(frozen, photos, device),
        "val_macro_f1": result.best_value,
        "val_macro_f1_base": base.best_value,
        "best_epoch": result.best_epoch,
        "classifier_seconds": round(result.seconds, 2),
        "classifier_parameters": sum(p.numel() for p in model.parameters()),
        "encoder_seconds": encoder_summary["seconds"],
        "encoder_parameters": encoder_summary["parameters"],
        "config": best_config,
        "equipment": describe_device(device),
        "torch": torch.__version__,
    }
    # Se escribe al final: su existencia indica que la ejecucion esta completa.
    metrics_path.write_text(json.dumps(metrics, indent=2), "utf-8")
    return metrics


def run_dataset(dataset: str) -> None:
    """Ejecuta el laboratorio completo para una base."""

    print(f"=== {dataset} en {describe_device(resolve_device())} ===", flush=True)

    print("[1/5] Elegir beta y lambda (TRAIN y VAL)", flush=True)
    for encoder in REGULARIZATION:
        choice = tune_regularization(dataset, encoder)
        print(f"  {encoder}: {choice['parameter']} = {choice['value']}", flush=True)

    print("[2/5] Entrenar encoders", flush=True)
    for encoder, dim in itertools.product(ENCODERS, LATENT_DIMS):
        if not (autoencoder_dir(dataset, encoder, dim, SEARCH_SEED) / "model.pt").exists():
            config = encoder_config(dataset, encoder, dim)
            summary = run_autoencoder(dataset, encoder, config, SEARCH_SEED)
            print(f"  {encoder} d={dim}: MSE VAL {summary['val_mse']:.5f}", flush=True)

    combinations = list(itertools.product(ENCODERS, LATENT_DIMS, CLASSIFIERS))
    print(f"[3/5] Optuna: {len(combinations)} estudios", flush=True)
    for encoder, dim, classifier in combinations:
        print(f"  {encoder} d={dim} {classifier}", flush=True)
        summary = run_search(dataset, encoder, dim, classifier)
        print(f"    mejor macro-F1 VAL {summary['best_val_macro_f1']:.3f}", flush=True)

    # TEST se abre solo cuando todas las busquedas de la base terminaron.
    print(f"[4/5] Evaluacion final con semillas {FINAL_SEEDS}", flush=True)
    for (encoder, dim, classifier), seed in itertools.product(combinations, FINAL_SEEDS):
        metrics = run_final(dataset, encoder, dim, classifier, seed)
        print(
            f"  {encoder} d={dim} {classifier} semilla {seed}: "
            f"macro-F1 TEST {metrics['test_macro_f1']:.3f}",
            flush=True,
        )

    print("[5/5] Reportes", flush=True)
    print(f"  Guardados en {write_report(dataset)}", flush=True)
