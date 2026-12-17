"""Orquestacion: une datos, modelos, entrenamiento y reportes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

from src.config import (
    AUTOENCODER_CONFIGS,
    N_TRIALS,
    RESULTS_DIR,
    SEARCH_SEED,
    AutoencoderConfig,
    ClassifierConfig,
)
from src.data import (
    FaceData,
    Split,
    load_faces,
    load_or_create_split,
    make_loader,
    make_tensor_loader,
)
from src.evaluation import classification_metrics, predict
from src.models import (
    build_autoencoder,
    load_autoencoder,
    save_autoencoder,
    save_classifier,
)
from src.models.blocks import FaceAutoencoder
from src.reporting.reports import (
    plot_classifier_history,
    plot_history,
    plot_reconstructions,
    plot_search,
)
from src.tasks import build_task
from src.training import (
    CodeNormalizer,
    CodeSet,
    extract_codes,
    fit_classifier,
    open_study,
    run_study,
    train_autoencoder,
    trials_table,
)
from src.utils import describe_device, resolve_device, set_seed


def autoencoder_dir(dataset: str, encoder: str, latent_dim: int, seed: int) -> Path:
    """Carpeta de una ejecucion; cada combinacion tiene la suya."""

    return RESULTS_DIR / "autoencoders" / dataset / f"{encoder}_d{latent_dim}_s{seed}"


def regularization_dir(dataset: str) -> Path:
    return RESULTS_DIR / "regularization" / dataset


def encoder_config(dataset: str, encoder: str, latent_dim: int) -> AutoencoderConfig:
    """
    Configuracion de un encoder, con el beta o lambda elegido para esa base.

    Si todavia no se ha ejecutado esa eleccion, usa el valor por defecto.
    """

    path = regularization_dir(dataset) / f"{encoder}.json"
    chosen = {}
    if path.exists():
        choice = json.loads(path.read_text("utf-8"))
        chosen = {choice["parameter"]: choice["value"]}
    return AUTOENCODER_CONFIGS[encoder](latent_dim=latent_dim, **chosen)


def run_autoencoder(
    dataset: str, encoder: str, config: AutoencoderConfig, seed: int
) -> dict:
    """
    Entrena un autoencoder y guarda pesos, historial, resumen y figuras.

    Solo usa TRAIN y VAL. TEST queda reservado para la evaluacion final.
    """

    device = resolve_device()
    data = load_faces(dataset)
    split = load_or_create_split(data)

    set_seed(seed)  # antes de crear la red: define sus pesos iniciales
    model = build_autoencoder(encoder, config.latent_dim).to(device)
    result = train_autoencoder(
        build_task(encoder, model, config),
        make_loader(data, split.train, config.batch_size, shuffle=True, seed=seed),
        make_loader(data, split.val, config.batch_size),
        device,
    )

    output = autoencoder_dir(dataset, encoder, config.latent_dim, seed)
    output.mkdir(parents=True, exist_ok=True)
    save_autoencoder(model, encoder, config.latent_dim, output / "model.pt")
    history = pd.DataFrame(result.history)
    history.to_csv(output / "history.csv", index=False)

    summary = {
        "dataset": dataset,
        "encoder": encoder,
        "seed": seed,
        **asdict(config),
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(history),
        "best_epoch": result.best_epoch,
        "val_mse": result.best_value,
        "seconds": round(result.seconds, 2),
        "device": describe_device(device),
        "torch": torch.__version__,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")

    title = f"{encoder.upper()} · {dataset} · d={config.latent_dim}"
    plot_history(history, result.best_epoch, title, output / "curvas.png")

    # Una foto de VAL por persona, de ocho personas distintas.
    first_photo = np.unique(data.labels[split.val], return_index=True)[1][:8]
    originals = data.images[split.val[first_photo]]
    with torch.no_grad():
        rebuilt = model(torch.from_numpy(originals).to(device)).cpu().numpy()
    plot_reconstructions(originals, rebuilt, title, output / "reconstrucciones.png")
    return summary


def classifier_dir(
    dataset: str, encoder: str, latent_dim: int, classifier: str, seed: int
) -> Path:
    name = f"{encoder}_d{latent_dim}_{classifier}_s{seed}"
    return RESULTS_DIR / "classifiers" / dataset / name


def search_dir(dataset: str, encoder: str, latent_dim: int, classifier: str) -> Path:
    name = f"{encoder}_d{latent_dim}_{classifier}"
    return RESULTS_DIR / "search" / dataset / name


def prepare_codes(
    data: FaceData,
    split: Split,
    encoder: str,
    latent_dim: int,
    seed: int,
    device: torch.device,
) -> CodeSet:
    """
    Convierte TRAIN y VAL en codigos con un encoder ya entrenado y congelado.

    De las fotos de TEST ni siquiera se calculan los codigos.
    """

    path = autoencoder_dir(data.name, encoder, latent_dim, seed) / "model.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Falta {path}. Entrene antes ese encoder con "
            "'python main.py autoencoder'."
        )
    return encode_splits(load_autoencoder(path).to(device), data, split, device)


def encode_splits(
    model: FaceAutoencoder, data: FaceData, split: Split, device: torch.device
) -> CodeSet:
    """Codigos de TRAIN y VAL, normalizados solo con TRAIN."""

    train_codes, val_codes = (
        extract_codes(model, make_loader(data, indices, batch_size=256), device)
        for indices in (split.train, split.val)
    )
    normalizer = CodeNormalizer.fit(train_codes)
    return CodeSet(
        train_inputs=normalizer(train_codes),
        train_labels=data.labels[split.train],
        val_inputs=normalizer(val_codes),
        val_labels=data.labels[split.val],
        normalizer=normalizer,
        num_classes=data.num_classes,
    )


def _used_config(classifier: str, config: dict) -> dict:
    """Quita lo que la FCN ignora, para no informar valores que no se usaron."""

    unused = ("kernel", "dropout") if classifier == "fcn" else ()
    return {key: value for key, value in config.items() if key not in unused}


def run_classifier(
    dataset: str,
    encoder: str,
    latent_dim: int,
    classifier: str,
    config: ClassifierConfig,
    seed: int,
) -> dict:
    """
    Entrena un clasificador con una configuracion dada.

    Usa el encoder de la misma semilla, y solo TRAIN y VAL.
    """

    device = resolve_device()
    data = load_faces(dataset)
    split = load_or_create_split(data)
    codes = prepare_codes(data, split, encoder, latent_dim, seed, device)
    model, result = fit_classifier(classifier, config, codes, seed, device)

    output = classifier_dir(dataset, encoder, latent_dim, classifier, seed)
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
    history = pd.DataFrame(result.history)
    history.to_csv(output / "history.csv", index=False)

    # Detalle por foto de VAL, para revisar con quien se confunde cada persona.
    val_loader = make_tensor_loader(codes.val_inputs, codes.val_labels, batch_size=256)
    logits, _ = predict(model, val_loader, device)
    confidence, predicted = logits.softmax(dim=1).max(dim=1)
    pd.DataFrame(
        {
            "foto": split.val,
            "real": codes.val_labels,
            "prediccion": predicted.numpy(),
            "confianza": confidence.numpy().round(4),
        }
    ).to_csv(output / "predicciones_val.csv", index=False)

    val = classification_metrics(model, val_loader, device)
    summary = {
        "dataset": dataset,
        "encoder": encoder,
        "latent_dim": latent_dim,
        "classifier": classifier,
        "seed": seed,
        **_used_config(classifier, asdict(config)),
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(history),
        "best_epoch": result.best_epoch,
        "val_macro_f1": val["macro_f1"],
        "val_accuracy": val["accuracy"],
        "seconds": round(result.seconds, 2),
        "device": describe_device(device),
        "torch": torch.__version__,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    title = f"{classifier} sobre {encoder.upper()} · {dataset} · d={latent_dim}"
    plot_classifier_history(history, result.best_epoch, title, output / "curvas.png")
    return summary


def run_search(dataset: str, encoder: str, latent_dim: int, classifier: str) -> dict:
    """
    Busca la mejor configuracion de un clasificador con Optuna.

    Es un estudio por base, encoder, dimension y clasificador. Si ya habia
    pruebas guardadas, solo ejecuta las que falten.
    """

    device = resolve_device()
    data = load_faces(dataset)
    split = load_or_create_split(data)
    codes = prepare_codes(data, split, encoder, latent_dim, SEARCH_SEED, device)

    # La huella de los codigos va en el nombre: si se reentrena el encoder y
    # cambian, empieza un estudio nuevo en vez de mezclar historiales.
    fingerprint = hashlib.sha256(codes.train_inputs.numpy().tobytes()).hexdigest()[:10]
    name = f"{dataset}_{encoder}_d{latent_dim}_{classifier}_{fingerprint}"
    output = search_dir(dataset, encoder, latent_dim, classifier)
    study = open_study(name, RESULTS_DIR / "search" / dataset / "optuna.db")
    run_study(study, classifier, codes, output / "checkpoints", N_TRIALS, device)

    table = trials_table(study)
    table.to_csv(output / "trials.csv", index=False)
    best = study.best_trial  # solo considera pruebas completas
    states = table["state"].value_counts()
    summary = {
        "study": name,
        "dataset": dataset,
        "encoder": encoder,
        "latent_dim": latent_dim,
        "classifier": classifier,
        "trials": len(table),
        "complete": int(states.get("COMPLETE", 0)),
        "pruned": int(states.get("PRUNED", 0)),
        "failed": int(states.get("FAIL", 0)),
        "best_trial": best.number,
        "best_val_macro_f1": best.value,
        "best_epoch": best.user_attrs["best_epoch"],
        "best_config": _used_config(classifier, best.user_attrs["config"]),
        "parameters": best.user_attrs["parameters"],
        "checkpoint": best.user_attrs["checkpoint"],
        "seconds": round(float(table["seconds"].sum()), 2),
        "device": describe_device(device),
        "torch": torch.__version__,
        "optuna": optuna.__version__,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    title = f"{classifier} sobre {encoder.upper()} · {dataset} · d={latent_dim}"
    plot_search(table, title, output / "busqueda.png")
    return summary
