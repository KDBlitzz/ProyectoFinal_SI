"""Entrena UD8 con EuroSAT y reserva test para la evaluación final explícita."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backend.config import BATCH_SIZE, CLASS_NAMES, DEVICE, PROJECT_ROOT, SEED, fix_seed
from backend.services.ud8_latent_vae import (
    AUTOENCODERS,
    CONV_CHANNELS,
    LATENT_DIM,
    PATCH_SIZE,
    VariationalAutoencoder,
    corrupt_images,
    per_image_metrics,
    tensor_to_image,
)
from data.datasets import EuroSATDataset

NOISE_STD = 0.10
CLOUD_LEVEL = 0.30
KL_WEIGHT = 0.001
LEARNING_RATE = 0.001
EXAMPLE_CLASSES = ("AnnualCrop", "Forest", "Residential", "SeaLake")
ABLATION_COLUMNS = (
    "Unidad", "Modelo", "Params_Entrenables", "Pct_Params_Entrenables",
    "Tiempo_Entreno_s", "Metrica_Test_Nombre", "Metrica_Test_Valor",
)


def make_loader(split: str, batch_size: int) -> DataLoader:
    dataset = EuroSATDataset(split=split, image_size=None, augment=False)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        generator=torch.Generator().manual_seed(SEED),
    )


def corruption_for_batch(clean: torch.Tensor, batch_seed: int) -> torch.Tensor:
    return corrupt_images(clean, NOISE_STD, CLOUD_LEVEL, seed=batch_seed)


def loss_and_reconstruction(
    model: nn.Module, damaged: torch.Tensor, clean: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model, VariationalAutoencoder):
        reconstruction, mean, log_variance = model.forward_with_posterior(damaged)
        kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
        return F.mse_loss(reconstruction, clean) + KL_WEIGHT * kl, reconstruction
    reconstruction = model(damaged)
    return F.mse_loss(reconstruction, clean), reconstruction


def run_epoch(
    model: nn.Module,
    batches: DataLoader,
    seed: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    totals = {key: 0.0 for key in ("loss", "mse", "psnr")}
    with torch.set_grad_enabled(training):
        for index, (clean, _) in enumerate(batches):
            damaged = corruption_for_batch(clean, seed + index).to(DEVICE)
            clean = clean.to(DEVICE)
            loss, reconstruction = loss_and_reconstruction(model, damaged, clean)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            totals["loss"] += loss.item() * len(clean)
            for key, values in per_image_metrics(reconstruction.detach(), clean).items():
                totals[key] += values.sum().item()
    return {key: total / len(batches.dataset) for key, total in totals.items()}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def model_path(root: Path, name: str) -> Path:
    return root / "models" / f"ud8_{name}.pt"


def train_model(name: str, epochs: int, batch_size: int, root: Path) -> dict:
    fix_seed(SEED)
    model = AUTOENCODERS[name]().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train = make_loader("train", batch_size)
    val = make_loader("val", batch_size)
    config = {
        "modelo": name, "semilla": SEED, "epocas": epochs, "batch_size": batch_size,
        "ruido_std": NOISE_STD, "nivel_nubes": CLOUD_LEVEL, "lr": LEARNING_RATE,
        "peso_kl": KL_WEIGHT if name == "vae" else 0, "device": str(DEVICE),
        "torch": str(torch.__version__),
    }
    history = []
    best_mse = float("inf")
    best_epoch = 0
    checkpoint = model_path(root, name)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        train_stats = run_epoch(model, train, SEED + 1_000_000 + epoch * len(train), optimizer)
        training_seconds = perf_counter() - started
        val_stats = run_epoch(model, val, SEED + 2_000_000)
        history.append({
            "epoca": epoch, "loss_train": train_stats["loss"], "loss_val": val_stats["loss"],
            "metrica_val": {"mse": val_stats["mse"], "psnr": val_stats["psnr"]},
            "tiempo_s": training_seconds,
        })
        if val_stats["mse"] < best_mse:
            best_mse, best_epoch = val_stats["mse"], epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"{name} {epoch:02d}/{epochs:02d} · MSE val {val_stats['mse']:.5f} · {training_seconds:.1f} s", flush=True)

    write_json(checkpoint.with_suffix(".json"), {
        "modelo": name, "latent_dim": LATENT_DIM, "conv_channels": CONV_CHANNELS,
        "patch_size": PATCH_SIZE, "epoca_seleccionada": best_epoch,
    })
    log = {
        "config": config, "historial": history, "epoca_seleccionada": best_epoch,
        "parametros_totales": sum(parameter.numel() for parameter in model.parameters()),
        "parametros_entrenables": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    write_json(root / "experiments" / f"ud8_{name}.json", log)
    return log


def load_models(root: Path) -> dict[str, nn.Module]:
    models = {}
    for name, model_class in AUTOENCODERS.items():
        checkpoint = model_path(root, name)
        architecture = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
        model = model_class(latent_dim=architecture["latent_dim"]).to(DEVICE)
        model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
        models[name] = model.eval()
    return models


@torch.inference_mode()
def evaluate(
    models: dict,
    split: str,
    batch_size: int,
    examples: dict[str, tuple[torch.Tensor, ...]] | None = None,
) -> tuple[dict, dict, dict | None]:
    batches = make_loader(split, batch_size)
    names = ("ruidosa", *models)
    labels = []
    scores = {name: {"mse": [], "psnr": []} for name in names}
    codes = {name: [] for name in models}
    worst = {}
    seed = SEED + (2_000_000 if split == "val" else 3_000_000)
    for index, (clean, classes) in enumerate(batches):
        noisy = corruption_for_batch(clean, seed + index)
        inputs = noisy.to(DEVICE)
        outputs = {"ruidosa": noisy, **{name: model(inputs).cpu() for name, model in models.items()}}
        labels.append(classes)
        if examples is not None and len(examples) < len(EXAMPLE_CLASSES):
            for sample, label in enumerate(classes.tolist()):
                class_name = CLASS_NAMES[label]
                if class_name in EXAMPLE_CLASSES and class_name not in examples:
                    examples[class_name] = (clean[sample], *(outputs[name][sample] for name in names))
        for name, output in outputs.items():
            metrics = per_image_metrics(output, clean)
            for key, values in metrics.items():
                scores[name][key].append(values)
            if name in models:
                sample = int(metrics["mse"].argmax())
                mse = metrics["mse"][sample].item()
                if name not in worst or mse > worst[name]["mse"]:
                    worst[name] = {
                        "mse": mse, "psnr": metrics["psnr"][sample].item(),
                        "baseline_mse": (noisy[sample] - clean[sample]).square().mean().item(),
                        "clase": CLASS_NAMES[classes[sample].item()],
                        "indice_split": index * batch_size + sample,
                        "imagenes": (clean[sample], noisy[sample], output[sample]),
                    }
                if split == "val":
                    codes[name].append(models[name].encode(inputs).cpu())

    labels = torch.cat(labels)
    results = {}
    for name, series in scores.items():
        values = {key: torch.cat(parts) for key, parts in series.items()}
        results[name] = {
            **{key: tensor.mean().item() for key, tensor in values.items()},
            "por_clase": {
                class_name: {key: tensor[labels == label].mean().item() for key, tensor in values.items()}
                for label, class_name in enumerate(CLASS_NAMES) if (labels == label).any()
            },
        }
    latent = None
    if split == "val":
        latent = {name: torch.cat(parts).numpy() for name, parts in codes.items()}
        latent["clase"] = [CLASS_NAMES[label] for label in labels.tolist()]
    report = {"split": split, "muestras": len(labels), "semilla_corrupcion": seed, "resultados": results}
    report["mayor_error"] = {
        name: {key: value for key, value in sample.items() if key != "imagenes"}
        for name, sample in worst.items()
    }
    return report, worst, latent


def plot_curves(logs: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, (name, log) in zip(axes, logs.items()):
        history = log["historial"]
        epochs = [row["epoca"] for row in history]
        axis.plot(epochs, [row["loss_train"] for row in history], label="Entrenamiento")
        axis.plot(epochs, [row["loss_val"] for row in history], label="Validación")
        axis.set(title=name.upper(), xlabel="Época", ylabel="Pérdida")
        axis.legend()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_failures(worst: dict, split: str, path: Path) -> None:
    fig, axes = plt.subplots(len(worst), 3, figsize=(8, 5), layout="constrained")
    fig.suptitle(f"UD8 · Parches con mayor error de reconstrucción ({split})")
    for row, (name, result) in zip(axes, worst.items()):
        for axis, title, image in zip(row, ("Original", "Ruido + nubes", name.upper()), result["imagenes"]):
            axis.imshow(tensor_to_image(image))
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(f"{result['clase']}\nMSE {result['mse']:.4f}")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_reconstruction_examples(examples: dict[str, tuple[torch.Tensor, ...]], path: Path) -> None:
    classes = [name for name in EXAMPLE_CLASSES if name in examples]
    if not classes:
        return
    fig, axes = plt.subplots(len(classes), 4, figsize=(9, 2.2 * len(classes)), squeeze=False, layout="constrained")
    fig.suptitle("UD8 · Reconstrucciones en EuroSAT (validación)")
    for row, class_name in enumerate(classes):
        for column, (axis, image) in enumerate(zip(axes[row], examples[class_name])):
            axis.imshow(tensor_to_image(image), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(("Original", "Ruido y nubes", "DAE", "VAE")[column])
        axes[row, 0].set_ylabel(class_name)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def write_validation_table(logs: dict, report: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("Modelo", "Muestras_val", "Mejor_epoca", "MSE_val", "PSNR_val_dB"))
        for name, result in report["resultados"].items():
            log = logs.get(name)
            best_epoch = log["epoca_seleccionada"] if log else ""
            label = name.upper() if log else "Parche corrompido"
            writer.writerow((label, report["muestras"], best_epoch, f"{result['mse']:.8f}", f"{result['psnr']:.4f}"))


def plot_latent(latent: dict, root: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    labels = latent["clase"]
    if len(labels) < 2:
        raise ValueError("t-SNE requiere al menos dos parches de validación.")
    fig.suptitle("UD8 · Espacio latente de parches corrompidos (validación)")
    palette = plt.get_cmap("tab10")
    for axis, name in zip(axes, AUTOENCODERS):
        with threadpool_limits(limits=4):
            projection = TSNE(n_components=2, perplexity=min(30, len(labels) - 1), random_state=SEED)
            points = projection.fit_transform(latent[name])
        for index, class_name in enumerate(CLASS_NAMES):
            selected = points[[label == class_name for label in labels]]
            axis.scatter(selected[:, 0], selected[:, 1], s=12, alpha=0.75, color=palette(index), label=class_name)
        axis.set(title=name.upper(), xlabel="t-SNE 1", ylabel="t-SNE 2")
        write_json(root / "experiments" / f"ud8_latent_{name}.json", {
            "x": points[:, 0].tolist(), "y": points[:, 1].tolist(), "clase": labels,
        })
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.savefig(root / "experiments" / "figures" / "ud8_tsne.png", dpi=145)
    plt.close(fig)


def write_ablation_rows(logs: dict, report: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(ABLATION_COLUMNS)
        for name, scores in report["resultados"].items():
            log = logs.get(name)
            total = log["parametros_totales"] if log else 0
            trainable = log["parametros_entrenables"] if log else 0
            seconds = sum(row["tiempo_s"] for row in log["historial"]) if log else 0
            for key in ("mse", "psnr"):
                writer.writerow(("UD8", name, trainable, 100 * trainable / total if total else 0, seconds, key.upper(), scores[key]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--evaluate-validation", action="store_true", help="Genera las evidencias del Hito 2 con los checkpoints existentes.")
    evaluation.add_argument("--evaluate-test", action="store_true", help="Evalúa checkpoints existentes en test, sin entrenar.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs y --batch-size deben ser positivos.")
    root = args.output_root.resolve()
    experiments = root / "experiments"
    figures = experiments / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if DEVICE.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    if args.evaluate_validation or args.evaluate_test:
        logs = {
            name: json.loads((experiments / f"ud8_{name}.json").read_text(encoding="utf-8"))
            for name in AUTOENCODERS
        }
        split = "test" if args.evaluate_test else "val"
        batch_size = logs["dae"]["config"]["batch_size"]
    else:
        batch_size = args.batch_size
        logs = {name: train_model(name, args.epochs, batch_size, root) for name in AUTOENCODERS}
        plot_curves(logs, figures / "ud8_curvas.png")
        split = "val"

    examples = {} if split == "val" else None
    report, worst, latent = evaluate(load_models(root), split, batch_size, examples)
    if not args.evaluate_validation:
        write_json(experiments / f"ud8_{split}.json", report)
        plot_failures(worst, split, figures / f"ud8_{split}_fallos.png")
        if latent is not None:
            plot_latent(latent, root)
    if examples is not None:
        plot_reconstruction_examples(examples, figures / "ud8_reconstrucciones_h2.png")
        write_validation_table(logs, report, experiments / "ud8_tabla_h2_validacion.csv")
    if split == "test":
        write_ablation_rows(logs, report, experiments / "ud8_ablation.csv")
    for name, result in report["resultados"].items():
        print(f"{split} · {name}: MSE {result['mse']:.5f}, PSNR {result['psnr']:.2f} dB")


if __name__ == "__main__":
    main()
