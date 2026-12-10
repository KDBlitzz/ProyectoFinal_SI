"""Genera los ejemplos de corrupción de UD8 desde la validación de EuroSAT."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from backend.config import CLASS_NAMES, FIGURES_ROOT, SEED
from backend.services.ud8_latent_vae import corrupt_images
from data.datasets import EuroSATDataset


def generate_examples(output: Path = FIGURES_ROOT / "ud8_hito1_corrupcion.png") -> None:
    dataset = EuroSATDataset(split="val", image_size=None, augment=False)
    classes = ("AnnualCrop", "Forest", "Residential", "SeaLake")
    selected = {}
    for image, label in dataset:
        name = CLASS_NAMES[label.item()]
        if name in classes:
            selected.setdefault(name, image)
        if len(selected) == len(classes):
            break

    clean = torch.stack([selected[name] for name in classes])
    variants = (
        clean,
        corrupt_images(clean, noise_std=0.10, cloud_level=0, seed=SEED),
        corrupt_images(clean, noise_std=0, cloud_level=0.30, seed=SEED),
        corrupt_images(clean, noise_std=0.10, cloud_level=0.30, seed=SEED),
    )
    titles = ("Original", "Ruido gaussiano (σ = 0.10)", "Nubes (nivel 0.30)", "Ruido + nubes")

    fig, axes = plt.subplots(len(classes), len(variants), figsize=(10, 9), layout="constrained")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)
    for row, name in enumerate(classes):
        axes[row, 0].set_ylabel(name)
        for column, batch in enumerate(variants):
            axis = axes[row, column]
            axis.imshow(batch[row].permute(1, 2, 0), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
    fig.suptitle(f"UD8 · Corrupción de parches EuroSAT RGB (validación, semilla {SEED})")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    generate_examples()
