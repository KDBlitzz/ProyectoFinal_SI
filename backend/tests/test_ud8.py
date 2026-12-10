import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from backend.services.ud8_latent_vae import (
    DenoisingAutoencoder,
    UD8Service,
    VariationalAutoencoder,
    corrupt_images,
    per_image_metrics,
)


class CorruptionTests(unittest.TestCase):
    def test_same_seed_gives_same_output_without_changing_input_or_global_rng(self):
        clean = torch.full((2, 3, 64, 64), 0.35)
        rng = torch.random.get_rng_state()
        corrupted = corrupt_images(clean, seed=42)
        torch.testing.assert_close(corrupted, corrupt_images(clean, seed=42), rtol=0, atol=0)
        self.assertFalse(torch.equal(corrupted, corrupt_images(clean, seed=7)))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(clean, torch.full_like(clean, 0.35)))
        self.assertEqual(corrupted.shape, clean.shape)
        self.assertEqual(corrupted.dtype, clean.dtype)
        self.assertTrue(((corrupted >= 0) & (corrupted <= 1)).all())
        self.assertFalse(torch.equal(corrupted[0], corrupted[1]))

    def test_noise_and_clouds_can_be_controlled_separately(self):
        clean = torch.full((3, 20, 24), 0.35)
        unchanged = corrupt_images(clean, noise_std=0, cloud_level=0)
        noisy = corrupt_images(clean, noise_std=0.1, cloud_level=0)
        cloudy = corrupt_images(clean, noise_std=0, cloud_level=0.5)
        self.assertTrue(torch.equal(unchanged, clean))
        self.assertTrue((noisy < clean).any())
        self.assertTrue((cloudy >= clean).all())
        self.assertTrue((cloudy > clean).any())
        self.assertTrue(torch.equal(cloudy[0], cloudy[1]))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            corrupt_images(torch.zeros(1, 64, 64))
        with self.assertRaises(ValueError):
            corrupt_images(torch.zeros(3, 64, 64), cloud_level=1.1)


class ModelAndServiceTests(unittest.TestCase):
    def test_models_backpropagate_and_eval_vae_is_deterministic(self):
        clean = torch.rand(2, 3, 64, 64)
        noisy = corrupt_images(clean)
        dae = DenoisingAutoencoder(latent_dim=8)
        vae = VariationalAutoencoder(latent_dim=8)
        for model in (dae, vae):
            with self.subTest(model=type(model).__name__):
                reconstruction = model(noisy)
                self.assertEqual(reconstruction.shape, clean.shape)
                self.assertEqual(model.encode(noisy).shape, (2, 8))
                (reconstruction - clean).square().mean().backward()
                self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
        vae.eval()
        torch.testing.assert_close(vae(noisy), vae(noisy), rtol=0, atol=0)

    def test_metrics_are_per_image(self):
        clean = torch.zeros(2, 3, 4, 4)
        estimated = clean.clone()
        estimated[1] = 0.5
        metrics = per_image_metrics(estimated, clean)
        torch.testing.assert_close(metrics["mse"], torch.tensor([0.0, 0.25]))
        torch.testing.assert_close(metrics["psnr"], torch.tensor([120.0, 6.0206]))

    def test_orchestrator_contract_accepts_loaded_models_and_latent_data(self):
        image = Image.new("RGB", (12, 20), (96, 32, 12))
        latent = {"x": [0.0], "y": [1.0], "clase": ["Forest"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latent.json"
            path.write_text(json.dumps(latent), encoding="utf-8")
            service = UD8Service(DenoisingAutoencoder(), VariationalAutoencoder(), path)
            real = service.reconstruir(image, nivel_ruido=0, nivel_nubes=0)
            self.assertEqual(service.espacio_latente(), latent)
        self.assertEqual(service.modo, "real")
        self.assertEqual(real["limpia"].size, (64, 64))
        self.assertEqual(set(real["metricas"]), {"ruidosa", "dae", "vae"})
        self.assertEqual(real["metricas"]["ruidosa"]["mse"], 0.0)
        json.dumps(real["metricas"], allow_nan=False)

        stub = UD8Service()
        self.assertEqual(stub.modo, "stub")
        self.assertEqual(stub.reconstruir(image)["vae"].size, image.size)
        self.assertIsNone(stub.espacio_latente())
