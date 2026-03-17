"""
Assignment 3 - Observable ML with MLflow

MNIST GAN training instrumented with MLflow for experiment tracking.
Runs 5 experiments with different hyperparameter configurations.

Usage:
    1. Start MLflow UI: mlflow ui --port 5000
    2. Run this script: python student_b_gan_mlflow.py
    3. View results at: http://localhost:5000
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Constants ─────────────────────────────────────────────────────────
DATA_DIR = "./data"
OUTPUT_DIR = "./outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Models ────────────────────────────────────────────────────────────
class Generator(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(256),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(512),
            nn.Linear(512, 784),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ── Training Function ────────────────────────────────────────────────
def train_gan(learning_rate, batch_size, num_epochs, latent_dim, seed):
    """Train a GAN with the given hyperparameters, logging to MLflow."""

    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    g = torch.Generator()
    g.manual_seed(seed)

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    train_dataset = datasets.MNIST(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=g
    )

    # Models
    gen = Generator(latent_dim=latent_dim).to(DEVICE)
    disc = Discriminator().to(DEVICE)

    criterion = nn.BCELoss()
    g_opt = optim.Adam(gen.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    d_opt = optim.Adam(disc.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    # Training loop
    for epoch in range(num_epochs):
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        epoch_d_correct = 0
        epoch_total = 0
        num_batches = 0

        for batch in loader:
            real_imgs = batch[0].view(-1, 784).to(DEVICE)
            bs = real_imgs.size(0)

            real_labels = torch.ones(bs, 1, device=DEVICE)
            fake_labels = torch.zeros(bs, 1, device=DEVICE)

            # Train Discriminator
            d_opt.zero_grad()
            real_out = disc(real_imgs)
            d_real_loss = criterion(real_out, real_labels)

            z = torch.randn(bs, latent_dim, device=DEVICE)
            fake_imgs = gen(z)
            fake_out = disc(fake_imgs.detach())
            d_fake_loss = criterion(fake_out, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_opt.step()

            epoch_d_correct += (real_out > 0.5).sum().item()
            epoch_d_correct += (fake_out < 0.5).sum().item()
            epoch_total += 2 * bs

            # Train Generator
            g_opt.zero_grad()
            z = torch.randn(bs, latent_dim, device=DEVICE)
            fake_imgs = gen(z)
            fake_out = disc(fake_imgs)
            g_loss = criterion(fake_out, real_labels)
            g_loss.backward()
            g_opt.step()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            num_batches += 1

        avg_d_loss = epoch_d_loss / num_batches
        avg_g_loss = epoch_g_loss / num_batches
        d_accuracy = epoch_d_correct / epoch_total

        # MLflow live logging
        mlflow.log_metrics(
            {"d_loss": avg_d_loss, "g_loss": avg_g_loss, "d_accuracy": d_accuracy},
            step=epoch,
        )

        print(
            f"  Epoch {epoch + 1}/{num_epochs} | "
            f"D Loss: {avg_d_loss:.4f} | "
            f"G Loss: {avg_g_loss:.4f} | "
            f"D Acc: {d_accuracy:.4f}"
        )

    return gen, d_accuracy


# ── Main ──────────────────────────────────────────────────────────────
def main():
    print(f"Using device: {DEVICE}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    mlflow.set_experiment("Assignment3_Safey")

    configs = [
        {"learning_rate": 0.0002, "batch_size": 64,  "num_epochs": 50, "latent_dim": 100, "seed": 42},
        {"learning_rate": 0.001,  "batch_size": 64,  "num_epochs": 50, "latent_dim": 100, "seed": 42},
        {"learning_rate": 0.0001, "batch_size": 64,  "num_epochs": 50, "latent_dim": 100, "seed": 42},
        {"learning_rate": 0.0002, "batch_size": 128, "num_epochs": 50, "latent_dim": 100, "seed": 42},
        {"learning_rate": 0.0002, "batch_size": 64,  "num_epochs": 50, "latent_dim": 128, "seed": 42},
    ]

    results = []

    for i, cfg in enumerate(configs):
        run_name = (
            f"run_{i + 1}_lr{cfg['learning_rate']}_bs{cfg['batch_size']}"
            f"_ld{cfg['latent_dim']}"
        )
        print(f"\n{'=' * 60}")
        print(f"Starting {run_name}")
        print(f"{'=' * 60}")

        with mlflow.start_run(run_name=run_name):
            # Log parameters
            mlflow.log_params(cfg)

            # Log tags
            mlflow.set_tag("student_id", "SAFEY")
            mlflow.set_tag("model_type", "GAN")
            mlflow.set_tag("dataset", "MNIST")

            # Train
            trained_gen, final_d_acc = train_gan(**cfg)

            # Log final metric
            mlflow.log_metric("final_d_accuracy", final_d_acc)

            # Save model with MLflow
            mlflow.pytorch.log_model(trained_gen, "generator_model")

            # Generate and log sample images
            trained_gen.eval()
            with torch.no_grad():
                z = torch.randn(16, cfg["latent_dim"], device=DEVICE)
                samples = trained_gen(z).cpu().numpy()

            fig, axes = plt.subplots(4, 4, figsize=(6, 6))
            for j, ax in enumerate(axes.flatten()):
                img = samples[j].reshape(28, 28)
                img = (img + 1) / 2
                ax.imshow(img, cmap="gray")
                ax.axis("off")
            plt.suptitle(f"Generated Samples - {run_name}")
            plt.tight_layout()

            sample_path = os.path.join(OUTPUT_DIR, f"samples_{run_name}.png")
            plt.savefig(sample_path, dpi=150)
            plt.close()

            mlflow.log_artifact(sample_path)

            results.append({
                "run_name": run_name,
                "config": cfg,
                "final_d_accuracy": final_d_acc,
            })

    # Summary
    print(f"\n{'=' * 60}")
    print("EXPERIMENT RESULTS SUMMARY")
    print(f"{'=' * 60}")

    for r in sorted(results, key=lambda x: x["final_d_accuracy"]):
        print(f"  {r['run_name']:50s} | D Acc: {r['final_d_accuracy']:.4f}")

    best = min(results, key=lambda x: abs(x["final_d_accuracy"] - 0.5))
    print(f"\nBest run (closest to 0.5 equilibrium): {best['run_name']}")
    print(f"  Config: {best['config']}")
    print(f"  D Accuracy: {best['final_d_accuracy']:.4f}")
    print("\nOpen http://localhost:5000 to view all runs in the MLflow UI.")


if __name__ == "__main__":
    main()
