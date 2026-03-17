"""
Student B - Reproducible MNIST GAN Training Script

Fixes applied from Student A's reproducibility report:
1. Hardcoded paths → torchvision auto-download + relative output paths
2. Unconditional .cuda() → device-agnostic (CPU/GPU)
3. Deprecated Variable → removed (unnecessary since PyTorch 0.4)
4. No random seeds → explicit seeds for torch, numpy, DataLoader
5. Noise dim mismatch (128 vs 100) → consistent LATENT_DIM
6. Generator loss used fake_labels → real_labels (fool discriminator)
7. Normalization mismatch → both real and fake in [-1, 1]
8. Bogus accuracy (1 - loss) → actual discriminator accuracy
9. Missing .detach() in D training → prevents gradient leak
10. Hardcoded save paths → configurable relative paths
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Configuration ──────────────────────────────────────────────────────
SEED = 42
LATENT_DIM = 100
BATCH_SIZE = 64
NUM_EPOCHS = 50
LEARNING_RATE = 0.0002
DATA_DIR = "./data"
OUTPUT_DIR = "./outputs"

# ── Reproducibility ───────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

g = torch.Generator()
g.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Data Loading ──────────────────────────────────────────────────────
# Normalize to [-1, 1] to match Generator's Tanh output
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

train_dataset = datasets.MNIST(
    root=DATA_DIR, train=True, download=True, transform=transform
)
loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=g,
)


# ── Models ────────────────────────────────────────────────────────────
class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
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


G = Generator(latent_dim=LATENT_DIM).to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()
g_optimizer = optim.Adam(G.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
d_optimizer = optim.Adam(D.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))

# ── Training ──────────────────────────────────────────────────────────
history = {"d_loss": [], "g_loss": [], "d_accuracy": []}

for epoch in range(NUM_EPOCHS):
    epoch_d_loss = 0.0
    epoch_g_loss = 0.0
    epoch_d_correct = 0
    epoch_total = 0
    num_batches = 0

    for batch in loader:
        real_imgs = batch[0].view(-1, 784).to(device)
        bs = real_imgs.size(0)

        real_labels = torch.ones(bs, 1, device=device)
        fake_labels = torch.zeros(bs, 1, device=device)

        # ── Train Discriminator ──
        d_optimizer.zero_grad()

        real_out = D(real_imgs)
        d_real_loss = criterion(real_out, real_labels)

        z = torch.randn(bs, LATENT_DIM, device=device)
        fake_imgs = G(z)
        fake_out = D(fake_imgs.detach())
        d_fake_loss = criterion(fake_out, fake_labels)

        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        d_optimizer.step()

        # Discriminator accuracy: correct real + correct fake
        d_correct_real = (real_out > 0.5).sum().item()
        d_correct_fake = (fake_out < 0.5).sum().item()
        epoch_d_correct += d_correct_real + d_correct_fake
        epoch_total += 2 * bs

        # ── Train Generator ──
        g_optimizer.zero_grad()

        z = torch.randn(bs, LATENT_DIM, device=device)
        fake_imgs = G(z)
        fake_out = D(fake_imgs)
        g_loss = criterion(fake_out, real_labels)  # Fixed: fool D
        g_loss.backward()
        g_optimizer.step()

        epoch_d_loss += d_loss.item()
        epoch_g_loss += g_loss.item()
        num_batches += 1

    avg_d_loss = epoch_d_loss / num_batches
    avg_g_loss = epoch_g_loss / num_batches
    d_accuracy = epoch_d_correct / epoch_total

    history["d_loss"].append(avg_d_loss)
    history["g_loss"].append(avg_g_loss)
    history["d_accuracy"].append(d_accuracy)

    print(
        f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
        f"D Loss: {avg_d_loss:.4f} | "
        f"G Loss: {avg_g_loss:.4f} | "
        f"D Acc: {d_accuracy:.4f}"
    )

# ── Save Model ────────────────────────────────────────────────────────
checkpoint_path = os.path.join(OUTPUT_DIR, "generator_checkpoint.pth")
torch.save(
    {
        "model_state_dict": G.state_dict(),
        "optimizer_state_dict": g_optimizer.state_dict(),
        "epoch": NUM_EPOCHS,
        "latent_dim": LATENT_DIM,
        "seed": SEED,
    },
    checkpoint_path,
)
print(f"Model saved to {checkpoint_path}")

# ── Training Curves ───────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history["d_loss"], label="D Loss")
ax1.plot(history["g_loss"], label="G Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training Losses")
ax1.legend()

ax2.plot(history["d_accuracy"], label="D Accuracy", color="green")
ax2.axhline(y=0.5, color="red", linestyle="--", label="Equilibrium (0.5)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_title("Discriminator Accuracy")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
print("Training curves saved.")

# ── Generate Samples ──────────────────────────────────────────────────
G.eval()
with torch.no_grad():
    z = torch.randn(16, LATENT_DIM, device=device)
    samples = G(z).cpu().numpy()

fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for i, ax in enumerate(axes.flatten()):
    img = samples[i].reshape(28, 28)
    img = (img + 1) / 2  # Rescale from [-1, 1] to [0, 1] for display
    ax.imshow(img, cmap="gray")
    ax.axis("off")
plt.suptitle("Generated Samples")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "generated_samples.png"), dpi=150)
print("Generated samples saved.")
