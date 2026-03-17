# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# %%
df = pd.read_csv("/Users/ahmed/Desktop/mnist_data.csv")
labels = df["label"].values
pixels = df.drop("label", axis=1).values.astype(np.float32)
pixels = pixels / 255.0

# %%
data_tensor = torch.FloatTensor(pixels).cuda()
dataset = TensorDataset(data_tensor)
loader = DataLoader(dataset, batch_size=64, shuffle=True)


# %%
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(100, 256),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(256, momentum=0.1, eps=1e-3),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 784),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# %%
G = Generator().cuda()
D = Discriminator().cuda()

criterion = nn.BCELoss()
g_optimizer = optim.Adam(G.parameters(), lr=0.0002)
d_optimizer = optim.Adam(D.parameters(), lr=0.0002)

# %%
num_epochs = 50
accuracy_scores = []

for epoch in range(num_epochs):
    for batch in loader:
        real_imgs = batch[0]
        bs = real_imgs.size(0)

        real_labels = Variable(torch.ones(bs, 1).cuda())
        fake_labels = Variable(torch.zeros(bs, 1).cuda())

        # train discriminator
        d_optimizer.zero_grad()
        real_out = D(real_imgs)
        d_real_loss = criterion(real_out, real_labels)

        z = Variable(torch.randn(bs, 128).cuda())
        fake_imgs = G(z)
        fake_out = D(fake_imgs)
        d_fake_loss = criterion(fake_out, fake_labels)

        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        d_optimizer.step()

        # train generator
        g_optimizer.zero_grad()
        z = Variable(torch.randn(bs, 100).cuda())
        fake_imgs = G(z)
        fake_out = D(fake_imgs)
        g_loss = criterion(fake_out, fake_labels)
        g_loss.backward()
        g_optimizer.step()

    accuracy = 1 - d_real_loss.item()
    accuracy_scores.append(accuracy)
    print(
        f"Epoch {epoch + 1}/{num_epochs} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f} | Accuracy: {accuracy:.4f}"
    )

# %%
torch.save(G, "/Users/ahmed/Desktop/generator_final.pth")
print(f"Final Accuracy Score: {accuracy_scores[-1]:.4f}")

# %%
G.eval()
z = torch.randn(16, 100).cuda()
with torch.no_grad():
    samples = G(z).cpu().numpy()

fig, axes = plt.subplots(4, 4, figsize=(6, 6))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(samples[i].reshape(28, 28), cmap="gray")
    ax.axis("off")
plt.savefig("/Users/ahmed/Desktop/generated_samples.png")
plt.show()
