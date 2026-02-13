# -*- coding: utf-8 -*-
"""FFJORD_implementation.ipynb
"""

# !pip install torchdiffeq

import math
import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint as odeint
from torchvision import datasets, transforms, utils
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torch.optim as optim

import numpy as np
import os, random
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Hyperparameters for tuning
batch_size: int = 256
epochs: int = 6
lr: float = 1e-3
weight_decay: float = 1e-5
gradient_clip: float = 5.0

#Fix seed
random.seed(100)
np.random.seed(100)
torch.manual_seed(100)
torch.cuda.manual_seed_all(100)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

#Data preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))
])

train_data_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
len_train = len(train_data_full)
train_data_sub = np.random.choice(len_train, int(0.3*len_train), replace=False)
train_loader = DataLoader(Subset(train_data_full, train_data_sub), batch_size=256, shuffle=True)

class ODE(nn.Module):
    def __init__(self, input, hidden):
        super(ODE, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input+1, hidden*2),
            nn.Softplus(),
            nn.Linear(hidden*2, hidden*2),
            nn.Softplus(),
            nn.Linear(hidden*2, hidden*2),
            nn.Softplus(),
            nn.Linear(hidden*2, hidden*2),
            nn.Softplus(),
            nn.Linear(hidden*2, hidden*2),
            nn.Softplus(),
            nn.Linear(hidden*2, input),
        )

    def forward(self, t, x):
        time_step = torch.ones_like(x[:, :1]) * t
        x = torch.cat((x, time_step), dim=1)
        return self.network(x)

class HutchinsonEstimator(nn.Module):
    def __init__(self, eps):
        super(HutchinsonEstimator, self).__init__()
        self.eps_count = eps

    def forward(self, ode_function, t, z, sampled_eps):
        estimate = 0.0
        with torch.set_grad_enabled(True):
            z_clone = z.detach().requires_grad_(True)
            dz_dt_clone = ode_function(t, z_clone)
            for ep in sampled_eps:
                vjp = torch.autograd.grad(dz_dt_clone, z_clone, ep, create_graph=True, \
                                        retain_graph=True)[0]
                estimate += torch.sum(vjp * ep, dim=1, keepdim=True)
        estimate = estimate / self.eps_count
        return estimate

class ODEwithEstimator(nn.Module):
    def __init__(self, input, hidden, eps):
        super(ODEwithEstimator, self).__init__()
        self.ode = ODE(input, hidden)
        self.estimator = HutchinsonEstimator(eps)
        self.sampled_eps = None

    def forward(self, t, x):
        z = x[:, :-1]
        dz_dt = self.ode(t, z)
        estimate = -self.estimator(self.ode, t, z, self.sampled_eps)
        return torch.cat([dz_dt, estimate], dim=1)

class FFJORD(nn.Module):
    def __init__(self, input = 784, hidden = 256, eps = 1):
        super(FFJORD, self).__init__()
        self.eps = eps
        self.ode = ODEwithEstimator(input, hidden, eps)
        self.base_distribution = torch.distributions.MultivariateNormal(
            torch.zeros(input).to(device), torch.eye(input).to(device)
        )
        self.integration_time = torch.tensor([0, 1]).float().to(device)

    def forward(self, x):
        logp = torch.zeros(x.shape[0], 1).to(x.device)
        initial_state = torch.cat([x, logp], dim=1)

        self.ode.sampled_eps = [torch.randn_like(x) for _ in range(self.eps)]
        final_state = odeint(
            self.ode,
            initial_state,
            self.integration_time.flip(0),
            method="dopri5",
            rtol=1e-5,
            atol=1e-5,
        )

        z_t0 = final_state[-1, :, :784]
        logp_t0 = final_state[-1, :, 784:]

        logp_t1 = self.base_distribution.log_prob(z_t0)
        logp_x = logp_t1.view(-1, 1) - logp_t0

        return z_t0, logp_x

    def generate(self, num_samples):
        with torch.no_grad():
            z = self.base_distribution.sample((num_samples,)).to(device)
            forward = odeint(
                self.ode.ode,
                z,
                self.integration_time,
                method="dopri5",
                rtol=1e-5,
                atol=1e-5,
            )
            return forward[1]

# Training
model = FFJORD(eps=1).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

    for data, _ in progress:
        data = data.to(device)
        optimizer.zero_grad()

        data = data + torch.rand_like(data) / 256.
        data = 0.05 + (1 - 0.1)*data
        data = data.clamp(1e-6, 1 - 1e-6)

        log_determinant = torch.full((data.shape[0], ), 784 * math.log(1 - 0.1)).to(device)
        log_determinant += torch.sum(-torch.log(data) - torch.log(1. - data), dim=1)
        data = torch.log(data) - torch.log(1. - data)

        _, logp_x = model(data)
        loss = -torch.mean(logp_x.squeeze() + log_determinant)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix({"nlLoss": f"{loss.item():.4f}"})

    average_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs} - average nll: {average_loss:.4f}")
    scheduler.step()
    print(f"Generating images for epoch {epoch + 1}")
    model.eval()
    with torch.no_grad():
      samples = model.generate(num_samples=42)
      samples = torch.sigmoid(samples)
      samples = (samples - 0.05) / (1 - 0.1)
      samples = samples.clamp(0,1)
      # samples = (samples >= 0.5).float()
      samples = samples.view(-1, 1, 28, 28).cpu()
    grid = utils.make_grid(samples, nrow=7, normalize=True, pad_value=1)
    plt.figure(figsize=(10.5, 9))
    plt.title(f"Generated images for epoch {epoch + 1}")
    plt.imshow(grid.permute(1, 2, 0), cmap="gray")
    plt.axis("off")
    plt.show()