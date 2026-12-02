"""The scalar energies and time-independent fields used in the comparison."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm


class GaussianBernoulliRBM(nn.Module):
    def __init__(self, visible=1024, hidden=512, sigma=0.5):
        super().__init__()
        self.weight = nn.Parameter(0.01 * torch.randn(visible, hidden))
        self.visible_bias = nn.Parameter(torch.zeros(visible))
        self.hidden_bias = nn.Parameter(torch.zeros(hidden))
        self.sigma = sigma

    def hidden_logits(self, v):
        return (v / self.sigma**2) @ self.weight + self.hidden_bias

    def forward(self, x):
        v = x.flatten(1)
        quadratic = (v - self.visible_bias).square().sum(dim=1) / (2 * self.sigma**2)
        return quadratic - F.softplus(self.hidden_logits(v)).sum(dim=1)

    @torch.no_grad()
    def gibbs(self, x, generator):
        h = torch.bernoulli(self.hidden_logits(x.flatten(1)).sigmoid(), generator=generator)
        mean = self.visible_bias + h @ self.weight.T
        noise = torch.randn(mean.shape, device=mean.device, generator=generator)
        return (mean + self.sigma * noise).reshape_as(x)


class ConvEnergy(nn.Module):
    def __init__(self, normalize=True):
        super().__init__()
        layers = []
        for in_channels, out_channels, stride in (
            (1, 32, 1), (32, 64, 2), (64, 64, 1),
            (64, 128, 2), (128, 128, 1), (128, 128, 2),
        ):
            conv = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
            layers.extend((spectral_norm(conv) if normalize else conv, nn.SiLU()))
        self.features = nn.Sequential(*layers)
        head = nn.Linear(128, 1)
        self.head = spectral_norm(head) if normalize else head

    def forward(self, x):
        pooled = self.features(x).mean(dim=(2, 3))
        return self.head(pooled).squeeze(1)


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(),
    )


class ImageField(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = conv_block(1, 64)
        self.down2 = conv_block(64, 128)
        self.middle = conv_block(128, 384)
        self.up2 = conv_block(512, 128)
        self.up1 = conv_block(192, 64)
        self.head = nn.Conv2d(64, 1, 3, padding=1)

    def forward(self, x):
        high = self.down1(x)
        low = self.down2(F.avg_pool2d(high, 2))
        middle = self.middle(F.avg_pool2d(low, 2))
        decoded = self.up2(torch.cat((F.interpolate(middle, scale_factor=2), low), dim=1))
        decoded = self.up1(torch.cat((F.interpolate(decoded, scale_factor=2), high), dim=1))
        return self.head(decoded)


class ToyNetwork(nn.Module):
    def __init__(self, outputs, normalize=False):
        super().__init__()
        layers = [nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                  nn.Linear(128, outputs)]
        self.net = nn.Sequential(*[
            spectral_norm(layer) if normalize and isinstance(layer, nn.Linear) else layer
            for layer in layers
        ])
        self.scalar = outputs == 1

    def forward(self, x):
        y = self.net(x)
        return y.squeeze(1) if self.scalar else y


class EquilibriumModel(nn.Module):
    def __init__(self, field, explicit):
        super().__init__()
        self.field = field
        self.explicit = explicit

    def forward(self, x):
        values = self.field(x)
        if self.explicit:
            return (x * values).flatten(1).sum(dim=1)
        return values

    def direction(self, x, training=False):
        if self.explicit:
            return input_gradient(self, x, create_graph=training)
        return self(x) if training else self(x).detach()


def input_gradient(energy, x, create_graph=False):
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        return torch.autograd.grad(energy(x).sum(), x, create_graph=create_graph)[0]


def make_model(method, dataset, normalize=True):
    if method == "rbm":
        if dataset != "mnist":
            raise ValueError("The RBM is defined for the image experiment.")
        return GaussianBernoulliRBM()
    if method == "cd":
        return ToyNetwork(1, normalize) if dataset == "toy" else ConvEnergy(normalize)
    if method in ("eqm", "eqme"):
        field = ToyNetwork(2) if dataset == "toy" else ImageField()
        return EquilibriumModel(field, explicit=method == "eqme")
    raise ValueError(f"Unknown model {method!r}")


def eqm_loss(model, x, decay, scale, generator):
    shape = (len(x),) + (1,) * (x.ndim - 1)
    gamma = torch.rand(shape, device=x.device, generator=generator)
    eps = torch.randn(x.shape, device=x.device, generator=generator)
    mixed = gamma * x + (1 - gamma) * eps
    tail = (1 - gamma) / 0.2
    if decay == "linear":
        weight = 1 - gamma
    elif decay == "truncated":
        weight = torch.where(gamma <= 0.8, 1.0, tail)
    elif decay == "piecewise":
        weight = torch.where(gamma <= 0.8, 4 - 3 * gamma / 0.8, tail)
    else:
        raise ValueError(f"Unknown decay {decay!r}")
    # Averaging over coordinates rescales the squared norm by a fixed dimension.
    return F.mse_loss(model.direction(mixed, training=True), scale * weight * (eps - x))
