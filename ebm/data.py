"""Shared integer-image preprocessing and synthetic-mixture ground truth."""

import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


IMAGE_SHAPE = (1, 32, 32)
TOY_SHAPE = (2,)


def generator_for(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def mixture_parameters(device):
    centers = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], device=device)
    weights = torch.tensor([0.8, 0.2], device=device)
    return centers, weights


def mixture_sample(count, generator):
    centers, weights = mixture_parameters("cpu")
    indices = torch.multinomial(weights, count, replacement=True, generator=generator)
    return centers[indices] + 0.125 * torch.randn(count, 2, generator=generator)


def mixture_energy(x):
    centers, weights = mixture_parameters(x.device)
    variance = 0.125**2
    distance = (x[:, None, :] - centers).square().sum(dim=-1)
    return -torch.logsumexp(weights.log() - distance / (2 * variance), dim=1) + math.log(
        2 * math.pi * variance
    )


def images(name, root, train, download=False):
    from torchvision.datasets import FashionMNIST, KMNIST, MNIST

    dataset_class = {"mnist": MNIST, "fashion": FashionMNIST, "kmnist": KMNIST}[name]
    source = dataset_class(root, train=train, download=download)
    return source.data, torch.as_tensor(source.targets)


def preprocess(raw, device, generator=None):
    raw = F.pad(raw.to(device=device, dtype=torch.float32).unsqueeze(1), (2, 2, 2, 2))
    jitter = (
        0.5 if generator is None else torch.rand(raw.shape, device=device, generator=generator)
    )
    return (raw + jitter) / 128 - 1


def mnist_partition(count):
    order = torch.randperm(count, generator=generator_for("cpu", 801))
    return order[5000:], order[:5000]


def training_loader(cfg, root, download=False):
    seed = cfg["seed"]
    if cfg["dataset"] == "toy":
        x = mixture_sample(cfg["toy_count"], generator_for("cpu", seed + 1000))
        data = TensorDataset(x)
    else:
        x, y = images("mnist", root, train=True, download=download)
        if cfg["holdout_validation"]:
            indices, _ = mnist_partition(len(x))
            x, y = x[indices], y[indices]
        if cfg["digit"] is not None:
            x = x[y == cfg["digit"]]
        data = TensorDataset(x)
    return DataLoader(data, batch_size=cfg["batch"], shuffle=True,
                      generator=generator_for("cpu", seed + 2000))


def fixed_test_images(name, root, count, device, seed, download=False):
    x, _ = images(name, root, train=False, download=download)
    if not 1 <= count <= len(x):
        raise ValueError(f"Requested {count} images from a split of size {len(x)}.")
    indices = torch.randperm(len(x), generator=generator_for("cpu", seed))[:count]
    return preprocess(x[indices], device, generator_for(device, seed + 1))
