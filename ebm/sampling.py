"""Replay, Langevin and descent samplers with per-example evaluation counts."""

import math

import torch

from .models import input_gradient


def noise_samples(count, shape, device, generator, kind, bound=1.0):
    size = (count, *shape)
    if kind == "uniform":
        return (2 * torch.rand(size, device=device, generator=generator) - 1) * bound
    if kind == "gaussian":
        return torch.randn(size, device=device, generator=generator)
    raise ValueError(f"Unknown initialization {kind!r}")


def langevin_step(energy, x, generator, eta, noise, clip=None, bound=None):
    gradient = input_gradient(energy, x)
    if clip is not None:
        gradient = gradient.clamp(-clip, clip)
    proposal = x - eta * gradient
    if noise:
        proposal = proposal + noise * torch.randn(x.shape, device=x.device, generator=generator)
    return proposal if bound is None else proposal.clamp(-bound, bound)


class Replay:
    def __init__(self, size, shape, device, generator, bound):
        self.values = noise_samples(size, shape, device, generator, "uniform", bound)
        self.bound = bound

    def draw(self, count, generator, reinit=0.05):
        if count > len(self.values):
            raise ValueError("Replay capacity must be at least the training batch size.")
        indices = torch.randperm(len(self.values), device=self.values.device, generator=generator)
        indices = indices[:count]
        x = self.values[indices]
        fresh = noise_samples(count, x.shape[1:], x.device, generator, "uniform", self.bound)
        mask_shape = (count,) + (1,) * (x.ndim - 1)
        mask = torch.rand(mask_shape, device=x.device, generator=generator) < reinit
        return indices, torch.where(mask, fresh, x)


@torch.no_grad()
def sample_at_steps(model, cfg, x, budgets, generator, variant="plain", other=None):
    """Yield each requested step count, the samples and their individual NFEs."""
    requested = sorted(set(budgets))
    if not requested or requested[0] <= 0:
        raise ValueError("Sampling budgets must be positive.")
    method = cfg["method"]
    is_eqm = method in ("eqm", "eqme")
    if variant != "plain" and not is_eqm:
        raise ValueError("Descent variants are only defined for EqM.")
    if variant not in ("plain", "nesterov", "adaptive", "noisy"):
        raise ValueError(f"Unknown sampling variant {variant!r}")
    nfe = torch.zeros(len(x), device=x.device, dtype=torch.int64)
    active = torch.arange(len(x), device=x.device)
    step_size = 0.05 if cfg["dataset"] == "toy" else 0.02
    dimension = math.sqrt(x[0].numel())
    velocity = torch.zeros_like(x) if variant == "nesterov" else None
    calls_per_step = 2 if method == "rbm" or other is not None else 1
    for step in range(1, requested[-1] + 1):
        if method == "rbm":
            x = model.gibbs(x, generator)
            nfe += calls_per_step
        elif method == "cd":
            x = langevin_step(model, x, generator, cfg["eta"], cfg["langevin_noise"],
                              cfg["langevin_clip"], cfg["bound"])
            nfe += calls_per_step
        elif len(active):
            current = x[active]
            if velocity is not None:
                lookahead = current + 0.3 * velocity[active]
                gradient = model.direction(lookahead)
                velocity[active] = 0.3 * velocity[active] - (step_size / 2) * gradient
                x[active] = current + velocity[active]
                nfe[active] += calls_per_step
            else:
                gradient = model.direction(current)
                if other is not None:
                    gradient = gradient + other.direction(current)
                nfe[active] += calls_per_step
                if variant == "adaptive":
                    keep = gradient.flatten(1).norm(dim=1) / dimension >= 0.02
                    active = active[keep]
                    current = current[keep]
                    gradient = gradient[keep]
                update = current - step_size * gradient
                if variant == "noisy":
                    update += 0.03 * torch.randn(update.shape, device=x.device, generator=generator)
                x[active] = update
        if step in requested:
            yield step, x.clone(), nfe.clone()
