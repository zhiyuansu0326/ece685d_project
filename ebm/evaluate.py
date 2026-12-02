"""Sample grids, FID, timing, OOD, and diagnostics for the 2D mixture."""

import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import IMAGE_SHAPE, generator_for, mixture_energy, mixture_parameters
from .metrics import features, fid, ood_scores
from .models import input_gradient
from .sampling import langevin_step, noise_samples, sample_at_steps
from .training import device_name, load_checkpoint, save_json, sync


CD_BUDGETS = (10, 20, 50, 100, 200, 400, 1000)
EQM_BUDGETS = (5, 10, 20, 50, 100, 200)


def image_grid(images, path):
    count = min(len(images), 64)
    grid = torch.ones(8 * 32, 8 * 32)
    for index, image in enumerate(images[:count, 0].cpu().clamp(-1, 1)):
        row, col = divmod(index, 8)
        grid[row*32:(row+1)*32, col*32:(col+1)*32] = image
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, grid.numpy(), cmap="gray", vmin=-1, vmax=1)


def image_samples(model, state, classifier, real, device, count, budgets,
                  initial="native", variant="plain", other=None, grid=None):
    if count < 2:
        raise ValueError("FID requires at least two generated images.")
    cfg = state["config"]
    if initial == "native":
        initial = "gaussian" if cfg["method"] in ("eqm", "eqme") else "uniform"
    rng = generator_for(device, cfg["seed"] + 9000)
    if initial == "replay":
        replay = state["replay"]
        if replay is None or not len(replay):
            raise ValueError("Replay initialization requires a CNN-CD checkpoint.")
        offsets = torch.randint(len(replay), (count,), device=device, generator=rng)
        x = replay[offsets.cpu()].to(device)
    else:
        x = noise_samples(count, IMAGE_SHAPE, device, rng, initial)
    values = defaultdict(list)
    nfes = defaultdict(list)
    timings = defaultdict(float)
    for batch in x.split(cfg["batch"]):
        sync(device)
        start = time.perf_counter()
        elapsed = 0.0
        for budget, generated, nfe in sample_at_steps(
                model, cfg, batch, budgets, rng, variant=variant, other=other):
            sync(device)
            elapsed += time.perf_counter() - start
            timings[budget] += elapsed
            values[budget].append(generated.cpu())
            nfes[budget].append(nfe.cpu())
            start = time.perf_counter()
    output = []
    for budget in sorted(values):
        generated = torch.cat(values[budget])
        if not torch.isfinite(generated).all():
            raise FloatingPointError(f"Nonfinite samples after {budget} steps.")
        encoded, labels = features(classifier, generated.to(device))
        counts = np.bincount(labels, minlength=10)
        output.append(dict(steps=budget, nfe=torch.cat(nfes[budget]).float().mean().item(),
                           fid=fid(real, encoded), initial=initial, variant=variant,
                           predictions=counts.tolist(),
                           seconds_per_1000=1000 * timings[budget] / count,
                           outside_range=(generated.abs() > 1).float().mean().item()))
        if grid is not None and budget == max(budgets):
            image_grid(generated, grid)
    return output


def evaluate_image(checkpoint, output, root, device, classifier, real, accuracy,
                   count=2000, ood_count=5000, download=False, reduced=False):
    output.mkdir(parents=True, exist_ok=True)
    model, state = load_checkpoint(checkpoint, device)
    cfg = state["config"]
    if cfg["dataset"] != "mnist":
        raise ValueError("Use the toy protocol for two-dimensional checkpoints.")
    is_eqm = cfg["method"] in ("eqm", "eqme")
    budgets = (1, 2) if reduced else (EQM_BUDGETS if is_eqm else CD_BUDGETS)
    modes = [("native", "plain", budgets)]
    if cfg["method"] == "cd":
        modes.append(("replay", "plain", (2 if reduced else 50,)))
    if is_eqm:
        modes.extend((initial, variant, budget) for initial, variant, budget in (
            ("uniform", "plain", budgets), ("native", "nesterov", (max(budgets),)),
            ("native", "adaptive", (max(budgets),)), ("native", "noisy", (max(budgets),)),
        ))
    records = []
    for initial, variant, mode_budgets in modes:
        records.extend(image_samples(model, state, classifier, real, device, count,
                                     mode_budgets, initial, variant,
                                     grid=output / f"{initial}_{variant}.png"))
    stability = []
    checkpoints = sorted(checkpoint.parent.glob("epoch_*.pt"))
    final_epoch = state["history"][-1]["epoch"]
    for epoch_path in checkpoints:
        epoch = int(epoch_path.stem.split("_")[1])
        if epoch > final_epoch:
            continue
        if epoch == final_epoch:
            point = records[len(budgets) - 1]
        else:
            early_model, early = load_checkpoint(epoch_path, device)
            point = image_samples(early_model, early, classifier, real, device, count,
                                  (max(budgets),))[0]
        stability.append(dict(epoch=epoch, fid=point["fid"]))
    ood = ood_scores(model, cfg, root, device, ood_count, download)
    save_json(dict(config=cfg, records=records, stability=stability, ood=ood,
                   final_epoch=final_epoch, count_generated=count, count_real=len(real),
                   ood_count=ood_count, reduced=reduced, classifier_accuracy=accuracy,
                   train_seconds_per_epoch=np.mean([row["seconds"] for row in state["history"]]).item(),
                   train_device=state["history"][-1]["device"], evaluation_device=device_name(device)),
              output / "metrics.json")


def heavy_fraction(x):
    return (x[:, 0] < 0).float().mean().item()


@torch.no_grad()
def true_mixture_check(seed, chains=512, steps=1200):
    """Compare local Langevin with a mixing cold chain using replica exchange."""
    rng = generator_for("cpu", seed + 400)
    start = noise_samples(chains, (2,), torch.device("cpu"), rng, "uniform", 1.5)
    local = start.clone()
    temperatures = torch.tensor([1.0, 2.5, 6.0, 15.0])
    replicas = start.repeat(len(temperatures), 1, 1)
    eta = 0.004
    std = eta**0.5
    inverse = temperatures.reciprocal()
    energies = mixture_energy(replicas.reshape(-1, 2)).reshape_as(replicas[..., 0])

    def mean(x):
        gradient = input_gradient(mixture_energy, x.reshape(-1, 2)).reshape_as(x)
        return x - eta * gradient * inverse[:, None, None] / 2

    for step in range(steps):
        local = langevin_step(mixture_energy, local, rng, eta / 2, std)
        forward = mean(replicas)
        proposal = forward + std * torch.randn(replicas.shape, generator=rng)
        proposed_energy = mixture_energy(proposal.reshape(-1, 2)).reshape_as(energies)
        reverse = mean(proposal)
        correction = ((proposal - forward).square().sum(-1)
                      - (replicas - reverse).square().sum(-1)) / (2 * eta)
        log_ratio = (energies - proposed_energy) * inverse[:, None] + correction
        accepts = torch.rand(log_ratio.shape, generator=rng).log() < log_ratio
        replicas = torch.where(accepts[..., None], proposal, replicas)
        energies = torch.where(accepts, proposed_energy, energies)
        # A symmetric reflection at the hottest level helps traverse the gap.
        # Its acceptance uses only the exact energy, with no injected mode weights.
        if step % 5 == 0:
            reflected = replicas[-1].clone()
            reflected[:, 0].neg_()
            reflected_energy = mixture_energy(reflected)
            ratio = (energies[-1] - reflected_energy) * inverse[-1]
            accept = torch.rand(ratio.shape, generator=rng).log() < ratio
            replicas[-1] = torch.where(accept[:, None], reflected, replicas[-1])
            energies[-1] = torch.where(accept, reflected_energy, energies[-1])
        for index in range(step % 2, len(temperatures) - 1, 2):
            left, right = index, index + 1
            ratio = (inverse[left] - inverse[right]) * (energies[left] - energies[right])
            swap = torch.rand(ratio.shape, generator=rng).log() < ratio
            replicas[[left, right]] = torch.where(
                swap[None, :, None], replicas[[right, left]], replicas[[left, right]])
            energies[[left, right]] = torch.where(
                swap[None, :], energies[[right, left]], energies[[left, right]])
    return local, replicas[0]


def toy_evaluation(checkpoints, output, device, chain_steps=1000, true_steps=1200):
    loaded = [load_checkpoint(path, device) for path in checkpoints]
    seed = loaded[0][1]["config"]["seed"]
    local, cold = true_mixture_check(seed, steps=true_steps)
    checks = dict(local_langevin=heavy_fraction(local), mixing_langevin=heavy_fraction(cold))
    axis = torch.linspace(-1.7, 1.7, 100, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    pos = torch.stack((x.flatten(), y.flatten()), dim=1)
    true = mixture_energy(pos).reshape_as(x).cpu()
    axis = axis.cpu()
    fig, panels = plt.subplots(2, 4, figsize=(12, 5.5), sharex=True, sharey=True)

    def panel(ax, contour, points, label):
        points = points.detach().cpu()
        ax.contour(axis, axis, contour, levels=12, linewidths=0.55, cmap="viridis")
        ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.28, color="tab:blue")
        ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), aspect="equal", title=label)

    panel(panels[0, 0], true, local, f"True energy, local ({checks['local_langevin']:.2f})")
    panel(panels[1, 0], true, cold, f"True energy, mixing ({checks['mixing_langevin']:.2f})")
    result = {}
    for column, (model, state) in enumerate(loaded, 1):
        cfg = state["config"]
        method = cfg["method"]
        eqm = method in ("eqm", "eqme")
        rng = generator_for(device, seed + 4500)
        start = noise_samples(2048, (2,), device, rng, "gaussian" if eqm else "uniform", 1.5)
        steps = min(200, chain_steps) if eqm else chain_steps
        _, samples, _ = next(sample_at_steps(model, cfg, start.clone(), (steps,), rng))
        with torch.no_grad():
            score = model(pos)
            if method == "eqm":
                score = score.norm(dim=1)
        contour = score.reshape_as(x).detach().cpu()
        result[method] = dict(heavy_fraction=heavy_fraction(samples), steps=steps)
        panel(panels[0, column], contour, samples, f"{method} ({heavy_fraction(samples):.2f})")
        if eqm:
            _, noisy, _ = next(sample_at_steps(model, cfg, start.clone(), (steps,), rng,
                                               variant="noisy"))
            result[method]["heavy_fraction_noisy"] = heavy_fraction(noisy)
            centers, _ = mixture_parameters(device)
            result[method]["center_norms"] = model.direction(centers).norm(dim=1).tolist()
            panel(panels[1, column], contour, noisy, f"+ noise ({heavy_fraction(noisy):.2f})")
        else:
            panels[1, column].axis("off")
    output.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output / "toy.png", dpi=180)
    plt.close(fig)
    save_json(dict(seed=seed, truth=0.8, checks=checks, models=result), output / "toy.json")
