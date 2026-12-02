"""Shared training entry point and resumable epoch checkpoints."""

import json
import os
import time
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from .data import IMAGE_SHAPE, TOY_SHAPE, generator_for, preprocess, training_loader
from .models import eqm_loss, make_model
from .sampling import Replay, langevin_step


def config(method, dataset, seed=11, **overrides):
    toy = dataset == "toy"
    values = dict(method=method, dataset=dataset, seed=seed, batch=128 if toy else 64,
                  lr=1e-3 if toy else 1e-4, schedule_epochs=40, cd_k=1, chain_steps=60,
                  buffer_size=10_000, eta=0.004 if toy else 10.0,
                  langevin_clip=None if toy else 0.01,
                  langevin_noise=0.004**0.5 if toy else 0.005,
                  bound=None if toy else 1.0, spectral=True, alpha=0.1,
                  decay="truncated", digit=None, toy_count=20_000, max_batches=None,
                  holdout_validation=False)
    values.update(overrides)
    if values["cd_k"] not in (1, 5) or values["chain_steps"] < 1:
        raise ValueError("CD-k is 1 or 5, and the Langevin chain needs at least one step.")
    if values["digit"] is not None and not (dataset == "mnist" and method in ("eqm", "eqme")):
        raise ValueError("Digit conditioning is available for MNIST EqM models.")
    return values


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_name(device):
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type


def save_checkpoint(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_json(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    model = make_model(cfg["method"], cfg["dataset"], cfg["spectral"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state


def cd_loss(model, x, cfg, rng, replay):
    if cfg["method"] == "rbm":
        negative = x
        for _ in range(cfg["cd_k"]):
            negative = model.gibbs(negative, rng)
    else:
        indices, negative = replay.draw(len(x), rng)
        # A fixed energy is used throughout one sampling chain. The forward
        # pass for the parameter update refreshes the spectral-normalization state.
        model.eval()
        for _ in range(cfg["chain_steps"]):
            negative = langevin_step(model, negative, rng, cfg["eta"], cfg["langevin_noise"],
                                     cfg["langevin_clip"], cfg["bound"])
        model.train()
        replay.values[indices] = negative
    positive_energy, negative_energy = model(torch.cat((x, negative.detach()))).chunk(2)
    loss = positive_energy.mean() - negative_energy.mean()
    if replay is not None:
        loss += cfg["alpha"] * (positive_energy.square().mean() + negative_energy.square().mean())
    return loss


def train(cfg, output, root, device, epochs, download=False, resume=True):
    if not 1 <= epochs <= cfg["schedule_epochs"]:
        raise ValueError("Epoch target must be within the cosine schedule.")
    path = output / "latest.pt"
    if path.exists() and not resume:
        raise FileExistsError(f"{path} exists. Choose a new output directory for a fresh run.")
    old = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    if old is not None and old["config"] != cfg:
        raise ValueError(f"Configuration differs from {path}; choose another run directory.")
    torch.manual_seed(cfg["seed"])
    rng = generator_for(device, cfg["seed"] + 3000)
    loader = training_loader(cfg, root, download=download)
    model = make_model(cfg["method"], cfg["dataset"], cfg["spectral"]).to(device).train()
    is_cd = cfg["method"] in ("cd", "rbm")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                 betas=(0.0 if is_cd else 0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["schedule_epochs"]
    )
    shape = TOY_SHAPE if cfg["dataset"] == "toy" else IMAGE_SHAPE
    replay = (Replay(cfg["buffer_size"], shape, device, rng, cfg["bound"] or 1.5)
              if cfg["method"] == "cd" else None)
    history = []
    if old is not None:
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"])
        loader.generator.set_state(old["loader_rng"])
        rng.set_state(old["rng"])
        if replay is not None:
            replay.values.copy_(old["replay"])
        history = old["history"]
    for epoch in range(len(history) + 1, epochs + 1):
        sync(device)
        start = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        count = 0
        for batch_index, (raw,) in enumerate(loader):
            if cfg["max_batches"] is not None and batch_index >= cfg["max_batches"]:
                break
            x = raw.to(device) if cfg["dataset"] == "toy" else preprocess(raw, device, rng)
            optimizer.zero_grad(set_to_none=True)
            if is_cd:
                loss = cd_loss(model, x, cfg, rng, replay)
            else:
                scale = 1 if cfg["dataset"] == "toy" else 4
                loss = eqm_loss(model, x, cfg["decay"], scale, rng)
            loss.backward()
            if is_cd:
                clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.detach() * len(x)
            count += len(x)
        sync(device)
        duration = time.perf_counter() - start
        mean_loss = (loss_sum / count).item()
        if not torch.isfinite(torch.tensor(mean_loss)):
            raise FloatingPointError(f"Nonfinite training loss in epoch {epoch}.")
        history.append(dict(epoch=epoch, seconds=duration, loss=mean_loss,
                            device=device_name(device)))
        scheduler.step()
        state = dict(config=cfg, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), history=history, rng=rng.get_state(),
                     loader_rng=loader.generator.get_state(),
                     replay=None if replay is None else replay.values)
        if epoch % 10 == 0 or epoch == epochs:
            save_checkpoint(state, output / f"epoch_{epoch:03d}.pt")
        save_checkpoint(state, path)
        save_json(history, output / "training.json")
        print(f"{output.name} epoch {epoch:02d} loss={mean_loss:.5g} time={duration:.2f}s",
              flush=True)
    return path
