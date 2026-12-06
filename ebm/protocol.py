"""Reproducible experiment stages for the course comparison."""

import json
import torch

from .data import fixed_test_images
from .evaluate import evaluate_image, image_samples, toy_evaluation
from .metrics import load_classifier, reference_features, train_classifier
from .training import config, load_checkpoint, save_json, train


HEADLINE = {
    "rbm_cd1": ("rbm", {"cd_k": 1}),
    "rbm_cd5": ("rbm", {"cd_k": 5}),
    "cnn_cd": ("cd", {}),
    "eqm": ("eqm", {}),
    "eqme": ("eqme", {}),
}
SEEDS = (11, 22, 33)
SWEEP = {
    "default": {},
    "eta_1": {"eta": 1.0},
    "eta_30": {"eta": 30.0},
    "no_clip": {"langevin_clip": None},
    "no_spectral": {"spectral": False},
    "alpha_1": {"alpha": 1.0},
    "high_lr": {"lr": 3e-4},
    "unconstrained": {"eta": 30.0, "langevin_clip": None, "spectral": False, "alpha": 0.0},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Protocol:
    def __init__(self, args, device):
        self.root = args.data
        self.out = args.out
        self.download = args.download
        self.device = device
        self.reduced = args.reduced
        self.count = 32 if self.reduced else 2000
        self.real_count = 128 if self.reduced else 5000
        self.ood_count = 64 if self.reduced else 5000
        self.anchor = self.out / "classifier.pt"
        mode = self.out / "protocol.json"
        expected = {"reduced": self.reduced}
        if mode.exists() and read_json(mode) != expected:
            raise ValueError("Use separate output directories for reduced and full protocols.")
        if not mode.exists():
            save_json(expected, mode)

    def train(self, name, method, dataset, seed, epochs=None, **overrides):
        epochs = (40 if dataset == "mnist" else 60) if epochs is None else epochs
        overrides = {"schedule_epochs": 40 if dataset == "mnist" else 60, **overrides}
        if self.reduced:
            epochs = 1
            overrides.update(schedule_epochs=1, batch=8, max_batches=2,
                             chain_steps=2, buffer_size=64, toy_count=64)
        cfg = config(method, dataset, seed, **overrides)
        return train(cfg, self.out / name, self.root, self.device, epochs, self.download)

    def ensure_classifier(self):
        if not self.anchor.exists():
            train_classifier(self.root, self.anchor, self.device, epochs=1 if self.reduced else 12,
                             download=self.download, max_batches=2 if self.reduced else None)
        return load_classifier(self.anchor, self.device, require_target=not self.reduced)

    def reference(self, split="test"):
        classifier, accuracy = self.ensure_classifier()
        real = reference_features(classifier, self.root, self.device, self.real_count,
                                  split, self.download)
        return classifier, real, accuracy

    def toy(self, seeds):
        for seed in seeds:
            paths = [
                self.train(f"toy/seed_{seed}/{name}", name, "toy", seed)
                for name in ("cd", "eqm", "eqme")
            ]
            toy_evaluation(paths, self.out / "toy" / f"seed_{seed}", self.device,
                           chain_steps=4 if self.reduced else 1000,
                           true_steps=12 if self.reduced else 1200)

    def headline(self, names, seeds):
        classifier, real, accuracy = self.reference()
        # Fetch the OOD datasets before reserving GPU time for training.
        if self.download:
            for dataset in ("fashion", "kmnist"):
                fixed_test_images(dataset, self.root, 1, self.device, 100, True)
        for name in names:
            method, overrides = HEADLINE[name]
            for seed in seeds:
                run = f"headline/{name}/seed_{seed}"
                checkpoint = self.train(run, method, "mnist", seed, **overrides)
                output = self.out / run / "evaluation"
                if not (output / "metrics.json").exists():
                    evaluate_image(checkpoint, output, self.root, self.device,
                                   classifier, real, accuracy, self.count, self.ood_count,
                                   self.download, self.reduced)

    def sweep(self):
        classifier, real, _ = self.reference("validation")
        directory = self.out / "sweep"
        seed = 41
        steps = 2 if self.reduced else 200
        count = self.count if self.reduced else 500
        results = []
        for name, changes in SWEEP.items():
            output = directory / name
            row = dict(name=name, overrides=changes, epoch10_fid=None, epoch40_fid=None)
            try:
                checkpoint = self.train(f"sweep/{name}", "cd", "mnist", seed, epochs=10,
                                        holdout_validation=True, **changes)
                epoch10 = checkpoint.parent / ("epoch_001.pt" if self.reduced else "epoch_010.pt")
                model, state = load_checkpoint(epoch10, self.device)
                point = image_samples(model, state, classifier, real, self.device, count,
                                      (steps,), grid=output / "screen.png")[0]
                represented = sum(number >= 0.01 * count for number in point["predictions"])
                row.update(epoch10_fid=point["fid"], represented_digits=represented,
                           status="collapsed" if represented <= 2 else "finite")
            except FloatingPointError as error:
                row.update(status="failed", error=str(error))
            results.append(row)
            save_json(results, directory / "results.json")
        finite = [row for row in results if row["epoch10_fid"] is not None]
        selected = sorted(finite, key=lambda row: (row["status"] != "finite", row["epoch10_fid"]))[:2]
        for row in selected:
            name = row["name"]
            row["selected"] = True
            try:
                checkpoint = self.train(f"sweep/{name}", "cd", "mnist", seed, epochs=40,
                                        holdout_validation=True, **row["overrides"])
                model, state = load_checkpoint(checkpoint, self.device)
                point = image_samples(model, state, classifier, real, self.device, count,
                                      (steps,), grid=directory / name / "long.png")[0]
                row["epoch40_fid"] = point["fid"]
                represented = sum(number >= 0.01 * count for number in point["predictions"])
                row["epoch40_represented_digits"] = represented
                row["epoch40_status"] = "collapsed" if represented <= 2 else "finite"
            except FloatingPointError as error:
                row.update(epoch40_status="failed", epoch40_error=str(error))
            save_json(results, directory / "results.json")

    def ablations(self, digits):
        classifier, real, _ = self.reference()
        steps = 2 if self.reduced else 200
        directory = self.out / "ablations"
        seed = SEEDS[0]
        points = []
        for method in ("eqm", "eqme"):
            for decay in ("linear", "truncated", "piecewise"):
                if decay == "truncated":
                    run = f"headline/{method}/seed_{seed}"
                else:
                    run = f"ablations/decay/{method}_{decay}"
                checkpoint = self.train(run, method, "mnist", seed, decay=decay)
                model, state = load_checkpoint(checkpoint, self.device)
                numerical = image_samples(model, state, classifier, real, self.device,
                                          self.count, (steps,),
                                          grid=directory / "decay" / f"{method}_{decay}.png")[0]
                points.append(dict(method=method, decay=decay, **numerical))
                save_json(points, directory / "decay.json")
        models = []
        for digit in digits:
            checkpoint = self.train(f"ablations/compose/digit_{digit}", "eqm", "mnist", seed,
                                    digit=digit)
            models.append(load_checkpoint(checkpoint, self.device))
        (first, state), (second, second_state) = models
        composition = {}
        for label, model, saved, other in (
            (f"digit_{digits[0]}", first, state, None),
            (f"digit_{digits[1]}", second, second_state, None),
            ("sum", first, state, second),
        ):
            composition[label] = image_samples(
                model, saved, classifier, real, self.device, self.count, (steps,), other=other,
                grid=directory / "compose" / f"{label}.png"
            )[0]
        save_json(dict(digits=list(digits), results=composition),
                  directory / "compose" / "metrics.json")
