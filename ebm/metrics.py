"""Train the MNIST feature network and compute FID and OOD discrimination."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import fixed_test_images, generator_for, images, mnist_partition, preprocess
from .training import save_checkpoint, save_json


class DigitFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(4096, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.encoder(x))


def classifier_partition(root, download=False):
    x, y = images("mnist", root, train=True, download=download)
    train, validation = mnist_partition(len(x))
    return (x, y), train, validation


def train_classifier(root, path, device, epochs=12, download=False, seed=11,
                     max_batches=None):
    torch.manual_seed(seed)
    (x, y), train_indices, val_indices = classifier_partition(root, download)
    loader = DataLoader(TensorDataset(x[train_indices], y[train_indices]), batch_size=128,
                        shuffle=True, generator=generator_for("cpu", seed + 1))
    tests = images("mnist", root, train=False, download=download)
    model = DigitFeatures().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = generator_for(device, seed + 2)

    @torch.no_grad()
    def accuracy(raw, labels):
        model.eval()
        correct = 0
        for xb, yb in zip(raw.split(256), labels.split(256)):
            correct += (model(preprocess(xb, device)).argmax(1) == yb.to(device)).sum().item()
        return correct / len(labels)

    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_index, (raw, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            data = preprocess(raw, device, rng)
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(data), labels.to(device)).backward()
            optimizer.step()
        validation = accuracy(x[val_indices], y[val_indices])
        print(f"classifier epoch {epoch:02d} validation accuracy={validation:.4%}", flush=True)
        if validation > best:
            best = validation
            save_checkpoint(dict(model=model.state_dict(), val_accuracy=validation,
                                 epoch=epoch, seed=seed), path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    state["test_accuracy"] = accuracy(*tests)
    save_checkpoint(state, path)
    save_json({key: value for key, value in state.items() if key != "model"},
              path.with_suffix(".json"))
    print(f"classifier test accuracy={state['test_accuracy']:.4%}", flush=True)


def load_classifier(path, device, require_target=True):
    classifier = DigitFeatures().to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if require_target and state["test_accuracy"] < 0.99:
        raise ValueError(f"The MNIST feature network achieved {state['test_accuracy']:.2%}; "
                         "train a classifier reaching 99% for the report.")
    classifier.load_state_dict(state["model"])
    return classifier.eval(), state["test_accuracy"]


@torch.no_grad()
def features(classifier, x, batch=128):
    encoded = torch.cat([classifier.encoder(chunk.clamp(-1, 1)).cpu()
                         for chunk in x.split(batch)])
    predictions = torch.cat([classifier.head(chunk.to(x.device)).argmax(1).cpu()
                             for chunk in encoded.split(batch)])
    return encoded.numpy(), predictions.numpy()


def fid(real, generated):
    """Fréchet distance via the symmetric PSD covariance product."""
    a = np.atleast_2d(np.cov(real, rowvar=False)).astype(np.float64)
    b = np.atleast_2d(np.cov(generated, rowvar=False)).astype(np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(a)
    root = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))) @ eigenvectors.T
    cross = root @ b @ root
    cross = (cross + cross.T) / 2
    trace_root = np.sqrt(np.maximum(np.linalg.eigvalsh(cross), 0)).sum()
    delta = real.mean(0).astype(np.float64) - generated.mean(0).astype(np.float64)
    return max(0.0, float(delta @ delta + np.trace(a) + np.trace(b) - 2 * trace_root))


def reference_features(classifier, root, device, count, split, download):
    if split == "validation":
        (raw, _), _, val = classifier_partition(root, download)
        if not 2 <= count <= len(val):
            raise ValueError("Validation FID uses at most 5000 held-out classifier images.")
        x = preprocess(raw[val[:count]], device, generator_for(device, 661))
    else:
        x = fixed_test_images("mnist", root, count, device, 661, download)
    return features(classifier, x)[0]


@torch.no_grad()
def ood_scores(model, cfg, root, device, count, download=False):
    def scores(dataset, seed):
        images = fixed_test_images(dataset, root, count, device, seed, download)
        result = []
        for batch in images.split(cfg["batch"]):
            score = model(batch)
            if cfg["method"] == "eqm":
                score = score.flatten(1).norm(dim=1)
            result.append(score.cpu())
        return torch.cat(result).numpy()

    inside = scores("mnist", 661)
    labels = np.repeat([0, 1], count)
    output = {}
    for index, name in enumerate(("fashion", "kmnist")):
        value = np.concatenate([inside, scores(name, 662 + index)])
        fpr, tpr = binary_roc(labels, value)
        auc = ((tpr[:-1] + tpr[1:]) * np.diff(fpr) / 2).sum()
        output[name] = dict(auroc=float(auc),
                            fpr=fpr.tolist(), tpr=tpr.tolist())
    return output


def binary_roc(labels, values):
    if not np.isfinite(values).all():
        raise FloatingPointError("OOD scores contain nonfinite values.")
    order = np.argsort(-values, kind="stable")
    sorted_values = values[order]
    sorted_labels = labels[order]
    # Keep only the ends of tied groups so tied pairs receive half credit.
    endpoints = np.r_[np.flatnonzero(np.diff(sorted_values)), len(values) - 1]
    true = np.cumsum(sorted_labels)[endpoints]
    false = endpoints + 1 - true
    return np.r_[0, false / (len(labels) - true[-1])], np.r_[0, true / true[-1]]
