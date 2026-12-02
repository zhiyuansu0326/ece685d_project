"""Run training or reproduce any stage of the ECE 685D project."""

import argparse
import sys
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit(
        "This project requires Python 3.10 or newer; "
        f"you are running Python {sys.version.split()[0]}. "
        "Follow the Python 3.12 setup in README.md."
    )

import torch

from ebm.protocol import HEADLINE, SEEDS, Protocol
from ebm.training import config, train


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=Path("data"))
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    common.add_argument("--download", action="store_true")
    common.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    commands = parser.add_subparsers(dest="command", required=True)
    individual = commands.add_parser("train", parents=[common], help="train one checkpoint")
    individual.add_argument("--method", choices=("rbm", "cd", "eqm", "eqme"), required=True)
    individual.add_argument("--dataset", choices=("toy", "mnist"), default="mnist")
    individual.add_argument("--out", type=Path, required=True)
    individual.add_argument("--seed", type=int, default=11)
    individual.add_argument("--epochs", type=int, default=40)
    individual.add_argument("--schedule", type=int, default=40)
    individual.add_argument("--cd-k", type=int, choices=(1, 5), default=1)
    individual.add_argument("--decay", choices=("linear", "truncated", "piecewise"),
                            default="truncated")
    individual.add_argument("--digit", type=int, choices=range(10))
    individual.add_argument("--batch", type=int)
    individual.add_argument("--lr", type=float)
    individual.add_argument("--eta", type=float)
    individual.add_argument("--alpha", type=float)
    individual.add_argument("--chain-steps", type=int)
    individual.add_argument("--no-clip", action="store_true")
    individual.add_argument("--no-spectral", action="store_true")

    suite = commands.add_parser("run", parents=[common], help="run a reproducible stage")
    suite.add_argument("stage", choices=("classifier", "toy", "headline", "sweep", "ablations",
                                         "all"))
    suite.add_argument("--out", type=Path, default=Path("runs/full"))
    suite.add_argument("--models", nargs="+", choices=HEADLINE, default=list(HEADLINE))
    suite.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    suite.add_argument("--digits", nargs=2, type=int, default=[3, 8], choices=range(10))
    suite.add_argument("--reduced", action="store_true", help="tiny runs for pipeline checks")

    check = commands.add_parser("check", parents=[common], help="verify exact-energy mixing")
    check.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))

    figures = commands.add_parser("figures", help="create report figures and tables")
    figures.add_argument("--runs", type=Path, default=Path("runs/full"))
    figures.add_argument("--out", type=Path, default=Path("figures"))
    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested)
    except RuntimeError as error:
        raise SystemExit(f"Invalid --device {requested!r}. Use auto, cpu, cuda, or cuda:N.") from error
    if device.type == "cpu":
        return device
    if device.type != "cuda":
        raise SystemExit("Use CPU or CUDA for reproducible per-device generators.")
    if not torch.cuda.is_available():
        if not torch.backends.cuda.is_built():
            raise SystemExit(
                f"CUDA was requested, but {sys.executable} uses a PyTorch build without CUDA "
                f"({torch.__version__}). Activate a CUDA-enabled environment (see README.md), "
                "or use --device cpu for a CPU run."
            )
        raise SystemExit(
            f"CUDA was requested, but PyTorch in {sys.executable} cannot access a GPU. "
            "Check nvidia-smi, the NVIDIA driver, and CUDA_VISIBLE_DEVICES on this node."
        )
    if device.index is not None:
        count = torch.cuda.device_count()
        if device.index >= count:
            raise SystemExit(f"{device} is outside the visible CUDA device range (0 to {count - 1}).")
    return device


def main():
    args = arguments()
    if args.command == "figures":
        from ebm.figures import render
        render(args.runs, args.out)
        return
    torch.set_num_threads(args.threads)
    if args.command == "check":
        from ebm.evaluate import heavy_fraction, true_mixture_check
        for seed in args.seeds:
            local, cold = true_mixture_check(seed)
            print(f"seed={seed}: local={heavy_fraction(local):.3f}, "
                  f"mixing reference={heavy_fraction(cold):.3f}; target=0.800")
        return
    device = resolve_device(args.device)
    if args.command == "train":
        overrides = {key: getattr(args, key) for key in ("batch", "lr", "eta", "alpha", "chain_steps")
                     if getattr(args, key) is not None}
        if args.no_clip:
            overrides["langevin_clip"] = None
        cfg = config(args.method, args.dataset, args.seed, schedule_epochs=args.schedule,
                     cd_k=args.cd_k, decay=args.decay, digit=args.digit,
                     spectral=not args.no_spectral, **overrides)
        train(cfg, args.out, args.data, device, args.epochs, args.download)
        return
    protocol = Protocol(args, device)
    if args.stage in ("classifier", "all"):
        protocol.ensure_classifier()
    if args.stage in ("toy", "all"):
        protocol.toy(args.seeds)
    if args.stage in ("sweep", "all"):
        protocol.sweep()
    if args.stage in ("headline", "all"):
        protocol.headline(args.models, args.seeds)
    if args.stage in ("ablations", "all"):
        if args.digits[0] == args.digits[1]:
            raise SystemExit("Choose two different labels for composition.")
        protocol.ablations(args.digits)


if __name__ == "__main__":
    main()
