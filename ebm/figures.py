"""Build the course report assets from machine-readable run records."""

import shutil
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .protocol import HEADLINE, read_json


LABELS = dict(rbm_cd1="RBM CD-1", rbm_cd5="RBM CD-5", cnn_cd="CNN-CD",
              eqm="EqM", eqme="EqM-E")
COLORS = dict(zip(HEADLINE, ("tab:gray", "tab:brown", "tab:blue", "tab:orange", "tab:green")))


def mean_sd(values, precision=2):
    if not values:
        return "--"
    mean = f"{np.mean(values):.{precision}f}"
    if len(values) == 1:
        return mean
    return f"${mean} \\pm {np.std(values, ddof=1):.{precision}f}$"


def tex_table(path, headers, rows):
    lines = [r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}", r"\toprule"]
    lines.extend([" & ".join(headers) + r" \\", r"\midrule"])
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_plot(fig, out, filename):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def select(record, initial, variant="plain"):
    return [row for row in record["records"]
            if row["initial"] == initial and row["variant"] == variant]


def native(method, record):
    return select(record, "gaussian" if method in ("eqm", "eqme") else "uniform")


def grid_figure(images, out, filename, columns=3):
    if not images:
        return
    nrows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(nrows, columns, figsize=(3 * columns, 3 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, path) in zip(axes.flat, images):
        ax.imshow(plt.imread(path), cmap="gray")
        ax.set_title(title, fontsize=10)
    save_plot(fig, out, filename)


def headline_assets(groups, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    fig_epochs, epoch_ax = plt.subplots(figsize=(5.6, 3.6))
    fig_roc, roc_axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    headline_rows, comparison_rows, grids = [], [], []
    for method, records in groups.items():
        label, color = LABELS[method], COLORS[method]
        is_eqm = method in ("eqm", "eqme")
        sample_results = [native(method, record) for _, record in records]
        endpoints = [results[-1] for results in sample_results]
        if is_eqm:
            for variant in ("nesterov", "adaptive", "noisy"):
                subset = [select(record, "gaussian", variant)[0] for _, record in records]
                comparison_rows.append([label, variant, mean_sd([r["nfe"] for r in subset], 1),
                                        mean_sd([r["fid"] for r in subset])])
                if variant != "noisy":
                    axes[0].scatter(np.mean([r["nfe"] for r in subset]),
                                    np.mean([r["fid"] for r in subset]), color=color,
                                    marker="^" if variant == "nesterov" else "s", zorder=4)
        if method == "cnn_cd":
            replay = [select(record, "replay")[0] for _, record in records]
            matched = [next(point for point in curve if point["steps"] == saved["steps"])
                       for curve, saved in zip(sample_results, replay)]
            comparison_rows.append([label, "uniform at same budget",
                                    mean_sd([r["nfe"] for r in matched], 1),
                                    mean_sd([r["fid"] for r in matched])])
            comparison_rows.append([label, f"replay + {replay[0]['steps']} steps",
                                    mean_sd([r["nfe"] for r in replay], 1),
                                    mean_sd([r["fid"] for r in replay])])
            for ax in axes:
                ax.scatter(np.mean([r["nfe"] for r in replay]), np.mean([r["fid"] for r in replay]),
                           color=color, marker="D", zorder=4)
        for ax, curves in zip(axes, (sample_results, [select(r, "uniform") for _, r in records])):
            matrix = np.array([[row["fid"] for row in curve] for curve in curves])
            budgets = [row["nfe"] for row in curves[0]]
            ax.plot(budgets, matrix.mean(0), "o-", color=color, label=label)
            if len(curves) > 1:
                deviation = matrix.std(0, ddof=1)
                ax.fill_between(budgets, matrix.mean(0) - deviation,
                                matrix.mean(0) + deviation, color=color, alpha=0.15)
        epoch_data = defaultdict(list)
        for _, record in records:
            for point in record["stability"]:
                epoch_data[point["epoch"]].append(point["fid"])
        epochs = sorted(epoch_data)
        epoch_ax.plot(epochs, [np.mean(epoch_data[e]) for e in epochs], "o-", color=color,
                      label=label)
        for ax, dataset in zip(roc_axes, ("fashion", "kmnist")):
            fpr = np.linspace(0, 1, 401)
            curves = [np.interp(fpr, record["ood"][dataset]["fpr"],
                                record["ood"][dataset]["tpr"]) for _, record in records]
            ax.plot(fpr, np.mean(curves, axis=0), label=label, color=color)
        headline_rows.append([
            label, str(len(records)), mean_sd([r["fid"] for r in endpoints]),
            mean_sd([r["ood"]["fashion"]["auroc"] for _, r in records], 3),
            mean_sd([r["ood"]["kmnist"]["auroc"] for _, r in records], 3),
            mean_sd([r["train_seconds_per_epoch"] for _, r in records], 1),
            mean_sd([r["seconds_per_1000"] for r in endpoints], 1),
        ])
        chosen = records[0][0].parent
        grids.append((label, chosen / "native_plain.png"))
        if method == "cnn_cd":
            grids.append((f"CNN-CD / replay + {replay[0]['steps']}", chosen / "replay_plain.png"))
    for ax, title in zip(axes, ("Native initialization", "Matched uniform initialization")):
        ax.set(xscale="log", xlabel="Mean network evaluations per image", title=title)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("MNIST-feature FID")
    axes[1].legend(fontsize=8)
    save_plot(fig, out, "fid_vs_nfe.png")
    epoch_ax.set(xlabel="Training epoch", ylabel="MNIST-feature FID")
    epoch_ax.legend(fontsize=8)
    save_plot(fig_epochs, out, "fid_over_epochs.png")
    for ax, title in zip(roc_axes, ("MNIST vs. FashionMNIST", "MNIST vs. KMNIST")):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.25)
        ax.set(xlabel="False-positive rate", title=title, xlim=(0, 1), ylim=(0, 1.02))
    roc_axes[0].set_ylabel("True-positive rate")
    roc_axes[1].legend(fontsize=8)
    save_plot(fig_roc, out, "ood_roc.png")
    grid_figure(grids, out, "samples.png")
    tex_table(out / "headline.tex", ["Model", "Seeds", "FID", "Fashion AUROC", "KMNIST AUROC",
                                    "s/epoch", "s/1k"], headline_rows)
    tex_table(out / "sampler_variants.tex", ["Model", "Sampler", "Mean NFE", "FID"],
              comparison_rows)


def cnn_cd_analysis(runs, out):
    """Write the CNN-CD result paragraphs and the sweep grid figure."""
    files = sorted((runs / "headline" / "cnn_cd").glob("seed_*/evaluation/metrics.json"))
    records = [read_json(path) for path in files]
    headline, stability = [], []
    if records and not records[0]["reduced"]:
        curves = [select(record, "uniform") for record in records]
        replay = [select(record, "replay")[0] for record in records]
        matched = [next(p for p in curve if p["steps"] == saved["steps"])
                   for curve, saved in zip(curves, replay)]
        final = [curve[-1] for curve in curves]
        seeds = ", ".join(str(record["config"]["seed"]) for record in records)
        headline.append(
            f"For CNN-CD (seeds {seeds}), {final[0]['steps']} Langevin steps from uniform "
            f"noise gave a final-epoch FID of {mean_sd([p['fid'] for p in final])}. "
            f"Starting from the replay buffer and running {replay[0]['steps']} steps gave "
            f"{mean_sd([p['fid'] for p in replay])}, while {matched[0]['steps']} steps from "
            f"noise gave {mean_sd([p['fid'] for p in matched])}. The replay start took "
            f"{np.mean([p['seconds_per_1000'] for p in replay]):.1f} seconds per 1,000 images "
            f"and the full noise chain {np.mean([p['seconds_per_1000'] for p in final]):.1f} "
            f"seconds on a {records[0]['evaluation_device']}."
        )
        budgets = "; ".join(
            f"{points[0]['steps']} steps, {np.mean([p['fid'] for p in points]):.1f}"
            for points in zip(*curves))
        headline.append(f"Mean FID from noise by chain length was: {budgets}.")
        least = [min(p["predictions"]) / sum(p["predictions"]) for p in final + replay]
        headline.append(
            "In every final sample set, each of the ten digits received at least "
            f"{100 * min(least):.1f}\\% of the classifier predictions. Mean OOD AUROC was "
            f"{np.mean([r['ood']['fashion']['auroc'] for r in records]):.4f} on FashionMNIST "
            f"and {np.mean([r['ood']['kmnist']['auroc'] for r in records]):.4f} on KMNIST."
        )
        by_epoch = defaultdict(list)
        for record in records:
            for point in record["stability"]:
                by_epoch[point["epoch"]].append(point["fid"])
        epochs = sorted(by_epoch)
        ranges = "; ".join(f"epoch {e}, {min(by_epoch[e]):.0f} to {max(by_epoch[e]):.0f}"
                           for e in epochs)
        rises = sum(later["fid"] > earlier["fid"] for record in records
                    for earlier, later in zip(record["stability"], record["stability"][1:]))
        stability.append(
            f"Across the three default CNN-CD seeds, the checkpoint FID ranges were: {ranges}. "
            f"FID rose between consecutive checkpoints {rises} times before the final drop, "
            f"and training took {mean_sd([r['train_seconds_per_epoch'] for r in records], 1)} "
            f"seconds per epoch on a {records[0]['train_device']}."
        )
    screen = runs / "sweep" / "results.json"
    rows = read_json(screen) if screen.exists() else []
    notes_path = runs / "sweep" / "inspection.json"
    notes = read_json(notes_path) if notes_path.exists() else {}
    scored = [row for row in rows if row["epoch10_fid"] is not None]
    if len(scored) == len(rows) > 2 and not read_json(runs / "protocol.json")["reduced"]:
        flagged = [row for row in rows if row["status"] != "finite"]
        order = sorted(scored, key=lambda row: row["epoch10_fid"])
        stability.append(
            f"The automatic checks flagged {len(flagged)} of the {len(rows)} sweep recipes "
            "after 10 epochs. Ordered by screening FID the recipes were: "
            + "; ".join(f"{row['name'].replace('_', ' ')}, {row['epoch10_fid']:.0f}"
                        for row in order) + "."
        )
        if notes:
            groups = defaultdict(list)
            for row in order:
                groups[notes[row["name"]]].append(row["name"].replace("_", " "))
            stability.append(
                "Reading the screening grids gave these descriptions: "
                + "; ".join(f"{text} ({', '.join(names)})" for text, names in groups.items())
                + "."
            )
        continued = [row for row in rows if row.get("epoch40_fid") is not None]
        if len(continued) == 2:
            first, second = sorted(continued, key=lambda row: row["epoch10_fid"])
            verb = "kept" if first["epoch40_fid"] < second["epoch40_fid"] else "lost"
            stability.append(
                f"After continuation to 40 epochs, {first['name'].replace('_', ' ')} went from "
                f"{first['epoch10_fid']:.0f} to {first['epoch40_fid']:.0f} and "
                f"{second['name'].replace('_', ' ')} from {second['epoch10_fid']:.0f} to "
                f"{second['epoch40_fid']:.0f}, so the recipe ranked first at epoch 10 {verb} "
                "its lead."
            )
    for filename, paragraphs in (("cnn_cd_headline.tex", headline),
                                 ("cnn_cd_stability.tex", stability)):
        if paragraphs:
            (out / filename).write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
        else:
            (out / filename).unlink(missing_ok=True)
    grids = [(f"{row['name'].replace('_', ' ')} / epoch 10", screen.parent / row["name"] / "screen.png")
             for row in rows]
    grids += [(f"{row['name'].replace('_', ' ')} / epoch 40", screen.parent / row["name"] / "long.png")
              for row in rows if row.get("epoch40_fid") is not None]
    grids = [(title, path) for title, path in grids if path.exists()]
    if grids:
        columns = 5
        nrows = (len(grids) + columns - 1) // columns
        fig, axes = plt.subplots(nrows, columns, figsize=(2.6 * columns, 2.8 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (title, path) in zip(axes.flat, grids):
            ax.imshow(plt.imread(path), cmap="gray")
            ax.set_title(title, fontsize=9)
        save_plot(fig, out, "sweep_grids.png")


def render(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    if not (runs / "protocol.json").exists():
        raise FileNotFoundError(f"No experiment records in {runs}.")
    if read_json(runs / "protocol.json")["reduced"]:
        (out / "reduced.tex").write_text(
            r"\textbf{Pipeline check on reduced data and budgets.}" + "\n", encoding="utf-8")
    elif (out / "reduced.tex").exists():
        raise ValueError("Choose a fresh output directory for full report assets.")
    classifier = runs / "classifier.json"
    if classifier.exists() and not read_json(runs / "protocol.json")["reduced"]:
        accuracy = 100 * read_json(classifier)["test_accuracy"]
        (out / "classifier.tex").write_text(
            f"The classifier achieved {accuracy:.2f}\\% test accuracy.\n", encoding="utf-8")
    cnn_cd_analysis(runs, out)
    toy_runs = sorted((runs / "toy").glob("seed_*/toy.json"))
    if toy_runs:
        records = [read_json(p) for p in toy_runs]
        shutil.copyfile(toy_runs[0].with_name("toy.png"), out / "toy.png")
        rows = []
        for key in ("local_langevin", "mixing_langevin"):
            rows.append([key.replace("_", " "), mean_sd([r["checks"][key] for r in records], 3),
                         "--", "--", "--"])
        for method in ("cd", "eqm", "eqme"):
            values = [r["models"][method] for r in records]
            rows.append([LABELS.get(method, "MLP-CD"),
                         mean_sd([r["heavy_fraction"] for r in values], 3),
                         mean_sd([r["heavy_fraction_noisy"] for r in values
                                  if "heavy_fraction_noisy" in r], 3),
                         mean_sd([r["center_norms"][0] for r in values if "center_norms" in r], 3),
                         mean_sd([r["center_norms"][1] for r in values if "center_norms" in r], 3)])
        tex_table(out / "toy.tex", ["Method", "Heavy mode", "+ Noise", "Heavy center norm",
                                   "Light center norm"], rows)
    groups = {}
    for method in HEADLINE:
        files = sorted((runs / "headline" / method).glob("seed_*/evaluation/metrics.json"))
        if files:
            groups[method] = [(path, read_json(path)) for path in files]
    if groups:
        headline_assets(groups, out)
    screen = runs / "sweep" / "results.json"
    if screen.exists():
        rows = []
        for row in read_json(screen):
            rows.append([row["name"].replace("_", " "), mean_sd([row["epoch10_fid"]]
                         if row["epoch10_fid"] is not None else []), row["status"],
                         mean_sd([row["epoch40_fid"]] if row["epoch40_fid"] is not None else []),
                         row.get("epoch40_status", "--")])
        tex_table(out / "sweep.tex", ["Configuration", "FID @ 10", "Status @ 10",
                                     "FID @ 40", "Status @ 40"], rows)
    decays = runs / "ablations" / "decay.json"
    if decays.exists():
        rows = [[LABELS[r["method"]], r["decay"], f"{r['fid']:.2f}"]
                for r in read_json(decays)]
        tex_table(out / "decay.tex", ["Model", "Decay", "FID"], rows)
    composition = runs / "ablations" / "compose" / "metrics.json"
    if composition.exists():
        grid_figure([(key.replace("digit_", "Digit "), composition.with_name(key + ".png"))
                     for key in read_json(composition)["results"]], out, "composition.png")
    print(f"Report assets saved in {out}")
