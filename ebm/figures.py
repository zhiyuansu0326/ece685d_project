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
    columns = min(columns, len(images))
    nrows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(nrows, columns, figsize=(3 * columns, 3 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, path) in zip(axes.flat, images):
        ax.imshow(plt.imread(path), cmap="gray")
        ax.set_title(title, fontsize=10)
    save_plot(fig, out, filename)


def write_paragraphs(path, paragraphs):
    if paragraphs:
        path.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def eqm_headline_analysis(groups, out):
    by_method = {
        method: {record["config"]["seed"]: record for _, record in groups.get(method, ())}
        for method in ("eqm", "eqme")
    }
    implicit, explicit = by_method.values()
    seeds = sorted(implicit.keys() & explicit.keys())
    paired = [[records[seed] for seed in seeds] for records in by_method.values()]
    paragraphs = []
    if seeds:
        native_curves = [[native(method, record) for record in records]
                         for method, records in zip(by_method, paired)]
        endpoints = [[curve[-1] for curve in curves] for curves in native_curves]
        max_nfe = endpoints[0][0]["nfe"]
        fids = [np.mean([point["fid"] for point in points]) for points in endpoints]
        aurocs = [[np.mean([r["ood"][dataset]["auroc"] for r in records])
                   for records in paired] for dataset in ("fashion", "kmnist")]
        seed_description = (f"For seed {seeds[0]}" if len(seeds) == 1 else
                            f"Across paired seeds ({', '.join(map(str, seeds))})")
        statistic = "FIDs" if len(seeds) == 1 else "mean FIDs"
        paragraphs.append(
            f"{seed_description}, {statistic} at {max_nfe:g} network evaluations "
            f"per image from Gaussian noise were {fids[0]:.2f} for EqM and {fids[1]:.2f} "
            "for EqM-E. Their mean OOD AUROCs were "
            f"{aurocs[0][0]:.4f} and {aurocs[0][1]:.4f} for FashionMNIST and "
            f"{aurocs[1][0]:.4f} and {aurocs[1][1]:.4f} for KMNIST, respectively."
        )
        if not paired[0][0]["reduced"]:
            for method, curves in zip(by_method, native_curves):
                best = min(zip(*curves), key=lambda rows: np.mean([r["fid"] for r in rows]))
                budget = best[0]["nfe"]
                mean_fid = np.mean([row["fid"] for row in best])
                seconds = np.mean([row["seconds_per_1000"] for row in best])
                paragraphs.append(
                    f"With Gaussian initialization and plain descent, {LABELS[method]} reached "
                    f"its lowest measured mean FID of {mean_fid:.2f} at {budget:g} "
                    f"evaluations per image, using {seconds:.2f} seconds per 1,000 images."
                )
                if method == "eqme" and budget < max_nfe:
                    counts = np.sum([r["predictions"] for r in endpoints[1]], axis=0)
                    digit = int(np.argmax(counts))
                    early_share = sum(row["predictions"][digit] for row in best) / sum(
                        sum(row["predictions"]) for row in best
                    )
                    end_share = counts[digit] / counts.sum()
                    paragraphs.append(
                        f"At {max_nfe:g} evaluations, the classifier most frequently predicted "
                        f"digit {digit} for EqM-E. Its share rose from {100 * early_share:.1f}\\% "
                        f"at {budget:g} evaluations to {100 * end_share:.1f}\\%."
                    )
        starts = [[[row["fid"] for record in records for row in select(record, initial)
                    if row["nfe"] == 50] for records in paired]
                  for initial in ("gaussian", "uniform")]
        if all(len(values) == len(seeds) for start in starts for values in start):
            gaussian, uniform = [[np.mean(values) for values in start] for start in starts]
            paragraphs.append(
                f"At 50 evaluations, the pair obtained mean FIDs of {gaussian[0]:.2f} and "
                f"{gaussian[1]:.2f} with Gaussian starts and {uniform[0]:.2f} and "
                f"{uniform[1]:.2f} with matched uniform starts."
            )
        for device_key, source, seconds_key, activity in (
            ("train_device", paired, "train_seconds_per_epoch", "per training epoch"),
            ("evaluation_device", endpoints, "seconds_per_1000", "per 1,000 samples"),
        ):
            devices = {record[device_key] for records in paired for record in records}
            if len(devices) == 1:
                implicit_time, explicit_time = [np.mean([r[seconds_key] for r in records])
                                                for records in source]
                paragraphs.append(
                    f"Mean elapsed times {activity} were {implicit_time:.2f} seconds for "
                    f"EqM and {explicit_time:.2f} seconds for EqM-E on the shared device type."
                )
    write_paragraphs(out / "eqm_headline.tex", paragraphs)

    stability, variants = [], []
    sampler_grids = []
    for method, by_seed in by_method.items():
        if not by_seed:
            continue
        records = list(by_seed.values())
        checkpoints = defaultdict(list)
        for record in records:
            for point in record["stability"]:
                checkpoints[point["epoch"]].append(point["fid"])
        means = {epoch: np.mean(values) for epoch, values in checkpoints.items()
                 if len(values) == len(records)}
        if len(means) > 1:
            first, last = min(means), max(means)
            best = min(means, key=means.get)
            stability.append(
                f"For {LABELS[method]}, mean FID across {len(records)} seed runs was "
                f"{means[first]:.2f} at epoch {first} and {means[last]:.2f} at epoch {last}. "
                f"Its lowest checkpoint mean was {means[best]:.2f} at epoch {best}."
            )

        plain = [native(method, record)[-1] for record in records]
        results = {variant: [select(record, "gaussian", variant)[0] for record in records]
                   for variant in ("nesterov", "adaptive", "noisy")}
        changes = {variant: np.mean([row["fid"] - baseline["fid"]
                                     for row, baseline in zip(rows, plain)])
                   for variant, rows in results.items()}
        adaptive_nfe = np.mean([row["nfe"] for row in results["adaptive"]])
        plain_nfe = np.mean([row["nfe"] for row in plain])
        grid_seed = seeds[0] if seeds else min(by_seed)
        grid_dir = next(path.parent for path, record in groups[method]
                        if record["config"]["seed"] == grid_seed)
        for variant in ("plain", "nesterov", "adaptive", "noisy"):
            path = grid_dir / f"native_{variant}.png"
            if path.exists():
                sampler_grids.append((f"{LABELS[method]} / {variant}", path))
        variants.append(
            f"For {LABELS[method]}, adaptive stopping used {adaptive_nfe:.1f} network "
            f"evaluations per image on average versus {plain_nfe:.0f} for plain descent. "
            "Relative to plain descent at the same step cap, mean FID changes were "
            f"${changes['nesterov']:+.2f}$ with Nesterov, ${changes['adaptive']:+.2f}$ "
            f"with adaptive stopping, and ${changes['noisy']:+.2f}$ with sampling noise."
        )
        if len({record["evaluation_device"] for record in records}) == 1:
            plain_time = np.mean([row["seconds_per_1000"] for row in plain])
            adaptive_time = np.mean([row["seconds_per_1000"] for row in results["adaptive"]])
            variants.append(
                f"The mean elapsed times were {plain_time:.2f} seconds per 1,000 samples for "
                f"plain {LABELS[method]} descent and {adaptive_time:.2f} seconds for "
                "adaptive stopping."
            )
    write_paragraphs(out / "eqm_stability.tex", stability)
    write_paragraphs(out / "eqm_variants.tex", variants)
    grid_figure(sampler_grids, out, "eqm_sampler_samples.png", columns=4)


def eqm_ablation_assets(runs, out):
    decays = runs / "ablations" / "decay.json"
    paragraphs = []
    if decays.exists():
        records = read_json(decays)
        rows = [[LABELS[row["method"]], row["decay"], f"{row['fid']:.2f}"] for row in records]
        tex_table(out / "decay.tex", ["Model", "Decay", "FID"], rows)
        for method in ("eqm", "eqme"):
            choices = [row for row in records if row["method"] == method]
            if {row["decay"] for row in choices} == {"linear", "truncated", "piecewise"}:
                best = min(choices, key=lambda row: row["fid"])
                spread = max(row["fid"] for row in choices) - best["fid"]
                paragraphs.append(
                    f"For {LABELS[method]}, {best['decay']} decay gave the lowest FID "
                    f"({best['fid']:.2f}) in the single-seed comparison at {best['nfe']:g} "
                    f"network evaluations. The three FIDs spanned {spread:.2f} points."
                )
    composition = runs / "ablations" / "compose" / "metrics.json"
    if composition.exists():
        record = read_json(composition)
        first, second = record["digits"]
        rows, images = [], []
        for key, result in record["results"].items():
            name = "Field sum" if key == "sum" else key.replace("digit_", "Digit ")
            images.append((name, composition.with_name(key + ".png")))
            counts = result["predictions"]
            count = sum(counts)
            other = count - counts[first] - counts[second]
            percentages = [f"{100 * value / count:.1f}\\%"
                           for value in (counts[first], counts[second], other)]
            rows.append([name, str(count), f"{result['nfe']:g}", *percentages])
        grid_figure(images, out, "composition.png")
        tex_table(out / "composition.tex", ["Field", "Images", "Mean NFE", f"Digit {first}",
                                            f"Digit {second}", "Other digits"], rows)
        counts = record["results"]["sum"]["predictions"]
        most_common = int(np.argmax(counts))
        target_share = (counts[first] + counts[second]) / sum(counts)
        paragraphs.append(
            f"The classifier assigned {100 * target_share:.2f}\\% of samples from the sum "
            f"to either digit {first} or digit {second}. Digit {most_common} was its most "
            "frequent prediction on samples "
            f"from the summed field ({100 * counts[most_common] / sum(counts):.1f}\\%). "
            "The classifier assigns a single digit to each image, so the grid provides a "
            "visual check for overlapping strokes and ambiguous outputs."
        )
    write_paragraphs(out / "eqm_ablations.tex", paragraphs)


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
            comparison_rows.append([label, "plain", mean_sd([r["nfe"] for r in endpoints], 1),
                                    mean_sd([r["fid"] for r in endpoints])])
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
            mean_sd([r["ood"]["fashion"]["auroc"] for _, r in records], 4),
            mean_sd([r["ood"]["kmnist"]["auroc"] for _, r in records], 4),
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
    if comparison_rows:
        tex_table(out / "sampler_variants.tex", ["Model", "Sampler", "Mean NFE", "FID"],
                  comparison_rows)
    else:
        (out / "sampler_variants.tex").unlink(missing_ok=True)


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
    write_paragraphs(out / "cnn_cd_headline.tex", headline)
    write_paragraphs(out / "cnn_cd_stability.tex", stability)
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
    eqm_headline_analysis(groups, out)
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
    eqm_ablation_assets(runs, out)
    print(f"Report assets saved in {out}")
