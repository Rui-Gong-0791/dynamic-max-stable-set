#!/usr/bin/env python3
"""Plot singleton sensitivity with the published figures' styles.

Each plotted value averages the normalized class means equally over the same
36 size-density-length classes. The input includes all four original settings.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LEVELS = (0, 20, 40)
CLASS_FIELDS = ("n_base", "m_base", "density", "length", "weight_mode", "dist_type")
SERIES = (
    "alpha_pes", "dlp", "cdlp", "dsrse_weight", "dsrse_ratio",
    "dsrse_adaptive", "cdsrse_weight", "cdsrse_ratio", "cdsrse_adaptive",
)


def pooled_values(source):
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 108:
        raise ValueError("Expected 36 classes at each of 0%, 20%, and 40% singletons")
    if {int(row["nominal_percent"]) for row in rows} != set(LEVELS):
        raise ValueError("Unexpected singleton proportions")

    pooled = []
    original_classes = None
    for level in LEVELS:
        group = [row for row in rows if int(row["nominal_percent"]) == level]
        classes = {tuple(row[field] for field in CLASS_FIELDS) for row in group}
        if len(group) != 36 or len(classes) != 36:
            raise ValueError(f"Expected 36 distinct classes at {level}%")
        if original_classes is not None and classes != original_classes:
            raise ValueError("Singleton treatments contain different classes")
        original_classes = classes
        settings = {(row["density"], row["length"]) for row in group}
        if settings != {(d, length) for d in ("dense", "sparse") for length in ("short", "long")}:
            raise ValueError("Expected all four density-length settings")
        if any(int(row["instances"]) != 10 or int(row["replications_min"]) != 1000
               or int(row["replications_max"]) != 1000 for row in group):
            raise ValueError("Expected 10 instances and 1,000 replications per class")

        result = {"nominal_percent": level, "classes": len(group)}
        for series in SERIES:
            field = series + "_over_expected_stability"
            values = [float(row[field]) for row in group]
            if not all(math.isfinite(value) and value >= 0 for value in values):
                raise ValueError(f"Invalid normalized values for {series}")
            result[field] = fmean(values)
        pooled.append(result)
    return pooled


def plot_panel(axis, system, rows, limits):
    x = [row["nominal_percent"] for row in rows]
    axis.plot(x, [1.0] * len(x), color="black", linestyle="--", linewidth=1.6,
              label="Simulated expected stability number")
    bound = "dlp" if system == "dsrse" else "cdlp"
    styles = (
        ("alpha_pes", "Pessimistic value", "#777777", "s"),
        (bound, bound.upper() + " value", "#7b3294", "^"),
        (system + "_weight", "Weight policy", "#d97706", "v"),
        (system + "_ratio", "Ratio policy", "#238443", "D"),
        (system + "_adaptive", "Adaptive LP policy", "#2563eb", "h"),
    )
    for series, label, color, marker in styles:
        values = [row[series + "_over_expected_stability"] for row in rows]
        axis.plot(x, values, label=label, color=color, marker=marker,
                  linewidth=1.6, markersize=4.5)
    axis.set(ylim=limits, xlabel="Singleton tasks (nominal percentage)",
             ylabel="Average normalized class mean", title=system.upper())
    axis.set_xticks(LEVELS, [f"{level}%" for level in LEVELS])
    axis.grid(alpha=0.18)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=2, frameon=False)


def save_figure(figure, destination):
    figure.savefig(destination.with_suffix(".png"), dpi=220)
    figure.savefig(destination.with_suffix(".pdf"))
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def render(directory, destination):
    rows = pooled_values(directory / "class_summary.csv")
    values = [row[series + "_over_expected_stability"]
              for row in rows for series in SERIES] + [1.0]
    low, high = min(values), max(values)
    padding = max(0.025, 0.05 * (high - low))
    limits = (max(0.0, low - padding), high + padding)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "pooled_class_means.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for system in ("dsrse", "cdsrse"):
        figure, axis = plt.subplots(figsize=(8, 5.7))
        plot_panel(axis, system, rows, limits)
        figure.subplots_adjust(top=0.70, bottom=0.21, left=0.12, right=0.98)
        save_figure(figure, destination / ("plot_singleton_" + system))

    figure, axes = plt.subplots(1, 2, figsize=(16, 5.7), sharey=True)
    for axis, system in zip(axes, ("dsrse", "cdsrse")):
        plot_panel(axis, system, rows, limits)
    figure.subplots_adjust(top=0.70, bottom=0.21, left=0.07, right=0.98, wspace=0.22)
    save_figure(figure, destination / "singleton_sensitivity")
    print(f"Singleton figures written to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True,
                        help="Completed study directory containing class_summary.csv")
    parser.add_argument("--output", type=Path,
                        help="Figure directory, defaulting to DIRECTORY/figures")
    args = parser.parse_args()
    directory = args.directory.resolve()
    destination = args.output.resolve() if args.output else directory / "figures"
    render(directory, destination)


if __name__ == "__main__":
    main()
