#!/usr/bin/env python3
"""Rebuild the manuscript's raw reward and gap table using only Python 3.9+."""
from __future__ import annotations

import argparse
from pathlib import Path

import summarize as summary

ROOT = Path(__file__).resolve().parents[1]


def reward_rows(classes, paper):
    """Average the 36 class rewards; retain the mean of within-class gaps."""
    summary.require(len(classes) == 108, "Reward table requires all 108 class rows")
    keys = [(summary.integer(r, "nominal_percent"), summary.group_key(r)) for r in classes]
    summary.require(len(set(keys)) == 108, "Duplicate reward-table class")
    expected = {(system, pct) for system in ("DSRSE", "CDSRSE") for pct in summary.LEVELS}
    lookup = {(r["system"], summary.integer(r, "nominal_percent")): r for r in paper}
    summary.require(len(paper) == 6 and set(lookup) == expected, "Expected six model/treatment paper rows")
    rows = []
    for system in ("DSRSE", "CDSRSE"):
        for pct in summary.LEVELS:
            selected = [r for r in classes if summary.integer(r, "nominal_percent") == pct]
            summary.require(len(selected) == 36, f"Expected 36 classes at {pct}%")
            summary.require(all(summary.integer(r, "instances") == 10 and
                                summary.integer(r, "replications_min") == 1000 and
                                summary.integer(r, "replications_max") == 1000 for r in selected),
                            "Reward table requires ten instances and 1,000 replications per class")
            row = dict(system=system, nominal_percent=pct,
                       expected_stability=summary.mean(summary.number(r, "expected_stability") for r in selected))
            for policy in ("weight", "ratio", "adaptive"):
                name = system.lower() + "_" + policy
                row[policy + "_reward"] = summary.mean(summary.number(r, name) for r in selected)
                gap = summary.number(lookup[system, pct], policy + "_mean_absolute_gap_percent")
                expected_gap = summary.mean(summary.number(r, name + "_absolute_gap_percent") for r in selected)
                summary.check_close(gap, expected_gap, f"{system}/{pct}/{policy} table gap")
                row[policy + "_gap_percent"] = gap
            rows.append(row)
    return rows


def latex_table(rows):
    caption = ("Singleton sensitivity. Entries give estimated expected rewards, averaged equally over the 36 classes. "
               "Policy entries include the average absolute percentage gap from the simulated expected stability number "
               "in parentheses. Gaps are computed within each class before averaging. Singleton proportions are "
               "nominal targets with rounded task counts.")
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + caption + "}",
             r"\label{tab:singleton-sensitivity}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrr}", r"\hline",
             r"Model & Singletons & Benchmark & Weight & Ratio & Adaptive LP \\", r"\hline"]
    last_system = rows[0]["system"]
    for row in rows:
        if row["system"] != last_system:
            lines.append(r"\hline")
            last_system = row["system"]
        cells = [row["system"], f"{row['nominal_percent']}\\%", f"{row['expected_stability']:.3f}"]
        cells += [f"{row[p + '_reward']:.3f} ({row[p + '_gap_percent']:.2f}\\%)"
                  for p in ("weight", "ratio", "adaptive")]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}", r"\end{table}", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/reference",
                        help="Directory containing full class_summary.csv and paper_table.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/tables",
                        help="Output directory (default: singleton/runs/tables)")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    protected = (ROOT / "upstream").resolve()
    summary.require(output != protected and protected not in output.parents,
                    "Do not write into the frozen upstream release")
    rows = reward_rows(summary.read(args.directory / "class_summary.csv"),
                       summary.read(args.directory / "paper_table.csv"))
    output.mkdir(parents=True, exist_ok=True)
    summary.write_csv(output / "singleton_reward_table.csv", rows)
    summary.write_text(output / "paper_table.tex", latex_table(rows))
    print(f"Wrote six reward/gap rows and manuscript LaTeX table to {output}")


if __name__ == "__main__":
    main()
