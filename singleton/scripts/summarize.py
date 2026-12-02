#!/usr/bin/env python3
"""Validate and summarize matched 0/20/40% singleton sensitivity evaluations.

Only Python's standard library is required. Input instance_summary.csv and
instance_moments.csv are written by the Julia exporter. Full output requires
all 1,080 cases (360 published input IDs at each level) and 1,000 replications
per case. --pilot explicitly permits partial coverage, but comparisons still
use only IDs available at all three levels. Published files are never changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (0, 20, 40)
METHODS = ("dsrse_ratio", "dsrse_weight", "dsrse_adaptive",
           "cdsrse_ratio", "cdsrse_weight", "cdsrse_adaptive")
QUANTITIES = ("expected_stability",) + METHODS
BOUNDS = ("alpha_pes", "dlp", "cdlp")
GROUP = ("n_base", "m_base", "density", "length", "weight_mode", "dist_type")
KEY = ("n_base", "m_base", "instance_id", "density", "length", "weight_mode", "dist_type")
TIE_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    require(bool(rows), f"Refusing to write an empty result table: {path.name}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def mean(values):
    values = list(values)
    require(bool(values), "Cannot average an empty cohort")
    return math.fsum(values) / len(values)


def number(row, field):
    value = float(row[field])
    require(math.isfinite(value), f"Nonfinite {field} in {row.get('case_id', row.get('id', 'row'))}")
    return value


def integer(row, field):
    value = number(row, field)
    require(value.is_integer(), f"Noninteger {field}: {value}")
    return int(value)


def check_close(actual, expected, description):
    require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10),
            f"{description}: {actual} != {expected}")


def root_variance(value):
    require(math.isfinite(value) and value >= -1e-12, f"Invalid variance: {value}")
    return math.sqrt(max(0.0, value))


def covariance(row, i, j):
    i, j = sorted((i + 1, j + 1))
    return number(row, f"cov_{i}_{j}")


def group_key(row):
    return tuple(row[field] for field in GROUP)


def metadata(key):
    return dict(zip(GROUP, key))


def sort_key(key):
    return (int(key[0]), int(key[1]), key[2], key[3], key[4], key[5])


def load_inputs(directory, pilot):
    instances = read(directory / "instance_summary.csv")
    moment_rows = read(directory / "instance_moments.csv")
    require(instances, "No evaluated cases")
    manifest = {row["id"]: row for row in read(ROOT / "upstream/data/instances.csv")}
    reference = {row["id"]: row for row in read(ROOT / "upstream/results/reference/instance_summary.csv")}
    reference_moments = {row["id"]: row for row in read(ROOT / "upstream/results/reference/instance_moments.csv")}
    require(len(manifest) == 360, "Expected the frozen 360-instance release")
    require(len({row["case_id"] for row in instances}) == len(instances), "Duplicate case IDs")
    require(len({row["case_id"] for row in moment_rows}) == len(moment_rows), "Duplicate moment case IDs")
    moments = {row["case_id"]: row for row in moment_rows}
    require(set(moments) == {row["case_id"] for row in instances}, "Missing or extra moment records")
    seen = set()
    coverage = defaultdict(set)
    imported_baselines = 0
    for row in instances:
        identifier = row["id"]
        require(identifier in manifest, f"Unknown base instance {identifier}")
        pct = integer(row, "nominal_percent")
        require(pct in LEVELS, f"Unexpected treatment percentage: {pct}")
        require((identifier, pct) not in seen, f"Duplicate instance/treatment: {identifier}, {pct}")
        seen.add((identifier, pct))
        coverage[pct].add(identifier)
        require(row["case_id"] == f"{identifier}__p{pct:02d}", f"Inconsistent case ID: {row['case_id']}")
        source = manifest[identifier]
        require(all(row[field] == source[field] for field in KEY), f"Changed original row identity: {identifier}")
        require(integer(row, "n") == int(source["n"]) and integer(row, "m") == int(source["m"]),
                f"Changed task count/horizon: {identifier}")
        count = integer(row, "singleton_count")
        require(0 <= count <= int(source["n"]), f"Invalid singleton count: {identifier}")
        require(count == (pct * int(source["n"]) + 50) // 100,
                f"Singleton count does not follow the prespecified rounding rule: {identifier}")
        check_close(number(row, "realized_percent"), 100 * count / int(source["n"]), "Actual singleton fraction")
        require(pct != 0 or count == 0, "The 0% treatment contains point tasks")
        reps = integer(row, "replications")
        require(reps >= 2, "At least two replications are needed for an MCSE")
        require(pilot or reps == 1000, f"Incomplete case {row['case_id']}: {reps}/1000 replications")
        require(number(row, "expected_stability") > 0, "Cannot normalize by a nonpositive benchmark")
        sample = moments[row["case_id"]]
        require(sample["id"] == identifier and integer(sample, "nominal_percent") == pct,
                "Moment record has a different instance/treatment")
        require(integer(sample, "replications") == reps, "Moment replication count differs")
        for j, name in enumerate(QUANTITIES):
            require(number(row, name) >= -1e-10, f"Negative reward: {name}")
            error = root_variance(covariance(sample, j, j) / reps)
            check_close(number(row, name + "_mcse"), error, f"{row['case_id']} {name} MCSE")
        for i, j in itertools.combinations(range(7), 2):
            cv = covariance(sample, i, j)
            upper = root_variance(covariance(sample, i, i) * covariance(sample, j, j))
            require(abs(cv) <= upper + 1e-9, f"Invalid covariance in {row['case_id']}")
        require(all(number(row, method) <= number(row, "expected_stability") + 1e-9 for method in METHODS),
                f"A policy exceeds its paired full-information optimum: {row['case_id']}")
        require(number(row, "alpha_pes") <= number(row, "expected_stability") + 1e-9,
                "Pessimistic lower bound exceeds paired optimum")
        for bound in BOUNDS:
            require(number(row, bound) >= -1e-8, f"Invalid {bound}")
        require(number(row, "cdlp") <= number(row, "dlp") + 1e-6, "CDLP exceeds DLP")
        for field in ("instance_hash", "bank_hash"):
            value = row.get(field, "")
            require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), f"Invalid {field}")
        require(row.get("source") in ("reference", "evaluated"), "Unknown case provenance")
        if row.get("source") == "reference":
            require(pct == 0 and reps == 1000, "Only full 0% reference cases may be imported")
            ref = reference[identifier]
            for field in QUANTITIES + BOUNDS + tuple(s + "_mcse" for s in QUANTITIES):
                # The imported baseline is an exact copy, not a statistical match.
                require(number(row, field) == number(ref, field), f"Changed reference value: {identifier}/{field}")
            for i in range(7):
                for j in range(i, 7):
                    require(covariance(sample, i, j) == covariance(reference_moments[identifier], i, j),
                            f"Changed reference covariance: {identifier}")
            require(row["instance_hash"] == source["instance_hash"] and row["bank_hash"] == source["bank_hash"],
                    "Imported baseline hashes differ from the published release")
            imported_baselines += 1
    expected = {(identifier, pct) for identifier in manifest for pct in LEVELS}
    require(pilot or seen == expected, f"Incomplete full study: {len(seen)}/1080 cases")
    shared = set.intersection(*(coverage[pct] for pct in LEVELS))
    require(shared, "No base instance has completed all three treatment levels")
    selected = [row for row in instances if row["id"] in shared]
    if not pilot:
        require(len(selected) == 1080, "Full study must use all 360 matched inputs")
    report = {
        "status": "PILOT_ONLY" if pilot else "COMPLETE",
        "input_case_count": len(instances),
        "expected_full_case_count": 1080,
        "missing_full_cases": len(expected - seen),
        "case_counts_by_nominal_percent": {str(p): len(coverage[p]) for p in LEVELS},
        "matched_base_instances_used": len(shared),
        "matched_case_count_used": len(selected),
        "unmatched_cases_excluded": len(instances) - len(selected),
        "imported_reference_cases": imported_baselines,
        "input_policy_replications_including_reference": 6 * sum(integer(row, "replications") for row in instances),
        "new_policy_replications": 6 * sum(integer(row, "replications") for row in instances if row.get("source") != "reference"),
        "normalization": "Ratio of raw class means, then equal weighting of matched classes",
        "mcse_scope": "Monte Carlo error conditional on fixed supplied instances",
        "cross_treatment_uncertainty": "Not computed: reference release has no cross-treatment replication covariances",
    }
    return selected, moments, report


def aggregate(instances, moments, pilot):
    groups = defaultdict(list)
    for row in instances:
        groups[(integer(row, "nominal_percent"), group_key(row))].append(row)
    classes, comparisons, fraction_rows = [], [], []
    for (pct, key), group in sorted(groups.items(), key=lambda pair: (pair[0][0], sort_key(pair[0][1]))):
        count = len(group)
        require(pilot or count == 10, f"Expected ten instances in {pct}%/{key}")
        require(len({row["instance_id"] for row in group}) == count, "Duplicate instance within class")
        matrix = [[math.fsum(covariance(moments[r["case_id"]], i, j) / integer(r, "replications")
                            for r in group) / count**2 for j in range(7)] for i in range(7)]
        b = mean(number(r, "expected_stability") for r in group)
        bse = root_variance(matrix[0][0])
        rep_counts = [integer(r, "replications") for r in group]
        row = dict(nominal_percent=pct, **metadata(key), instances=count,
                   replications_min=min(rep_counts), replications_max=max(rep_counts),
                   expected_stability=b, expected_stability_mcse=bse,
                   mean_realized_percent=mean(number(r, "realized_percent") for r in group))
        for name in METHODS + BOUNDS:
            value = mean(number(r, name) for r in group)
            ratio = value / b
            row[name] = value
            row[name + "_over_expected_stability"] = ratio
            row[name + "_signed_gap_percent"] = 100 * (ratio - 1)
            row[name + "_absolute_gap_percent"] = 100 * abs(ratio - 1)
            if name in METHODS:
                j = METHODS.index(name) + 1
                row[name + "_mcse"] = root_variance(matrix[j][j])
                variance = matrix[j][j] - 2 * ratio * matrix[0][j] + ratio**2 * matrix[0][0]
                error = root_variance(variance) / b
            else:
                error = ratio * bse / b
            row[name + "_ratio_mcse"] = error
        classes.append(row)
        for a, bname in itertools.combinations(METHODS, 2):
            i, j = METHODS.index(a) + 1, METHODS.index(bname) + 1
            delta = row[a] - row[bname]
            variance = matrix[i][i] + matrix[j][j] - 2 * matrix[i][j]
            se = root_variance(variance)
            norm = delta / b
            variance_ratio = variance + norm**2 * matrix[0][0] - 2 * norm * (matrix[0][i] - matrix[0][j])
            comparisons.append(dict(nominal_percent=pct, **metadata(key), instances=count,
                policy_a=a, policy_b=bname, mean_difference=delta, paired_mcse=se,
                ci95_low=delta - 1.96 * se, ci95_high=delta + 1.96 * se,
                difference_over_expected_stability=norm,
                normalized_paired_mcse=root_variance(variance_ratio) / b))
        fractions = [number(r, "realized_percent") for r in group]
        fraction_rows.append(dict(nominal_percent=pct, **metadata(key), instances=count,
            tasks=sum(integer(r, "n") for r in group), singleton_tasks=sum(integer(r, "singleton_count") for r in group),
            mean_instance_percent=mean(fractions), minimum_instance_percent=min(fractions), maximum_instance_percent=max(fractions),
            pooled_task_percent=100 * sum(integer(r, "singleton_count") for r in group) / sum(integer(r, "n") for r in group)))
    for pct in LEVELS:
        require(pilot or sum(row["nominal_percent"] == pct for row in classes) == 36,
                "Full study must contain 36 classes per treatment")
    return classes, comparisons, fraction_rows


def secondary_tables(instances, classes):
    gaps, changes, rankings, paper_rows = [], [], [], []
    lookup = {(row["nominal_percent"], group_key(row)): row for row in classes}
    for pct in LEVELS:
        selected = [row for row in classes if row["nominal_percent"] == pct]
        raw = [row for row in instances if integer(row, "nominal_percent") == pct]
        for name in METHODS + BOUNDS:
            for convention in ("equal_class_ratio_of_means", "equal_instance_mean_of_ratios"):
                differences = ([row[name + "_over_expected_stability"] - 1 for row in selected]
                               if convention == "equal_class_ratio_of_means"
                               else [number(row, name) / number(row, "expected_stability") - 1 for row in raw])
                gaps.append(dict(nominal_percent=pct, series=name, convention=convention, classes=len(selected),
                    instances=len(raw), mean_signed_gap_percent=100 * mean(differences),
                    mean_absolute_gap_percent=100 * mean(abs(x) for x in differences)))
            paired_changes = [row[name + "_absolute_gap_percent"] - lookup[(0, group_key(row))][name + "_absolute_gap_percent"] for row in selected]
            changes.append(dict(nominal_percent=pct, series=name, classes=len(selected),
                mean_absolute_gap_change_percentage_points=mean(paired_changes),
                classes_gap_decreased=sum(x < -TIE_TOLERANCE for x in paired_changes),
                classes_gap_unchanged=sum(abs(x) <= TIE_TOLERANCE for x in paired_changes),
                classes_gap_increased=sum(x > TIE_TOLERANCE for x in paired_changes)))
        for system, bound in (("dsrse", "dlp"), ("cdsrse", "cdlp")):
            differences = [row[system + "_weight"] - row[system + "_ratio"] for row in selected]
            old_differences = [lookup[(0, group_key(row))][system + "_weight"] - lookup[(0, group_key(row))][system + "_ratio"] for row in selected]
            sign = lambda x: 1 if x > TIE_TOLERANCE else -1 if x < -TIE_TOLERANCE else 0
            rankings.append(dict(system=system.upper(), nominal_percent=pct, classes=len(selected),
                weight_higher=sum(x > TIE_TOLERANCE for x in differences),
                tied=sum(abs(x) <= TIE_TOLERANCE for x in differences),
                ratio_higher=sum(x < -TIE_TOLERANCE for x in differences),
                changed_vs_zero_percent=sum(sign(a) != sign(b) for a, b in zip(differences, old_differences)),
                tie_tolerance=TIE_TOLERANCE))
            paper_rows.append(dict(system=system.upper(), nominal_percent=pct, classes=len(selected), instances=len(raw),
                mean_instance_singleton_percent=mean(number(row, "realized_percent") for row in raw),
                lp_mean_signed_gap_percent=mean(row[bound + "_signed_gap_percent"] for row in selected),
                lp_mean_absolute_gap_percent=mean(row[bound + "_absolute_gap_percent"] for row in selected),
                weight_mean_absolute_gap_percent=mean(row[system + "_weight_absolute_gap_percent"] for row in selected),
                ratio_mean_absolute_gap_percent=mean(row[system + "_ratio_absolute_gap_percent"] for row in selected),
                adaptive_mean_absolute_gap_percent=mean(row[system + "_adaptive_absolute_gap_percent"] for row in selected),
                pessimistic_mean_absolute_gap_percent=mean(row["alpha_pes_absolute_gap_percent"] for row in selected),
                weight_winning_classes=sum(x > TIE_TOLERANCE for x in differences),
                ratio_winning_classes=sum(x < -TIE_TOLERANCE for x in differences)))
    paper_rows.sort(key=lambda row: (row["system"] == "CDSRSE", row["nominal_percent"]))
    return gaps, changes, rankings, paper_rows


def latex_table(rows, pilot):
    title = ("Pilot singleton sensitivity (not final estimates). " if pilot else "Singleton sensitivity. ")
    title += "Average absolute percentage gaps from the simulated expected stability number; ratios are formed within each class before averaging. Singleton percentages are nominal targets, with task counts rounded to the nearest integer."
    result = [r"\begin{table}[t]", r"\centering", r"\caption{" + title + "}", r"\label{tab:singleton-sensitivity}",
              r"\begin{tabular}{llrrrr}", r"\hline", r"Model & Singleton tasks & LP & Weight & Ratio & Adaptive LP \\", r"\hline"]
    for row in rows:
        result.append(f"{row['system']} & {row['nominal_percent']}\\% & " + " & ".join(
            f"{row[field]:.2f}" for field in ("lp_mean_absolute_gap_percent", "weight_mean_absolute_gap_percent", "ratio_mean_absolute_gap_percent", "adaptive_mean_absolute_gap_percent")) + r" \\")
    result += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(result)


def make_svg(rows, pilot):
    """Small, dependency-free scientific plot of the primary summary convention."""
    width, height = 1000, 470
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222} .axis{stroke:#555;stroke-width:1} .grid{stroke:#e8e8e8;stroke-width:1}</style>']
    heading = "Singleton sensitivity: PILOT" if pilot else "Singleton sensitivity"
    parts.append(f'<text x="500" y="29" text-anchor="middle" font-size="21" font-weight="bold">{heading}</text>')
    specs = [("weight", "Weight policy", "#d97706"), ("ratio", "Ratio policy", "#238443"), ("adaptive", "Adaptive LP policy", "#2563eb")]
    for panel, system in enumerate(("DSRSE", "CDSRSE")):
        selected = sorted([r for r in rows if r["system"] == system], key=lambda r: r["nominal_percent"])
        left, top, chart_width, chart_height = 75 + panel * 480, 85, 375, 285
        maximum = max(r[m + "_mean_absolute_gap_percent"] for r in selected for m, _, _ in specs)
        increment = max(1, math.ceil(maximum / 5))
        ymax = max(increment * 5, 1)
        x = lambda p: left + chart_width * p / 40
        y = lambda g: top + chart_height * (1 - g / ymax)
        parts.append(f'<text x="{left+chart_width/2}" y="{top-23}" text-anchor="middle" font-size="18">{system}</text>')
        for i in range(6):
            value = i * ymax / 5
            yy = y(value)
            parts += [f'<line class="grid" x1="{left}" y1="{yy}" x2="{left+chart_width}" y2="{yy}"/>',
                      f'<text x="{left-10}" y="{yy+4}" text-anchor="end" font-size="12">{value:g}</text>']
        parts += [f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+chart_height}"/>',
                  f'<line class="axis" x1="{left}" y1="{top+chart_height}" x2="{left+chart_width}" y2="{top+chart_height}"/>']
        for p in LEVELS:
            parts.append(f'<text x="{x(p)}" y="{top+chart_height+21}" text-anchor="middle" font-size="13">{p}%</text>')
        parts.append(f'<text x="{left+chart_width/2}" y="{top+chart_height+44}" text-anchor="middle" font-size="14">Nominal singleton-task proportion</text>')
        parts.append(f'<text transform="translate({left-48},{top+chart_height/2}) rotate(-90)" text-anchor="middle" font-size="14">Average absolute gap (%)</text>')
        for method, label, color in specs:
            coords = [(x(row["nominal_percent"]), y(row[method + "_mean_absolute_gap_percent"])) for row in selected]
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="' + " ".join(f"{xx:.3f},{yy:.3f}" for xx, yy in coords) + '"/>')
            for xx, yy in coords:
                parts.append(f'<circle cx="{xx:.3f}" cy="{yy:.3f}" r="4" fill="{color}"/>')
    for i, (_, label, color) in enumerate(specs):
        xx = 200 + 260 * i
        parts += [f'<line x1="{xx-23}" y1="447" x2="{xx+3}" y2="447" stroke="{color}" stroke-width="2.4"/>',
                  f'<text x="{xx+10}" y="452" font-size="13">{html.escape(label)}</text>']
    parts.append("</svg>\n")
    return "\n".join(parts)


def complete_prose(rows, rankings):
    phrases = [
        "We designated nominally 0%, 20%, or 40% of tasks as singleton tasks, sampled uniformly over their original occupancy windows, retaining weights and using nested selections. Each case used 1,000 shared realizations for all policies and the full-information optimum. Table X reports absolute percentage gaps from ratios of class means, averaged equally over all 36 classes; achieved singleton proportions reflect integer rounding.",
    ]
    for system in ("DSRSE", "CDSRSE"):
        selected = sorted([row for row in rows if row["system"] == system], key=lambda row: row["nominal_percent"])
        first, last = selected[0], selected[-1]
        phrases.append(
            f"For {system}, increasing singleton proportions from 0% to 40% changed weight's gap from "
            f"{first['weight_mean_absolute_gap_percent']:.2f}% to {last['weight_mean_absolute_gap_percent']:.2f}% "
            f"and ratio's from {first['ratio_mean_absolute_gap_percent']:.2f}% to {last['ratio_mean_absolute_gap_percent']:.2f}%. "
            "Weight exceeded ratio in " + ", ".join(str(next(r["weight_higher"] for r in rankings
                if r["system"] == system and r["nominal_percent"] == pct)) for pct in LEVELS) +
            " of 36 classes at 0%, 20%, and 40%, respectively.")
    phrases.append("These comparisons describe the tested cohort; reported Monte Carlo errors condition on those instances.")
    return "\n\n".join(phrases) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Explicitly label incomplete/subset estimates as pilot-only")
    args = parser.parse_args(argv)
    directory = args.directory.resolve()
    protected = (ROOT / "upstream").resolve()
    require(directory != protected and protected not in directory.parents, "Do not write into the frozen upstream release")
    instances, moments, report = load_inputs(directory, args.pilot)
    classes, comparisons, fractions = aggregate(instances, moments, args.pilot)
    gaps, changes, rankings, paper_rows = secondary_tables(instances, classes)
    outputs = {"class_summary.csv": classes, "paired_policy_comparisons.csv": comparisons,
               "gap_summary.csv": gaps, "gap_changes_vs_zero.csv": changes,
               "ranking_summary.csv": rankings, "achieved_singleton_percentages.csv": fractions,
               "paper_table.csv": paper_rows}
    for name, rows in outputs.items():
        write_csv(directory / name, rows)
    write_text(directory / "paper_table.tex", latex_table(paper_rows, args.pilot))
    write_text(directory / "singleton_sensitivity.svg", make_svg(paper_rows, args.pilot))
    if not args.pilot:
        write_text(directory / "section5_replacement_sentences.txt", complete_prose(paper_rows, rankings))
    report.update({"class_rows": len(classes), "paired_comparisons": len(comparisons),
                   "paper_table_rows": len(paper_rows), "baseline_preserved": True,
                   "average_gaps": {f"{r['system']}_{r['nominal_percent']}": {
                       "weight": r["weight_mean_absolute_gap_percent"], "ratio": r["ratio_mean_absolute_gap_percent"],
                       "adaptive": r["adaptive_mean_absolute_gap_percent"]} for r in paper_rows}})
    report["input_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                              for name in ("instance_summary.csv", "instance_moments.csv")}
    write_text(directory / "summary_validation.json", json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: validated {report['input_case_count']} cases; summarized "
          f"{report['matched_base_instances_used']} matched base IDs, {len(classes)} class rows, "
          f"{len(comparisons)} paired comparisons. Outputs: {directory}")
    return report


if __name__ == "__main__":
    main()
