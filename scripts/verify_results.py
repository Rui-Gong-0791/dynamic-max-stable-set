"""Check the compact tables and their paired Monte Carlo errors (standard library only)."""
import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("dsrse_ratio", "dsrse_weight", "dsrse_adaptive",
           "cdsrse_ratio", "cdsrse_weight", "cdsrse_adaptive")
BOUNDS = ("alpha_pes", "dlp", "cdlp", "mu_pes_bound", "alpha_pes_over_pstar", "dual1", "dual2")
GROUP = ("n_base", "m_base", "density", "length", "weight_mode", "dist_type")


def read(directory, name):
    with (directory / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[k] for k in GROUP)


def check(actual, expected, label):
    a, b = float(actual), float(expected)
    if not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{label}: {a} != {b}")


def sqrt_variance(value):
    if value < -1e-12:
        raise ValueError(f"Negative variance: {value}")
    return math.sqrt(max(0.0, value))


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def covariance(row, i, j):
    i, j = sorted((i + 1, j + 1))
    return float(row[f"cov_{i}_{j}"])


def verify(directory):
    instances = read(directory, "instance_summary.csv")
    moments = {r["id"]: r for r in read(directory, "instance_moments.csv")}
    classes = read(directory, "class_summary.csv")
    paired = read(directory, "paired_policy_comparisons.csv")
    groups = defaultdict(list)
    if len({r["id"] for r in instances}) != len(instances) or set(moments) != {r["id"] for r in instances}:
        raise ValueError("Missing or duplicate instances")
    for row in instances:
        groups[key(row)].append(row)
        sample = moments[row["id"]]
        check(sample["replications"], row["replications"], "replication count")
        for j, name in enumerate(("expected_stability",) + METHODS):
            check(row[name + "_mcse"], sqrt_variance(covariance(sample, j, j) / int(row["replications"])),
                  row["id"] + ": " + name + " MCSE")
        if any(float(row[p]) > float(row["expected_stability"]) + 1e-9 for p in METHODS):
            raise ValueError("Mean policy reward exceeds mean realized optimum")
    if len(classes) != len(groups) or {key(r) for r in classes} != set(groups):
        raise ValueError("Class coverage mismatch")
    matrices = {}
    for row in classes:
        group = groups[key(row)]
        count = len(group)
        check(row["instances"], count, "class size")
        for instance in group:
            check(row["replications_per_instance"], instance["replications"], "class replication count")
        matrix = [[math.fsum(covariance(moments[r["id"]], i, j) / int(r["replications"])
                            for r in group) / count**2 for j in range(7)] for i in range(7)]
        matrices[key(row)] = matrix
        b = mean(float(r["expected_stability"]) for r in group)
        check(row["expected_stability"], b, "class expected stability number")
        bse = sqrt_variance(matrix[0][0])
        check(row["expected_stability_mcse"], bse, "class expected stability MCSE")
        for name in METHODS + BOUNDS:
            value = mean(float(r[name]) for r in group)
            check(row[name], value, "class mean " + name)
            ratio = value / b
            check(row[name + "_over_expected_stability"], ratio, "normalized " + name)
            if name in METHODS:
                j = METHODS.index(name) + 1
                check(row[name + "_mcse"], sqrt_variance(matrix[j][j]), "class MCSE " + name)
                error = sqrt_variance(matrix[j][j] - 2*ratio*matrix[0][j] + ratio**2*matrix[0][0]) / b
            else:
                error = ratio * bse / b
            check(row[name + "_ratio_mcse"], error, "ratio MCSE " + name)
    lookup = {key(r): r for r in classes}
    expected_pairs = {(k, a, b) for k in groups for a, b in itertools.combinations(METHODS, 2)}
    if len(paired) != len(expected_pairs) or {(key(r), r["policy_a"], r["policy_b"]) for r in paired} != expected_pairs:
        raise ValueError("Paired comparison coverage mismatch")
    for row in paired:
        cls = lookup[key(row)]
        a, b = row["policy_a"], row["policy_b"]
        i, j = METHODS.index(a)+1, METHODS.index(b)+1
        matrix = matrices[key(row)]
        difference = float(cls[a]) - float(cls[b])
        variance = matrix[i][i] + matrix[j][j] - 2*matrix[i][j]
        se = sqrt_variance(variance)
        divisor = float(cls["expected_stability"])
        normalized = difference / divisor
        ratio_variance = variance + normalized**2*matrix[0][0] - 2*normalized*(matrix[0][i]-matrix[0][j])
        for field, expected in (("mean_difference", difference), ("paired_mcse", se),
                                ("ci95_low", difference-1.96*se), ("ci95_high", difference+1.96*se),
                                ("difference_over_expected_stability", normalized),
                                ("normalized_paired_mcse", sqrt_variance(ratio_variance)/divisor)):
            check(row[field], expected, "paired " + field)
    gaps = read(directory, "gap_summary.csv")
    if len(gaps) != len(METHODS + BOUNDS) or {r["series"] for r in gaps} != set(METHODS + BOUNDS):
        raise ValueError("Gap series mismatch")
    for row in gaps:
        differences = [float(r[row["series"]+"_over_expected_stability"])-1 for r in classes]
        check(row["classes"], len(classes), "gap class count")
        check(row["mean_signed_gap_percent"], 100*mean(differences), "signed gap")
        check(row["mean_absolute_gap_percent"], 100*mean(abs(x) for x in differences), "absolute gap")
    secondary = read(directory, "secondary_cdlp_gaps.csv")
    if len(secondary) != 3 or {r["policy"] for r in secondary} != set(METHODS[3:]):
        raise ValueError("CDLP gap series mismatch")
    for row in secondary:
        differences = [float(r[row["policy"]])/float(r["cdlp"])-1 for r in classes]
        check(row["classes"], len(classes), "CDLP gap class count")
        check(row["mean_signed_gap_percent"], 100*mean(differences), "CDLP signed gap")
        check(row["mean_absolute_gap_percent"], 100*mean(abs(x) for x in differences), "CDLP absolute gap")
    print(f"Verified {len(instances)} instance summaries, {len(classes)} class summaries, "
          f"{len(paired)} paired comparisons, all gaps, and Monte Carlo errors.")
    return instances


def compare_reference(directory, actual):
    reference = ROOT / "results" / "reference"
    expected = {r["id"]: r for r in read(reference, "instance_summary.csv")}
    reference_moments = {r["id"]: r for r in read(reference, "instance_moments.csv")}
    actual_moments = {r["id"]: r for r in read(directory, "instance_moments.csv")}
    for row in actual:
        ref = expected[row["id"]]
        for field, value in row.items():
            if field in ("id",) + GROUP or field.endswith("_seconds"):
                continue
            check(value, ref[field], f"reference {row['id']} {field}")
        for field, value in actual_moments[row["id"]].items():
            if field != "id":
                check(value, reference_moments[row["id"]][field], f"reference moment {field}")
    print(f"Matched the published means, bounds, paired moments, and LP solve counts for {len(actual)} instances.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results" / "reference")
    parser.add_argument("--compare-reference", action="store_true",
                        help="Compare instance results with the published 1000-replication results, excluding runtime.")
    args = parser.parse_args()
    actual = verify(args.directory)
    if args.compare_reference:
        compare_reference(args.directory, actual)
