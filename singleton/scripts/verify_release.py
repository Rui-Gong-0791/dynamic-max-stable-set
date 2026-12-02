#!/usr/bin/env python3
"""Read-only verification of singleton reference results, or a complete rerun.

Uses only Python 3.9+ standard libraries. Recomputes all seven derived CSV tables
from the saved means and covariance records. --directory additionally checks a
complete 1,080-case, 1,000-replication rerun against the distributed reference;
timing, source and code-hash bookkeeping are not numerical reproducibility tests.
No files are written. Input regeneration is checked separately by the Julia audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import make_table
import summarize as summary

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/reference"
CLASS_KEY = ("nominal_percent",) + summary.GROUP
TABLE_KEYS = {
    "class_summary.csv": CLASS_KEY,
    "paired_policy_comparisons.csv": CLASS_KEY + ("policy_a", "policy_b"),
    "achieved_singleton_percentages.csv": CLASS_KEY,
    "gap_summary.csv": ("nominal_percent", "series", "convention"),
    "gap_changes_vs_zero.csv": ("nominal_percent", "series"),
    "ranking_summary.csv": ("system", "nominal_percent"),
    "paper_table.csv": ("system", "nominal_percent"),
}


def compare_value(actual, expected, label):
    if str(actual) == str(expected):
        return
    try:
        a, b = float(actual), float(expected)
    except (ValueError, TypeError):
        raise ValueError(f"{label}: {actual!r} != {expected!r}") from None
    summary.require(math.isfinite(a) and math.isfinite(b) and
                    math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9),
                    f"{label}: {actual!r} != {expected!r} (absolute tolerance 1e-9)")


def compare_rows(actual, expected, keys, label, fields=None):
    def index(rows):
        indexed = {tuple(str(r[k]) for k in keys): r for r in rows}
        summary.require(len(indexed) == len(rows), f"{label}: duplicate row keys")
        return indexed
    a, b = index(actual), index(expected)
    summary.require(set(a) == set(b),
                    f"{label}: row keys differ ({len(set(b) - set(a))} missing, {len(set(a) - set(b))} extra)")
    for key, expected_row in b.items():
        actual_row = a[key]
        if fields is None:
            summary.require(set(actual_row) == set(expected_row), f"{label}: columns differ")
        for field in (fields if fields is not None else expected_row):
            summary.require(field in actual_row, f"{label}: missing column {field}")
            compare_value(actual_row[field], expected_row[field], f"{label}/{key}/{field}")


def compare_json(actual, expected, label):
    if isinstance(expected, dict):
        summary.require(isinstance(actual, dict) and set(actual) == set(expected), f"{label}: fields differ")
        for key, value in expected.items():
            compare_json(actual[key], value, f"{label}/{key}")
    else:
        compare_value(actual, expected, label)


def verify_upstream():
    hashes = json.loads((ROOT / "upstream_sha256.json").read_text())
    summary.require(len(hashes) == 45, "Expected 45 files in the frozen upstream checksum manifest")
    upstream = (ROOT / "upstream").resolve()
    actual_files = {str(p.relative_to(upstream)) for p in upstream.rglob("*") if p.is_file()}
    summary.require(actual_files == set(hashes), "Frozen upstream snapshot file list differs")
    for name, digest in hashes.items():
        actual = hashlib.sha256((upstream / name).read_bytes()).hexdigest()
        summary.require(actual == digest, f"Frozen upstream checksum mismatch: {name}")
    return len(hashes)


def verify_manifests(instances):
    cases = summary.read(ROOT / "data/cases.csv")
    summary.require(cases and "point_seed_exact" in cases[0], "Case manifest is missing point_seed_exact")
    lookup = {r["case_id"]: r for r in instances}
    summary.require(len(cases) == 1080 and len({r["case_id"] for r in cases}) == 1080,
                    "Case manifest must contain 1,080 distinct case IDs")
    summary.require({r["case_id"] for r in cases} == set(lookup), "Case manifest IDs differ from saved results")
    # Metadata and 64-bit seeds must match exactly, without conversion to float.
    for row in cases:
        expected = lookup[row["case_id"]]
        for field, value in row.items():
            if field == "point_seed_exact":
                if int(row["nominal_percent"]) == 0:
                    summary.require(value == "", f"Unexpected positive-treatment seed: {row['case_id']}")
                    continue
                exact = str(int(hashlib.sha256(("point-bank-v1|" + row["id"]).encode()).hexdigest()[:16], 16))
                summary.require(value == exact, f"Exact point seed differs: {row['case_id']}")
                compare_value(row["point_seed"], exact, f"Legacy point seed differs: {row['case_id']}")
                continue
            summary.require(field in expected and value == expected[field],
                            f"Case manifest mismatch: {row['case_id']}/{field}")
    base_tasks = {(r["id"], r["task"]): r for r in summary.read(ROOT / "upstream/data/task_supports.csv")}
    tasks = defaultdict(list)
    for row in summary.read(ROOT / "data/task_types.csv"):
        case_id = row["case_id"]
        summary.require(case_id in lookup and summary.integer(lookup[case_id], "nominal_percent") > 0,
                        f"Unknown positive-treatment task case: {case_id}")
        case = lookup[case_id]
        summary.require(row["id"] == case["id"] and row["m"] == case["m"], f"Task identity differs: {case_id}")
        summary.require(row["point"] in ("true", "false"), f"Invalid point flag: {case_id}")
        original = base_tasks.get((row["id"], row["task"]))
        summary.require(original is not None, f"Unknown original task: {case_id}/{row['task']}")
        for field in ("base_task", "a", "b", "c", "d", "weight", "m"):
            compare_value(row[field], original[field], f"Task support differs: {case_id}/{row['task']}/{field}")
        probability = 1 / (int(row["d"]) - int(row["a"]) + 1) if row["point"] == "true" else 0
        compare_value(row["point_probability"], probability, f"Point probability: {case_id}/{row['task']}")
        tasks[case_id].append(row)
    expected_ids = {r["case_id"] for r in instances if summary.integer(r, "nominal_percent") > 0}
    summary.require(set(tasks) == expected_ids, "Task-type manifest has missing or extra cases")
    for case_id, rows in tasks.items():
        case = lookup[case_id]
        n = summary.integer(case, "n")
        summary.require(len(rows) == n and {int(r["task"]) for r in rows} == set(range(1, n + 1)),
                        f"Missing or duplicate task records: {case_id}")
        summary.require(sum(r["point"] == "true" for r in rows) == int(case["singleton_count"]),
                        f"Singleton type count differs: {case_id}")
    return len(cases), sum(map(len, tasks.values()))


def verify_results(directory, check_reward_table=False):
    instances, moments, report = summary.load_inputs(directory, pilot=False)
    classes, comparisons, fractions = summary.aggregate(instances, moments, pilot=False)
    gaps, changes, rankings, paper = summary.secondary_tables(instances, classes)
    tables = dict(zip(TABLE_KEYS, (classes, comparisons, fractions, gaps, changes, rankings, paper)))
    for name, rows in tables.items():
        compare_rows(summary.read(directory / name), rows, TABLE_KEYS[name], name)
    report.update(class_rows=len(classes), paired_comparisons=len(comparisons), paper_table_rows=len(paper),
                  baseline_preserved=True,
                  average_gaps={f"{r['system']}_{r['nominal_percent']}": {
                      p: r[p + "_mean_absolute_gap_percent"] for p in ("weight", "ratio", "adaptive")} for r in paper},
                  input_sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                for name in ("instance_summary.csv", "instance_moments.csv")})
    compare_json(json.loads((directory / "summary_validation.json").read_text()), report, "summary_validation.json")
    if check_reward_table:
        rewards = make_table.reward_rows(classes, paper)
        compare_rows(summary.read(directory / "singleton_reward_table.csv"), rewards,
                     ("system", "nominal_percent"), "singleton_reward_table.csv")
        summary.require((directory / "paper_table.tex").read_text() == make_table.latex_table(rewards),
                        "paper_table.tex differs from the regenerated reward/gap table")
    return instances, moments, tables


def compare_rerun(actual, reference):
    rows, moments, tables = actual
    old_rows, old_moments, old_tables = reference
    numerical = summary.QUANTITIES + summary.BOUNDS + tuple(q + "_mcse" for q in summary.QUANTITIES)
    metadata = ("id", "case_id") + summary.KEY + ("nominal_percent", "singleton_count",
        "n", "m", "replications", "seed", "bank_hash", "baseline_instance_hash", "baseline_bank_hash")
    # A recomputed zero treatment has a mixed-model instance hash, whereas the
    # published baseline import keeps its upstream hash. Baseline hashes and the
    # realized bank must still agree; positive-treatment hashes must agree too.
    compare_rows(rows, old_rows, ("case_id",), "rerun instances", numerical + ("realized_percent", "point_seed"))
    old_lookup = {r["case_id"]: r for r in old_rows}
    for row in rows:
        for field in metadata:
            summary.require(row[field] == old_lookup[row["case_id"]][field],
                            f"Rerun metadata differs: {row['case_id']}/{field}")
    compare_rows([r for r in rows if int(r["nominal_percent"]) > 0],
                 [r for r in old_rows if int(r["nominal_percent"]) > 0],
                 ("case_id",), "rerun positive inputs", ("instance_hash",))
    compare_rows(list(moments.values()), list(old_moments.values()), ("case_id",), "rerun covariances")
    for name in TABLE_KEYS:
        compare_rows(tables[name], old_tables[name], TABLE_KEYS[name], f"rerun {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Also compare a complete summarized rerun against reference")
    args = parser.parse_args(argv)
    frozen = verify_upstream()
    reference = verify_results(REFERENCE, check_reward_table=True)
    cases, tasks = verify_manifests(reference[0])
    print(f"PASS: {frozen} frozen files; {cases} cases; {tasks} task types; seven derived tables; reward CSV/LaTeX.")
    if args.directory is not None:
        compare_rerun(verify_results(args.directory.resolve()), reference)
        print("PASS: full rerun means, MCSEs, covariances, bounds, input hashes and derived tables match (absolute tolerance 1e-9).")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f"Verification failed: {error}") from None
