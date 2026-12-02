#!/usr/bin/env python3
"""Read checkpoint progress without touching a running experiment."""
import argparse
import csv
import json
import tomllib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    settings = tomllib.loads((directory / "settings.toml").read_text())
    records = []
    for path in (directory / "progress").glob("*.csv"):
        with path.open(newline="") as stream:
            records.extend(csv.DictReader(stream))
    expected = len(settings["ids"]) * len(settings["percentages"])
    completed = sum(int(r["replications"]) == int(r["target"]) for r in records)
    done = sum(int(r["replications"]) for r in records)
    target = expected * settings["replications"]
    report = {
        "directory": str(directory),
        "suite": settings["suite"],
        "new_cases_complete": completed,
        "new_cases_target": expected,
        "realizations_saved": done,
        "realizations_target": target,
        "policy_evaluations_saved": 6 * done,
        "percent_saved": round(100 * done / target, 3),
        "baseline_imported_at_export": settings["import_baseline"],
        "lock_present": (directory / ".running").is_dir(),
        "validated_complete": (directory / "COMPLETED.txt").is_file(),
        "latest_progress": max((r["updated_at"] for r in records), default=None),
    }
    # A lock records ownership; its presence alone does not prove process liveness.
    report["in_progress_cases"] = [
        {"case_id": r["case_id"], "saved": int(r["replications"]), "target": int(r["target"])}
        for r in records if int(r["replications"]) < int(r["target"])
    ]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
