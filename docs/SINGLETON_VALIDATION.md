# Singleton study: recovery and validation

The saved full study completed on December 2, 2026 using Julia 1.11.3, JuMP 1.23.6, HiGHS.jl 1.18.2, and HiGHS solver 1.11.0. It computed 720 positive-treatment cases at 1,000 shared realizations each and imported the 360 original 0% cases. The resulting 1,080 cases represent 6,480,000 policy evaluations, of which 4,320,000 were new. `singleton/results/reference/summary_validation.json` records the complete cohort, with no missing or unmatched cases, 108 class rows, and 1,620 paired comparisons.

The package retains the simulation core and numerical environment used for that computation. It adds portable input records, verification, table generation, and documentation. The original experiment and its historical outputs remain available at the repository root; the singleton study also includes a frozen original release in `singleton/upstream/`.

## Recovery protocol

1. Check all 45 frozen files against `singleton/upstream_sha256.json` and the original release identifier in `singleton/upstream_commit.txt`.
2. Load the original supports, weights, task identities, and metadata from the frozen CSVs. Check each original instance hash before generating realizations.
3. Recover the original 1,000-replication interval bank for every input row using the frozen draw order and verify its recorded hash. A seed alone is not evidence of recovery: a changed simulator can consume a different number of random values.
4. Recover the nested 20% and 40% type assignments and the separate singleton-slot bank. Compare every saved positive-treatment task row, including its support, weight, singleton flag, and uniform slot probability.
5. Verify all 1,080 full case hashes and realization-bank hashes against `singleton/data/cases.csv`. The fixed banks are shared by all six policies; simulation decisions do not alter them.

Run this protocol with:

```sh
julia --project=singleton --startup-file=no singleton/test/verify_saved_inputs.jl
```

The original supports and exact weights, frozen draw implementation, pinned Julia version, seeds, and expected hashes together specify recovery. The release does not depend on rerunning an instance generator or retaining a private binary checkpoint.

The recovery audit identified 364 historical `point_seed` fields rounded to floating-point scientific notation during CSV serialization. Those historical results remain unchanged. The audit derives the exact unsigned 64-bit seeds from the row identifiers using the frozen implementation and verifies the full realization hashes. The added `point_seed_exact` column in `singleton/data/cases.csv` records all 720 exact positive-treatment seeds; 0% controls leave it blank because their realizations do not use singleton slots.

Local release checks recovered all 360 original instance/bank pairs, all 1,080 full realization banks, all 9,400 saved positive-treatment task rows, and all 1,080,000 realized optima. The mixed-task Julia correctness suite passed 29,584 assertions. These checks establish input recovery and implementation invariants; they are distinct from repeating every policy evaluation in the full study.

## Correctness and saved-results checks

```sh
julia --project=singleton --startup-file=no singleton/test/runtests.jl
python3 -m unittest discover -s singleton/test -p 'test_*.py'
python3 singleton/scripts/verify_release.py
```

The Julia checks cover mixed-task probability formulas against enumeration, singleton posterior distributions with excluded slots, compatibility with all earlier commitments, mixed LP constraints and bounds, policy behavior, and checkpoint continuation. They include 0%-treatment compatibility with the original numerical implementation. Python checks cover summary calculations and the portable release tools.

The read-only release verifier reconstructs class averages, normalized gaps, paired policy comparisons, and Monte Carlo errors from the saved means and covariance matrices. It checks table completeness, replication counts, provenance, baseline agreement, and frozen-file integrity. This verifies the reported tables but does not itself reevaluate policies or regenerate Julia random streams.

The compact release stores covariance within each treatment, enabling paired comparisons between policies evaluated on the same realizations. Its Monte Carlo errors are conditional on the fixed 360-row cohort. They are not uncertainty estimates for drawing a new cohort, and no cross-treatment interval is inferred without the corresponding covariance.

## Fresh simulation and output checks

The [singleton README](../singleton/README.md) provides the small example and full commands. The small example evaluates 12 cases, 20 realizations per case, and six policies, exercising parallel execution, output export, and pilot summary validation. It is not a substitute for the full 1,000-replication results.

The default full run recomputes only the positive treatments and imports the verified original baseline. Adding `--percentages 0,20,40` recomputes all three treatments. After a full run, require `COMPLETED.txt`, a complete `summary_validation.json`, and a successful comparison:

```sh
python3 singleton/scripts/verify_release.py --directory singleton/runs/full
python3 singleton/scripts/make_table.py --directory singleton/runs/full --output singleton/runs/full/tables
python3 singleton/scripts/plot_singletons.py --directory singleton/runs/full --output singleton/runs/full/figures
```

The comparison requires all 1,080 cases and compares numerical means, covariance entries, bounds, gaps, and Monte Carlo errors with absolute tolerance `1e-9`. Runtime and packaging provenance can differ. The table generator reports both raw rewards and percentage gaps. The renderer produces individual DSRSE/CDSRSE panels and a combined figure from the class summaries, using the original plot styles. Rendering can change PDF metadata timestamps without changing the numerical content.

Use the pinned environment: alternative optimal LP solutions across solver versions or platforms can change adaptive-policy selections. Any difference reported by verification requires investigation; a new run must not silently replace the distributed reference. A fresh full rerun is not required merely to redraw the saved results.

## Release check on December 2, 2026

The prepared package passed all 29,584 mixed-task Julia assertions, all 12 Python tests, the full input recovery audit, and the read-only reference validator. The original experiment also passed its 13,575 Julia assertions and reference-table verifier. The numerical source files, `Project.toml`, and `Manifest.toml` were checked byte-for-byte against the completed singleton study.

A fresh run covered all four variants of the first `(8,12)` instance at all three percentages, using the full 1,000 realizations: 12 cases and 72,000 new policy evaluations. Its means, bounds, Monte Carlo errors, realization hashes, and covariance entries matched the saved reference within `1e-9`. This was a focused reproduction check, not a second full-study run.

The reward table was regenerated from the class summaries. All plotted numerical values and all three regenerated PNG images matched the distributed figures exactly. The release includes an automated CI job for the correctness tests, complete input recovery, saved-results verification, a 20-realization smoke run, and figure/table generation. CI execution on GitHub remains to be checked after publication.

The staged release was also exported with `git archive` and extracted into a fresh temporary directory. From that archive, the full input audit, reference validator, 12 Python tests, table generation, and documented 1,440-evaluation smoke run all passed. This checks that recovery works from the distributed files without the original working folders or private checkpoints. Git attributes preserve the saved CSV bytes so line-ending conversion cannot invalidate their checksums.
