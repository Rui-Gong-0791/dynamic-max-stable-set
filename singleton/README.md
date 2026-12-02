# Singleton sensitivity study

This package reproduces the singleton study for *Dynamic Interval Scheduling with Random Start and End Times*. It uses the original 360 instances and six policies, with nominal singleton percentages of 0%, 20%, and 40%. The original experiment at the repository root is retained separately.

All commands below run from the repository root. Generated experiment files go under `singleton/runs/`; they do not replace the saved results. Three routes are available: verify and redraw the saved results, run a small example, or repeat the full computation.

## 1. Verify and redraw the saved results

Python 3.9 or later is sufficient for verification and table generation. Plotting additionally needs Matplotlib 3.9.2, pinned in the root `requirements.txt`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python singleton/scripts/verify_release.py
python singleton/scripts/make_table.py --directory singleton/results/reference --output singleton/runs/tables
python singleton/scripts/plot_singletons.py --directory singleton/results/reference --output singleton/runs/figures
```

On Windows, activate the environment with `.venv\Scripts\activate`. The verification command uses only the Python standard library and does not modify the reference files. It checks the saved inputs, frozen source hashes, completeness, aggregation, percentage gaps, paired comparisons, and Monte Carlo errors. It cannot replace a Julia audit of regenerated random streams.

The table command writes `singleton_reward_table.csv` and `paper_table.tex`, reporting raw expected rewards and percentage gaps. The plot command writes the DSRSE and CDSRSE panels and a combined figure in PNG, PDF, and SVG formats. The style matches the original figures. Each plotted value is the mean of 36 class-normalized values; it is not the ratio of pooled raw rewards. PDF metadata timestamps can differ between renderings.

## 2. Install, check the inputs, and run a small example

Use **Julia 1.11.3** and retain `singleton/Manifest.toml`. It pins JuMP 1.23.6, HiGHS.jl 1.18.2, and HiGHS solver 1.11.0. Use **Python 3.11 or later** for the complete workflow, including the progress command, which uses the standard-library `tomllib` module. Verification, table generation, and plotting alone support Python 3.9 or later. No commercial solver is needed. The first installation downloads dependencies and can take several minutes.

```sh
julia --project=singleton --startup-file=no -e 'using Pkg; Pkg.instantiate()'
julia --project=singleton --startup-file=no singleton/test/runtests.jl
julia --project=singleton --startup-file=no singleton/test/verify_saved_inputs.jl
python3 -m unittest discover -s singleton/test -p 'test_*.py'
```

The input audit regenerates all 1,080 cases at the full 1,000-replication count and compares their input and realization hashes with the saved records. It also verifies singleton assignments and their slot probabilities, and writes its report to `singleton/runs/release-validation/saved_input_verification_rows.csv`. This establishes the exact inputs before a new full run; repeating a seed alone would not establish recovery if random-number consumption had changed.

For a short end-to-end example, use all four density/length variants of the first `(8,12)` instance:

```sh
julia --project=singleton --startup-file=no singleton/scripts/run_study.jl \
  --suite pilot \
  --ids 8_12_1_dense_short_uniform01_uniform,8_12_1_sparse_short_uniform01_uniform,8_12_1_dense_long_uniform01_uniform,8_12_1_sparse_long_uniform01_uniform \
  --replications 20 --workers 2 --output singleton/runs/smoke
```

This computes all three percentages: 12 cases × 20 realizations × 6 policies = 1,440 policy evaluations. Its summary checks and basic SVG preview run automatically. These estimates check the workflow and are not the published averages. Without `--ids`, the pilot includes sizes 8, 20, and 40: 36 cases and 4,320 policy evaluations. The release verifier, full table generator, and final figure renderer require the complete study and should not be run on a pilot directory.

## 3. Reproduce the full study

After the tests and input audit pass:

```sh
julia --project=singleton --startup-file=no singleton/scripts/run_study.jl --suite full --workers 4 --output singleton/runs/full
python3 singleton/scripts/verify_release.py --directory singleton/runs/full
python3 singleton/scripts/make_table.py --directory singleton/runs/full --output singleton/runs/full/tables
python3 singleton/scripts/plot_singletons.py --directory singleton/runs/full --output singleton/runs/full/figures
```

By default, this evaluates the 20% and 40% treatments and imports the verified original 0% means and covariance matrices from `singleton/upstream/results/reference/`. The new computation is 720 cases × 1,000 realizations × 6 policies = **4,320,000 policy evaluations**. With the 360 original cases, the final tables cover **1,080 cases and 6,480,000 policy evaluations**. Every policy uses the same fixed realizations within a case.

To recompute the 0% cases as well, use a separate directory:

```sh
julia --project=singleton --startup-file=no singleton/scripts/run_study.jl --suite full --percentages 0,20,40 --workers 4 --output singleton/runs/full-all
python3 singleton/scripts/verify_release.py --directory singleton/runs/full-all
```

The verifier checks a complete rerun and compares its means, covariance matrices, bounds, gaps, and Monte Carlo errors with the saved reference, using an absolute numerical tolerance of `1e-9`. It ignores runtime and packaging metadata when comparing numerical results. Different solver versions or platforms can choose different first-stage solutions for degenerate LPs, changing adaptive-policy decisions. Use the pinned environment and investigate any reported numerical differences rather than replacing the reference automatically.

Allow many hours and keep the computer awake. The saved positive-treatment computation completed on December 2, 2026 after approximately 21 hours 20 minutes of wall time with four workers; that elapsed time includes any computer suspension and is not a hardware-independent estimate. The largest cases run first, so the fraction of completed cases does not estimate elapsed time linearly. Each LP uses one solver thread. Reduce `--workers` if memory is limited.

Check progress in another terminal:

```sh
python3 singleton/scripts/status.py singleton/runs/full
```

Repeating the same run command resumes from per-case checkpoints. Completed cases are exported without reevaluation. Source, dependency, input, realization, and replication-count signatures protect continuation; use a new output directory after changing those inputs. Worker count may change when resuming. If an interrupted process leaves a `.running` directory, inspect its `owner.txt` and confirm the process and its workers have stopped before removing the lock. The driver writes `COMPLETED.txt` only after all selected cases finish and summary validation succeeds. The separate release verifier provides the final comparison with the reference.

## Experimental specification

The original cohort contains nine sizes, ten base instances per size, and four density/length variants, giving 360 input rows and 36 classes. At each positive treatment, selected tasks retain their weights and horizons but become one-slot tasks whose slot is uniform over the original outer support `[a,d]`. Integer counts use nearest rounding, with half-integers rounded up. The selections are nested from 20% to 40% and coordinated across variants using the saved base-task identities. Actual selected counts are recorded in `achieved_singleton_percentages.csv`. A task with an originally degenerate realization is not automatically relabeled as a singleton at 0%.

Interval draws and singleton-slot draws use separate fixed streams. Singleton slots are generated for every task and replication, including tasks not selected for conversion. The two positive treatments share those slot draws within a given input row. All six policies then inspect the same fixed hidden realization for a case; policy decisions do not consume that realization stream.

In DSRSE, a surviving task remains compatible with every earlier commitment. Its conditional distribution is updated accordingly; a singleton's remaining slots can have holes. In CDSRSE, acceptance removes other tasks whose original supports intersect the accepted realization, so an uncommitted singleton is still represented by its original support for this deletion rule. The weight, ratio, and adaptive LP policies use the specified mixed interval/singleton probability coefficients. See `src/MixedExperiment.jl` and `src/MixedLP.jl` for the formulas and tests for enumeration checks.

For each of the 36 classes, the reported gap is `100 * (1 - class mean policy reward / class mean full-information optimum)`. Overall gaps average these 36 class gaps equally. Raw rewards in the generated table are averaged separately. Paired comparisons use shared-realization covariance within a treatment. Monte Carlo errors describe simulation uncertainty conditional on this fixed cohort; the release does not claim cross-treatment confidence intervals from unavailable cross-treatment covariance.

## Files and provenance

| Path within `singleton/` | Purpose |
| --- | --- |
| `data/cases.csv` | All 1,080 case records, input and realization hashes, provenance, and exact positive-treatment seeds in `point_seed_exact` |
| `data/task_types.csv` | All 9,400 task rows for the 720 positive-treatment cases, including supports, weights, type flags, and slot probabilities |
| `src/` | Mixed-task probability, policy, LP, input, and run implementations |
| `scripts/` | Run, summarize, inspect, verify, tabulate, and plot commands |
| `test/` | Mathematical, input recovery, checkpoint, and summary checks |
| `results/reference/` | Compact means, covariance matrices, comparisons, gaps, and completeness report |
| `figures/` | Saved final individual and combined figures and pooled plotting values |
| `upstream/` | Frozen 45-file original release, including exact supports, weights, and 0% results |
| `upstream_commit.txt`, `upstream_sha256.json` | Original release commit and frozen-file checksums |
| `Project.toml`, `Manifest.toml` | Reproduction environment |

The frozen original input CSVs define the instances; their weights have round-trip precision. The recorded seeds regenerate realizations for those fixed inputs, not new instances. The simulation source and numerical environment are preserved from the completed study. Large per-replication records and binary checkpoints are regenerated by the run commands rather than distributed. Keep `upstream/` intact: it supplies baseline data and is included in the run signature.

Historical summary serialization rounded 364 `point_seed` fields to floating-point scientific notation. Those reference fields are preserved. Recovery derives the exact unsigned 64-bit seed from the saved row identifier using the frozen implementation and verifies the entire realization-bank hash. `data/cases.csv` adds the exact decimal `point_seed_exact` for all 720 positive-treatment cases; it is blank for 0% controls, which do not use singleton realizations.

See [the validation record](../docs/SINGLETON_VALIDATION.md) for the checks and the distinction between a saved-results audit and a fresh simulation.
