# Experiment specification

## Instances

The base `(n,m)` pairs are `(8,12)`, `(10,15)`, `(12,18)`, `(14,21)`, `(16,24)`, `(18,27)`, `(19,29)`, `(20,30)`, and `(40,60)`. Ten base instances per pair each give four variants: dense/short, sparse/short, dense/long, and sparse/long. This gives 36 classes of ten instances and 360 evaluated instances.

For each base task, draw two integers independently and uniformly from `1:m`, and sort them as `a ≤ d`. If `a < d`, draw two integers independently and uniformly from `a:d`, and sort them as `b ≤ c`; if `a = d`, set `b = c = a`. The start and end distributions are independent discrete uniforms on `[a,b]` and `[c,d]`. Draw each weight uniformly from `[0,1)`. All tasks use the interval-task model, including any degenerate deterministic intervals produced by this sampling procedure.

The dense/short variant retains all tasks. The sparse variant retains a uniformly selected subset of `floor(n/2)` base task indices. The same subset and weights are used in the short and long variants. To construct the dense/long supports, let `g = c-b` for each task and set

```
b' = b - ceil(g/2)       c' = c + floor(g/2)
a' = b' - 2(b-a)         d' = c' + 2(d-c).
```

If the minimum new endpoint is below 1 or the maximum exceeds the original horizon, translate every new endpoint by `1 - minimum_endpoint` and set the horizon to `maximum_endpoint - minimum_endpoint + 1`. Otherwise retain the original horizon. Apply this transformation to all dense tasks before selecting the sparse subset. The actual horizon is recorded as `m`; the plotting label uses `n_base,m_base`. The long expected occupied length is twice the short expected occupied length minus one, because slots and interval endpoints are inclusive.

The provided CSV files store the exact selected instances. Reproduction starts from these inputs, avoiding dependence on the order of random calls during instance generation. Weights must not be rounded when editing or converting these files.

## Shared realizations and the expected stability number

For each instance, initialize Julia's `Xoshiro` generator with its saved seed. For each of 1,000 replications, visit tasks in increasing task index and draw the start followed by the end. The draws use the original uniform supports. The resulting intervals are fixed for the entire replication. Each policy starts afresh on the same realization. Future hidden endpoints are available to the simulation environment only, not to the policy's choice function.

For each realization, weighted interval scheduling computes the exact maximum feasible total weight with all intervals known. Intervals sharing an endpoint conflict. The mean of these 1,000 exact realized optima is the **simulated expected stability number**. Thus the optimization for each realization is exact; its expectation is estimated by simulation.

## Exact coefficients

Let `N_s = b-a+1` and `N_e = d-c+1` for the current supports. Start and end probabilities are `1/N_s` and `1/N_e` on their respective supports and zero elsewhere. The occupation probability of slot `k` is

```
P_occ(k) = clamp(k-a+1, 0, N_s) * clamp(d-k+1, 0, N_e) / (N_s*N_e).
```

The expected occupied length is `(c+d-a-b)/2 + 1`. For two distinct tasks, the conflict probability is `1 - Pr(end_i < start_j) - Pr(end_j < start_i)`. Each strict-inequality probability is computed by counting integer pairs in the two uniform supports, then dividing by the number of possible pairs. No estimated probabilities enter the LPs, the weight scores, or the ratio scores.

## Policy decisions and survival

At every step each policy recomputes its scores on the remaining tasks, selects a task with maximum score, commits to it, and receives its revealed interval `[s,e]`. Exact score ties are resolved by the smallest current task index. No rounding or score threshold is used; even when all LP scores are zero, a task is selected.

| Policy | Score for remaining task `i` |
| --- | --- |
| DSRSE ratio | Weight divided by current conditional expected occupied length |
| CDSRSE ratio | Weight divided by original expected occupied length |
| DSRSE weight | Weight minus the sum of remaining other tasks' weights times current conditional conflict probabilities |
| CDSRSE weight | Weight minus the sum of remaining other tasks' weights whose original `[a,d]` intervals intersect task `i`'s original `[a,d]` |
| DSRSE adaptive LP | First-stage variable `x[i,1]` in a newly solved DLP for the remaining tasks |
| CDSRSE adaptive LP | Variable `x[i]` in a newly solved CDLP for the remaining tasks |

For DSRSE the environment deletes tasks whose fixed hidden intervals intersect `[s,e]`. Every surviving task has separated start/end supports and is necessarily on one side of the revealed interval: if `e < b`, replace `a` with `max(a,e+1)`; otherwise survival requires `s > c`, and replace `d` with `min(d,s-1)`. The posterior again factors into uniform start and end distributions on the truncated supports. These exact conditional distributions determine the next coefficients and scores. Intervals are never resampled. Previously accepted intervals are automatically respected.

For CDSRSE the environment deletes each task whose original possible interval `[a,d]` intersects `[s,e]`. Survival adds no information about that task's endpoints, so its original probabilities remain valid. Scores are still recomputed on the reduced task set; in particular, the weight score and LP solution may change even though a surviving task's ratio score is unchanged.

Each policy continues until no tasks remain. The implementation checks the feasibility of every accepted schedule and verifies that its reward does not exceed the exact optimum for that realization.

## LPs and solver

`lp_solution_original_from_bounds` constructs the paper's DLP with `T = min(number_of_remaining_tasks, m)`, nonnegative acceptance variables and start/end slot variables, the linking equalities, slot capacity constraints, and marginal probability constraints. The original slot horizon is retained after deletions. The returned first-stage acceptance vector determines the next DSRSE choice.

`lp_solution_conservative` constructs CDLP with nonnegative `x[i]`, slot constraints `sum_i P_occ[i,k]*x[i] ≤ 1`, and objective `sum_i weight[i]*x[i]`. Every sampled interval task has a mandatory slot, so these constraints imply `x[i] ≤ 1`. It is not necessary to add separate variable upper bounds for these experiment inputs.

Both LPs use JuMP 1.23.6, HiGHS.jl 1.18.2, and HiGHS 1.11.0. Every solve requires `OPTIMAL` termination. Settings are:

| Setting | Value |
| --- | --- |
| Arithmetic | Float64 |
| Primal feasibility tolerance | `1e-7` |
| Dual feasibility tolerance | `1e-7` |
| IPM optimality tolerance | `1e-8` |
| Solver algorithm | `choose` |
| Solver random seed | `0` |
| Solver threads | `1` |

The IPM tolerance applies when an interior-point algorithm is used; `choose` may select another algorithm. These are numerical stopping settings, not a claim of exact rational LP solutions. The initial LP solution is computed once per instance and reused at the first decision of its replications. Every subsequent decision solves the remaining LP with the same settings. Stage variables can have multiple optimal solutions; the code uses the returned first-stage vector and does not apply a secondary objective to select among them.

The initial DLP and CDLP objective values are recorded as static comparison values. The pessimistic value is obtained by weighted interval scheduling on the deterministic intervals `[a,d]`. Auxiliary values `mu_pes_bound`, `alpha_pes_over_pstar`, `dual1`, and `dual2` are also included in the tables but are not curves in the eight figures.

## Aggregation and files

`instance_summary.csv` has one row per instance. Policy columns and `expected_stability` are means over its replications; their `_mcse` columns are sample standard deviation divided by the square root of the number of replications. Static bound columns are not simulation averages. Runtime columns are descriptive and are excluded from numerical reproduction comparisons.

`class_summary.csv` first averages the ten instance means and bounds in a class. Each `_over_expected_stability` column divides that average by the class average of the simulated expected stability number. This is a ratio of class averages, not an average of per-instance ratios. The horizontal dashed line in each figure is therefore 1.

`gap_summary.csv` reports the signed and absolute percentage gaps from that common class value, averaged with equal weight over the 36 classes. `secondary_cdlp_gaps.csv` reports the separately defined CDSRSE policy gaps relative to CDLP. These are different denominators.

`paired_policy_comparisons.csv` reports within-class differences for all 15 pairs of policies, paired Monte Carlo standard errors, and approximate 95% intervals. The same realizations are used for both sides of each comparison. Errors for normalized quantities use the delta method and retain covariance with the simulated expected stability number. Monte Carlo errors are conditional on the supplied instances; they do not estimate variability over newly generated instances.

For `K` instances and `R` replications, the variance estimate of a class mean is `sum_j sample_variance_j/R/K²`. For a ratio `v/b`, apply this expression to `policy_reward - (v/b)*realized_optimum`, then divide the resulting standard error by `b`. Pairwise comparisons apply the same calculation to differences of rewards.

`instance_moments.csv` supplies compact sample covariances so that these errors can be checked without individual evaluation records. Columns `cov_i_j` index the seven quantities in this order: realized optimum, DSRSE ratio, DSRSE weight, DSRSE adaptive LP, CDSRSE ratio, CDSRSE weight, CDSRSE adaptive LP. Only the upper triangle is stored; the matrix is symmetric. These are sample covariances of individual replications, before division by the replication count.

`instances.csv` records the evaluation seed and SHA-256 checksums of the instance and shared realizations, including their exact realized optima. These checksums use Julia 1.11.3 serialization and are verified before evaluation. `task_supports.csv` maps each remaining task index to its base task index and stores `a,b,c,d,weight,m`.

Run outputs, progress files, and binary checkpoints are written under `runs/`, which is excluded from Git. A checkpoint is reused only if its inputs, target replication count, Julia version, dependency environment, and numerical source hashes match the current run.
