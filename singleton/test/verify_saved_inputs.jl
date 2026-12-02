# Recover every published singleton case, including the reused 0% controls.
# This audits complete realization-bank hashes, not just random seeds. No policy
# evaluation is run and neither saved inputs nor reference results are modified.
using CSV, DataFrames, Statistics
include(joinpath(@__DIR__, "..", "src", "MixedExperiment.jl"))
const M = MixedExperiment

@assert VERSION == v"1.11.3" "Recovery requires the published Julia 1.11.3 runtime"
read_table(path) = CSV.read(path, DataFrame; stringtype=String,
    types=Dict(:seed => String, :point_seed => String, :point_seed_exact => String),
    validate=false)
function main()
    cases = read_table(joinpath(M.ROOT, "data", "cases.csv"))
    reference = read_table(joinpath(M.ROOT, "results", "reference", "instance_summary.csv"))
    tasks = CSV.read(joinpath(M.ROOT, "data", "task_types.csv"), DataFrame; stringtype=String)
    @assert nrow(cases) == length(unique(cases.case_id)) == 1080
    @assert nrow(reference) == length(unique(reference.case_id)) == 1080
    @assert Set(cases.case_id) == Set(reference.case_id)
    @assert Set(cases.nominal_percent) == Set((0, 20, 40))
    @assert all(count(==(p), cases.nominal_percent) == 360 for p in (0, 20, 40))
    @assert all(row.replications == 1000 for row in eachrow(cases))
    @assert length(unique(cases.id)) == 360
    @assert nrow(tasks) == 9400
    @assert length(unique(zip(tasks.case_id, tasks.task))) == nrow(tasks)
    @assert Set(tasks.case_id) == Set(cases.case_id[cases.nominal_percent .> 0])

    refs = Dict(row.case_id => row for row in eachrow(reference))
    task_groups = Dict(group.case_id[1] => sort(DataFrame(group), :task)
        for group in groupby(tasks, :case_id))
    code_hash = M.signature()
    rows = NamedTuple[]
    verified_task_rows = 0
    rounded_seed_rows = 0
    verified_baselines = Set{String}()
    # CSV float serialization may change a last bit. This is a numerical round-trip
    # tolerance (about 2e-15), not a Monte Carlo statistical tolerance.
    same_float(a, b) = isapprox(a, b; atol=8eps(Float64), rtol=8eps(Float64))

    for (j, row) in enumerate(eachrow(cases))
        ref = refs[row.case_id]
        for name in propertynames(cases)
            name == :point_seed_exact && continue
            @assert isequal(row[name], ref[name]) "Case/reference metadata mismatch: $(row.case_id), $name"
        end
        p = row.nominal_percent
        data = M.load_case(row.id, p; replications=1000)
        @assert data.case_id == row.case_id
        @assert length(data.weights) == row.n && data.m == row.m
        @assert all(getproperty(data.meta, key) == row[key] for key in M.KEY)
        @assert string(data.seed) == row.seed
        exact_saved_seed = tryparse(UInt64, row.point_seed)
        if exact_saved_seed === nothing
            # Historical summary CSVs converted some UInt64 seeds to Float64. The
            # seed is derived anew from the documented ID hash, and the entire bank
            # is verified below; a rounded summary seed is never used for recovery.
            @assert parse(Float64, row.point_seed) == Float64(data.point_seed)
            rounded_seed_rows += 1
        else
            @assert exact_saved_seed == data.point_seed
        end
        @assert data.baseline_instance_hash == row.baseline_instance_hash
        @assert data.baseline_bank_hash == row.baseline_bank_hash
        push!(verified_baselines, row.id)
        @assert count(data.point) == row.singleton_count == (p * row.n + 50) ÷ 100
        @assert same_float(100count(data.point) / row.n, row.realized_percent)
        @assert size(data.starts) == size(data.ends) == (1000, row.n)
        @assert length(data.optima) == 1000 && all(isfinite, data.optima)
        @assert all(data.starts .<= data.ends)
        @assert all(data.starts[:, data.point] .== data.ends[:, data.point])
        @assert issubset(M.point_indices(data.meta, 20), M.point_indices(data.meta, 40))

        if p == 0
            # Published controls retain the upstream instance hash. load_case also
            # computes a mixed-model hash, which is intentionally not this hash.
            @assert row.source == "reference" && row.code_hash == "upstream-ed211bf"
            @assert ismissing(row.point_seed_exact)
            @assert row.instance_hash == data.baseline_instance_hash
            @assert row.bank_hash == data.baseline_bank_hash == data.bank_hash
            @assert !any(data.point) && all(iszero, data.point_pmf)
        else
            @assert row.source == "evaluated" && row.code_hash == code_hash
            @assert row.point_seed_exact == string(data.point_seed)
            @assert row.instance_hash == data.instance_hash
            @assert row.bank_hash == data.bank_hash
            saved = task_groups[row.case_id]
            @assert nrow(saved) == row.n && saved.task == collect(1:row.n)
            @assert all(saved.id .== row.id) && all(saved.m .== row.m)
            @assert saved.base_task == data.idx && saved.point == data.point
            @assert Matrix{Int}(saved[:, [:a, :b, :c, :d]]) == data.supports
            @assert saved.weight == data.weights
            for task in eachrow(saved)
                expected = task.point ? 1 / (task.d - task.a + 1) : 0.0
                @assert task.point_probability == expected
                for slot in 1:row.m
                    probability = task.point && task.a <= slot <= task.d ? expected : 0.0
                    @assert data.point_pmf[task.task, slot] == probability
                end
            end
            verified_task_rows += nrow(saved)
        end
        optimum = mean(data.optima)
        mcse = std(data.optima) / sqrt(1000)
        @assert same_float(optimum, ref.expected_stability) "Optimum mean mismatch: $(row.case_id)"
        @assert same_float(mcse, ref.expected_stability_mcse) "Optimum MCSE mismatch: $(row.case_id)"
        push!(rows, (case_id=row.case_id, nominal_percent=p, replications=1000,
            instance_hash=row.instance_hash, bank_hash=data.bank_hash,
            baseline_instance_hash=data.baseline_instance_hash,
            baseline_bank_hash=data.baseline_bank_hash,
            recovered_point_seed=string(data.point_seed),
            historical_seed_rounded=exact_saved_seed === nothing,
            saved_task_rows=p == 0 ? 0 : row.n,
            expected_stability=optimum, expected_stability_mcse=mcse,
            input_and_bank_hashes_verified=true, saved_optimum_moments_verified=true))
        if j % 120 == 0
            println("Verified ", j, "/1080 saved cases"); flush(stdout)
        end
    end

    @assert length(verified_baselines) == 360 && verified_task_rows == 9400
    report = isempty(ARGS) ? joinpath(M.ROOT, "runs", "release-validation",
        "saved_input_verification_rows.csv") : abspath(only(ARGS))
    mkpath(dirname(report))
    CSV.write(report, DataFrame(rows))
    println("PASS: 1080 cases (360 controls, 720 singleton cases), 360 original instance/bank pairs, ",
        "9400 saved task rows, 1080 full realization banks, 1,080,000 realized optima; Julia ", VERSION)
    println("Report: ", report)
    println("Historical rounded seed fields: ", rounded_seed_rows,
        "; recovered from the ID hash and verified by full bank hashes")
end
main()
