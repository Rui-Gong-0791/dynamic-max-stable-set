# Independent read-only recovery audit of every frozen original instance/bank.
using CSV, DataFrames, Statistics
include(joinpath(@__DIR__, "..", "src", "MixedExperiment.jl"))
const M = MixedExperiment
const E = M.E

@assert VERSION == v"1.11.3"
manifest = CSV.read(joinpath(M.ROOT, "upstream", "data", "instances.csv"), DataFrame; stringtype=String)
reference = CSV.read(joinpath(M.ROOT, "upstream", "results", "reference", "instance_summary.csv"), DataFrame; stringtype=String)
@assert nrow(manifest) == length(unique(manifest.id)) == 360
@assert nrow(reference) == length(unique(reference.id)) == 360
rows = NamedTuple[]
for (j, row) in enumerate(eachrow(manifest))
    @assert row.replications == 1000
    # load_instance validates both the saved supports/weights hash and the full
    # 1,000-replication starts/ends/optima hash, not merely its seed.
    data = E.load_instance(row.id; replications=1000)
    ref = only(eachrow(filter(:id => ==(row.id), reference)))
    @assert data.instance_hash == row.instance_hash
    @assert data.bank_hash == row.bank_hash
    @assert mean(data.optima) == ref.expected_stability
    @assert std(data.optima) / sqrt(1000) == ref.expected_stability_mcse
    p20 = M.point_indices(data.meta, 20)
    p40 = M.point_indices(data.meta, 40)
    @assert issubset(p20, p40)
    @assert count(in(p20), data.idx) == (20length(data.idx) + 50) ÷ 100
    @assert count(in(p40), data.idx) == (40length(data.idx) + 50) ÷ 100
    push!(rows, (id=row.id, replications=1000, instance_hash=data.instance_hash,
        bank_hash=data.bank_hash, expected_stability=mean(data.optima),
        expected_stability_mcse=std(data.optima)/sqrt(1000),
        instance_hash_verified=true, bank_hash_verified=true,
        reference_optimum_moments_verified=true, nested_types_and_counts_verified=true))
    if j % 60 == 0
        println("Verified ", j, "/360 original instances and banks"); flush(stdout)
    end
end
mkpath(joinpath(M.ROOT, "logs"))
CSV.write(joinpath(M.ROOT, "logs", "original_input_verification_rows.csv"), DataFrame(rows))
println("PASS: 360/360 original instances, 360/360 original banks, 360,000 realized optima; Julia ", VERSION)
