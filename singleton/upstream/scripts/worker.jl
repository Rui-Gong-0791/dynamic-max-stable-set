# Internal entry point; run_experiments.jl owns the output-directory lock.
include(joinpath(@__DIR__,"..","src","ExactExperiment.jl"))
const E=ExactExperiment
length(ARGS)==3 || error("Use scripts/run_experiments.jl")
ids=filter(!isempty,readlines(ARGS[1])); reps=parse(Int,ARGS[2]); output=ARGS[3]
for id in ids
    E.run_instance(E.load_instance(id;replications=reps);output_root=output)
end
