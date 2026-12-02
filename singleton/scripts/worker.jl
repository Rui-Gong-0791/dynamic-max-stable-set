using CSV,DataFrames
include(joinpath(@__DIR__,"..","src","MixedExperiment.jl"))
const M=MixedExperiment
VERSION==v"1.11.3" || error("Use Julia 1.11.3")
output,assignments,reps=ARGS[1],ARGS[2],parse(Int,ARGS[3])
for line in eachline(assignments)
    id,pct=split(line,',');p=parse(Int,pct)
    data=M.load_case(id,p;replications=reps)
    M.run_case(data;output_root=output)
end
