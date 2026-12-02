using CSV,DataFrames,TOML,Dates,Serialization
include(joinpath(@__DIR__,"..","src","MixedExperiment.jl"))
const M=MixedExperiment
function main(args)
    if "--help" in args
        println("--suite pilot|full --replications N --workers N --output PATH --ids comma-separated --percentages 20,40 --export-only true")
        return
    end
    VERSION==v"1.11.3" || error("Use Julia 1.11.3")
    iseven(length(args)) || error("Options need values")
    opts=Dict(args[i]=>args[i+1] for i in 1:2:length(args))
    allowed=("--suite","--replications","--workers","--output","--ids","--percentages","--export-only")
    @assert all(k in allowed for k in keys(opts))
    suite=get(opts,"--suite","pilot");@assert suite in ("pilot","full")
    reps=parse(Int,get(opts,"--replications",suite=="full" ? "1000" : "20"))
    workers=parse(Int,get(opts,"--workers","4"));@assert reps>=2 && workers>=1
    output=abspath(get(opts,"--output",joinpath(M.ROOT,"runs",suite)))
    @assert !startswith(output,joinpath(M.ROOT,"upstream"))
    manifest=M.input_tables()[1]
    ids=haskey(opts,"--ids") ? split(opts["--ids"],',') : suite=="full" ? manifest.id :
        manifest.id[(manifest.instance_id.==1).&(manifest.n_base .∈ Ref((8,20,40)))]
    @assert !isempty(ids) && length(unique(ids))==length(ids) && all(id in manifest.id for id in ids)
    percentages=parse.(Int,split(get(opts,"--percentages",suite=="full" ? "20,40" : "0,20,40"),','))
    @assert all(p in M.PERCENTAGES for p in percentages) && length(unique(percentages))==length(percentages)
    import0=suite=="full" && !(0 in percentages)
    import0 && @assert reps==1000
    if get(opts,"--export-only","false")=="true"
        println("Exported cases: ",M.export_results(output;import_baseline=import0,selected_ids=ids));return
    end
    mkpath(output)
    settings=Dict("suite"=>suite,"replications"=>reps,"ids"=>String.(ids),"percentages"=>percentages,
        "import_baseline"=>import0,"code_hash"=>M.signature())
    config=joinpath(output,"settings.toml")
    if isfile(config)
        TOML.parsefile(config)==settings || error("Settings/source changed; choose a new output directory")
    else
        open(io->TOML.print(io,settings),config,"w")
    end
    lock=joinpath(output,".running");isdir(lock) && error("Run lock exists; check the owner before resuming: $lock")
    mkdir(lock);write(joinpath(lock,"owner.txt"),"pid=$(getpid())\nstarted=$(now())\n")
    processes=Base.Process[]
    try
        assignments=[String[] for _ in 1:workers];loads=zeros(workers)
        selected=filter(r->r.id in ids,manifest)
        cases=[(id=r.id,p=p,cost=r.n^3*r.m) for r in eachrow(selected) for p in percentages]
        sort!(cases;by=x->-x.cost)
        for c in cases
            checkpoint=joinpath(output,"checkpoints",M.case_id(c.id,c.p)*".jls")
            if isfile(checkpoint)
                cp=deserialize(checkpoint)
                @assert cp.code_hash==M.signature() && cp.target==reps
                if cp.done==reps;M.export_case(cp,output);continue;end
            end
            worker=argmin(loads);push!(assignments[worker],"$(c.id),$(c.p)");loads[worker]+=c.cost
        end
        mkpath(joinpath(output,"logs"))
        println("START ",suite,": ",length(ids)," base rows x ",length(percentages)," fractions x ",reps," realizations x 6 policies; ",workers," workers");flush(stdout)
        for worker in 1:workers
            isempty(assignments[worker]) && continue
            path=joinpath(output,"logs","worker_$(worker)_cases.txt")
            write(path,join(assignments[worker],"\n")*"\n")
            cmd=`$(Base.julia_cmd()) --project=$(M.ROOT) --startup-file=no --threads=1 $(joinpath(@__DIR__,"worker.jl")) $output $path $reps`
            open(joinpath(output,"logs","worker_$(worker).log"),"a") do io
                push!(processes,run(pipeline(cmd;stdout=io,stderr=io);wait=false))
            end
        end
        while any(process_running,processes)
            any(p->process_exited(p) && !success(p),processes) && error("A worker failed; inspect logs")
            sleep(0.5)
        end
        all(success,processes) || error("Worker failed")
        count=M.export_results(output;import_baseline=import0,selected_ids=ids)
        @assert count==length(ids)*(length(percentages)+Int(import0))
        summary=joinpath(@__DIR__,"summarize.py")
        flags=suite=="pilot" ? ["--pilot"] : String[]
        run(`python3 $summary --directory $output $flags`)
        write(joinpath(output,"COMPLETED.txt"),"Completed $count instance-fraction cases, $(length(cases)*reps*6) new policy evaluations.\n")
        println("COMPLETED ",output," cases=",count)
    finally
        for p in processes
            if process_running(p);kill(p);end
            wait(p)
        end
        rm(lock;recursive=true)
    end
end
main(ARGS)
