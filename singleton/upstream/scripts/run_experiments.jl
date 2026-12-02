#!/usr/bin/env julia
using CSV, DataFrames, TOML, Dates
include(joinpath(@__DIR__,"..","src","ExactExperiment.jl"))
const E=ExactExperiment

function main(args)
    if "--help" in args
        println("""
        julia --project=. scripts/run_experiments.jl [options]
          --suite smoke|full     Four small instances or all 360 (default: smoke)
          --replications N       Default: 20 for smoke, 1000 for full
          --workers N            Concurrent Julia processes (default: 1)
          --output DIRECTORY     Default: runs/smoke or runs/full
          --ids ID,ID,...        Explicit subset, overriding --suite selection
        Repeating an identical command resumes completed checkpoints.
        """)
        return
    end
    VERSION==v"1.11.3" || error("Use Julia 1.11.3 to reproduce the saved random streams and LP settings.")
    iseven(length(args)) || error("Each option requires a value; see --help.")
    options=Dict(args[i]=>args[i+1] for i in 1:2:length(args))
    allowed=("--suite","--replications","--workers","--output","--ids")
    all(k in allowed for k in keys(options)) || error("Unknown option; see --help.")
    suite=get(options,"--suite","smoke")
    suite in ("smoke","full") || error("Unknown suite")
    reps=parse(Int,get(options,"--replications",suite=="full" ? "1000" : "20"))
    jobs=parse(Int,get(options,"--workers","1"))
    reps>=2 && jobs>=1 || error("Use at least 2 replications and 1 worker.")
    output=abspath(get(options,"--output",joinpath(E.ROOT,"runs",suite)))
    protected=[joinpath(E.ROOT,d) for d in ("data","results","figures","src","scripts","test")]
    any(p->output==p || startswith(output,p*string(Base.Filesystem.path_separator)),protected) &&
        error("Choose a run directory outside the published inputs, code and reference results.")
    manifest=CSV.read(joinpath(E.ROOT,"data","instances.csv"),DataFrame;stringtype=String)
    ids=if haskey(options,"--ids")
        split(options["--ids"],",")
    elseif suite=="smoke"
        manifest.id[(manifest.n_base.==8).&(manifest.instance_id.==1)]
    else
        manifest.id
    end
    !isempty(ids) && length(unique(ids))==length(ids) || error("Instance IDs must be nonempty and unique.")
    all(id in manifest.id for id in ids) || error("Unknown instance ID")
    selected=manifest[[only(findall(==(id),manifest.id)) for id in ids],:]
    mkpath(output)
    lock=joinpath(output,".running")
    try
        mkdir(lock)
    catch
        error("Run directory is locked. If a previous process was killed, confirm it has stopped, then remove $lock.")
    end
    processes=Base.Process[]
    try
        settings=Dict("replications"=>reps,"ids"=>String.(ids),"code_sha256"=>E.signature())
        settings_path=joinpath(output,"settings.toml")
        if isfile(settings_path)
            TOML.parsefile(settings_path)==settings || error("Run settings changed; use a different output directory.")
        else
            open(io->TOML.print(io,settings),settings_path,"w")
        end
        E.atomiccsv(joinpath(output,"instances.csv"),selected)
        println("Evaluating ",length(ids)," instances × ",reps," realizations × 6 policies.")
        if jobs==1
            for id in ids
                E.run_instance(E.load_instance(id;replications=reps);output_root=output)
            end
        else
            # Assign whole instances to independent processes; no communication server is needed.
            # Larger LPs are assigned first to balance work. Seeds do not depend on assignment.
            jobs=min(jobs,length(ids)); assignments=[String[] for _ in 1:jobs]; loads=zeros(jobs)
            for row in eachrow(sort(selected,[:n,:m];rev=true))
                worker=argmin(loads)
                push!(assignments[worker],row.id); loads[worker]+=row.n^3*row.m
            end
            mkpath(joinpath(output,"logs"))
            for worker in 1:jobs
                assignment=joinpath(output,"logs","worker_$(worker)_ids.txt")
                write(assignment,join(assignments[worker],"\n")*"\n")
                command=`$(Base.julia_cmd()) --project=$(E.ROOT) --startup-file=no --threads=1 $(joinpath(@__DIR__,"worker.jl")) $assignment $reps $output`
                open(joinpath(output,"logs","worker_$(worker).log"),"a") do log
                    push!(processes,run(pipeline(command;stdout=log,stderr=log);wait=false))
                end
            end
            println("Worker progress is recorded in ",joinpath(output,"logs")); flush(stdout)
            while any(process_running,processes)
                any(p->process_exited(p) && !success(p),processes) && error("A worker failed; inspect its log and resume after resolving the error.")
                sleep(0.2)
            end
            all(success,processes) || error("A worker failed; inspect its log.")
        end
        E.summarize(output,selected;replications=reps)
        write(joinpath(output,"COMPLETED.txt"),"Completed $(length(ids)) instances, $(length(ids)*reps*6) policy evaluations.\n")
        println("Completed. Compact tables: ",output)
    finally
        for process in processes
            process_running(process) && kill(process)
            wait(process)
        end
        rm(lock;recursive=true)
    end
end
main(ARGS)
