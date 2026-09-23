"Read one published instance and regenerate its shared, fixed realizations."
function load_instance(id; replications=REPS, data_root=joinpath(ROOT,"data"))
    replications>=2 || error("Use at least two replications to estimate Monte Carlo errors.")
    manifest=CSV.read(joinpath(data_root,"instances.csv"),DataFrame;stringtype=String)
    rows=filter(:id => ==(id),manifest)
    nrow(rows)==1 || error("Unknown or duplicate instance: $id")
    row=only(eachrow(rows))
    tasks=CSV.read(joinpath(data_root,"task_supports.csv"),DataFrame;stringtype=String)
    tasks=sort(filter(:id => ==(id),tasks),:task)
    @assert tasks.task==collect(1:row.n) && all(tasks.m.==row.m)
    sp=Matrix{Int}(tasks[:,[:a,:b,:c,:d]])
    w=Vector{Float64}(tasks.weight); idx=Vector{Int}(tasks.base_task); m=Int(row.m)
    @assert all(isfinite,w) && all(w.>=0)
    @assert all(1<=a<=b<=c<=d<=m for (a,b,c,d) in eachrow(sp))
    instance_hash=objecthash((sp,w,m,idx))
    instance_hash==row.instance_hash || error("Input checksum mismatch for $id")
    rng=Xoshiro(row.seed); starts=zeros(Int,replications,row.n); ends=similar(starts)
    optima=zeros(replications)
    # This draw order is part of the experiment: replication, task, start, end.
    for rep in 1:replications
        for i in eachindex(w)
            starts[rep,i]=rand(rng,sp[i,1]:sp[i,2])
            ends[rep,i]=rand(rng,sp[i,3]:sp[i,4])
        end
        optima[rep]=LP.weighted_interval_scheduling(vec(starts[rep,:]),vec(ends[rep,:]),w)
    end
    bank_hash=objecthash((starts,ends,optima))
    if replications==row.replications
        bank_hash==row.bank_hash || error("Realization checksum mismatch for $id; use Julia 1.11.3.")
    end
    meta=NamedTuple{KEY}(Tuple(getproperty(row,k) for k in KEY))
    (id=String(id),meta=meta,supports=sp,weights=w,m=m,idx=idx,starts=starts,ends=ends,
     optima=optima,seed=row.seed,instance_hash=instance_hash,bank_hash=bank_hash)
end
