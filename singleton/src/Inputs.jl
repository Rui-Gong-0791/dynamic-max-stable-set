const _TABLES=Ref{Any}(nothing)
function input_tables()
    if _TABLES[]===nothing
        dir=joinpath(ROOT,"upstream","data")
        _TABLES[]=(CSV.read(joinpath(dir,"instances.csv"),DataFrame;stringtype=String),
                   CSV.read(joinpath(dir,"task_supports.csv"),DataFrame;stringtype=String))
    end
    _TABLES[]
end
function point_indices(meta,pct)
    @assert pct in (0,20,40,100)
    manifest,tasks=input_tables()
    base=filter(r->r.n_base==meta.n_base && r.m_base==meta.m_base && r.instance_id==meta.instance_id &&
        r.density=="sparse" && r.length=="short",manifest)
    @assert nrow(base)==1
    keep=sort(tasks.base_task[tasks.id.==base.id[1]])
    other=setdiff(collect(1:meta.n_base),keep)
    rng=Xoshiro(seed64("point-types-v1|$(meta.n_base)|$(meta.m_base)|$(meta.instance_id)"))
    keep_order=keep[randperm(rng,length(keep))]
    other_order=other[randperm(rng,length(other))]
    dense_count=(pct*meta.n_base+50)÷100
    sparse_count=(pct*length(keep)+50)÷100
    other_count=dense_count-sparse_count
    @assert 0<=sparse_count<=length(keep) && 0<=other_count<=length(other)
    sort(vcat(keep_order[1:sparse_count],other_order[1:other_count]))
end
function load_case(id,pct;replications=1000)
    base=E.load_instance(id;replications=replications)
    selected=point_indices(base.meta,pct)
    point=BitVector(i in selected for i in base.idx)
    n=length(point);m=base.m;pmf=zeros(n,m)
    for i in 1:n
        if point[i]
            a,d=base.supports[i,1],base.supports[i,4]
            pmf[i,a:d].=1/(d-a+1)
        end
    end
    starts=copy(base.starts);ends=copy(base.ends)
    point_seed=seed64("point-bank-v1|$id")
    rng=Xoshiro(point_seed)
    # Draw for EVERY task even when not converted, so 20/40 share the same slots.
    for rep in 1:replications, i in 1:n
        slot=rand(rng,base.supports[i,1]:base.supports[i,4])
        if point[i];starts[rep,i]=slot;ends[rep,i]=slot;end
    end
    optima=[E.LP.weighted_interval_scheduling(vec(starts[r,:]),vec(ends[r,:]),base.weights) for r in 1:replications]
    pct==0 && @assert starts==base.starts && ends==base.ends && optima==base.optima
    # BitVector serialization can include unstable internal state; hash its values.
    ihash=E.objecthash((base.instance_hash,collect(point),pmf,TYPE_SCHEME,POINT_SCHEME))
    bhash=E.objecthash((starts,ends,optima))
    merge(base,(case_id=case_id(id,pct),nominal_percent=pct,point=point,point_pmf=pmf,
        selected_base_tasks=selected,point_seed=point_seed,
        starts=starts,ends=ends,optima=optima,baseline_instance_hash=base.instance_hash,
        baseline_bank_hash=base.bank_hash,instance_hash=ihash,bank_hash=bhash))
end
function signature()
    paths=sort(filter(p->endswith(p,".jl"),readdir(joinpath(ROOT,"src");join=true)))
    append!(paths,[joinpath(ROOT,"upstream","src",n) for n in sort(readdir(joinpath(ROOT,"upstream","src")))])
    append!(paths,[joinpath(ROOT,"Project.toml"),joinpath(ROOT,"Manifest.toml")])
    E.objecthash((string(VERSION),TYPE_SCHEME,POINT_SCHEME,[(relpath(p,ROOT),E.filehash(p)) for p in paths]))
end
