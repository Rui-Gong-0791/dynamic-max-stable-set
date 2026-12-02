"Evaluate all six policies, with atomic checkpoints and strict resume checks."
function run_instance(data; output_root, limit=length(data.optima))
    target=length(data.optima)
    0<=limit<=target || error("Invalid stopping point")
    id=data.id; code_hash=signature()
    input_hash=objecthash((data.instance_hash,data.seed,data.bank_hash,target))
    for dir in ("checkpoints","progress"); mkpath(joinpath(output_root,dir)); end
    path=joinpath(output_root,"checkpoints",id*".jls")
    sp=data.supports; w=data.weights; m=data.m; po=coefficients(sp,m)[3]
    cp=if isfile(path)
        c=deserialize(path)
        c.input_hash==input_hash && c.code_hash==code_hash && c.target==target ||
            error("Checkpoint settings, code, or inputs changed; use a new output directory.")
        c.done<=limit || error("Checkpoint already exceeds the requested stopping point.")
        c
    else
        t0=time(); dlp,ds_scores=solve_ds(sp,w,m); cd_start=time()
        cdlp,cd_scores=solve_cd(po,w); stop=time()
        pes=LP.weighted_interval_scheduling(sp[:,1],sp[:,4],w)
        @assert pes<=cdlp+1e-6 && cdlp<=dlp+1e-6
        aux=auxiliary_bounds(sp,w,m,po,pes)
        (id=id,input_hash=input_hash,code_hash=code_hash,target=target,done=0,meta=data.meta,
         dlp=dlp,cdlp=cdlp,alpha_pes=pes,aux=aux,ds_scores=ds_scores,cd_scores=cd_scores,
         static_seconds=[cd_start-t0,stop-cd_start],policy_seconds=zeros(6),
         rewards=fill(NaN,target,6),counts=zeros(Int,target,6),solves=zeros(Int,target,6),
         traces=fill("",target,6),optima=data.optima,seed=data.seed,bank_hash=data.bank_hash,
         created_at=string(now()),updated_at=string(now()))
    end
    function save(c)
        atomicserialize(path,c)
        atomiccsv(joinpath(output_root,"progress",id*".csv"),DataFrame([(id=id,replications=c.done,
            target=target,updated_at=c.updated_at,policy_seconds=sum(c.policy_seconds))]))
    end
    save(cp)
    for rep in cp.done+1:limit
        starts=vec(data.starts[rep,:]); ends=vec(data.ends[rep,:])
        for (j,method) in enumerate(METHODS)
            cache=j==3 ? cp.ds_scores : j==6 ? cp.cd_scores : nothing
            t0=time_ns(); res=evaluate(method,sp,w,m,starts,ends,po,cache)
            cp.policy_seconds[j]+=(time_ns()-t0)/1e9
            @assert -1e-12<=res.reward<=data.optima[rep]+1e-9
            @assert j in (3,6) ? res.cache_hits==1 && res.solves==length(res.accepted)-1 :
                res.cache_hits==0 && res.solves==0
            cp.rewards[rep,j]=res.reward; cp.counts[rep,j]=length(res.accepted)
            cp.solves[rep,j]=res.solves; cp.traces[rep,j]=join(res.accepted,";")
        end
        cp=merge(cp,(done=rep,updated_at=string(now())))
        if rep%10==0 || rep==limit; save(cp); end
        if rep%100==0 || rep==limit
            println(now()," ",id," ",rep,"/",target); flush(stdout)
        end
    end
    cp
end
