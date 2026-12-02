function input_record(data)
    merge((id=data.id,case_id=data.case_id),data.meta,
        (nominal_percent=data.nominal_percent,singleton_count=count(data.point),
         realized_percent=100count(data.point)/length(data.weights),n=length(data.weights),m=data.m,
         replications=length(data.optima),seed=data.seed,point_seed=string(data.point_seed),
         instance_hash=data.instance_hash,bank_hash=data.bank_hash,
         baseline_instance_hash=data.baseline_instance_hash,baseline_bank_hash=data.baseline_bank_hash))
end
function export_case(cp,output)
    @assert cp.done==cp.target && all(isfinite,cp.rewards)
    vals=NamedTuple{METHODS}(Tuple(mean(cp.rewards[:,j]) for j in 1:6))
    errors=NamedTuple{Tuple(Symbol(s,"_mcse") for s in METHODS)}(Tuple(std(cp.rewards[:,j])/sqrt(cp.target) for j in 1:6))
    record=merge(cp.input,(source="evaluated",expected_stability=mean(cp.optima),
        expected_stability_mcse=std(cp.optima)/sqrt(cp.target)),vals,errors,
        (alpha_pes=cp.alpha_pes,dlp=cp.dlp,cdlp=cp.cdlp,
         ds_adaptive_lp_solves=sum(cp.solves[:,3]),cd_adaptive_lp_solves=sum(cp.solves[:,6]),
         total_policy_seconds=sum(cp.policy_seconds),static_dlp_seconds=cp.static_seconds[1],
         static_cdlp_seconds=cp.static_seconds[2],code_hash=cp.code_hash))
    C=cov(hcat(cp.optima,cp.rewards));indices=[(i,j) for i in 1:7 for j in i:7]
    moments=merge((id=cp.input.id,case_id=cp.id,nominal_percent=cp.input.nominal_percent,replications=cp.target),
        NamedTuple{Tuple(Symbol("cov_",i,"_",j) for (i,j) in indices)}(Tuple(C[i,j] for (i,j) in indices)))
    path=joinpath(output,"cases",cp.id);mkpath(path)
    E.atomiccsv(joinpath(path,"instance_summary.csv"),DataFrame([record]))
    E.atomiccsv(joinpath(path,"instance_moments.csv"),DataFrame([moments]))
end
function run_case(data;output_root,limit=length(data.optima))
    target=length(data.optima);@assert 0<=limit<=target
    id=data.case_id;hash=signature()
    for dir in ("checkpoints","progress","inputs");mkpath(joinpath(output_root,dir));end
    path=joinpath(output_root,"checkpoints",id*".jls")
    sp=data.supports;w=data.weights;m=data.m;point=data.point;pmf=data.point_pmf
    po=coefficients(sp,m,point,pmf)[3]
    cp=if isfile(path)
        c=deserialize(path)
        c.input.instance_hash==data.instance_hash && c.input.bank_hash==data.bank_hash &&
            c.code_hash==hash && c.target==target || error("Stale checkpoint: $id; use a new output directory")
        @assert c.done<=limit
        c
    else
        t0=time();dlp,ds=mixed_solve_ds(sp,w,m,point,pmf);t1=time()
        cdlp,cd=mixed_solve_cd(po,w,point);t2=time()
        interval_ids=findall(.!point)
        pes=E.LP.weighted_interval_scheduling(sp[interval_ids,1],sp[interval_ids,4],w[interval_ids])
        @assert pes<=cdlp+1e-6 && cdlp<=dlp+1e-6
        (id=id,input=input_record(data),code_hash=hash,target=target,done=0,
         dlp=dlp,cdlp=cdlp,alpha_pes=pes,ds_scores=ds,cd_scores=cd,
         static_seconds=[t1-t0,t2-t1],policy_seconds=zeros(6),rewards=fill(NaN,target,6),
         solves=zeros(Int,target,6),traces=fill("",target,6),optima=data.optima,
         starts=data.starts,ends=data.ends,point=point,point_pmf=pmf,
         created_at=string(now()),updated_at=string(now()))
    end
    tasks=[(case_id=id,id=data.id,task=i,base_task=data.idx[i],
        point=data.point[i],a=sp[i,1],b=sp[i,2],c=sp[i,3],d=sp[i,4],weight=w[i],m=m,
        point_probability=data.point[i] ? 1/(sp[i,4]-sp[i,1]+1) : 0.) for i in eachindex(w)]
    E.atomiccsv(joinpath(output_root,"inputs",id*".csv"),DataFrame(tasks))
    function save(c)
        E.atomicserialize(path,c)
        E.atomiccsv(joinpath(output_root,"progress",id*".csv"),DataFrame([(case_id=id,
            id=data.id,nominal_percent=data.nominal_percent,replications=c.done,target=target,
            total_policy_seconds=sum(c.policy_seconds),updated_at=c.updated_at)]))
    end
    save(cp)
    for rep in cp.done+1:limit
        starts=vec(data.starts[rep,:]);ends=vec(data.ends[rep,:])
        for (j,method) in enumerate(METHODS)
            cache=j==3 ? cp.ds_scores : j==6 ? cp.cd_scores : nothing
            t0=time_ns();res=evaluate(method,sp,w,m,starts,ends,point,pmf,cache)
            cp.policy_seconds[j]+=(time_ns()-t0)/1e9
            @assert 0<=res.reward<=data.optima[rep]+1e-9
            @assert j in (3,6) ? res.cache_hits==1 && res.solves==length(res.accepted)-1 :
                res.cache_hits==0 && res.solves==0
            cp.rewards[rep,j]=res.reward;cp.solves[rep,j]=res.solves
            cp.traces[rep,j]=join(res.accepted,";")
        end
        cp=merge(cp,(done=rep,updated_at=string(now())))
        if rep%10==0 || rep==limit
            save(cp)
            println(now()," ",id," ",rep,"/",target," seconds=",round(sum(cp.policy_seconds);digits=2));flush(stdout)
        end
    end
    cp.done==target && export_case(cp,output_root)
    cp
end
"Combine completed case tables; the published 0% cohort is imported only for a full 1000-rep run."
function export_results(output;import_baseline=false,selected_ids=nothing)
    parts=DataFrame[];moments=DataFrame[]
    cases=joinpath(output,"cases")
    if isdir(cases)
        for dir in sort(readdir(cases;join=true))
            isdir(dir) || continue
            p=joinpath(dir,"instance_summary.csv");q=joinpath(dir,"instance_moments.csv")
            isfile(p) && isfile(q) || continue
            push!(parts,CSV.read(p,DataFrame));push!(moments,CSV.read(q,DataFrame))
        end
    end
    if import_baseline
        dir=joinpath(ROOT,"upstream","results","reference")
        reference=CSV.read(joinpath(dir,"instance_summary.csv"),DataFrame;stringtype=String)
        covs=CSV.read(joinpath(dir,"instance_moments.csv"),DataFrame;stringtype=String)
        manifest=input_tables()[1]
        rows=NamedTuple[];mr=NamedTuple[]
        for row in eachrow(reference)
            selected_ids!==nothing && !(row.id in selected_ids) && continue
            meta=only(eachrow(filter(:id=>==(row.id),manifest)))
            @assert row.replications==1000
            push!(rows,merge(NamedTuple(row),(case_id=case_id(row.id,0),nominal_percent=0,
                singleton_count=0,realized_percent=0.,source="reference",
                instance_hash=meta.instance_hash,bank_hash=meta.bank_hash,seed=meta.seed,
                baseline_instance_hash=meta.instance_hash,baseline_bank_hash=meta.bank_hash,
                point_seed=string(seed64("point-bank-v1|$(row.id)")),code_hash="upstream-ed211bf")))
            cr=only(eachrow(filter(:id=>==(row.id),covs)))
            push!(mr,merge(NamedTuple(cr),(case_id=case_id(row.id,0),nominal_percent=0)))
        end
        push!(parts,DataFrame(rows));push!(moments,DataFrame(mr))
    end
    isempty(parts) && return 0
    df=sort(vcat(parts...;cols=:union),[:nominal_percent,:n_base,:m_base,:instance_id,:length,:density])
    mf=sort(vcat(moments...;cols=:union),[:nominal_percent,:id])
    @assert length(unique(df.case_id))==nrow(df)==nrow(mf)
    E.atomiccsv(joinpath(output,"instance_summary.csv"),df)
    E.atomiccsv(joinpath(output,"instance_moments.csv"),mf)
    nrow(df)
end
