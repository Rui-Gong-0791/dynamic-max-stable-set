const BOUNDS=(:alpha_pes,:dlp,:cdlp,:mu_pes_bound,:alpha_pes_over_pstar,:dual1,:dual2)
bound(cp,s)=s in (:alpha_pes,:dlp,:cdlp) ? getproperty(cp,s) : getproperty(cp.aux,s)

"Compact paired sample covariances: optimum first, then METHODS in their declared order."
function moment_row(cp)
    covariance=cov(hcat(cp.optima,cp.rewards))
    indices=[(i,j) for i in 1:7 for j in i:7]
    names=Tuple(Symbol("cov_",i,"_",j) for (i,j) in indices)
    merge((id=cp.id,replications=cp.target),
        NamedTuple{names}(Tuple(covariance[i,j] for (i,j) in indices)))
end

function summarize(output_root, manifest; replications=REPS)
instances=NamedTuple[]; classes=NamedTuple[]; pairs=NamedTuple[]; moments=NamedTuple[]
for group in groupby(manifest,[:n_base,:m_base,:density,:length,:weight_mode,:dist_type])
    cps=map(eachrow(group)) do row
        id=String(row.id); cp=deserialize(joinpath(output_root,"checkpoints",id*".jls"))
        @assert cp.done==cp.target==replications && cp.code_hash==signature()
        @assert cp.seed==row.seed
        if replications==row.replications; @assert cp.bank_hash==row.bank_hash; end
        @assert all(isfinite,cp.rewards) && all(cp.rewards .<= cp.optima .+ 1e-9)
        push!(moments,moment_row(cp))
        vals=NamedTuple{METHODS}(Tuple(mean(cp.rewards[:,j]) for j in 1:6))
        errors=NamedTuple{Tuple(Symbol(s,"_mcse") for s in METHODS)}(Tuple(std(cp.rewards[:,j])/sqrt(replications) for j in 1:6))
        bounds=NamedTuple{BOUNDS}(Tuple(bound(cp,s) for s in BOUNDS))
        push!(instances,merge((id=id,),cp.meta,(n=row.n,m=row.m,replications=replications,
          expected_stability=mean(cp.optima),expected_stability_mcse=std(cp.optima)/sqrt(replications)),vals,errors,bounds,
          (ds_adaptive_lp_solves=sum(cp.solves[:,3]),cd_adaptive_lp_solves=sum(cp.solves[:,6]),
           ds_initial_cache_hits=replications,cd_initial_cache_hits=replications,
           static_dlp_seconds=cp.static_seconds[1],static_cdlp_seconds=cp.static_seconds[2],
           total_policy_seconds=sum(cp.policy_seconds))))
        cp
    end
    K=length(cps)
    b=mean(mean(cp.optima) for cp in cps)
    bse=sqrt(sum(var(cp.optima)/replications for cp in cps))/K
    vals=Dict{Symbol,Float64}()
    for (j,s) in enumerate(METHODS)
        v=mean(mean(cp.rewards[:,j]) for cp in cps); ratio=v/b
        vals[s]=v; vals[Symbol(s,"_over_expected_stability")]=ratio
        vals[Symbol(s,"_mcse")]=sqrt(sum(var(cp.rewards[:,j])/replications for cp in cps))/K
        # Delta-method MCSE retains within-replication covariance with the expected_stability.
        vals[Symbol(s,"_ratio_mcse")]=sqrt(sum(var(cp.rewards[:,j].-ratio.*cp.optima)/replications for cp in cps))/(K*b)
    end
    for s in BOUNDS
        v=mean(bound(cp,s) for cp in cps)
        vals[s]=v; vals[Symbol(s,"_over_expected_stability")]=v/b
        vals[Symbol(s,"_ratio_mcse")]=(v/b)*bse/b
    end
    meta=(n_base=group.n_base[1],m_base=group.m_base[1],density=String(group.density[1]),
          length=String(group.length[1]),weight_mode=String(group.weight_mode[1]),dist_type=String(group.dist_type[1]))
    keys_sorted=sort(collect(keys(vals));by=string)
    push!(classes,merge(meta,(instances=K,replications_per_instance=replications,expected_stability=b,expected_stability_mcse=bse),
         NamedTuple{Tuple(keys_sorted)}(Tuple(vals[s] for s in keys_sorted))))
    for j in 1:5, k in j+1:6
        delta=mean(mean(cp.rewards[:,j].-cp.rewards[:,k]) for cp in cps)
        se=sqrt(sum(var(cp.rewards[:,j].-cp.rewards[:,k])/replications for cp in cps))/K
        normalized=delta/b
        rse=sqrt(sum(var(cp.rewards[:,j].-cp.rewards[:,k].-normalized.*cp.optima)/replications for cp in cps))/(K*b)
        push!(pairs,merge(meta,(policy_a=string(METHODS[j]),policy_b=string(METHODS[k]),
             mean_difference=delta,paired_mcse=se,ci95_low=delta-1.96se,ci95_high=delta+1.96se,
             difference_over_expected_stability=normalized,normalized_paired_mcse=rse)))
    end
end
df=sort(DataFrame(classes),[:density,:length,:n_base,:m_base])
@assert length(instances)==nrow(manifest)
atomiccsv(joinpath(output_root,"instance_summary.csv"),DataFrame(instances))
atomiccsv(joinpath(output_root,"instance_moments.csv"),DataFrame(moments))
atomiccsv(joinpath(output_root,"class_summary.csv"),df)
atomiccsv(joinpath(output_root,"paired_policy_comparisons.csv"),DataFrame(pairs))
gaps=DataFrame([(series=string(s),classes=nrow(df),
    mean_signed_gap_percent=100mean(df[!,Symbol(s,"_over_expected_stability")].-1),
    mean_absolute_gap_percent=100mean(abs.(df[!,Symbol(s,"_over_expected_stability")].-1)))
    for s in (METHODS...,BOUNDS...)])
atomiccsv(joinpath(output_root,"gap_summary.csv"),gaps)
cd_gaps=DataFrame([(policy=string(s),classes=nrow(df),
    mean_signed_gap_percent=100mean(df[!,s]./df.cdlp.-1),
    mean_absolute_gap_percent=100mean(abs.(df[!,s]./df.cdlp.-1))) for s in METHODS[4:6]])
atomiccsv(joinpath(output_root,"secondary_cdlp_gaps.csv"),cd_gaps)
    return df
end
