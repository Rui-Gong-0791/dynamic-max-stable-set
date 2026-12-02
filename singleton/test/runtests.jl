using Test, Random, Statistics, Serialization
include(joinpath(@__DIR__, "..", "src", "MixedExperiment.jl"))
const M = MixedExperiment
const E = M.E
VERSION == v"1.11.3" || error("Use Julia 1.11.3, matching the paper release.")

# Independent enumeration, used only by the tests.
function finite_worlds(row, ispoint, pmf)
    if ispoint
        return [(k,k,pmf[k]) for k in eachindex(pmf) if pmf[k]>0]
    end
    a,b,c,d = row
    p = 1 / ((b-a+1)*(d-c+1))
    [(s,e,p) for s in a:b for e in c:d]
end
function brute_conflict(x,y)
    sum(p*q for (s,e,p) in x for (u,v,q) in y if max(s,u)<=min(e,v); init=0.)
end
function checked_schedule(result, starts, ends, weights)
    accepted=result.accepted
    @test length(unique(accepted)) == length(accepted)
    @test all(max(starts[i],starts[j])>min(ends[i],ends[j]) for i in accepted for j in accepted if i!=j)
    @test result.reward ≈ sum(weights[accepted];init=0.) atol=1e-12
    @test result.reward <= E.LP.weighted_interval_scheduling(starts,ends,weights)+1e-10
end

@testset "Exact mixed coefficients and conflict probabilities" begin
    m=5
    point_pmfs=Vector{Float64}[]
    for mask in 1:(2^m-1)
        indices=[k for k in 1:m if (mask >> (k-1)) & 1 == 1]
        p=zeros(m); p[indices].=1/length(indices); push!(point_pmfs,p)
    end
    push!(point_pmfs,[.1,.2,0.,.3,.4],[0.,1/3,0.,2/3,0.])
    interval_rows=[[a,b,c,d] for a in 1:m for b in a:m for c in b:m for d in c:m]
    for p in point_pmfs, row in interval_rows
        sp=vcat(reshape([1,1,m,m],1,4),reshape(row,1,4))
        point=BitVector([true,false]); pmf=vcat(reshape(p,1,m),zeros(1,m))
        _,_,po=M.coefficients(sp,m,point,pmf)
        @test po[1,:] == p
        @test sum(po[1,:]) ≈ 1. atol=1e-14
        iw=finite_worlds(row,false,zeros(m)); pw=finite_worlds(sp[1,:],true,p)
        for k in 1:m
            @test po[2,k] ≈ sum(q for (s,e,q) in iw if s<=k<=e;init=0.) atol=1e-14
        end
        exact=brute_conflict(pw,iw)
        @test M.conflict_probability(sp,point,pmf,1,2) ≈ exact atol=1e-13
        @test M.conflict_probability(sp,point,pmf,2,1) ≈ exact atol=1e-13
    end
    for p in point_pmfs, q in point_pmfs
        sp=[1 1 m m;1 1 m m]; point=trues(2)
        pmf=vcat(reshape(p,1,m),reshape(q,1,m))
        @test M.conflict_probability(sp,point,pmf,1,2) ≈ sum(p.*q) atol=1e-14
        @test M.conflict_probability(sp,point,pmf,1,2) ≈ M.conflict_probability(sp,point,pmf,2,1) atol=1e-14
    end
    # Point tasks sharing an endpoint conflict; distinct singleton slots do not.
    sp=[2 2 2 2;2 2 3 3]; point=BitVector([true,false]);pmf=[0. 1. 0.;0. 0. 0.]
    @test M.conflict_probability(sp,point,pmf,1,2) == 1.
    sp[1,:].=[1,1,1,1];pmf[1,:].=[1.,0.,0.]
    @test M.conflict_probability(sp,point,pmf,1,2) == 0.
end

@testset "Point posteriors preserve holes and every previous commitment" begin
    sp=[2 2 3 3;1 1 5 5;5 5 5 5];w=[10.,2.,3.]
    point=BitVector([false,true,false]);pmf=zeros(3,5);pmf[2,:].=1/5
    original=copy(pmf)
    state=M.PolicyState(:dsrse_ratio,sp,w,5,point,pmf)
    @test M.choose!(state)==1
    M.observe!(state,1,2,3,[2,3])
    @test state.point_pmf[2,:] ≈ [1/3,0,0,1/3,1/3] atol=1e-14
    @test M.choose!(state)==3
    M.observe!(state,3,5,5,[2])
    @test state.point_pmf[2,:] ≈ [.5,0,0,.5,0] atol=1e-14
    @test M.choose!(state)==2
    @test pmf==original # input distributions cannot be mutated by one policy
    # Exhaustive small supports and occupied-slot subsets, including disconnections.
    m=4
    for mask in 1:(2^m-1), occupied_mask in 0:(2^m-1)
        support=[k for k in 1:m if (mask>>(k-1)) & 1 == 1]
        occupied=[k for k in 1:m if (occupied_mask>>(k-1)) & 1 == 1]
        remaining_slots=setdiff(support,occupied)
        isempty(remaining_slots) && continue
        n=length(occupied)+1
        spp=zeros(Int,n,4)
        for (i,k) in enumerate(occupied);spp[i,:].=k;end
        spp[n,:].=[1,1,m,m]
        pp=falses(n);pp[n]=true;prob=zeros(n,m);prob[n,support].=1/length(support)
        st=M.PolicyState(:dsrse_ratio,spp,ones(n),m,pp,prob)
        for (i,k) in enumerate(occupied)
            M.observe!(st,i,k,k,collect((i+1):n))
        end
        expected=zeros(m);expected[remaining_slots].=1/length(remaining_slots)
        @test st.point_pmf[n,:] ≈ expected atol=1e-13
    end
    # CDSRSE survivors retain their original slot law.
    spc=[1 1 2 2;4 4 5 5];pc=BitVector([false,true]);prob=[0. 0. 0. 0. 0.;0. 0. 0. .5 .5]
    st=M.PolicyState(:cdsrse_ratio,spc,[2.,1.],5,pc,prob)
    M.observe!(st,1,1,2,[2])
    @test st.point_pmf==prob
    # Later commitments farther to the left/right must not undo tighter bounds
    # already imposed on an interval survivor by previous point commitments.
    spc=[3 3 3 3;1 1 1 1;10 10 10 10;12 12 12 12;1 5 7 12]
    pc=BitVector([true,true,true,true,false]);prob=zeros(5,12)
    slots=[3,1,10,12]
    for i in 1:4;prob[i,slots[i]]=1.;end
    for method in (:dsrse_ratio,:dsrse_weight,:dsrse_adaptive)
        st=M.PolicyState(method,spc,[100.,90.,80.,70.,1.],12,pc,prob)
        committed=Int[]
        for (i,k) in enumerate(slots)
            M.observe!(st,i,k,k,collect((i+1):5));push!(committed,k)
            a,b,c,d=st.supports[5,:]
            @test all(!E.overlap(s,e,t,t) for s in a:b for e in c:d for t in committed)
        end
        @test st.supports[5,:]==[4,5,7,9]
    end
end

@testset "Mixed LP constraints and exact hand examples" begin
    # One random singleton can be accepted at most once. Omitting x<=1 gives 6.
    sp=reshape([1,1,3,3],1,4);point=trues(1);pmf=fill(1/3,1,3);w=[2.]
    po=M.coefficients(sp,3,point,pmf)[3]
    dlp,ds=M.mixed_solve_ds(sp,w,3,point,pmf)
    cdlp,cd=M.mixed_solve_cd(po,w,point)
    @test dlp ≈ 2. atol=1e-9
    @test cdlp ≈ 2. atol=1e-9
    @test ds ≈ [1.] atol=1e-9
    @test cd ≈ [1.] atol=1e-9
    @test E.LP.lp_solution_conservative(po,w)[1] ≈ 6. atol=1e-9
    # Noncontiguous point PMF: zero-probability slots must receive no acceptance mass.
    pmf=[.25 0. .75];po=M.coefficients(sp,3,point,pmf)[3]
    @test M.mixed_solve_ds(sp,w,3,point,pmf)[1] ≈ 2. atol=1e-9
    @test M.mixed_solve_cd(po,w,point)[1] ≈ 2. atol=1e-9
    # Deterministic interval [1,2], weight2; random point uniform1:3, weight1.
    # Both relaxations have value 7/3, also the expected full-information optimum.
    sp=[1 1 2 2;1 1 3 3];point=BitVector([false,true]);pmf=[0. 0. 0.;1/3 1/3 1/3];w=[2.,1.]
    po=M.coefficients(sp,3,point,pmf)[3]
    @test M.mixed_solve_ds(sp,w,3,point,pmf)[1] ≈ 7/3 atol=1e-9
    @test M.mixed_solve_cd(po,w,point)[1] ≈ 7/3 atol=1e-9
    # Disjoint point-support windows: every task can be accepted.
    sp=[1 1 2 2;3 3 4 4];point=trues(2);pmf=[.5 .5 0. 0.;0. 0. .5 .5];w=[2.,3.]
    po=M.coefficients(sp,4,point,pmf)[3]
    @test M.mixed_solve_ds(sp,w,4,point,pmf)[1] ≈ 5. atol=1e-9
    @test M.mixed_solve_cd(po,w,point)[1] ≈ 5. atol=1e-9
end

@testset "Every mixed-world schedule is feasible and bounded" begin
    sp=[1 2 3 4;1 1 4 4;2 2 2 2];w=[1.2,.8,.5];point=BitVector([false,true,true])
    pmf=[0. 0. 0. 0.;.25 .25 .25 .25;0. 1. 0. 0.]
    po=M.coefficients(sp,4,point,pmf)[3]
    ds=M.mixed_solve_ds(sp,w,4,point,pmf)[2];cd=M.mixed_solve_cd(po,w,point)[2]
    initialsp=copy(sp);initialpmf=copy(pmf)
    first_choices=Dict{Symbol,Int}()
    for s in 1:2,e in 3:4,k in 1:4
        starts=[s,k,2];ends=[e,k,2]
        for (j,method) in enumerate(E.METHODS)
            cache=j==3 ? ds : j==6 ? cd : nothing
            result=M.evaluate(method,sp,w,4,starts,ends,point,pmf,cache)
            checked_schedule(result,starts,ends,w)
            if haskey(first_choices,method)
                @test first(result.accepted)==first_choices[method]
            else
                first_choices[method]=first(result.accepted)
            end
            if j in (3,6)
                fresh=M.evaluate(method,sp,w,4,starts,ends,point,pmf)
                @test result.accepted==fresh.accepted
                @test result.reward==fresh.reward
                @test result.solves+1==fresh.solves
                @test result.cache_hits==1
            end
        end
    end
    @test sp==initialsp && pmf==initialpmf
end

@testset "All-singleton ratio is realization-wise optimal; weight need not be" begin
    sp=[1 1 2 2;1 1 1 1;2 2 2 2];w=[1.,.9,.9];point=trues(3)
    pmf=[.5 .5;1. 0.;0. 1.]
    ratio_rewards=Float64[];weight_rewards=Float64[]
    for k in 1:2
        starts=[k,1,2];ends=copy(starts)
        r=M.evaluate(:dsrse_ratio,sp,w,2,starts,ends,point,pmf)
        q=M.evaluate(:dsrse_weight,sp,w,2,starts,ends,point,pmf)
        @test first(r.accepted)==1
        @test first(q.accepted)==2 # initial scores (.1,.4,.4), smallest-index tie
        @test r.reward ≈ 1.9 atol=1e-14
        checked_schedule(r,starts,ends,w);checked_schedule(q,starts,ends,w)
        push!(ratio_rewards,r.reward);push!(weight_rewards,q.reward)
    end
    @test mean(ratio_rewards) ≈ 1.9 atol=1e-14
    @test mean(weight_rewards) ≈ 1.85 atol=1e-14
    # Enumerate every realization of four random points on three slots.
    m=3;sp=repeat(reshape([1,1,m,m],1,4),4,1);w=[.6,.9,.4,.9];point=trues(4);pmf=fill(1/3,4,m)
    for realization in Iterators.product(1:m,1:m,1:m,1:m)
        starts=collect(realization);ends=copy(starts)
        result=M.evaluate(:dsrse_ratio,sp,w,m,starts,ends,point,pmf)
        @test first(result.accepted)==2 # maximum-weight tie uses the first identity
        @test result.reward ≈ E.LP.weighted_interval_scheduling(starts,ends,w) atol=1e-14
        checked_schedule(result,starts,ends,w)
    end
end

@testset "Public-information choices and zero-point parity with paper code" begin
    # No hidden realization enters the policy-state interface.
    @test !any(x in fieldnames(M.PolicyState) for x in (:starts,:ends,:hidden_starts,:hidden_ends,:environment))
    sp=[2 2 3 3;1 4 5 6;5 6 7 7];w=[6.,5.,4.];m=7;point=falses(3);pmf=zeros(3,m)
    po=E.coefficients(sp,m)[3]
    @test M.coefficients(sp,m,point,pmf)==E.coefficients(sp,m)
    dlp,ds=M.mixed_solve_ds(sp,w,m,point,pmf);cdlp,cd=M.mixed_solve_cd(po,w,point)
    @test (dlp,ds)==E.solve_ds(sp,w,m)
    @test (cdlp,cd)==E.solve_cd(po,w)
    for sb in 1:4,eb in 5:6,sc in 5:6
        starts=[2,sb,sc];ends=[3,eb,7]
        for (j,method) in enumerate(E.METHODS)
            cache=j==3 ? ds : j==6 ? cd : nothing
            actual=M.evaluate(method,sp,w,m,starts,ends,point,pmf,cache)
            original=E.evaluate(method,sp,w,m,starts,ends,po,cache)
            @test actual.accepted==original.accepted
            @test actual.reward==original.reward
            @test actual.solves==original.solves
            @test actual.cache_hits==original.cache_hits
        end
    end
end

@testset "Nested point assignment and immutable realization banks" begin
    manifest,tasks=M.input_tables()
    @test size(manifest,1)==360
    assignments=Dict{Tuple{Int,Int,Int},Tuple{Vector{Int},Vector{Int}}}()
    for row in eachrow(manifest)
        meta=NamedTuple{E.KEY}(Tuple(getproperty(row,k) for k in E.KEY))
        twenty=M.point_indices(meta,20);forty=M.point_indices(meta,40)
        @test issorted(twenty) && issorted(forty)
        @test length(unique(twenty))==length(twenty)
        @test length(unique(forty))==length(forty)
        @test issubset(twenty,forty)
        @test length(twenty)==(20*row.n_base+50)÷100
        @test length(forty)==(40*row.n_base+50)÷100
        local_ids=tasks.base_task[tasks.id.==row.id]
        @test count(in(twenty),local_ids)==(20*row.n+50)÷100
        @test count(in(forty),local_ids)==(40*row.n+50)÷100
        @test isempty(M.point_indices(meta,0))
        @test M.point_indices(meta,100)==collect(1:row.n_base)
        key=(row.n_base,row.m_base,row.instance_id)
        if haskey(assignments,key)
            @test assignments[key]==(twenty,forty)
        else
            assignments[key]=(twenty,forty)
        end
    end
    # Full original-bank hashes are checked by the upstream loader, not inferred
    # from a seed. Exercise all four variants at both ends of the manifest.
    for index in vcat(collect(1:4),collect((size(manifest,1)-3):size(manifest,1)))
        id=manifest.id[index]
        base=E.load_instance(id;replications=1000)
        zero=M.load_case(id,0;replications=1000)
        @test zero.supports==base.supports && zero.weights==base.weights
        @test zero.idx==base.idx && zero.m==base.m
        @test zero.starts==base.starts && zero.ends==base.ends && zero.optima==base.optima
        @test zero.bank_hash==base.bank_hash==manifest.bank_hash[index]
        @test zero.baseline_instance_hash==base.instance_hash==manifest.instance_hash[index]
        @test !any(zero.point) && all(iszero,zero.point_pmf)
        twenty=M.load_case(id,20;replications=1000)
        forty=M.load_case(id,40;replications=1000)
        hundred=M.load_case(id,100;replications=1000)
        @test all(hundred.point)
        @test all(.!twenty.point .| forty.point)
        @test twenty.point_seed==forty.point_seed==hundred.point_seed
        for data in (twenty,forty,hundred)
            @test data.supports==base.supports && data.weights==base.weights
            @test data.baseline_bank_hash==base.bank_hash
            @test data.starts[:,.!data.point]==base.starts[:,.!data.point]
            @test data.ends[:,.!data.point]==base.ends[:,.!data.point]
            @test data.starts[:,data.point]==data.ends[:,data.point]
            @test data.starts[:,data.point]==hundred.starts[:,data.point]
            @test data.point==BitVector(i in data.selected_base_tasks for i in data.idx)
            for i in eachindex(data.point)
                if data.point[i]
                    a,d=base.supports[i,1],base.supports[i,4]
                    expected=zeros(data.m);expected[a:d].=1/(d-a+1)
                    @test data.point_pmf[i,:]==expected
                    @test all(a<=slot<=d for slot in data.starts[:,i])
                else
                    @test all(iszero,data.point_pmf[i,:])
                end
            end
            @test data.optima==[E.LP.weighted_interval_scheduling(vec(data.starts[r,:]),vec(data.ends[r,:]),data.weights) for r in 1:1000]
        end
        @test twenty.starts[:,twenty.point]==forty.starts[:,twenty.point]
        # Re-loading a case is deterministic and cannot depend on which fractions
        # or policies have previously been run in this Julia process.
        repeated=M.load_case(id,20;replications=1000)
        @test repeated.point==twenty.point && repeated.point_pmf==twenty.point_pmf
        @test repeated.instance_hash==twenty.instance_hash && repeated.bank_hash==twenty.bank_hash
        @test repeated.starts==twenty.starts && repeated.ends==twenty.ends
    end
end

@testset "Checkpoint resume, exports, and stale-checkpoint rejection" begin
    id="8_12_1_sparse_short_uniform01_uniform"
    data=M.load_case(id,40;replications=4)
    mktempdir() do dir
        uninterrupted=joinpath(dir,"uninterrupted")
        resumed=joinpath(dir,"resumed")
        whole=M.run_case(data;output_root=uninterrupted)
        half=M.run_case(data;output_root=resumed,limit=2)
        path=joinpath(resumed,"checkpoints",data.case_id*".jls")
        @test half.done==2 && half.target==4
        @test all(isfinite,half.rewards[1:2,:]) && all(isnan,half.rewards[3:4,:])
        @test !isdir(joinpath(resumed,"cases",data.case_id))
        @test M.export_results(resumed)==0
        # Reload the input, so resumption does not rely on object identity or RNG
        # state remaining in the original caller.
        fresh_data=M.load_case(id,40;replications=4)
        completed=M.run_case(fresh_data;output_root=resumed)
        @test completed.done==completed.target==4
        @test completed.rewards==whole.rewards
        @test completed.solves==whole.solves
        @test completed.traces==whole.traces
        @test completed.starts==whole.starts && completed.ends==whole.ends && completed.optima==whole.optima
        @test completed.dlp==whole.dlp && completed.cdlp==whole.cdlp && completed.alpha_pes==whole.alpha_pes
        @test completed.ds_scores==whole.ds_scores && completed.cd_scores==whole.cd_scores
        @test completed.input==whole.input && completed.code_hash==whole.code_hash
        @test M.export_results(resumed)==1
        summary=M.CSV.read(joinpath(resumed,"instance_summary.csv"),M.DataFrame)
        moments=M.CSV.read(joinpath(resumed,"instance_moments.csv"),M.DataFrame)
        @test size(summary,1)==size(moments,1)==1
        @test summary.replications[1]==4 && summary.nominal_percent[1]==40
        @test summary.source[1]=="evaluated"
        @test summary.expected_stability[1]≈mean(data.optima) atol=1e-14
        @test summary.expected_stability_mcse[1]≈std(data.optima)/2 atol=1e-14
        for (j,method) in enumerate(E.METHODS)
            @test summary[1,method]≈mean(completed.rewards[:,j]) atol=1e-14
            @test summary[1,Symbol(method,"_mcse")]≈std(completed.rewards[:,j])/2 atol=1e-14
        end
        covariance=cov(hcat(data.optima,completed.rewards))
        for i in 1:7,j in i:7
            @test moments[1,Symbol("cov_",i,"_",j)]≈covariance[i,j] atol=1e-14
        end
        # A completed checkpoint is idempotent and adds no decisions or solves.
        again=M.run_case(fresh_data;output_root=resumed)
        @test again.rewards==completed.rewards && again.solves==completed.solves
        @test again.policy_seconds==completed.policy_seconds
        @test_throws AssertionError M.run_case(fresh_data;output_root=resumed,limit=2)
        for amendment in ((code_hash="stale-code",),
                          (input=merge(completed.input,(instance_hash="stale-instance",)),),
                          (input=merge(completed.input,(bank_hash="stale-bank",)),),
                          (target=5,))
            E.atomicserialize(path,merge(completed,amendment))
            before=E.filehash(path)
            err=try
                M.run_case(fresh_data;output_root=resumed)
                nothing
            catch caught
                caught
            end
            @test err isa ErrorException
            @test occursin("Stale checkpoint",sprint(showerror,err))
            @test E.filehash(path)==before
        end
        E.atomicserialize(path,completed)
        @test M.run_case(fresh_data;output_root=resumed).rewards==whole.rewards
    end
end
println("Mixed singleton correctness tests passed.")
