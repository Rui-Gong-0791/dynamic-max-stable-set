using Test, Random, Serialization, CSV, DataFrames, Statistics
include(joinpath(@__DIR__,"..","src","ExactExperiment.jl"))
const E=ExactExperiment
const ROOT=E.ROOT
VERSION==v"1.11.3" || error("These reproducibility tests require Julia 1.11.3.")

@testset "Exact uniform probabilities and posterior" begin
    ranges=[(a,b) for a in 1:5 for b in a:5]
    for (a,b) in ranges, (c,d) in ranges
        num,den=E.less_count(a,b,c,d)
        @test num==sum(x<y for x in a:b for y in c:d)
        @test den==(b-a+1)*(d-c+1)
    end
    supports=[[a,b,c,d] for a in 1:5 for b in a:5 for c in b:5 for d in c:5]
    for x in supports
        a,b,c,d=x; worlds=[(s,e) for s in a:b for e in c:d]
        ps,pe,po=E.coefficients(reshape(x,1,4),5)
        @test isapprox(sum(ps),1.;atol=1e-15)
        @test isapprox(sum(pe),1.;atol=1e-15)
        @test E.expected_length(x)==mean(e-s+1 for (s,e) in worlds)
        for k in 1:5
            @test ps[1,k]==count(z->z[1]==k,worlds)/length(worlds)
            @test pe[1,k]==count(z->z[2]==k,worlds)/length(worlds)
            @test po[1,k]==count(z->z[1]<=k<=z[2],worlds)/length(worlds)
        end
        for u in 1:5, v in u:5
            surviving=filter(z->!E.overlap(u,v,z...),worlds)
            isempty(surviving) && continue
            sp=[u u v v; a b c d]
            state=E.PolicyState(:dsrse_ratio,sp,[1.,1.],5,E.coefficients(sp,5)[3])
            E.observe!(state,1,u,v,[2]); aa,bb,cc,dd=state.supports[2,:]
            @test surviving==[(s,e) for s in aa:bb for e in cc:dd]
        end
        for y in supports
            worlds2=[(s,e) for s in y[1]:y[2] for e in y[3]:y[4]]
            brute=sum(E.overlap(z...,v...) for z in worlds for v in worlds2)/(length(worlds)*length(worlds2))
            @test E.conflict_probability(x,y)==brute
            @test E.conflict_probability(x,y)==E.conflict_probability(y,x)
        end
    end
    @test E.overlap(1,2,2,3)
    @test !E.overlap(1,2,3,4)
    @test E.conflict_probability([2,2,2,2],[2,2,2,2])==1.
    @test E.conflict_probability([1,1,1,1],[2,2,2,2])==0.
end

@testset "Published inputs and all 360 shared realization banks" begin
    manifest=CSV.read(joinpath(ROOT,"data","instances.csv"),DataFrame)
    @test nrow(manifest)==360
    @test length(groupby(manifest,[:n_base,:m_base,:density,:length]))==36
    @test all(nrow(g)==10 for g in groupby(manifest,[:n_base,:m_base,:density,:length]))
    for row in eachrow(manifest)
        data=E.load_instance(row.id)
        @test data.instance_hash==row.instance_hash
        @test data.bank_hash==row.bank_hash
        @test length(data.optima)==1000
        @test all(isfinite,data.optima)
    end
end

@testset "Checkpoint resume, stale-input rejection, and summary" begin
    mktempdir() do output
        id="8_12_1_dense_short_uniform01_uniform"
        data=E.load_instance(id;replications=4)
        first=E.run_instance(data;limit=2,output_root=output)
        saved=copy(first.rewards[1:2,:])
        resumed=E.run_instance(data;output_root=output)
        @test resumed.done==4
        @test resumed.rewards[1:2,:]==saved
        po=E.coefficients(data.supports,data.m)[3]
        for (j,method) in enumerate(E.METHODS)
            cache=j==3 ? resumed.ds_scores : j==6 ? resumed.cd_scores : nothing
            direct=E.evaluate(method,data.supports,data.weights,data.m,
                vec(data.starts[4,:]),vec(data.ends[4,:]),po,cache)
            @test direct.reward==resumed.rewards[4,j]
            @test join(direct.accepted,";")==resumed.traces[4,j]
        end
        @test_throws ErrorException E.run_instance(merge(data,(bank_hash="changed",));output_root=output)
        manifest=CSV.read(joinpath(ROOT,"data","instances.csv"),DataFrame)
        selected=filter(:id => ==(id),manifest)
        summary=E.summarize(output,selected;replications=4)
        @test nrow(summary)==1
        @test summary.expected_stability[1]≈mean(data.optima)
        @test summary.dsrse_ratio[1]≈mean(resumed.rewards[:,1])
        @test nrow(CSV.read(joinpath(output,"paired_policy_comparisons.csv"),DataFrame))==15
    end
end

@testset "Hand-worked LP example; caching does not change decisions" begin
    sp=[2 2 3 3;1 4 5 6;5 6 7 7]; w=[6.,5.,4.]; m=7
    po=E.coefficients(sp,m)[3]
    dlp,ds=E.solve_ds(sp,w,m); cdlp,cd=E.solve_cd(po,w)
    @test dlp≈11.25
    @test cdlp≈10.
    @test ds≈[1.,0.,1.]
    @test cd≈[1.,0.,1.]
    @test E.evaluate(:dsrse_adaptive,sp,w,m,[2,4,6],[3,6,7],po,ds).accepted==[1,2]
    @test E.evaluate(:cdsrse_adaptive,sp,w,m,[2,4,6],[3,6,7],po,cd).accepted==[1,3]
    st=E.PolicyState(:dsrse_ratio,sp,w,m,po)
    @test E.expected_length(st.supports[2,:])==4.
    E.observe!(st,1,2,3,[2,3])
    @test st.supports[2,:]==[4,4,5,6]
    @test E.expected_length(st.supports[2,:])==2.5
    val,scores=E.solve_ds(st.supports[[2,3],:],w[[2,3]],m)
    @test val≈7.
    @test scores≈[1.,.5]
    optima=Float64[]
    for sb in 1:4, eb in 5:6, sc in 5:6
        starts=[2,sb,sc]; ends=[3,eb,7]
        opt=E.LP.weighted_interval_scheduling(starts,ends,w); push!(optima,opt)
        for (method,cache) in ((:dsrse_adaptive,ds),(:cdsrse_adaptive,cd))
            cached=E.evaluate(method,sp,w,m,starts,ends,po,cache)
            fresh=E.evaluate(method,sp,w,m,starts,ends,po)
            @test cached.accepted==fresh.accepted
            @test cached.reward==fresh.reward<=opt+1e-12
            @test cached.solves+1==fresh.solves
        end
        for method in E.METHODS
            @test E.evaluate(method,sp,w,m,starts,ends,po).reward<=opt+1e-12
        end
    end
    @test mean(optima)==10.5
    @test E.LP.weighted_interval_scheduling(sp[:,1],sp[:,4],w)==10.
    # The LP rule really uses the first-stage vector, even when every score is zero.
    st=E.PolicyState(:dsrse_adaptive,sp,w,m,po,zeros(3))
    @test E.choose!(st)==1
    @test_throws ErrorException E.checked((NaN,[NaN],"TIME_LIMIT"))
end
