using Test
module MixedLPProbe
include("../upstream/src/ExactExperiment.jl")
const E=ExactExperiment
include("../src/MixedLP.jl")
end
const M=MixedLPProbe
const E=M.E
@testset "Mixed LP: unchanged 0% path" begin
    sp=[2 2 3 3;1 4 5 6;5 6 7 7];w=[6.,5.,4.];m=7
    point=falses(3);pmf=zeros(3,m);po=E.coefficients(sp,m)[3]
    @test M.mixed_solve_ds(sp,w,m,point,pmf)==E.solve_ds(sp,w,m)
    @test M.mixed_solve_cd(po,w,point)==E.solve_cd(po,w)
    @test M.mixed_solve_ds(zeros(Int,0,4),Float64[],3,falses(0),zeros(0,3))==(0.,Float64[])
    @test M.mixed_solve_cd(zeros(0,3),Float64[],falses(0))==(0.,Float64[])
end
@testset "Random point caps and mixed slot capacities" begin
    sp=[1 1 3 3];w=[2.];point=trues(1);pmf=fill(1/3,1,3)
    ds,dscores=M.mixed_solve_ds(sp,w,3,point,pmf)
    cd,cscores=M.mixed_solve_cd(pmf,w,point)
    @test ds≈2.
    @test cd≈2.
    @test dscores≈[1.]
    @test cscores≈[1.]
    # The old interval-only CDLP has no point cap and would return 6 here.
    @test E.LP.lp_solution_conservative(pmf,w)[1]≈6.
    # Distinct weights at the same fixed slot: only the heavier point fits.
    sp=[1 1 1 1;1 1 1 1];w=[2.,5.];point=trues(2);pmf=ones(2,1)
    @test M.mixed_solve_ds(sp,w,1,point,pmf)[1]≈5.
    @test M.mixed_solve_cd(pmf,w,point)[1]≈5.
    # A point's support can have an internal hole; it does not occupy its envelope.
    sp=[2 2 2 2;1 1 3 3];w=[2.,4.];point=BitVector([false,true]);pmf=[0. 0. 0.;.5 0. .5]
    po=[0. 1. 0.;.5 0. .5]
    @test M.mixed_solve_ds(sp,w,3,point,pmf)[1]≈6.
    @test M.mixed_solve_cd(po,w,point)[1]≈6.
    # Endpoint contact is a conflict, and point mass belongs in slot capacity once.
    sp=[1 1 2 2;2 2 3 3];w=[3.,2.];pmf=[0. 0. 0.;0. .5 .5]
    po=[1. 1. 0.;0. .5 .5]
    @test M.mixed_solve_ds(sp,w,3,point,pmf)[1]≈4.
    @test M.mixed_solve_cd(po,w,point)[1]≈3.5
end
@testset "Point-only DLP upper bounds exhaustive realized optima" begin
    supports=([1.,0.,0.],[0.,1.,0.],[.5,0.,.5],[1/3,1/3,1/3])
    for p in supports,q in supports
        pmf=permutedims(hcat(p,q));w=[2.,1.];sp=[1 1 3 3;1 1 3 3]
        expected_opt=sum(p[s]*q[t]*(s==t ? 2. : 3.) for s in 1:3,t in 1:3)
        ds,_=M.mixed_solve_ds(sp,w,3,trues(2),pmf)
        cd,_=M.mixed_solve_cd(pmf,w,trues(2))
        @test ds+1e-10>=expected_opt
        @test cd<=ds+1e-10
        @test cd<=3+1e-10
    end
end
