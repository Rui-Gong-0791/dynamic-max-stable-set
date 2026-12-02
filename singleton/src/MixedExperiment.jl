module MixedExperiment
using Random, Serialization, SHA, Statistics, CSV, DataFrames, Dates, TOML
include("../upstream/src/ExactExperiment.jl")
const E=ExactExperiment
const ROOT=dirname(@__DIR__)
const METHODS=E.METHODS
const KEY=E.KEY
const PERCENTAGES=(0,20,40)
const TYPE_SCHEME="point-types-v1|n_base|m_base|instance_id; nested sparse/complement permutations; rounded dense and sparse counts"
const POINT_SCHEME="point-bank-v1|base-row-id; SHA256 first16 hex -> Xoshiro; replication/task scalar draw for every task"
seed64(s)=parse(UInt64,bytes2hex(sha256(s))[1:16];base=16)
case_id(id,p)=id*"__p"*lpad(string(p),2,'0')

"Exact occupation probabilities; a point task has one shared random endpoint."
function coefficients(sp,m,point::BitVector,pmf::Matrix{Float64})
    n=size(sp,1); @assert length(point)==n && size(pmf)==(n,m)
    ps=zeros(n,m);pe=zeros(n,m);po=zeros(n,m)
    for i in 1:n
        if point[i]
            @assert all(isfinite,pmf[i,:]) && minimum(pmf[i,:])>=0 && isapprox(sum(pmf[i,:]),1.;atol=1e-12)
            ps[i,:]=pmf[i,:];pe[i,:]=pmf[i,:];po[i,:]=pmf[i,:]
        else
            a,b,c,d=sp[i,:]; @assert 1<=a<=b<=c<=d<=m
            ns=b-a+1;ne=d-c+1
            ps[i,a:b].=1/ns;pe[i,c:d].=1/ne
            for k in a:d;po[i,k]=clamp(k-a+1,0,ns)*clamp(d-k+1,0,ne)/(ns*ne);end
        end
    end
    ps,pe,po
end
@inline function interval_occupation(row,k)
    a,b,c,d=row
    clamp(k-a+1,0,b-a+1)*clamp(d-k+1,0,d-c+1)/((b-a+1)*(d-c+1))
end
function conflict_probability(sp,point,pmf,i,j)
    if !point[i] && !point[j]
        return E.conflict_probability(view(sp,i,:),view(sp,j,:))
    elseif point[i] && point[j]
        return sum(pmf[i,k]*pmf[j,k] for k in axes(pmf,2))
    else
        p,q=point[i] ? (i,j) : (j,i)
        return sum(pmf[p,k]*interval_occupation(view(sp,q,:),k) for k in axes(pmf,2))
    end
end
include("MixedLP.jl")

mutable struct PolicyState
    method::Symbol
    supports::Matrix{Int}
    weights::Vector{Float64}
    m::Int
    point::BitVector
    point_pmf::Matrix{Float64}
    remaining::Vector{Int}
    original_occupation::Matrix{Float64}
    initial_scores::Union{Nothing,Vector{Float64}}
    decisions::Int
    solves::Int
    cache_hits::Int
end
function PolicyState(method,sp,w,m,point,pmf,initial_scores=nothing)
    @assert method in METHODS
    PolicyState(method,copy(sp),w,m,copy(point),copy(pmf),collect(eachindex(w)),
        coefficients(sp,m,point,pmf)[3],initial_scores,0,0,0)
end
is_ds(st)=E.is_ds(st)
function choose!(st::PolicyState)
    ids=st.remaining;sp=st.supports;w=st.weights
    @assert !isempty(ids) && issorted(ids)
    scores=if endswith(string(st.method),"ratio")
        [w[i]/(st.point[i] ? 1. : E.expected_length(view(sp,i,:))) for i in ids]
    elseif endswith(string(st.method),"weight")
        [w[i]-sum((w[j]*(is_ds(st) ? conflict_probability(sp,st.point,st.point_pmf,i,j) :
            any(st.original_occupation[i,k]>0 && st.original_occupation[j,k]>0 for k in 1:st.m))
            for j in ids if j!=i);init=0.) for i in ids]
    else
        if st.decisions==0 && st.initial_scores!==nothing
            st.cache_hits+=1;st.initial_scores
        else
            st.solves+=1
            is_ds(st) ? mixed_solve_ds(sp[ids,:],w[ids],st.m,st.point[ids],st.point_pmf[ids,:])[2] :
                mixed_solve_cd(st.original_occupation[ids,:],w[ids],st.point[ids])[2]
        end
    end
    @assert all(isfinite,scores)
    st.decisions+=1
    ids[argmax(scores)]
end
function observe!(st::PolicyState,chosen,s,e,survivors)
    @assert chosen in st.remaining && issorted(survivors)
    @assert all(j->j!=chosen && j in st.remaining,survivors)
    if is_ds(st)
        for j in survivors
            if st.point[j]
                st.point_pmf[j,s:e].=0.
                normalizer=sum(view(st.point_pmf,j,:))
                normalizer>0 || error("Surviving point task has zero conditional probability")
                st.point_pmf[j,:]./=normalizer
            else
                if e<st.supports[j,2]
                    st.supports[j,1]=max(st.supports[j,1],e+1)
                elseif s>st.supports[j,3]
                    st.supports[j,4]=min(st.supports[j,4],s-1)
                else
                    error("Interval survivor intersects its mandatory core")
                end
                a,b,c,d=st.supports[j,:];@assert a<=b<=c<=d
            end
        end
    end
    st.remaining=survivors
end
function evaluate(method,sp,w,m,starts,ends,point,pmf,initial_scores=nothing)
    # Preserve baseline numerical and LP tie behavior exactly.
    if !any(point)
        po=E.coefficients(sp,m)[3]
        return E.evaluate(method,sp,w,m,starts,ends,po,initial_scores)
    end
    st=PolicyState(method,sp,w,m,point,pmf,initial_scores)
    accepted=Int[]
    while !isempty(st.remaining)
        i=choose!(st);s=starts[i];e=ends[i]
        @assert !point[i] || s==e
        @assert all(j->!E.overlap(s,e,starts[j],ends[j]),accepted)
        push!(accepted,i)
        survivors=if is_ds(st)
            [j for j in st.remaining if j!=i && !E.overlap(s,e,starts[j],ends[j])]
        else
            [j for j in st.remaining if j!=i && !any(st.original_occupation[j,k]>0 for k in s:e)]
        end
        observe!(st,i,s,e,survivors)
        for j in survivors
            if point[j]
                @assert starts[j]==ends[j] && st.point_pmf[j,starts[j]]>0
            else
                @assert st.supports[j,1]<=starts[j]<=st.supports[j,2]<=st.supports[j,3]<=ends[j]<=st.supports[j,4]
            end
        end
    end
    reward=sum(w[accepted];init=0.)
    @assert reward<=E.LP.weighted_interval_scheduling(starts,ends,w)+1e-9
    (reward=reward,accepted=accepted,solves=st.solves,cache_hits=st.cache_hits)
end
include("Inputs.jl")
include("Run.jl")
end
