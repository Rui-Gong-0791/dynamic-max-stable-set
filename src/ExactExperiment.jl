module ExactExperiment
using Random, Serialization, SHA, Statistics, CSV, DataFrames, Dates, TOML
include("LP.jl")

const METHODS = (:dsrse_ratio, :dsrse_weight, :dsrse_adaptive,
                 :cdsrse_ratio, :cdsrse_weight, :cdsrse_adaptive)
const KEY = (:n_base, :m_base, :instance_id, :density, :length, :weight_mode, :dist_type)
const ROOT = dirname(@__DIR__)
const REPS = 1000
idof(r) = join(string.(getproperty.(Ref(r), KEY)), "_")
overlap(s,e,u,v) = max(s,u) <= min(e,v)
filehash(path) = open(io -> bytes2hex(sha256(io)), path)
function objecthash(x)
    io=IOBuffer(); serialize(io,x); bytes2hex(sha256(take!(io)))
end
function atomicserialize(path, x)
    tmp=path*".tmp"; serialize(tmp,x); mv(tmp,path;force=true)
end
function atomiccsv(path, x)
    tmp=path*".tmp"; CSV.write(tmp,x); mv(tmp,path;force=true)
end
function signature()
    files=sort(filter(p->endswith(p,".jl"),readdir(@__DIR__;join=true)))
    append!(files,[joinpath(ROOT,"Project.toml"),joinpath(ROOT,"Manifest.toml")])
    objecthash((string(VERSION),[(basename(p),filehash(p)) for p in files]))
end

"Analytical probabilities, evaluated in Float64 only after counting integer outcomes."
function coefficients(sp,m)
    n=size(sp,1); ps=zeros(n,m); pe=zeros(n,m); po=zeros(n,m)
    for i in 1:n
        a,b,c,d=sp[i,:]
        @assert 1<=a<=b<=c<=d<=m
        ns=b-a+1; ne=d-c+1
        ps[i,a:b].=1/ns; pe[i,c:d].=1/ne
        for k in a:d
            po[i,k]=clamp(k-a+1,0,ns)*clamp(d-k+1,0,ne)/(ns*ne)
        end
    end
    ps,pe,po
end
expected_length(row) = (row[3]+row[4]-row[1]-row[2])/2+1
function less_count(a,b,c,d)
    num=max(0,min(b,c-1)-a+1)*(d-c+1)
    lo=max(a,c); hi=min(b,d-1)
    if lo<=hi
        num+=(hi-lo+1)*d-((lo+hi)*(hi-lo+1))÷2
    end
    num,(b-a+1)*(d-c+1)
end
function conflict_probability(x,y)
    p,q=less_count(x[3],x[4],y[1],y[2])
    r,s=less_count(y[3],y[4],x[1],x[2])
    num=q*s-p*s-r*q
    @assert 0<=num<=q*s
    num/(q*s)
end
function checked(result)
    obj,scores,status=result
    status=="OPTIMAL" || error("LP termination status: "*status)
    @assert isfinite(obj) && all(isfinite,scores)
    @assert all(x->-1e-6<=x<=1+1e-6,scores)
    obj,scores
end
function solve_ds(sp,w,m)
    ps,pe,_=coefficients(sp,m)
    checked(LP.lp_solution_original_from_bounds(ps,pe,w,m,sp[:,1],sp[:,2],sp[:,3],sp[:,4]))
end
solve_cd(po,w)=checked(LP.lp_solution_conservative(po,w))

function auxiliary_bounds(sp,w,m,po,pes)
    dualobj,mu=LP.envelope_dual(sp,w,m)
    @assert isapprox(dualobj,pes;atol=1e-6,rtol=1e-7)
    @assert minimum(mu)>=-1e-7
    mu_bound=sum(mu[r]*(1+sum(((sp[i,1]<=r<=sp[i,2])+(sp[i,3]<=r<=sp[i,4]))*(1-po[i,r]) for i in eachindex(w))) for r in 1:m)
    pstar=minimum(filter(>(0.),vec(po)))
    lengths=vec(sum(po;dims=2)); squares=vec(sum(po.^2;dims=2))
    dual1=sum(maximum((w[i]/lengths[i] for i in eachindex(w) if po[i,r]>0);init=0.) for r in 1:m)
    dual2=sum(maximum((po[i,r]*w[i]/squares[i] for i in eachindex(w) if po[i,r]>0);init=0.) for r in 1:m)
    (p_star=pstar,alpha_pes_over_pstar=pes/pstar,mu_pes_bound=mu_bound,dual1=dual1,dual2=dual2)
end

"Public policy information. It never contains hidden unaccepted endpoints."
mutable struct PolicyState
    method::Symbol
    supports::Matrix{Int}
    weights::Vector{Float64}
    m::Int
    remaining::Vector{Int}
    original_occupation::Matrix{Float64}
    initial_scores::Union{Nothing,Vector{Float64}}
    decisions::Int
    solves::Int
    cache_hits::Int
end
function PolicyState(method,sp,w,m,po,initial_scores=nothing)
    PolicyState(method,copy(sp),w,m,collect(eachindex(w)),po,initial_scores,0,0,0)
end
is_ds(st)=startswith(string(st.method),"dsrse_")
function choose!(st::PolicyState)
    ids=st.remaining; sp=st.supports; w=st.weights
    @assert !isempty(ids) && issorted(ids)
    scores=if endswith(string(st.method),"ratio")
        [w[i]/expected_length(view(sp,i,:)) for i in ids]
    elseif endswith(string(st.method),"weight")
        [w[i]-sum((w[j]*(is_ds(st) ? conflict_probability(view(sp,i,:),view(sp,j,:)) :
                  overlap(sp[i,1],sp[i,4],sp[j,1],sp[j,4])) for j in ids if j!=i);init=0.) for i in ids]
    else
        if st.decisions==0 && st.initial_scores!==nothing
            st.cache_hits+=1
            st.initial_scores
        else
            st.solves+=1
            is_ds(st) ? solve_ds(sp[ids,:],w[ids],st.m)[2] :
                        solve_cd(st.original_occupation[ids,:],w[ids])[2]
        end
    end
    @assert all(isfinite,scores)
    st.decisions+=1
    ids[argmax(scores)] # first maximum; no rounding or score threshold
end
function observe!(st::PolicyState,chosen,s,e,survivors)
    @assert chosen in st.remaining
    @assert issorted(survivors) && all(j->j!=chosen && j in st.remaining,survivors)
    if is_ds(st)
        for j in survivors
            if e<st.supports[j,2]
                st.supports[j,1]=max(st.supports[j,1],e+1)
            elseif s>st.supports[j,3]
                st.supports[j,4]=min(st.supports[j,4],s-1)
            else
                error("Survival inconsistent with a task's mandatory core")
            end
            a,b,c,d=st.supports[j,:]; @assert a<=b<=c<=d
        end
    end
    st.remaining=survivors
end

"Environment alone sees the complete, fixed realization. Each policy starts afresh."
function evaluate(method,sp,w,m,starts,ends,po,initial_scores=nothing)
    st=PolicyState(method,sp,w,m,po,initial_scores)
    accepted=Int[]
    while !isempty(st.remaining)
        i=choose!(st); s=starts[i]; e=ends[i]
        @assert all(j->!overlap(s,e,starts[j],ends[j]),accepted)
        push!(accepted,i)
        survivors=if is_ds(st)
            [j for j in st.remaining if j!=i && !overlap(s,e,starts[j],ends[j])]
        else
            [j for j in st.remaining if j!=i && !overlap(s,e,sp[j,1],sp[j,4])]
        end
        observe!(st,i,s,e,survivors)
        # These are environment-side checks, never information passed to choose!.
        for j in survivors
            @assert st.supports[j,1]<=starts[j]<=st.supports[j,2]<=st.supports[j,3]<=ends[j]<=st.supports[j,4]
        end
    end
    (reward=sum(w[accepted];init=0.),accepted=accepted,solves=st.solves,cache_hits=st.cache_hits)
end

include("Inputs.jl")
include("Run.jl")
include("Summarize.jl")
end
