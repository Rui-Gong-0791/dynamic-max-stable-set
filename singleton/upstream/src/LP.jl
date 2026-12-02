module LP
using JuMP, HiGHS
import MathOptInterface as MOI
function configure!(model)
    set_silent(model)
    set_optimizer_attribute(model,"primal_feasibility_tolerance",1e-7)
    set_optimizer_attribute(model,"dual_feasibility_tolerance",1e-7)
    set_optimizer_attribute(model,"ipm_optimality_tolerance",1e-8)
    set_optimizer_attribute(model,"solver","choose")
    set_optimizer_attribute(model,"random_seed",0)
    set_optimizer_attribute(model,"threads",1)
    return model
end
function lp_solution_conservative(P_occ::AbstractMatrix, weights::AbstractVector)
    optimizer = HiGHS.Optimizer
    optimizer === nothing && return NaN, fill(NaN, length(weights)), "NO_OPTIMIZER"
    m = size(P_occ, 2); n = size(P_occ, 1)
    model = Model(optimizer)
    configure!(model)
    @variable(model, x[1:n] >= 0)
    @constraint(model, [k=1:m], sum(P_occ[i,k] * x[i] for i in 1:n) <= 1)
    @objective(model, Max, sum(weights[i]*x[i] for i in 1:n))
    optimize!(model)
    status = termination_status(model)
    if status != MOI.OPTIMAL
        return NaN, fill(NaN, n), string(status)
    end
    @assert has_values(model)
    return objective_value(model), value.(x), string(status)
end


function lp_solution_original_from_bounds(P_s::AbstractMatrix, P_e::AbstractMatrix,
    weights::AbstractVector, m::Int, a::Vector{Int}, b::Vector{Int}, c::Vector{Int}, d::Vector{Int})

    optimizer = HiGHS.Optimizer
    optimizer === nothing && return NaN, fill(NaN, length(weights)), "NO_OPTIMIZER"
    n = length(weights)
    T = min(n, m)
    model = Model(optimizer)
    configure!(model)
    @variable(model, x[1:n, 1:T] >= 0)
    @variable(model, x_ts[1:n, 1:m, 1:T] >= 0)
    @variable(model, x_te[1:n, 1:m, 1:T] >= 0)

    @constraint(model, [i=1:n, t=1:T], x[i,t] == sum(x_ts[i,k,t] for k in 1:m))
    @constraint(model, [i=1:n, t=1:T], x[i,t] == sum(x_te[i,k,t] for k in 1:m))

    for i in 1:n, t in 1:T, k in 1:m
        if k < a[i] || k > b[i]
            @constraint(model, x_ts[i,k,t] == 0)
        end
        if k < c[i] || k > d[i]
            @constraint(model, x_te[i,k,t] == 0)
        end
    end

    @constraint(model, [k=1:m],
        sum(sum(x[i,t] for t in 1:T) for i in 1:n if a[i] <= k <= d[i]) -
        sum(sum(sum(x_ts[i,ℓ,t] for ℓ in (k+1):b[i]) for t in 1:T) for i in 1:n if a[i] <= k <= b[i]) -
        sum(sum(sum(x_te[i,ℓ,t] for ℓ in c[i]:(k-1)) for t in 1:T) for i in 1:n if c[i] <= k <= d[i])
        <= 1)

    @constraint(model, [i=1:n, k=1:m], sum(x_ts[i,k,t] for t in 1:T) <= P_s[i,k])
    @constraint(model, [i=1:n, k=1:m], sum(x_te[i,k,t] for t in 1:T) <= P_e[i,k])

    @objective(model, Max, sum(weights[i]*sum(x[i,t] for t in 1:T) for i in 1:n))
    optimize!(model)
    status = termination_status(model)
    if status != MOI.OPTIMAL
        return NaN, fill(NaN, n), string(status)
    end
    return objective_value(model), value.(x[:, 1]), string(status)
end


function weighted_interval_scheduling(starts::Vector{<:Real}, ends::Vector{<:Real}, weights::Vector{<:Real})
    n = length(starts)
    if n == 0; return 0.0 end
    idxs = sortperm(ends)
    s = starts[idxs]; e = ends[idxs]; w = weights[idxs]
    p = zeros(Int, n)
    for j in 1:n
        i = searchsortedlast(e, s[j] - 1e-8)
        p[j] = i
    end
    opt = zeros(Float64, n+1)
    for j in 1:n
        opt[j+1] = max(opt[j], w[j] + opt[p[j]+1])
    end
    return opt[n+1]
end

function envelope_dual(sp,w,m)
    model=Model(HiGHS.Optimizer); configure!(model)
    @variable(model, mu[1:m]>=0)
    @constraint(model,[i=1:length(w)],sum(mu[r] for r in sp[i,1]:sp[i,4])>=w[i])
    @objective(model,Min,sum(mu))
    optimize!(model)
    termination_status(model)==MOI.OPTIMAL || error("Envelope dual failed")
    objective_value(model),value.(mu)
end


end
