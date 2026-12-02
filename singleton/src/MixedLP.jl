# Included in MixedExperiment after its frozen upstream module is bound as E.
using JuMP
import MathOptInterface as MOI

"""
    mixed_solve_cd(po, weights, point) -> (objective, scores)

The paper's mixed CDLP. Singleton tasks need an explicit acceptance cap: their
occupation probabilities need not contain a mandatory slot. The interval-only
case dispatches to the original implementation without changing model order.
"""
function mixed_solve_cd(po::AbstractMatrix, weights::AbstractVector, point::BitVector)
    n = length(weights)
    @assert size(po, 1) == length(point) == n
    n == 0 && return (0.0, Float64[])
    !any(point) && return E.solve_cd(po, weights)
    @assert all(isfinite, po) && all(x -> 0 <= x <= 1, po)
    @assert all(isfinite, weights) && all(>=(0), weights)
    @assert all(isapprox(sum(po[i, :]), 1.0; atol=1e-12, rtol=1e-12) for i in findall(point))

    m = size(po, 2)
    model = Model(E.LP.HiGHS.Optimizer)
    E.LP.configure!(model)
    @variable(model, x[1:n] >= 0)
    @constraint(model, [k=1:m], sum(po[i, k] * x[i] for i in 1:n) <= 1)
    # Keep the original variable/capacity order; append the additional point caps.
    @constraint(model, [i=findall(point)], x[i] <= 1)
    @objective(model, Max, sum(weights[i] * x[i] for i in 1:n))
    optimize!(model)
    status = termination_status(model)
    status == MOI.OPTIMAL || error("Mixed CDLP termination status: " * string(status))
    @assert has_values(model)
    E.checked((objective_value(model), value.(x), string(status)))
end

"""
    mixed_solve_ds(sp, weights, m, point, point_pmf) -> (objective, scores)

The paper's mixed DLP with T=min(n,m). Interval tasks retain the original
endpoint-mass formulation. Point tasks use z[i,k,t], the acceptance/slot mass,
with sum_t z[i,k,t] <= point_pmf[i,k]. A point PMF can have holes after survival.
The returned point score is sum_k z[i,k,1], in original task-index order.

For mixed inputs, variables are created in this documented order: interval x,
interval start mass, interval end mass, and singleton slot mass; indices within
each block are increasing task, slot (when present), and stage. No secondary
objective or solution/tie modification is introduced. With no point tasks,
dispatch to the frozen original solver preserves its exact model ordering.
"""
function mixed_solve_ds(sp::Matrix{Int}, weights::AbstractVector, m::Int,
                        point::BitVector, point_pmf::Matrix{Float64})
    n = length(weights)
    @assert size(sp) == (n, 4)
    @assert length(point) == n && size(point_pmf) == (n, m)
    n == 0 && return (0.0, Float64[])
    @assert m >= 1
    !any(point) && return E.solve_ds(sp, weights, m)
    @assert all(isfinite, weights) && all(>=(0), weights)
    @assert all(isfinite, point_pmf) && all(x -> 0 <= x <= 1, point_pmf)
    ints = findall(.!point)
    pts = findall(point)
    @assert all(iszero, point_pmf[ints, :])
    @assert all(isapprox(sum(point_pmf[i, :]), 1.0; atol=1e-12, rtol=1e-12) for i in pts)
    ps, pe, _ = E.coefficients(sp[ints, :], m)
    interval_row = Dict(i => r for (r, i) in enumerate(ints))
    a, b, c, d = sp[:, 1], sp[:, 2], sp[:, 3], sp[:, 4]
    T = min(n, m)
    model = Model(E.LP.HiGHS.Optimizer)
    E.LP.configure!(model)
    @variable(model, x[ints, 1:T] >= 0)
    @variable(model, x_ts[ints, 1:m, 1:T] >= 0)
    @variable(model, x_te[ints, 1:m, 1:T] >= 0)
    @variable(model, z[pts, 1:m, 1:T] >= 0)

    @constraint(model, [i=ints, t=1:T], x[i,t] == sum(x_ts[i,k,t] for k in 1:m))
    @constraint(model, [i=ints, t=1:T], x[i,t] == sum(x_te[i,k,t] for k in 1:m))
    for i in ints, t in 1:T, k in 1:m
        if k < a[i] || k > b[i]
            @constraint(model, x_ts[i,k,t] == 0)
        end
        if k < c[i] || k > d[i]
            @constraint(model, x_te[i,k,t] == 0)
        end
    end
    @constraint(model, [k=1:m],
        sum(sum(x[i,t] for t in 1:T) for i in ints if a[i] <= k <= d[i]) -
        sum(sum(sum(x_ts[i,l,t] for l in (k+1):b[i]) for t in 1:T) for i in ints if a[i] <= k <= b[i]) -
        sum(sum(sum(x_te[i,l,t] for l in c[i]:(k-1)) for t in 1:T) for i in ints if c[i] <= k <= d[i]) +
        sum(sum(z[i,k,t] for t in 1:T) for i in pts) <= 1)
    @constraint(model, [i=ints, k=1:m], sum(x_ts[i,k,t] for t in 1:T) <= ps[interval_row[i],k])
    @constraint(model, [i=ints, k=1:m], sum(x_te[i,k,t] for t in 1:T) <= pe[interval_row[i],k])
    # Nonnegative z with a zero marginal is forced to zero outside point support,
    # including internal holes. These caps also imply total point acceptance <=1.
    @constraint(model, [i=pts, k=1:m], sum(z[i,k,t] for t in 1:T) <= point_pmf[i,k])
    @objective(model, Max,
        sum(weights[i] * sum(x[i,t] for t in 1:T) for i in ints) +
        sum(weights[i] * sum(sum(z[i,k,t] for k in 1:m) for t in 1:T) for i in pts))
    optimize!(model)
    status = termination_status(model)
    status == MOI.OPTIMAL || error("Mixed DLP termination status: " * string(status))
    @assert has_values(model)
    scores = zeros(Float64, n)
    for i in ints
        scores[i] = value(x[i,1])
    end
    for i in pts
        scores[i] = sum(value(z[i,k,1]) for k in 1:m)
    end
    E.checked((objective_value(model), scores, string(status)))
end
