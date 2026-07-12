#!/usr/bin/env julia

# Asymptotic illustration for
#     min x^4 - x^2 + 0.2x,   x in [-1,1].

using JuMP, MosekTools, LinearAlgebra, Printf, Plots
import MathOptInterface as MOI

# Solve one order-r log-det regularized moment relaxation.
function solve_relaxation(r, epsilon)
    model = Model(MosekTools.Optimizer)
    set_silent(model)

    @variable(model, y[1:(2r + 1)])
    @variable(model, logdet_M)
    @variable(model, logdet_G)

    M = [y[i + j + 1] for i in 0:r, j in 0:r]
    G = [y[i + j + 1] - y[i + j + 3]
         for i in 0:(r - 1), j in 0:(r - 1)]

    @constraint(model,
        vcat(logdet_M, 1.0, triangle_vec(M)) in
        MOI.LogDetConeTriangle(r + 1))
    @constraint(model,
        vcat(logdet_G, 1.0, triangle_vec(G)) in
        MOI.LogDetConeTriangle(r))
    @constraint(model, y[1] == 1.0)

    @objective(model, Min,
        y[5] - y[3] + 0.2y[2] - epsilon * (logdet_M + logdet_G))

    optimize!(model)
    status = termination_status(model)
    if !has_values(model)
        error("MOSEK returned no solution at r=$r (status: $status)")
    elseif !(status in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL))
        @warn "Using MOSEK's last iterate" r status
    end
    return value.(y), status
end

# p_t(x) = b_t(x)'(M_t + tau I)^(-1)b_t(x).
function christoffel_curve(Mt, tau, grid)
    t = size(Mt, 1) - 1
    B = [x^k for x in grid, k in 0:t]
    X = (Symmetric(Mt) + tau * I) \ B'
    return vec(sum(B .* X', dims=2))
end

# Newton's method for the negative minimizer: 4x^3 - 2x + 0.2 = 0.
xstar = -0.8
for _ in 1:20
    global xstar -= (4xstar^3 - 2xstar + 0.2) / (12xstar^2 - 2)
end

r_values = [4, 6, 8, 10]
epsilon0 = 1e-2
frobenius_errors = Float64[]
spectral_errors = Float64[]
results = NamedTuple[]

@printf("x* = %.10f\n\n", xstar)
println(" r  t      epsilon       ||dM||F       ||dM||2       n_t^-3    ratio    status")

for r in r_values
    epsilon = epsilon0 * r^(-2.0)       # epsilon_r = epsilon0 r^-(n+1), n = 1
    t = max(1, floor(Int, log(r)))       # natural logarithm, as in the attachment
    y, status = solve_relaxation(r, epsilon)

    Mt = [y[i + j + 1] for i in 0:t, j in 0:t]
    bstar = [xstar^k for k in 0:t]
    Mt_star = bstar * bstar'
    delta = Mt - Mt_star

    push!(frobenius_errors, norm(delta))
    spectral_error = opnorm(Symmetric(delta), 2)
    push!(spectral_errors, spectral_error)

    # Choose tau between ||Delta M_t||_2 and n_t^(-3) when that window is open.
    n_t = t + 1
    upper_scale = n_t^(-3.0)
    window_open = 0 < spectral_error < upper_scale
    tau = window_open ? sqrt(spectral_error * upper_scale) : NaN
    gamma = window_open ? spectral_error / tau : NaN
    beta = window_open ? 1 / (1 - gamma) : NaN
    ratio = spectral_error / upper_scale
    push!(results, (; r, t, Mt, spectral_error, upper_scale, tau,
                    gamma, beta, n_t, window_open))

    @printf("%2d %2d   %10.3e   %10.3e   %10.3e   %9.3e  %6.3f   %s\n",
            r, t, epsilon, frobenius_errors[end], spectral_error,
            upper_scale, ratio, status)
end

# Three separate theorem-regime figures.
grid = collect(range(-1.0, 1.0; length=2001))
c = grid .^ 4 .- grid .^ 2 .+ 0.2grid
colors = palette(:tab10)[1:length(r_values)]

p1 = plot(grid, c; color=:black, linewidth=2, label="c(x)",
          xlabel="x", title="(a) theorem-aligned sublevel sets")
vline!(p1, [xstar]; color=:black, linestyle=:dot, label="x*")

p2 = plot(; xlabel="x", ylabel="value", yscale=:log10,
          title="Shifted Christoffel polynomials and thresholds",
          legend=:topleft)

valid_results = filter(q -> q.window_open, results)
isempty(valid_results) && error("The theorem shift window is closed for every r")

for (j, result) in enumerate(valid_results)
    curve = christoffel_curve(result.Mt, result.tau, grid)
    threshold = result.beta * result.n_t
    label = "r=$(result.r), t=$(result.t)"

    plot!(p2, grid, curve; color=colors[j], linewidth=2,
          label="p: " * label)
    hline!(p2, [threshold]; color=colors[j], linestyle=:dash,
           linewidth=2, label="beta*n_t: " * label)

    # Draw each sublevel set as a horizontal colored segment.
    level = minimum(c) - 0.05j
    segment = ifelse.(curve .<= threshold, level, NaN)
    plot!(p1, grid, segment; color=colors[j], linewidth=6, label=label)
end

valid_r = [q.r for q in valid_results]
p3 = plot(valid_r, [q.spectral_error for q in valid_results];
          xscale=:log10, yscale=:log10,
          marker=:circle, linewidth=2, label="||Delta M_t||_2",
          xlabel="r", title="(c) shift-window diagnostic")
plot!(p3, valid_r, [q.tau for q in valid_results];
      marker=:square, linewidth=2, label="tau_(t,r)")
plot!(p3, valid_r, [q.upper_scale for q in valid_results];
      marker=:utriangle, linewidth=2,
      label="n_t^(-3)")

savefig(p1, "sublevel_sets.pdf")
savefig(p2, "shifted_christoffel_polynomials.pdf")
savefig(p3, "shift_window.pdf")

display(p1)
display(p2)
display(p3)

println("\nSaved three plots:")
println("  sublevel_sets.pdf")
println("  shifted_christoffel_polynomials.pdf")
println("  shift_window.pdf")
