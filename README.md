# Polynomial optimizer support estimator

Minimal Julia/MOSEK illustration of a log-det regularized moment-SOS
relaxation for

\[
\min_{x\in[-1,1]} c(x), \qquad c(x)=x^4-x^2+0.2x.
\]

At relaxation order `r`, the script solves

\[
\min_y L_y(c)-\varepsilon_r\left(
\log\det M_r(y)+\log\det M_{r-1}((1-x^2)y)
\right), \qquad y_0=1.
\]

The numerical illustration uses

\[
\varepsilon_r=10^{-2}r^{-2}, \qquad
t(r)=\max\{1,\lfloor\log r\rfloor\},
\]

and, whenever the finite-order window is open,

\[
\|\Delta M_t\|_2<\tau_{t,r}<n_t^{-3}, \qquad
\tau_{t,r}=\sqrt{\|\Delta M_t\|_2n_t^{-3}}.
\]

It plots the shifted Christoffel polynomial

\[
p_t^\varepsilon(x)=b_t(x)^\top
(M_t(y_r^\varepsilon)+\tau_{t,r}I)^{-1}b_t(x)
\]

together with the theorem threshold `beta_{t,r} n_t` for several `(r,t)`.

## Requirements

- Julia 1.10 or later
- JuMP
- MosekTools
- Plots
- a valid MOSEK license

## Run

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. logdet_pop_1d_mosek.jl
```

## Outputs

- `shifted_christoffel_polynomials.pdf`: shifted Christoffel curves and thresholds
- `sublevel_sets.pdf`: corresponding support-estimator sublevel sets
- `shift_window.pdf`: diagnostic for the admissible shift window

The main implementation is in `logdet_pop_1d_mosek.jl`.
