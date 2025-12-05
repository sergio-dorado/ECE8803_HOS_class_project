import Pkg
Pkg.activate(@__DIR__)
##
# ---------------------------------
# DEPENDENCIES
# ---------------------------------
using LinearAlgebra

using ControlSystems
using DataInterpolations

using CairoMakie

using Random
using Distributions
Random.seed!(42)

using CSV, Tables
##
# ---------------------------------
# GENERATING SYNTHETIC DATA
# ---------------------------------
# SADR: experiment length.
Tf = 500;
# SADR: number of measurements.
T = 200;

# SADR: system matrices.
A_ss = [
    -64.695 9.636 6.585 31.864 16.611;
    16.965 -97.122 24.630 31.470 24.057;
    11.735 24.543 -77.105 22.230 18.596;
    1.534 0.920 0.646 -4.665 1.565;
    1.237 1.150 0.883 2.534 -5.805;
]
beta = [0.369; 0.539; 0.539; 12.50; 20.0];

A_s = [
    zeros(5, 5) I(5);
    A_ss -diagm(beta)
];

B_s = [
    0 0;
    0 0;
    0 0;
    0 0;
    0 0;
    0 0;
    0 0;
    0 0;
    0.625 0.00
    0.00 1;
];

# SADR: continuous-time system (for simulation).
sys = ss(A_s, B_s, I, 0)
# SADR: discretization to construct the ground-truth system.
sys_dt = c2d(sys, 0.001)

# SADR: simulation time.
t = 0.1:0.0001:Tf
# SADR: sampling time.
t_samp = 0.1:float(Tf/T):Tf

# ------
# CONTROL INPUT
# ------
u1_vals = 1 .- 2*rand(Bernoulli(0.5), T)
u1 = ConstantInterpolation(u1_vals, t_samp; extrapolation_right=ExtrapolationType.Linear)
u2_vals = 1 .- 2*rand(Bernoulli(0.5), T)
u2 = ConstantInterpolation(u2_vals, t_samp; extrapolation_right=ExtrapolationType.Linear)

u_vals = [u1_vals u2_vals]';

let 
    fig = Figure()

    ax1 = Axis(fig[1, 1], xlabel="t (s)", ylabel=L"u(t)", title="Control Input")

    lines!(ax1, t, u1.(t))    
    lines!(ax1, t, u2.(t))

    fig
end

##
# ---------------------------------
# SIMULATION
# ---------------------------------

u_sim = [u1.(t) u2.(t)]';

y, t, x, uout = lsim(sys, u_sim, t, x0=zeros(10));

x_interp = LinearInterpolation(x, t)

x_meas = x_interp(t_samp) + 0.1^2*randn(10, T)

let 
    fig = Figure()

    ax1 = Axis(fig[1, 1])

    lines!(ax1, x_meas[1, :])
    lines!(ax1, x_meas[2, :])
    lines!(ax1, x_meas[3, :])
    lines!(ax1, x_meas[4, :])
    lines!(ax1, x_meas[5, :])

    lines!(ax1, x_meas[6, :])
    lines!(ax1, x_meas[7, :])
    lines!(ax1, x_meas[8, :])
    lines!(ax1, x_meas[9, :])
    lines!(ax1, x_meas[10, :])

    fig    
end

##
# ---------------------------------
# SAVING SIMULATION RESULTS
# ---------------------------------
# SADR: ground-truth matrices (in discrete-time).
CSV.write(joinpath(@__DIR__, "data", "A.csv"), Tables.table(sys_dt.A))
CSV.write(joinpath(@__DIR__, "data", "B.csv"), Tables.table(sys_dt.B))
# SADR: data matrices.
CSV.write(joinpath(@__DIR__, "data", "X.csv"), Tables.table(x_meas[:, 1:end-1]))
CSV.write(joinpath(@__DIR__, "data", "Xp.csv"), Tables.table(x_meas[:, 2:end]))
CSV.write(joinpath(@__DIR__, "data", "Upsilon.csv"), Tables.table(u_vals[:, 1:end-1]))