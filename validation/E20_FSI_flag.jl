# # Validation example 20: fluid–structure interaction, the Turek–Hron flag (monolithic ALE)
#
# Checks of the formulation of the short tutorial `fsi_flag.jl`: a channel with a rigid cylinder and an elastic flag
# clamped behind it (Turek & Hron 2006), with the fluid on a moving mesh (arbitrary Lagrangian–Eulerian), the flag a
# compressible neo-Hookean solid whose displacement follows from its velocity with the BDF2 formula (it is not an
# unknown), and fluid, flag and mesh solved in one system. The forms are those of the tutorial; here they are built by
# a function so that the mesh motion, the mesh weight and the stabilisation can be changed.
#
# - FSI1 (Re = 20) against the four reference values of the benchmark, marched in time to the steady state (the
#   displacement of the flag comes from integrating its velocity, so there is no static version of these forms);
# - the tangent against a finite difference of the residual, for every block (mesh, momentum, mass), for the
#   momentum rows of the fluid alone and for the SUPG + LSIC stabilisation alone;
# - the first 0.3 s of FSI2 with the mesh of the tutorial (ARAP + log barrier) and with Ortigosa's distortion energy
#   linearised at the previous step ("version A"), against the saved history of the long run and against each other;
#   five steps with SUPG + LSIC; the mesh weight 1e-14 instead of 1e-12;
# - by hand, each about an hour (constants `LONG`, `COMPARE_MESH`, `STAB`): FSI2 to the periodic regime against the
#   benchmark (`LONG` rewrites `data/reference/fsi_flag_fsi2.csv`, the history of the long run of the tutorial), the
#   same with version A and with a Laplace equation for the mesh (which inverts an element near t = 8.7 s), and with
#   SUPG + LSIC.
#
# Measured on the MultiSimO Mac (Intel i9-9880H, 4 Julia threads, Julia 1.13.4, HyperFEM 0.4.2, HyperFEMKernels
# 0.3.1, Gridap 0.20.8): 48 615 unknowns (51 231 when the displacement of the flag was an unknown, with the row
# ∂t u = v; both give the same FSI2 history to 1e-6 over the first 5 s); FSI2 2–3 Newton iterations per step of 1.4–2 s; the long run
# 36 min without frames. Results (December 2026), mean ± amplitude over the last 3 s with BDF(2), Δt = 0.01:
# uy(A) = 1.20 ± 82.2 mm at 1.92 Hz without stabilisation and 1.10 ± 84.6 mm at 1.91 Hz with SUPG + LSIC (SUPG alone
# 85.2 mm), against 1.23 ± 80.6 mm at 2.0 Hz in the benchmark; drag amplitude 76.1, 80.4 and 81.5 N/m (73.75). A
# design study (mesh weight 1e-14, last 1.5 s) gave: version A, ARAP and a nonlinear mesh with a second-gradient term
# agree to 0.5 %; Theta(0.5 + Δt) and BDF(2) agreed to 0.3 % in uy, with a lift amplitude of 225 and 243 N/m with
# Δt = 0.01 and 230 and 233 with Δt = 0.005 (benchmark 234.2). The formula of the flag is that of BDF, so Theta is no
# longer compared here.
using HyperFEM
using Gridap
using GridapGmsh
using HyperFEMKernels
using LinearAlgebra
using Printf
using Random

const FAST = get(ENV, "HYPERFEM_TUTORIALS_FAST", "0") == "1"   # reduced case for the test suite
const LONG = false           # FSI2 to t = 14 s with the mesh of the tutorial: writes data/reference/fsi_flag_fsi2.csv
const COMPARE_MESH = false   # the same with version A, and the Laplace mesh that fails
const STAB = false           # the same with SUPG + LSIC
outdir = joinpath(@__DIR__, "..", "data", "sims", "E20_FSI_flag")
setupfolder(outdir)

# ## Mesh and data
model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
Γ = BoundaryTriangulation(Ωf, tags="interface")
dΩf, dΩs, dΓ = Measure(Ωf, 4), Measure(Ωs, 4), Measure(Γ, 4)
areas = collect(get_cell_measure(Ωf))
h = CellField(sqrt.(2 .* areas), Ωf)
const μf, μs, νs, Hc = 1.0, 0.5e6, 0.4, 0.41      # Hc: height of the channel
const ρf = 1e3
const reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 2)

# ## Kinematics of the fluid (as in the tutorial) and SUPG + LSIC stabilisation (only here)
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))   # F(∇u), H(F) = cof F, J(F) = det F
dJ(Fu, dGu) = H(Fu) ⊙ dGu
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, c) = Gv ⋅ (H(Fu)' ⋅ c)
divJ(Fu, Gv) = Gv ⊙ H(Fu)
function dΣ(Fu, Gv, p, dGu)
  S, dH = Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv', H(dGu)
  -p * dH + (μf / J(Fu)) * ((Gv ⋅ dH' + dH ⋅ Gv') ⋅ H(Fu) + S ⋅ dH - (dJ(Fu, dGu) / J(Fu)) * (S ⋅ H(Fu)))
end
dconv(Gv, c, dGu) = Gv ⋅ (H(dGu)' ⋅ c)
ddivJ(Gv, dGu) = Gv ⊙ H(dGu)
τh(Fs, cs, h) = (h2 = h * h * J(Fs); 1 / sqrt(4 * (cs ⋅ cs) / h2 + (4μf / (ρf * h2))^2))
τc(Fs, cs, h) = ρf * h * h * J(Fs) / (4 * τh(Fs, cs, h))
supg(Fs, cs, h, Gφ) = τh(Fs, cs, h) * conv(Fs, Gφ, cs)
rM(Fu, vt, Gv, c, gp) = ρf * vt + (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ gp) / J(Fu)
rMc(Fu, Gv, c) = ρf * conv(Fu, Gv, c) / J(Fu)
rMp(Fu, gp) = (H(Fu) ⋅ gp) / J(Fu)
drM(Fu, Gv, c, gp, dGu) = (ρf * dconv(Gv, c, dGu) + H(dGu) ⋅ gp - (dJ(Fu, dGu) / J(Fu)) * (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ gp)) / J(Fu)

function r_fluid(u, v, p, ut, vt, φ, q)
  Fu = F ∘ ∇(u)'
  ∫(ρf * ((J ∘ Fu) * (vt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(v)', v - ut)) ⋅ φ) + (Σ ∘ (Fu, ∇(v)')) ⊙ ∇(φ)' -
    p * ((H ∘ Fu) ⊙ ∇(φ)') - q * (divJ ∘ (Fu, ∇(v)')))dΩf
end
function j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q)
  Fu = F ∘ ∇(u)'
  ∫(ρf * ((dJ ∘ (Fu, ∇(du)')) * (vt ⋅ φ)) + ρf * ((dconv ∘ (∇(v)', v - ut, ∇(du)')) ⋅ φ) -
    ρf * ((conv ∘ (Fu, ∇(v)', dut)) ⋅ φ) + (dΣ ∘ (Fu, ∇(v)', p, ∇(du)')) ⊙ ∇(φ)' - q * (ddivJ ∘ (∇(v)', ∇(du)')))dΩf +
  ∫(ρf * ((J ∘ Fu) * (dvt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(dv)', v - ut)) ⋅ φ) + ρf * ((conv ∘ (Fu, ∇(v)', dv)) ⋅ φ) +
    (Σ ∘ (Fu, ∇(dv)')) ⊙ ∇(φ)' - q * (divJ ∘ (Fu, ∇(dv)')))dΩf - ∫(dp * ((H ∘ Fu) ⊙ ∇(φ)'))dΩf
end
function r_stab(Fs, cs, u, v, p, ut, vt, φ)
  Fu = F ∘ ∇(u)'
  ∫((supg ∘ (Fs, cs, h, ∇(φ)')) ⋅ (rM ∘ (Fu, vt, ∇(v)', v - ut, ∇(p))) +
    (τc ∘ (Fs, cs, h)) * ((divJ ∘ (Fu, ∇(φ)')) * (divJ ∘ (Fu, ∇(v)')) / (J ∘ Fu)))dΩf
end
function j_stab(Fs, cs, u, v, p, ut, vt, du, dv, dp, dut, dvt, φ)
  Fu = F ∘ ∇(u)'
  W, L = supg ∘ (Fs, cs, h, ∇(φ)'), (τc ∘ (Fs, cs, h)) / (J ∘ Fu)
  dφ, dv0 = divJ ∘ (Fu, ∇(φ)'), divJ ∘ (Fu, ∇(v)')
  ∫(W ⋅ (drM ∘ (Fu, ∇(v)', v - ut, ∇(p), ∇(du)')) - W ⋅ (rMc ∘ (Fu, ∇(v)', dut)) +
    L * (((H ∘ ∇(du)') ⊙ ∇(φ)') * dv0 + dφ * (ddivJ ∘ (∇(v)', ∇(du)')) - ((dJ ∘ (Fu, ∇(du)')) / (J ∘ Fu)) * (dφ * dv0)))dΩf +
  ∫(ρf * (W ⋅ dvt) + W ⋅ (rMc ∘ (Fu, ∇(dv)', v - ut)) + W ⋅ (rMc ∘ (Fu, ∇(v)', dv)) + L * (dφ * (divJ ∘ (Fu, ∇(dv)'))) +
    W ⋅ (rMp ∘ (Fu, ∇(dp))))dΩf
end

# Version A of the mesh (Ortigosa): Ψm = (Ī^p − 1)/p + κ Γ(J), Ī = |F|²/(2J), Γ(J) = (J−1)²/2 + (J^-q − 1)/q + (J − 1),
# p = 6, κ = q = 1; its stress Σm and the derivative dΣm of the stress along dF.
const pA, κA, qA = 6.0, 1.0, 1.0
function ΣmA(F)
  Jm, Hm = det(F), H(F); f = (F ⊙ F) / (2Jm); G = F / Jm - ((F ⊙ F) / (2 * Jm^2)) * Hm
  f^(pA - 1) * G + κA * (Jm - Jm^(-qA - 1)) * Hm
end
function dΣmA(F, dF)
  Jm, Hm, n2 = det(F), H(F), F ⊙ F; f = n2 / (2Jm); dJF = Hm ⊙ dF
  G = F / Jm - (n2 / (2 * Jm^2)) * Hm
  dG = dF / Jm - (dJF / Jm^2) * F - ((F ⊙ dF) / Jm^2) * Hm + (n2 * dJF / Jm^3) * Hm - (n2 / (2 * Jm^2)) * H(dF)
  (pA - 1) * f^(pA - 2) * (G ⊙ dF) * G + f^(pA - 1) * dG + κA * ((1 + (qA + 1) * Jm^(-qA - 2)) * dJF * Hm + (Jm - Jm^(-qA - 1)) * H(dF))
end

# ## The problem as a function of the case
# `mesh` is `:arap` (the tutorial), `:A` (version A, linearised at the previous displacement `un`) or `:laplace`; `εm`
# the weight of the mesh in the largest element. `r(u, v, p, ut, vt, un, fl, y)` is the residual, with `fl =
# (Gd0, β)` the flag (the gradient of the known part of d(v) and its coefficient of v) and `y` the test functions;
# `j` its tangent along `(du, dv, dp)` and the derivatives `dut`, `dvt`. `Vd` is the space of the displacement of the
# flag (outside the unknowns).
function fsi(; Um, ρs, mesh=:arap, εm=1e-12, ramp)
  a = CellField(εm .* maximum(areas) ./ areas, Ωf)
  _, P, A = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()
  _, Pm, Am = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()
  Pmesh, Amesh = if mesh === :arap
    (u, un) -> a * (Pm ∘ (F ∘ ∇(u)')), (u, un, du) -> a * ((Am ∘ (F ∘ ∇(u)')) ⋅² ∇(du)')
  elseif mesh === :A
    (u, un) -> a * (dΣmA ∘ (F ∘ ∇(un)', ∇(u)' - ∇(un)') + ΣmA ∘ (F ∘ ∇(un)')), (u, un, du) -> a * (dΣmA ∘ (F ∘ ∇(un)', ∇(du)'))
  elseif mesh === :laplace
    (u, un) -> a * ∇(u)', (u, un, du) -> a * ∇(du)'
  else
    throw(ArgumentError("mesh = :arap, :A or :laplace"))
  end
  r_mesh(u, un, v, ut, ψ) = ∫(Pmesh(u, un) ⊙ ∇(ψ)')dΩf + ∫((ut - v) ⋅ ψ)dΓ
  j_mesh(u, un, du, dv, dut, ψ) = ∫(Amesh(u, un, du) ⊙ ∇(ψ)')dΩf + ∫((dut - dv) ⋅ ψ)dΓ
  r_solid((Gd0, β), v, vt, φ) = ∫(ρs * (vt ⋅ φ) + (P ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⊙ ∇(φ)')dΩs
  j_solid((Gd0, β), v, dv, dvt, φ) = ∫(ρs * (dvt ⋅ φ) + β * (((A ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⋅² ∇(dv)') ⊙ ∇(φ)'))dΩs
  r(u, v, p, ut, vt, un, fl, (ψ, φ, q)) = r_fluid(u, v, p, ut, vt, φ, q) + r_mesh(u, un, v, ut, ψ) + r_solid(fl, v, vt, φ)
  j(u, v, p, ut, vt, un, fl, (du, dv, dp), dut, dvt, (ψ, φ, q)) =
    j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q) + j_mesh(u, un, du, dv, dut, ψ) + j_solid(fl, v, dv, dvt, φ)
  v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
  fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
  bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...)
  bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...)
  Vu, Vv = TestFESpace(Ωf, reffe, bcu, conformity=:H1), TestFESpace(model, reffe, bcv, conformity=:H1)
  Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
  V = MultiFieldFESpace([Vu, Vv, Vp])
  U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vv, bcv, 0.0), TrialFESpace(Vp)])
  Vd = TestFESpace(Ωs, reffe, BoundaryConditions(fixed("clamp")...), conformity=:H1)
  (; r, j, U, V, Vd, bcs=MultiFieldBC([bcu, bcv, NothingBC()]))
end

# Forces on the cylinder and the flag: minus the fluid residual (with the stabilisation, if it is on) tested with e_x
# or e_y on their surface.
Vw = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Vw, VectorValue(1.0, 0.0))), zero(TrialFESpace(Vw, VectorValue(0.0, 1.0)))
function forces(uh, vh, ph, ut, vt; stab=false)
  Fu = F ∘ ∇(uh)'
  f(e) = -sum(stab ? r_fluid(uh, vh, ph, ut, vt, e, 0.0) + r_stab(Fu, vh - ut, uh, vh, ph, ut, vt, e) :
                     r_fluid(uh, vh, ph, ut, vt, e, 0.0))
  (f(ex), f(ey))
end
points = get_cell_points(dΩf)
minJ(uh) = minimum(minimum, (J ∘ (F ∘ ∇(uh)'))(points))
newton() = NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15)
rel(x, y) = abs(x / y - 1)
smooth_ramp(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0

# `run(s; ...)` marches with BDF(2) and a fixed step, as the tutorial (the flag from its velocity, advanced after every
# converged step, and the weights of the stabilisation from the extrapolated state), and records the tip A, the forces
# and min J at every step; it ends (with an exception caught here) when min J ≤ 0.
struct MeshInverted <: Exception; t::Float64; end
bdf(step, Δt) = step == 1 ? (1.0, 0.0, Δt) : (4 / 3, -1 / 3, 2Δt / 3)
function star(ctx)
  e1, e2, ew = ctx.step == 1 ? (1.0, 0.0, 0.0) : (2.0, -1.0, 1 / ctx.Δt)
  cu, cv = ctx[1], ctx[2]
  F ∘ (e1 * ∇(cu.u⁻)' + e2 * ∇(cu.u⁻⁻)'), e1 * cv.u⁻ + e2 * cv.u⁻⁻ - ew * (cu.u⁻ - cu.u⁻⁻)
end
function run(s; Δt, t_end, stab=false, frames=nothing)
  dn, dnm1, nstep = zero(s.Vd), zero(s.Vd), Ref(0)
  function res(ctx)
    nstep[] = ctx.step
    c1, c2, β = bdf(ctx.step, ctx.Δt)
    fl, (Fs, cs) = (c1 * ∇(dn)' + c2 * ∇(dnm1)', β), star(ctx)
    ((u, v, p), y) -> begin
      ut, vt = ∂t(ctx[1], u), ∂t(ctx[2], v)
      r = s.r(u, v, p, ut, vt, ctx[1].u⁻, fl, y)
      stab ? r + r_stab(Fs, cs, u, v, p, ut, vt, y[2]) : r
    end
  end
  function jac(ctx)
    c1, c2, β = bdf(ctx.step, ctx.Δt)
    fl, (Fs, cs) = (c1 * ∇(dn)' + c2 * ∇(dnm1)', β), star(ctx)
    ((u, v, p), (du, dv, dp), y) -> begin
      ut, vt, dut, dvt = ∂t(ctx[1], u), ∂t(ctx[2], v), δ∂t(ctx[1], du), δ∂t(ctx[2], dv)
      j = s.j(u, v, p, ut, vt, ctx[1].u⁻, fl, (du, dv, dp), dut, dvt, y)
      stab ? j + j_stab(Fs, cs, u, v, p, ut, vt, du, dv, dp, dut, dvt, y[2]) : j
    end
  end
  problem = TransientModel(res, jac, s.U, s.V, s.bcs; scheme=BDF(2), nls=newton(), backend=:compiled)
  post = PostProcessor(problem; filepath=frames, name="flag", when=Every(2)) do post
    uh, vh, ph = get_state(post)
    un, vn, _ = get_previous_state(problem)
    d, l = forces(uh, vh, ph, (uh - un) / Δt, (vh - vn) / Δt; stab)
    m = minJ(uh)
    m > 0 || throw(MeshInverted(get_time(post)))
    frames === nothing || write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph; name="fluid")
    uA = uh(Point(0.6, 0.2))
    (; ux=uA[1], uy=uA[2], drag=d, lift=l, Jmin=m)
  end
  function advance_flag(xh, xh⁻)
    c1, c2, β = bdf(nstep[], Δt)
    d = interpolate(c1 * dn + c2 * dnm1 + β * xh[2], s.Vd)
    get_free_dof_values(dnm1) .= get_free_dof_values(dn)
    get_free_dof_values(dn) .= get_free_dof_values(d)
  end
  inverted = try
    solve!(problem; stepping=TimeStepping(; Δt, t_end, maxbisec=0), post, on_converged=advance_flag); nothing
  catch err
    err isa MeshInverted ? err.t : rethrow()
  end
  uh, _, _ = get_state(problem)
  (get_history(post), inverted, (; mesh=uh(Point(0.6, 0.2)), flag=dn(Point(0.6, 0.2))))
end

# ## 1. FSI1, marched to the steady state
# ρs = ρf, mean inflow 0.2 m/s (Re = 20), switched on during 2 s; large steps (BDF2 damps the start-up swing of the
# flag). At the tip the mesh, which follows the flag through the interface condition, and the flag itself coincide.
h1, _, tip1 = run(fsi(; Um=0.3, ρs=1e3, ramp=smooth_ramp); Δt=0.25, t_end=FAST ? 12.0 : 20.0)
ux1, uy1, drag1, lift1 = h1.ux[end], h1.uy[end], h1.drag[end], h1.lift[end]
@printf("FSI1, t = %.1f: ux(A) = %.4e (2.27e-5)  uy(A) = %.4e (8.209e-4)  drag = %.4f (14.295)  lift = %.4f (0.7638)\n",
        h1.time[end], ux1, uy1, drag1, lift1)
@printf("      change over the last second: uy %.1e, lift %.1e; tip: mesh %s, flag %s\n",
        rel(uy1, h1.uy[end-4]), rel(lift1, h1.lift[end-4]), tip1.mesh, tip1.flag)
@assert rel(uy1, h1.uy[end-4]) < 1e-4 && rel(lift1, h1.lift[end-4]) < 1e-4                  # steady
@assert rel(ux1, 2.27e-5) < 0.01 && rel(uy1, 8.209e-4) < 0.01 && rel(drag1, 14.295) < 0.01 && rel(lift1, 0.7638) < 0.01
@assert norm(tip1.mesh - tip1.flag) < 1e-6 * norm(tip1.flag)    # grows slowly with t and the mesh weight: 1e-9 here

# ## 2. The tangent against a finite difference of the residual
# At a random state, with a unit mesh weight (so that the mesh rows are not negligible), time derivatives
# ut = c (u − un), vt = c (v − vn) with fixed un, vn (their derivatives through dut = c du, dvt = c dv) and a flag
# d(v) = Gd0 + β ∇v with random Gd0. Every block of rows separately (mesh and interface ψ, momentum φ, mass q), the
# momentum rows of the fluid alone (on rows that the flag touches its stiffness is much larger and would hide an
# error of a fluid term), and the stabilisation alone. Tolerance 1e-8 (the finite-difference error is ∝ fdh²).
rng = MersenneTwister(20)
s2 = fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, εm=1.0)
rnd(W, sc) = FEFunction(W, sc .* (rand(rng, num_free_dofs(W)) .- 0.5))
X = s2.V
x0 = vcat(1e-3 .* (rand(rng, num_free_dofs(X[1])) .- 0.5), rand(rng, num_free_dofs(X[2])) .- 0.5,
          rand(rng, num_free_dofs(X[3])) .- 0.5)
δ = (rand(rng, length(x0)) .- 0.5) .* (abs.(x0) .+ 1e-3)
un, vn, us, vs = rnd(X[1], 1e-3), rnd(X[2], 1e-3), rnd(X[1], 1e-3), rnd(X[2], 1.0)
fl = (∇(rnd(s2.Vd, 1e-3))', 0.0066)
Fs, cs, c = F ∘ ∇(us)', vs - 3.0 * us, 150.0
n1, n2 = num_free_dofs(X[1]), num_free_dofs(X[2])
blocks = (1:n1, n1+1:n1+n2, n1+n2+1:length(x0))
solid_dofs = unique(reduce(vcat, collect(get_cell_dof_ids(X[2], Ωs))))
fluid_rows = n1 .+ setdiff(1:n2, filter(>(0), solid_dofs))
fdh = 1e-6                                   # truncation error ∝ fdh²: 6e-8 with 1e-4, 1e-10 here
for mesh in (:arap, :A)
  s = fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, εm=1.0, mesh)
  R(x) = ((u, v, p) = FEFunction(X, x); assemble_vector(y -> s.r(u, v, p, c * (u - un), c * (v - vn), un, fl, y), X))
  (u0, v0, p0) = FEFunction(X, x0)
  K = assemble_matrix((dx, y) -> s.j(u0, v0, p0, c * (u0 - un), c * (v0 - vn), un, fl, dx, c * dx[1], c * dx[2], y), X, X)
  fd, an = (R(x0 .+ fdh .* δ) .- R(x0 .- fdh .* δ)) ./ (2fdh), K * δ
  for (rows, name) in zip((blocks..., fluid_rows), ("ψ (mesh, interface)", "φ (momentum)", "q (mass)", "φ of the fluid only"))
    e = norm(fd[rows] - an[rows]) / norm(an[rows])
    @printf("tangent, mesh %s, rows %s: relative difference %.2e\n", mesh, name, e)
    @assert e < 1e-8
  end
end
Rs(x) = ((u, v, p) = FEFunction(X, x); assemble_vector(((ψ, φ, q),) -> r_stab(Fs, cs, u, v, p, c * (u - un), c * (v - vn), φ), X))
(u0, v0, p0) = FEFunction(X, x0)
Ks = assemble_matrix(((du, dv, dp), (ψ, φ, q)) -> j_stab(Fs, cs, u0, v0, p0, c * (u0 - un), c * (v0 - vn), du, dv, dp, c * du, c * dv, φ), X, X)
fd, an = (Rs(x0 .+ fdh .* δ) .- Rs(x0 .- fdh .* δ)) ./ (2fdh), Ks * δ
@printf("tangent of the stabilisation alone: relative difference %.2e\n", norm(fd - an) / norm(an))
@assert norm(fd - an) < 1e-8 * norm(an)

# The mesh row of version A is affine in u with un fixed, so the check above cannot see an error of dΣmA: compare it
# with a central difference of ΣmA at a few deformation gradients.
for k in 1:20
  rngk = MersenneTwister(k)
  Fk = I2D + 0.3 * TensorValue{2,2,Float64}(Tuple(rand(rngk, 4) .- 0.5))
  dF = TensorValue{2,2,Float64}(Tuple(rand(rngk, 4) .- 0.5))
  e = dΣmA(Fk, dF) - (ΣmA(Fk + 1e-6 * dF) - ΣmA(Fk - 1e-6 * dF)) / 2e-6
  @assert sqrt(e ⊙ e) < 1e-6 * sqrt(dΣmA(Fk, dF) ⊙ dΣmA(Fk, dF))
end

# ## 3. FSI2: the first 0.3 s (the whole run below, by hand)
# ρs = 10 ρf, mean inflow 1 m/s (Re = 100), switched on during 2 s. The saved history was written by the formulation
# with the displacement of the flag as an unknown: the two agree to 1e-6 over the first 5 s.
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv")), 1)]
at(h, t) = findmin(abs.(h.time .- t))[2]
sat(t) = saved[findmin(abs.(first.(saved) .- t))[2]]
hA, _, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, mesh=:A); Δt=0.01, t_end=0.3)
hR, _, tipR = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, mesh=:arap); Δt=0.01, t_end=0.3)
for t in (0.1, 0.2, 0.3)
  i, k, sv = at(hR, t), at(hA, t), sat(t)
  @printf("t = %.1f  ARAP: ux = %.5e uy = %.5e drag = %.5f lift = %.5f | A: ux = %.5e  | saved: ux = %.5e\n",
          t, hR.ux[i], hR.uy[i], hR.drag[i], hR.lift[i], hA.ux[k], sv[2])
  @assert rel(hR.ux[i], sv[2]) < 1e-5 && rel(hR.drag[i], sv[4]) < 1e-5 && rel(hR.uy[i], sv[3]) < 1e-5 && rel(hR.lift[i], sv[5]) < 1e-5
  @assert rel(hA.ux[k], hR.ux[i]) < 0.005 && rel(hA.uy[k], hR.uy[i]) < 0.005 && rel(hA.drag[k], hR.drag[i]) < 0.005
end
@assert norm(tipR.mesh - tipR.flag) < 1e-6 * norm(tipR.flag)
# SUPG + LSIC in time: the extrapolated weights (from the second step on) and the forces with the stabilisation.
hS, invS, tipS = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp); Δt=0.01, t_end=0.05, stab=true)
@printf("stabilised, t = 0.05: ux = %.5e drag = %.5f  (not stabilised: ux = %.5e drag = %.5f)\n",
        hS.ux[end], hS.drag[end], hR.ux[at(hR, 0.05)], hR.drag[at(hR, 0.05)])
@assert invS === nothing && length(hS.time) == 5 && norm(tipS.mesh - tipS.flag) < 1e-6 * norm(tipS.flag)
@assert rel(hS.ux[end], hR.ux[at(hR, 0.05)]) < 0.05 && rel(hS.drag[end], hR.drag[at(hR, 0.05)]) < 0.05
# The mesh weight: 1e-14 instead of 1e-12 changes nothing (the mesh does not load the flag).
hW, _, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, εm=1e-14); Δt=0.01, t_end=0.1)
@assert rel(hW.ux[end], hR.ux[at(hR, 0.1)]) < 1e-6 && rel(hW.drag[end], hR.drag[at(hR, 0.1)]) < 1e-6

# ## 4. FSI2 to the periodic regime (by hand)
# Mean ± amplitude over the last 3 s ((max + min)/2 ± (max − min)/2, as the benchmark reports them) and the frequency
# from the upward crossings of the mean.
function periodic(h, key; window=3.0)
  t, y = h.time, getproperty(h, key)
  w = t .>= t[end] - window
  tw, yw = t[w], y[w]
  lo, hi = extrema(yw); m = (hi + lo) / 2
  c = [tw[i] - (yw[i] - m) * (tw[i+1] - tw[i]) / (yw[i+1] - yw[i]) for i in 1:length(yw)-1 if yw[i] < m <= yw[i+1]]
  (; mean=m, amp=(hi - lo) / 2, freq=(length(c) - 1) / (c[end] - c[1]))
end
function report(name, h)
  ux, uy, d, l = periodic(h, :ux), periodic(h, :uy), periodic(h, :drag), periodic(h, :lift)
  @printf("%-28s ux = %.2f ± %.2f mm (%.2f Hz)  uy = %.2f ± %.2f mm (%.2f Hz)  drag = %.2f ± %.2f  lift = %.2f ± %.2f  min J = %.3f\n",
          name, 1e3ux.mean, 1e3ux.amp, ux.freq, 1e3uy.mean, 1e3uy.amp, uy.freq, d.mean, d.amp, l.mean, l.amp, minimum(h.Jmin))
  (; ux, uy, d, l)
end
function check_benchmark(h; uy=0.03)
  r = periodic(h, :uy); r0 = periodic(h, :uy; window=1.5)
  @assert abs(r.amp / r0.amp - 1) < 0.005                                    # periodic: two windows agree
  @assert rel(r.amp, 80.6e-3) < uy && rel(periodic(h, :ux).freq, 3.8) < 0.03 && rel(periodic(h, :drag).mean, 208.83) < 0.03
end
if !FAST && LONG
  hL, inverted, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp); Δt=0.01, t_end=14.0, frames=joinpath(outdir, "arap"))
  @assert inverted === nothing
  report("ARAP, BDF(2), Δt = 0.01", hL); check_benchmark(hL)
  open(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv"), "w") do io
    println(io, "t,ux,uy,drag,lift,Jmin")
    foreach(k -> println(io, join((hL.time[k], hL.ux[k], hL.uy[k], hL.drag[k], hL.lift[k], hL.Jmin[k]), ',')), eachindex(hL.time))
  end
end
if !FAST && COMPARE_MESH
  hL, inverted, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, mesh=:A); Δt=0.01, t_end=14.0)
  @assert inverted === nothing
  report("version A, BDF(2), Δt = 0.01", hL); check_benchmark(hL)
  _, inverted, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp, mesh=:laplace); Δt=0.01, t_end=14.0)
  println("Laplace mesh: an element inverts at t = ", inverted)
  @assert inverted !== nothing && 8.0 < inverted < 9.5
end
if !FAST && STAB
  hL, inverted, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=smooth_ramp); Δt=0.01, t_end=14.0, stab=true)
  @assert inverted === nothing
  report("ARAP, SUPG + LSIC", hL); check_benchmark(hL; uy=0.06)               # 5 % wider than the benchmark
end
