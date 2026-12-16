# # Validation example 20: fluid–structure interaction, the Turek–Hron flag (monolithic ALE)
#
# Checks of the formulation of the short tutorial `fsi_flag.jl`: a channel with a rigid cylinder and an elastic flag
# clamped behind it (Turek & Hron 2006), with the fluid on a moving mesh (arbitrary Lagrangian–Eulerian), the flag a
# compressible neo-Hookean solid and both solved in one system. The forms are those of the tutorial; here they are
# built by a function so that the mesh motion, the mesh weight and the time scheme can be changed.
#
# - FSI1 (steady, Re = 20) against the four reference values of the benchmark, solved as a static problem;
# - the tangent against a finite difference of the residual, for every block (fluid, mesh, solid);
# - the first 0.3 s of FSI2 with the mesh of the tutorial (ARAP + log barrier) and with Ortigosa's distortion energy
#   linearised at the previous step ("version A"), against the saved history of the long run and against each other;
# - by hand, each about an hour (constants `LONG`, `COMPARE_MESH`, `COMPARE_TIME`): FSI2 to the periodic regime
#   against the benchmark (it rewrites `data/reference/fsi_flag_fsi2.csv`, the history of the long run of the tutorial;
#   its first 0.3 s are reproduced here to 1e-12), the same with version A
#   and with a Laplace equation for the mesh (which inverts an element near t = 8.7 s), and with `Theta(0.5 + Δt)`
#   and Δt = 0.005.
#
# Measured on the MultiSimO Mac (Intel i9-9880H, 4 Julia threads, Julia 1.13.4, HyperFEM 0.4.2, HyperFEMKernels
# 0.3.1, Gridap 0.20.8): 51 231 unknowns; FSI1 5 Newton iterations; FSI2 2–3 Newton iterations per step of about
# 1 s each (LU of the whole system); the long run about 1 h. Results (December 2026), mean ± amplitude: with ARAP,
# BDF(2), Δt = 0.01, last 3 s, uy(A) = 1.20 ± 82.2 mm at 1.92 Hz against 1.23 ± 80.6 mm at 2.0 Hz in the benchmark.
# A design study (version A, mesh weight 1e-14, last 1.5 s) gave: version A, ARAP and a nonlinear mesh with a
# second-gradient term agree to 0.5 %; Theta(0.5 + Δt) and BDF(2) agree to 0.3 % in uy, differ by up to 2 % in the
# drag and in the mean of ux, and give a lift amplitude of 225 and 243 N/m with Δt = 0.01, 230 and 233 with
# Δt = 0.005 (benchmark 234.2). With Theta the forces below are evaluated at the end of the step while the residual
# is solved at the θ-point, which accounts for part of these differences.
using HyperFEM
using Gridap
using GridapGmsh
using HyperFEMKernels
using LinearAlgebra
using Printf
using Random
using Gridap.FESpaces: get_fe_space

const FAST = get(ENV, "HYPERFEM_TUTORIALS_FAST", "0") == "1"   # reduced case for the test suite
const LONG = false           # FSI2 to t = 14 s with the mesh of the tutorial: writes data/reference/fsi_flag_fsi2.csv
const COMPARE_MESH = false   # the same with version A, and the Laplace mesh that fails
const COMPARE_TIME = false   # Theta(0.5 + Δt), and Δt = 0.005 with both schemes
outdir = joinpath(@__DIR__, "..", "data", "sims", "E20_FSI_flag")
setupfolder(outdir)

# ## Mesh and data
model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
dΩf, dΩs = Measure(Ωf, 4), Measure(Ωs, 4)
areas = collect(get_cell_measure(Ωf))
const μf, μs, νs, Hc = 1.0, 0.5e6, 0.4, 0.41      # Hc: height of the channel
const ρf = 1e3
const reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 2)

# ## Kinematics of the fluid (as in the tutorial)
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))   # F(∇u), H(F) = cof F, J(F) = det F
dJ(Fu, dGu) = H(Fu) ⊙ dGu
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, w) = Gv ⋅ (H(Fu)' ⋅ w)
divJ(Fu, Gv) = Gv ⊙ H(Fu)
function dΣ(Fu, Gv, p, dGu)
  S, dH = Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv', H(dGu)
  -p * dH + (μf / J(Fu)) * ((Gv ⋅ dH' + dH ⋅ Gv') ⋅ H(Fu) + S ⋅ dH - (dJ(Fu, dGu) / J(Fu)) * (S ⋅ H(Fu)))
end
dconv(Gv, w, dGu) = Gv ⋅ (H(dGu)' ⋅ w)
ddivJ(Gv, dGu) = Gv ⊙ H(dGu)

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
# `mesh` is `:arap` (the tutorial), `:A` (version A, linearised at the previous state `un`) or `:laplace`; `εm` the
# weight of the mesh in the largest element. `r(uθ, vθ, p, ut, vt, u, un, y)` is the residual with the fluid and the
# solid at (uθ, vθ) (the new state, or the θ-point of `Theta`), the given time derivatives, and the mesh row at the new
# displacement `u` (and, for version A, the previous one `un`); `j` is its tangent along `(duθ, dvθ, dp)`, `du`, `dut`,
# `dvt`.
function fsi(; Um, ρs, mesh=:arap, εm=1e-12, ramp)
  a = CellField(εm .* maximum(areas) ./ areas, Ωf)
  _, P, A = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()
  _, Pm, Am = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()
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
  r_mesh, j_mesh = if mesh === :arap
    (u, un, ψ) -> ∫(a * ((Pm ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf, (u, un, du, ψ) -> ∫(a * (((Am ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf
  elseif mesh === :A
    (u, un, ψ) -> ∫(a * ((dΣmA ∘ (F ∘ ∇(un)', ∇(u)' - ∇(un)') + ΣmA ∘ (F ∘ ∇(un)')) ⊙ ∇(ψ)'))dΩf,
    (u, un, du, ψ) -> ∫(a * ((dΣmA ∘ (F ∘ ∇(un)', ∇(du)')) ⊙ ∇(ψ)'))dΩf
  elseif mesh === :laplace
    (u, un, ψ) -> ∫(a * (∇(u)' ⊙ ∇(ψ)'))dΩf, (u, un, du, ψ) -> ∫(a * (∇(du)' ⊙ ∇(ψ)'))dΩf
  else
    throw(ArgumentError("mesh = :arap, :A or :laplace"))
  end
  r_solid(u, v, ut, vt, ψ, φ) = ∫(ρs * (vt ⋅ φ) + (P ∘ (F ∘ ∇(u)')) ⊙ ∇(φ)' + (ut - v) ⋅ ψ)dΩs
  j_solid(u, du, dv, dut, dvt, ψ, φ) = ∫(ρs * (dvt ⋅ φ) + ((A ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(φ)' + dut ⋅ ψ - dv ⋅ ψ)dΩs
  r(uθ, vθ, p, ut, vt, u, un, (ψ, φ, q)) = r_fluid(uθ, vθ, p, ut, vt, φ, q) + r_mesh(u, un, ψ) + r_solid(uθ, vθ, ut, vt, ψ, φ)
  j(uθ, vθ, p, ut, vt, u, un, (duθ, dvθ, dp), du, dut, dvt, (ψ, φ, q)) =
    j_fluid(uθ, vθ, p, ut, vt, duθ, dvθ, dp, dut, dvt, φ, q) + j_mesh(u, un, du, ψ) + j_solid(uθ, duθ, dvθ, dut, dvt, ψ, φ)
  v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
  fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
  bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...)
  bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...)
  Vu, Vv = TestFESpace(model, reffe, bcu, conformity=:H1), TestFESpace(model, reffe, bcv, conformity=:H1)
  Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
  V = MultiFieldFESpace([Vu, Vv, Vp])
  U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vv, bcv, 0.0), TrialFESpace(Vp)])
  (; r, j, r_fluid, U, V, bcs=MultiFieldBC([bcu, bcv, NothingBC()]))
end

# Forces on the cylinder and the flag: minus the fluid residual tested with e_x or e_y on their surface.
Vw = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Vw, VectorValue(1.0, 0.0))), zero(TrialFESpace(Vw, VectorValue(0.0, 1.0)))
forces(s, uh, vh, ph, ut, vt) = (-sum(s.r_fluid(uh, vh, ph, ut, vt, ex, 0.0)), -sum(s.r_fluid(uh, vh, ph, ut, vt, ey, 0.0)))
points = get_cell_points(dΩf)
minJ(uh) = minimum(minimum, (J ∘ (F ∘ ∇(uh)'))(points))
newton() = NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15)
rel(x, y) = abs(x / y - 1)

# ## 1. FSI1, steady
# ρs = ρf, mean inflow 0.2 m/s (Re = 20), the inflow applied in one load step. Static forms: ut = vt = 0.
s1 = fsi(; Um=0.3, ρs=1e3, ramp=Λ -> Λ)
static_res(s) = Λ -> ((u, v, p), y) -> s.r(u, v, p, 0.0 * u, 0.0 * v, u, u, y)
static_jac(s) = Λ -> ((u, v, p), dx, y) -> s.j(u, v, p, 0.0 * u, 0.0 * v, u, u, dx, dx[1], 0.0 * dx[1], 0.0 * dx[2], y)
nls1 = newton()
fsi1 = StaticNonlinearModel(static_res(s1), static_jac(s1), s1.U, s1.V, s1.bcs; nls=nls1, backend=:compiled)
solve!(fsi1; stepping=LoadStepping(nsteps=1, maxbisec=4))
uh, vh, ph = get_state(fsi1)
uA = uh(Point(0.6, 0.2))
drag, lift = forces(s1, uh, vh, ph, 0.0 * uh, 0.0 * vh)
@printf("FSI1: ux(A) = %.4e (2.27e-5)  uy(A) = %.4e (8.209e-4)  drag = %.4f (14.295)  lift = %.4f (0.7638)  Newton %d\n",
        uA[1], uA[2], drag, lift, num_iterations(nls1))
@assert rel(uA[1], 2.27e-5) < 0.01 && rel(uA[2], 8.209e-4) < 0.01 && rel(drag, 14.295) < 0.01 && rel(lift, 0.7638) < 0.01
@assert num_iterations(nls1) <= 7                                   # 5 with the exact tangent

# The mesh weight: 1e-14 instead of 1e-12 changes nothing (the mesh does not load the flag).
s1b = fsi(; Um=0.3, ρs=1e3, ramp=Λ -> Λ, εm=1e-14)
fsi1b = StaticNonlinearModel(static_res(s1b), static_jac(s1b), s1b.U, s1b.V, s1b.bcs; nls=newton(), backend=:compiled)
solve!(fsi1b; stepping=LoadStepping(nsteps=1, maxbisec=4))
@assert rel(get_state(fsi1b)[1](Point(0.6, 0.2))[2], uA[2]) < 1e-5

# ## 2. The tangent against a finite difference of the residual
# At the FSI1 state, with a unit mesh weight (so that the mesh rows are not negligible) and nonzero time derivatives
# (ut, vt are fixed fields here; their own derivatives are checked through dut = du/Δt, dvt = dv/Δt). Every block of
# rows (mesh and kinematics ψ, momentum φ, mass q) separately, and the momentum rows of the fluid alone (on rows
# that the solid touches its stiffness is 1e3 times larger and would hide an error of a fluid term). Tolerance 1e-8:
# every term of the fluid tangent removed or with its sign changed gives 1e-7 to 1e-2.
X = get_fe_space(get_state(fsi1))
x0 = copy(get_free_dof_values(get_state(fsi1)))
n1, n2 = num_free_dofs(s1.V[1]), num_free_dofs(s1.V[2])
blocks = (1:n1, n1+1:n1+n2, n1+n2+1:length(x0))
δ = (rand(MersenneTwister(20), length(x0)) .- 0.5) .* (abs.(x0) .+ 1e-6 * maximum(abs, x0))
# momentum rows of the fluid only: those of the velocity dofs that no solid cell touches
Vv1 = s1.V[2]
solid_dofs = unique(reduce(vcat, collect(get_cell_dof_ids(Vv1, Ωs))))
fluid_rows = n1 .+ setdiff(1:n2, filter(>(0), solid_dofs))
for mesh in (:arap, :A)
  s = fsi(; Um=0.3, ρs=1e3, ramp=Λ -> Λ, εm=1.0, mesh)
  un, c = FEFunction(X, 0.9 .* x0)[1], 100.0                 # "previous" displacement; ut = c (u - un), vt = 0.1 c v
  R(x) = ((ux, vx, px) = FEFunction(X, x); assemble_vector(y -> s.r(ux, vx, px, c * (ux - un), 0.1c * vx, ux, un, y), s.V))
  (u0, v0, p0) = FEFunction(X, x0)
  Jm = assemble_matrix((dx, y) -> s.j(u0, v0, p0, c * (u0 - un), 0.1c * v0, u0, un, dx, dx[1], c * dx[1], 0.1c * dx[2], y), X, s.V)
  h = 1e-5
  fd, an = (R(x0 .+ h .* δ) .- R(x0 .- h .* δ)) ./ (2h), Jm * δ
  for (rows, name) in zip((blocks..., fluid_rows), ("ψ (mesh, kinematics)", "φ (momentum)", "q (mass)", "φ of the fluid only"))
    e = norm(fd[rows] - an[rows]) / norm(an[rows])
    @printf("tangent, mesh %s, rows %s: relative difference %.2e\n", mesh, name, e)
    @assert e < 1e-8
  end
end

# The mesh row of version A is affine in u with un fixed, so the check above cannot see an error of dΣmA: compare it
# with a central difference of ΣmA at a few deformation gradients.
for k in 1:20
  rng = MersenneTwister(k)
  Fk = I2D + 0.3 * TensorValue{2,2,Float64}(Tuple(rand(rng, 4) .- 0.5))
  dF = TensorValue{2,2,Float64}(Tuple(rand(rng, 4) .- 0.5))
  h = 1e-6
  fd = (ΣmA(Fk + h * dF) - ΣmA(Fk - h * dF)) / (2h)
  e = dΣmA(Fk, dF) - fd
  @assert sqrt(e ⊙ e) < 1e-6 * sqrt(fd ⊙ fd)
end

# ## 3. FSI2: the first 0.3 s (the whole run below, by hand)
# ρs = 10 ρf, mean inflow 1 m/s (Re = 100), switched on during 2 s. `run(s; ...)` marches with `scheme` and records the
# tip A, the forces and min J at every step; it ends (with an exception caught here) when min J ≤ 0.
ramp2(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0
struct MeshInverted <: Exception; t::Float64; end
function run(s; Δt, t_end, scheme=BDF(2), frames=nothing)
  res(ctx) = ((u, v, p), y) -> s.r(field(ctx[1], u), field(ctx[2], v), p, ∂t(ctx[1], u), ∂t(ctx[2], v), u, ctx[1].u⁻, y)
  jac(ctx) = ((u, v, p), (du, dv, dp), y) ->
    s.j(field(ctx[1], u), field(ctx[2], v), p, ∂t(ctx[1], u), ∂t(ctx[2], v), u, ctx[1].u⁻,
        (δfield(ctx[1], du), δfield(ctx[2], dv), dp), du, δ∂t(ctx[1], du), δ∂t(ctx[2], dv), y)
  problem = TransientModel(res, jac, s.U, s.V, s.bcs; scheme, nls=newton(), backend=:compiled)
  post = PostProcessor(problem; filepath=frames, name="flag", when=Every(2)) do post
    uh, vh, ph = get_state(post)
    un, vn, _ = get_previous_state(problem)
    d, l = forces(s, uh, vh, ph, (uh - un) / Δt, (vh - vn) / Δt)
    m = minJ(uh)
    m > 0 || throw(MeshInverted(get_time(post)))
    frames === nothing || write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph; name="fluid")
    uA = uh(Point(0.6, 0.2))
    (; ux=uA[1], uy=uA[2], drag=d, lift=l, Jmin=m)
  end
  inverted = try
    solve!(problem; stepping=TimeStepping(; Δt, t_end), post); nothing
  catch err
    err isa MeshInverted ? err.t : rethrow()
  end
  (get_history(post), inverted)
end
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv")), 1)]
at(h, t) = findmin(abs.(h.time .- t))[2]
sat(t) = saved[findmin(abs.(first.(saved) .- t))[2]]
hA, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=ramp2, mesh=:A); Δt=0.01, t_end=0.3)
hR, _ = run(fsi(; Um=1.5, ρs=1e4, ramp=ramp2, mesh=:arap); Δt=0.01, t_end=0.3)
for t in (0.1, 0.2, 0.3)
  i, k, sv = at(hR, t), at(hA, t), sat(t)
  @printf("t = %.1f  ARAP: ux = %.5e uy = %.5e drag = %.5f lift = %.5f | A: ux = %.5e  | saved: ux = %.5e\n",
          t, hR.ux[i], hR.uy[i], hR.drag[i], hR.lift[i], hA.ux[k], sv[2])
  @assert rel(hR.ux[i], sv[2]) < 0.005 && rel(hR.uy[i], sv[3]) < 0.005 && rel(hR.drag[i], sv[4]) < 0.005 && abs(hR.lift[i] - sv[5]) < 0.005
  @assert rel(hA.ux[k], hR.ux[i]) < 0.005 && rel(hA.uy[k], hR.uy[i]) < 0.005 && rel(hA.drag[k], hR.drag[i]) < 0.005
end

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
function check_benchmark(h; drag=0.03)
  r = periodic(h, :uy); r0 = periodic(h, :uy; window=1.5)
  @assert abs(r.amp / r0.amp - 1) < 0.005                                    # periodic: two windows agree
  @assert rel(r.amp, 80.6e-3) < 0.03 && rel(periodic(h, :ux).freq, 3.8) < 0.03 && rel(periodic(h, :drag).mean, 208.83) < drag
end
if !FAST && LONG
  h, inverted = run(fsi(; Um=1.5, ρs=1e4, ramp=ramp2); Δt=0.01, t_end=14.0, frames=joinpath(outdir, "arap"))
  @assert inverted === nothing
  report("ARAP, BDF(2), Δt = 0.01", h); check_benchmark(h)
  open(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv"), "w") do io
    println(io, "t,ux,uy,drag,lift,Jmin")
    foreach(k -> println(io, join((h.time[k], h.ux[k], h.uy[k], h.drag[k], h.lift[k], h.Jmin[k]), ',')), eachindex(h.time))
  end
end
if !FAST && COMPARE_MESH
  h, inverted = run(fsi(; Um=1.5, ρs=1e4, ramp=ramp2, mesh=:A); Δt=0.01, t_end=14.0)
  @assert inverted === nothing
  report("version A, BDF(2), Δt = 0.01", h); check_benchmark(h)
  _, inverted = run(fsi(; Um=1.5, ρs=1e4, ramp=ramp2, mesh=:laplace); Δt=0.01, t_end=14.0)
  println("Laplace mesh: an element inverts at t = ", inverted)
  @assert inverted !== nothing && 8.0 < inverted < 9.5
end
if !FAST && COMPARE_TIME
  for (name, scheme, Δt) in (("ARAP, Theta, Δt = 0.01", Theta(0.51), 0.01), ("ARAP, BDF(2), Δt = 0.005", BDF(2), 0.005),
                             ("ARAP, Theta, Δt = 0.005", Theta(0.505), 0.005))
    h, inverted = run(fsi(; Um=1.5, ρs=1e4, ramp=ramp2); Δt, t_end=14.0, scheme)
    @assert inverted === nothing
    report(name, h); check_benchmark(h; drag=scheme isa Theta ? 0.05 : 0.03)   # Theta: forces at the end of the step
  end
end
