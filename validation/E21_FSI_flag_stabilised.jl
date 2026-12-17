# # Validation example 21: fluid–structure interaction with stabilised linear elements
#
# Checks of the formulation of the short tutorial `fsi_flag_stabilised.jl` (R. Ortigosa's monolithic formulation):
# the Turek–Hron flag with linear elements for the mesh displacement, the velocity and the pressure, the liquid on the
# geometry extrapolated from the two previous steps (linear in every step), SUPG + PSPG + LSIC, the flag displacement
# from its velocity with BDF2 and the mesh inside the Newton loop. The forms are those of the tutorial; here they are
# built by a function so that each stabilisation term can be switched off.
#
# - the tangent against a finite difference of the residual at a random state, for every block of rows (mesh and
#   interface, momentum, mass) and for the momentum rows of the fluid alone; the liquid is linear, so on its rows the
#   difference is only round-off;
# - the pull-backs, the stabilisation parameters and weights at a point of a deformed element against formulas written
#   with F⁻¹, and τm of a stretched and rotated element against its length along the flow;
# - on the mesh at rest, the residual of the liquid (without LSIC) against the Eulerian form of tutorial 11, with
#   its τs;
# - the first 0.3 s of FSI2 against the saved history of the long run; the mesh follows the flag at the tip; the mesh
#   weight 1e-14 instead of 1e-12; five steps with the Newmark flag of the by-hand block, where the mesh must follow
#   the flag too;
# - without PSPG the pressure oscillates from node to node: after 0.6 s its gradient is several times that of the
#   stabilised run, and Newton fails before t = 1.4 s;
# - the saved histories of this tutorial and of tutorial 18 against each other and against the benchmark;
# - by hand (constants): the whole run (`LONG`, about 20 min; it rewrites
#   `data/reference/fsi_flag_stabilised_fsi2.csv`), the whole run without SUPG and without LSIC (`TERMS`), and with
#   the flag integrated by Newmark's rule as in R. Ortigosa's paper, the mesh on the interface by the same
#   trapezoidal rule so that it follows the flag (`NEWMARK`: both Δt = 0.01 and 0.005 reach t = 14 s, with the swing
#   ± 79.1 and ± 79.8 mm and the lift ± 233.8 and ± 230.7 N/m, against ± 78.8 mm and ± 247.6 N/m with BDF2; about
#   50 min for both).
#
# Measured on the MultiSimO Mac (Intel i9-9880H, 4 Julia threads, Julia 1.13.4, HyperFEM 0.4.2, HyperFEMKernels
# 0.3.1): 14 179 unknowns, 2 Newton iterations per step. Whole run, mean ± amplitude over the last 3 s: see the
# table of the tutorial. Without SUPG the swing is 0.6 % wider and the lift 1 % larger; without LSIC the swing is
# 2 % wider and the amplitudes of drag and lift 4 to 5 % larger.
using HyperFEM
using Gridap
using GridapGmsh
using HyperFEMKernels
using LinearAlgebra
using Printf
using Random

const FAST = get(ENV, "HYPERFEM_TUTORIALS_FAST", "0") == "1"   # reduced case for the test suite
const LONG = false      # FSI2 to t = 14 s: writes data/reference/fsi_flag_stabilised_fsi2.csv
const TERMS = false     # the whole run without PSPG, without SUPG and without LSIC
const NEWMARK = false   # the whole run with the flag integrated by Newmark's rule, Δt = 0.01 and 0.005

# ## Mesh and data
model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
Γ = BoundaryTriangulation(Ωf, tags="interface")
dΩf, dΩs, dΓ = Measure(Ωf, 3), Measure(Ωs, 3), Measure(Γ, 3)
areas = collect(get_cell_measure(Ωf))
h = CellField(sqrt.(2 .* areas), Ωf)
const ρf, μf, ρs, μs, νs, Um, Hc = 1e3, 1.0, 1e4, 0.5e6, 0.4, 1.5, 0.41
const reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
Ψ, ∂Ψ∂F, ∂Ψ∂FF = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()
Ψm, ∂Ψm∂F, ∂Ψm∂FF = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))

# ## Liquid and stabilisation (as in the tutorial, with the three switches as arguments)
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, c) = Gv ⋅ (H(Fu)' ⋅ c)
divJ(Fu, Gv) = Gv ⊙ H(Fu)
G(Fu, h) = (Fi = H(Fu)' / J(Fu); (4 / h^2) * (Fi' ⋅ Fi))
τm(Fu, c, h) = 1 / sqrt(c ⋅ (G(Fu, h) ⋅ c) + 4.5 * (μf / ρf)^2 * (G(Fu, h) ⊙ G(Fu, h)))
τc(Fu, c, h) = 1 / (τm(Fu, c, h) * tr(G(Fu, h)))
R(Fu, vt, Gv, c, Gp) = ρf * vt + (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ Gp) / J(Fu)

# `fsi(; ...)` returns the residuals of the tutorial with the given switches (`supg`, `pspg`, `lsic`), the mesh weight
# `εm`, and the spaces and the three weights. `r_fluid(Fu, c, v, p, vt, φ, q)` is linear in `(v, p, vt)`.
function fsi(; εm=1e-12, supg=1.0, pspg=1.0, lsic=1.0)
  a = CellField(εm .* maximum(areas) ./ areas, Ωf)
  wsupg(Fu, c, h, Gφ) = supg * τm(Fu, c, h) * conv(Fu, Gφ, c)
  wpspg(Fu, c, h, Gq) = pspg * (τm(Fu, c, h) / ρf) * (H(Fu) ⋅ Gq)
  wlsic(Fu, c, h) = lsic * ρf * τc(Fu, c, h) / J(Fu)
  r_solid(Gd0, β, v, vt, φ) = ∫(ρs * (vt ⋅ φ) + (∂Ψ∂F ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⊙ ∇(φ)')dΩs
  j_solid(Gd0, β, v, dv, dvt, φ) = ∫(ρs * (dvt ⋅ φ) + β * (((∂Ψ∂FF ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⋅² ∇(dv)') ⊙ ∇(φ)'))dΩs
  r_mesh(u, v, ut, ψ) = ∫(a * ((∂Ψm∂F ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf + ∫((ut - v) ⋅ ψ)dΓ
  j_mesh(u, du, dv, dut, ψ) = ∫(a * (((∂Ψm∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf + ∫((dut - dv) ⋅ ψ)dΓ
  function r_fluid(Fu, c, v, p, vt, φ, q)
    Rh = R ∘ (Fu, vt, ∇(v)', c, ∇(p))
    ∫(ρf * ((J ∘ Fu) * (vt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(v)', c)) ⋅ φ) + (Σ ∘ (Fu, ∇(v)')) ⊙ ∇(φ)' -
      p * ((H ∘ Fu) ⊙ ∇(φ)') - q * (divJ ∘ (Fu, ∇(v)')))dΩf +
    ∫((wsupg ∘ (Fu, c, h, ∇(φ)')) ⋅ Rh - (wpspg ∘ (Fu, c, h, ∇(q))) ⋅ Rh +
      (wlsic ∘ (Fu, c, h)) * ((divJ ∘ (Fu, ∇(φ)')) * (divJ ∘ (Fu, ∇(v)'))))dΩf
  end
  v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
  ramp(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0
  fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
  bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...)
  bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...)
  Vu, Vv = TestFESpace(Ωf, reffe, bcu, conformity=:H1), TestFESpace(model, reffe, bcv, conformity=:H1)
  Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
  V = MultiFieldFESpace([Vu, Vv, Vp])
  U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vv, bcv, 0.0), TrialFESpace(Vp)])
  Vd = TestFESpace(Ωs, reffe, BoundaryConditions(fixed("clamp")...), conformity=:H1)
  (; r_solid, j_solid, r_mesh, j_mesh, r_fluid, wsupg, wpspg, wlsic, U, V, Vu, Vp, Vd, bcs=MultiFieldBC([bcu, bcv, NothingBC()]))
end

Ve = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Ve, VectorValue(1.0, 0.0))), zero(TrialFESpace(Ve, VectorValue(0.0, 1.0)))
points = get_cell_points(dΩf)
newton() = NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15)
rel(x, y) = abs(x / y - 1)

# `run(s; Δt, t_end, newmark)` marches as the tutorial (BDF2 for the liquid and the mesh; the flag by BDF2, or by
# Newmark's average-acceleration rule with its acceleration kept by hand, and then the mesh velocity on the interface
# by the trapezoidal rule too, so that the mesh follows the flag) and records the tip A, the forces, min J
# and the mean nodal pressure gradient. `stopped` is the last time reached if Newton fails, else `nothing`.
bdf(step, Δt) = step == 1 ? (1.0, 0.0, Δt) : (4 / 3, -1 / 3, 2Δt / 3)
function run(s; Δt, t_end, newmark=false)
  dn, dnm1, wn, wnm1, vsn, an = zero(s.Vd), zero(s.Vd), zero(s.Vu), zero(s.Vu), zero(s.Vd), zero(s.Vd)
  now = Ref{Any}()
  # flag displacement d(v) = d0 + β v, with d0 the known part
  coeffs(step) = newmark ? (1.0, 0.0, Δt / 2) : bdf(step, Δt)
  known(step) = newmark ? dn + (Δt / 2) * vsn : (c = coeffs(step); c[1] * dn + c[2] * dnm1)
  function predicted(ctx)
    k1, k2 = ctx.step == 1 ? (1.0, 0.0) : (2.0, -1.0)
    cu, cv = ctx[1], ctx[2]
    F ∘ (k1 * ∇(cu.u⁻)' + k2 * ∇(cu.u⁻⁻)'), k1 * (cv.u⁻ - wn) + k2 * (cv.u⁻⁻ - wnm1)
  end
  accel(v, cv) = newmark ? (2 / Δt) * (v - cv.u⁻) - an : ∂t(cv, v)
  daccel(dv, cv) = newmark ? (2 / Δt) * dv : δ∂t(cv, dv)
  meshvel(u, cu) = newmark ? (2 / Δt) * (u - cu.u⁻) - wn : ∂t(cu, u)
  dmeshvel(du, cu) = newmark ? (2 / Δt) * du : δ∂t(cu, du)
  function res(ctx)
    cu, cv = ctx[1], ctx[2]
    Fu, c = predicted(ctx)
    β = coeffs(ctx.step)[3]
    Gd0 = ∇(known(ctx.step))'
    now[] = (; Fu, c, cu, cv, step=ctx.step)
    ((u, v, p), (ψ, φ, q)) -> begin
      ut, vt = meshvel(u, cu), ∂t(cv, v)
      s.r_fluid(Fu, c, v, p, vt, φ, q) + s.r_mesh(u, v, ut, ψ) + s.r_solid(Gd0, β, v, accel(v, cv), φ)
    end
  end
  function jac(ctx)
    cu, cv = ctx[1], ctx[2]
    Fu, c = predicted(ctx)
    β = coeffs(ctx.step)[3]
    Gd0 = ∇(known(ctx.step))'
    ((u, v, p), (du, dv, dp), (ψ, φ, q)) ->
      s.r_fluid(Fu, c, dv, dp, δ∂t(cv, dv), φ, q) + s.j_mesh(u, du, dv, dmeshvel(du, cu), ψ) +
      s.j_solid(Gd0, β, v, dv, daccel(dv, cv), φ)
  end
  problem = TransientModel(res, jac, s.U, s.V, s.bcs; scheme=BDF(2), nls=newton(), backend=:compiled)
  q0 = zero(s.Vp)
  post = PostProcessor(problem) do post
    uh, vh, ph = get_state(post)
    (; Fu, c, cv) = now[]
    vt = ∂t(cv, vh)
    uA = uh(Point(0.6, 0.2))
    (; ux=uA[1], uy=uA[2], drag=-sum(s.r_fluid(Fu, c, vh, ph, vt, ex, q0)), lift=-sum(s.r_fluid(Fu, c, vh, ph, vt, ey, q0)),
       Jmin=minimum(minimum, (J ∘ (F ∘ ∇(uh)'))(points)), gradp=sqrt(sum(∫(∇(ph) ⋅ ∇(ph))dΩf)))
  end
  function advance(xh, xh⁻)
    uh, vh, _ = xh
    step = now[].step
    β = coeffs(step)[3]
    d = interpolate(known(step) + β * vh, s.Vd)
    w = interpolate(meshvel(uh, now[].cu), s.Vu)
    if newmark
      vs = interpolate(vh, s.Vd)
      get_free_dof_values(an) .= (2 / Δt) .* (get_free_dof_values(vs) .- get_free_dof_values(vsn)) .- get_free_dof_values(an)
      get_free_dof_values(vsn) .= get_free_dof_values(vs)
    end
    get_free_dof_values(dnm1) .= get_free_dof_values(dn)
    get_free_dof_values(dn) .= get_free_dof_values(d)
    get_free_dof_values(wnm1) .= get_free_dof_values(wn)
    get_free_dof_values(wn) .= get_free_dof_values(w)
  end
  stopped = try
    solve!(problem; stepping=TimeStepping(; Δt, t_end, maxbisec=0), post, on_converged=advance)
    times = get_history(post).time                       # Newton failing ends the loop with a warning
    isempty(times) ? 0.0 : times[end] < t_end - Δt / 2 ? times[end] : nothing
  catch err
    isempty(get_history(post).time) ? rethrow() : get_history(post).time[end]
  end
  uh, _, _ = get_state(problem)
  (get_history(post), stopped, (; mesh=uh(Point(0.6, 0.2)), flag=dn(Point(0.6, 0.2))))
end

# ## 1. The tangent against a finite difference of the residual
# At a random state with a unit mesh weight (so that the mesh rows are not negligible), fixed predicted geometry and
# convecting velocity, time derivatives ut = k (u − un), vt = k (v − vn) (their derivatives k du, k dv) and a flag
# d(v) = d0 + β v with random d0. Every block of rows, and the momentum rows of the fluid alone (where the stiffness of
# the flag does not hide a fluid term), assembled by the compiled backend as in the tutorial (Gridap's own assembly
# cannot take the residual `R`, which mixes the velocity and the pressure, in a matrix). Tolerance 1e-8; the step of
# the difference is small, because the error of a central difference grows as its square.
rng = MersenneTwister(21)
s1 = fsi(; εm=1.0)
X = s1.V
rnd(W, sc) = FEFunction(W, sc .* (rand(rng, num_free_dofs(W)) .- 0.5))
x0 = vcat(1e-3 .* (rand(rng, num_free_dofs(X[1])) .- 0.5), rand(rng, num_free_dofs(X[2])) .- 0.5,
          rand(rng, num_free_dofs(X[3])) .- 0.5)
δ = (rand(rng, length(x0)) .- 0.5) .* (abs.(x0) .+ 1e-3)
un, vn, us, vs = rnd(X[1], 1e-3), rnd(X[2], 1e-3), rnd(X[1], 1e-3), rnd(X[2], 1.0)
Gd0, β, k = ∇(rnd(s1.Vd, 1e-3))', 0.0066, 150.0
Fs, cs = F ∘ ∇(us)', vs - 3.0 * us
kres((u, v, p), (ψ, φ, q)) = s1.r_fluid(Fs, cs, v, p, k * (v - vn), φ, q) + s1.r_mesh(u, v, k * (u - un), ψ) +
                             s1.r_solid(Gd0, β, v, k * (v - vn), φ)
kjac((u, v, p), (du, dv, dp), (ψ, φ, q)) = s1.r_fluid(Fs, cs, dv, dp, k * dv, φ, q) + s1.j_mesh(u, du, dv, k * du, ψ) +
                                           s1.j_solid(Gd0, β, v, dv, k * dv, φ)
kop = KernelOperator(kres, kjac, X, X)                   # the compiled assembly of `backend=:compiled`
resx(x) = (b = Gridap.Algebra.allocate_residual(kop, x); Gridap.Algebra.residual!(b, kop, x); copy(b))
K = Gridap.Algebra.allocate_jacobian(kop, x0)
Gridap.Algebra.jacobian!(K, kop, x0)
fdh = 1e-6
fd, an = (resx(x0 .+ fdh .* δ) .- resx(x0 .- fdh .* δ)) ./ (2fdh), K * δ
n1, n2 = num_free_dofs(X[1]), num_free_dofs(X[2])
solid_dofs = unique(reduce(vcat, collect(get_cell_dof_ids(X[2], Ωs))))
fluid_rows = n1 .+ setdiff(1:n2, filter(>(0), solid_dofs))
for (rows, name) in zip((1:n1, n1+1:n1+n2, n1+n2+1:length(x0), fluid_rows),
                        ("ψ (mesh, interface)", "φ (momentum)", "q (mass)", "φ of the fluid only"))
  e = norm(fd[rows] - an[rows]) / norm(an[rows])
  @printf("tangent, rows %s: relative difference %.2e\n", name, e)
  @assert e < 1e-8
end

# ## 2. Pull-backs and stabilisation at a point
# At a point of a deformed element (random F with J > 0) the functions of the tutorial against the same quantities
# written with F⁻¹: ∇ₓv = ∇v F⁻¹, ∇ₓp = F⁻ᵀ∇p, G_ij = (4/h²) Σ_k (F⁻¹)_ki (F⁻¹)_kj, and the three weights times their
# forms against J τm (∇ₓφ)c·R, J (τm/ρf) ∇ₓq·R and J ρf τc (∇ₓ·φ)(∇ₓ·v).
mat(T) = [T[i, j] for i in 1:2, j in 1:2]
arr(x) = [x[i] for i in 1:2]
s2 = fsi()
for trial in 1:5
  Fm = [1.0 0.0; 0.0 1.0] .+ 0.4 .* (rand(rng, 2, 2) .- 0.5)
  Ft = TensorValue{2,2}(Tuple(Fm))
  Fi, Jd = inv(Fm), det(Fm)
  c, vt, Gp, Gq = (VectorValue(Tuple(rand(rng, 2) .- 0.5)) for _ in 1:4)
  Gv, Gφ = (TensorValue{2,2}(Tuple(rand(rng, 2, 2) .- 0.5)) for _ in 1:2)
  hk = 0.02
  Lv, Lφ = mat(Gv) * Fi, mat(Gφ) * Fi                     # ∇ₓv, ∇ₓφ
  Rx = ρf .* arr(vt) .+ ρf .* (Lv * arr(c)) .+ Fi' * arr(Gp)
  Gx = (4 / hk^2) .* [sum(Fi[k, i] * Fi[k, j] for k in 1:2) for i in 1:2, j in 1:2]
  τx = 1 / sqrt(arr(c)' * Gx * arr(c) + 4.5 * (μf / ρf)^2 * sum(Gx .^ 2))
  τcx = 1 / (τx * tr(Gx))
  @assert norm(arr(R(Ft, vt, Gv, c, Gp)) - Rx) < 1e-12 * norm(Rx)
  @assert norm(mat(G(Ft, hk)) - Gx) < 1e-12 * norm(Gx)
  @assert rel(τm(Ft, c, hk), τx) < 1e-12 && rel(τc(Ft, c, hk), τcx) < 1e-12
  @assert rel(s2.wsupg(Ft, c, hk, Gφ) ⋅ R(Ft, vt, Gv, c, Gp), Jd * τx * dot(Lφ * arr(c), Rx)) < 1e-10
  @assert rel(s2.wpspg(Ft, c, hk, Gq) ⋅ R(Ft, vt, Gv, c, Gp), Jd * τx / ρf * dot(Fi' * arr(Gq), Rx)) < 1e-10
  @assert rel(s2.wlsic(Ft, c, hk) * divJ(Ft, Gφ) * divJ(Ft, Gv), Jd * ρf * τcx * tr(Lφ) * tr(Lv)) < 1e-10
end
# τm of a triangle stretched by s along a rotated direction n, with the flow along n and the viscous part negligible:
# the time to cross the element, s h / (2|c|).
for (sx, θ) in ((3.0, 0.4), (0.5, -1.1))
  Q = [cos(θ) -sin(θ); sin(θ) cos(θ)]
  Ft = TensorValue{2,2}(Tuple(Q * [sx 0.0; 0.0 1.0]))
  c = VectorValue(Tuple(1e3 .* Q[:, 1]))
  @assert rel(τm(Ft, c, 0.02), sx * 0.02 / (2 * 1e3)) < 1e-6
end
# With F = I, τm is the τs of tutorial 11, ((2|c|/h)² + 9 (4ν/h²)²)^(-1/2).
for (c, hk) in ((VectorValue(0.3, -0.7), 0.01), (VectorValue(2.0, 0.1), 0.03), (VectorValue(0.0, 0.0), 0.005))
  τs = ((2 * norm(c) / hk)^2 + 9 * (4 * (μf / ρf) / hk^2)^2)^(-1 / 2)
  @assert rel(τm(one(TensorValue{2,2,Float64}), c, hk), τs) < 1e-12
end

# ## 2b. The liquid on the mesh at rest against tutorial 11
# With u = 0 the residual of the liquid without LSIC, for random v, p, ∂t v and c, against the Eulerian form of
# tutorial 11 (SUPG and PSPG with its τs), written directly with ∇ₓ = ∇.
s0 = fsi(; lsic=0.0)
vr, pr, vtr, cr = rnd(X[2], 1.0), rnd(X[3], 1.0), rnd(X[2], 1.0), rnd(X[2], 1.0)
FI = F ∘ ∇(zero(X[1]))'
τs11(c, hk) = ((2 * sqrt(c ⋅ c) / hk)^2 + 9 * (4μf / (ρf * hk^2))^2)^(-1 / 2)
Rh11 = ρf * vtr + ρf * (∇(vr)' ⋅ cr) + ∇(pr)
r11 = assemble_vector(((ψ, φ, q),) -> ∫(ρf * (vtr ⋅ φ) + ρf * ((∇(vr)' ⋅ cr) ⋅ φ) + μf * ((∇(vr) + ∇(vr)') ⊙ ∇(φ)) -
                                        pr * (∇ ⋅ φ) - q * (∇ ⋅ vr) +
                                        (τs11 ∘ (cr, h)) * ((∇(φ)' ⋅ cr) ⋅ Rh11 - (1 / ρf) * (∇(q) ⋅ Rh11)))dΩf, X)
r19 = assemble_vector(((ψ, φ, q),) -> s0.r_fluid(FI, cr, vr, pr, vtr, φ, q), X)
@printf("liquid at rest against tutorial 11: relative difference %.2e\n", norm(r19 - r11) / norm(r11))
@assert norm(r19 - r11) < 1e-10 * norm(r11)

# ## 3. FSI2: the first 0.3 s, the tip, the mesh weight
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_stabilised_fsi2.csv")), 1)]
saved18 = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv")), 1)]
at(h, t) = findmin(abs.(h.time .- t))[2]
sat(t) = saved[findmin(abs.(first.(saved) .- t))[2]]
h3, stop3, tip3 = run(fsi(); Δt=0.01, t_end=0.6)
@assert stop3 === nothing
for t in (0.1, 0.2, 0.3)
  i, sv = at(h3, t), sat(t)
  @printf("t = %.1f  ux = %.5e uy = %.5e drag = %.5f lift = %.5f | saved: ux = %.5e drag = %.5f\n",
          t, h3.ux[i], h3.uy[i], h3.drag[i], h3.lift[i], sv[2], sv[4])
  @assert rel(h3.ux[i], sv[2]) < 1e-5 && rel(h3.uy[i], sv[3]) < 1e-5 && rel(h3.drag[i], sv[4]) < 1e-5 && rel(h3.lift[i], sv[5]) < 1e-5
end
@assert norm(tip3.mesh - tip3.flag) < 1e-6 * norm(tip3.flag)
hW, _, _ = run(fsi(; εm=1e-14); Δt=0.01, t_end=0.1)
@assert rel(hW.ux[end], h3.ux[at(h3, 0.1)]) < 1e-6 && rel(hW.drag[end], h3.drag[at(h3, 0.1)]) < 1e-6
_, stopN, tipN = run(fsi(); Δt=0.01, t_end=0.05, newmark=true)          # the Newmark path of the by-hand block
@assert stopN === nothing && norm(tipN.mesh - tipN.flag) < 1e-6 * norm(tipN.flag)

# ## 4. Without PSPG the pressure oscillates
# The pressure gradient (its L2 norm on the fluid) after 0.6 s, without PSPG and with it; then the oscillation grows
# until Newton fails before t = 1.4 s. The time depends on the round-off from which the oscillation grows: the
# tutorial as written stops at 1.28 s and this function (the switch passed as an argument) at 0.89 s, with 2 or 3
# threads, though both agree to 1e-5 at 0.3 s.
hP, stopP, _ = run(fsi(; pspg=0.0); Δt=0.01, t_end=1.4)
ratio = hP.gradp[at(hP, 0.6)] / h3.gradp[at(h3, 0.6)]
@printf("without PSPG: at t = 0.6 s the pressure gradient is %.1f times that of the stabilised run; Newton stops at t = %s s\n",
        ratio, stopP)
@assert ratio > 3 && stopP !== nothing

# ## 5. The saved histories: this tutorial against tutorial 18 and the benchmark
# Mean ± amplitude over the last 3 s and the frequency from the upward crossings of the mean.
function periodic(rows, k; window=3.0)
  t = first.(rows); y = getindex.(rows, k)
  w = t .>= t[end] - window
  tw, yw = t[w], y[w]
  lo, hi = extrema(yw); m = (hi + lo) / 2
  c = [tw[i] - (yw[i] - m) * (tw[i+1] - tw[i]) / (yw[i+1] - yw[i]) for i in 1:length(yw)-1 if yw[i] < m <= yw[i+1]]
  (; mean=m, amp=(hi - lo) / 2, freq=(length(c) - 1) / (c[end] - c[1]))
end
uy19, uy18 = periodic(saved, 3), periodic(saved18, 3)
d19, l19 = periodic(saved, 4), periodic(saved, 5)
@printf("uy(A): %.2f ± %.2f mm, %.3f Hz (tutorial 18: %.2f ± %.2f mm, %.3f Hz; benchmark 1.23 ± 80.6 mm, 2.0 Hz)\n",
        1e3uy19.mean, 1e3uy19.amp, uy19.freq, 1e3uy18.mean, 1e3uy18.amp, uy18.freq)
@printf("drag: %.1f ± %.1f N/m, lift: %.1f ± %.1f N/m\n", d19.mean, d19.amp, l19.mean, l19.amp)
@assert rel(uy19.amp, uy18.amp) < 0.06 && rel(uy19.freq, uy18.freq) < 0.04
@assert rel(uy19.amp, 80.6e-3) < 0.05 && rel(uy19.freq, 2.0) < 0.04 && rel(d19.mean, 208.83) < 0.08 && rel(l19.amp, 234.2) < 0.07

# ## 6. By hand
function report(name, hist, stopped)
  rows = [[hist.time[i], hist.ux[i], hist.uy[i], hist.drag[i], hist.lift[i]] for i in eachindex(hist.time)]
  if stopped === nothing
    uy, d, l = periodic(rows, 3), periodic(rows, 4), periodic(rows, 5)
    @printf("%-24s uy = %.2f ± %.2f mm (%.3f Hz)  drag = %.2f ± %.2f  lift = %.2f ± %.2f  min J = %.3f\n",
            name, 1e3uy.mean, 1e3uy.amp, uy.freq, d.mean, d.amp, l.mean, l.amp, minimum(hist.Jmin))
  else
    @printf("%-24s Newton stops at t = %.2f s\n", name, stopped)
  end
end
if !FAST && LONG
  hL, stopped, _ = run(fsi(); Δt=0.01, t_end=14.0)
  @assert stopped === nothing
  report("stabilised", hL, stopped)
  open(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_stabilised_fsi2.csv"), "w") do io
    println(io, "t,ux,uy,drag,lift,Jmin")
    foreach(k -> println(io, join((hL.time[k], hL.ux[k], hL.uy[k], hL.drag[k], hL.lift[k], hL.Jmin[k]), ',')), eachindex(hL.time))
  end
end
if !FAST && TERMS
  for (name, kw) in (("without SUPG", (; supg=0.0)), ("without LSIC", (; lsic=0.0)))
    report(name, run(fsi(; kw...); Δt=0.01, t_end=14.0)[1:2]...)
  end
end
if !FAST && NEWMARK
  for Δt in (0.01, 0.005)
    report("Newmark, Δt = $Δt", run(fsi(); Δt, t_end=14.0, newmark=true)[1:2]...)
  end
end
