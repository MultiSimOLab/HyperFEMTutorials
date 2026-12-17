# # Fluid–structure interaction: Turek–Hron FSI2, staggered
#
# The flag of tutorial 19 again: same mesh, same linear stabilised elements, same equations. This time the liquid,
# the flag and the mesh are three separate problems, solved one after another inside every time step until they
# agree. Each field keeps its own solver, which is how most coupled codes are built, but the coupling has to be
# iterated: a single pass per step blows up for this flag. The tutorial shows why (added mass) and how the passes are
# corrected so that only a few are needed.
#
#md # ![The flag and the vortices over one period (animation of tutorial 18)](../assets/fsi_flag_vortices.gif)
#nb # ![The flag and the vortices over one period (animation of tutorial 18)](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_vortices.gif)
#
# You will use: the three static models of tutorial 14 in a `StaggeredModel`, with `Coupling` and `Transfer`; and,
# new here, the IQN-ILS correction between passes, time derivatives written by hand for static models, and a step
# taken before every time step (`presolver`).
#
# ## The problem
# Unknowns, data, materials, the predicted geometry ``\boldsymbol u^*`` and the stabilisation are those of tutorial
# 19. The single system of tutorial 19 is split into three problems, joined on the interface ``\Gamma`` between the
# liquid and the flag:
#
# **Liquid** (velocity ``\boldsymbol v`` and pressure ``p`` on ``\Omega_f``), the liquid of tutorial 19 on the
# predicted geometry (``\boldsymbol F``, ``\boldsymbol H``, ``J`` of ``\boldsymbol u^*``, convective velocity
# ``\boldsymbol c``), with the velocity of the flag as a Dirichlet condition on ``\Gamma``:
# ```math
# \begin{aligned}
# & \int_{\Omega_f} \rho_f J\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi
#   + \rho_f\,\nabla_0\boldsymbol v\,\boldsymbol H^T\boldsymbol c\cdot\boldsymbol\varphi
#   + \boldsymbol\Sigma : \nabla_0\boldsymbol\varphi - p\,\boldsymbol H : \nabla_0\boldsymbol\varphi
#   - q\,\boldsymbol H : \nabla_0\boldsymbol v \,\mathrm dV \\
# & + \int_{\Omega_f} J\Big[\tau_m\,(\nabla_x\boldsymbol\varphi)\,\boldsymbol c\cdot\boldsymbol R
#   - \frac{\tau_m}{\rho_f}\,\nabla_x q\cdot\boldsymbol R
#   + \rho_f\tau_c\,(\nabla_x\!\cdot\boldsymbol\varphi)(\nabla_x\!\cdot\boldsymbol v)\Big]\mathrm dV = 0 ,
#   \qquad \boldsymbol v = \text{velocity of the flag on } \Gamma ,
# \end{aligned}
# ```
# with the viscous stress ``\boldsymbol\Sigma``, the residual ``\boldsymbol R`` and the parameters ``\tau_m``,
# ``\tau_c`` of tutorials 18 and 19. It is linear in ``(\boldsymbol v, p)``.
#
# **Flag** (velocity ``\boldsymbol v`` on ``\Omega_s``, displacement ``\boldsymbol d(\boldsymbol v)`` by BDF2 as in
# tutorial 19), loaded by the liquid:
# ```math
# \int_{\Omega_s}\Big[\rho_s\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi
#   + \frac{\partial\Psi}{\partial\boldsymbol F}(\boldsymbol d):\nabla_0\boldsymbol\varphi\Big]\mathrm dV
#   + \int_\Gamma \boldsymbol t\cdot\boldsymbol\varphi\,\mathrm dA = 0 ,
# ```
# where ``\boldsymbol t`` is the residual of the liquid at the nodes of ``\Gamma`` (the force the flag must apply to
# the liquid to hold it in balance) turned into a traction: minus the force of the liquid on the flag, node by
# node (with the nodes of the cylinder, its sum is the drag and lift of tutorial 19).
#
# **Mesh** (displacement ``\boldsymbol u`` on ``\Omega_f``), static, with the displacement of the flag as a Dirichlet
# condition on ``\Gamma``:
# ```math
# \int_{\Omega_f} a\,\frac{\partial\Psi_m}{\partial\boldsymbol F}(\boldsymbol u):\nabla_0\boldsymbol\psi\,\mathrm dV = 0 ,
# \qquad \boldsymbol u = \boldsymbol d(\boldsymbol v) \text{ on } \Gamma .
# ```
# The interface row of tutorials 18 and 19 is gone, and so is the factor ``10^{-12}`` in the weight ``a``: the mesh
# is a problem of its own, so its scale no longer competes with the forces of the liquid.
#
# ## Passes and added mass
# In every time step one **pass** solves the liquid (with the velocity of the flag of the previous pass), then the
# flag (with the force of that liquid), then the mesh (with the new displacement of the flag). The geometry of the
# liquid is the predicted one, fixed during the step, so the mesh does not feed back into the pass: the loop that
# matters is liquid ↔ flag. The mesh is still solved in every pass, so that the last pass of the step leaves it on
# the flag.
#
# With **one pass per step** the flag answers a force computed with its old velocity. The liquid it pushes moves with
# it like an extra mass; when that mass is not small against the mass of the flag, the correction of each pass
# overshoots, changes sign and grows. The liquid moved by the flag is of the order of ``\rho_f`` times its length,
# ``10^3\cdot 0.35 = 350`` kg/m², against ``\rho_s`` times its thickness, ``10^4\cdot 0.02 = 200`` kg/m², for the
# flag itself. With one pass per step the lift soon flips sign every step and grows about twice per step until the
# run stops at ``t = 0.24`` s; a flag ten times heavier runs through the first second:
#
#md # ![Size of the lift over the first half second, one pass per step and passes until the fields agree](../assets/fsi_flag_staggered_added_mass.svg)
#nb # ![Size of the lift over the first half second, one pass per step and passes until the fields agree](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_staggered_added_mass.svg)
#
# The cure is to repeat the pass inside the step until the three fields change less than ``10^{-6}`` from one pass to
# the next. Plain repetition does not converge either, for the same reason, so the velocity of the flag is
# corrected between passes. **IQN-ILS** (interface quasi-Newton, Degroote et al. 2009) does it with the differences
# between the passes already made: they give a least-squares estimate of how the flag answers a change of its own
# velocity, and the next guess is a quasi-Newton step with it. With the passes of the previous step reused, five to
# eight passes per step are enough. The converged step is the step of tutorial 19.
#
# **Time.** The three problems are static, so the BDF2 derivatives are written by hand, as
# ``\boldsymbol d(\boldsymbol v)`` in tutorial 18: ``\partial_t x = (x - c_1 x^n - c_2 x^{n-1})/\beta``, with the
# fields of the two previous steps kept in finite element functions and moved after every step.

# ## 1. Mesh
# The mesh of tutorial 18, plus the interface seen from the flag (`Γs`); the mesh weight `a` without the factor
# ``10^{-12}`` and the size `h` of each triangle.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels
using Gridap.FESpaces: assemble_vector!, zero_free_values, interpolate!

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
Γs = BoundaryTriangulation(Ωs, tags="interface")
dΩf, dΩs, dΓs = Measure(Ωf, 3), Measure(Ωs, 3), Measure(Γs, 3)
areas = collect(get_cell_measure(Ωf))
a = CellField(maximum(areas) ./ areas, Ωf)
h = CellField(sqrt.(2 .* areas), Ωf)

# ## 2. Materials, kinematics and stabilisation
# Those of tutorial 19, without the three switches.
const ρf, μf, ρs, μs, νs, Um, Hc = 1e3, 1.0, 1e4, 0.5e6, 0.4, 1.5, 0.41
Ψ, ∂Ψ∂F, ∂Ψ∂FF = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()
Ψm, ∂Ψm∂F, ∂Ψm∂FF = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, c) = Gv ⋅ (H(Fu)' ⋅ c)
divJ(Fu, Gv) = Gv ⊙ H(Fu)
G(Fu, h) = (Fi = H(Fu)' / J(Fu); (4 / h^2) * (Fi' ⋅ Fi))
τm(Fu, c, h) = 1 / sqrt(c ⋅ (G(Fu, h) ⋅ c) + 4.5 * (μf / ρf)^2 * (G(Fu, h) ⊙ G(Fu, h)))
τc(Fu, c, h) = 1 / (τm(Fu, c, h) * tr(G(Fu, h)))
R(Fu, vt, Gv, c, Gp) = ρf * vt + (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ Gp) / J(Fu)
supg(Fu, c, h, Gφ) = τm(Fu, c, h) * conv(Fu, Gφ, c)
pspg(Fu, c, h, Gq) = (τm(Fu, c, h) / ρf) * (H(Fu) ⋅ Gq)
lsic(Fu, c, h) = ρf * τc(Fu, c, h) / J(Fu)

# ## 3. Weak forms
# The three integrals of tutorial 19, one per problem: the flag with the traction `t` on ``\Gamma``, the mesh without
# its interface row, the liquid unchanged.
r_solid(Gd0, β, v, vt, φ, t) = ∫(ρs * (vt ⋅ φ) + (∂Ψ∂F ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⊙ ∇(φ)')dΩs + ∫(φ ⋅ t)dΓs
j_solid(Gd0, β, v, dv, dvt, φ) = ∫(ρs * (dvt ⋅ φ) + β * (((∂Ψ∂FF ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⋅² ∇(dv)') ⊙ ∇(φ)'))dΩs
r_mesh(u, ψ) = ∫(a * ((∂Ψm∂F ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf
j_mesh(u, du, ψ) = ∫(a * (((∂Ψm∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf
function r_fluid(Fu, c, v, p, vt, φ, q)
  Rh = R ∘ (Fu, vt, ∇(v)', c, ∇(p))
  ∫(ρf * ((J ∘ Fu) * (vt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(v)', c)) ⋅ φ) + (Σ ∘ (Fu, ∇(v)')) ⊙ ∇(φ)' -
    p * ((H ∘ Fu) ⊙ ∇(φ)') - q * (divJ ∘ (Fu, ∇(v)')))dΩf +
  ∫((supg ∘ (Fu, c, h, ∇(φ)')) ⋅ Rh - (pspg ∘ (Fu, c, h, ∇(q))) ⋅ Rh +
    (lsic ∘ (Fu, c, h)) * ((divJ ∘ (Fu, ∇(φ)')) * (divJ ∘ (Fu, ∇(v)'))))dΩf
end

# ## 4. Time
# BDF2 coefficients (backward Euler in the first step) and the extrapolation weights of the predicted geometry.
Δt, t_end = 0.01, 1.0                                   # one second: four to six minutes, most of them compiling
nstep = Ref(1)
bdf() = nstep[] == 1 ? (c1=1.0, c2=0.0, β=Δt, k1=1.0, k2=0.0) : (c1=4 / 3, c2=-1 / 3, β=2Δt / 3, k1=2.0, k2=-1.0)
dofs(x) = get_free_dof_values(x)

# ## 5. Spaces and what crosses the interface
# Each model has its state of this pass (`⁺`) and of the previous one (`⁻`), which `StaggeredModel` compares. The
# flag: its velocity, with ``\boldsymbol d(\boldsymbol v)`` built from it.
v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
ramp(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0
fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)

bcs = BoundaryConditions(fixed("clamp")...)
Vs = TestFESpace(Ωs, reffe, bcs, conformity=:H1)
Us⁺, Us⁻ = TrialFESpace(Vs, bcs), TrialFESpace(Vs, bcs)
vs⁺, vs⁻ = FEFunction(Us⁺, zero_free_values(Us⁺)), FEFunction(Us⁻, zero_free_values(Us⁻))
dn, dnm1, vsn, vsnm1 = zero(Vs), zero(Vs), zero(Vs), zero(Vs)
d() = (b = bdf(); b.c1 * dn + b.c2 * dnm1 + b.β * vs⁺)

# The liquid: on ``\Gamma`` its velocity is that of the flag (`Coupling`; `StageBlend` reads the latest velocity of
# the flag).
bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...,
                         BoundaryCondition("interface", Coupling(StageBlend(vs⁻, vs⁺))))
bcf = MultiFieldBC([bcv, NothingBC()])
Vv = TestFESpace(Ωf, reffe, bcv, conformity=:H1)
Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
Vf = MultiFieldFESpace([Vv, Vp])
Uf⁺ = MultiFieldFESpace([TrialFESpace(Vv, bcv), TrialFESpace(Vp)])
Uf⁻ = MultiFieldFESpace([TrialFESpace(Vv, bcv), TrialFESpace(Vp)])
xf⁺, xf⁻ = FEFunction(Uf⁺, zero_free_values(Uf⁺)), FEFunction(Uf⁻, zero_free_values(Uf⁻))

# The mesh: on ``\Gamma`` its displacement is that of the flag.
bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...,
                         BoundaryCondition("interface", Coupling(τ -> d())))
Vu = TestFESpace(Ωf, reffe, bcu, conformity=:H1)
Uu⁺, Uu⁻ = TrialFESpace(Vu, bcu), TrialFESpace(Vu, bcu)
u⁺, u⁻ = FEFunction(Uu⁺, zero_free_values(Uu⁺)), FEFunction(Uu⁻, zero_free_values(Uu⁻))

# The previous steps of the liquid side at all the nodes of ``\Omega_f`` (mesh displacement, mesh velocity, liquid
# velocity) and, from them, the predicted geometry ``\boldsymbol u^*``, the predicted ``\boldsymbol c`` and the known
# part of ``\partial_t\boldsymbol v``, as in tutorial 19.
W = TestFESpace(Ωf, reffe, conformity=:H1)
un, unm1, wn, wnm1, vn, vnm1 = zero(W), zero(W), zero(W), zero(W), zero(W), zero(W)
ustar, cstar, vold, nodal = zero(W), zero(W), zero(W), zero(W)
function predict!()
  b = bdf()
  dofs(ustar) .= b.k1 .* dofs(un) .+ b.k2 .* dofs(unm1)
  dofs(cstar) .= b.k1 .* (dofs(vn) .- dofs(wn)) .+ b.k2 .* (dofs(vnm1) .- dofs(wnm1))
  dofs(vold) .= b.c1 .* dofs(vn) .+ b.c2 .* dofs(vnm1)
end

# ## 6. The force of the liquid on the flag
# The residual of the liquid tested with every nodal function of ``\Omega_f`` (`reactions!`) is zero except at the
# nodes with a Dirichlet condition: there it is the force of tutorial 19, node by node. It is moved to the nodes of
# ``\Gamma`` (`Transfer`) and turned into a traction with the mass matrix of ``\Gamma``, as in tutorial 14.
fR, q0 = zero(W), zero(Vp)
VΓ = TestFESpace(Γs, reffe)
t = zero(VΓ)
toΓ = Transfer(W, VΓ)
MΓ = StaticLinearModel((u, v) -> ∫(u ⋅ v)dΓs, TrialFESpace(VΓ), VΓ, NothingBC(); backend=:compiled)
function reactions!()
  (v, p), β = xf⁺, bdf().β
  assemble_vector!(φ -> r_fluid(F ∘ ∇(ustar)', cstar, v, p, (1 / β) * (v - vold), φ, q0), dofs(fR), W)
end
function traction!()
  reactions!()
  transfer!(dofs(t), toΓ, fR)
  MΓ(dofs(t))
end

# ## 7. The three problems
# Residual and tangent of each, as functions of the stage of the inner solve (here always 1, unused). The liquid is linear (tutorial 19); the flag
# computes its load from the liquid of this pass.
res_f(τ) = (β = bdf().β; ((v, p), (φ, q)) -> r_fluid(F ∘ ∇(ustar)', cstar, v, p, (1 / β) * (v - vold), φ, q))
jac_f(τ) = (β = bdf().β; ((v, p), (dv, dp), (φ, q)) -> r_fluid(F ∘ ∇(ustar)', cstar, dv, dp, (1 / β) * dv, φ, q))
function res_s(τ)
  traction!()
  (; c1, c2, β) = bdf()
  (v, φ) -> r_solid(c1 * ∇(dn)' + c2 * ∇(dnm1)', β, v, (1 / β) * (v - c1 * vsn - c2 * vsnm1), φ, t)
end
jac_s(τ) = ((; c1, c2, β) = bdf(); (v, dv, φ) -> j_solid(c1 * ∇(dn)' + c2 * ∇(dnm1)', β, v, dv, (1 / β) * dv, φ))
res_u(τ) = (u, ψ) -> r_mesh(u, ψ)
jac_u(τ) = (u, du, ψ) -> j_mesh(u, du, ψ)

# Three static models and the staggered model that solves them in this order. The mesh Newton keeps its elements
# from inverting (`InjectivityLS`, as in tutorial 13).
newton() = NewtonRaphson(LUSolver(); atol=1e-10, rtol=1e-6, maxiter=15)
m_f = StaticNonlinearModel(res_f, jac_f, Uf⁺, Vf, bcf; nls=newton(), xh=xf⁺, backend=:compiled)
m_s = StaticNonlinearModel(res_s, jac_s, Us⁺, Vs, bcs; nls=newton(), xh=vs⁺, backend=:compiled)
m_u = StaticNonlinearModel(res_u, jac_u, Uu⁺, Vu, bcu; xh=u⁺, injectivity=dΩf, backend=:compiled,
                           nls=NewtonRaphson(LUSolver(); atol=1e-10, rtol=1e-6, maxiter=30, linesearch=InjectivityLS()))
problem = StaggeredModel((m_f, m_s, m_u), (xf⁺, vs⁺, u⁺), (xf⁻, vs⁻, u⁻))

# ## 8. Solve
# One step of the staggered model is one time step (`evolτ` gives the time to the inlet). Passes until the three
# fields change less than ``10^{-6}``, the flag corrected with IQN-ILS. After every step, `advance` moves the
# histories.
shift!(xn, xnm1, x) = (dofs(xnm1) .= dofs(xn); dofs(xn) .= x)
function advance(τ, Δτ, passes)
  (; c1, c2, β) = bdf()
  shift!(dn, dnm1, c1 .* dofs(dn) .+ c2 .* dofs(dnm1) .+ β .* dofs(vs⁺))
  shift!(vsn, vsnm1, dofs(vs⁺))
  interpolate!(u⁺, dofs(nodal), W)
  shift!(wn, wnm1, (dofs(nodal) .- c1 .* dofs(un) .- c2 .* dofs(unm1)) ./ β)
  shift!(un, unm1, dofs(nodal))
  interpolate!(xf⁺[1], dofs(nodal), W)
  shift!(vn, vnm1, dofs(nodal))
  nstep[] += 1
  predict!()
end

# Before every step the mesh is moved to the predicted geometry ``\boldsymbol u^* = 2\boldsymbol u^n -
# \boldsymbol u^{n-1}``, so that its Newton starts near the new position of the flag. From the old mesh, a tip that
# moves about one element per step (from ``t \approx 7`` s) makes the mesh Newton diverge.
start_mesh(τ, Δτ) = (interpolate!(ustar, dofs(u⁺), Uu⁺); dofs(u⁻) .= dofs(u⁺))

# The forces, as in tutorial 19, from the nodal residual of the liquid.
Ve = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex = copy(dofs(interpolate(zero(TrialFESpace(Ve, VectorValue(1.0, 0.0))), W)))   # 1 at the nodes of cylinder and flag
ey = copy(dofs(interpolate(zero(TrialFESpace(Ve, VectorValue(0.0, 1.0))), W)))
post = PostProcessor(problem; filepath="results/fsi_flag_staggered", name="flag", when=Every(10)) do post
  (vh, ph), vsh, uh = get_state(post)
  write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph; name="fluid")
  write_step(post, Ωs, "u" => interpolate(d(), Vs), "v" => vsh; name="solid")
  reactions!()
  uA = uh(Point(0.6, 0.2))
  (; t=t_end * get_time(post), ux=uA[1], uy=uA[2], drag=-(dofs(fR) ⋅ ex), lift=-(dofs(fR) ⋅ ey),
     passes=get_log(problem).nsub[end])
end

inner = (stepping=LoadStepping(nsteps=1, maxbisec=0),)
stepping = StaggeredStepping(nsteps=round(Int, t_end / Δt), max_substeps=30, coupling_tol=1e-6,
                             relaxation=(:none, :iqnils, :none), maxbisec=0)
solve!(problem; stepping, evolτ=τ -> t_end * τ, kargsolve=(inner, inner, inner), presolver=start_mesh,
       on_step=advance, post)

# ## 9. Results
# Open `results/fsi_flag_staggered/flag.pvd` in ParaView, as in tutorial 18.
history, slog = get_history(post), get_log(problem)
println("t = ", history.t[end], " s   ux(A) = ", history.ux[end], "   uy(A) = ", history.uy[end], "   drag = ",
        history.drag[end], "   lift = ", history.lift[end])
println("passes per step: ", sum(slog.nsub) / length(slog.nsub), "   time in liquid, flag, mesh [s]: ", sum(slog.times))

# The same numbers as tutorial 19 (its saved history), step by step:
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_stabilised_fsi2.csv")), 1)]
n = length(history.t)
for (name, k, x) in (("ux(A)", 2, history.ux), ("uy(A)", 3, history.uy), ("drag", 4, history.drag), ("lift", 5, history.lift))
  ref = getindex.(saved[1:n], k)
  println("largest difference with tutorial 19 in ", name, ", relative to its largest value: ",
          maximum(abs.(x .- ref)) / maximum(abs.(ref)))
end

# Over the first second the four histories agree with tutorial 19 to about ``10^{-6}``, the tolerance of the passes.
# The whole run (`t_end = 14.0`) does too, to about ``10^{-6}``, at a higher cost:
#
# | | this tutorial | tutorial 19 |
# |:--|:--|:--|
# | problems per step | liquid, flag and mesh, 6.8 passes on average (5 at the start, up to 10) | one system, 2 Newton iterations on average |
# | time per step | 1.3 s | 0.6 s |
# | ``u_y(A)`` | 1.71 ± 78.8 mm, 1.97 Hz | 1.71 ± 78.8 mm, 1.97 Hz |
# | lift | 1.8 ± 247.6 N/m | 1.8 ± 247.6 N/m |
#
# Each pass is cheap (the liquid is linear and the mesh starts near its solution), but seven of them cost twice the
# one system of tutorial 19. The gain is elsewhere: each field could now use its own solver, mesh or code.

# ## Try it yourself
# - One pass per step: `max_substeps=1, coupling_tol=nothing, relaxation=:none`. The lift soon flips sign every step
#   and grows until, in the step that ends at ``t = 0.24`` s, the liquid can no longer be solved: `solve!` stops
#   with an error and section 9 does not run (figure above).
# - Aitken relaxation instead of IQN-ILS: `relaxation=(:none, Aitken(ω0=0.5), :none)`. The same result with about 11
#   passes per step in the first second instead of 5.6.
# - A heavier flag, `ρs = 1e5`, with one pass per step: it does not blow up in the first second (figure above).
# - A flag as light as the liquid, `ρs = 1e3` (``\rho_s/\rho_f = 1``): with passes until the fields agree it still
#   needs only about 6 per step and gives the same result as solving everything together, as in tutorial 19 (this
#   flag does not start to swing in the first 8 s; its tip stays near 2 mm). With one pass per step it fails in the
#   fifth step.
# - The whole run: `t_end = 14.0` (about half an hour).
