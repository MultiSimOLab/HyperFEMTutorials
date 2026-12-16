# # Fluid–structure interaction: a flag behind a cylinder
#
# The channel of tutorials 10 and 11 with an elastic flag clamped behind the cylinder (Turek & Hron 2006, case FSI2).
# The vortices shed by the cylinder make the flag swing. Liquid, flag and the motion of the fluid mesh are solved
# together, in one Newton loop (a *monolithic* solution), with Taylor–Hood elements (P2 mesh displacement, P2
# velocity, P1 pressure) and second-order BDF in time (BDF2).
#
#md # ![The flag and the vortices over one period](../assets/fsi_flag_vortices.gif)
#nb # ![The flag and the vortices over one period](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_vortices.gif)
#
#md # ![The channel, the cylinder and the flag](../assets/fsi_flag_problem.svg)
#nb # ![The channel, the cylinder and the flag](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_problem.svg)
#
# You will use: fields on different subdomains in one `TransientModel`, a fluid on a moving mesh (ALE), an integral
# on the interface, a field kept outside the unknowns and updated after every step (`on_converged`), and forces
# computed from the residual.
#
# ## The problem
# Everything is written on the undeformed mesh.
#
# | unknown | meaning | lives in | test function |
# |:--|:--|:--|:--|
# | ``\boldsymbol u`` | displacement of the fluid mesh | ``\Omega_f`` | ``\boldsymbol\psi`` |
# | ``\boldsymbol v`` | velocity of the liquid and of the flag | ``\Omega_f \cup \Omega_s`` | ``\boldsymbol\varphi`` |
# | ``p`` | pressure | ``\Omega_f`` | ``q`` |
#
# ``\boldsymbol v`` is continuous across the interface ``\Gamma``: the liquid sticks to the flag, and with one test
# function on both sides the forces balance without any interface term.
#
# **Kinematics.** ``\boldsymbol F = \boldsymbol I + \nabla_0\boldsymbol u`` in the liquid and
# ``\boldsymbol F = \boldsymbol I + \nabla_0\boldsymbol d`` in the flag, ``J = \det\boldsymbol F``,
# ``\boldsymbol H = J\boldsymbol F^{-T}``. The mesh moves with ``\boldsymbol w = \partial_t\boldsymbol u``, and the liquid is
# carried with its velocity relative to the mesh, ``\boldsymbol c = \boldsymbol v - \boldsymbol w``.
#
# **Flag.** Its displacement ``\boldsymbol d`` is not an unknown: BDF2 gives it from the velocity,
# ```math
# \boldsymbol d(\boldsymbol v) = \tfrac{1}{3}\left(4\boldsymbol d^n - \boldsymbol d^{n-1} + 2\Delta t\,\boldsymbol v\right)
# \qquad (\boldsymbol d^n + \Delta t\,\boldsymbol v \text{ in the first step}),
# ```
# and it is updated with the same formula after every step. The flag is a compressible neo-Hookean solid in plane
# strain (the benchmark uses Saint-Venant–Kirchhoff; at the bending strains of this case, 2 %, the two agree):
# ```math
# \begin{aligned}
# \Psi(\boldsymbol F) &= \frac{\mu_s}{2}\left(\boldsymbol F:\boldsymbol F - 2\right) - \mu_s\ln J + \frac{\lambda_s}{2}(J - 1)^2 , \\
# \frac{\partial\Psi}{\partial\boldsymbol F} &= \mu_s\boldsymbol F + \left(\lambda_s(J - 1) - \frac{\mu_s}{J}\right)\boldsymbol H , \\
# \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} &= \mu_s\mathbb I
#   + \left(\lambda_s + \frac{\mu_s}{J^2}\right)\boldsymbol H\otimes\boldsymbol H
#   + \left(\lambda_s(J - 1) - \frac{\mu_s}{J}\right)\frac{\partial\boldsymbol H}{\partial\boldsymbol F} ,
# \end{aligned}
# ```
# with ``\lambda_s = 2\mu_s\nu_s/(1 - 2\nu_s)`` (``\partial J/\partial\boldsymbol F = \boldsymbol H``); the first derivative is
# the first Piola–Kirchhoff stress.
#
# **Mesh.** A fictitious solid with energy ``\Psi_m`` (`ARAP2D + LogBarrier`, the third medium of tutorial 13), so that
# the elements keep their shape and never turn inside out. It is weighted by
# ``a|_K = 10^{-12}\max|K'|/|K|``: stiffer in the small elements. On ``\Gamma`` the mesh follows the flag,
# ``\partial_t\boldsymbol u = \boldsymbol v``; this condition shares the test function ``\boldsymbol\psi`` with the mesh
# equation, and the tiny weight keeps the mesh from disturbing it.
#
# **Weak form.** Find ``(\boldsymbol u, \boldsymbol v, p)`` such that, for all ``(\boldsymbol\psi, \boldsymbol\varphi, q)``,
# ```math
# \begin{aligned}
# \text{flag:} \quad & \int_{\Omega_s} \rho_s\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi
#   + \nabla_0\boldsymbol\varphi : \frac{\partial\Psi}{\partial\boldsymbol F}\big(\boldsymbol F(\boldsymbol d(\boldsymbol v))\big) \,\mathrm dV \\
# \text{liquid:} \quad & + \int_{\Omega_f} \rho_f J\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi
#   + \rho_f\,\nabla_0\boldsymbol v\,\boldsymbol H^T\boldsymbol c\cdot\boldsymbol\varphi
#   + \boldsymbol\Sigma : \nabla_0\boldsymbol\varphi - p\,\boldsymbol H : \nabla_0\boldsymbol\varphi
#   - q\,\boldsymbol H : \nabla_0\boldsymbol v \,\mathrm dV \\
# \text{mesh:} \quad & + \int_{\Omega_f} a\,\nabla_0\boldsymbol\psi : \frac{\partial\Psi_m}{\partial\boldsymbol F}(\boldsymbol F) \,\mathrm dV
#   + \int_\Gamma (\partial_t\boldsymbol u - \boldsymbol v)\cdot\boldsymbol\psi \,\mathrm dA = 0 ,
# \end{aligned}
# ```
# with the viscous stress ``\boldsymbol\Sigma = \frac{\mu_f}{J}\left(\nabla_0\boldsymbol v\,\boldsymbol H^T + \boldsymbol H\,\nabla_0\boldsymbol v^T\right)\boldsymbol H``
# (the Cauchy stress of a Newtonian liquid, ``\mu_f(\nabla_x\boldsymbol v + \nabla_x\boldsymbol v^T)``, brought to the
# undeformed mesh). ``\partial_t`` is the BDF2 derivative of the model (BDF1 in the first step).
#
# **No stabilisation.** Plain Galerkin is enough here, for two reasons. The pressure needs none: Taylor–Hood elements
# (quadratic velocity, linear pressure) satisfy the inf–sup condition, unlike the equal-order elements of tutorial 11.
# The convection needs none either: at ``Re = 100`` the boundary layers on the cylinder (diameter ``D = 0.1`` m) and
# the flag are about ``D/\sqrt{Re} = 0.01`` m thick, covered by one quadratic element on the cylinder (0.01 m) and two on
# the flag (0.005 m). That is enough here: the computed velocity and vorticity have no node-to-node oscillations, and
# with SUPG and LSIC the swing of the flag is 5 % wider than in the benchmark instead of 2 %.
#
# **Tangent.** Newton needs the derivative of every term along ``(\Delta\boldsymbol u, \Delta\boldsymbol v, \Delta p)``.
# The flag and the mesh give the second derivatives of their energies:
# ```math
# \int_{\Omega_s} \rho_s\,\partial_t\Delta\boldsymbol v\cdot\boldsymbol\varphi
#   + \beta\,\nabla_0\boldsymbol\varphi : \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} : \nabla_0\Delta\boldsymbol v \,\mathrm dV ,
# \qquad \int_{\Omega_f} a\,\nabla_0\boldsymbol\psi : \frac{\partial^2\Psi_m}{\partial\boldsymbol F\,\partial\boldsymbol F} : \nabla_0\Delta\boldsymbol u \,\mathrm dV ,
# ```
# with ``\beta = 2\Delta t/3`` the coefficient of ``\boldsymbol v`` in ``\boldsymbol d(\boldsymbol v)`` (the mesh adds the
# linear term of ``\Gamma``). The liquid also depends on ``\boldsymbol u`` through ``J``, ``\boldsymbol H`` and
# ``\boldsymbol c = \boldsymbol v - \partial_t\boldsymbol u``. In 2D ``\boldsymbol H`` is affine in ``\nabla_0\boldsymbol u``:
# its derivative is the cofactor of the increment, ``\mathrm{cof}(\nabla_0\Delta\boldsymbol u)``, and that of ``J`` is
# ``\boldsymbol H : \nabla_0\Delta\boldsymbol u``.
#
# Data of FSI2: ``\rho_f = 10^3``, ``\rho_s = 10^4`` kg/m³, ``\mu_f = 1`` Pa s, ``\mu_s = 0.5`` MPa, ``\nu_s = 0.4``,
# parabolic inflow with maximum ``U_m = 1.5`` m/s (mean 1 m/s, ``Re = 100``), switched on smoothly during the first two
# seconds.
#
# ## 1. Mesh
# 6 153 triangles (`data/models/turek_fsi.jl`): surfaces `fluid` and `solid`, which share the nodes of the three free
# sides of the flag (`interface`); `clamp` is where the flag is attached to the cylinder.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
Γ = BoundaryTriangulation(Ωf, tags="interface")
dΩf, dΩs, dΓ = Measure(Ωf, 4), Measure(Ωs, 4), Measure(Γ, 4)
areas = collect(get_cell_measure(Ωf))
a = CellField(1e-12 .* maximum(areas) ./ areas, Ωf)       # weight of the mesh

# ## 2. Materials
# Calling a model gives its energy and its two derivatives as functions of ``\boldsymbol F`` (tutorial 5); the
# kinematics gives ``\boldsymbol F``, ``\boldsymbol H`` and ``J`` as functions of ``\nabla_0\boldsymbol u`` (`∇(u)'` in
# Gridap).
const ρf, μf, ρs, μs, νs, Um, Hc = 1e3, 1.0, 1e4, 0.5e6, 0.4, 1.5, 0.41   # Hc: height of the channel
Ψ, ∂Ψ∂F, ∂Ψ∂FF = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()        # flag: neo-Hooke (μ2 = 0)
Ψm, ∂Ψm∂F, ∂Ψm∂FF = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()                 # mesh
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))

# The liquid at a point, as functions of ``\boldsymbol F`` (`Fu`), ``\nabla_0\boldsymbol v`` (`Gv`) and ``\boldsymbol c``,
# and their derivatives (`d…`) along a change `dGu` of ``\nabla_0\boldsymbol u``.
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, c) = Gv ⋅ (H(Fu)' ⋅ c)                       # ∇v Hᵀ c
divJ(Fu, Gv) = Gv ⊙ H(Fu)                                 # H : ∇v
dJ(Fu, dGu) = H(Fu) ⊙ dGu
function dΣ(Fu, Gv, p, dGu)                              # derivative of Σ − p H
  S, dH = Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv', H(dGu)
  -p * dH + (μf / J(Fu)) * ((Gv ⋅ dH' + dH ⋅ Gv') ⋅ H(Fu) + S ⋅ dH - (dJ(Fu, dGu) / J(Fu)) * (S ⋅ H(Fu)))
end
dconv(Gv, c, dGu) = Gv ⋅ (H(dGu)' ⋅ c)
ddivJ(Gv, dGu) = Gv ⊙ H(dGu)
ω(Fu, Gv) = (L = Gv ⋅ H(Fu)' / J(Fu); L[2, 1] - L[1, 2])  # vorticity, for the output

# ## 3. Weak form
# One function per line of the weak form, and its tangent. `ut`, `vt` are ``\partial_t\boldsymbol u``,
# ``\partial_t\boldsymbol v``; `du`, `dv`, `dp`, `dut`, `dvt` their increments. In the flag, `Gd0` is the gradient of
# the known part of ``\boldsymbol d(\boldsymbol v)`` and `β` its coefficient of ``\boldsymbol v``.
r_solid(Gd0, β, v, vt, φ) = ∫(ρs * (vt ⋅ φ) + (∂Ψ∂F ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⊙ ∇(φ)')dΩs
j_solid(Gd0, β, v, dv, dvt, φ) = ∫(ρs * (dvt ⋅ φ) + β * (((∂Ψ∂FF ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⋅² ∇(dv)') ⊙ ∇(φ)'))dΩs

r_mesh(u, v, ut, ψ) = ∫(a * ((∂Ψm∂F ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf + ∫((ut - v) ⋅ ψ)dΓ
j_mesh(u, du, dv, dut, ψ) = ∫(a * (((∂Ψm∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf + ∫((dut - dv) ⋅ ψ)dΓ

function r_fluid(u, v, p, ut, vt, φ, q)
  Fu = F ∘ ∇(u)'
  ∫(ρf * ((J ∘ Fu) * (vt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(v)', v - ut)) ⋅ φ) + (Σ ∘ (Fu, ∇(v)')) ⊙ ∇(φ)' -
    p * ((H ∘ Fu) ⊙ ∇(φ)') - q * (divJ ∘ (Fu, ∇(v)')))dΩf
end
function j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q)
  Fu = F ∘ ∇(u)'
  ∫(ρf * ((dJ ∘ (Fu, ∇(du)')) * (vt ⋅ φ)) + ρf * ((dconv ∘ (∇(v)', v - ut, ∇(du)')) ⋅ φ) -                 # along du
    ρf * ((conv ∘ (Fu, ∇(v)', dut)) ⋅ φ) + (dΣ ∘ (Fu, ∇(v)', p, ∇(du)')) ⊙ ∇(φ)' - q * (ddivJ ∘ (∇(v)', ∇(du)')))dΩf +
  ∫(ρf * ((J ∘ Fu) * (dvt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(dv)', v - ut)) ⋅ φ) + ρf * ((conv ∘ (Fu, ∇(v)', dv)) ⋅ φ) +  # along dv
    (Σ ∘ (Fu, ∇(dv)')) ⊙ ∇(φ)' - q * (divJ ∘ (Fu, ∇(dv)')))dΩf -
  ∫(dp * ((H ∘ Fu) ⊙ ∇(φ)'))dΩf                                                                             # along dp
end

# ## 4. Finite element spaces
# Taylor–Hood (tutorial 10): quadratic ``\boldsymbol u`` and ``\boldsymbol v``, linear ``p``. The mesh is fixed on the
# outer boundary and on the cylinder; the inflow grows smoothly during the first two seconds. The displacement of the
# flag lives in `Vd`, outside the unknowns: `dn` and `dnm1` hold ``\boldsymbol d^n`` and ``\boldsymbol d^{n-1}``.
v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
ramp(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0
fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...)
bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...)
bcs = MultiFieldBC([bcu, bcv, NothingBC()])
reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 2)
Vu = TestFESpace(Ωf, reffe, bcu, conformity=:H1)
Vv = TestFESpace(model, reffe, bcv, conformity=:H1)
Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
V = MultiFieldFESpace([Vu, Vv, Vp])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vv, bcv, 0.0), TrialFESpace(Vp)])
Vd = TestFESpace(Ωs, reffe, BoundaryConditions(fixed("clamp")...), conformity=:H1)
dn, dnm1 = zero(Vd), zero(Vd)

# ## 5. Solve
# `res` and `jac` add the three lines for the step being solved (`ctx[1]` and `ctx[2]` are the time contexts of
# ``\boldsymbol u`` and ``\boldsymbol v``). `bdf` gives the coefficients of
# ``\boldsymbol d(\boldsymbol v) = c_1\boldsymbol d^n + c_2\boldsymbol d^{n-1} + \beta\boldsymbol v``.
bdf(step, Δt) = step == 1 ? (1.0, 0.0, Δt) : (4 / 3, -1 / 3, 2Δt / 3)
nstep = Ref(0)                                            # the step being solved
function res(ctx)
  nstep[] = ctx.step
  c1, c2, β = bdf(ctx.step, ctx.Δt)
  Gd0 = c1 * ∇(dn)' + c2 * ∇(dnm1)'
  ((u, v, p), (ψ, φ, q)) -> begin
    ut, vt = ∂t(ctx[1], u), ∂t(ctx[2], v)
    r_fluid(u, v, p, ut, vt, φ, q) + r_mesh(u, v, ut, ψ) + r_solid(Gd0, β, v, vt, φ)
  end
end
function jac(ctx)
  c1, c2, β = bdf(ctx.step, ctx.Δt)
  Gd0 = c1 * ∇(dn)' + c2 * ∇(dnm1)'
  ((u, v, p), (du, dv, dp), (ψ, φ, q)) -> begin
    ut, vt, dut, dvt = ∂t(ctx[1], u), ∂t(ctx[2], v), δ∂t(ctx[1], du), δ∂t(ctx[2], dv)
    j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q) + j_mesh(u, du, dv, dut, ψ) + j_solid(Gd0, β, v, dv, dvt, φ)
  end
end

# BDF2 with a fixed step ``\Delta t = 0.01`` s (`maxbisec=0`: the formula of ``\boldsymbol d(\boldsymbol v)`` assumes
# equal steps). Here `t_end = 1` s, the start of the run (four or five minutes); the whole run, `t_end = 14.0`,
# takes about an hour and its history is saved in `data/reference/fsi_flag_fsi2.csv`.
#
# After every step, `advance_flag` updates ``\boldsymbol d^{n-1}`` and ``\boldsymbol d^n``. The post-processor records
# the tip A and the forces on the cylinder and the flag: minus the fluid residual tested with ``\boldsymbol e_x``
# (drag) or ``\boldsymbol e_y`` (lift) on their surface, more accurate than integrating the stress. The vorticity is
# projected onto linear functions for ParaView (`L2Projector`).
Δt, t_end = 0.01, 1.0
nls = NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15)
problem = TransientModel(res, jac, U, V, bcs; scheme=BDF(2), nls, backend=:compiled)
flag(vh) = ((c1, c2, β) = bdf(nstep[], Δt); interpolate(c1 * dn + c2 * dnm1 + β * vh, Vd))
function advance_flag(xh, xh⁻)
  d = flag(xh[2])
  get_free_dof_values(dnm1) .= get_free_dof_values(dn)
  get_free_dof_values(dn) .= get_free_dof_values(d)
end
Ve = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Ve, VectorValue(1.0, 0.0))), zero(TrialFESpace(Ve, VectorValue(0.0, 1.0)))
points = get_cell_points(dΩf)
proj = L2Projector(dΩf; backend=:compiled)
post = PostProcessor(problem; filepath="results/fsi_flag", name="flag", when=Every(10)) do post
  uh, vh, ph = get_state(post)
  un, vn, _ = get_previous_state(problem)
  ut, vt, Fu = (uh - un) / Δt, (vh - vn) / Δt, F ∘ ∇(uh)'
  ωh = L2_projection(ω ∘ (Fu, ∇(vh)'), proj)
  write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph, "ω" => ωh; name="fluid")
  write_step(post, Ωs, "u" => flag(vh), "v" => vh; name="solid")
  uA = uh(Point(0.6, 0.2))                                # the tip is on Γ, where the mesh follows the flag
  (; ux=uA[1], uy=uA[2], drag=-sum(r_fluid(uh, vh, ph, ut, vt, ex, 0.0)), lift=-sum(r_fluid(uh, vh, ph, ut, vt, ey, 0.0)),
     Jmin=minimum(minimum, (J ∘ Fu)(points)))
end
solve!(problem; stepping=TimeStepping(; Δt, t_end, maxbisec=0), post, on_converged=advance_flag)

# ## 6. Results
# Open `results/fsi_flag/flag.pvd` in ParaView (*Warp By Vector* with `u` shows the deformed mesh). The run above
# stops while the inflow is still growing.
history = get_history(post)
println("t = ", history.time[end], " s   ux(A) = ", history.ux[end], "   uy(A) = ", history.uy[end], "   drag = ",
        history.drag[end], "   lift = ", history.lift[end], "   min J = ", minimum(history.Jmin))

# In the whole run the flag starts to swing at ``t \approx 3`` s and the motion is periodic from ``t \approx 11`` s.
# Mean ± amplitude over the last three seconds of the saved history, as the benchmark reports them:
#
#md # ![Tip displacement and lift in the periodic regime](../assets/fsi_flag_result.svg)
#nb # ![Tip displacement and lift in the periodic regime](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_result.svg)
#
# | | this mesh | Turek & Hron (2006) |
# |:--|:--|:--|
# | ``u_y(A)`` | 1.20 ± 82.2 mm, 1.92 Hz | 1.23 ± 80.6 mm, 2.0 Hz |
# | ``u_x(A)`` | −15.3 ± 13.5 mm | −14.58 ± 12.44 mm |
# | drag | 213.0 ± 76.1 N/m | 208.83 ± 73.75 N/m |
# | lift | 1.5 ± 243.6 N/m | 0.88 ± 234.2 N/m |
#
# The swing and the forces are within 2 to 4 % of the benchmark, the horizontal motion of the tip within 5 to 8 %:
# the level of this mesh (the reference values come from much finer ones). The smallest Jacobian of the fluid
# mesh is 0.48, at the widest swing.
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv")), 1)]
last3 = filter(s -> s[1] >= saved[end][1] - 3, saved)
for (name, k, unit) in (("ux(A)", 2, " m"), ("uy(A)", 3, " m"), ("drag", 4, " N/m"), ("lift", 5, " N/m"))
  lo, hi = extrema(getindex.(last3, k))
  println(name, " = ", (hi + lo) / 2, " ± ", (hi - lo) / 2, unit)
end

# ## Try it yourself
# - The whole run: `t_end = 14.0` (about an hour). With `when=Every(2)` it writes the frames of the animation above.
# - A plain Laplace equation for the mesh, `∫(a * (∇(u)' ⊙ ∇(ψ)'))dΩf` in `r_mesh` and `∫(a * (∇(du)' ⊙ ∇(ψ)'))dΩf` in
#   `j_mesh`: in the whole run an element next to the flag turns inside out at ``t = 8.7`` s.
# - SUPG and LSIC stabilisation of the liquid: validation example E20 has the forms and their tangent; `STAB = true`
#   there runs the whole case with them.
