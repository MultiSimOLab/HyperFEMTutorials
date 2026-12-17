# # Fluid–structure interaction with stabilised linear elements
#
# The flag of tutorial 18 again, on the same mesh, with linear elements for everything (mesh displacement, velocity
# and pressure) in the formulation of R. Ortigosa. Linear velocities and pressures are cheap but unstable: this
# tutorial shows the three terms that stabilise them (SUPG, PSPG and LSIC) on a moving mesh, what each one does and
# how its parameter is chosen. Liquid, flag and mesh are still solved together, in one Newton loop.
#
#md # ![The flag and the vortices over one period (animation of tutorial 18)](../assets/fsi_flag_vortices.gif)
#nb # ![The flag and the vortices over one period (animation of tutorial 18)](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_vortices.gif)
#
# You will use: the stabilised linear elements of tutorial 11 on a moving mesh, the previous states of the time
# context to predict the geometry, and fields kept outside the unknowns and updated after every step (`on_converged`).
#
# ## The problem
# Unknowns, test functions, data, materials and boundary conditions are those of tutorial 18: displacement of the
# fluid mesh ``\boldsymbol u``, velocity of the liquid and of the flag ``\boldsymbol v``, pressure ``p``. The flag and
# the mesh equation do not change (BDF2, with the displacement of the flag ``\boldsymbol d(\boldsymbol v)`` outside
# the unknowns). Two things do.
#
# **Predicted geometry.** The liquid is integrated on the mesh extrapolated from the two previous steps,
# ```math
# \boldsymbol u^* = 2\boldsymbol u^n - \boldsymbol u^{n-1}, \qquad
# \boldsymbol c = \boldsymbol v^* - \boldsymbol w^* = (2\boldsymbol v^n - \boldsymbol v^{n-1}) - (2\boldsymbol w^n - \boldsymbol w^{n-1}) ,
# ```
# with ``\boldsymbol F``, ``\boldsymbol H``, ``J`` those of ``\boldsymbol u^*`` and ``\boldsymbol w^n`` the mesh
# velocity (the BDF2 derivative of ``\boldsymbol u``). Nothing in the liquid depends on the new displacement, so the
# liquid is linear in ``(\boldsymbol v, p)``, as in tutorial 11: its tangent is the residual applied to the
# increments, and the derivatives with respect to the mesh motion of tutorial 18 are not needed. The price is an error
# of order ``\Delta t^2`` in the position of the fluid domain; velocities and forces on the interface are still
# balanced at the new time.
#
# **Linear elements.** Quadratic velocities with linear pressures (tutorial 18) need no stabilisation. Linear
# velocities with linear pressures do, for two different reasons.
#
# ## The stabilisation
# SUPG and PSPG are built with the momentum residual of the liquid inside each element,
# ```math
# \boldsymbol R = \rho_f\,\partial_t\boldsymbol v + \rho_f(\nabla_x\boldsymbol v)\,\boldsymbol c + \nabla_x p ,
# \qquad \nabla_x(\cdot) = \nabla_0(\cdot)\,\boldsymbol F^{-1} ,
# ```
# (the viscous term vanishes: with linear ``\boldsymbol u`` and ``\boldsymbol v`` the gradient
# ``\nabla_x\boldsymbol v`` is constant in each element); LSIC is built with ``\nabla_x\!\cdot\boldsymbol v``. Both are
# zero for the exact solution, so the three terms do not change the problem that is solved: they vanish as the mesh is
# refined. Added to the liquid of tutorial 18:
# ```math
# \int_{\Omega_f} J\Big[\underbrace{\tau_m\,(\nabla_x\boldsymbol\varphi)\,\boldsymbol c\cdot\boldsymbol R}_{\text{SUPG}}
#   \;-\; \underbrace{\frac{\tau_m}{\rho_f}\,\nabla_x q\cdot\boldsymbol R}_{\text{PSPG}}
#   \;+\; \underbrace{\rho_f\tau_c\,(\nabla_x\!\cdot\boldsymbol\varphi)(\nabla_x\!\cdot\boldsymbol v)}_{\text{LSIC}}\Big]\mathrm dV .
# ```
# - **PSPG** (pressure). With equal-order elements the pressure is not controlled by the incompressibility row
#   ``q\,\nabla_x\!\cdot\boldsymbol v`` (the inf–sup condition fails), and it oscillates from node to node. PSPG tests
#   ``\boldsymbol R`` with ``\nabla_x q``: this puts ``\frac{\tau_m}{\rho_f}\nabla_x q\cdot\nabla_x p`` in the
#   pressure row, a Laplacian of the pressure that removes the oscillation. This is the term that equal-order elements
#   cannot do without.
#
#md #   ![Pressure at t = 1.2 s without and with PSPG](../assets/fsi_flag_stabilised_pspg.png)
#nb #   ![Pressure at t = 1.2 s without and with PSPG](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_stabilised_pspg.png)
#
# - **SUPG** (convection). Where the liquid crosses an element faster than viscosity acts on it
#   (``|\boldsymbol c|h/2\nu > 1``; here up to 28 in the wake), the velocity of plain Galerkin oscillates. SUPG tests
#   ``\boldsymbol R`` with the derivative of ``\boldsymbol\varphi`` along the flow, which adds diffusion in that
#   direction only. On a moving mesh the flow that matters is the one relative to the mesh, ``\boldsymbol c``.
# - **LSIC** (incompressibility). PSPG changes the mass row, so the liquid can lose some mass; LSIC penalises
#   ``\nabla_x\!\cdot\boldsymbol v`` to recover it.
#
# **Parameters.** With ``\nu = \mu_f/\rho_f`` and ``h = \sqrt{2|K|}`` the size of each undeformed triangle,
# ```math
# \tau_m = \left(\boldsymbol c\cdot\boldsymbol G\boldsymbol c + C_I\,\nu^2\,\boldsymbol G:\boldsymbol G\right)^{-1/2}, \qquad
# \tau_c = \frac{1}{\tau_m\operatorname{tr}\boldsymbol G}, \qquad
# \boldsymbol G = \frac{4}{h^2}\boldsymbol F^{-T}\boldsymbol F^{-1}, \qquad C_I = 4.5 .
# ```
# ``\boldsymbol G`` measures the deformed element
# (``\boldsymbol c\cdot\boldsymbol G\boldsymbol c = (2|\boldsymbol c|/h)^2`` on a mesh at rest, where ``\tau_m`` is
# the ``\tau_s`` of tutorial 11). ``\tau_m`` is a time: the shorter of the time the liquid takes to cross the element
# and the time viscosity takes to act across it. It does not contain ``\Delta t``: with the usual extra term
# ``(2/\Delta t)^2`` under the root, ``\tau_m \to \Delta t/2`` for small steps, PSPG fades away and the pressure
# oscillates again.
#
# ## 1. Mesh
# The mesh of tutorial 18, with the weight `a` of the mesh equation and the size `h` of each triangle.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
Γ = BoundaryTriangulation(Ωf, tags="interface")
dΩf, dΩs, dΓ = Measure(Ωf, 3), Measure(Ωs, 3), Measure(Γ, 3)
areas = collect(get_cell_measure(Ωf))
a = CellField(1e-12 .* maximum(areas) ./ areas, Ωf)       # weight of the mesh
h = CellField(sqrt.(2 .* areas), Ωf)

# ## 2. Materials and kinematics
# As in tutorial 18, without the derivatives along the mesh motion.
const ρf, μf, ρs, μs, νs, Um, Hc = 1e3, 1.0, 1e4, 0.5e6, 0.4, 1.5, 0.41   # Hc: height of the channel
Ψ, ∂Ψ∂F, ∂Ψ∂FF = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()        # flag: neo-Hooke (μ2 = 0)
Ψm, ∂Ψm∂F, ∂Ψm∂FF = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()                 # mesh
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, c) = Gv ⋅ (H(Fu)' ⋅ c)                       # ∇v Hᵀ c = J (∇ₓv) c
divJ(Fu, Gv) = Gv ⊙ H(Fu)                                 # H : ∇v = J ∇ₓ·v
ω(Fu, Gv) = (L = Gv ⋅ H(Fu)' / J(Fu); L[2, 1] - L[1, 2])  # vorticity, for the output

# ## 3. Stabilisation
# At a point, from ``\boldsymbol F`` (`Fu`), ``\boldsymbol c`` and `h`: the parameters, the residual `R` and the three
# weights. The three switches are for the exercises at the end.
const SUPG, PSPG, LSIC = 1.0, 1.0, 1.0
G(Fu, h) = (Fi = H(Fu)' / J(Fu); (4 / h^2) * (Fi' ⋅ Fi))                         # 4 F⁻ᵀF⁻¹ / h²
τm(Fu, c, h) = 1 / sqrt(c ⋅ (G(Fu, h) ⋅ c) + 4.5 * (μf / ρf)^2 * (G(Fu, h) ⊙ G(Fu, h)))
τc(Fu, c, h) = 1 / (τm(Fu, c, h) * tr(G(Fu, h)))
R(Fu, vt, Gv, c, Gp) = ρf * vt + (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ Gp) / J(Fu)
supg(Fu, c, h, Gφ) = SUPG * τm(Fu, c, h) * conv(Fu, Gφ, c)                       # τm J (∇ₓφ) c
pspg(Fu, c, h, Gq) = PSPG * (τm(Fu, c, h) / ρf) * (H(Fu) ⋅ Gq)                   # (τm/ρf) J ∇ₓq
lsic(Fu, c, h) = LSIC * ρf * τc(Fu, c, h) / J(Fu)                                # ρf τc / J

# ## 4. Weak form
# The flag and the mesh are those of tutorial 18 (in the flag, `Gd0` is the gradient of the known part of
# ``\boldsymbol d(\boldsymbol v)`` and `β` its coefficient of ``\boldsymbol v``). The liquid is the Galerkin integral
# of tutorial 18 plus the stabilisation, on the predicted geometry `Fu` with the predicted `c`: linear in
# `(v, p, vt)`.
r_solid(Gd0, β, v, vt, φ) = ∫(ρs * (vt ⋅ φ) + (∂Ψ∂F ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⊙ ∇(φ)')dΩs
j_solid(Gd0, β, v, dv, dvt, φ) = ∫(ρs * (dvt ⋅ φ) + β * (((∂Ψ∂FF ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⋅² ∇(dv)') ⊙ ∇(φ)'))dΩs

r_mesh(u, v, ut, ψ) = ∫(a * ((∂Ψm∂F ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf + ∫((ut - v) ⋅ ψ)dΓ
j_mesh(u, du, dv, dut, ψ) = ∫(a * (((∂Ψm∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf + ∫((dut - dv) ⋅ ψ)dΓ

function r_fluid(Fu, c, v, p, vt, φ, q)
  Rh = R ∘ (Fu, vt, ∇(v)', c, ∇(p))
  ∫(ρf * ((J ∘ Fu) * (vt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(v)', c)) ⋅ φ) + (Σ ∘ (Fu, ∇(v)')) ⊙ ∇(φ)' -
    p * ((H ∘ Fu) ⊙ ∇(φ)') - q * (divJ ∘ (Fu, ∇(v)')))dΩf +                                        # Galerkin
  ∫((supg ∘ (Fu, c, h, ∇(φ)')) ⋅ Rh - (pspg ∘ (Fu, c, h, ∇(q))) ⋅ Rh +
    (lsic ∘ (Fu, c, h)) * ((divJ ∘ (Fu, ∇(φ)')) * (divJ ∘ (Fu, ∇(v)'))))dΩf                        # SUPG, PSPG, LSIC
end

# ## 5. Finite element spaces
# The spaces and conditions of tutorial 18, with linear elements. Outside the unknowns: the displacement of the flag
# and the mesh velocity at the last two steps (`dn`, `dnm1`, `wn`, `wnm1`).
v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
ramp(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0
fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...)
bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...)
bcs = MultiFieldBC([bcu, bcv, NothingBC()])
reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
Vu = TestFESpace(Ωf, reffe, bcu, conformity=:H1)
Vv = TestFESpace(model, reffe, bcv, conformity=:H1)
Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
V = MultiFieldFESpace([Vu, Vv, Vp])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vv, bcv, 0.0), TrialFESpace(Vp)])
Vd = TestFESpace(Ωs, reffe, BoundaryConditions(fixed("clamp")...), conformity=:H1)
dn, dnm1, wn, wnm1 = zero(Vd), zero(Vd), zero(Vu), zero(Vu)

# ## 6. Solve
# `predicted` extrapolates the geometry and ``\boldsymbol c`` to the new time (in the first step there is only one
# previous state). `bdf` gives the coefficients of ``\boldsymbol d(\boldsymbol v)``, as in tutorial 18. `res` keeps
# the data of the step in `now` for the forces, the flag and the mesh velocity. In `jac` the liquid is `r_fluid`
# itself, applied to the increments.
bdf(step, Δt) = step == 1 ? (1.0, 0.0, Δt) : (4 / 3, -1 / 3, 2Δt / 3)
function predicted(ctx)
  k1, k2 = ctx.step == 1 ? (1.0, 0.0) : (2.0, -1.0)
  cu, cv = ctx[1], ctx[2]
  F ∘ (k1 * ∇(cu.u⁻)' + k2 * ∇(cu.u⁻⁻)'), k1 * (cv.u⁻ - wn) + k2 * (cv.u⁻⁻ - wnm1)
end
now = Ref{Any}()
function res(ctx)
  cu, cv = ctx[1], ctx[2]
  Fu, c = predicted(ctx)
  c1, c2, β = bdf(ctx.step, ctx.Δt)
  Gd0 = c1 * ∇(dn)' + c2 * ∇(dnm1)'
  now[] = (; Fu, c, cu, cv, step=ctx.step)
  ((u, v, p), (ψ, φ, q)) -> begin
    ut, vt = ∂t(cu, u), ∂t(cv, v)
    r_solid(Gd0, β, v, vt, φ) + r_fluid(Fu, c, v, p, vt, φ, q) + r_mesh(u, v, ut, ψ)
  end
end
function jac(ctx)
  cu, cv = ctx[1], ctx[2]
  Fu, c = predicted(ctx)
  c1, c2, β = bdf(ctx.step, ctx.Δt)
  Gd0 = c1 * ∇(dn)' + c2 * ∇(dnm1)'
  ((u, v, p), (du, dv, dp), (ψ, φ, q)) -> begin
    dut, dvt = δ∂t(cu, du), δ∂t(cv, dv)
    j_solid(Gd0, β, v, dv, dvt, φ) + r_fluid(Fu, c, dv, dp, dvt, φ, q) + j_mesh(u, du, dv, dut, ψ)
  end
end

# As in tutorial 18: `BDF(2)`, ``\Delta t = 0.01`` s with a fixed step (`maxbisec=0`: the extrapolation assumes equal
# steps), one second of the run here (six or seven minutes, five of them compiling) and the whole run,
# `t_end = 14.0` (about twenty minutes), saved in `data/reference/fsi_flag_stabilised_fsi2.csv`.
#
# After every step, `advance` updates the flag with its formula and the mesh velocity with the BDF2 derivative of the
# new ``\boldsymbol u``. The forces are minus the fluid residual of the step, tested with ``\boldsymbol e_x`` and
# ``\boldsymbol e_y`` on the cylinder and the flag (`q0` is a zero pressure test function, because PSPG takes its
# gradient).
Δt, t_end = 0.01, 1.0
nls = NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15)
problem = TransientModel(res, jac, U, V, bcs; scheme=BDF(2), nls, backend=:compiled)
flag(vh) = ((c1, c2, β) = bdf(now[].step, Δt); interpolate(c1 * dn + c2 * dnm1 + β * vh, Vd))
function advance(xh, xh⁻)
  uh, vh, _ = xh
  d = flag(vh)
  w = interpolate(∂t(now[].cu, uh), Vu)
  get_free_dof_values(dnm1) .= get_free_dof_values(dn)
  get_free_dof_values(dn) .= get_free_dof_values(d)
  get_free_dof_values(wnm1) .= get_free_dof_values(wn)
  get_free_dof_values(wn) .= get_free_dof_values(w)
end
Ve = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Ve, VectorValue(1.0, 0.0))), zero(TrialFESpace(Ve, VectorValue(0.0, 1.0)))
q0 = zero(Vp)
points = get_cell_points(dΩf)
proj = L2Projector(dΩf; backend=:compiled)
post = PostProcessor(problem; filepath="results/fsi_flag_stabilised", name="flag", when=Every(10)) do post
  uh, vh, ph = get_state(post)
  (; Fu, c, cv) = now[]
  Fh, vt = F ∘ ∇(uh)', ∂t(cv, vh)
  ωh = L2_projection(ω ∘ (Fh, ∇(vh)'), proj)
  write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph, "ω" => ωh; name="fluid")
  write_step(post, Ωs, "u" => flag(vh), "v" => vh; name="solid")
  uA = uh(Point(0.6, 0.2))                                # the tip is on Γ, where the mesh follows the flag
  (; ux=uA[1], uy=uA[2], drag=-sum(r_fluid(Fu, c, vh, ph, vt, ex, q0)), lift=-sum(r_fluid(Fu, c, vh, ph, vt, ey, q0)),
     Jmin=minimum(minimum, (J ∘ Fh)(points)))
end
solve!(problem; stepping=TimeStepping(; Δt, t_end, maxbisec=0), post, on_converged=advance)

# ## 7. Results
# Open `results/fsi_flag_stabilised/flag.pvd` in ParaView, as in tutorial 18.
history = get_history(post)
println("t = ", history.time[end], " s   ux(A) = ", history.ux[end], "   uy(A) = ", history.uy[end], "   drag = ",
        history.drag[end], "   lift = ", history.lift[end], "   min J = ", minimum(history.Jmin))

# The whole run next to tutorial 18 and the benchmark (mean ± amplitude over the last three seconds of the saved
# histories):
#
#md # ![Tip displacement and lift: this tutorial and tutorial 18](../assets/fsi_flag_stabilised_result.svg)
#nb # ![Tip displacement and lift: this tutorial and tutorial 18](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_stabilised_result.svg)
#
# | | this tutorial | tutorial 18 | Turek & Hron (2006) |
# |:--|:--|:--|:--|
# | elements | linear, stabilised | quadratic, linear pressure | |
# | unknowns | 14 179 | 48 615 | |
# | time per step | 0.6 s | 1.4 s | |
# | ``u_y(A)`` | 1.71 ± 78.8 mm, 1.97 Hz | 1.20 ± 82.2 mm, 1.92 Hz | 1.23 ± 80.6 mm, 2.0 Hz |
# | ``u_x(A)`` | −14.1 ± 12.8 mm | −15.3 ± 13.5 mm | −14.58 ± 12.44 mm |
# | drag | 221.4 ± 75.9 N/m | 213.0 ± 76.1 N/m | 208.83 ± 73.75 N/m |
# | lift | 1.8 ± 247.6 N/m | 1.5 ± 243.6 N/m | 0.88 ± 234.2 N/m |
#
# With 29 % of the unknowns and less than half the time per step, the swing of the flag is 4 % narrower than in
# tutorial 18 and 3 % faster, and the lift is the same within 2 %. The mean drag is 4 % higher (6 % above the
# benchmark): linear elements resolve the boundary layers on the cylinder and the flag worse than quadratic ones. The
# smallest Jacobian of the fluid mesh is 0.52.
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_stabilised_fsi2.csv")), 1)]
last3 = filter(s -> s[1] >= saved[end][1] - 3, saved)
for (name, k, unit) in (("ux(A)", 2, " m"), ("uy(A)", 3, " m"), ("drag", 4, " N/m"), ("lift", 5, " N/m"))
  lo, hi = extrema(getindex.(last3, k))
  println(name, " = ", (hi + lo) / 2, " ± ", (hi - lo) / 2, unit)
end

# ## Try it yourself
# - Without PSPG, `PSPG = 0.0`: the pressure oscillates from node to node (image above); in the whole run the
#   oscillation grows and Newton stops after about one second (1.28 s on our machine; the time depends on the
#   round-off from which the oscillation grows).
# - Without SUPG, `SUPG = 0.0`: in the whole run almost nothing changes (swing 0.6 % wider, lift 1 % larger). On this
#   mesh at ``Re = 100`` plain Galerkin still copes with the convection; SUPG matters on coarser meshes or faster
#   flows.
# - Without LSIC, `LSIC = 0.0`: in the whole run the swing is 2 % wider and the amplitudes of lift and drag 4 to
#   5 % larger.
# - The whole run: `t_end = 14.0`.
