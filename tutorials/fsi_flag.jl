# # Fluid–structure interaction: a flag behind a cylinder
#
# The channel of tutorials 10 and 11 with an elastic flag clamped behind the cylinder. The vortices shed by the
# cylinder make the flag swing, and the flag changes the channel the liquid flows through. Fluid, solid and the motion
# of the fluid mesh are solved together, as one system (a *monolithic* solution), and the oscillation is compared
# with the published values of the benchmark (Turek & Hron 2006, case FSI2).
#
#md # ![The flag and the vortices over one period](../assets/fsi_flag_vortices.gif)
#nb # ![The flag and the vortices over one period](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_vortices.gif)
#
#md # ![The channel, the cylinder and the flag](../assets/fsi_flag_problem.svg)
#nb # ![The channel, the cylinder and the flag](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_problem.svg)
#
# You will use: fields on different subdomains in one `TransientModel` (the pressure lives in the fluid only), a
# fluid written on a moving mesh (arbitrary Lagrangian–Eulerian, ALE), constitutive models inside a weak form
# written by hand, a field kept outside the unknowns and moved forward after every step (`on_converged`), an integral
# on the interface, forces computed from the residual, a derived field projected for output (`L2Projector`) and, as
# an option, SUPG and LSIC stabilisation on a moving mesh.
#
# ## The problem
# | unknown | meaning | where | test function |
# |:--|:--|:--|:--|
# | ``\boldsymbol u`` | displacement of the mesh | fluid ``\Omega_f`` | ``\boldsymbol\psi`` |
# | ``\boldsymbol v`` | velocity of the liquid and of the flag | ``\Omega_f \cup \Omega_s`` | ``\boldsymbol\varphi`` |
# | ``p`` | pressure | fluid ``\Omega_f`` | ``q`` |
#
# **Kinematics.** Everything is integrated on the undeformed mesh: ``\boldsymbol F = \boldsymbol I + \nabla\boldsymbol u``,
# ``J = \det\boldsymbol F``, ``\boldsymbol H = J\boldsymbol F^{-T}`` (in 2D ``\boldsymbol H`` is linear in
# ``\nabla\boldsymbol u``); the mesh moves with ``\boldsymbol w = \partial_t\boldsymbol u`` and the liquid is convected with
# its velocity relative to the mesh, ``\boldsymbol c = \boldsymbol v - \boldsymbol w``.
#
# **Flag.** Its displacement ``\boldsymbol d`` is not an unknown: it follows from the velocity with the time integrator
# (BDF2), ``\boldsymbol d^{n+1}(\boldsymbol v) = (4\boldsymbol d^n - \boldsymbol d^{n-1} + 2\Delta t\,\boldsymbol v)/3``
# (``\boldsymbol d^n + \Delta t\,\boldsymbol v`` in the first step), and is updated with the same formula after every step.
# ``\rho_s\,\partial_t\boldsymbol v - \mathrm{Div}\,\boldsymbol P(\boldsymbol F(\boldsymbol d)) = \boldsymbol 0`` in ``\Omega_s``,
# with ``\boldsymbol P`` the first Piola–Kirchhoff stress of the flag.
#
# **Liquid** (ALE). ``\rho_f(\partial_t\boldsymbol v + \nabla_x\boldsymbol v\,\boldsymbol c) - \mathrm{div}_x\boldsymbol\sigma = \boldsymbol 0``,
# ``\mathrm{div}_x\boldsymbol v = 0`` in ``\Omega_f``, with ``\boldsymbol\sigma = -p\boldsymbol I + \mu_f(\nabla_x\boldsymbol v + \nabla_x\boldsymbol v^T)``
# and ``\nabla_x(\cdot) = \nabla(\cdot)\boldsymbol F^{-1}``; on the undeformed mesh,
# ``J\boldsymbol\sigma\boldsymbol F^{-T} = -p\boldsymbol H + \frac{\mu_f}{J}(\nabla\boldsymbol v\,\boldsymbol H^T + \boldsymbol H\,\nabla\boldsymbol v^T)\boldsymbol H``.
#
# **Mesh.** ``-\mathrm{Div}(a\,\boldsymbol P_m(\boldsymbol F)) = \boldsymbol 0`` in ``\Omega_f``, ``a|_K = 10^{-12}\max_{K'}|K'|/|K|``:
# a fictitious solid that resists distortion and cannot be squeezed flat (the third medium of tutorial 13,
# ``\boldsymbol P_m``), stiffer in the small elements, which then follow the flag almost rigidly (a plain Laplace
# equation turns an element inside out before the flag reaches its full swing).
#
# **Interface** ``\Gamma``. ``\boldsymbol v`` is continuous (the liquid sticks to the flag) and has one test function on
# both sides, so the forces balance without any interface term; the mesh follows the flag,
# ``\partial_t\boldsymbol u = \boldsymbol v`` on ``\Gamma``.
#
# **Residuals.**
# ```math
# \begin{aligned}
# R_s &= \int_{\Omega_s} \rho_s\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi + \boldsymbol P(\boldsymbol F(\boldsymbol d(\boldsymbol v))) : \nabla\boldsymbol\varphi \,\mathrm d\Omega_s \\
# R_{f,v} &= \int_{\Omega_f} \rho_f J\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi + \rho_f\,\nabla\boldsymbol v\,\boldsymbol H^T\boldsymbol c\cdot\boldsymbol\varphi + J\boldsymbol\sigma\boldsymbol F^{-T} : \nabla\boldsymbol\varphi \,\mathrm d\Omega_f \\
# R_{f,p} &= -\int_{\Omega_f} q\,\boldsymbol H : \nabla\boldsymbol v \,\mathrm d\Omega_f \\
# R_m &= \int_{\Omega_f} a\,\boldsymbol P_m(\boldsymbol F) : \nabla\boldsymbol\psi \,\mathrm d\Omega_f + \int_\Gamma (\partial_t\boldsymbol u - \boldsymbol v)\cdot\boldsymbol\psi \,\mathrm d\Gamma
# \end{aligned}
# ```
# **Monolithic system.** ``R_s + R_{f,v} + R_{f,p} + R_m = 0`` for all ``(\boldsymbol\psi, \boldsymbol\varphi, q)``, solved by
# one Newton loop on ``(\boldsymbol u, \boldsymbol v, p)``, with the derivatives of the fluid terms with respect to the
# mesh motion. ``a`` is tiny (``10^{-12}`` in the largest element) because the mesh rows share the test function
# ``\boldsymbol\psi`` with the interface condition: the mesh must not load it.
#
# **Optional stabilisation** (`stabilised = true` below; off by default). With quadratic velocities and linear pressures
# the pressure needs no stabilisation, but the convection can be stabilised with SUPG and the incompressibility with
# LSIC:
# ```math
# R_{stab} = \int_{\Omega_f} J\tau_M\rho_f\,(\nabla_x\boldsymbol\varphi\,\boldsymbol c)\cdot\boldsymbol r_M
#   + \frac{\tau_C}{J}(\boldsymbol H : \nabla\boldsymbol\varphi)(\boldsymbol H : \nabla\boldsymbol v) \,\mathrm d\Omega_f ,
# \qquad \boldsymbol r_M = \rho_f(\partial_t\boldsymbol v + \nabla_x\boldsymbol v\,\boldsymbol c) + \nabla_x p ,
# ```
# ``\hat\tau = [(2|\boldsymbol c|/h)^2 + (4\nu_f/h^2)^2]^{-1/2}``, ``\tau_M = \hat\tau/\rho_f``, ``\tau_C = \rho_f h^2/(4\hat\tau)``,
# ``h^2 = 2J|K|``, ``\nu_f = \mu_f/\rho_f``, without ``\Delta t`` (otherwise the stabilisation would vanish with small
# steps). The viscous term is left out of ``\boldsymbol r_M``. The weights (``\hat\tau``, ``\tau_C`` and the direction
# ``\nabla_x\boldsymbol\varphi\,\boldsymbol c``) are evaluated on the state extrapolated from the two previous steps, so they
# only change the test function and the tangent stays exact.
#
# The flag is a compressible neo-Hookean solid in plane strain with the shear modulus and Poisson's ratio of the
# benchmark (which uses the Saint-Venant–Kirchhoff model; at the bending strains of this case, 2 %, the two agree).
# Data of FSI2: ``\rho_f = 10^3``, ``\rho_s = 10^4`` kg/m³, ``\mu_f = 1`` Pa s, ``\mu_s = 0.5`` MPa, ``\nu_s = 0.4``, mean
# inflow velocity ``\bar U = 2U_m/3 = 1`` m/s (``Re = 100``), switched on smoothly during the first two seconds.
#
# ## 1. Mesh
# 6 153 triangles made with Gmsh (`data/models/turek_fsi.jl`): surfaces `fluid` and `solid`, with the same nodes on
# the three free sides of the flag (`interface`); `clamp` is the arc where the flag is attached to the cylinder.
# `a` is the weight of the mesh equation and `h` the size of each fluid triangle (for the stabilisation).
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
Γ = BoundaryTriangulation(Ωf, tags="interface")
dΩf, dΩs, dΓ = Measure(Ωf, 4), Measure(Ωs, 4), Measure(Γ, 4)
areas = collect(get_cell_measure(Ωf))
a = CellField(1e-12 .* maximum(areas) ./ areas, Ωf)
h = CellField(sqrt.(2 .* areas), Ωf)

# ## 2. Materials and kinematics
# `MooneyRivlin2D` with `μ2 = 0` is the compressible neo-Hookean model in plane strain; it gives ``\boldsymbol P`` and
# its tangent ``\mathbb A`` (tutorial 5). The mesh is the third medium of tutorial 13, `ARAP2D + LogBarrier`.
# `get_Kinematics` gives ``\boldsymbol F`` (as in the other tutorials), its cofactor ``\boldsymbol H`` and ``J``. The
# functions of the fluid take ``\boldsymbol F`` and ``\nabla\boldsymbol v`` at a point: the viscous part of
# ``J\boldsymbol\sigma\boldsymbol F^{-T}``, the convective term and ``J\,\mathrm{div}\,\boldsymbol v``, each linear in
# ``\nabla\boldsymbol v`` and in the convecting velocity ``\boldsymbol c``; the functions `d…` are their derivatives
# along a change `dGu` of ``\nabla\boldsymbol u``.
const ρf, μf, ρs, μs, νs, Um, Hc = 1e3, 1.0, 1e4, 0.5e6, 0.4, 1.5, 0.41   # Hc: height of the channel
_, P, A = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()
_, Pm, Am = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))   # F(∇u), H(F) = cof F, J(F) = det F
dJ(Fu, dGu) = H(Fu) ⊙ dGu
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, c) = Gv ⋅ (H(Fu)' ⋅ c)                       # J (∇ₓv) c
divJ(Fu, Gv) = Gv ⊙ H(Fu)                                 # J divₓ v
function dΣ(Fu, Gv, p, dGu)                              # derivative of -p H + Σ along dGu (in 2D, dH = H(dGu))
  S, dH = Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv', H(dGu)
  -p * dH + (μf / J(Fu)) * ((Gv ⋅ dH' + dH ⋅ Gv') ⋅ H(Fu) + S ⋅ dH - (dJ(Fu, dGu) / J(Fu)) * (S ⋅ H(Fu)))
end
dconv(Gv, c, dGu) = Gv ⋅ (H(dGu)' ⋅ c)
ddivJ(Gv, dGu) = Gv ⊙ H(dGu)
ω(Fu, Gv) = (L = Gv ⋅ H(Fu)' / J(Fu); L[2, 1] - L[1, 2])  # vorticity, from the spatial gradient ∇v F⁻¹

# The stabilisation at a point: `τh` is ``\hat\tau`` and `τc` is ``\tau_C``, from the extrapolated ``\boldsymbol F``
# (`Fs`) and convecting velocity (`cs`); `supg` the weight of ``\boldsymbol r_M`` (`rM`); `drM` the derivative of
# the spatial terms of ``\boldsymbol r_M`` along `dGu`.
τh(Fs, cs, h) = (h2 = h * h * J(Fs); 1 / sqrt(4 * (cs ⋅ cs) / h2 + (4μf / (ρf * h2))^2))
τc(Fs, cs, h) = ρf * h * h * J(Fs) / (4 * τh(Fs, cs, h))
supg(Fs, cs, h, Gφ) = τh(Fs, cs, h) * conv(Fs, Gφ, cs)                     # J τM ρf (∇ₓφ) c
rM(Fu, vt, Gv, c, gp) = ρf * vt + (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ gp) / J(Fu)
rMc(Fu, Gv, c) = ρf * conv(Fu, Gv, c) / J(Fu)
rMp(Fu, gp) = (H(Fu) ⋅ gp) / J(Fu)
drM(Fu, Gv, c, gp, dGu) = (ρf * dconv(Gv, c, dGu) + H(dGu) ⋅ gp - (dJ(Fu, dGu) / J(Fu)) * (ρf * conv(Fu, Gv, c) + H(Fu) ⋅ gp)) / J(Fu)

# ## 3. Weak form
# One residual per physics, with the time derivatives `ut`, `vt` as arguments, and the tangent of each (one trial
# function per term: `du`, `dv`, `dp` and the derivatives `dut`, `dvt`). In the flag, `Gd0` is the gradient of the
# known part of ``\boldsymbol d(\boldsymbol v)`` and `β` its coefficient of ``\boldsymbol v``.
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
r_mesh(u, v, ut, ψ) = ∫(a * ((Pm ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf + ∫((ut - v) ⋅ ψ)dΓ
j_mesh(u, du, dv, dut, ψ) = ∫(a * (((Am ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf + ∫((dut - dv) ⋅ ψ)dΓ
r_solid(Gd0, β, v, vt, φ) = ∫(ρs * (vt ⋅ φ) + (P ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⊙ ∇(φ)')dΩs
j_solid(Gd0, β, v, dv, dvt, φ) = ∫(ρs * (dvt ⋅ φ) + β * (((A ∘ (F ∘ (Gd0 + β * ∇(v)'))) ⋅² ∇(dv)') ⊙ ∇(φ)'))dΩs

# ## 4. Boundary conditions and finite element spaces
# Quadratic ``\boldsymbol u`` on the fluid and ``\boldsymbol v`` on the whole mesh, and a linear pressure on the fluid
# (Taylor–Hood, tutorial 10). The mesh does not move on the outer boundary and on the cylinder; the inflow grows
# smoothly during the first two seconds. The displacement of the flag lives in `Vd`, outside the unknowns: `dn` and
# `dnm1` hold ``\boldsymbol d^n`` and ``\boldsymbol d^{n-1}``.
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
# The forms of the model, with the time contexts of the mesh (`ctx[1]`) and of the velocity (`ctx[2]`).
# `bdf(step, Δt)` gives the coefficients of ``\boldsymbol d(\boldsymbol v) = c_1\boldsymbol d^n + c_2\boldsymbol d^{n-1} + \beta\boldsymbol v``
# (BDF1 in the first step, as the model); `star(ctx)` the extrapolated ``\boldsymbol F`` and convecting velocity that
# weight the stabilisation, from the previous states kept by the model (``2(\cdot)^n - (\cdot)^{n-1}``; the previous
# state in the first step).
const stabilised = false
bdf(step, Δt) = step == 1 ? (1.0, 0.0, Δt) : (4 / 3, -1 / 3, 2Δt / 3)
nstep = Ref(0)                                   # the step being solved, from the time context
function star(ctx)
  e1, e2, ew = ctx.step == 1 ? (1.0, 0.0, 0.0) : (2.0, -1.0, 1 / ctx.Δt)
  cu, cv = ctx[1], ctx[2]
  F ∘ (e1 * ∇(cu.u⁻)' + e2 * ∇(cu.u⁻⁻)'), e1 * cv.u⁻ + e2 * cv.u⁻⁻ - ew * (cu.u⁻ - cu.u⁻⁻)
end
function res(ctx)
  nstep[] = ctx.step
  c1, c2, β = bdf(ctx.step, ctx.Δt)
  Gd0, (Fs, cs) = c1 * ∇(dn)' + c2 * ∇(dnm1)', star(ctx)
  ((u, v, p), (ψ, φ, q)) -> begin
    ut, vt = ∂t(ctx[1], u), ∂t(ctx[2], v)
    r = r_fluid(u, v, p, ut, vt, φ, q) + r_mesh(u, v, ut, ψ) + r_solid(Gd0, β, v, vt, φ)
    stabilised ? r + r_stab(Fs, cs, u, v, p, ut, vt, φ) : r
  end
end
function jac(ctx)
  c1, c2, β = bdf(ctx.step, ctx.Δt)
  Gd0, (Fs, cs) = c1 * ∇(dn)' + c2 * ∇(dnm1)', star(ctx)
  ((u, v, p), (du, dv, dp), (ψ, φ, q)) -> begin
    ut, vt, dut, dvt = ∂t(ctx[1], u), ∂t(ctx[2], v), δ∂t(ctx[1], du), δ∂t(ctx[2], dv)
    j = j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q) + j_mesh(u, du, dv, dut, ψ) + j_solid(Gd0, β, v, dv, dvt, φ)
    stabilised ? j + j_stab(Fs, cs, u, v, p, ut, vt, du, dv, dp, dut, dvt, φ) : j
  end
end

# Second-order BDF with ``\Delta t = 0.01`` s, a fixed step (`maxbisec=0`, and `t_end` a multiple of ``\Delta t``: the
# formula of ``\boldsymbol d(\boldsymbol v)`` is written for equal steps). `t_end = 1` s is the start of the run (four or five minutes with the compilation); the
# whole run to the periodic regime, `t_end = 14.0`, takes about an hour, and its history (`t`, the tip, the forces and
# the smallest Jacobian of the fluid mesh every 0.01 s) is saved in `data/reference/fsi_flag_fsi2.csv`. The force of
# the liquid on the cylinder and the flag is minus the fluid residual (with the stabilisation, if it is on) tested with
# a function that is ``\boldsymbol e_x`` (drag) or ``\boldsymbol e_y`` (lift) on their surface and zero at the other
# nodes: more accurate than integrating the stress on the surface. The vorticity is a derivative and jumps between
# elements; it is written after a projection onto linear continuous functions (the lumped L2 projection of
# `L2Projector`, a weighted average at the nodes). After every converged step, `advance_flag` moves the displacement
# of the flag forward with the formula above (the post-processor, called first, computes it the same way).
Δt, t_end = 0.01, 1.0
problem = TransientModel(res, jac, U, V, bcs; scheme=BDF(2), nls=NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15),
                         backend=:compiled)
Vw = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Vw, VectorValue(1.0, 0.0))), zero(TrialFESpace(Vw, VectorValue(0.0, 1.0)))
points = get_cell_points(dΩf)
proj = L2Projector(dΩf; backend=:compiled)
flag(vh) = ((c1, c2, β) = bdf(nstep[], Δt); interpolate(c1 * dn + c2 * dnm1 + β * vh, Vd))
post = PostProcessor(problem; filepath="results/fsi_flag", name="flag", when=Every(10)) do post
  uh, vh, ph = get_state(post)
  un, vn, _ = get_previous_state(problem)
  ut, vt, Fu = (uh - un) / Δt, (vh - vn) / Δt, F ∘ ∇(uh)'
  ωh = L2_projection(ω ∘ (Fu, ∇(vh)'), proj)
  write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph, "ω" => ωh; name="fluid")
  write_step(post, Ωs, "u" => flag(vh), "v" => vh; name="solid")
  force(e) = -sum(stabilised ? r_fluid(uh, vh, ph, ut, vt, e, 0.0) + r_stab(Fu, vh - ut, uh, vh, ph, ut, vt, e) :
                               r_fluid(uh, vh, ph, ut, vt, e, 0.0))
  uA = uh(Point(0.6, 0.2))                       # the tip is on the interface, where the mesh follows the flag
  (; ux=uA[1], uy=uA[2], drag=force(ex), lift=force(ey), Jmin=minimum(minimum, (J ∘ Fu)(points)))
end
function advance_flag(xh, xh⁻)
  d = flag(xh[2])
  get_free_dof_values(dnm1) .= get_free_dof_values(dn)
  get_free_dof_values(dn) .= get_free_dof_values(d)
end
solve!(problem; stepping=TimeStepping(; Δt, t_end, maxbisec=0), post, on_converged=advance_flag)

# ## 6. Results
# Open `results/fsi_flag/flag.pvd` in ParaView: it holds the fluid and the flag as two parts (*Warp By Vector* with
# `u` shows the deformed mesh). The run above stops while the inflow is still growing.
history = get_history(post)
println("t = ", history.time[end], " s   ux(A) = ", history.ux[end], "   uy(A) = ", history.uy[end], "   drag = ",
        history.drag[end], "   lift = ", history.lift[end], "   min J = ", minimum(history.Jmin))

# From ``t \approx 3`` s the vortices shed by the cylinder make the flag swing; the swing grows by half in every period
# and is periodic from ``t \approx 11`` s. The saved history gives, over its last three seconds, the mean and the
# amplitude of the tip displacement and of the forces, as the benchmark reports them: (max + min)/2 ± (max − min)/2.
# The smallest Jacobian of the fluid mesh over the whole run is 0.48, at the widest swing.
#
#md # ![Tip displacement and lift in the periodic regime](../assets/fsi_flag_result.svg)
#nb # ![Tip displacement and lift in the periodic regime](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_result.svg)
#
# | | this mesh | the same, `stabilised = true` | Turek & Hron (2006) |
# |:--|:--|:--|:--|
# | ``u_y(A)`` | 1.20 ± 82.2 mm, 1.92 Hz | 1.10 ± 84.6 mm, 1.91 Hz | 1.23 ± 80.6 mm, 2.0 Hz |
# | ``u_x(A)`` | −15.3 ± 13.5 mm, 3.84 Hz | −16.1 ± 14.1 mm | −14.58 ± 12.44 mm, 3.8 Hz |
# | drag | 213.0 ± 76.1 N/m, 3.84 Hz | 213.9 ± 80.4 N/m | 208.83 ± 73.75 N/m, 3.8 Hz |
# | lift | 1.5 ± 243.6 N/m, 1.92 Hz | 2.0 ± 248.5 N/m | 0.88 ± 234.2 N/m, 2.0 Hz |
#
# The flag swings 2 % wider than in the benchmark, the forces are 2 to 4 % larger and the horizontal motion of the
# tip 5 % larger on average (8 % in amplitude): the level of this mesh (the reference values come from much finer
# ones). The horizontal motion and the drag repeat twice in every swing, so
# their frequency is exactly twice that of ``u_y``: 3.84 and 1.92 Hz here. The benchmark lists 3.8 and 2.0 Hz, two
# rounded figures that cannot both be exact; ours agree with the first and are 4 % below the second. With the
# stabilisation the flag swings 5 % wider than in the benchmark and the drag amplitude is 9 % larger: on this mesh the
# Galerkin solution does not oscillate, and SUPG only adds its own error (the saved history is that of the run
# without it).
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv")), 1)]
last3 = filter(s -> s[1] >= saved[end][1] - 3, saved)
for (name, k, unit) in (("ux(A)", 2, " m"), ("uy(A)", 3, " m"), ("drag", 4, " N/m"), ("lift", 5, " N/m"))
  lo, hi = extrema(getindex.(last3, k))
  println(name, " = ", (hi + lo) / 2, " ± ", (hi - lo) / 2, unit)
end

# ## Try it yourself
# - The whole run: `t_end = 14.0` (about an hour). Its history is the saved file. With `when=Every(2)` it writes a
#   frame every 0.02 s, as for the animation above: 1 400 files, about 330 MB.
# - The stabilisation, `stabilised = true`, with `t_end = 14.0`: the second column of the table above, at the same
#   cost per step.
# - A plain Laplace equation for the mesh, `∫(a * (∇(u)' ⊙ ∇(ψ)'))dΩf` as the first integral of `r_mesh` and
#   `∫(a * (∇(du)' ⊙ ∇(ψ)'))dΩf` as that of `j_mesh`: nothing changes in the first second, but in the whole run an
#   element next to the flag turns inside out at ``t = 8.7`` s (`Jmin` < 0), before the swing is fully grown.
