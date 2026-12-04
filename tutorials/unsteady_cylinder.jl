# # Unsteady flow around a cylinder
#
# The channel of tutorial 10, now with inertia: the liquid starts from rest, the inflow is switched on at once, and
# the flow settles into a steady wake with two vortices behind the cylinder. We march the Navier–Stokes equations in
# time and compare the final drag with the published value of the benchmark.
#
#md # ![The channel and the wake behind the cylinder](../assets/unsteady_cylinder_problem.svg)
#nb # ![The channel and the wake behind the cylinder](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/unsteady_cylinder_problem.svg)
#
# You will use: the general form of `TransientModel`, whose forms receive the time context of the step (the BDF
# time derivative `∂t` and the previous states), and a problem assembled once per step (`tangent_update=:step`).
#
# ## The problem
# Find ``\boldsymbol u``, ``p`` with ``\rho(\partial_t\boldsymbol u + (\nabla\boldsymbol u)\boldsymbol u) = \nabla\cdot\boldsymbol\sigma``,
# ``\nabla\cdot\boldsymbol u = 0``, ``\boldsymbol\sigma = -p\boldsymbol I + 2\mu\boldsymbol\varepsilon(\boldsymbol u)``, and the boundary
# conditions of tutorial 10, except at the outlet: the natural condition of this symmetric form is
# ``\boldsymbol\sigma\boldsymbol n = \boldsymbol 0`` (instead of ``\mu\,\partial_{\boldsymbol n}\boldsymbol u - p\boldsymbol n = \boldsymbol 0``).
# `BDF(2)` writes ``\partial_t\boldsymbol u`` with the two previous states, and the convection is linearised with
# ``\boldsymbol w = 2\boldsymbol u^n - \boldsymbol u^{n-1}``: every step is one linear (Oseen) problem. Linear velocities and
# pressures are cheaper than Taylor–Hood but unstable; terms with the momentum residual
# ``\boldsymbol R = \rho\,\partial_t\boldsymbol u + \rho(\nabla\boldsymbol u)\boldsymbol w + \nabla p`` (its viscous term vanishes in
# linear elements) stabilise them (SUPG, PSPG, LSIC):
# ```math
# \begin{aligned}
# r = {} & \int_\Omega \rho\,\partial_t\boldsymbol u\cdot\boldsymbol v + 2\mu\,\boldsymbol\varepsilon(\boldsymbol u):\boldsymbol\varepsilon(\boldsymbol v)
#   + \rho\,(\nabla\boldsymbol u)\boldsymbol w\cdot\boldsymbol v - p\,\nabla\cdot\boldsymbol v - q\,\nabla\cdot\boldsymbol u \,\mathrm d\Omega \\
# & + \int_\Omega \tau_s\,(\nabla\boldsymbol v)\boldsymbol w\cdot\boldsymbol R - \tau_p\,\nabla q\cdot\boldsymbol R
#   + \tau_l\,(\nabla\cdot\boldsymbol v)(\nabla\cdot\boldsymbol u) \,\mathrm d\Omega = 0 ,
# \end{aligned}
# ```
# with ``\tau_s = ((2|\boldsymbol u^n|/h)^2 + 9(4\mu/\rho h^2)^2)^{-1/2}``, ``\tau_p = \tau_s/\rho``,
# ``\tau_l = \rho|\boldsymbol u^n|h/2`` (Tezduyar 1992) and ``h`` the size of each triangle. ``r`` is linear: its tangent is
# ``r`` with ``(\boldsymbol u, p, \partial_t\boldsymbol u)`` replaced by ``(\Delta\boldsymbol u, \Delta p, c_0\Delta\boldsymbol u)``,
# ``c_0 = 3/(2\Delta t)`` (``1/\Delta t`` in the first step). ``U_m = 0.3`` m/s gives ``Re = \rho\bar U D/\mu = 20`` (case 2D-1).
#
# ## 1. Mesh
# The mesh of tutorial 10, and the size ``h = \sqrt{2|K|}`` of each triangle as a field.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek2d.msh"))
Ω = Triangulation(model)
dΩ = Measure(Ω, 3)
h = CellField(sqrt.(2 .* collect(get_cell_measure(Ω))), Ω)

# ## 2. Weak form
# `ctx[1]` is the time context of the velocity: `∂t(cu, u)` is the BDF derivative of `u`, `δ∂t(cu, Δu)` its
# derivative along `Δu`, `cu.u⁻` and `cu.u⁻⁻` the two previous states (in the first step, backward Euler and
# ``\boldsymbol w = \boldsymbol u^n``). `r` is the integral above, used for both the residual and the tangent.
const ρ, μ, Um, H, D = 1.0, 1e-3, 0.3, 0.41, 0.1
τs(u, h) = ((2 * sqrt(u ⋅ u) / h)^2 + 9 * (4μ / (ρ * h^2))^2)^(-1 / 2)
τl(u, h) = ρ * sqrt(u ⋅ u) * h / 2
ε(∇u) = 0.5 * (∇u + ∇u')
function r(cu, u, p, ut, v, q)
  c1, c2 = cu.step == 1 ? (1.0, 0.0) : (2.0, 1.0)            # one expression for all steps: compiled once
  w = c1 * cu.u⁻ - c2 * cu.u⁻⁻
  ts, tl = τs ∘ (cu.u⁻, h), τl ∘ (cu.u⁻, h)
  R = ρ * ut + ρ * (∇(u)' ⋅ w) + ∇(p)
  ∫(ρ * (ut ⋅ v) + 2μ * ((ε ∘ ∇(u)) ⊙ (ε ∘ ∇(v))) + ρ * ((∇(u)' ⋅ w) ⋅ v) - p * (∇ ⋅ v) - q * (∇ ⋅ u))dΩ +
  ∫(ts * ((∇(v)' ⋅ w) ⋅ R) - (ts / ρ) * (∇(q) ⋅ R) + tl * ((∇ ⋅ v) * (∇ ⋅ u)))dΩ
end
res(ctx) = ((u, p), (v, q)) -> r(ctx[1], u, p, ∂t(ctx[1], u), v, q)
jac(ctx) = ((u, p), (Δu, Δp), (v, q)) -> r(ctx[1], Δu, Δp, δ∂t(ctx[1], Δu), v, q)

# ## 3. Boundary conditions and finite element spaces
# As in tutorial 10, with linear velocities. The fluid is at rest at ``t = 0`` (the trial space at time 0).
u_in(x) = VectorValue(4Um * x[2] * (H - x[2]) / H^2, 0.0)
bcu = BoundaryConditions(BoundaryCondition("inlet", u_in), BoundaryCondition("wall", [0.0, 0.0]),
                         BoundaryCondition("cylinder", [0.0, 0.0]))
bcs = MultiFieldBC([bcu, NothingBC()])
Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bcu, conformity=:H1)
Vp = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
V = MultiFieldFESpace([Vu, Vp])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vp)])

# ## 4. Solve
# `tangent_update=:step`: the problem of a step is linear, so its matrix is assembled once and solved once.
# After every step the post-processor stores the drag coefficient of tutorial 10, ``C_D = 2F_x/(\rho\bar U^2 D)``.
problem = TransientModel(res, jac, U, V, bcs; scheme=BDF(2), tangent_update=:step, backend=:compiled)
Γc = BoundaryTriangulation(model, tags="cylinder")
dΓc, nc = Measure(Γc, 3), get_normal_vector(Γc)
post = PostProcessor(problem; filepath="results/unsteady_cylinder", name="flow") do post
  uh, ph = get_state(post)
  write_step(post, Ω, "u" => uh, "p" => ph)
  (; cD=-2 * sum(∫((2μ * (ε ∘ ∇(uh)) - ph * I2D) ⋅ nc)dΓc)[1] / (ρ * (2Um / 3)^2 * D))
end
solve!(problem; stepping=TimeStepping(Δt=0.5, t_end=6.0), post)

# ## 5. Results
# Open `results/unsteady_cylinder/flow.pvd` in ParaView to see the wake grow behind the cylinder.
#
#md # ![Drag coefficient against time](../assets/unsteady_cylinder_result.svg)
#nb # ![Drag coefficient against time](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/unsteady_cylinder_result.svg)
#
# The drag is high in the first step, when the whole channel is set in motion at once; it swings below and above its
# final value and settles in about four seconds. The final value is compared with ``C_D = 5.5795``, the reference value
# of the benchmark (Schäfer & Turek 1996; Nabh 1998), within 3 %: linear elements on this mesh give 2 % less.
history = get_history(post)
for (t, cD) in zip(history.time[2:2:end], history.cD[2:2:end])
  println("t = ", round(t, digits=2), " s   C_D = ", round(cD, digits=4))
end
@assert abs(history.cD[end] / 5.5795 - 1) < 0.03

# ## Try it yourself
# - Smaller steps, `Δt=0.1`: no swing, the drag rises smoothly to the same value (5.479); the swing came from the
#   large first step.
# - Switch the stabilisation off, `ts, tl = 0.0 * (τs ∘ (cu.u⁻, h)), 0.0 * (τl ∘ (cu.u⁻, h))`: the unstable P1–P1
#   pair gives a drag 6 % high (5.90), and the `@assert` fails.
# - `scheme=BDF(1)`, backward Euler: another path in time to almost the same steady drag (5.479 instead of 5.481).
#md # - Validation example [E11](E11_NavierStokes_transient.md): the vortex shedding at ``Re = 100`` and its Strouhal
#md #   number, compared with the benchmark.
#nb # - Validation example [E11](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E11_NavierStokes_transient/):
#nb #   the vortex shedding at ``Re = 100`` and its Strouhal number, compared with the benchmark.
