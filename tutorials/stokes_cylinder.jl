# # Stokes flow around a cylinder
#
# A viscous liquid flows through a channel past a cylinder. We neglect its inertia: this *creeping* (Stokes) flow,
# where velocity and pressure balance viscous forces alone, is the limit Re → 0 of the benchmark flow that tutorial 11
# computes with inertia. We compute velocity, pressure and the drag on the cylinder.
#
#md # ![The channel, the cylinder and the boundary conditions](../assets/stokes_cylinder_problem.svg)
#nb # ![The channel, the cylinder and the boundary conditions](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/stokes_cylinder_problem.svg)
#
# You will use: a mixed velocity–pressure problem (Taylor–Hood elements), a field without boundary conditions
# (`NothingBC`), an inflow profile given as a function, and the forces of a fluid on a body.
#
# ## The problem
# Find the velocity ``\boldsymbol u`` and the pressure ``p`` such that
# ``-\mu\Delta\boldsymbol u + \nabla p = \boldsymbol 0`` and ``\nabla\cdot\boldsymbol u = 0`` in the channel ``\Omega``.
# The pressure has no equation of its own: it is the force that keeps the flow incompressible. The weak form: for
# all ``(\boldsymbol v, q)`` with ``\boldsymbol v = \boldsymbol 0`` where the velocity is prescribed,
# ```math
# a((\boldsymbol u, p), (\boldsymbol v, q)) = \int_\Omega \mu\,\nabla\boldsymbol u : \nabla\boldsymbol v \,\mathrm d\Omega
# - \int_\Omega p\,\nabla\cdot\boldsymbol v \,\mathrm d\Omega - \int_\Omega q\,\nabla\cdot\boldsymbol u \,\mathrm d\Omega = 0 .
# ```
# The inlet ``x = 0`` gets the parabolic profile ``\boldsymbol u = (4U_m y(H-y)/H^2, 0)``, the walls and the cylinder
# ``\boldsymbol u = \boldsymbol 0``. On the outlet nothing is imposed: the natural condition of this form,
# ``\mu\,\partial_{\boldsymbol n}\boldsymbol u - p\boldsymbol n = \boldsymbol 0`` ("do nothing"), fixes the level of
# the pressure. Not every pair of spaces gives a stable pressure for this saddle-point problem; the Taylor–Hood pair,
# quadratic velocities and linear pressures, does. The problem is linear: one matrix, one solve (tutorial 1).
#
# ## 1. Mesh
# The channel of the DFG benchmark (Schäfer & Turek 1996), 2.2 × 0.41 m with a cylinder of diameter 0.1 m at
# ``(0.2, 0.2)``: 7 402 triangles made with Gmsh, with tags `inlet`, `outlet`, `wall` and `cylinder` (tutorial 7).
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek2d.msh"))
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)

# ## 2. Weak form
# The data of the benchmark (SI units). The inflow profile is evaluated at every inlet node, so it reads
# only its argument and `const` globals.
const μ, Um, H, D = 1e-3, 0.3, 0.41, 0.1
u_in(x) = VectorValue(4Um * x[2] * (H - x[2]) / H^2, 0.0)
a((u, p), (v, q)) = ∫(μ * (∇(u) ⊙ ∇(v)))dΩ - ∫(p * (∇ ⋅ v))dΩ - ∫(q * (∇ ⋅ u))dΩ
l((v, q)) = ∫(VectorValue(0.0, 0.0) ⋅ v)dΩ

# ## 3. Boundary conditions and finite element spaces
# One set of conditions per field (tutorial 3); the pressure has none, `NothingBC()`.
bcu = BoundaryConditions(BoundaryCondition("inlet", u_in), BoundaryCondition("wall", [0.0, 0.0]),
                         BoundaryCondition("cylinder", [0.0, 0.0]))
bcs = MultiFieldBC([bcu, NothingBC()])
Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bcu, conformity=:H1)
Vp = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
V = MultiFieldFESpace([Vu, Vp])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu), TrialFESpace(Vp)])

# ## 4. Solve
problem = StaticLinearModel(l, a, U, V, bcs; backend=:compiled)
solve!(problem; Assembly=false)
uh, ph = get_state(problem)
mkpath("results/stokes_cylinder")
writevtk(Ω, "results/stokes_cylinder/flow", cellfields=["u" => uh, "p" => ph])

# ## 5. Results
# Open `results/stokes_cylinder/flow.vtu` in ParaView: the flow is symmetric front to back, with no wake. The liquid
# speeds up in the gaps beside the cylinder, and a short distance downstream the profile is the inlet parabola again.
#
#md # ![Velocity profiles across the channel](../assets/stokes_cylinder_result.svg)
#nb # ![Velocity profiles across the channel](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/stokes_cylinder_result.svg)
#
# The force of the fluid on the cylinder is
# ``\boldsymbol F = -\int_{\Gamma_c}\boldsymbol\sigma\boldsymbol n\,\mathrm ds``, with the stress
# ``\boldsymbol\sigma = \mu(\nabla\boldsymbol u + \nabla\boldsymbol u^T) - p\boldsymbol I`` and ``\boldsymbol n`` the
# normal out of the fluid; the benchmark reports the drag coefficient ``C_D = 2F_x/(\rho\bar U^2 D)`` with the mean
# inflow velocity ``\bar U = 2U_m/3`` and ``\rho = 1`` kg/m³.
Γc = BoundaryTriangulation(model, tags="cylinder")
nc = get_normal_vector(Γc)
Fc = -sum(∫((μ * (∇(uh) + ∇(uh)') - ph * I2D) ⋅ nc)Measure(Γc, 4))
println("C_D = ", 2Fc[1] / ((2Um / 3)^2 * D), "   Δp = ", ph(Point(0.15, 0.2)) - ph(Point(0.25, 0.2)), " Pa")

# Testing the continuity equation with ``q = 1`` gives
# ``\int_{\partial\Omega}\boldsymbol u\cdot\boldsymbol n\,\mathrm ds = 0``: the discrete flow loses no liquid. The inlet
# parabola is exact in the quadratic space, so the flow rate through the outlet is ``2U_m H/3``, up to round-off.
Γout = BoundaryTriangulation(model, tags="outlet")
Q = sum(∫(uh ⋅ get_normal_vector(Γout))Measure(Γout, 4))
println("outflow rate = ", Q, " m²/s   inflow rate = ", 2Um * H / 3, " m²/s")
@assert abs(Q / (2Um * H / 3) - 1) < 1e-8

# ## Try it yourself
# - Use linear velocities, `ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)`: the P1–P1 pair is unstable, and it
#   shows in the pressure (``\Delta p`` 13 % higher). No liquid is lost, but the linear interpolant of the inlet
#   parabola carries 1/21² less flow than ``2U_m H/3`` (21 inlet edges), so the `@assert` fails: remove it.
# - Double the inflow, `Um = 0.6`: without inertia everything is linear, and the drag force doubles (``C_D``,
#   divided by ``\bar U^2``, halves).
#md # - Validation example [E10](E10_Stokes.md): the exact
#md #   Poiseuille flow, and equal-order elements stabilised with PSPG.
#nb # - Validation example [E10](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E10_Stokes/): the exact
#nb #   Poiseuille flow, and equal-order elements stabilised with PSPG.
