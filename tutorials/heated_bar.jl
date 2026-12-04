# # Heating a constrained bar
#
# A bar sits between two walls that keep its length; its sides are free. Both ends are suddenly heated by
# ``\Delta T`` and the heat diffuses inwards. The bar wants to expand, the walls do not let it, and it is compressed
# more and more. We follow the force on the walls in time until the whole bar is at the temperature of its ends.
#
#md # ![The bar between two walls, heated at both ends](../assets/heated_bar_problem.svg)
#nb # ![The bar between two walls, heated at both ends](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/heated_bar_problem.svg)
#
# You will use: a thermo-mechanical model (`ThermoMechModel`), whose derivatives are functions of
# ``(\boldsymbol F, \vartheta)``, and a transient problem whose time derivative is that of the temperature only (`BDF(2)`).
#
# ## The problem
# The unknowns are the displacement ``\boldsymbol u`` and the temperature increment ``\vartheta`` over the reference
# temperature ``\theta_r``. The free energy is the neo-Hookean one of tutorial 2, a thermal part, and a coupling
# term that makes a free body expand by the strain ``\alpha_{th}\vartheta``,
# ``\Psi(\boldsymbol F, \vartheta) = \Psi_{\mathrm{NH}}(\boldsymbol F) + \Psi_t(\vartheta) - 3\alpha\,(J^2-1)\,\vartheta``, with
# ``\alpha = K\alpha_{th}/2`` and the bulk modulus ``K = \lambda + 2\mu/3``. Mechanical equilibrium (without inertia) and heat
# conduction, with the heat capacity ``c_v`` and the conductivity ``\kappa``, read: for all ``(\boldsymbol v, \delta\vartheta)``,
# ```math
# \int_\Omega \nabla_0\boldsymbol v : \Psi_{\boldsymbol F} \,\mathrm dV
# + \int_\Omega c_v\,\dot\vartheta\,\delta\vartheta \,\mathrm dV + \int_\Omega \kappa\,\nabla_0\vartheta\cdot\nabla_0\delta\vartheta \,\mathrm dV = 0 ,
# ```
# with the tangent (``\Psi_{\boldsymbol F\vartheta}`` is the thermal stress per unit of temperature)
# ```math
# \int_\Omega \nabla_0\boldsymbol v : \Psi_{\boldsymbol F\boldsymbol F} : \nabla_0\Delta\boldsymbol u \,\mathrm dV
# + \int_\Omega \nabla_0\boldsymbol v : \Psi_{\boldsymbol F\vartheta}\,\Delta\vartheta \,\mathrm dV
# + \int_\Omega \kappa\,\nabla_0\Delta\vartheta\cdot\nabla_0\delta\vartheta \,\mathrm dV .
# ```
# As in E17, the heat produced by the deformation (thermo-elastic heating) is neglected and Fourier's law is written in
# the reference configuration, so the temperature does not depend on ``\boldsymbol u``. The ends ``x = 0`` and ``x = L`` keep ``u_x = 0`` and ``\vartheta = \Delta T`` from ``t = 0``; the sides are free and insulated.
#
# ## 1. Mesh
# A quarter of a bar of section 0.2 × 0.2 and length 1 (dimensionless units): the planes ``y = 0`` and ``z = 0`` are
# symmetry planes.
using Gridap
using HyperFEM
using HyperFEMKernels

const L, W, H = 1.0, 0.1, 0.1
model = CartesianDiscreteModel((0, L, 0, W, 0, H), (20, 1, 1))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "ends", [CartesianTags.face0YZ⁺; CartesianTags.face1YZ⁺])
add_tag_from_tags!(labels, "y0", CartesianTags.faceX0Z⁺)
add_tag_from_tags!(labels, "z0", CartesianTags.faceXY0⁺)
add_tag_from_tags!(labels, "x1", CartesianTags.face1YZ⁺)
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)

# ## 2. Material model
# `ThermalModel` holds ``c_v``, ``\theta_r``, ``\alpha`` and ``\kappa``; `ConstantEnergyLaw()` keeps the stiffness independent of
# the temperature. Calling the model gives seven functions of ``(\boldsymbol F, \vartheta)``; we use three.
const μ, λ, ΔT, αth = 1.0, 1.5, 10.0, 1e-4
const cv, κ = 1.0, 1.0
material = ThermoMechModel(ThermalModel(Cv=cv, θr=293.15, α=(λ + 2μ / 3) * αth / 2, κ=κ), NeoHookean3D(λ=λ, μ=μ),
                           ConstantEnergyLaw())
Ψ, ∂Ψ∂F, ∂Ψ∂θ, ∂Ψ∂FF, ∂Ψ∂θθ, ∂Ψ∂Fθ, η = material()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))

# ## 3. Boundary conditions and finite element spaces
# A node on several tags takes the condition of the first one: the ends come first, so the end nodes on the symmetry
# planes lose ``u_y = 0`` or ``u_z = 0`` (harmless here: the exact solution has them anyway). Quadratic displacements and
# linear temperatures, so that the thermal strain and the strain of the displacement are of the same degree.
bcu = BoundaryConditions(BoundaryCondition("ends", [0.0, 0.0, 0.0]; mask=(true, false, false)),
                         BoundaryCondition("y0", [0.0, 0.0, 0.0]; mask=(false, true, false)),
                         BoundaryCondition("z0", [0.0, 0.0, 0.0]; mask=(false, false, true)))
bcθ = BoundaryConditions(BoundaryCondition("ends", ΔT))
bcs = MultiFieldBC([bcu, bcθ])
Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2), bcu, conformity=:H1)
Vθ = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), bcθ, conformity=:H1)
V = MultiFieldFESpace([Vu, Vθ])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vθ, bcθ, 0.0)])

# ## 4. Solve
# The integrals of the weak form and its tangent. The heat capacity is the `mass` form of tutorial 4: it receives the
# time derivatives of both fields, and only that of ``\vartheta`` enters. `BDF(2)` is an implicit scheme of second
# order for first derivatives in time.
res(t) = ((u, θ), (v, δθ)) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)', θ)))dΩ + ∫(κ * (∇(θ) ⋅ ∇(δθ)))dΩ
jac(t) = ((u, θ), (Δu, Δθ), (v, δθ)) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)', θ)) ⋅² ∇(Δu)'))dΩ +
  ∫(∇(v)' ⊙ ((∂Ψ∂Fθ ∘ (F ∘ ∇(u)', θ)) * Δθ))dΩ + ∫(κ * (∇(Δθ) ⋅ ∇(δθ)))dΩ
mass((a, θ̇), (v, δθ)) = ∫(cv * (θ̇ * δθ))dΩ
problem = TransientModel(res, jac, U, V, bcs; scheme=BDF(2), mass, backend=:compiled)

# After every step: the mean axial stress on the end ``x = L``, ``\int_\Gamma (\boldsymbol P\boldsymbol N)_x\,\mathrm dA / (WH)``.
Γ = BoundaryTriangulation(model, tags="x1")
dΓ = Measure(Γ, 4)
N = get_normal_vector(Γ)
post = PostProcessor(problem; filepath="results/heated_bar", name="bar") do post
  uh, θh = get_state(post)
  write_step(post, Ω, "u" => uh, "θ" => θh)
  (; stress=sum(∫((∂Ψ∂F ∘ (F ∘ ∇(uh)', θh)) ⋅ N)dΓ)[1] / (W * H))
end
solve!(problem; stepping=TimeStepping(Δt=0.02, t_end=1.0), post)

# ## 5. Results
# Open `results/heated_bar/bar.pvd` in ParaView to see the heat move inwards.
#
#md # ![Axial stress against time](../assets/heated_bar_result.svg)
#nb # ![Axial stress against time](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/heated_bar_result.svg)
#
# The compression follows the mean temperature of the bar, as in a 1D rod. At the end the bar is at ``\Delta T``
# everywhere and, with free sides, its stress is that of a bar whose thermal strain is fully prevented,
# ``-E\alpha_{th}\Delta T``, up to 0.4 % (the finite strains of the model: half as much with half the ``\Delta T``).
history = get_history(post)
for (t, σ) in zip(history.time[5:5:end], history.stress[5:5:end])
  println("t = ", round(t, digits=2), "   mean axial stress = ", round(σ, sigdigits=5))
end
E = μ * (3λ + 2μ) / (λ + μ)
println("−E αth ΔT = ", round(-E * αth * ΔT, sigdigits=5))
@assert abs(history.stress[end] / (-E * αth * ΔT) - 1) < 0.01

# ## Try it yourself
# - Heat only the end ``x = L``: `BoundaryCondition("x1", ΔT)` in `bcθ`. The end ``x = 0`` is now insulated, the heat
#   has twice as far to go, and the bar needs about four times as long to settle: at ``t = 1`` the stress is still 7 %
#   short of its final value, and the `@assert` fails unless `t_end=4.0`.
# - Take steps five times larger, `Δt=0.1`: the stress lags behind the mean temperature at the start (16 % at
#   ``t = 0.1``), and reaches the same final value.
#md # - Validation example [E17](E17_ThermoMechanics.md): a free bar, the exact temperature (series solution), the
#md #   change of length, and time steps controlled by the error.
#nb # - Validation example [E17](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E17_ThermoMechanics/):
#nb #   a free bar, the exact temperature (series solution), the change of length, and time steps controlled by the error.
