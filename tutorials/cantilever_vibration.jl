# # Free vibration of a cantilever
#
# A slender cantilever, at rest and undeformed, is given a small velocity in the shape of its first bending mode and
# left to vibrate. We follow the tip in time and compare the period of the motion with that of beam theory.
#
#md # ![The cantilever and its initial velocity](../assets/cantilever_vibration_problem.svg)
#nb # ![The cantilever and its initial velocity](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/cantilever_vibration_problem.svg)
#
# You will use: the transient driver (`TransientModel`) with a mass form and an initial velocity, a time scheme
# (`Newmark`) and fixed time steps (`TimeStepping`).
#
# ## The problem
# Find the displacement ``\boldsymbol u(\boldsymbol X, t)`` of the beam ``\Omega = (0,L)\times(0,W)\times(0,H)`` such that
# ```math
# \int_\Omega \rho\,\ddot{\boldsymbol u}\cdot\boldsymbol v \,\mathrm dV
# + \int_\Omega \boldsymbol P(\boldsymbol F) : \nabla_0 \boldsymbol v \,\mathrm dV = 0
# \quad \text{for all } \boldsymbol v ,
# ```
# with the neo-Hookean material of tutorial 2, the end ``x = 0`` clamped, ``\boldsymbol u = \boldsymbol 0`` at
# ``t = 0`` and the initial velocity ``\dot u_z = V_0\,\phi_1(x)/\phi_1(L)``. Here ``\phi_1`` is the first bending
# mode of a beam, and beam theory (Euler–Bernoulli) gives its period
# ```math
# T_1 = \frac{2\pi}{\omega_1}, \qquad \omega_1 = (\beta_1 L)^2 \sqrt{\frac{E I}{\rho A L^4}} , \qquad
# \beta_1 L = 1.8751 , \quad I = \frac{W H^3}{12} , \quad A = W H .
# ```
# The trapezoidal rule (`Newmark()`) advances the motion in steps ``\Delta t``, with a Newton solve per step.
#
# ## 1. Mesh
# A beam ten times longer than thick, in non-dimensional units.
using Gridap
using HyperFEM
using HyperFEMKernels

const L, W, H = 10.0, 1.0, 1.0
model = CartesianDiscreteModel((0, L, 0, W, 0, H), (20, 2, 2))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "clamped", CartesianTags.face0YZ⁺)
add_tag_from_tags!(labels, "tip", CartesianTags.face1YZ)
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)                                  # quadrature of degree 4, for quadratic elements

# ## 2. Material model and beam theory
# The material (``\nu = 0.3``) and density, and the period and mode shape of beam theory. `φ₁` is evaluated at the
# nodes to build the initial velocity, so it reads only its argument and `const` globals.
const λ, μ, ρ = 1.5, 1.0, 1.0
material = NeoHookean3D(λ=λ, μ=μ)
kinematics = Kinematics(Mechano, Solid)

const E = μ * (3λ + 2μ) / (λ + μ)                   # Young's modulus
const β₁L = 1.8751040687119611
const ω₁ = β₁L^2 * sqrt(E * (W * H^3 / 12) / (ρ * W * H * L^4))
const T₁ = 2π / ω₁
const σ₁ = (cosh(β₁L) + cos(β₁L)) / (sinh(β₁L) + sin(β₁L))
φ₁(x) = (b = β₁L * x / L; cosh(b) - cos(b) - σ₁ * (sinh(b) - sin(b)))
const V0 = 1e-3 * L * ω₁                            # small: the tip moves by about L/1000
initial_velocity(X) = VectorValue(0.0, 0.0, V0 * φ₁(X[1]) / φ₁(L))

# ## 3. Boundary conditions and finite element spaces
# Quadratic elements: linear ones are far too stiff in bending. The initial velocity is interpolated in the
# trial space.
bcs = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0, 0.0]))
reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, 2)
V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)
vh = interpolate(initial_velocity, U)

# ## 4. Solve
# The static forms are those of tutorial 2, now functions of the time ``t``; the inertia comes from the
# bilinear `mass` form, which the model assembles once into the mass matrix.
res(t) = (u, v) -> residual(material, kinematics, u, v, dΩ)
jac(t) = (u, du, v) -> jacobian(material, kinematics, u, du, v, dΩ)
mass(a, v) = ∫(ρ * (a ⋅ v))dΩ
problem = TransientModel(res, jac, U, V, bcs; scheme=Newmark(), mass, vh, backend=:compiled)

# After every time step: the mean vertical displacement of the tip face. Two periods in steps of ``T_1/40``.
Γ = BoundaryTriangulation(model, tags="tip")
dΓ = Measure(Γ, 4)
ez = VectorValue(0.0, 0.0, 1.0)
post = PostProcessor(problem; filepath="results/cantilever_vibration", name="beam") do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh)
  (; tip=sum(∫(uh ⋅ ez)dΓ) / (W * H))
end
solve!(problem; stepping=TimeStepping(Δt=T₁ / 40, t_end=2T₁), post)

# ## 5. Results
# Open `results/cantilever_vibration/beam.pvd` in ParaView and play the animation.
#
#md # ![Tip displacement against time](../assets/cantilever_vibration_result.svg)
#nb # ![Tip displacement against time](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/cantilever_vibration_result.svg)
#
# The tip starts upwards and first comes back from below at the end of a period: we find that instant between two
# steps by linear interpolation.
history = get_history(post)
t, z = history.time, history.tip
k = findfirst(i -> z[i] < 0 <= z[i+1], 1:length(z)-1)
T = t[k] - z[k] * (t[k+1] - t[k]) / (z[k+1] - z[k])
println("period: computed ", T, ", beam theory ", T₁, "   (difference ", 100 * (T - T₁) / T₁, " %)")
@assert abs(T - T₁) < 0.01 * T₁

# The small difference has three causes: shear and the 3D clamp (which beam theory ignores), the mesh and the time
# step.
#
# ## Try it yourself
# - Take four times larger steps, `Δt=T₁ / 10` (and remove the `@assert`): the trapezoidal rule lengthens the
#   period, here by about 3 %.
# - Make the velocity 250 times larger, `const V0 = 0.25 * L * ω₁`: the tip now moves by a quarter of the length,
#   and also towards the clamp as the beam bends (about 0.36, see it in ParaView); the period changes little.
#md # - Validation example [E15](E15_Elastodynamics.md): energy conservation, several time schemes and adaptive
#md #   time steps.
#nb # - Validation example [E15](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E15_Elastodynamics/):
#nb #   energy conservation, several time schemes and adaptive time steps.
