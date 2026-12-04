# # Stretching a hyperelastic bar
#
# A rubber-like bar is pulled to 1.75 times its length. Its sides are free, so it gets thinner as it gets
# longer. We compute the force needed at every stage of the stretch and compare it with the exact curve.
#
#md # ![The bar, its supports and the pulled face](../assets/hyperelastic_stretch_problem.svg)
#nb # ![The bar, its supports and the pulled face](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/hyperelastic_stretch_problem.svg)
#
# You will use: a constitutive model (`NeoHookean3D`), boundary conditions that grow with the load
# (`BoundaryCondition`), the nonlinear driver (`StaticNonlinearModel`, `solve!`) and a `PostProcessor`.
#
# ## The problem
# The unknown is the displacement ``\boldsymbol u`` of the bar ``\Omega = (0,L)\times(0,W)\times(0,T)``, whose material
# stores the compressible neo-Hookean energy
# ```math
# \Psi(\boldsymbol F) = \frac{\mu}{2}\,(\boldsymbol F:\boldsymbol F - 3) - \mu \ln J + \frac{\lambda}{2}\,(J-1)^2 ,
# \qquad \boldsymbol F = \boldsymbol I + \nabla_0 \boldsymbol u , \quad J = \det \boldsymbol F ,
# ```
# and equilibrium is the weak form: find ``\boldsymbol u`` such that, for all ``\boldsymbol v``,
# ```math
# \int_\Omega \nabla_0 \boldsymbol v : \frac{\partial \Psi}{\partial \boldsymbol F} \,\mathrm dV = 0 ,
# \qquad \text{with the tangent} \quad \int_\Omega \nabla_0 \boldsymbol v : \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} : \nabla_0 \Delta\boldsymbol u \,\mathrm dV ,
# ```
# where ``\boldsymbol P = \partial\Psi/\partial\boldsymbol F`` is the first Piola–Kirchhoff stress. The face ``x = 0`` does
# not move along ``x``; ``y = 0`` and ``z = 0`` are symmetry planes; the face ``x = L`` is pulled, ``u_x = \Lambda\,\delta``,
# with the load factor ``\Lambda`` from 0 to 1. The equation is nonlinear: HyperFEM applies the load in increments
# and solves each one with Newton's method, whose matrix is the tangent (derivative along ``\Delta\boldsymbol u``).
#
# ## 1. Mesh
# A box of 20 × 4 × 10 trilinear hexahedra. `CartesianTags` names the faces of the box (the `⁺` variants include
# their edges and vertices), and we give them our own names. As in tutorial 1, HyperFEMKernels is loaded for the
# compiled assembly (`backend=:compiled` below).
using Gridap
using HyperFEM
using HyperFEMKernels

L, W, T = 1.0, 0.2, 0.5
model = CartesianDiscreteModel((0, L, 0, W, 0, T), (20, 4, 10))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "x0", CartesianTags.face0YZ⁺)
add_tag_from_tags!(labels, "x1", CartesianTags.face1YZ⁺)
add_tag_from_tags!(labels, "y0", CartesianTags.faceX0Z)
add_tag_from_tags!(labels, "z0", CartesianTags.faceXY0)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)                                  # quadrature of degree 2

# ## 2. Material model
# A model is a small struct with the material parameters, here the two Lamé-type constants ``\lambda`` (bulk
# penalty) and ``\mu`` (shear modulus), in kPa. `Kinematics(Mechano, Solid)` says that the unknown is a
# displacement and ``\boldsymbol F = \boldsymbol I + \nabla_0\boldsymbol u``. Calling the model gives ``\Psi`` and its
# two derivatives as functions of ``\boldsymbol F``; the kinematics gives ``\boldsymbol F`` as a function of ``\nabla_0\boldsymbol u``.
λ, μ = 100.0, 1.0
material = NeoHookean3D(λ=λ, μ=μ)
kinematics = Kinematics(Mechano, Solid)
Ψ, ∂Ψ∂F, ∂Ψ∂FF = material()
F, _, _ = get_Kinematics(kinematics)

# ## 3. Boundary conditions and finite element spaces
# A `BoundaryCondition` is a face tag, a value and, optionally, how the value evolves with the load factor
# (`ramp()` is ``\Lambda \mapsto \Lambda``; without it the value is constant). `mask` selects the constrained
# components. The spaces are built from the conditions.
δ = 0.75 * L
bcs = BoundaryConditions(
  BoundaryCondition("x0", [0.0, 0.0, 0.0]; mask=(true, false, false)),
  BoundaryCondition("x1", [δ, 0.0, 0.0], EvolutionFunctions.ramp(); mask=(true, false, false)),
  BoundaryCondition("y0", [0.0, 0.0, 0.0]; mask=(false, true, false)),
  BoundaryCondition("z0", [0.0, 0.0, 0.0]; mask=(false, false, true)))

reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)
V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)                       # Dirichlet values at Λ = 0

# ## 4. Solve
# The weak form and its tangent, one integral each. `∇(u)'` is ``\nabla_0\boldsymbol u`` (Gridap's gradient is its
# transpose); `∘` evaluates a function at every quadrature point (`F ∘ ∇(u)'` is ``\boldsymbol F``); `⊙` is the double
# contraction ``:``, and `⋅²` contracts a fourth-order tensor with a second-order one. The driver takes the forms as
# functions of the load factor (here they do not depend on it).
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)')))dΩ
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩ
problem = StaticNonlinearModel(res, jac, U, V, bcs; backend=:compiled)

# The function given to the `PostProcessor` runs after every converged increment. Here it writes the displacement
# for ParaView (folder `results/`, created where you run the script) and returns the stretch
# ``\lambda_1 = 1 + \Lambda\delta/L`` and the force on the pulled face,
# ``\int_\Gamma (\boldsymbol P \boldsymbol N)_x \,\mathrm dA``; `get_time(post)` is the load factor ``\Lambda``.
Γ = BoundaryTriangulation(model, tags="x1")
dΓ = Measure(Γ, 2)
N = get_normal_vector(Γ)

post = PostProcessor(problem; filepath="results/hyperelastic_stretch", name="bar") do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh)
  P = ∂Ψ∂F ∘ (F ∘ ∇(uh)')
  (; stretch=1 + get_time(post) * δ / L, force=sum(∫(P ⋅ N)dΓ)[1])
end

# Ten equal load increments. `ProjectDirichlet=true` starts each increment from a linear prediction of the effect
# of the new boundary values; without it Newton starts with only the boundary nodes moved and needs tiny increments.
solve!(problem; stepping=LoadStepping(nsteps=10), ProjectDirichlet=true, post)

# ## 5. Results
# Open `results/hyperelastic_stretch/bar.pvd` in ParaView to see the bar deform. The force grows ever more slowly
# with the stretch, because the bar gets thinner:
#
#md # ![Force against stretch: computed and exact](../assets/hyperelastic_stretch_result.png)
#nb # ![Force against stretch: computed and exact](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/hyperelastic_stretch_result.png)
#
# The deformation is uniform, ``\boldsymbol F = \mathrm{diag}(\lambda_1, \lambda_t, \lambda_t)``, and the free sides
# (``P_{22} = 0``) give the exact nominal stress ``P_{11} = \mu\,(\lambda_1 - J/\lambda_1^2)``, with ``J`` the
# positive root of ``\lambda J^2 - (\lambda - \mu/\lambda_1)\,J - \mu = 0``.
history = get_history(post)
J(λ₁) = ((λ - μ / λ₁) + sqrt((λ - μ / λ₁)^2 + 4λ * μ)) / (2λ)
force_exact = [μ * (λ₁ - J(λ₁) / λ₁^2) * W * T for λ₁ in history.stretch]
for (λ₁, f, fe) in zip(history.stretch, history.force, force_exact)
  println("stretch = ", round(λ₁, digits=3), "   force = ", round(f, sigdigits=6),
          "   exact = ", round(fe, sigdigits=6))
end
@assert maximum(abs.(history.force .- force_exact) ./ force_exact) < 1e-6

# ## Try it yourself
# - Replace `NeoHookean3D` by `MooneyRivlin3D(λ=100.0, μ1=0.5, μ2=0.5)`. The exact curve above is that of the
#   neo-Hookean bar, so remove the `@assert` and compare the two force curves.
# - Clamp both ends (remove the two `mask`s on `x0` and `x1`, and the `@assert`): the deformation is no longer
#   uniform and the force is about ten times larger.
# - Remove `ProjectDirichlet=true` and watch the solver halve the increments again and again.
#md # - Validation example [E02](E02_Hyperelastic_stretch.md): the same problem with error measures and options of
#md #   the load stepping.
#nb # - Validation example [E02](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E02_Hyperelastic_stretch/): the same problem with error measures and
#nb #   options of the load stepping.
