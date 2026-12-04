# # A magnetic soft beam in a field
#
# A soft beam filled with hard-magnetic particles is magnetised along its length and clamped at one end. A field
# across the beam pulls its magnetisation round, as a compass needle, and the beam bends towards the field. We compute
# the deflection as the field grows and compare it with the exact large-deflection solution.
#
#md # ![The magnetised beam and the applied field](../assets/magnetic_beam_problem.svg)
#nb # ![The magnetised beam and the applied field](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/magnetic_beam_problem.svg)
#
# You will use: an energy written by hand (the magnetic energy, a plain Julia function, as in tutorial 5) added in the
# weak form to the energy of a HyperFEM model.
#
# ## The problem
# The material has a remanent magnetisation ``\boldsymbol M`` per unit reference volume, carried by the deformation,
# and the applied field ``\boldsymbol B_a`` is uniform. The hard-magnetic model of Zhao et al.
# ([JMPS 2019](https://doi.org/10.1016/j.jmps.2018.10.008)) adds to the neo-Hookean energy of tutorial 2 the
# magnetic energy of the deformed magnetisation, and its derivative:
# ```math
# \Psi_{\mathrm{mag}}(\boldsymbol F) = -(\boldsymbol F\boldsymbol M)\cdot\boldsymbol B_a , \qquad
# \frac{\partial\Psi_{\mathrm{mag}}}{\partial\boldsymbol F} = -\boldsymbol B_a\otimes\boldsymbol M .
# ```
# The field grows with the load factor, ``\Lambda\boldsymbol B_a``. The weak form is that of tutorial 2 plus one integral,
# which does not depend on ``\boldsymbol u``, so the tangent is that of tutorial 2:
# ```math
# \int_\Omega \nabla_0\boldsymbol v : \frac{\partial\Psi}{\partial\boldsymbol F}\,\mathrm dV
# + \Lambda\int_\Omega \nabla_0\boldsymbol v : \frac{\partial\Psi_{\mathrm{mag}}}{\partial\boldsymbol F}\,\mathrm dV = 0 ,
# \qquad \int_\Omega \nabla_0 \boldsymbol v : \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} : \nabla_0 \Delta\boldsymbol u \,\mathrm dV .
# ```
# The magnetic stress is the same everywhere, so it only acts where the magnetisation leaves the beam: on the free end,
# as a force ``M B_a A`` along ``\boldsymbol B_a`` that keeps its direction (``A`` the area of the section). The bent beam is
# then the elastica of a cantilever under such a force, whose shape depends only on ``k = M B_a A L^2/(E I)``.
#
# ## 1. Mesh
# A beam of 20 × 2 × 1 mm (SI units) with quadratic elements, as in tutorial 4.
using Gridap
using HyperFEM
using HyperFEMKernels

const L, W, H = 0.02, 0.002, 0.001
model = CartesianDiscreteModel((0, L, 0, W, 0, H), (20, 1, 2))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "clamped", CartesianTags.face0YZ⁺)
add_tag_from_tags!(labels, "tip", CartesianTags.face1YZ)
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)

# ## 2. Material model
# A soft elastomer (Pa, Poisson's ratio 0.25) with a remanent flux density of 0.1 T along the beam: `Mr` is
# ``\boldsymbol M = (0.1\,\mathrm T/\mu_0)\,\boldsymbol e_x``. We choose the field `Ba`, along ``-z``, that gives ``k = 3``
# (about 2 mT). `∂Ψmag∂F` reads only its argument and `const` globals, as every function evaluated at the quadrature
# points should.
const λ, μ = 1.0e5, 1.0e5
const E = μ * (3λ + 2μ) / (λ + μ)                   # Young's modulus
const μ0 = 4π * 1e-7
const Br, k = 0.1, 3.0                              # T, load parameter
const Mr = VectorValue(Br / μ0, 0.0, 0.0)           # A/m
const Ba = VectorValue(0.0, 0.0, -k * E * H^2 / (12 * (Br / μ0) * L^2))   # T
material = NeoHookean3D(λ=λ, μ=μ)
Ψ, ∂Ψ∂F, ∂Ψ∂FF = material()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
∂Ψmag∂F(F) = -(Ba ⊗ Mr)

# ## 3. Boundary conditions and finite element spaces
bcs = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0, 0.0]))
reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, 2)
V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# The two integrals of the weak form and the tangent of tutorial 2; the magnetic one is multiplied by ``\Lambda``.
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)')))dΩ + Λ * ∫(∇(v)' ⊙ (∂Ψmag∂F ∘ (F ∘ ∇(u)')))dΩ
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩ
problem = StaticNonlinearModel(res, jac, U, V, bcs; backend=:compiled)

# After every increment: the mean displacement of the free end, along the beam and across it, in units of ``L``.
Γ = BoundaryTriangulation(model, tags="tip")
dΓ = Measure(Γ, 4)
post = PostProcessor(problem; filepath="results/magnetic_beam", name="beam") do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh)
  u_tip = sum(∫(uh)dΓ) / (W * H * L)
  (; k=get_time(post) * k, deflection=-u_tip[3], shortening=-u_tip[1])
end
solve!(problem; stepping=LoadStepping(nsteps=10), post)

# ## 5. Results
# Open `results/magnetic_beam/beam.pvd` in ParaView to see the beam bend towards the field.
#
#md # ![Deflection of the free end against the field](../assets/magnetic_beam_result.svg)
#nb # ![Deflection of the free end against the field](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/magnetic_beam_result.svg)
#
# The deflection grows ever more slowly: as the magnetisation turns towards the field, the torque that the field
# exerts on it decreases. At ``k = 3`` the elastica gives a deflection of ``0.6033\,L``.
history = get_history(post)
for (ki, d, s) in zip(history.k, history.deflection, history.shortening)
  println("k = ", round(ki, digits=2), "   deflection / L = ", round(d, digits=4), "   shortening / L = ", round(s, digits=4))
end
@assert abs(history.deflection[end] / 0.6033 - 1) < 0.01

# ## Try it yourself
# - Reverse the magnetisation, `Mr = VectorValue(-Br / μ0, 0.0, 0.0)` (and remove the `@assert`): the same field now
#   bends the beam upwards.
# - Make the field twice as strong, `const Br, k = 0.1, 6.0` (and remove the `@assert`): the deflection only grows to about
#   0.74 L, and the end turns by 74°.
# - Make the elastomer nearly incompressible, `λ = 1.0e6`: the clamp, which stops the section from contracting, makes
#   the beam 1.6 % stiffer than beam theory, and the `@assert` fails.
#md # - Validation example [E08](E08_MagnetoMechanical_beam.md): an ultra-soft beam with a magnetisation that rotates
#md #   with the material, on the mesh of a published study.
#nb # - Validation example [E08](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E08_MagnetoMechanical_beam/):
#nb #   an ultra-soft beam with a magnetisation that rotates with the material, on the mesh of a published study.
