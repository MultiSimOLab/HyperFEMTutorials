# # Bending a dielectric plate with a voltage
#
# A soft dielectric plate is clamped at one end and carries two flexible electrodes: one at mid-thickness and one
# on the top face. A voltage between them squeezes the upper layer across its thickness; the layer, nearly
# incompressible, gets longer, while the lower layer does not, so the plate bends. We compute how the deflection of
# the free end grows with the voltage.
#
#md # ![The plate, its electrodes and the clamped end](../assets/dielectric_plate_problem.svg)
#nb # ![The plate, its electrodes and the clamped end](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/dielectric_plate_problem.svg)
#
# You will use: two fields in one problem (`MultiFieldFESpace`, `MultiFieldBC`), an electro-mechanical model
# (`ElectroMechModel`) and the weak form of a coupled model (`residual`, `jacobian` with two kinematics).
#
# ## The problem
# The unknowns are the displacement ``\boldsymbol u`` and the electric potential ``\varphi``, with
# ``\boldsymbol F = \boldsymbol I + \nabla_0\boldsymbol u`` and the electric field ``\boldsymbol E_0 = -\nabla_0\varphi``.
# The energy is a neo-Hookean energy (tutorial 2) plus that of an ideal dielectric,
# ```math
# \Psi(\boldsymbol F, \boldsymbol E_0) = \Psi_{\text{nH}}(\boldsymbol F)
#   - \frac{\varepsilon}{2J}\,|\boldsymbol H \boldsymbol E_0|^2 , \qquad \boldsymbol H = J\boldsymbol F^{-T} ,
# ```
# and equilibrium and Gauss's law read: find ``(\boldsymbol u, \varphi)`` such that for all ``(\boldsymbol v, \delta\varphi)``
# ```math
# \int_\Omega \nabla_0 \boldsymbol v : \partial_{\boldsymbol F}\Psi \,\mathrm dV
#   - \int_\Omega \nabla_0 \delta\varphi \cdot \partial_{\boldsymbol E_0}\Psi \,\mathrm dV = 0 .
# ```
# The end ``z = 0`` is clamped, ``\varphi = 0`` on the mid-plane and ``\varphi = \Lambda V_0`` on the top face (``\Lambda``
# from 0 to 1; non-dimensional values). Both fields are solved together by Newton's method, in increments of ``\Lambda``.
#
# ## 1. Mesh
# A plate of 8 × 0.8 × 40 (width, thickness, length) with one element per layer across the thickness. The
# mid-plane ``y = 0.4`` is inside the mesh: `add_tag_from_vertex_filter!` tags the faces whose vertices satisfy a
# condition on their coordinates.
using Gridap
using HyperFEM
using HyperFEMKernels

model = CartesianDiscreteModel((0, 8, 0, 0.8, 0, 40), (7, 2, 19))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "clamped", CartesianTags.faceXY0⁺)
add_tag_from_tags!(labels, "top", CartesianTags.faceX1Z⁺)
add_tag_from_tags!(labels, "tip", CartesianTags.faceXY1)
add_tag_from_vertex_filter!(labels, "middle", model, x -> abs(x[2] - 0.4) < 1e-8)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)

# ## 2. Material model
# A coupled model is built from a mechanical and an electrical one. Each field has its kinematics: `Mechano` gives
# ``\boldsymbol F`` from ``\nabla_0\boldsymbol u``, `Electro` gives ``\boldsymbol E_0`` from ``\nabla_0\varphi``.
material = ElectroMechModel(mechano=NeoHookean3D(λ=10.0, μ=1.0), electro=IdealDielectric(ε=1.0))
kinematics = (Kinematics(Mechano, Solid), Kinematics(Electro, Solid))

# ## 3. Boundary conditions and finite element spaces
# One set of conditions per field, gathered by `MultiFieldBC`, and one space per field, stacked by
# `MultiFieldFESpace`: a function of `U` is the pair ``(\boldsymbol u, \varphi)``.
V0 = 0.3
bcu = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0, 0.0]))
bcφ = BoundaryConditions(BoundaryCondition("middle", 0.0),
                         BoundaryCondition("top", V0, EvolutionFunctions.ramp()))
bcs = MultiFieldBC([bcu, bcφ])

Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), bcu, conformity=:H1)
Vφ = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), bcφ, conformity=:H1)
V = MultiFieldFESpace([Vu, Vφ])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vφ, bcφ, 0.0)])

# ## 4. Solve
# With the pair of kinematics, `residual` and `jacobian` build the coupled weak form above and its tangent; the
# arguments are now pairs of functions.
res(Λ) = (x, y) -> residual(material, kinematics, x, y, dΩ)
jac(Λ) = (x, dx, y) -> jacobian(material, kinematics, x, dx, y, dΩ)
problem = StaticNonlinearModel(res, jac, U, V, bcs; backend=:compiled)

# After every increment: the voltage and the mean deflection ``u_y`` of the free end (whose area is 8 × 0.8).
# Twenty increments of the voltage.
Γ = BoundaryTriangulation(model, tags="tip")
dΓ = Measure(Γ, 2)
ey = VectorValue(0.0, 1.0, 0.0)
post = PostProcessor(problem; filepath="results/dielectric_plate", name="plate") do post
  uh, φh = get_state(post)
  write_step(post, Ω, "u" => uh, "φ" => φh)
  (; voltage=get_time(post) * V0, deflection=sum(∫(uh ⋅ ey)dΓ) / (8 * 0.8))
end
solve!(problem; stepping=LoadStepping(nsteps=20), ProjectDirichlet=true, post)

# ## 5. Results
# Open `results/dielectric_plate/plate.pvd` in ParaView to see the plate bend away from the active layer.
#
#md # ![Deflection of the free end against the voltage](../assets/dielectric_plate_result.svg)
#nb # ![Deflection of the free end against the voltage](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/dielectric_plate_result.svg)
#
# The electric stresses are quadratic in the field, so at small voltages the deflection grows as the square of the
# voltage: twice the voltage, four times the deflection. Between 0.1 and 0.25 the computed curve rises slightly
# above the parabola (the plate grows softer); beyond, it bends over and falls below it: the plate curls, and its
# end, which has dropped by most of the length, moves more towards the clamp than downwards.
history = get_history(post)
for (v, d) in zip(history.voltage, history.deflection)
  println("V = ", round(v, digits=3), "   deflection = ", round(d, sigdigits=5))
end
ratio = history.deflection[2] / history.deflection[1]
println("deflection(2ΔV) / deflection(ΔV) = ", ratio)
@assert abs(ratio - 4) < 0.05

# ## Try it yourself
# - Move the lower electrode to the bottom face (tag `"middle"` with `CartesianTags.faceX0Z⁺` in place of the vertex
#   filter, and remove the `@assert`): the whole plate is squeezed and gets longer, but it does not bend.
# - Raise the voltage, `V0 = 0.6` (and remove the `@assert`: the first increments are now larger): near
#   ``V = 0.35`` Newton stops converging, the increments are halved again and again, and `solve!` ends at the last
#   converged state.
#md # - Validation example [E04](E04_ElectroMechanics.md): the same plate with the weak form written term by term and
#md #   checked against `residual` and `jacobian`.
#nb # - Validation example [E04](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E04_ElectroMechanics/): the
#nb #   same plate with the weak form written term by term and checked against `residual` and `jacobian`.
