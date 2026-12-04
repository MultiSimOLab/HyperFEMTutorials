# # A fibre-reinforced tube under pressure
#
# A thick-walled tube, clamped at both ends, is inflated by an internal pressure. Its wall is a soft matrix reinforced
# by fibres wound in two helices at ±45°, as in an artery. We compute how the radius grows with the pressure.
#
#md # ![The tube, its fibres and the pressure](../assets/fibre_reinforced_tube_problem.svg)
#nb # ![The tube, its fibres and the pressure](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fibre_reinforced_tube_problem.svg)
#
# You will use: an anisotropic model (`MooneyRivlin3D() + HGO_4Fibers()`) whose functions take the fibre directions,
# fibre directions as finite element fields, and a pressure that follows the deformed surface.
#
# ## The problem
# A Mooney–Rivlin matrix plus four families of Holzapfel–Gasser–Ogden fibres of directions ``\boldsymbol M_a`` (axial,
# circumferential and two helices; the first two almost without stiffness), with ``I_{4a} = |\boldsymbol F\boldsymbol M_a|^2``:
# ```math
# \Psi(\boldsymbol F, \boldsymbol M_1, \dots, \boldsymbol M_4) = \Psi_{\mathrm{MR}}(\boldsymbol F) + \sum_{a=1}^{4} \frac{c_{1a}}{4c_{2a}}\left(e^{c_{2a}(I_{4a}-1)^2} - 1\right) .
# ```
# The pressure ``\Lambda p`` acts on the deformed inner surface; by Nanson's formula it is an integral over the reference
# surface ``\Gamma_i`` (normal ``\boldsymbol N``) with the cofactor ``\boldsymbol H = J\boldsymbol F^{-T}``, whose derivative is ``\boldsymbol F\times\nabla_0\Delta\boldsymbol u`` (`×`):
# ```math
# \begin{aligned}
# R &= \int_\Omega \nabla_0\boldsymbol v : \frac{\partial\Psi}{\partial\boldsymbol F} \,\mathrm dV + \Lambda p \int_{\Gamma_i} (\boldsymbol H\boldsymbol N)\cdot\boldsymbol v \,\mathrm dA , \\
# K &= \int_\Omega \nabla_0\boldsymbol v : \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} : \nabla_0\Delta\boldsymbol u \,\mathrm dV + \Lambda p \int_{\Gamma_i} \big((\boldsymbol F\times\nabla_0\Delta\boldsymbol u)\,\boldsymbol N\big)\cdot\boldsymbol v \,\mathrm dA .
# \end{aligned}
# ```
# ``\Lambda`` goes from 0 to 1; the ends are clamped. Units: cm and Pa.
#
# ## 1. Mesh
# By symmetry, a quarter of the tube: the box ``(R_i,R_o)\times(0,\pi/2)\times(0,L)`` in ``(r,\theta,z)``, mapped by `map`
# to Cartesian coordinates. The tags of the box become the inner surface, the ends and the two symmetry planes.
using Gridap
using HyperFEM
using HyperFEMKernels

Ri, Ro, L = 1.0, 1.1, 4.4
polar(X) = Point(X[1] * cos(X[2]), X[1] * sin(X[2]), X[3])
model = CartesianDiscreteModel((Ri, Ro, 0, π / 2, 0, L), (1, 8, 20); map=polar)
T = CartesianTags
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "inner", T.face0YZ)
add_tag_from_tags!(labels, "ends", [T.faceXY0⁺; T.faceXY1⁺])
# A symmetry plane: its face and its edges along z (the edges at the ends belong to "ends", which are fully clamped).
add_tag_from_tags!(labels, "plane_y", [T.faceX0Z; T.edge00Z; T.edge10Z])          # θ = 0: the plane y = 0
add_tag_from_tags!(labels, "plane_x", [T.faceX1Z; T.edge01Z; T.edge11Z])          # θ = π/2: the plane x = 0
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)
Γi = BoundaryTriangulation(model, tags="inner")
dΓi = Measure(Γi, 4)
N = get_normal_vector(Γi)

# ## 2. Material model
# Adding an anisotropic model to an isotropic one gives a model whose functions take ``\boldsymbol F`` and then the
# fibre directions. The parameters are those of an artery (Pa); the kinematics also gives ``\boldsymbol H(\boldsymbol F)``.
material = MooneyRivlin3D(λ=7.44e6, μ1=37.2e3, μ2=37.2e3) +
           HGO_4Fibers(c1=[4.68e-3, 2.9e-2, 28.16e3, 28.16e3], c2=[2.97e-7, 1.68e-6, 3.48, 3.48])
Ψ, ∂Ψ∂F, ∂Ψ∂FF = material()
F, H, _ = get_Kinematics(Kinematics(Mechano, Solid))

# The fibre directions vary from point to point: we interpolate them in a finite element space and pass them to
# the model like any other field.
reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, 2)
eθ(x) = VectorValue(-x[2], x[1], 0.0) / sqrt(x[1]^2 + x[2]^2)
ez(x) = VectorValue(0.0, 0.0, 1.0)
Vf = FESpace(model, reffe)
M = (interpolate_everywhere(ez, Vf), interpolate_everywhere(eθ, Vf),
     interpolate_everywhere(x -> (ez(x) + eθ(x)) / √2, Vf), interpolate_everywhere(x -> (ez(x) - eθ(x)) / √2, Vf))

# ## 3. Boundary conditions and finite element spaces
# Clamped ends, and no normal displacement on the symmetry planes. Quadratic elements: linear ones are too stiff
# for a nearly incompressible wall.
bcs = BoundaryConditions(
  BoundaryCondition("ends", [0.0, 0.0, 0.0]),
  BoundaryCondition("plane_y", [0.0, 0.0, 0.0]; mask=(false, true, false)),
  BoundaryCondition("plane_x", [0.0, 0.0, 0.0]; mask=(true, false, false)))
V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# ``R`` and ``K`` integral by integral: the fibres `M...` follow ``\boldsymbol F`` in every call to the model.
p = 5e3
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)', M...)))dΩ +
                   Λ * p * ∫(((H ∘ (F ∘ ∇(u)')) ⋅ N) ⋅ v)dΓi
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)', M...)) ⋅² ∇(Δu)'))dΩ +
                       Λ * p * ∫((((F ∘ ∇(u)') × ∇(Δu)') ⋅ N) ⋅ v)dΓi
problem = StaticNonlinearModel(res, jac, U, V, bcs; backend=:compiled)

# After every increment: the pressure and the radial displacement of the inner surface at mid-length, at
# ``\theta = \pi/4``. Ten increments.
probe = polar(Point(Ri, π / 4, L / 2))
er = VectorValue(cos(π / 4), sin(π / 4), 0.0)
post = PostProcessor(problem; filepath="results/fibre_reinforced_tube", name="tube") do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh, "helix" => M[3])
  (; pressure=get_time(post) * p, ur=uh(probe) ⋅ er)
end
solve!(problem; stepping=LoadStepping(nsteps=10), post)

# ## 5. Results
# Open `results/fibre_reinforced_tube/tube.pvd` in ParaView to see the tube bulge between its ends.
#
#md # ![Pressure against radial displacement](../assets/fibre_reinforced_tube_result.svg)
#nb # ![Pressure against radial displacement](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fibre_reinforced_tube_result.svg)
#
# Each increment of pressure widens the tube a little more than the previous one: the wall gets thinner and its radius
# larger, so the same pressure stretches it more. Near the full pressure the helical fibres, stretched, take over and
# the curve starts to turn. The validation example E03 solves the same problem on a finer mesh (2 × 12 × 30 cells) and
# finds ``u_r = 0.2607`` cm at the full pressure: this coarse mesh is close enough.
history = get_history(post)
for (pk, ur) in zip(history.pressure, history.ur)
  println("p = ", round(pk, digits=1), " Pa   u_r = ", round(ur, sigdigits=6), " cm")
end
@assert abs(history.ur[end] / 0.2607 - 1) < 0.01

# ## Try it yourself
# - Remove the helices, `c1=[4.68e-3, 2.9e-2, 0.0, 0.0]` (and the `@assert`): the matrix alone widens 37 % more.
# - Double the pressure, `p = 10e3` (and remove the `@assert`): the fibres stiffen the tube, and the last increment
#   widens it half as much as the one that ends at 5 kPa.
# - Wind the helices at ±30° from the axis, `√3 / 2 * ez(x) ± eθ(x) / 2` in the last two fibres (and remove the
#   `@assert`): the tube widens 24 % more.
#md # - Validation example [E03](E03_Fibre_reinforced_cylinder.md): a check against Lamé's solution, symmetry checks
#md #   and a finer mesh.
#nb # - Validation example [E03](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E03_Fibre_reinforced_cylinder/):
#nb #   a check against Lamé's solution, symmetry checks and a finer mesh.
