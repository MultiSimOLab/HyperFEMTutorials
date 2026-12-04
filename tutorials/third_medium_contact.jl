# # Contact through a third medium
#
# A slender column in a box is pushed down by a piston. It buckles, bends until it touches the walls, and folds
# against them. No contact search is needed: the space around the column is meshed and filled with a *third medium*,
# so soft that it carries almost no force until it is squeezed flat. We follow the force on the piston. This is an
# advanced tutorial: it brings several new ideas at once, the tools that contact through a third medium needs.
#
#md # ![The column, the third medium and the piston](../assets/third_medium_contact_problem.svg)
#nb # ![The column, the third medium and the piston](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/third_medium_contact_problem.svg)
#
# You will use: a mesh with two subdomains and a material in each, integrals on the interior facets of a mesh
# (`SkeletonTriangulation`, `jump`), and a Newton line search that keeps every element from inverting (`InjectivityLS`).
#
# ## The problem
# The box ``(0.1, 0.9)\times(0.1, 1.9)`` (plane strain) holds the column ``\Omega_s``, ``0.45 \le x \le 0.55`` (thickness
# ``d = 0.1``), and the third medium ``\Omega_{tm}``. The column is a Mooney–Rivlin solid ``\Psi_s(\boldsymbol F)`` with
# ``\mu = 10^5`` (the isotropic part of tutorial 7); the third medium (Wriggers et al. 2013) stores
# ```math
# \Psi_{tm} = f_c\,\mu\left[\frac12\left(\frac{\boldsymbol F:\boldsymbol F}{J} - 2\right) + \frac14(\ln J)^4\right] ,
# \qquad f_c = 10^{-6} ,
# ```
# which resists distortion but hardly a change of size, until a triangle is squeezed flat (``J \to 0``) and the energy
# grows without bound: that is the contact. A penalty on the jump of the gradient across the interior facets
# ``\Gamma_{tm}`` removes the zig-zag modes of a squeezed soft medium (Bluhm et al. 2021). Equilibrium: ``\Pi`` stationary,
# ```math
# \Pi = \int_{\Omega_s} \Psi_s + \int_{\Omega_{tm}} \Psi_{tm}
#   + \int_{\Gamma_{tm}} \frac{\beta}{2h_F}\,[\![\nabla_0\boldsymbol u]\!] : [\![\nabla_0\boldsymbol u]\!] ,
# \qquad
# \int_{\Omega_s} \nabla_0\boldsymbol v : \partial_{\boldsymbol F}\Psi_s + \int_{\Omega_{tm}} \nabla_0\boldsymbol v : \partial_{\boldsymbol F}\Psi_{tm}
#   + \int_{\Gamma_{tm}} \frac{\beta}{h_F}\,[\![\nabla_0\boldsymbol u]\!] : [\![\nabla_0\boldsymbol v]\!] = 0 ,
# ```
# with ``h_F`` the facet length, ``\beta = 10^{-5}\mu``, and the tangent of tutorial 2 plus the same jump term. The
# column is clamped at the bottom and glued to the piston (moving down by ``\Lambda\bar u``); the third medium slides on
# the piston and on the walls.
#
# ## 1. Mesh
# A Gmsh mesh of linear triangles, two across the column; subdomains `domain` (the column) and `third`.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "Piston_1.msh"))
Ω = Triangulation(model, tags=["domain", "third"])
Ωs, Ωm = Triangulation(model, tags="domain"), Triangulation(model, tags="third")
dΩ, dΩs, dΩm = Measure(Ω, 2), Measure(Ωs, 2), Measure(Ωm, 2)

# ## 2. Material models
# One model per subdomain; `ARAP2D + LogBarrier` is ``\Psi_{tm}``. Linearised, the solid has the shear modulus ``2\mu``
# and the Lamé constant ``8\mu``, hence ``E' = E/(1-\nu^2) = 20\mu/3``. `HessianRegularization` makes the tangent
# positive definite while the shared `switch` is on (section 4), and changes neither energy nor stress.
const μ, fc = 1e5, 1e-6
switch = TangentSwitch()
solid = HessianRegularization(NonlinearMooneyRivlin2D(λ=6μ, μ1=μ, μ2=μ, α1=1.0, α2=1.0); δ=1e-6 * μ, switch)
medium = HessianRegularization(ARAP2D(μ=fc * μ) + LogBarrier(κ=fc * μ, p=2); δ=1e-12 * μ, switch)
(Ψs, ∂Ψs∂F, ∂Ψs∂FF), (Ψm, ∂Ψm∂F, ∂Ψm∂FF) = solid(), medium()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))

# ## 3. Boundary conditions and finite element spaces
# The tags of the mesh. One displacement field over the whole box, column and third medium together.
ū = 0.4
bcs = BoundaryConditions(BoundaryCondition("Fixed_XY", [0.0, 0.0]),
  BoundaryCondition("Fixed_Y", [0.0, 0.0]; mask=(false, true)),
  BoundaryCondition("Fixed_X", [0.0, 0.0]; mask=(true, false)),
  BoundaryCondition("Imposed_Y_free_X", [0.0, -ū], EvolutionFunctions.ramp(); mask=(false, true)),
  BoundaryCondition("Imposed_Y_fixed_X", [0.0, -ū], EvolutionFunctions.ramp()))
V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# The interior facets of the third medium form its skeleton; on it `jump(∇(u))` is the jump of the gradient between
# the two triangles of a facet, and ``h_F`` is the integral of 1 over each facet. The line search uses the energy.
Γ = SkeletonTriangulation(model, tags="third")
dΓ = Measure(Γ, 2)
cJ = 1e-5 * μ / CellField(get_array(∫(1)dΓ), Γ)
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψs∂F ∘ (F ∘ ∇(u)')))dΩs + ∫(∇(v)' ⊙ (∂Ψm∂F ∘ (F ∘ ∇(u)')))dΩm +
                   ∫(cJ * (jump(∇(u)) ⊙ jump(∇(v))))dΓ
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψs∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩs +
                       ∫(∇(v)' ⊙ ((∂Ψm∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩm + ∫(cJ * (jump(∇(Δu)) ⊙ jump(∇(v))))dΓ
energy(Λ) = u -> ∫(Ψs ∘ (F ∘ ∇(u)'))dΩs + ∫(Ψm ∘ (F ∘ ∇(u)'))dΩm + ∫(0.5 * cJ * (jump(∇(u)) ⊙ jump(∇(u))))dΓ

# Newton's step must not invert a triangle of the third medium (``J \le 0``, where ``\Psi_{tm}`` is not defined).
# `InjectivityLS` shortens it so that ``J \ge 10^{-6}`` at the points of `injectivity`, then halves it until the
# energy decreases enough (Armijo). When the tangent is indefinite its step may not lower the energy: `HybridTangent`
# then turns the `switch` on until the residual has dropped by `hybback`. Increments grow by 1.5 after easy ones.
# The other options (`β`, `αmin`, `atol_projected`, `neasy`, `ΔΛmax`) are those of E06; their docstrings
# (`?InjectivityLS`, `?HybridTangent`, `?LoadStepping` in the REPL) explain them.
const fcr = π^2 * (20μ / 3) * (0.1^3 / 12) / 0.9^2
ls = InjectivityLS(jmin=1e-6, armijo=true, β=1 - 1e-6, ρ=0.5, maxiter=20, αmin=1e-16)
tangent = HybridTangent(hybback=1e-2, atol_projected=1e-3 * fcr)
nls = NewtonRaphson(LUSolver(); maxiter=500, atol=1e-6, rtol=1e-10, linesearch=ls, tangent)
problem = StaticNonlinearModel(res, jac, U, V, bcs; nls, injectivity=dΩ, energy, tangent_switch=switch,
                               backend=:compiled)

# After every increment: the piston force, the residual tested with ``\boldsymbol\varphi = \boldsymbol e_y`` on the piston
# nodes and 0 elsewhere, over the Euler load ``f_{cr}`` of the clamped column (plane strain, ``E'`` of section 2).
Vr = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), conformity=:H1,
                 dirichlet_tags=["Imposed_Y_fixed_X", "Imposed_Y_free_X"], dirichlet_masks=[(false, true), (false, true)])
φ = FEFunction(TrialFESpace(Vr, [VectorValue(0.0, 1.0), VectorValue(0.0, 1.0)]), zeros(num_free_dofs(Vr)))
post = PostProcessor(problem; filepath="results/third_medium_contact", name="piston", when=Every(20)) do post
  is_write_step(post) && write_step(post, Ω, "u" => get_state(post))
  (; uy_d=get_time(post) * ū / 0.1, force=-sum(res(1.0)(get_state(post), φ)) / fcr)
end
stepping = LoadStepping(nsteps=400, maxbisec=5, grow=1.5, ΔΛmax=0.01, neasy=2)
solve!(problem; stepping, ProjectDirichlet=true, post)

# ## 5. Results
# Open `results/third_medium_contact/piston.pvd` in ParaView to see the column fold.
#
#md # ![Piston force against displacement](../assets/third_medium_contact_result.svg)
#nb # ![Piston force against displacement](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/third_medium_contact_result.svg)
#
# The column is compressed, buckles (a plateau), touches the walls at about ``2d``: the squeezed third medium pushes
# back and the force rises until the column snaps into a new shape. Two triangles across the column are too stiff in
# bending: plateau and peak are 60–70 % above the fine-mesh curve of Faltus, Amato and Horák (2026). The check: the peak
# within 3 % and ``0.1\,d`` of ``5.78\,f_{cr}`` at ``3.32\,d``, the value of validation example E06 for this mesh and these
# increments (a reproduction of E06, not of the paper).
history = get_history(post)
fmax, imax = findmax(history.force)
println("maximum force: f/f_cr = ", round(fmax, digits=3), " at u_y/d = ", round(history.uy_d[imax], digits=2))
@assert abs(fmax / 5.78 - 1) < 0.03 && abs(history.uy_d[imax] - 3.32) < 0.1

# ## Try it yourself
# - Remove the barrier, `ARAP2D(μ=fc * μ)` alone in `medium`: the curve hardly changes (peak ``5.80\,f_{cr}`` at
#   ``3.34\,d``): a triangle squeezed in one direction is distorted too, and then ``F:F/J`` grows without bound.
# - Remove the jump term, `cJ = 0.0 * ...`: on this coarse mesh the curve changes little (peak ``5.83\,f_{cr}`` at
#   ``3.40\,d``); on finer meshes the squeezed medium develops the zig-zag modes of Bluhm et al. (2021).
# - `ConsistentTangent()` instead of `HybridTangent(...)`: when Newton's step is not a descent direction the line
#   search fails and the increment is bisected, 38 times here (never with the hybrid tangent); the peak is the same.
#md # - Validation example [E06](E06_ThirdMedium_contact.md): the finer mesh, the curve of the paper, and the
#md #   equilibrium between the piston and the clamp.
#nb # - Validation example [E06](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E06_ThirdMedium_contact/):
#nb #   the finer mesh, the curve of the paper, and the equilibrium between the piston and the clamp.
