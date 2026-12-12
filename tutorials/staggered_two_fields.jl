# # Hard-magnetic beam bent by a field in vacuum
#
# The magnetic beam of tutorial 7, now in a box of vacuum (air) that carries the magnetic field and deforms with the
# beam. The field and the displacement are not solved together: at every load step we solve for one with the other
# held fixed, in turn (a *staggered* solution), as in the simulations of Perez-Garcia et al. (Adv. Mater. 2025). This
# is the most advanced tutorial of the series, and longer than the others.
#
#md # ![The beam in its box of vacuum, and the applied field](../assets/staggered_two_fields_problem.svg)
#nb # ![The beam in its box of vacuum, and the applied field](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/staggered_two_fields_problem.svg)
#
# You will use: `StaggeredModel` and `StaggeredStepping` (three `StaticNonlinearModel`s solved in turn), the state of
# another problem read between its previous and new values (`StageBlend`) or prescribed on a boundary (`Coupling`),
# and nodal values moved between meshes (`Transfer`).
#
# ## The problem
# The beam of tutorial 7, ``(0, 50)\times(-1, 1)`` mm (``x = 0`` is a plane of symmetry), clamped on its lower face for
# ``x < 2.5`` mm, inside a box of vacuum ``\Omega_v`` of 350 × 450 mm. The unknowns are the magnetic scalar
# potential ``\varphi`` on the whole box, with the Lagrangian field ``\boldsymbol{\mathcal H}_0 = -\nabla_0\varphi``, and the
# displacement ``\boldsymbol u``, of the beam and, fictitiously, of the vacuum (``\boldsymbol F = \boldsymbol I + \nabla_0\boldsymbol u``,
# ``\boldsymbol H = \operatorname{cof}\boldsymbol F``, ``J = \det\boldsymbol F``). ``\varphi = \Lambda\varphi_b`` at the bottom of the box and
# ``\varphi = 0`` at the top apply an upward field ``\mathcal H_0 \approx \Lambda\varphi_b/0.45`` m; with the study's
# ``\varphi_b = 0.2 \cdot 5200 = 1040`` A it is 2.3 kA/m (``\mu_0\mathcal H_0 \approx 2.9`` mT) at ``\Lambda = 1``.
# The energies of the vacuum and of the beam are
# ```math
# \Psi_v = -\frac{\mu_0}{2J}\,|\boldsymbol H\boldsymbol{\mathcal H}_0|^2 , \qquad
# \Psi_s = \Psi_{\mathrm{mec}}(\boldsymbol F, \boldsymbol N) + \Psi_v + \frac{\mu_0}{J}\,(\boldsymbol H\boldsymbol{\mathcal H}_0)\cdot(\boldsymbol H\boldsymbol{\mathcal H}_r) ,
# ```
# with the matrix of tutorial 7 (``\Psi_{\mathrm{mec}}``) and the remanent field ``\boldsymbol{\mathcal H}_r = \alpha_r\boldsymbol N`` along
# ``\boldsymbol N = (1, 0)``. With this sign convention (the induction is ``\mu_0(\boldsymbol{\mathcal H}_0 - \boldsymbol{\mathcal H}_r)``
# in the undeformed beam) the remanent magnetisation points along ``-\boldsymbol N``: the upward field turns it clockwise,
# as a compass needle, and the free end moves down. Three problems are solved in turn at every step:
# 1. the magnetic potential, displacements fixed (Gauss's law):
#    ``-\int_{\Omega_s} \partial_{\boldsymbol{\mathcal H}_0}\Psi_s\cdot\nabla_0\delta\varphi - \int_{\Omega_v} \partial_{\boldsymbol{\mathcal H}_0}\Psi_v\cdot\nabla_0\delta\varphi = 0``;
# 2. the beam, field fixed, loaded on its boundary ``\Gamma`` by the magnetic (Maxwell) stress of the vacuum:
#    ``\int_{\Omega_s} \partial_{\boldsymbol F}\Psi_s : \nabla_0\delta\boldsymbol u + \int_\Gamma \boldsymbol t_M\cdot\delta\boldsymbol u = 0``, where the
#    traction ``\boldsymbol t_M`` reproduces at the nodes of ``\Gamma`` the nodal forces ``\int_{\Omega_v} \partial_{\boldsymbol F}\Psi_v : \nabla_0\delta\boldsymbol u``;
# 3. the motion of the vacuum, a soft fictitious solid ``\Psi_a(\boldsymbol F)`` that follows the beam on ``\Gamma``:
#    one linearised step per pass towards ``\int_{\Omega_v} \partial_{\boldsymbol F}\Psi_a : \nabla_0\delta\boldsymbol u = 0`` (not
#    solved to equilibrium), enough for its mesh to follow the beam without inverting its elements.
#
# Each tangent is the derivative of its residual in its own unknown (as in tutorials 2 and 3); ``\boldsymbol t_M`` is a load.
#
# ## 1. Mesh
# The Gmsh mesh of tutorial 7, now with its vacuum (`vacuumb`) and the interface (`Interface`). SI units. The vacuum
# includes a region kept for a magnet in other variants of the study; its edges do not move (`Fixed_Air`).
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels
using Gridap.FESpaces: assemble_vector!, zero_free_values

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "Short_magnet.msh"))
Ω = Triangulation(model, tags=["vacuumb", "Beam"])
Ωs, Ωv = Triangulation(model, tags="Beam"), Triangulation(model, tags="vacuumb")
dΩs, dΩv = Measure(Ωs, 2), Measure(Ωv, 2)
Γs = BoundaryTriangulation(Ωs, tags="Interface")
dΓs = Measure(Γs, 4)

# ## 2. Material models
# The beam: the matrix of tutorial 7 plus the hard-magnetic energy (``\mu_0\mathcal H_r = 10`` mT). The vacuum: free
# space for the field, and for its motion a soft Mooney–Rivlin solid whose tangent `HessianRegularization` keeps
# positive definite.
const μ0 = 4π * 1e-7
matrix = NonlinearMooneyRivlin2D(λ=(10.0 + 12480.64495232286) * 1e2, μ1=10.0e3, μ2=12480.64495232286, α1=1.0, α2=2.0) +
         TransverseIsotropy2D(μ=5195.545287237134, α1=0.2602717127043121, α2=2.0)
beam = MagnetoMechModel(magneto=HardMagnetic2D(μ0=μ0, αr=10e-3 / μ0, χe=0.0), mechano=matrix)
Ψs, ∂Ψs∂F, ∂Ψs∂ℋ, ∂Ψs∂FF, ∂Ψs∂ℋF, ∂Ψs∂ℋℋ = beam()
Ψv, ∂Ψv∂F, ∂Ψv∂ℋ, ∂Ψv∂FF, ∂Ψv∂ℋF, ∂Ψv∂ℋℋ = IdealMagnetic2D(μ0=μ0, χe=0.0)()
air = HessianRegularization(mechano=NonlinearMooneyRivlin2D_CV(λ=1.0, μ1=1.0, μ2=0.0, α1=6.0, α2=1.0, γ=6.0), δ=1e-6)
Ψa, ∂Ψa∂F, ∂Ψa∂FF = air()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
ℋ₀ = get_Kinematics(Kinematics(Magneto, Solid))

# ## 3. Boundary conditions, spaces and states
# A staggered solve keeps two states of every field: the current one (⁺) and its value at the previous pass (⁻).
# `StageBlend(us⁻, us⁺)` is the beam displacement between the two, at the stage ``\tau \in [0, 1]`` of an inner
# solve; it is an object because `Coupling` needs it to prescribe it on the `Interface` nodes of the vacuum. The other
# blends are only read in the forms, so plain closures do.
reffeφ, reffeu = ReferenceFE(lagrangian, Float64, 1), ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
bcφ = BoundaryConditions(BoundaryCondition("phibot", 0.2 * 5200, Λ -> Λ), BoundaryCondition("phitop", 0.0, Λ -> Λ))
bcs = BoundaryConditions(BoundaryCondition("Fixed_Solid", [0.0, 0.0]),
                         BoundaryCondition("Fixed_Solid_x", [0.0, 0.0]; mask=(true, false)))
Vφ = TestFESpace(Ω, reffeφ, bcφ, conformity=:H1)
Uφ⁺, Uφ⁻ = TrialFESpace(Vφ, bcφ), TrialFESpace(Vφ, bcφ)
φ⁺, φ⁻ = FEFunction(Uφ⁺, zero_free_values(Uφ⁺)), FEFunction(Uφ⁻, zero_free_values(Uφ⁻))
Vs = TestFESpace(Ωs, reffeu, bcs, conformity=:H1)
Us⁺, Us⁻ = TrialFESpace(Vs, bcs), TrialFESpace(Vs, bcs)
us⁺, us⁻ = FEFunction(Us⁺, zero_free_values(Us⁺)), FEFunction(Us⁻, zero_free_values(Us⁻))
us = StageBlend(us⁻, us⁺)
bcv = BoundaryConditions(BoundaryCondition("Fixed_Air", [0.0, 0.0]),
                         BoundaryCondition("Fixed_Air_x", [0.0, 0.0]; mask=(true, false)),
                         BoundaryCondition("Interface", Coupling(us)))
Vv = TestFESpace(Ωv, reffeu, bcv, conformity=:H1)
Uv⁺, Uv⁻ = TrialFESpace(Vv, bcv), TrialFESpace(Vv, bcv)
uv⁺, uv⁻ = FEFunction(Uv⁺, zero_free_values(Uv⁺)), FEFunction(Uv⁻, zero_free_values(Uv⁻))
uvh(τ) = uv⁻ + (uv⁺ - uv⁻) * τ
φh(τ) = φ⁻ + (φ⁺ - φ⁻) * τ
Nh = interpolate_everywhere(x -> VectorValue(1.0, 0.0), TestFESpace(Ωs, reffeu))

# The Maxwell traction: the nodal forces of the vacuum, assembled without boundary conditions, are moved to a space
# on ``\Gamma`` (`Transfer`) and turned into a traction with the mass matrix of ``\Gamma`` (`MΓ(x)` solves in place).
VM = TestFESpace(Ωv, reffeu)
fM = FEFunction(VM, zero_free_values(VM))
VΓ = TestFESpace(Γs, reffeu)
tM = interpolate_everywhere(fM, VΓ)
TM = Transfer(VM, VΓ)
MΓ = StaticLinearModel((u, v) -> ∫(u ⋅ v)dΓs, TrialFESpace(VΓ), VΓ, NothingBC(); backend=:compiled)

# ## 4. Solve
# The forms of each problem are functions of the stage ``\tau`` of its inner solve. A field solved earlier in the same
# pass is read between its previous and new states: ``\varphi`` in the beam (`φh(τ)`), the beam on the interface of the
# vacuum (`us`). A field solved later is read at its last value (there ⁻ and ⁺ coincide). If an inner solve is
# bisected, the change of the other fields is then applied in smaller increments too.
res_φ(τ) = (φ, δφ) -> -1.0 * ∫(∇(δφ) ⋅ (∂Ψs∂ℋ ∘ (F ∘ ∇(us(τ))', ℋ₀ ∘ ∇(φ), Nh)))dΩs -
                      ∫(∇(δφ) ⋅ (∂Ψv∂ℋ ∘ (F ∘ ∇(uvh(τ))', ℋ₀ ∘ ∇(φ))))dΩv
jac_φ(τ) = (φ, Δφ, δφ) -> ∫(∇(δφ) ⋅ ((∂Ψs∂ℋℋ ∘ (F ∘ ∇(us(τ))', ℋ₀ ∘ ∇(φ), Nh)) ⋅ ∇(Δφ)))dΩs +
                          ∫(∇(δφ) ⋅ ((∂Ψv∂ℋℋ ∘ (F ∘ ∇(uvh(τ))', ℋ₀ ∘ ∇(φ))) ⋅ ∇(Δφ)))dΩv
res_s(τ) = begin                                    # first update the Maxwell traction, then return the form
  assemble_vector!(v -> ∫(∇(v)' ⊙ (∂Ψv∂F ∘ (F ∘ ∇(uvh(τ))', ℋ₀ ∘ ∇(φh(τ)))))dΩv, get_free_dof_values(fM), VM)
  transfer!(get_free_dof_values(tM), TM, fM)
  MΓ(get_free_dof_values(tM))
  (u, v) -> ∫(∇(v)' ⊙ (∂Ψs∂F ∘ (F ∘ ∇(u)', ℋ₀ ∘ ∇(φh(τ)), Nh)))dΩs + ∫(v ⋅ tM)dΓs
end
jac_s(τ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψs∂FF ∘ (F ∘ ∇(u)', ℋ₀ ∘ ∇(φh(τ)), Nh)) ⋅² ∇(Δu)'))dΩs
res_v(τ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψa∂F ∘ (F ∘ ∇(u)')))dΩv
jac_v(τ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψa∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩv

# One `StaticNonlinearModel` per problem, each solving for its own state (`xh=`). The magnetic problem is linear and
# the vacuum only needs a valid mesh: both take the Dirichlet projection of the new boundary values as their solution
# (`ProjectDirichlet=true` below; `rtol=2` accepts it for the vacuum). The beam is solved to 1 %, as in the study.
m_φ = StaticNonlinearModel(res_φ, jac_φ, Uφ⁺, Vφ, bcφ; nls=NewtonRaphson(LUSolver(); atol=1e-9, rtol=1e-8), xh=φ⁺,
                           backend=:compiled)
m_s = StaticNonlinearModel(res_s, jac_s, Us⁺, Vs, bcs; nls=NewtonRaphson(LUSolver(); atol=1e-6, rtol=1e-2), xh=us⁺,
                           backend=:compiled)
m_v = StaticNonlinearModel(res_v, jac_v, Uv⁺, Vv, bcv; nls=NewtonRaphson(LUSolver(); maxiter=1, rtol=2), xh=uv⁺,
                           backend=:compiled)
problem = StaggeredModel((m_φ, m_s, m_v), (φ⁺, us⁺, uv⁺), (φ⁻, us⁻, uv⁻))

# After every step: the beam and the vacuum for ParaView, and the displacement of the tip (mean over the end face).
χ = CellField(x -> x[1] > 0.05 - 1e-6 ? 1.0 : 0.0, Γs)
post = PostProcessor(problem; filepath="results/staggered_two_fields", name="beam_and_vacuum") do post
  φp, usp, uvp = get_state(post)
  write_step(post, Ωs, "u" => usp; name="beam")
  write_step(post, Ωv, "u" => uvp, "φ" => φp; name="vacuum")
  u_tip = sum(∫(χ * usp)dΓs) / sum(∫(χ)dΓs)
  (; Λ=get_time(post), ux=u_tip[1], uy=u_tip[2])
end

# 20 load steps of two passes through the three problems each (the study's setting); every pass is one increment of
# each inner solve.
inner = (stepping=LoadStepping(nsteps=1, maxbisec=5),)
_, flag = solve!(problem; stepping=StaggeredStepping(nsteps=20, max_substeps=2, maxbisec=1), post,
       kargsolve=((inner..., ProjectDirichlet=true), inner, (inner..., ProjectDirichlet=true)))

# ## 5. Results
# Open `results/staggered_two_fields/beam_and_vacuum.pvd` in ParaView; `φ` on the vacuum shows the field.
#
#md # ![Tip displacement against the load factor](../assets/staggered_two_fields_result.svg)
#nb # ![Tip displacement against the load factor](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/staggered_two_fields_result.svg)
#
# `get_log` records the error of every field after the last pass of a step: the relative change of its values in
# that pass. From the second pass on it measures how far the three fields still are from agreeing with each other
# (with one pass per step it is just the increment of the step).
history, slog = get_history(post), get_log(problem)
println("coupling errors after the last step (φ, beam, vacuum): ", slog.errors[end])
println("tip displacement: (", round(1e3 * history.ux[end], digits=3), ", ",
        round(1e3 * history.uy[end], digits=3), ") mm")

# The check: every inner solve converged (`flag == 1`; a failed one does not stop the loop), and the tip deflection
# is that of the same case in validation example E09, −15.854 mm, to 0.1 %.
@assert flag == 1 && abs(history.uy[end] / -1.5853670013e-2 - 1) < 1e-3

# ## Try it yourself
# - One pass per step, `max_substeps=1`: the tip ends at −15.826 mm instead of −15.854 mm, 0.2 % less (the `@assert`
#   fails; the figure shows how close the two paths are).
# - Half the field, `0.1 * 5200` in `bcφ`: −8.70 mm, more than half of −15.85 mm, because the torque on the
#   magnetisation falls as the beam turns (remove the `@assert`).
# - Reverse the field, `-0.2 * 5200`: the beam bends up, to +15.20 mm (remove the `@assert`).
#md # - Validation example [E09](E09_hMRE_vacuum_staggered.md): the checks of the interface and of the meshes, the
#md #   field written to ParaView, and the record of the staggered solve.
#nb # - Validation example [E09](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E09_hMRE_vacuum_staggered/):
#nb #   the checks of the interface and of the meshes, the field written to ParaView, and the record of the staggered solve.
