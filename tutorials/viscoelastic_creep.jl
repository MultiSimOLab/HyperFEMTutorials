# # Creep of a viscoelastic actuator
#
# The dielectric plate of tutorial 3 is now made of a viscoelastic elastomer. The voltage is raised in one second and
# then held: the plate bends at once, and then keeps bending, more and more slowly, as the polymer relaxes. We follow
# the deflection in time until it settles.
#
#md # ![The plate, its electrodes and the voltage in time](../assets/viscoelastic_creep_problem.svg)
#nb # ![The plate, its electrodes and the voltage in time](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/viscoelastic_creep_problem.svg)
#
# You will use: a viscoelastic model (`GeneralizedMaxwell`), its internal variables at the quadrature points
# (`KernelState`, updated by a `state_updater`) and a time loop without inertia (`TransientModel` with `QuasiStatic()`).
#
# ## The problem
# The energy of tutorial 3 gets a viscous branch: a neo-Hookean spring ``\mu_1`` in series with a dashpot, written
# with a viscous strain ``\boldsymbol C_v`` (an internal variable),
# ```math
# \Psi = \Psi_\infty(\boldsymbol F) + \frac{\mu_1}{2}\left(\boldsymbol C:\boldsymbol C_v^{-1} - 3J^{2/3}\right)
#   - \frac{\varepsilon}{2J}|\boldsymbol H\boldsymbol E_0|^2 , \qquad \boldsymbol C = \boldsymbol F^T\boldsymbol F ,
# ```
# with ``\Psi_\infty`` the neo-Hookean energy of tutorial 2. With a time step ``\Delta t`` and a relaxation time ``\tau``,
# ``\boldsymbol C_v^{-1}`` follows a backward-Euler update from the previous step ``n`` (``\boldsymbol F_n``,
# ``\boldsymbol C_{v,n}``), ``\boldsymbol C_v^{-1} \propto \boldsymbol C_{v,n}^{-1} + (\Delta t/\tau)\,\boldsymbol C^{-1}``, scaled to
# ``\det\boldsymbol C_v = 1``. So at every time step the problem is that of tutorial 3,
# ```math
# \begin{aligned}
# R &= \int_\Omega \nabla_0 \boldsymbol v : \Psi_{\boldsymbol F} \,\mathrm dV - \int_\Omega \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E} \,\mathrm dV , \\
# K &= \int_\Omega \nabla_0 \boldsymbol v : \Psi_{\boldsymbol F\boldsymbol F} : \nabla_0 \Delta\boldsymbol u \,\mathrm dV + \int_\Omega \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol E}\, \nabla_0 \Delta\varphi \,\mathrm dV \\
#   &\quad - \int_\Omega \nabla_0 \Delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol F} : \nabla_0 \boldsymbol v \,\mathrm dV - \int_\Omega \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol F} : \nabla_0 \Delta\boldsymbol u \,\mathrm dV ,
# \end{aligned}
# ```
# with every derivative of ``\Psi`` evaluated at ``(\boldsymbol F, \boldsymbol E_0;\ \boldsymbol F_n, \boldsymbol C_{v,n})``. Once a step has
# converged, ``\boldsymbol C_v`` is updated and stored for the next one. There is no inertia: time enters only through the
# dashpot and the voltage, ``\varphi = V_0\min(t/t_r, 1)`` on the top face. After a long time the dashpot has relaxed
# the branch, and the plate is that of tutorial 3, with ``\Psi_\infty`` alone.
#
# ## 1. Mesh
# The plate of tutorial 3.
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
# `GeneralizedMaxwell` adds viscous branches to an elastic model; the branch is twice as stiff as the equilibrium
# spring, with ``\tau = 1``. Its derivatives take three more arguments: ``\boldsymbol F_n`` and the internal variable.
# `KernelState` stores that variable at every quadrature point (``\boldsymbol C_v = \boldsymbol I`` at the start).
viscoelastic = GeneralizedMaxwell(NeoHookean3D(λ=10.0, μ=1.0), ViscousPolyconvex(μ=2.0, τ=1.0))
material = ElectroMechModel(mechano=viscoelastic, electro=IdealDielectric(ε=1.0))
Ψ, ∂Ψ∂F, ∂Ψ∂E, ∂Ψ∂FF, ∂Ψ∂EF, ∂Ψ∂EE = material()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
E = get_Kinematics(Kinematics(Electro, Solid))
A = KernelState(material, dΩ)

# ## 3. Boundary conditions and finite element spaces
# As in tutorial 3; the evolution function `ramp(t_r)` now receives the time.
V0, t_r = 0.1, 1.0
bcu = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0, 0.0]))
bcφ = BoundaryConditions(BoundaryCondition("middle", 0.0),
                         BoundaryCondition("top", V0, EvolutionFunctions.ramp(t_r)))
bcs = MultiFieldBC([bcu, bcφ])
Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), bcu, conformity=:H1)
Vφ = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), bcφ, conformity=:H1)
V = MultiFieldFESpace([Vu, Vφ])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vφ, bcφ, 0.0)])

# ## 4. Solve
# The forms receive the time context `ctx` of the step; `ctx[1].u⁻` is the displacement of the previous step. `X` holds
# the arguments of every derivative of ``\Psi``.
res(ctx) = ((u, φ), (v, δφ)) -> begin
  X = (F ∘ ∇(u)', E ∘ ∇(φ), F ∘ ∇(ctx[1].u⁻)', A...)
  ∫(∇(v)' ⊙ (∂Ψ∂F ∘ X))dΩ - ∫(∇(δφ) ⋅ (∂Ψ∂E ∘ X))dΩ
end
jac(ctx) = ((u, φ), (Δu, Δφ), (v, δφ)) -> begin
  X = (F ∘ ∇(u)', E ∘ ∇(φ), F ∘ ∇(ctx[1].u⁻)', A...)
  ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ X) ⋅² ∇(Δu)'))dΩ + ∫(∇(δφ) ⋅ ((∂Ψ∂EE ∘ X) ⋅ ∇(Δφ)))dΩ -
  ∫(∇(Δφ) ⋅ ((∂Ψ∂EF ∘ X) ⋅² ∇(v)'))dΩ - ∫(∇(δφ) ⋅ ((∂Ψ∂EF ∘ X) ⋅² ∇(Δu)'))dΩ
end

# The update of ``\boldsymbol C_v``, with the arguments of the energy, at the new state `xh` and the previous one `xh⁻`.
# The model calls it after every converged step; `physics` gives the material the time step.
update(xh, xh⁻) = update_state!(material, A, F ∘ ∇(xh[1])', E ∘ ∇(xh[2]), F ∘ ∇(xh⁻[1])')
problem = TransientModel(res, jac, U, V, bcs; scheme=QuasiStatic(), physics=material, state_updater=update,
                         backend=:compiled)

# After every step: the mean deflection of the free end. Twenty seconds in steps of half a second.
Γ = BoundaryTriangulation(model, tags="tip")
dΓ = Measure(Γ, 2)
post = PostProcessor(problem; filepath="results/viscoelastic_creep", name="plate") do post
  uh, φh = get_state(post)
  write_step(post, Ω, "u" => uh, "φ" => φh)
  (; deflection=sum(∫(uh ⋅ VectorValue(0.0, 1.0, 0.0))dΓ) / (8 * 0.8))
end
solve!(problem; stepping=TimeStepping(Δt=0.5, t_end=20.0), post)

# ## 5. Results
#md # ![Deflection of the free end in time](../assets/viscoelastic_creep_result.svg)
#nb # ![Deflection of the free end in time](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/viscoelastic_creep_result.svg)
#
# At the end of the ramp the plate has reached about half of its final deflection; then it creeps, with a time of
# about ``\tau(\mu_\infty + \mu_1)/\mu_\infty = 3`` s (the small-strain estimate). The final deflection is that of the
# elastic plate of tutorial 3, with ``\Psi_\infty`` alone and ``V_0 = 0.1``: −4.4581.
history = get_history(post)
for (t, d) in zip(history.time, history.deflection)
  println("t = ", t, "   deflection = ", round(d, sigdigits=5))
end
@assert abs(history.deflection[end] / -4.4581 - 1) < 0.005

# ## Try it yourself
# - Switch the voltage off after 5 s, `EvolutionFunctions.ramp(t_r)` → `t -> min(t / t_r, 1.0) * (t < 5.0)` (and remove
#   the `@assert`): the plate jumps half-way back at once, and then recovers slowly.
# - Make the dashpot ten times slower, `τ=10.0` (and remove the `@assert`): after 20 s the plate has reached only three
#   quarters of its final deflection.
#md # - Validation example [E16](E16_ViscoElectroMechanics.md): two viscous branches, growing time steps, the creep
#md #   times of the linear theory and the long-time limit computed in the same script.
#nb # - Validation example [E16](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E16_ViscoElectroMechanics/):
#nb #   two viscous branches, growing time steps, the creep times of the linear theory and the long-time limit computed in
#nb #   the same script.
