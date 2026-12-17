# # Brittle fracture of a notched plate with a hole
#
# A plate with a notch and a hole is pulled apart by two pins. A crack starts at the notch, bends towards the hole and
# stops there; the load rises again until a second crack starts at the hole and runs towards the edge of the plate.
# The cracks are not drawn into the mesh: they appear by themselves, as a smooth field ``d`` that goes from 0 (intact
# material) to 1 (broken material). This is the phase-field model of brittle fracture, and the test is a classic
# benchmark for it (Ambati, Gerasimov and De Lorenzis, *Comput. Mech.* 55, 2015). The animation is the finer mesh at
# the end of this tutorial.
#
#md # ![The two cracks and the force on the pins as the plate is pulled](../assets/fracture_plate.gif)
#nb # ![The two cracks and the force on the pins as the plate is pulled](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fracture_plate.gif)
#
# You will use: a field that lives on part of the mesh, a quantity stored at the integration points and updated after
# every load step (`KernelState`, `update_state!`), and two problems solved in turn until they agree
# (`StaggeredModel`, as in tutorial 14).
#
# ## The problem
# **Geometry and loading.** A plate of 65 × 120 mm, 1 mm thick, with a notch of 10 × 0.5 mm on its left side and a
# hole of radius 10 mm. Two pins of radius 5 mm go through it: the lower one is fixed and the upper one is pulled up by
# ``\bar u``, up to 1.2 mm. The pins are meshed as discs much stiffer than the plate, and only the centre of each pin is
# held, so the pins can rotate. Plane stress.
#
# **Material.** Linear elastic, ``E = 5982`` MPa, ``\nu = 0.22``, with fracture toughness ``G_c = 2.28`` N/mm (the
# energy needed to open a crack of unit area).
#
# **The crack as a field.** The crack is a band, a few times ``l`` wide, where ``d`` goes up to 1. The stored energy of the
# plate is reduced where ``d > 0``, and opening the crack costs ``G_c`` per unit area:
# ```math
# E(\boldsymbol u, d) = \int_\Omega g(d)\,\Psi(\boldsymbol F)\,\mathrm dV
#   + G_c \int_\Omega \Big(\frac{d^2}{2l} + \frac{l}{2}\,|\nabla d|^2\Big)\mathrm dV ,
# \qquad g(d) = (1-d)^2 ,
# ```
# with ``\Psi`` the linear elastic energy (`LinearElasticity2D`) and ``\boldsymbol F = \boldsymbol I + \nabla\boldsymbol u``.
# The second integral is, for a sharp crack, its length times ``G_c``: the band spreads the crack over a width ``l``.
# The displacement and the crack are the minimum of ``E`` for every position of the pin.
#
# The whole elastic energy drives the crack, also where the material is compressed (there is no split of ``\Psi``
# into tension and compression); in this test the plate is mostly in tension.
#
# **A crack does not heal.** If the plate is unloaded, ``\Psi`` drops and the minimum would close the crack again. So
# in the crack equation ``\Psi`` is replaced by ``\mathcal H``, the largest energy that each point has seen so far.
#
# **Weak form.** The minimum of ``E`` with respect to ``\boldsymbol u`` and to ``d`` gives two equations. For all test
# functions ``\boldsymbol v`` and ``w``:
# ```math
# \begin{aligned}
# \text{displacement:} \quad & \int_\Omega g(d)\,\frac{\partial\Psi}{\partial\boldsymbol F} : \nabla\boldsymbol v\,\mathrm dV = 0 , \\
# \text{crack:} \quad & \int_\Omega G_c\,l\,\nabla d\cdot\nabla w + \frac{G_c}{l}\,d\,w - 2(1-d)\,\mathcal H\,w \,\mathrm dV = 0 .
# \end{aligned}
# ```
# The first is plain elasticity with a stiffness reduced by ``g(d)``. The second is a reaction–diffusion
# equation for ``d``, driven by the energy ``\mathcal H``. Each one is **linear** in its own unknown when the other is
# fixed.
#
# **Solution in turn.** In every load step: solve the displacement with ``d`` fixed, then ``d`` with the displacement
# fixed, and repeat until neither changes. Once they agree, ``\mathcal H`` is updated and the pin moves on. When a
# crack grows, it may take many such passes within one step: the crack runs at a fixed pin position.

# ## 1. Mesh
# A uniform mesh with elements of ``h = 1`` mm (17 551 triangles), written by `data/models/notched_plate.jl`. The plate
# and the pins are two parts of the mesh.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels
using Gridap.FESpaces: zero_free_values

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "notched_plate.msh"))
Ω = Triangulation(model)
Ωs, Ωp = Triangulation(model, tags="plate"), Triangulation(model, tags="pins")
dΩs, dΩp = Measure(Ωs, 2), Measure(Ωp, 2)

# ## 2. Material and crack
# The width of the crack band is ``l = 2`` mm, twice the element size, so that the band is resolved by the mesh. A small
# residual stiffness in ``g`` keeps the broken material from leaving the displacement undefined.
E, ν, Gc, l = 5982.0, 0.22, 2.28, 2.0                        # MPa, -, N/mm, mm
Ψ, ∂Ψ∂F, ∂Ψ∂FF = LinearElasticity2D(λ=E * ν / (1 - ν^2), μ=E / (2(1 + ν)))()   # plane stress
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
g(d) = (1 - d)^2 + 1e-6
stiff = 100.0                                               # the pins: 100 times stiffer than the plate

# ## 3. Spaces
# The displacement lives on the plate and the pins; the centre of the bottom pin is held, that of the top one is
# pulled up and held sideways. With two pins free to rotate there is no sideways force at the top pin anyway; holding
# it removes the rigid rotation of the whole plate about the bottom pin, which would leave the problem singular. The crack field lives on the plate only. `StaggeredModel` compares each
# field with its value in the previous pass, so each one has two functions (`⁺` this pass, `⁻` the previous one).
ū = 1.2                                                     # final displacement of the top pin (mm)
reffeu = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
reffed = ReferenceFE(lagrangian, Float64, 1)
bcu = BoundaryConditions(BoundaryCondition("pin_bottom", [0.0, 0.0]),
                         BoundaryCondition("pin_top", [0.0, ū], Λ -> Λ))
Vu = TestFESpace(Ω, reffeu, bcu, conformity=:H1)
Uu⁺, Uu⁻ = TrialFESpace(Vu, bcu), TrialFESpace(Vu, bcu)
u⁺, u⁻ = FEFunction(Uu⁺, zero_free_values(Uu⁺)), FEFunction(Uu⁻, zero_free_values(Uu⁻))
Vd = TestFESpace(Ωs, reffed, conformity=:H1)
Ud⁺, Ud⁻ = TrialFESpace(Vd), TrialFESpace(Vd)
d⁺, d⁻ = FEFunction(Ud⁺, zero_free_values(Ud⁺)), FEFunction(Ud⁻, zero_free_values(Ud⁻))

# ## 4. History
# ``\mathcal H``: one value per integration point (`KernelState`), starting at 0. Inside a load step the crack sees the
# larger of the stored value and the present energy.
H = KernelState(0.0, dΩs)
ℋ = Operation(max)(H, Ψ ∘ (F ∘ ∇(u⁺)'))

# ## 5. The two problems
# Residual and tangent of each equation of the weak form (the argument is the stage of the inner solve, not used).
# The pins add their own, stiffer, elasticity.
res_u(τ) = (u, v) -> ∫((g ∘ d⁺) * (∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩs + ∫(stiff * (∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩp
jac_u(τ) = (u, Δu, v) -> ∫((g ∘ d⁺) * (∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)')))dΩs +
                         ∫(stiff * (∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)')))dΩp
res_d(τ) = (d, w) -> ∫(Gc * l * (∇(d) ⋅ ∇(w)) + (Gc / l) * (d * w) - 2.0 * (ℋ * ((1 - d) * w)))dΩs
jac_d(τ) = (d, Δd, w) -> ∫(Gc * l * (∇(Δd) ⋅ ∇(w)) + (Gc / l) * (Δd * w) + 2.0 * (ℋ * (Δd * w)))dΩs

# Each problem is linear, so its Newton converges in one iteration. `StaggeredModel` solves them in this order.
newton() = NewtonRaphson(LUSolver(); maxiter=5, atol=1e-8, rtol=1e-8)
m_u = StaticNonlinearModel(res_u, jac_u, Uu⁺, Vu, bcu; nls=newton(), xh=u⁺, backend=:compiled)
m_d = StaticNonlinearModel(res_d, jac_d, Ud⁺, Vd, NothingBC(); nls=newton(), xh=d⁺, backend=:compiled)
problem = StaggeredModel((m_u, m_d), (u⁺, d⁺), (u⁻, d⁻))

# ## 6. Force on the pins
# The force is the work of the internal forces on a virtual displacement ``\boldsymbol w`` that is 1 (upwards) on the
# upper half of the plate and 0 on the lower half: only the reaction at the top pin does work on it.
w = interpolate_everywhere(x -> VectorValue(0.0, x[2] > 60.0 ? 1.0 : 0.0), TestFESpace(Ω, reffeu, conformity=:H1))
force(u, d) = sum(∫((g ∘ d) * (∇(w)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩs)     # ∇w = 0 in the pins

post = PostProcessor(problem; filepath="results/fracture_plate", name="plate") do post
  uh, dh = get_state(post)
  write_step(post, Ωs, "u" => uh, "d" => dh)
  (; u=ū * get_time(post), force=force(uh, dh))
end

# ## 7. Solve
# 60 load steps of 0.02 mm. In each one, passes until ``\boldsymbol u`` and ``d`` change less than ``10^{-3}`` (relative
# change; up to 500 passes); then `keep_history` stores in ``\mathcal H`` the larger of its value and the present energy.
keep_history(τ, Δτ, passes) = update_state!((h, ψ) -> (true, max(h, ψ)), H, Ψ ∘ (F ∘ ∇(u⁺)'))
inner = (stepping=LoadStepping(nsteps=1, maxbisec=0),)
stepping = StaggeredStepping(nsteps=60, max_substeps=500, coupling_tol=1e-3, maxbisec=0)
solve!(problem; stepping, kargsolve=(inner, inner), on_step=keep_history, post)

# ## 8. Results
# Open `results/fracture_plate/plate.pvd` in ParaView and colour by `d`. The force drops twice: while the first crack
# runs from the notch to the hole (over three load steps), and when the second one starts at the hole. At 1.2 mm the
# second crack is still about 10 mm from the edge and the plate carries some 20 N.
history = get_history(post)
i1 = argmax(history.force)
i2 = argmax(map((u, f) -> u > 0.5 ? f : 0.0, history.u, history.force))
println("first peak:  ", round(history.force[i1], digits=1), " N at u = ", round(history.u[i1], digits=2), " mm")
println("second peak: ", round(history.force[i2], digits=1), " N at u = ", round(history.u[i2], digits=2), " mm")

# The same plate with ``h = 0.5`` mm everywhere and ``l = 1`` mm (69 347 triangles, about eight minutes with 4 threads;
# its curve is in `data/reference/fracture_plate_fine.csv`), and published simulations of this test with
# ``l = 0.25`` mm (the COMSOL model *Brittle fracture of a holed plate*; Navidtehrani et al., *Materials* 14, 2021):
#
#md # ![Force on the pins against their displacement: this tutorial, the finer mesh and the reference peaks](../assets/fracture_plate_curve.svg)
#nb # ![Force on the pins against their displacement: this tutorial, the finer mesh and the reference peaks](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fracture_plate_curve.svg)
#
# | | this tutorial | finer mesh | reference |
# |:--|:--|:--|:--|
# | ``h``, ``l`` | 1 mm, 2 mm | 0.5 mm, 1 mm | ``l`` = 0.25 mm |
# | first peak | 470 N at 0.26 mm | 499 N at 0.26 mm | 600–630 N at ≈ 0.3 mm |
# | second peak | 59 N at 0.90 mm | 72 N at 1.04 mm | 134–150 N at 1.7 mm |
#
# The two cracks follow the same path in all of them. The peaks are lower than the reference and come earlier: in
# this model the strength of the plate depends on ``l``, and the peaks rise towards the reference as ``l`` (and with it
# ``h``) goes down. The reference band, 0.25 mm wide, would need elements of about 0.1 mm, over a million triangles.

# ## Try it yourself
# - The finer mesh: run `julia --project=. data/models/notched_plate.jl 0.5`, read `notched_plate_h0.5.msh` and set
#   `l = 1.0`.
# - One pass per load step, `max_substeps=1, coupling_tol=nothing`: the crack lags behind the load and the peaks move
#   with the size of the load step (`nsteps`).
