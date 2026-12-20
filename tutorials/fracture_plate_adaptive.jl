# # Brittle fracture of a notched plate with an adaptive mesh
#
# The plate of the previous tutorial (a notch, a hole, two pins), now on a mesh that refines itself where the crack
# goes. The run starts on a coarse mesh (h = 2 mm) and splits the cells around the crack, twice, down to h = 0.5 mm:
# the curve of a uniform 0.5 mm mesh at a fraction of its cells and time.
#
#md # ![The crack field on the mesh of every load step](../assets/fracture_plate_adaptive.gif)
#nb # ![The crack field on the mesh of every load step](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fracture_plate_adaptive.gif)
#
# You will use: a mesh that can be refined (`MeshForest`), a model rebuilt on every new mesh (`AdaptiveModel`),
# a marking rule (`mark_cells`) and the constraints of the hanging nodes (`hanging_constraints`). The physics, the
# weak form and the staggered solution are those of the previous tutorial; only the mesh is new.

# ## 1. Mesh
# A coarse mesh of the plate (h = 2 mm) as the root of a tree of meshes. The tip of the notch is refined by hand before
# the run: the first crack starts there.
using Gridap, GridapGmsh, HyperFEM, HyperFEMKernels
using Gridap.FESpaces: zero_free_values

forest = MeshForest(GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "notched_plate_h2.0.msh")))
const maxlevel = 2                                          # 2 mm → 1 mm → 0.5 mm
centre(c) = sum(c) / length(c)
for _ in 1:maxlevel
  cs = map(centre, get_cell_coordinates(discrete_model(forest)))
  adapt_mesh!(forest; refine=findall(x -> hypot(x[1] - 10, x[2] - 65) < 8, cs))
end

# ## 2. Material and crack
# The material of the previous tutorial, with a band width l = 1 mm, twice the smallest cell.
const E, ν, Gc, l = 5982.0, 0.22, 2.28, 1.0
const Ψ, ∂Ψ∂F, ∂Ψ∂FF = LinearElasticity2D(λ=E * ν / (1 - ν^2), μ=E / (2(1 + ν)))()
const F = get_Kinematics(Kinematics(Mechano, Solid))[1]
g(d) = (1 - d)^2 + 1e-6
const stiff = 100.0
const ū = 1.2
bcu = BoundaryConditions(BoundaryCondition("pin_bottom", [0.0, 0.0]), BoundaryCondition("pin_top", [0.0, ū], Λ -> Λ))
newton() = NewtonRaphson(LUSolver(); maxiter=5, atol=1e-8, rtol=1e-8, verbose=0)

# ## 3. The problem on the current mesh
# Everything that depends on the mesh is built inside the function: spaces, states, history, forms and the two
# models. `AdaptiveModel` calls it again at every mesh change and carries over the displacement, the crack field and
# the history ℋ. The crack field lives on the whole mesh (pins included): only the plate drives it, so it stays zero
# in the pins. Each model gets the constraints of the hanging nodes of its space.
problem = AdaptiveModel(forest) do forest
  model = discrete_model(forest)
  Ω = Triangulation(model)
  Ωs, Ωp = Triangulation(model, tags="plate"), Triangulation(model, tags="pins")
  dΩ, dΩs, dΩp = Measure(Ω, 2), Measure(Ωs, 2), Measure(Ωp, 2)
  Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bcu, conformity=:H1)
  Uu⁺, Uu⁻ = TrialFESpace(Vu, bcu), TrialFESpace(Vu, bcu)
  u⁺, u⁻ = FEFunction(Uu⁺, zero_free_values(Uu⁺)), FEFunction(Uu⁻, zero_free_values(Uu⁻))
  Vd = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
  Ud⁺, Ud⁻ = TrialFESpace(Vd), TrialFESpace(Vd)
  d⁺, d⁻ = FEFunction(Ud⁺, zero_free_values(Ud⁺)), FEFunction(Ud⁻, zero_free_values(Ud⁻))
  H = KernelState(0.0, dΩs)                                 # ℋ: largest energy seen at each point
  ℋ = Operation(max)(H, Ψ ∘ (F ∘ ∇(u⁺)'))
  res_u(τ) = (u, v) -> ∫((g ∘ d⁺) * (∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩs + ∫(stiff * (∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩp
  jac_u(τ) = (u, Δu, v) -> ∫((g ∘ d⁺) * (∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)')))dΩs +
                           ∫(stiff * (∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)')))dΩp
  res_d(τ) = (d, w) -> ∫(Gc * l * (∇(d) ⋅ ∇(w)) + (Gc / l) * (d * w))dΩ - ∫(2.0 * (ℋ * ((1 - d) * w)))dΩs
  jac_d(τ) = (d, Δd, w) -> ∫(Gc * l * (∇(Δd) ⋅ ∇(w)) + (Gc / l) * (Δd * w))dΩ + ∫(2.0 * (ℋ * (Δd * w)))dΩs
  m_u = StaticNonlinearModel(res_u, jac_u, Uu⁺, Vu, bcu; nls=newton(), xh=u⁺, backend=:compiled,
                             constraints=hanging_constraints(forest, Vu))
  m_d = StaticNonlinearModel(res_d, jac_d, Ud⁺, Vd, NothingBC(); nls=newton(), xh=d⁺, backend=:compiled,
                             constraints=hanging_constraints(forest, Vd))
  keep_history(xh, xh⁻) = update_state!((h, ψ) -> (true, max(h, ψ)), H, Ψ ∘ (F ∘ ∇(xh[1])'))
  StaggeredModel((m_u, m_d), (u⁺, d⁺), (u⁻, d⁻); state_updater=keep_history, cell_states=H)
end

# ## 4. Where to refine
# A cell is refined when its mean crack field exceeds 0.2, and so is every cell within 2l of one: the ring keeps the
# fine cells ahead of the crack. After a mesh change the load step is solved again on the new mesh, and the rule is
# asked again, until it marks nothing.
function mark_cells(forest, m, τ)
  _, dh = get_state(m)
  Ω = get_triangulation(dh)
  dΩ = Measure(Ω, 2)
  d = get_array(∫(dh)dΩ) ./ get_array(∫(1.0)dΩ)            # mean crack field of each cell
  cs = map(centre, get_cell_coordinates(get_background_model(Ω)))
  damaged = cs[d .> 0.2]
  isempty(damaged) && return nothing
  near(x) = any(p -> hypot(x[1] - p[1], x[2] - p[2]) < 2l, damaged)
  level = cell_level(forest)
  refine = findall(i -> level[i] < maxlevel && near(cs[i]), eachindex(cs))
  isempty(refine) ? nothing : (; refine)
end

# ## 5. Force on the pins and output
# As in the previous tutorial; the virtual displacement w is built on the mesh of the step.
post = PostProcessor(problem; filepath="results/fracture_plate_adaptive", name="plate") do post
  uh, dh = get_state(post)
  Ω = get_triangulation(uh)
  model = get_background_model(Ω)
  w = interpolate_everywhere(x -> VectorValue(0.0, x[2] > 60.0 ? 1.0 : 0.0),
                             TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), conformity=:H1))
  dΩs = Measure(Triangulation(model, tags="plate"), 2)
  write_step(post, Ω, "u" => uh, "d" => dh)
  (; u=ū * get_time(post), force=sum(∫((g ∘ dh) * (∇(w)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(uh)'))))dΩs), cells=num_cells(Ω))
end

# ## 6. Solve
inner = (stepping=LoadStepping(nsteps=1, maxbisec=0),)
stepping = StaggeredStepping(nsteps=60, max_substeps=500, coupling_tol=1e-3, maxbisec=0)
solve!(problem; post, stepping, kargsolve=(inner, inner), adaptivity=MeshAdaptivity(mark_cells; maxchanges=20))

# ## 7. Results
# The two peaks of the force, and the number of cells at the start and at the end.
history = get_history(post)
i1 = argmax(history.force)
i2 = argmax(map((u, f) -> u > 0.5 ? f : 0.0, history.u, history.force))
println("first peak:  ", round(history.force[i1], digits=1), " N at u = ", round(history.u[i1], digits=2), " mm")
println("second peak: ", round(history.force[i2], digits=1), " N at u = ", round(history.u[i2], digits=2), " mm")
println("cells: ", history.cells[1], " → ", history.cells[end])
@assert abs(history.force[i1] / 499 - 1) < 0.02 && abs(history.force[i2] / 72 - 1) < 0.05   # the uniform 0.5 mm mesh

# The same peaks as a uniform mesh of 0.5 mm everywhere (`data/reference/fracture_plate_fine.csv`), at the same
# displacements, with about an eighth of its cells; on a Mac the run takes about 80 s with the compilation, the uniform
# mesh about eight minutes.
#
#md # ![Force on the pins against their displacement: uniform 0.5 mm mesh and adaptive mesh](../assets/fracture_plate_adaptive_curve.png)
#nb # ![Force on the pins against their displacement: uniform 0.5 mm mesh and adaptive mesh](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fracture_plate_adaptive_curve.png)
#
# | | adaptive mesh | uniform h = 0.5 mm |
# |:--|:--|:--|
# | first peak | 495 N at 0.26 mm | 499 N at 0.26 mm |
# | second peak | 73 N at 1.04 mm | 72 N at 1.04 mm |
# | cells | 6 432 → 8 712 | 69 347 |
# | mean force difference, 0.62–1.04 mm | 1.2 N | – |
#
# **Why the ring.** Refining only the cells where ``d`` is already large puts the boundary between fine and coarse cells inside
# the damaged zone: every refinement resolves the damage a little better, the plate softens at once and the force
# drops in a saw-tooth (up to 26 N below the uniform mesh between the two cracks). A ring of ``2l`` keeps the fine
# cells ahead of the crack (Freddi and Mingazzi, *Comput. Methods Appl. Mech. Eng.* 388, 2022); solving the step again
# after every mesh change is the predictor–corrector of Heister, Wheeler and Wick (*Comput. Methods Appl. Mech. Eng.*
# 290, 2015).

# ## Try it yourself
# - No ring (`near(x)` true only on the damaged cells): fewer cells, but the force drops in a saw-tooth.
# - A ring of ``4l``: a band twice as wide, with no gain in the curve.
# - `MeshAdaptivity(mark_cells; stabilize = :none)`: the step is kept on the old mesh instead of being solved again.
# - `maxlevel = 3` and `l = 0.5`: a narrower crack band, still with far fewer cells than a uniform mesh of 0.25 mm.
