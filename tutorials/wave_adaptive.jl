# # A travelling pulse on a mesh that follows it
#
# A pulse runs along a long strip. Fine cells are needed only where the pulse is; everywhere else the solution is flat
# and a coarse mesh is enough. Here the mesh follows the pulse: it is refined in front of it and coarsened behind it
# while the time steps go on.
#
#md # ![The mesh and the pulse every 0.2 time units: the whole strip and a zoom around the pulse](../assets/wave_adaptive.gif)
#nb # ![The mesh and the pulse every 0.2 time units: the whole strip and a zoom around the pulse](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/wave_adaptive.gif)
#
# You will use: a transient model rebuilt on every new mesh (`AdaptiveModel` returning a `TransientModel`), a marking
# rule that refines and coarsens (`mark_cells`), and a mesh change between time steps (`stabilize = :none`). The mesh
# tools are those of the tutorial on brittle fracture with an adaptive mesh; the time integration is that of the free
# vibration of a cantilever.
#
# ## The problem
# Find ``u(\boldsymbol x, t)`` on the strip ``\Omega = (0, 16)\times(0, 1)`` such that
# ```math
# \int_\Omega \ddot u\, v \,\mathrm dA + \int_\Omega c^2\, \nabla u\cdot\nabla v \,\mathrm dA = 0
# \quad \text{for all } v ,
# ```
# with no prescribed values on the boundary (zero normal derivative), a Gaussian pulse at ``t = 0`` and the velocity
# that sends it to the right:
# ```math
# u(\boldsymbol x, 0) = G(x - x_0), \qquad \dot u(\boldsymbol x, 0) = -c\, G'(x - x_0), \qquad
# G(s) = e^{-(s/w)^2} .
# ```
# The pulse keeps its shape and travels at speed ``c``: ``u = G(x - x_0 - c t)`` until it reaches the far end. A
# uniform mesh fine enough for the pulse would have 16 384 cells; the pulse covers less than a tenth of the strip.

# ## 1. Mesh
# A coarse mesh (64 × 4 squares of 0.25) as the root of a tree of meshes. Before the run the cells around the initial
# pulse are refined by the same rule that the run uses (section 3), once per level.
using Gridap, HyperFEM
using Printf

const c, w, x₀ = 1.0, 0.3, 1.5                             # speed, width and start of the pulse
G(s) = exp(-(s / w)^2)
dG(s) = -2s / w^2 * G(s)
exact(t) = x -> G(x[1] - x₀ - c * t)
const maxlevel = 3                                         # 0.25 → 0.125 → 0.0625 → 0.03125
const Δt, t_end = 0.01, 10.0
centre(cell) = sum(cell) / length(cell)
forest = MeshForest(CartesianDiscreteModel((0, 16, 0, 1), (64, 4)))

# ## 2. The problem on the current mesh
# Everything that depends on the mesh is built inside the function. On the first mesh the initial state is the pulse;
# on every new mesh `AdaptiveModel` carries over the state, the velocity, the acceleration and the time, and the
# `xh` and `vh` given here are not used.
function wave(forest)
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 2)
  V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), NothingBC(), conformity=:H1)
  U = TrialFESpace(V, NothingBC(), 0.0)
  res(t) = (u, v) -> ∫(c^2 * (∇(u) ⋅ ∇(v)))dΩ
  jac(t) = (u, du, v) -> ∫(c^2 * (∇(du) ⋅ ∇(v)))dΩ
  mass(a, v) = ∫(a * v)dΩ
  TransientModel(res, jac, U, V, NothingBC(); scheme=Newmark(), mass, tangent_update=:Δt,
                 nls=NewtonRaphson(LUSolver(); maxiter=5, atol=1e-10, rtol=1e-10, verbose=0),
                 xh=interpolate(exact(0.0), U), vh=interpolate(x -> -c * dG(x[1] - x₀), U),
                 initial_acceleration=:solve, constraints=hanging_constraints(forest, V))
end

# ## 3. Where to refine and where to coarsen
# A cell is *active* where the mean of ``|\nabla u|`` on it is larger than 0.05. The strip is divided in squares of
# 0.25 (one root cell): a cell is refined, up to `maxlevel`, if it lies in a square next to an active one, and
# coarsened if no active square is within two. The gap between the two distances keeps a ring of fine cells ahead of
# the pulse and stops cells from being refined and coarsened back and forth.
function marks(forest, uh)
  Ω = get_triangulation(uh)
  dΩ = Measure(Ω, 2)
  grad = sqrt.(get_array(∫(∇(uh) ⋅ ∇(uh))dΩ) ./ get_array(∫(1.0)dΩ))
  cs = map(centre, get_cell_coordinates(get_background_model(Ω)))
  square(x) = (floor(Int, 4x[1]), floor(Int, 4x[2]))
  active = Set(square(cs[i]) for i in eachindex(cs) if grad[i] > 0.05)
  near(x, k) = (s = square(x); any((s[1] + i, s[2] + j) in active for i in -k:k, j in -k:k))
  level = cell_level(forest)
  refine = findall(i -> level[i] < maxlevel && near(cs[i], 1), eachindex(cs))
  coarsen = findall(i -> level[i] > 0 && !near(cs[i], 2), eachindex(cs))
  isempty(refine) && isempty(coarsen) ? nothing : (; refine, coarsen)
end

for _ in 1:maxlevel                                        # the initial pulse on a refined mesh
  U = get_trial_space(wave(forest))
  adapt_mesh!(forest; refine=marks(forest, interpolate(exact(0.0), U)).refine)
end

# The pulse moves 0.05 in five steps, less than a fifth of a square: the rule is asked every five steps, at the time t
# of the step. After a mesh change the run asks again at the same time on the new mesh, until the rule marks nothing.
mark_cells(forest, m, t) = round(Int, t / Δt) % 5 == 0 ? marks(forest, get_state(m)) : nothing

# ## 4. Output and solve
# The post-processor is built on the adaptive model: every output step is written on its own mesh, and the number of
# cells is kept. With `stabilize = :none` a step that changes the mesh is kept, and the next one starts on the new
# mesh; the wave equation has no history that a coarse step could spoil, and this halves the cost.
problem = AdaptiveModel(wave, forest)
post = PostProcessor(problem; filepath="results/wave_adaptive", name="strip", when=Every(20)) do post
  uh = get_state(post)
  Ω = get_triangulation(uh)
  write_step(post, Ω, "u" => uh)
  (; cells=num_cells(Ω))
end
solve!(problem; post, stepping=TimeStepping(; Δt, t_end), adaptivity=MeshAdaptivity(mark_cells; stabilize=:none))

# ## 5. Results
# The error of the final pulse against the exact one, and the number of cells.
uh = get_state(problem)
Ω = get_triangulation(uh)
dΩ = Measure(Ω, 4)
e = uh - CellField(exact(t_end), Ω)
err = sqrt(sum(∫(e * e)dΩ)) / sqrt(sum(∫(CellField(exact(t_end), Ω) * CellField(exact(t_end), Ω))dΩ))
cells = get_history(post).cells
uniform = 64 * 4 * 4^maxlevel
@printf("relative L2 error at t = %.0f: %.3f\n", t_end, err)
@printf("cells: %d → at most %d (a uniform mesh of the finest cells: %d)\n", cells[1], maximum(cells), uniform)
level, cs = cell_level(forest), map(centre, get_cell_coordinates(discrete_model(forest)))
behind = maximum((level[i] for i in eachindex(cs) if cs[i][1] < x₀ + c * t_end - 2); init=0)
@assert err < 0.06 && maximum(cells) < uniform / 4 && behind == 0

# After ten time units the pulse has travelled ten units and keeps its shape: the error is a few per cent, that of the
# scheme and of the finest cells. The mesh never has more than about a sixth of the cells of the uniform mesh, and
# the cells behind the pulse are back to the root mesh. On a Mac the run takes about 10 s.
#
# **What the run carries.** At a mesh change the state, the velocity and the acceleration of the last step are moved
# to the new mesh (exactly where the cells are refined, by their values at the nodes where they are coarsened), and
# the time scheme goes on as if nothing had happened. Coarsening removes what the coarse cells cannot hold: that is why
# the rule coarsens only where the pulse has passed and the solution is flat.

# ## Try it yourself
# - `maxlevel = 4`: cells of 0.016 and a smaller error, with at most about 10 000 cells instead of 65 536.
# - Ask the rule at every step (`% 1`): more mesh changes for the same result.
# - `CentralDifference()` with `mass_lumping = true`: no linear solve, but Δt must be below the critical step of the
#   smallest cells (h/c = 0.03 here).
