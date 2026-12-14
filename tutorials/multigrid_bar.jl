# # Geometric multigrid for a bent bar
#
# The bar of tutorial 12, bent again with conjugate gradients, now preconditioned by geometric multigrid. The mesh is
# made by refining a coarse mesh several times, and the solver works on all those meshes: its number of iterations
# hardly grows when the mesh is refined, and on large meshes it is much faster than a direct solver.
#
#md # ![The coarse mesh, its refinements and the bent bar](../assets/multigrid_bar_problem.svg)
#nb # ![The coarse mesh, its refinements and the bent bar](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/multigrid_bar_problem.svg)
#
# You will use: a hierarchy of refined meshes (`MeshHierarchy`, `fine_model`), a finite element space written as a
# function of the mesh, and `HMultigridSolver` as the linear solver of `NewtonRaphson`.
#
# ## The problem
# The neo-Hookean bar ``\Omega = (0,1)\times(0,0.2)\times(0,0.2)`` of tutorial 12 (``\lambda = 10``, ``\mu = 1``),
# clamped at ``x = 0``, with the face ``x = 1`` moved by ``u_z = 0.05\,\Lambda``; `res` and `jac` are the residual
# ``\boldsymbol R`` and the tangent ``\boldsymbol K`` of tutorial 2. Every Newton iteration solves, by conjugate
# gradients (CG),
# ```math
# \boldsymbol K_L\,\Delta\boldsymbol x = -\boldsymbol R , \qquad
# \boldsymbol K_{\ell-1} = \boldsymbol P_{\ell-1}^{\mathsf T}\,\boldsymbol K_\ell\,\boldsymbol P_{\ell-1} , \quad \ell = L, \dots, 2 ,
# ```
# where ``\boldsymbol K_L`` is the tangent on the finest mesh, level ``L``, and ``\boldsymbol P_\ell`` the exact
# interpolation from the nested mesh ``\ell`` to the next finer one. A smoother (a few cheap iterations) removes the
# part of the error that changes from node to node, but hardly the smooth part, which on a coarser mesh is no longer
# smooth. One V-cycle, the preconditioner of CG, smooths on mesh ``\ell``, takes the residual to mesh ``\ell - 1``
# with ``\boldsymbol P^{\mathsf T}``, repeats there down to mesh 1, solved by LU, brings the correction back with
# ``\boldsymbol P`` and smooths again. `HMultigridSolver` builds and applies all of it.
#
# ## 1. Mesh
# The coarse mesh has 5 × 1 × 1 hexahedra. `MeshHierarchy(coarse, 4)` refines it three times, each time splitting
# every hexahedron into eight; `fine_model` is the finest mesh, 40 × 8 × 8 as in tutorial 12. The refined meshes
# keep the tags. Dirichlet tags must be closed (the `⁺` tags: a face with its edges and vertices), so that every
# mesh has the same Dirichlet boundary.
using Gridap
using HyperFEM
using HyperFEMKernels

coarse = CartesianDiscreteModel((0, 1, 0, 0.2, 0, 0.2), (5, 1, 1))
labels = get_face_labeling(coarse)
add_tag_from_tags!(labels, "fixed", CartesianTags.face0YZ⁺)
add_tag_from_tags!(labels, "moved", CartesianTags.face1YZ⁺)
hierarchy = MeshHierarchy(coarse, 4)
model = fine_model(hierarchy)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)

# ## 2. Material model
# The model, its derivatives and the two forms, as in tutorial 2.
Ψ, ∂Ψ∂F, ∂Ψ∂FF = NeoHookean3D(λ=10.0, μ=1.0)()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)')))dΩ
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩ

# ## 3. Boundary conditions and finite element spaces
# The solver needs the same space on every mesh of the hierarchy, so we write the space as a function of the mesh,
# `space(m)`, and build the one of the finest mesh with it.
bcs = BoundaryConditions(BoundaryCondition("fixed", [0.0, 0.0, 0.0]),
                         BoundaryCondition("moved", [0.0, 0.0, 0.05], EvolutionFunctions.ramp()))
reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)
space(m) = TestFESpace(Triangulation(m), reffe, bcs, conformity=:H1)
V = space(model)
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# `HMultigridSolver(hierarchy, space; krylov=:cg)` is CG with one V-cycle per iteration; it builds the spaces of the
# coarser meshes and the matrices ``\boldsymbol P`` once, and the coarse matrices at every Newton iteration. `rtol`
# is the relative tolerance of CG. The rest is the solve of tutorial 12.
hmg = HMultigridSolver(hierarchy, space; krylov=:cg, rtol=1e-10, maxiter=200)
nls = NewtonRaphson(hmg; atol=1e-14, rtol=1e-10)
problem = StaticNonlinearModel(res, jac, U, V, bcs; nls, backend=:compiled)
x, _ = solve!(problem; stepping=LoadStepping(nsteps=2), ProjectDirichlet=true)
writer = FieldWriter(Ω, "results/multigrid_bar/bar")
write_fields(writer, 1.0, "u" => get_state(problem))
close(writer)

# ## 5. Results
# The iterations of the whole run, from the solver's log `nls.log` (internal fields, which may change): Newton
# (`niters`) and CG (`nlinear`). The figure shows how the CG iterations and the time of a solve change with the mesh.
#
#md # ![CG iterations and time per Newton iteration against the number of unknowns](../assets/multigrid_bar_result.svg)
#nb # ![CG iterations and time per Newton iteration against the number of unknowns](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/multigrid_bar_result.svg)
println("unknowns: ", num_free_dofs(U), "   Newton iterations: ", nls.log.niters, "   CG iterations: ",
        nls.log.nlinear, "   per Newton iteration: ", round(nls.log.nlinear / nls.log.niters, digits=1))

# The check: the same problem with LU. Both solve every linear system to ``10^{-10}``, so they reach the same
# solution, to the Newton tolerance.
nls_lu = NewtonRaphson(LUSolver(); atol=1e-14, rtol=1e-10)
problem_lu = StaticNonlinearModel(res, jac, TrialFESpace(V, bcs, 0.0), V, bcs; nls=nls_lu, backend=:compiled)
x_lu, _ = solve!(problem_lu; stepping=LoadStepping(nsteps=2), ProjectDirichlet=true)
difference = sqrt(sum(abs2, x - x_lu) / sum(abs2, x_lu))
println("relative difference from LU: ", difference)
@assert difference < 1e-8

# ## Try it yourself
# - Refine once more, `MeshHierarchy(coarse, 5)`: 68 493 unknowns, about seven times more, and still about 18 CG
#   iterations per Newton iteration; the check with LU now takes most of the run.
# - Add `forcing=EisenstatWalker()` to the first `NewtonRaphson`: an inexact Newton, which solves the linear systems
#   loosely far from the solution. 35 CG iterations instead of 103, the same 6 Newton iterations, and a solution
#   within ``10^{-13}`` of LU.
