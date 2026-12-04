# # Changing the linear solver
#
# Every Newton iteration solves a linear system with the tangent matrix. The sparse LU factorisation of the other
# tutorials is exact and robust, but its cost and memory grow much faster than the number of unknowns. We bend a
# hyperelastic bar with an iterative solver from PETSc, conjugate gradients preconditioned by algebraic multigrid,
# and check that it reaches the solution of LU.
#
#md # ![The bar, clamped at one end and bent at the other](../assets/linear_solvers_problem.svg)
#nb # ![The bar, clamped at one end and bent at the other](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/linear_solvers_problem.svg)
#
# You will use: the linear solver of `NewtonRaphson`, `PETScSolver` with a preconditioner, and the rigid-body modes
# of a displacement space (`near_nullspace`).
#
# ## The problem
# A bar ``\Omega = (0,1)\times(0,0.2)\times(0,0.2)`` of the neo-Hookean material of tutorial 2 (``\lambda = 10``,
# ``\mu = 1``), with the residual and tangent of that tutorial. It is clamped at ``x = 0``, and the face ``x = 1`` is
# moved by ``u_z = 0.05\,\Lambda``. At every Newton iteration ``k`` we solve
# ```math
# \boldsymbol K(\boldsymbol x_k)\,\Delta\boldsymbol x = -\boldsymbol R(\boldsymbol x_k) , \qquad \boldsymbol x_{k+1} = \boldsymbol x_k + \Delta\boldsymbol x ,
# ```
# where the tangent ``\boldsymbol K`` is symmetric and positive definite along this path. Conjugate gradients (CG)
# solve such a system with products ``\boldsymbol K\boldsymbol v`` only, in a number of iterations that depends on how
# well a preconditioner, a cheap approximate inverse of ``\boldsymbol K``, does its job. Algebraic multigrid (AMG)
# builds one from the matrix: a hierarchy of coarser problems that removes the smooth errors that a simple smoother
# cannot. For elasticity, AMG must be told the rigid-body modes (three translations and three rotations): the motions
# that cost no energy, which its coarse levels must represent.
#
# ## 1. Mesh
# 40 × 8 × 8 trilinear hexahedra, about 9 500 unknowns. `GridapPETSc` makes `PETScSolver` available.
using Gridap
using GridapPETSc
using HyperFEM
using HyperFEMKernels

model = CartesianDiscreteModel((0, 1, 0, 0.2, 0, 0.2), (40, 8, 8))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "fixed", CartesianTags.face0YZ⁺)
add_tag_from_tags!(labels, "moved", CartesianTags.face1YZ⁺)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)

# ## 2. Material model
# The model, its derivatives and the two forms, as in tutorial 2.
Ψ, ∂Ψ∂F, ∂Ψ∂FF = NeoHookean3D(λ=10.0, μ=1.0)()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)')))dΩ
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)'))dΩ

# ## 3. Boundary conditions and finite element spaces
# The end ``x = 0`` is clamped; the end ``x = 1`` moves up with the load factor (`ramp()`, tutorial 2).
bcs = BoundaryConditions(BoundaryCondition("fixed", [0.0, 0.0, 0.0]),
                         BoundaryCondition("moved", [0.0, 0.0, 0.05], EvolutionFunctions.ramp()))
V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# The linear solver is the first argument of `NewtonRaphson`. `PETScSolver(:cg, :gamg; …)` is CG with GAMG, PETSc's
# algebraic multigrid; `near_nullspace(U)` gives it the six rigid-body modes of `U`, and `rtol` is the relative
# tolerance of CG. The Newton tolerance is tight, so that the solution does not depend on where it stops. HyperFEM
# starts PETSc when it is first used; the message "objects still not finalized" that may appear at exit is harmless.
# On Linux PETSc has crashed with several threads: there, run this tutorial with one thread (`julia -t 1`).
cg_gamg = PETScSolver(:cg, :gamg; rtol=1e-10, maxiter=1000, nullspace=near_nullspace(U))
nls = NewtonRaphson(cg_gamg; atol=1e-14, rtol=1e-10)
problem = StaticNonlinearModel(res, jac, U, V, bcs; nls, backend=:compiled)
x, _ = solve!(problem; stepping=LoadStepping(nsteps=2), ProjectDirichlet=true)
mkpath("results/linear_solvers")
writevtk(Ω, "results/linear_solvers/bar", cellfields=["u" => get_state(problem)])

# ## 5. Results
# The iterations of the whole run are read from the solver's log, `nls.log` (internal fields, which may change):
# Newton (`niters`) and CG (`nlinear`). About 30 CG iterations
# per Newton iteration; the figure shows how many it takes without the rigid-body modes, and with the inexact Newton
# of *Try it yourself*.
#
#md # ![CG iterations per Newton iteration, with and without the rigid-body modes](../assets/linear_solvers_result.svg)
#nb # ![CG iterations per Newton iteration, with and without the rigid-body modes](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/linear_solvers_result.svg)
println("Newton iterations: ", nls.log.niters, "   CG iterations: ", nls.log.nlinear,
        "   CG iterations per Newton iteration: ", round(nls.log.nlinear / nls.log.niters, digits=1))

# The check: the same problem with LU, the solver of the other tutorials. Both solve every linear system to
# ``10^{-10}``, so they follow the same Newton iterations and reach the same solution, to the Newton tolerance.
nls_lu = NewtonRaphson(LUSolver(); atol=1e-14, rtol=1e-10)
problem_lu = StaticNonlinearModel(res, jac, TrialFESpace(V, bcs, 0.0), V, bcs; nls=nls_lu, backend=:compiled)
x_lu, _ = solve!(problem_lu; stepping=LoadStepping(nsteps=2), ProjectDirichlet=true)
difference = sqrt(sum(abs2, x - x_lu) / sum(abs2, x_lu))
println("Newton iterations with LU: ", nls_lu.log.niters, "   relative difference from LU: ", difference)
@assert difference < 1e-8

# ## Try it yourself
# - Remove `, nullspace=near_nullspace(U)`: GAMG no longer knows the rotations, and CG needs about five times more
#   iterations (170 instead of 32 per Newton iteration) for the same solution.
# - Add `forcing=EisenstatWalker()` to the first `NewtonRaphson`: an inexact Newton, which solves the linear systems
#   loosely while far from the solution. A third of the CG iterations, the same Newton iterations, and a solution
#   within ``10^{-12}`` of LU.
# - Use MUMPS, PETSc's parallel direct solver: `PETScSolver(:preonly, :mumps)`, one "iteration" per linear system.
#md # - Validation example [E13](E13_Solvers.md): more
#md #   solvers (pure-Julia AMG, BoomerAMG, MUMPS), lagged preconditioners, block preconditioners and their costs.
#nb # - Validation example [E13](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E13_Solvers/): more
#nb #   solvers (pure-Julia AMG, BoomerAMG, MUMPS), lagged preconditioners, block preconditioners and their costs.
