# # Poisson equation
#
# The Poisson equation describes, among others, the temperature in a plate with a heat source or the deflection of
# a membrane under a load. We solve it on a rectangle where the exact solution is known, and compare the two.
#
#md # ![The rectangle, its boundary conditions and the source](../assets/poisson_problem.svg)
#nb # ![The rectangle, its boundary conditions and the source](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/poisson_problem.svg)
#
# You will use: a mesh and its tags, boundary conditions (`BoundaryCondition`), finite element spaces, the linear
# driver (`StaticLinearModel`, `solve!`) and VTK output for ParaView.
#
# ## The problem
# Find ``u`` in the rectangle ``\Omega = (-\pi,\pi)\times(-\pi/2,\pi/2)`` such that
# ```math
# -\Delta u = f \ \text{in } \Omega, \qquad u = u_0 \ \text{on } \Gamma_D, \qquad
# \nabla u\cdot\boldsymbol n = 0 \ \text{on } \Gamma_N ,
# ```
# where ``\Gamma_N`` is the right side ``x = \pi`` and ``\Gamma_D`` the other three. With the source
# ``f = 2u_0`` the exact solution is ``u_0(x,y) = \cos x\,\sin(y+\pi)``. Multiplying by a test function ``v`` that
# vanishes on ``\Gamma_D`` and integrating by parts gives the weak form: find ``u`` with ``u = u_0`` on ``\Gamma_D``
# such that
# ```math
# a(u,v) = \int_\Omega \nabla u\cdot\nabla v \,\mathrm d\Omega = \int_\Omega f\,v \,\mathrm d\Omega = l(v)
# \qquad \text{for all } v .
# ```
# The boundary term on ``\Gamma_N`` is the flux ``\nabla u\cdot\boldsymbol n``, zero here: a zero flux needs no code.
# The problem is linear: one matrix, one right-hand side, one solve.
#
# ## 1. Mesh
# A Cartesian mesh of 50 × 20 bilinear quadrilaterals. Gridap numbers the boundary entities of a 2D Cartesian mesh:
# the corners are 1 to 4 and the sides 5 (``y = -\pi/2``), 6 (``y = \pi/2``), 7 (``x = -\pi``) and 8 (``x = \pi``).
# We gather the three Dirichlet sides and their corners under one name.
using Gridap
using HyperFEM
using HyperFEMKernels

model = CartesianDiscreteModel((-π, π, -π / 2, π / 2), (50, 20))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "dirichlet", [1, 2, 3, 4, 5, 6, 7])
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)                                  # quadrature of degree 2

# ## 2. Weak form
# The exact solution and the source are plain Julia functions of the point `x`. The forms ``a`` and ``l`` are
# written in Gridap's notation: functions that return integrals.
u₀(x) = cos(x[1]) * sin(x[2] + π)
f(x) = 2 * u₀(x)
a(u, v) = ∫(∇(u) ⋅ ∇(v))dΩ
l(v) = ∫(f * v)dΩ

# ## 3. Boundary conditions and finite element spaces
# A `BoundaryCondition` is a tag and a value: a number, a vector or, as here, a function of the coordinates.
# The test space vanishes on the Dirichlet tags; the trial space takes the values of the conditions there.
bcs = BoundaryConditions(BoundaryCondition("dirichlet", u₀))
reffe = ReferenceFE(lagrangian, Float64, 1)
V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
U = TrialFESpace(V, bcs)

# ## 4. Solve
# `StaticLinearModel` assembles the matrix and the right-hand side and factorises the matrix; `solve!` with
# `Assembly=false` solves with them, without assembling again, and `get_state` returns the solution as a finite
# element function. Loading HyperFEMKernels makes
# `backend=:compiled` available: the weak form is compiled once into fast, threaded assembly code, with the same
# result as Gridap's own assembly. All the tutorials use it, because the gain grows with the size of the problem.
problem = StaticLinearModel(l, a, U, V, bcs; backend=:compiled)
solve!(problem; Assembly=false)
uh = get_state(problem)

# ## 5. Results
# The solution and the error, written for ParaView (`results/poisson/poisson.vtu`, created where you run the
# script):
mkpath("results/poisson")
writevtk(Ω, "results/poisson/poisson", cellfields=["u" => uh, "error" => uh - u₀])

#md # ![Computed and exact solution on the side x = π](../assets/poisson_result.svg)
#nb # ![Computed and exact solution on the side x = π](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/poisson_result.svg)
#
# Inside the side ``x = \pi`` nothing was prescribed, yet the computed values follow the exact ones. A finite element
# function can be evaluated at any point of the mesh:
for y in range(-π / 3, π / 3, length=4)
  println("y = ", round(y, digits=3), "   u = ", round(uh(Point(π, y)), digits=5),
          "   exact = ", round(u₀(Point(π, y)), digits=5))
end

# The relative error in the ``L^2`` norm, ``\|u_h - u_0\| / \|u_0\|``, integrated with a finer quadrature:
dΩ4 = Measure(Ω, 4)
norm2(w) = sum(∫(w * w)dΩ4)
rel_error = sqrt(norm2(uh - u₀) / norm2(CellField(u₀, Ω)))
println("relative L2 error: ", rel_error)
@assert rel_error < 1e-2

# ## Try it yourself
# - Halve the element size, `(100, 40)`: the error drops by about four, as expected of bilinear elements.
# - Use quadratic elements, `ReferenceFE(lagrangian, Float64, 2)`: the error drops by more than a hundred.
# - Prescribe ``u_0`` on the whole boundary (`[1, 2, 3, 4, 5, 6, 7, 8]`): the error hardly changes, so the zero
#   flux on ``x = \pi`` was as good as knowing the values there.
#md # - Validation example [E01](E01_Poisson.md): a non-zero flux on ``\Gamma_N``, a second load case with the same
#md #   factorised matrix and the order of convergence.
#nb # - Validation example [E01](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E01_Poisson/): a
#nb #   non-zero flux on ``\Gamma_N``, a second load case with the same factorised matrix and the order of convergence.
