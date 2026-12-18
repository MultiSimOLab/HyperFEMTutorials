# # Band gaps of a periodic material: waves in a unit cell
#
# A material made of the same cell repeated again and again lets some waves through and stops others: a wave of a
# frequency inside a *band gap* cannot travel in it, whatever its direction. Here a cell of a stiff square in a soft
# matrix is enough to open a wide gap. Thanks to the Bloch–Floquet theorem the whole material is studied on one cell,
# with *periodic* conditions, and the wave enters the equations as an extra term inside the integrals. We compute the
# dispersion diagram, the frequencies of the waves against their wavenumber, and read the gap from it.
#
#md # ![The unit cell, with a stiff square in a soft matrix, and the path of the wavenumber](../assets/bloch_floquet_problem.svg)
#nb # ![The unit cell, with a stiff square in a soft matrix, and the path of the wavenumber](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/bloch_floquet_problem.svg)
#
# You will use: a periodic mesh (`isperiodic`), a mesh split into two materials, complex-valued spaces, and the
# eigenvalue problem for a sweep of wavenumbers.
#
# ## The problem
# **The material.** The plane is filled with square cells of side ``\ell``. In each cell a stiff square (material 1,
# side ``\ell/2``) sits in a soft matrix (material 2): the same Poisson's ratio, ``\nu = 0.3``, a Young's modulus
# 10 times smaller and a density 10 times smaller. Plane strain. The example follows Gómez-Silva, Zaera, Ortigosa and
# Martínez-Frutos, *Comput. Struct.* 307, 2025, which designs the cell by topology optimisation to open a gap at a
# chosen frequency; here the cell is fixed.
#
# **Free waves.** A wave of angular frequency ``\omega`` in an elastic material without loads moves as
# ``\boldsymbol u(\boldsymbol X, t) = \boldsymbol U(\boldsymbol X)\,e^{-\mathrm i\omega t}``, with
# ```math
# \int_\Omega \nabla_0 \boldsymbol v^\dagger : \frac{\partial^2\Psi}{\partial\boldsymbol F\partial\boldsymbol F}
# : \nabla_0 \boldsymbol U \,\mathrm dA = \omega^2 \int_\Omega \rho\,\boldsymbol v^\dagger\cdot\boldsymbol U \,\mathrm dA
# \quad \text{for all } \boldsymbol v ,
# ```
# where ``\dagger`` is the complex conjugate and the tangent ``\partial^2\Psi/\partial\boldsymbol F\partial\boldsymbol F``
# is taken at ``\boldsymbol F = \boldsymbol I`` (small waves). In a material that fills the plane, this has
# solutions only for some pairs of ``\omega`` and wavevector, and that is what we are after.
#
# **Bloch–Floquet.** In a material that repeats with the lattice vectors ``\boldsymbol R``, a wave of wavevector
# ``\boldsymbol\kappa`` is the same in every cell except for a phase: ``\boldsymbol U(\boldsymbol X + \boldsymbol R) =
# \boldsymbol U(\boldsymbol X)\,e^{\mathrm i\boldsymbol\kappa\cdot\boldsymbol R}``. Write it as
# ```math
# \boldsymbol U(\boldsymbol X) = \tilde{\boldsymbol U}(\boldsymbol X)\,e^{\mathrm i\boldsymbol\kappa\cdot\boldsymbol X} ,
# \qquad \tilde{\boldsymbol U} \ \text{periodic: the same on opposite sides of the cell.}
# ```
# The gradient of ``\boldsymbol U`` is ``(\nabla_0\tilde{\boldsymbol U} + \mathrm i\,\tilde{\boldsymbol U}\otimes\boldsymbol\kappa)\,
# e^{\mathrm i\boldsymbol\kappa\cdot\boldsymbol X}``, and the phase cancels with that of the test function. What is
# left is a problem on **one cell** ``\Omega_L``, with **periodic** conditions, where ``\boldsymbol\kappa`` appears
# only inside the integrals: find ``\omega^2`` and ``\tilde{\boldsymbol U}`` such that
# ```math
# \int_{\Omega_L} \big(\nabla_0\tilde{\boldsymbol v} + \mathrm i\,\tilde{\boldsymbol v}\otimes\boldsymbol\kappa\big)^\dagger
# : \frac{\partial^2\Psi}{\partial\boldsymbol F\partial\boldsymbol F} :
# \big(\nabla_0\tilde{\boldsymbol U} + \mathrm i\,\tilde{\boldsymbol U}\otimes\boldsymbol\kappa\big)\,\mathrm dA
# = \omega^2 \int_{\Omega_L} \rho\,\tilde{\boldsymbol v}^\dagger\cdot\tilde{\boldsymbol U} \,\mathrm dA
# \quad \text{for all periodic } \tilde{\boldsymbol v} .
# ```
# Discretised, it is the generalised eigenvalue problem ``\boldsymbol K(\boldsymbol\kappa)\,\boldsymbol u = \omega^2
# \boldsymbol M\,\boldsymbol u``: ``\boldsymbol M`` (real) is the mass matrix, and ``\boldsymbol K(\boldsymbol\kappa)``,
# complex and Hermitian, is the stiffness matrix with the wavevector inside.
#
# **Dispersion diagram.** The eigenvalues ``\omega_j(\boldsymbol\kappa)`` are the frequencies of the waves of
# wavevector ``\boldsymbol\kappa``. They repeat with the period ``2\pi/\ell`` and the cell is symmetric, so it is
# enough to follow ``\boldsymbol\kappa`` along the edge of the triangle ``\Gamma = (0,0)``, ``X = (\pi/\ell, 0)``,
# ``M = (\pi/\ell, \pi/\ell)``, in the figure above. A band gap is a range of ``\omega`` that no
# ``\omega_j(\boldsymbol\kappa)`` of this path reaches.
#
# ## 1. Mesh, periodic, with two materials
# A square cell of 20 × 20 quadrilaterals, periodic in both directions: the nodes of opposite sides are the same
# unknowns. The cells of the stiff square are those whose centre lies within ``\ell/4`` of the centre of the cell
# (numbered along ``x`` first).
using Gridap
using HyperFEM
using LinearAlgebra
using Printf
using Gridap.FESpaces: zero_free_values

const ℓ, n = 0.1, 20                                 # side of the cell (m) and elements along a side
model = CartesianDiscreteModel((0, ℓ, 0, ℓ), (n, n); isperiodic=(true, true))
stiff_square(c) = (i = (c - 1) % n; j = (c - 1) ÷ n; max(abs((i + 0.5) / n - 0.5), abs((j + 0.5) / n - 0.5)) < 0.25)
Ω₁ = Triangulation(model, filter(stiff_square, 1:n^2))
Ω₂ = Triangulation(model, filter(!stiff_square, 1:n^2))
dΩ₁, dΩ₂ = Measure(Ω₁, 2), Measure(Ω₂, 2)

# ## 2. Materials
# Linear elasticity in plane strain for both. Their tangent ``\partial^2\Psi/\partial\boldsymbol F\partial\boldsymbol F``
# at ``\boldsymbol F = \boldsymbol I`` (a zero displacement field ``u_0``) is a constant that we evaluate once.
const ν = 0.3
const E₁, ρ₁, E₂, ρ₂ = 210e9, 7800.0, 21e9, 780.0   # Pa and kg/m³
elastic(E) = LinearElasticity2D(λ=E * ν / ((1 + ν) * (1 - 2ν)), μ=E / (2(1 + ν)))   # plane strain
_, _, ∂Ψ∂FF₁ = elastic(E₁)()
_, _, ∂Ψ∂FF₂ = elastic(E₂)()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))

# ## 3. Space
# The space is that of ``\tilde{\boldsymbol U}``: linear elements on the periodic mesh, with complex values because the
# matrix ``\boldsymbol K(\boldsymbol\kappa)`` is complex. There are no boundary conditions: the periodicity is in the
# mesh.
reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
V = TestFESpace(model, reffe, conformity=:H1, vector_type=Vector{ComplexF64})
U = TrialFESpace(V)
u₀ = FEFunction(U, zero_free_values(U))
ℂ₁ = ∂Ψ∂FF₁ ∘ (F ∘ ∇(u₀)')
ℂ₂ = ∂Ψ∂FF₂ ∘ (F ∘ ∇(u₀)')

# ## 4. The two matrices
# The mass is that of tutorial 4. The stiffness is the left-hand side of the weak form above: the gradient of the
# trial function, ``\nabla_0\tilde{\boldsymbol U} + \mathrm i\,\tilde{\boldsymbol U}\otimes\boldsymbol\kappa``, and that of the test
# function with its conjugate, ``\nabla_0\tilde{\boldsymbol v} - \mathrm i\,\tilde{\boldsymbol v}\otimes\boldsymbol\kappa``
# (the shape functions are real, and the forms are bilinear: nothing is conjugated by the assembly).
M = assemble_matrix((u, v) -> ∫(ρ₁ * (u ⋅ v))dΩ₁ + ∫(ρ₂ * (u ⋅ v))dΩ₂, U, V)

function stiffness(κ)
  outerκ(w) = w ⊗ κ                                      # (w ⊗ κ)ᵢⱼ = wᵢ κⱼ
  grad(u) = ∇(u)' + im * (outerκ ∘ u)
  grad_test(v) = ∇(v)' - im * (outerκ ∘ v)
  assemble_matrix((u, v) -> ∫(grad_test(v) ⊙ (ℂ₁ ⋅² grad(u)))dΩ₁ + ∫(grad_test(v) ⊙ (ℂ₂ ⋅² grad(u)))dΩ₂, U, V)
end

# ## 5. Frequencies along the path
# For each ``\boldsymbol\kappa``: the eigenvalues ``\omega^2`` of the pair ``(\boldsymbol K, \boldsymbol M)``, and the
# frequencies ``f = \omega/2\pi`` of the lowest eight. The matrices are small, so a dense solver is enough.
function frequencies(κ; bands=8)
  K = Hermitian(Matrix(stiffness(κ)))
  λ = eigvals(K, Hermitian(Matrix(M)))
  sqrt.(max.(λ[1:bands], 0.0)) ./ 2π
end

# The path ``\Gamma \to X \to M \to \Gamma``, with 12 steps on each side. The coordinate `s` is the length along it.
const κmax, steps = π / ℓ, 12
t = range(0, 1, length=steps + 1)
path = [[(κmax * a, 0.0) for a in t]; [(κmax, κmax * a) for a in t[2:end]]; [(κmax * (1 - a), κmax * (1 - a)) for a in t[2:end]]]
s = cumsum([0.0; [hypot((path[i+1] .- path[i])...) for i in 1:length(path)-1]]) ./ κmax
f = reduce(hcat, [frequencies(VectorValue(κ...)) for κ in path])'   # one row per point of the path, one column per band

mkpath("results/bloch_floquet")
open("results/bloch_floquet/bands.csv", "w") do io
  println(io, "s,kappa_x,kappa_y,", join(("band$j" for j in 1:size(f, 2)), ","))
  for (i, κ) in enumerate(path)
    println(io, s[i], ",", κ[1], ",", κ[2], ",", join(f[i, :], ","))
  end
end

# ## 6. Results
#md # ![Dispersion diagram: frequency of the waves against their wavenumber along the path](../assets/bloch_floquet_result.svg)
#nb # ![Dispersion diagram: frequency of the waves against their wavenumber along the path](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/bloch_floquet_result.svg)
#
# The diagram is in `results/bloch_floquet/bands.csv`. Band ``j`` goes from its lowest frequency over the path to its
# highest; between two bands there is a gap if the top of the lower one is below the bottom of the upper one.
top, bottom = vec(maximum(f, dims=1)), vec(minimum(f, dims=1))
for j in 1:size(f, 2)-1
  bottom[j+1] > top[j] && @printf("band gap between bands %d and %d: %.2f to %.2f kHz (width %.2f kHz)\n",
                                  j, j + 1, top[j] / 1e3, bottom[j+1] / 1e3, (bottom[j+1] - top[j]) / 1e3)
end

# The widest gap, from 17.5 to 29.2 kHz, is the one between the third and the fourth band: waves of those
# frequencies do not travel through the material in any direction. A much narrower one, from 13.8 to 15.0 kHz, lies
# between the second and the third. The first two bands, at the bottom, start at zero: they are the two sound waves
# (pressure and shear), whose speed is the slope of the curves at ``\Gamma``.
#
# ## Try it yourself
# - Swap the materials (the soft one in the middle, `stiff_square` → `!stiff_square`): the gap closes. The stiff
#   inclusion must be isolated, with the soft material around it, so that the waves are trapped in it.
# - Make the cell of one material only (`E₂, ρ₂ = E₁, ρ₁`): there is no gap, and the bands are those of a plain solid,
#   a straight line from ``\Gamma`` for each sound wave (folded at the edge of the triangle).
# - Make the stiff square larger, `0.25` → `0.35` in `stiff_square`: the lower edge of the gap goes down, to about
#   15 kHz, and the upper one stays near 29 kHz.
