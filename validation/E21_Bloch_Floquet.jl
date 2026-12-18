# # Tutorial 21: Bloch–Floquet waves on a periodic unit cell
#
# Free waves of a periodic elastic material, studied on one unit cell with periodic conditions: the wavevector
# ``\boldsymbol\kappa`` appears inside the integrals, through ``\nabla_0\tilde{\boldsymbol U} + \mathrm i\,\tilde{\boldsymbol U}
# \otimes\boldsymbol\kappa`` (``\tilde{\boldsymbol U}`` periodic), and the frequencies are the eigenvalues of
# ``\boldsymbol K(\boldsymbol\kappa)\,\boldsymbol u = \omega^2 \boldsymbol M\,\boldsymbol u``. Three checks:
# - a cell of one material: the two lowest bands at a small wavenumber are the pressure and shear waves of the solid,
#   ``\omega = c\,\kappa``, and at ``\boldsymbol\kappa = \boldsymbol 0`` there are two zero frequencies (the two
#   translations);
# - ``\omega_j(-\boldsymbol\kappa) = \omega_j(\boldsymbol\kappa)``, exact because ``\boldsymbol K(-\boldsymbol\kappa)`` is
#   the complex conjugate of ``\boldsymbol K(\boldsymbol\kappa)``;
# - a stiff square in a soft matrix opens a band gap between the third and fourth bands, 17.5 to 29.2 kHz (the same
#   problem written with the Bloch–Floquet conditions as constraints between the nodes of the cell, 20 × 20 elements,
#   in an independent implementation).
#
# **What you will learn**
# - a periodic Cartesian mesh (`isperiodic`) and a mesh split into two materials by cell number;
# - complex-valued spaces for a Hermitian generalised eigenvalue problem, and the tangent
#   ``\partial^2\Psi/\partial\boldsymbol F\partial\boldsymbol F`` at ``\boldsymbol F = \boldsymbol I`` as the stiffness.

using Gridap
using HyperFEM
using LinearAlgebra
using Printf
using Gridap.FESpaces: zero_free_values

const FAST = get(ENV, "HYPERFEM_TUTORIALS_FAST", "0") == "1"   # reduced case for the test suite

const ℓ, n = 0.1, FAST ? 12 : 20
const ν = 0.3
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
elastic(E) = LinearElasticity2D(λ=E * ν / ((1 + ν) * (1 - 2ν)), μ=E / (2(1 + ν)))

# Mass and stiffness (a function of the wavevector) of a cell with a stiff square (material 1) of half-side `a ℓ` in
# a matrix (material 2); `a = 0` gives a cell of material 2 only.
function cell_problem(E₁, ρ₁, E₂, ρ₂; a=0.25)
  model = CartesianDiscreteModel((0, ℓ, 0, ℓ), (n, n); isperiodic=(true, true))
  inside(c) = (i = (c - 1) % n; j = (c - 1) ÷ n; max(abs((i + 0.5) / n - 0.5), abs((j + 0.5) / n - 0.5)) < a)
  dΩ₁, dΩ₂ = Measure(Triangulation(model, filter(inside, 1:n^2)), 2), Measure(Triangulation(model, filter(!inside, 1:n^2)), 2)
  V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), conformity=:H1, vector_type=Vector{ComplexF64})
  U = TrialFESpace(V)
  u₀ = FEFunction(U, zero_free_values(U))
  ℂ₁ = (elastic(E₁)()[3]) ∘ (F ∘ ∇(u₀)')
  ℂ₂ = (elastic(E₂)()[3]) ∘ (F ∘ ∇(u₀)')
  M = assemble_matrix((u, v) -> ∫(ρ₁ * (u ⋅ v))dΩ₁ + ∫(ρ₂ * (u ⋅ v))dΩ₂, U, V)
  function stiffness(κ)
    outerκ(w) = w ⊗ κ
    grad(u) = ∇(u)' + im * (outerκ ∘ u)
    grad_test(v) = ∇(v)' - im * (outerκ ∘ v)
    assemble_matrix((u, v) -> ∫(grad_test(v) ⊙ (ℂ₁ ⋅² grad(u)))dΩ₁ + ∫(grad_test(v) ⊙ (ℂ₂ ⋅² grad(u)))dΩ₂, U, V)
  end
  Md = Hermitian(Matrix(M))
  κ -> sqrt.(max.(eigvals(Hermitian(Matrix(stiffness(VectorValue(κ...)))), Md)[1:8], 0.0)) ./ 2π
end

# ## One material
E, ρ = 210e9, 7800.0
λ, μ = E * ν / ((1 + ν) * (1 - 2ν)), E / (2(1 + ν))
c_T, c_L = sqrt(μ / ρ), sqrt((λ + 2μ) / ρ)
freq = cell_problem(E, ρ, E, ρ)
κ = 0.2π / ℓ
f = freq((κ, 0.0))
println("homogeneous cell, κ = 0.2π/ℓ: lowest frequencies ", f[1], ", ", f[2], " Hz; waves of the solid: ", c_T * κ / 2π, ", ", c_L * κ / 2π)
@assert abs(f[1] - c_T * κ / 2π) < 0.02 * c_T * κ / 2π
@assert abs(f[2] - c_L * κ / 2π) < 0.02 * c_L * κ / 2π
f0 = freq((0.0, 0.0))
println("κ = 0: ", f0[1], ", ", f0[2], ", ", f0[3], " Hz")
@assert f0[1] < 1e-3 * f0[3] && f0[2] < 1e-3 * f0[3]

# ## Symmetry in κ
freq2 = cell_problem(210e9, 7800.0, 21e9, 780.0)
fp, fm = freq2((0.7π / ℓ, 0.3π / ℓ)), freq2((-0.7π / ℓ, -0.3π / ℓ))
println("ω(κ) − ω(−κ): largest difference ", maximum(abs.(fp .- fm)), " Hz of ", maximum(fp), " Hz")
@assert maximum(abs.(fp .- fm)) < 1e-6 * maximum(fp)

# ## Band gap
# Along Γ → X → M → Γ with 8 steps on each side.
κmax, steps = π / ℓ, 8
t = range(0, 1, length=steps + 1)
path = [[(κmax * a, 0.0) for a in t]; [(κmax, κmax * a) for a in t[2:end]]; [(κmax * (1 - a), κmax * (1 - a)) for a in t[2:end]]]
bands = reduce(hcat, [freq2(κ) for κ in path])'
top, bottom = vec(maximum(bands, dims=1)), vec(minimum(bands, dims=1))
@printf("third band up to %.2f kHz, fourth from %.2f kHz (reference 17.5 and 29.2)\n", top[3] / 1e3, bottom[4] / 1e3)
@assert bottom[4] > top[3]
@assert abs(top[3] / 1e3 - 17.5) < 0.05 * 17.5
@assert abs(bottom[4] / 1e3 - 29.2) < 0.05 * 29.2
