# # Tutorial 23: a soft flexoelectric cantilever bent by a voltage
#
# The cantilever of the short tutorial (2 × 0.1 mm, plane strain, Mooney–Rivlin solid and ideal dielectric, electrodes on
# the top and bottom faces) with the micromorphic flexoelectric model of Ortigosa, Martínez-Frutos and Gil (*CMAME* 401,
# 115604, 2022): unknowns ``\boldsymbol u``, ``\varphi`` and ``\boldsymbol\chi = \bar{\boldsymbol F} - \boldsymbol I``, energy
# ```math
# \Psi = \Psi_{em}(\boldsymbol F, \boldsymbol E_0) + \frac{\kappa}{2}|\boldsymbol F - \bar{\boldsymbol F}|^2
#   + \frac{\mu\ell^2}{2}\mathbb G ⋮ \mathbb G + \nu\,(\bar{\boldsymbol F}^{-T}\boldsymbol E_0)\cdot\operatorname{Div}\bar{\boldsymbol F} ,
# ```
# with the weak form `residual`/`jacobian` of HyperFEM. Checks:
# - without flexoelectricity (``\nu = 0``) the field is uniform across the thickness and the beam does not bend: the
#   free end does not move vertically;
# - the deflection is odd in the voltage: ``V \to -V`` gives the opposite deflection, to round-off;
# - at small voltages the deflection is linear in the voltage (ratio 2 between the first two increments), unlike
#   electrostriction, which is quadratic;
# - the micro-deformation follows the deformation gradient: ``\|\bar{\boldsymbol F} - \boldsymbol F\|`` is small against
#   ``\|\boldsymbol F - \boldsymbol I\|``;
# - the residual and the tangent written integral by integral, as in the short tutorial, are those of HyperFEM's
#   `residual` and `jacobian` for this model, at an arbitrary state;
# - regression of the deflection of the free end at the last increment.
#
# **What you will learn**
# - three coupled fields, one of them a tensor field (`TensorValue{2,2}`) without boundary conditions;
# - `FlexoElectroModel`, `Kinematics(Micromorphic, Solid)` and the weak form `residual`/`jacobian` for this model.

using Gridap
using HyperFEM
using HyperFEMKernels
using Printf
using LinearAlgebra: norm
using Random

const FAST = get(ENV, "HYPERFEM_TUTORIALS_FAST", "0") == "1"   # reduced case for the test suite
outdir = joinpath(@__DIR__, "..", "data", "sims", "E23_Flexoelectric_cantilever")
setupfolder(outdir)

# ## Problem
# Units: N, mm, kV. The full case is the one of the short tutorial (1 kV, ten increments); the reduced one stops at
# 0.5 kV in five increments.
L, H = 2.0, 0.1
model = CartesianDiscreteModel((0, L, 0, H), (40, 4))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "clamped", CartesianTags.edge0Y⁺)
add_tag_from_tags!(labels, "bottom", CartesianTags.edgeX0⁺)
add_tag_from_tags!(labels, "top", CartesianTags.edgeX1⁺)
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)
tip = Point(L, H / 2)
I2 = one(TensorValue{2,2,Float64})

μ1, μ2, λ = 9.84e-3, 9.84e-3, 30e-3
ε0, εr = 8.854e-6, 4.8
ℓ = 0.03
kinematics = (Kinematics(Mechano, Solid), Kinematics(Electro, Solid), Kinematics(Micromorphic, Solid))
V0 = FAST ? 0.5 : 1.0
nsteps = FAST ? 5 : 10

# One run: voltage `V`, flexoelectric coefficient `νbar` (kV/mm). Returns the deflection of the free end after each
# increment and, at the end, the norms of ``\bar{\boldsymbol F} - \boldsymbol F`` and ``\boldsymbol F - \boldsymbol I`` over the beam.
function bend(V, νbar; name)
  material = FlexoElectroModel(mechano=MooneyRivlin2D(λ=λ, μ1=μ1, μ2=μ2), electro=IdealDielectric2D(ε=εr * ε0),
                               κ=μ1 + μ2, μ=μ1 + μ2, ℓ=ℓ, ν=ε0 * ℓ * νbar)
  bcu = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0]))
  bcφ = BoundaryConditions(BoundaryCondition("bottom", 0.0), BoundaryCondition("top", V, EvolutionFunctions.ramp()))
  bcχ = NothingBC()
  bcs = MultiFieldBC([bcu, bcφ, bcχ])
  Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bcu, conformity=:H1)
  Vφ = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bcφ, conformity=:H1)
  Vχ = TestFESpace(Ω, ReferenceFE(lagrangian, TensorValue{2,2,Float64,4}, 1), bcχ, conformity=:H1)
  Vh = MultiFieldFESpace([Vu, Vφ, Vχ])
  Uh = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vφ, bcφ, 0.0), TrialFESpace(Vχ, bcχ, 0.0)])
  res(Λ) = (x, y) -> residual(material, kinematics, x, y, dΩ, Λ)
  jac(Λ) = (x, dx, y) -> jacobian(material, kinematics, x, dx, y, dΩ, Λ)
  problem = StaticNonlinearModel(res, jac, Uh, Vh, bcs; backend=:compiled)
  post = PostProcessor(problem; filepath=joinpath(outdir, name), name) do post
    uh, φh, χh = get_state(post)
    write_step(post, Ω, "u" => uh, "φ" => φh)
    (; deflection=uh(tip)[2],
       gap=sqrt(sum(∫((χh + I2 - (I2 + ∇(uh)')) ⊙ (χh + I2 - (I2 + ∇(uh)')))dΩ)),
       strain=sqrt(sum(∫(∇(uh)' ⊙ ∇(uh)')dΩ)))
  end
  solve!(problem; stepping=LoadStepping(nsteps=nsteps), ProjectDirichlet=true, post)
  get_history(post)
end

# ## Runs
h = bend(V0, 10.0; name="flexo")
hneg = bend(-V0, 10.0; name="flexo_negative")
h0 = bend(V0, 0.0; name="no_flexo")
for k in eachindex(h.deflection)
  @printf("V = %5.2f kV   deflection/L: flexo %8.5f, reversed %8.5f, no flexo %9.2e\n",
          k * V0 / nsteps, h.deflection[k] / L, hneg.deflection[k] / L, h0.deflection[k] / L)
end

# ## Checks
@assert length(h.deflection) == nsteps "the load stepping did not reach Λ = 1"
@assert all(diff(h.deflection) .> 0) && h.deflection[end] > 0 "the beam does not bend upwards"
@assert maximum(abs, h0.deflection) < 1e-10 * h.deflection[end] "without flexoelectricity the beam bends"
@assert maximum(abs, h.deflection + hneg.deflection) < 1e-8 * h.deflection[end] "the deflection is not odd in the voltage"
ratio = h.deflection[2] / h.deflection[1]
println("deflection(2ΔV) / deflection(ΔV) = ", ratio)
@assert abs(ratio - 2) < 0.02 "the deflection is not linear in the voltage at small voltages (ratio $ratio)"
rel_gap = h.gap[end] / h.strain[end]
println("‖F̄ - F‖ / ‖F - I‖ = ", rel_gap)
@assert rel_gap < 0.1 "the micro-deformation does not follow the deformation gradient"

# ## The weak form written by hand
# The residual and the tangent of the short tutorial, assembled at an arbitrary state (random nodal values), against
# `residual` and `jacobian` of HyperFEM.
material = FlexoElectroModel(mechano=MooneyRivlin2D(λ=λ, μ1=μ1, μ2=μ2), electro=IdealDielectric2D(ε=εr * ε0),
                             κ=μ1 + μ2, μ=μ1 + μ2, ℓ=ℓ, ν=ε0 * ℓ * 10.0)
DΨ = material()
F, _, _ = get_Kinematics(kinematics[1])
E = get_Kinematics(kinematics[2])
Fbar, 𝔾 = get_Kinematics(kinematics[3])
div𝔾(G) = G ⋅² I2
state(u, φ, χ) = (F ∘ ∇(u)', E ∘ ∇(φ), Fbar ∘ χ, 𝔾 ∘ ∇(χ))
function res_hand((u, φ, χ), (v, δφ, δχ))
  s = state(u, φ, χ)
  ∫(∇(v)' ⊙ (DΨ.∂Ψ∂F ∘ s) - ∇(δφ) ⋅ (DΨ.∂Ψ∂E ∘ s) + δχ ⊙ (DΨ.∂Ψ∂Fbar ∘ s) + (𝔾 ∘ ∇(δχ)) ⊙ (DΨ.∂Ψ∂𝔾 ∘ s))dΩ
end
function jac_hand((u, φ, χ), (Δu, Δφ, Δχ), (v, δφ, δχ))
  s = state(u, φ, χ)
  δ𝔾, Δ𝔾 = 𝔾 ∘ ∇(δχ), 𝔾 ∘ ∇(Δχ)
  δg, Δg = div𝔾 ∘ δ𝔾, div𝔾 ∘ Δ𝔾
  ∫(∇(v)' ⊙ ((DΨ.∂Ψ∂FF ∘ s) ⋅² ∇(Δu)') + ∇(δφ) ⋅ ((DΨ.∂Ψ∂EE ∘ s) ⋅ ∇(Δφ)) -
    ∇(Δφ) ⋅ ((DΨ.∂Ψ∂EF ∘ s) ⋅² ∇(v)') - ∇(δφ) ⋅ ((DΨ.∂Ψ∂EF ∘ s) ⋅² ∇(Δu)'))dΩ +
  ∫(δχ ⊙ ((DΨ.∂Ψ∂FbarF ∘ s) ⋅² ∇(Δu)') + Δχ ⊙ ((DΨ.∂Ψ∂FbarF ∘ s) ⋅² ∇(v)') +
    δχ ⊙ ((DΨ.∂Ψ∂FbarFbar ∘ s) ⋅² Δχ) + δχ ⊙ ((DΨ.∂Ψ∂Fbarg ∘ s) ⋅ Δg) + Δχ ⊙ ((DΨ.∂Ψ∂Fbarg ∘ s) ⋅ δg) +
    (DΨ.∂Ψ∂𝔾𝔾 ∘ s) * (δ𝔾 ⊙ Δ𝔾))dΩ -
  ∫(∇(δφ) ⋅ ((DΨ.∂Ψ∂EFbar ∘ s) ⋅² Δχ) + ∇(Δφ) ⋅ ((DΨ.∂Ψ∂EFbar ∘ s) ⋅² δχ) +
    ∇(δφ) ⋅ ((DΨ.∂Ψ∂Eg ∘ s) ⋅ Δg) + ∇(Δφ) ⋅ ((DΨ.∂Ψ∂Eg ∘ s) ⋅ δg))dΩ
end
Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), conformity=:H1)
Vφ = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), conformity=:H1)
Vχ = TestFESpace(Ω, ReferenceFE(lagrangian, TensorValue{2,2,Float64,4}, 1), conformity=:H1)
Vh = MultiFieldFESpace([Vu, Vφ, Vχ])
xh = FEFunction(Vh, 0.05 * randn(Xoshiro(1), num_free_dofs(Vh)))
r_hand = assemble_vector(y -> res_hand(xh, y), Vh)
r_lib = assemble_vector(y -> residual(material, kinematics, xh, y, dΩ), Vh)
K_hand = assemble_matrix((dx, y) -> jac_hand(xh, dx, y), Vh, Vh)
K_lib = assemble_matrix((dx, y) -> jacobian(material, kinematics, xh, dx, y, dΩ), Vh, Vh)
err_r, err_K = norm(r_hand - r_lib) / norm(r_lib), norm(K_hand - K_lib) / norm(K_lib)
@printf("hand-written against HyperFEM: residual %.1e, tangent %.1e\n", err_r, err_K)
@assert err_r < 1e-12 "the hand-written residual differs from residual(material, ...)"
@assert err_K < 1e-12 "the hand-written tangent differs from jacobian(material, ...)"

# ## Regression
# Deflection of the free end over L at the last increment, computed with this script (Mac, Gridap 0.20.8): 0.384186 at
# 1 kV, 0.169885 at 0.5 kV.
@printf("deflection/L at the last increment: %.6f\n", h.deflection[end] / L)
tip_ref = FAST ? 0.169885 : 0.384186
@assert isapprox(h.deflection[end] / L, tip_ref; rtol=1e-5) "deflection/L = $(h.deflection[end] / L) differs from $tip_ref"
