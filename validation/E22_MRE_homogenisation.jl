# # Tutorial 22: homogenisation of a particle-filled elastomer on a periodic cell
#
# A 2D cell (plane strain) of a soft neo-Hookean matrix with stiff disks, built and meshed periodic with HyperRVE. The
# unknown is the periodic fluctuation ``\boldsymbol w`` and ``\boldsymbol F = \bar{\boldsymbol F} + \nabla_0\boldsymbol w``;
# the effective stress is the mean ``\bar{\boldsymbol P}``. Planar extension, ``\bar{\boldsymbol F} = \mathrm{diag}(1,
# \lambda)`` or ``\mathrm{diag}(\lambda, 1)``, up to ``\lambda = 1.2``. Checks:
# - disks of the same material as the matrix: the solution is homogeneous, ``\boldsymbol w = \boldsymbol 0`` and
#   ``\bar{\boldsymbol P} = \partial\Psi/\partial\boldsymbol F(\bar{\boldsymbol F})``;
# - the mean of ``\nabla_0\boldsymbol w`` over the cell is zero (periodicity), so the mean of ``\boldsymbol F`` is
#   ``\bar{\boldsymbol F}``;
# - disks at random: the same stress along ``x`` and along ``y``; disks in chains along ``y``: stiffer along the
#   chains (ratio 1.23 at ``\lambda = 1.2`` with the mesh of the short tutorial).
#
# **What you will learn**
# - periodic cells from HyperRVE read with GridapGmsh (the periodicity is in the mesh);
# - a mean deformation inside the weak form, through the load factor (`EvolutiveKinematics`).

using HyperRVE
using Gridap
using GridapGmsh
using HyperFEM
using LinearAlgebra
using Printf

const FAST = get(ENV, "HYPERFEM_TUTORIALS_FAST", "0") == "1"   # reduced case for the test suite

const h, refine, nsteps = FAST ? (0.06, 0.025, 5) : (0.04, 0.015, 10)
dir = mktempdir()
cell = Cell((1.0, 1.0))
chains = particle_chains(cell; axis=2, radius=0.05, gap=0.01, fraction=0.25, rng=6)
scattered = random_disks(cell; radius=0.05, n=length(chains), rng=6)
for (name, disks) in (("chains", chains), ("random", scattered))
  generate(RVE(cell, Phase(:particles, disks; refine)); h, mesh=MeshOptions(gaps=2), output=joinpath(dir, "$name.msh"))
end

lame(μ, ν) = 2μ * ν / (1 - 2ν)
matrix = MooneyRivlin2D(λ=lame(1.0, 0.45), μ1=1.0, μ2=0.0)
stiff = MooneyRivlin2D(λ=lame(1000.0, 0.3), μ1=1000.0, μ2=0.0)

# mean stress in the stretch direction at every increment, the mean of ∇w and the largest |w| at the end, and F̄ at the end
function stretch_cell(name, direction, particles)
  _, ∂Ψ∂Fm, ∂Ψ∂FFm = matrix()
  _, ∂Ψ∂Fp, ∂Ψ∂FFp = particles()
  model = GmshDiscreteModel(joinpath(dir, "$name.msh"))
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 4)
  dΩm = Measure(Triangulation(model, tags="matrix"), 4)
  dΩp = Measure(Triangulation(model, tags="particles"), 4)
  λ(Λ) = 1 + 0.2Λ
  F̄(Λ) = direction == :along ? TensorValue(1.0, 0.0, 0.0, λ(Λ)) : TensorValue(λ(Λ), 0.0, 0.0, 1.0)
  kinematics = EvolutiveKinematics(Mechano; F=Λ -> (∇w -> F̄(Λ) + ∇w))
  F(Λ) = get_Kinematics(kinematics; Λ)[1]
  bcs = BoundaryConditions(BoundaryCondition("corners", [0.0, 0.0]))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bcs, conformity=:H1)
  W = TrialFESpace(V, bcs, 0.0)
  res(Λ) = (w, v) -> ∫(∇(v)' ⊙ (∂Ψ∂Fm ∘ (F(Λ) ∘ ∇(w)')))dΩm + ∫(∇(v)' ⊙ (∂Ψ∂Fp ∘ (F(Λ) ∘ ∇(w)')))dΩp
  jac(Λ) = (w, Δw, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FFm ∘ (F(Λ) ∘ ∇(w)')) ⋅² ∇(Δw)'))dΩm +
                         ∫(∇(v)' ⊙ ((∂Ψ∂FFp ∘ (F(Λ) ∘ ∇(w)')) ⋅² ∇(Δw)'))dΩp
  problem = StaticNonlinearModel(res, jac, W, V, bcs)
  post = PostProcessor(problem; filepath=joinpath(dir, "out"), name="$(name)_$direction") do post
    w, Λ = get_state(post), get_time(post)
    P̄ = sum(∫(∂Ψ∂Fm ∘ (F(Λ) ∘ ∇(w)'))dΩm) + sum(∫(∂Ψ∂Fp ∘ (F(Λ) ∘ ∇(w)'))dΩp)
    (; λ=λ(Λ), P̄, gradw=sum(∫(∇(w)')dΩ), wmax=maximum(abs, get_free_dof_values(w)))
  end
  solve!(problem; stepping=LoadStepping(nsteps=nsteps), post)
  h = get_history(post)
  k = direction == :along ? 2 : 1
  (; P=[P[k, k] for P in h.P̄], P̄=h.P̄[end], gradw=h.gradw[end], wmax=h.wmax[end], F̄=F̄(1.0))
end

# ## Homogeneous cell: disks of the matrix material
_, ∂Ψ∂F, _ = matrix()
for d in (:along, :across)
  r = stretch_cell("chains", d, matrix)
  err = norm(r.P̄ - ∂Ψ∂F(r.F̄)) / norm(∂Ψ∂F(r.F̄))
  @printf("homogeneous cell, %-6s: |w|max = %.1e, relative error of P̄ = %.1e\n", d, r.wmax, err)
  @assert r.wmax < 1e-8
  @assert err < 1e-8
end

# ## Stiff disks: periodicity, isotropy of the random cell, anisotropy of the chains
results = Dict((name, d) => stretch_cell(name, d, stiff) for name in ("chains", "random"), d in (:along, :across))
for ((name, d), r) in sort(collect(results))
  @printf("%-6s %-6s: P at λ = 1.2 = %.4f, |mean ∇w| = %.1e\n", name, d, r.P[end], norm(r.gradw))
  @assert norm(r.gradw) < 1e-10
end
ratio(name) = results[name, :along].P[end] / results[name, :across].P[end]
@printf("ratio along/across: chains %.3f, random %.4f\n", ratio("chains"), ratio("random"))
@assert abs(ratio("random") - 1) < 0.01
@assert ratio("chains") > 1.15
FAST || @assert abs(ratio("chains") - 1.23) < 0.01
