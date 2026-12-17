# One-off run behind docs/src/assets/fracture_plate.gif and data/reference/fracture_plate_fine.csv (fracture tutorial).
#
# Not run by the test suite or the documentation build. It is the tutorial fracture_plate.jl on the finer mesh
# (h = 0.5 mm, l = 1 mm; about ten minutes with 4 threads) that also writes the crack field every 8 passes, so that the
# animation shows the cracks growing inside a load step. From the repository root:
#
#   julia --project=. data/models/notched_plate.jl 0.5
#   julia -t 4 --project=. docs/animations/fracture_plate_frames.jl results/fracture_frames
#   python3 docs/animations/fracture_plate.py results/fracture_frames docs/src/assets/fracture_plate.gif
#
# It writes in the given folder: coords.bin (vertex coordinates of every triangle of the plate, Float32), frames.bin
# (the crack field at those vertices, one block per frame, Float32), frames.txt (pin displacement and force of every
# frame) and curve.csv (one row per load step), which is copied to data/reference/fracture_plate_fine.csv.
using Gridap, GridapGmsh, HyperFEM, HyperFEMKernels, Printf
using Gridap.FESpaces: zero_free_values

out = isempty(ARGS) ? "results/fracture_frames" : ARGS[1]
mkpath(out)
model = GmshDiscreteModel(joinpath(@__DIR__, "..", "..", "data", "models", "notched_plate_h0.5.msh"))
Ω = Triangulation(model)
Ωs, Ωp = Triangulation(model, tags="plate"), Triangulation(model, tags="pins")
dΩs, dΩp = Measure(Ωs, 2), Measure(Ωp, 2)

E, ν, Gc, l = 5982.0, 0.22, 2.28, 1.0
Ψ, ∂Ψ∂F, ∂Ψ∂FF = LinearElasticity2D(λ=E * ν / (1 - ν^2), μ=E / (2(1 + ν)))()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
g(d) = (1 - d)^2 + 1e-6
stiff = 100.0

ū = 1.2
reffeu, reffed = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), ReferenceFE(lagrangian, Float64, 1)
bcu = BoundaryConditions(BoundaryCondition("pin_bottom", [0.0, 0.0]),
                         BoundaryCondition("pin_top", [0.0, ū], Λ -> Λ; mask=(false, true)))
Vu = TestFESpace(Ω, reffeu, bcu, conformity=:H1)
Uu⁺, Uu⁻ = TrialFESpace(Vu, bcu), TrialFESpace(Vu, bcu)
u⁺, u⁻ = FEFunction(Uu⁺, zero_free_values(Uu⁺)), FEFunction(Uu⁻, zero_free_values(Uu⁻))
Vd = TestFESpace(Ωs, reffed, conformity=:H1)
Ud⁺, Ud⁻ = TrialFESpace(Vd), TrialFESpace(Vd)
d⁺, d⁻ = FEFunction(Ud⁺, zero_free_values(Ud⁺)), FEFunction(Ud⁻, zero_free_values(Ud⁻))

H = KernelState(0.0, dΩs)
ℋ = Operation(max)(H, Ψ ∘ (F ∘ ∇(u⁺)'))
res_u(τ) = (u, v) -> ∫((g ∘ d⁺) * (∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩs + ∫(stiff * (∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)'))))dΩp
jac_u(τ) = (u, Δu, v) -> ∫((g ∘ d⁺) * (∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)')))dΩs +
                         ∫(stiff * (∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(Δu)')))dΩp
res_d(τ) = (d, w) -> ∫(Gc * l * (∇(d) ⋅ ∇(w)) + (Gc / l) * (d * w) - 2.0 * (ℋ * ((1 - d) * w)))dΩs
jac_d(τ) = (d, Δd, w) -> ∫(Gc * l * (∇(Δd) ⋅ ∇(w)) + (Gc / l) * (Δd * w) + 2.0 * (ℋ * (Δd * w)))dΩs
newton() = NewtonRaphson(LUSolver(); maxiter=5, atol=1e-8, rtol=1e-8, verbose=0)
m_u = StaticNonlinearModel(res_u, jac_u, Uu⁺, Vu, bcu; nls=newton(), xh=u⁺, backend=:compiled)
m_d = StaticNonlinearModel(res_d, jac_d, Ud⁺, Vd, NothingBC(); nls=newton(), xh=d⁺, backend=:compiled)
problem = StaggeredModel((m_u, m_d), (u⁺, d⁺), (u⁻, d⁻))

w = interpolate_everywhere(x -> VectorValue(0.0, x[2] > 60.0 ? 1.0 : 0.0), TestFESpace(Ω, reffeu, conformity=:H1))
force() = sum(∫((g ∘ d⁺) * (∇(w)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u⁺)'))))dΩs) + sum(∫(stiff * (∇(w)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u⁺)'))))dΩp)

open(joinpath(out, "coords.bin"), "w") do io
  for c in get_cell_coordinates(Ωs), x in c
    write(io, Float32(x[1]), Float32(x[2]))
  end
end
frames, flog = open(joinpath(out, "frames.bin"), "w"), open(joinpath(out, "frames.txt"), "w")
function frame(u)
  for c in get_cell_dof_values(d⁺), v in c
    write(frames, Float32(v))
  end
  println(flog, u, " ", force())
end
curve = open(joinpath(out, "curve.csv"), "w")
println(curve, "step,displacement_mm,force_N,passes,dmax")
upin, step = Ref(0.0), Ref(0)
presolver(τ, Δτ) = (upin[] = ū * (τ + Δτ))
on_substep(k, errors) = (k > 1 && k % 8 == 0 && frame(upin[]))
function on_step(τ, Δτ, passes)
  update_state!((h, ψ) -> (true, max(h, ψ)), H, Ψ ∘ (F ∘ ∇(u⁺)'))
  step[] += 1
  @printf(curve, "%d,%.6f,%.6f,%d,%.4f\n", step[], ū * τ, force(), passes, maximum(get_free_dof_values(d⁺)))
  flush(curve)
  frame(ū * τ)
end
inner = (stepping=LoadStepping(nsteps=1, maxbisec=0),)
solve!(problem; stepping=StaggeredStepping(nsteps=60, max_substeps=500, coupling_tol=1e-3, maxbisec=0),
       kargsolve=(inner, inner), presolver, on_substep, on_step, verbose=false)
close(frames); close(flog); close(curve)
