# # A magnetic soft beam in a field
#
# An ultra-soft beam filled with hard-magnetic particles is magnetised along its length and clamped at one end. A field
# across the beam pulls its magnetisation round, as a compass needle, and the beam bends towards the field. We follow
# the free end as the field grows, in the setting of a published study (Perez-Garcia et al., Adv. Mater. 2025).
#
#md # ![The magnetised beam and the applied field](../assets/magnetic_beam_problem.svg)
#nb # ![The magnetised beam and the applied field](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/magnetic_beam_problem.svg)
#
# You will use: a 2D mesh from Gmsh, and a magnetic load written by hand and evaluated at the state of the previous
# increment (`xh⁻` of `StaticNonlinearModel`).
#
# ## The problem
# The beam, ``L = 50`` mm by ``t = 2`` mm, is in plane strain. Its magnetisation has the direction ``\boldsymbol N`` in the
# reference configuration and turns with the material, by the rotation ``\boldsymbol R = \boldsymbol F\boldsymbol U^{-1}``
# (``\boldsymbol U^2 = \boldsymbol F^T\boldsymbol F``). The applied field ``\Lambda\boldsymbol B_a`` is uniform. The magnetic energy
# and its stress, with ``\boldsymbol U^{-1}`` held fixed, are
# ```math
# \Psi_{\mathrm{mag}} = -\frac{\alpha_r}{\mu_0}\,\boldsymbol B_a\cdot\boldsymbol R\boldsymbol N , \qquad
# \boldsymbol P_{\mathrm{mag}} = -\frac{\alpha_r}{\mu_0}\,\boldsymbol B_a\otimes\boldsymbol U^{-1}\boldsymbol N ,
# ```
# with ``\alpha_r`` the remanent magnetisation and, as in the study's script, ``\boldsymbol B_a`` equal to ``\mu_0`` times the
# applied flux density (so ``\alpha_r B_a/\mu_0`` is magnetisation times flux density, a stress). The matrix is a soft silicone, a Mooney–Rivlin energy plus a transversely
# isotropic one along ``\boldsymbol N`` (``\Psi(\boldsymbol F, \boldsymbol N)``, as the fibres of tutorial 6). The magnetic stress is
# taken at the displacement of the previous increment, ``\boldsymbol u^-``: within an increment it is a given load, and
# the tangent is the elastic one,
# ```math
# \int_\Omega \nabla_0\boldsymbol v : \Psi_{\boldsymbol F} \,\mathrm dA
# + \Lambda\int_\Omega \boldsymbol P_{\mathrm{mag}}(\boldsymbol F^-) : \nabla_0\boldsymbol v \,\mathrm dA = 0 , \qquad
# \int_\Omega \nabla_0\boldsymbol v : \Psi_{\boldsymbol F\boldsymbol F} : \nabla_0\Delta\boldsymbol u \,\mathrm dA .
# ```
# The result then depends slightly on the size of the increments. The beam is clamped on the first 2.5 mm of its lower
# face, and its left end cannot move along ``x``.
#
# ## 1. Mesh
# The mesh of the study, made with Gmsh; its physical groups become tags. We use only the beam (`"Beam"`).
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "Short_magnet.msh"))
Ω = Triangulation(model, tags=["Beam"])
dΩ = Measure(Ω, 2)

# ## 2. Material model
# The 2D models fitted in the study (Pa). `invU` and `Pmag` are evaluated at the quadrature points: they read only
# their arguments and `const` globals.
material = NonlinearMooneyRivlin2D(λ=(10.0 + 12480.64495232286) * 1e2, μ1=10.0e3, μ2=12480.64495232286, α1=1.0, α2=2.0) +
           TransverseIsotropy2D(μ=5195.545287237134, α1=0.2602717127043121, α2=2.0)
Ψ, ∂Ψ∂F, ∂Ψ∂FF = material()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
const μ0, αr = 4π * 1e-7, 10e-3 / (4π * 1e-7)       # H/m, A/m (10 mT / μ0)
invU(F) = TensorValue(inv(sqrt(get_array(F)' * get_array(F) + 1e-12 * get_array(I2D))))
Pmag(F, N, Ba) = (-αr / μ0) * (Ba ⊗ (invU(F) * N))

# ## 3. Boundary conditions and finite element spaces
# Two FE functions hold the state ``\boldsymbol u`` and the state of the previous increment ``\boldsymbol u^-``; the model
# updates both. ``\boldsymbol N`` and ``\boldsymbol B_a`` are fields, as the fibres of tutorial 6; ``B_a = 80\cdot10^{-9}`` is a flux
# density of 64 mT.
bcs = BoundaryConditions(BoundaryCondition("Fixed_Solid", [0.0, 0.0]),
                         BoundaryCondition("Fixed_Solid_x", [0.0, 0.0]; mask=(true, false)))
reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
U, U⁻ = TrialFESpace(V, bcs), TrialFESpace(V, bcs)
uh, uh⁻ = FEFunction(U, zeros(num_free_dofs(U))), FEFunction(U⁻, zeros(num_free_dofs(U⁻)))
VN = TestFESpace(Ω, reffe)
Nh = interpolate_everywhere(VectorValue(1.0, 0.0), VN)
Bah = interpolate_everywhere(VectorValue(0.0, -80.0e-9), VN)

# ## 4. Solve
# The elastic integrals take ``\boldsymbol N`` after ``\boldsymbol F``; the magnetic one reads `uh⁻`, which the model passes
# as `xh⁻`. The beam is so soft that the first increment needs more than the 10 Newton iterations of the default
# solver: we allow 20, with the tolerances of E08.
res(Λ) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)', Nh)))dΩ + Λ * ∫((Pmag ∘ (F ∘ ∇(uh⁻)', Nh, Bah)) ⊙ ∇(v)')dΩ
jac(Λ) = (u, Δu, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)', Nh)) ⋅² ∇(Δu)'))dΩ
nls = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-10, rtol=1e-8)
problem = StaticNonlinearModel(res, jac, U, V, bcs; nls, xh=uh, xh⁻=uh⁻, backend=:compiled)

# After every increment: the applied field (mT) and the displacement (mm) of the middle of the free end, ``(L, 0)``.
# Twenty increments, as in the study; the first ones need many Newton iterations, the beam is so soft.
post = PostProcessor(problem; filepath="results/magnetic_beam", name="beam") do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh)
  (; field=get_time(post) * 80.0e-6 / μ0, tip=1e3 * uh(Point(0.05, 0.0)))
end
solve!(problem; stepping=LoadStepping(nsteps=20), post)

# ## 5. Results
# Open `results/magnetic_beam/beam.pvd` in ParaView to see the beam curl towards the field.
#
#md # ![Displacement of the free end against the field](../assets/magnetic_beam_result.svg)
#nb # ![Displacement of the free end against the field](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/magnetic_beam_result.svg)
#
# At 64 mT the free end has dropped by 42.9 mm and moved 34.3 mm towards the clamp: it points almost along the field.
# The validation example E08 solves the same case (mesh, model, increments); its displacement field agrees with the
# script of the study to 4e-8 (norm of the nodal values), and it records the free end at ``(-34.301, -42.899)`` mm.
history = get_history(post)
for (b, w) in zip(history.field, history.tip)
  println("B = ", round(b, digits=1), " mT   tip displacement = ", round.(Tuple(w), digits=3), " mm")
end
@assert maximum(abs.(Tuple(history.tip[end]) .- (-34.301, -42.899))) < 0.01

# ## Try it yourself
# - Take forty increments, `nsteps=40`: the tip moves by about 1 µm, so with twenty increments the lag of the
#   magnetic load is already negligible (the `@assert` still passes).
# - Reverse the field, `VectorValue(0.0, 80.0e-9)` (and remove the `@assert`): the beam curls upwards, a little less,
#   to (−33.6, 42.3) mm, because the clamp is on the lower face only.
#md # - Validation example [E08](E08_MagnetoMechanical_beam.md): the same beam, with physical checks and the comparison
#md #   with the script of the study.
#nb # - Validation example [E08](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E08_MagnetoMechanical_beam/):
#nb #   the same beam, with physical checks and the comparison with the script of the study.
