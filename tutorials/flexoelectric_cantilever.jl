# # Bending a soft beam with flexoelectricity
#
# A thin beam of soft dielectric is clamped at one end and carries an electrode on each face. A voltage between the
# electrodes makes a uniform electric field across the thickness. Electrostriction alone squeezes the beam and
# lengthens it, equally at the top and the bottom, so the beam does not bend. Flexoelectricity couples the electric
# field with strain gradients: with it, the same field bends the beam. We compute how the deflection of the free end
# grows with the voltage, at large deformations.
#
#md # ![The beam, its electrodes and the clamped end](../assets/flexoelectric_cantilever_problem.svg)
#nb # ![The beam, its electrodes and the clamped end](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/flexoelectric_cantilever_problem.svg)
#
# You will use: three fields in one problem, a micro-deformation as an extra unknown (`Kinematics(Micromorphic, Solid)`),
# a flexoelectric model (`FlexoElectroModel`) and the weak form of a three-field problem, written integral by integral.
#
# ## The problem
# **Why a micro-deformation.** Flexoelectricity adds to the energy a term with the gradient of ``\boldsymbol F``, that
# is, second derivatives of ``\boldsymbol u``. Standard (``C^0``) finite elements cannot represent them. The
# micromorphic approach of Ortigosa, Martínez-Frutos and Gil (*CMAME* 401, 115604, 2022) adds a new unknown, the
# micro-deformation ``\bar{\boldsymbol F}``, ties it to ``\boldsymbol F`` with a penalty, and uses its first gradient
# ``\mathbb G = \nabla_0 \bar{\boldsymbol F}`` in place of the gradient of ``\boldsymbol F``.
#
# **Energy.** The unknowns are the displacement ``\boldsymbol u``, the electric potential ``\varphi`` and
# ``\boldsymbol\chi = \bar{\boldsymbol F} - \boldsymbol I``, with ``\boldsymbol F = \boldsymbol I + \nabla_0\boldsymbol u`` and
# ``\boldsymbol E_0 = -\nabla_0\varphi``. The energy per unit reference area is
# ```math
# \Psi = \Psi_{em}(\boldsymbol F, \boldsymbol E_0)
#   + \frac{\kappa}{2}\,\big|\boldsymbol F - \bar{\boldsymbol F}\big|^2
#   + \frac{\mu\ell^2}{2}\,\mathbb G \,⋮\, \mathbb G
#   + \nu\, \big(\bar{\boldsymbol F}^{-T}\boldsymbol E_0\big) \cdot \operatorname{Div}\bar{\boldsymbol F} ,
# ```
# with ``\Psi_{em}`` a Mooney–Rivlin solid plus an ideal dielectric, as in tutorial 3. The second term keeps
# ``\bar{\boldsymbol F}`` close to ``\boldsymbol F``; the third penalises its gradient, with the length scale ``\ell``;
# the last is the flexoelectric coupling, linear in the field and in the gradient, with coefficient ``\nu``.
#
# **Equilibrium.** ``R = 0`` for all test functions ``(\boldsymbol v, \delta\varphi, \delta\boldsymbol\chi)``
# (subscripts are derivatives of ``\Psi``; ``\delta\mathbb G = \nabla_0\delta\boldsymbol\chi``):
# ```math
# R = \int_\Omega \Big( \nabla_0 \boldsymbol v : \Psi_{\boldsymbol F} - \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E}
#   + \delta\boldsymbol\chi : \Psi_{\bar{\boldsymbol F}} + \delta\mathbb G \,⋮\, \Psi_{\mathbb G} \Big) \,\mathrm dA .
# ```
# **Tangent.** Newton's method needs the derivative of ``R`` along ``(\Delta\boldsymbol u, \Delta\varphi, \Delta\boldsymbol\chi)``.
# The energy depends on ``\mathbb G`` only through ``\mathbb G ⋮ \mathbb G`` and, linearly, through
# ``\boldsymbol g = \operatorname{Div}\bar{\boldsymbol F}`` (``g_i = \mathbb G_{iJJ}``), so its second derivatives in ``\mathbb G``
# are short: ``\Psi_{\mathbb G\mathbb G} = \mu\ell^2`` (a number), and the cross terms with ``\boldsymbol E_0`` and
# ``\bar{\boldsymbol F}`` act on ``\delta\boldsymbol g`` and ``\Delta\boldsymbol g``, the divergences of ``\delta\boldsymbol\chi``
# and ``\Delta\boldsymbol\chi``. Block by block:
# ```math
# \begin{aligned}
# K = {} & \int_\Omega \Big( \nabla_0 \boldsymbol v : \Psi_{\boldsymbol F\boldsymbol F} : \nabla_0 \Delta\boldsymbol u
#   + \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol E}\, \nabla_0 \Delta\varphi
#   - \nabla_0 \Delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol F} : \nabla_0 \boldsymbol v
#   - \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol F} : \nabla_0 \Delta\boldsymbol u \Big) \mathrm dA \\
# & + \int_\Omega \Big( \delta\boldsymbol\chi : \Psi_{\bar{\boldsymbol F}\boldsymbol F} : \nabla_0 \Delta\boldsymbol u
#   + \Delta\boldsymbol\chi : \Psi_{\bar{\boldsymbol F}\boldsymbol F} : \nabla_0 \boldsymbol v
#   + \delta\boldsymbol\chi : \Psi_{\bar{\boldsymbol F}\bar{\boldsymbol F}} : \Delta\boldsymbol\chi
#   + \delta\boldsymbol\chi : \Psi_{\bar{\boldsymbol F}\boldsymbol g}\, \Delta\boldsymbol g
#   + \Delta\boldsymbol\chi : \Psi_{\bar{\boldsymbol F}\boldsymbol g}\, \delta\boldsymbol g
#   + \mu\ell^2\, \delta\mathbb G ⋮ \Delta\mathbb G \Big) \mathrm dA \\
# & - \int_\Omega \Big( \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E\bar{\boldsymbol F}} : \Delta\boldsymbol\chi
#   + \nabla_0 \Delta\varphi \cdot \Psi_{\boldsymbol E\bar{\boldsymbol F}} : \delta\boldsymbol\chi
#   + \nabla_0 \delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol g}\, \Delta\boldsymbol g
#   + \nabla_0 \Delta\varphi \cdot \Psi_{\boldsymbol E\boldsymbol g}\, \delta\boldsymbol g \Big) \mathrm dA .
# \end{aligned}
# ```
# The first line is the tangent of the dielectric plate of tutorial 3; the second couples ``\bar{\boldsymbol F}`` with
# ``\boldsymbol F`` and with itself; the third is the flexoelectric coupling between ``\varphi`` and ``\bar{\boldsymbol F}``.
# The clamped end has ``\boldsymbol u = \boldsymbol 0``; ``\varphi = 0`` on the bottom face and ``\varphi = \Lambda V_0``
# on the top face, with ``\Lambda`` from 0 to 1. ``\boldsymbol\chi`` has no boundary conditions.
#
# **Units.** N, mm and kV: stresses in N/mm² (MPa), fields in kV/mm and permittivities in N/kV², where the vacuum
# permittivity is ``\varepsilon_0 = 8.854 \times 10^{-6}`` N/kV².
#
# ## 1. Mesh
# A beam of 2 × 0.1 mm, in plane strain, with 40 × 4 quadrilaterals.
using Gridap
using HyperFEM
using HyperFEMKernels

L, H = 2.0, 0.1
model = CartesianDiscreteModel((0, L, 0, H), (40, 4))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "clamped", CartesianTags.edge0Y⁺)
add_tag_from_tags!(labels, "bottom", CartesianTags.edgeX0⁺)
add_tag_from_tags!(labels, "top", CartesianTags.edgeX1⁺)
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)

# ## 2. Material model
# `FlexoElectroModel` adds the last three terms of ``\Psi`` to any electro-mechanical model. The material values are
# those of Ortigosa et al., except the flexoelectric coefficient, ten times larger to make the bending clearly
# visible: ``\nu = \varepsilon_0\,\ell\,\bar\nu`` with ``\bar\nu = 10`` kV/mm. The penalty ``\kappa`` and the modulus of the
# gradient term ``\mu`` take the shear modulus of the solid.
#
# Calling the model gives ``\Psi`` and its derivatives as functions of ``(\boldsymbol F, \boldsymbol E_0, \bar{\boldsymbol F},
# \mathbb G)``, gathered in a named tuple: `DΨ.∂Ψ∂F` is ``\Psi_{\boldsymbol F}``, `DΨ.∂Ψ∂Fbarg` is
# ``\Psi_{\bar{\boldsymbol F}\boldsymbol g}``, and so on. Each unknown has its kinematics: `Mechano` gives ``\boldsymbol F``
# from ``\nabla_0\boldsymbol u``, `Electro` gives ``\boldsymbol E_0`` from ``\nabla_0\varphi`` and `Micromorphic` gives
# ``\bar{\boldsymbol F} = \boldsymbol I + \boldsymbol\chi`` from ``\boldsymbol\chi`` and ``\mathbb G`` from ``\nabla_0\boldsymbol\chi``.
μ1, μ2, λ = 9.84e-3, 9.84e-3, 30e-3
ε0, εr = 8.854e-6, 4.8
ℓ, νbar = 0.03, 10.0
material = FlexoElectroModel(mechano=MooneyRivlin2D(λ=λ, μ1=μ1, μ2=μ2), electro=IdealDielectric2D(ε=εr * ε0),
                             κ=μ1 + μ2, μ=μ1 + μ2, ℓ=ℓ, ν=ε0 * ℓ * νbar)
DΨ = material()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
E = get_Kinematics(Kinematics(Electro, Solid))
Fbar, 𝔾 = get_Kinematics(Kinematics(Micromorphic, Solid))

# ## 3. Boundary conditions and finite element spaces
# One set of conditions per field; `NothingBC` for ``\boldsymbol\chi``, which is free. Biquadratic elements for
# ``\boldsymbol u`` and ``\varphi`` and bilinear ones for ``\boldsymbol\chi``, a 2 × 2 tensor field
# (`TensorValue{2,2,Float64,4}`).
V0 = 1.0
bcu = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0]))
bcφ = BoundaryConditions(BoundaryCondition("bottom", 0.0),
                         BoundaryCondition("top", V0, EvolutionFunctions.ramp()))
bcχ = NothingBC()
bcs = MultiFieldBC([bcu, bcφ, bcχ])

Vu = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bcu, conformity=:H1)
Vφ = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bcφ, conformity=:H1)
Vχ = TestFESpace(Ω, ReferenceFE(lagrangian, TensorValue{2,2,Float64,4}, 1), bcχ, conformity=:H1)
V = MultiFieldFESpace([Vu, Vφ, Vχ])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vφ, bcφ, 0.0), TrialFESpace(Vχ, bcχ, 0.0)])

# ## 4. Solve
# ``R`` and ``K`` as above. `state` evaluates the four arguments of the derivatives at the current fields; `div𝔾`
# gives ``\boldsymbol g`` from ``\mathbb G``, contracting its last two indices with the identity. `⊙` contracts two
# tensors of the same order (``:`` or ``⋮``), `⋅` a vector with a vector or a matrix, and `⋅²` the last two indices of a
# higher-order tensor with a matrix.
I2 = one(TensorValue{2,2,Float64})
div𝔾(G) = G ⋅² I2
state(u, φ, χ) = (F ∘ ∇(u)', E ∘ ∇(φ), Fbar ∘ χ, 𝔾 ∘ ∇(χ))
res(Λ) = ((u, φ, χ), (v, δφ, δχ)) -> begin
  s = state(u, φ, χ)
  ∫(∇(v)' ⊙ (DΨ.∂Ψ∂F ∘ s) - ∇(δφ) ⋅ (DΨ.∂Ψ∂E ∘ s) + δχ ⊙ (DΨ.∂Ψ∂Fbar ∘ s) + (𝔾 ∘ ∇(δχ)) ⊙ (DΨ.∂Ψ∂𝔾 ∘ s))dΩ
end
jac(Λ) = ((u, φ, χ), (Δu, Δφ, Δχ), (v, δφ, δχ)) -> begin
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
problem = StaticNonlinearModel(res, jac, U, V, bcs; backend=:compiled)

# After every increment: the voltage and the vertical displacement of the free end, at mid-thickness. Ten increments
# of the voltage, up to 1 kV (a field of 10 kV/mm).
tip = Point(L, H / 2)
post = PostProcessor(problem; filepath="results/flexoelectric_cantilever", name="cantilever") do post
  uh, φh, χh = get_state(post)
  write_step(post, Ω, "u" => uh, "φ" => φh)
  (; voltage=get_time(post) * V0, deflection=uh(tip)[2])
end
solve!(problem; stepping=LoadStepping(nsteps=10), ProjectDirichlet=true, post)

# ## 5. Results
# Open `results/flexoelectric_cantilever/cantilever.pvd` in ParaView and warp the mesh by `u` to see the beam curl
# upwards, towards the electrode at the higher potential.
#
#md # ![The beam bending as the voltage rises, coloured by the electric potential](../assets/flexoelectric_cantilever.gif)
#nb # ![The beam bending as the voltage rises, coloured by the electric potential](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/flexoelectric_cantilever.gif)
#
history = get_history(post)
for (v, d) in zip(history.voltage, history.deflection)
  println("V = ", round(v, digits=2), " kV   deflection / L = ", round(d / L, digits=4))
end

#md # ![Deflection of the free end against the voltage](../assets/flexoelectric_cantilever_curve.svg)
#nb # ![Deflection of the free end against the voltage](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/flexoelectric_cantilever_curve.svg)
#
# At 1 kV the free end rises by 38 % of the length. At small voltages the deflection is proportional to the voltage:
# twice the voltage, twice the deflection. This is the mark of flexoelectricity, linear in the field; the bending of
# the dielectric plate of tutorial 3 grew as the square of the voltage. At larger voltages the curve rises slightly
# above the straight line: the beam is now strongly curved, and the problem is no longer linear in the voltage.
#
# ## Try it yourself
# - Switch off flexoelectricity, `νbar = 0.0`: the beam gets thinner and longer, but its end does not rise.
# - Reverse the voltage, `V0 = -1.0`: the beam bends downwards, by the same amount.
# - Change the length scale, `ℓ = 0.015` or `ℓ = 0.06`, keeping ``\bar\nu``, and compare the deflection.
