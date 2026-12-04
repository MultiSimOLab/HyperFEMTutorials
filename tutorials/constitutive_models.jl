# # Choosing and writing a constitutive model
#
# A constitutive model is the part of a simulation that knows the material: for a deformation gradient
# ``\boldsymbol F`` it gives the stored energy, the stress and the tangent. Here we use models without finite elements:
# we evaluate them in simple shear, write a model of our own and check its derivatives. The new model can then
# replace `NeoHookean3D` in any mechanical tutorial.
#
#md # ![A cube in simple shear](../assets/constitutive_models_problem.svg)
#nb # ![A cube in simple shear](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/constitutive_models_problem.svg)
#
# You will use: the models of HyperFEM (`NeoHookean3D`, `Yeoh3D`), a model of your own (a `struct` and a function that
# returns ``\Psi`` and its derivatives) and the tensors of Gridap (`TensorValue`, `⊗`, `⋅²`).
#
# ## The problem
# A hyperelastic material stores the energy ``\Psi(\boldsymbol F)`` per unit reference volume. The weak form of
# tutorial 2 needs its first two derivatives, the first Piola–Kirchhoff stress and the tangent:
# ```math
# \boldsymbol P = \frac{\partial\Psi}{\partial\boldsymbol F} , \qquad
# \mathbb A = \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} , \qquad
# \mathrm d\boldsymbol P = \mathbb A : \mathrm d\boldsymbol F .
# ```
# Our own model is the Gent model, whose chains cannot stretch beyond a limit ``J_m`` of ``I_1 - 3``. With
# ``I_1 = \boldsymbol F:\boldsymbol F``, ``J = \det\boldsymbol F``, ``\boldsymbol H = J\boldsymbol F^{-T}`` and ``g = 1 - (I_1-3)/J_m``,
# ```math
# \begin{aligned}
# \Psi &= -\frac{\mu J_m}{2}\ln g - \mu\ln J + \frac{\lambda}{2}(J-1)^2 , \qquad
# \boldsymbol P = \frac{\mu}{g}\boldsymbol F + \Psi_J\,\boldsymbol H , \qquad \Psi_J = -\frac{\mu}{J} + \lambda(J-1) , \\
# \mathbb A &= \frac{\mu}{g}\,\mathbb I + \frac{2\mu}{J_m g^2}\,\boldsymbol F\otimes\boldsymbol F
#   + \Big(\frac{\mu}{J^2} + \lambda\Big)\boldsymbol H\otimes\boldsymbol H + \Psi_J\,\frac{\partial\boldsymbol H}{\partial\boldsymbol F} .
# \end{aligned}
# ```
# In simple shear, ``\boldsymbol F = \boldsymbol I + \gamma\,\boldsymbol e_1\otimes\boldsymbol e_2``, the shear stress of a neo-Hookean
# material is ``P_{12} = \mu\gamma`` and that of the Gent model ``P_{12} = \mu\gamma/(1 - \gamma^2/J_m)``.
#
# ## 1. Calling a model
# A model is a struct with its parameters. Called with no arguments, it returns three plain functions of
# ``\boldsymbol F``: ``\Psi``, ``\boldsymbol P`` and ``\mathbb A``. Tensors are Gridap's: `e1 ⊗ e2` is the dyadic product.
using Gridap
using HyperFEM

material = NeoHookean3D(λ=100.0, μ=1.0)
Ψ, ∂Ψ∂F, ∂Ψ∂FF = material()
const e1, e2 = VectorValue(1.0, 0.0, 0.0), VectorValue(0.0, 1.0, 0.0)
shear(γ) = one(TensorValue{3,3,Float64}) + γ * (e1 ⊗ e2)
F = shear(0.5)
println("Ψ = ", Ψ(F), "   P₁₂ = ", ∂Ψ∂F(F)[1, 2], "   P = ", ∂Ψ∂F(F))

# ## 2. Writing your own model
# A struct with the parameters, a constructor with keywords, and a function that returns the three functions of
# ``\boldsymbol F``, written as in the formulas above. `𝕀3D` is the fourth-order identity ``\mathbb I`` and `×ᵢ⁴(F)` is
# ``\partial\boldsymbol H/\partial\boldsymbol F``. The three functions read only their argument and the parameters, so
# they compile to fast code. (HyperFEM has its own `Gent3D`, with another volumetric term: ours needs another name.)
struct MyGent3D <: Mechano
  λ::Float64
  μ::Float64
  Jm::Float64
end
MyGent3D(; λ, μ, Jm) = MyGent3D(λ, μ, Jm)

function (obj::MyGent3D)()
  λ, μ, Jm = obj.λ, obj.μ, obj.Jm
  J(F) = det(F)
  H(F) = det(F) * inv(F)'
  g(F) = 1.0 - (tr(F' ⋅ F) - 3.0) / Jm
  ΨJ(F) = -μ / J(F) + λ * (J(F) - 1.0)
  Ψ(F) = -μ * Jm / 2 * log(g(F)) - μ * log(J(F)) + λ / 2 * (J(F) - 1.0)^2
  ∂Ψ∂F(F) = μ / g(F) * F + ΨJ(F) * H(F)
  ∂Ψ∂FF(F) = μ / g(F) * 𝕀3D + 2μ / (Jm * g(F)^2) * (F ⊗ F) + (μ / J(F)^2 + λ) * (H(F) ⊗ H(F)) + ΨJ(F) * ×ᵢ⁴(F)
  return (Ψ, ∂Ψ∂F, ∂Ψ∂FF)
end

# ## 3. Three models in simple shear
# The shear stress for a range of ``\gamma``: one row per ``\gamma``, one column per model.
gent = MyGent3D(λ=100.0, μ=1.0, Jm=6.0)
models = (NeoHookean3D(λ=100.0, μ=1.0), Yeoh3D(λ=100.0, C10=0.5, C20=0.05, C30=0.001), gent)
γs = 0.0:0.25:2.0
P12 = [m()[2](shear(γ))[1, 2] for γ in γs, m in models]
println(rpad("γ", 6), join(rpad.(["neo-Hookean", "Yeoh", "Gent (ours)", "Gent, exact"], 13)))
for (i, γ) in enumerate(γs)
  println(rpad(γ, 6), join(rpad.(round.(P12[i, :], digits=5), 13)), round(γ / (1 - γ^2 / 6), digits=5))
end

# The three models agree for small ``\gamma`` (same shear modulus ``\mu = 1``) and part at large ``\gamma``: the Gent
# model stiffens fast as ``I_1 - 3 = \gamma^2`` approaches ``J_m = 6``.
#
#md # ![Shear stress against shear](../assets/constitutive_models_result.svg)
#nb # ![Shear stress against shear](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/constitutive_models_result.svg)
#
# ## 4. Checking the derivatives
# A mistake in ``\boldsymbol P`` gives wrong results; a mistake in ``\mathbb A`` slows Newton down or stops it from
# converging, and a small one can go unnoticed. Both are easy to check once, against central finite differences at a general ``\boldsymbol F`` in a
# general direction ``\mathrm d\boldsymbol F`` (the arguments of `TensorValue` go column by column).
Ψg, Pg, Ag = gent()
F = TensorValue(1.2, 0.1, 0.0, 0.3, 0.9, 0.1, 0.0, 0.2, 1.1)
dF = TensorValue(0.3, -0.2, 0.1, 0.5, 0.1, -0.4, 0.2, 0.3, -0.1)
h = 1e-6
error_P = abs(Pg(F) ⊙ dF - (Ψg(F + h * dF) - Ψg(F - h * dF)) / (2h)) / abs(Pg(F) ⊙ dF)
error_A = norm(Ag(F) ⋅² dF - (Pg(F + h * dF) - Pg(F - h * dF)) / (2h)) / norm(Ag(F) ⋅² dF)
println("relative error of P: ", error_P, "   of A: ", error_A)
@assert error_P < 1e-6 && error_A < 1e-6

# ## Try it yourself
# - Introduce a mistake in the tangent, `2μ` → `μ` in `∂Ψ∂FF`: the check fails (the error of ``\mathbb A``
#   is about 2e-3), while the stresses and the table do not change.
# - Take `Jm=1e4`: the Gent model becomes the neo-Hookean one, and the two columns agree to three digits.
# - Use your model in tutorial 2: copy the struct and its function there and replace `NeoHookean3D(λ=λ, μ=μ)` by
#   `MyGent3D(λ=λ, μ=μ, Jm=6.0)` (and remove the `@assert`, which uses the neo-Hookean curve).
#md # - Validation example [E19](E19_Constitutive_models.md): the catalogue of models, three homogeneous tests,
#md #   fibre models and more checks (objectivity, symmetry of the tangent).
#nb # - Validation example [E19](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E19_Constitutive_models/):
#nb #   the catalogue of models, three homogeneous tests, fibre models and more checks (objectivity, symmetry of the tangent).
