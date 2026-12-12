# # Frequency response of a cantilever
#
# The cantilever of tutorial 4, now loaded at its tip by a force that oscillates in time with a frequency ``\omega``.
# Instead of following the motion step by step we solve directly for its steady oscillation, one frequency at a
# time, and sweep the frequency across the first resonance of the beam.
#
#md # ![The cantilever and the oscillating force at its tip](../assets/harmonic_cantilever_problem.svg)
#nb # ![The cantilever and the oscillating force at its tip](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/harmonic_cantilever_problem.svg)
#
# You will use: complex-valued finite element spaces, a time-harmonic problem (`HarmonicModel`), a frequency sweep
# (`sweep!`) and complex fields in the VTK output (`complex_fields`).
#
# ## The problem
# A traction ``\boldsymbol t(t) = \mathrm{Re}(\hat{\boldsymbol t}\, e^{i\omega t})`` on the tip face makes the beam
# oscillate, once the transient has died out, at the same frequency: ``\boldsymbol u(\boldsymbol X, t) =
# \mathrm{Re}(\hat{\boldsymbol u}(\boldsymbol X)\, e^{i\omega t})``. The complex amplitude ``\hat{\boldsymbol u}``
# holds both the size of the motion (its modulus) and its delay with respect to the force (its phase). With small
# displacements (linear elasticity) and ``\ddot{\boldsymbol u} = \mathrm{Re}(-\omega^2 \hat{\boldsymbol u}\,
# e^{i\omega t})``, the equation of motion becomes a problem for ``\hat{\boldsymbol u}`` alone: find
# ``\hat{\boldsymbol u}``, zero on the clamped end ``x = 0``, such that
# ```math
# \int_\Omega \boldsymbol\sigma(\hat{\boldsymbol u}) : \boldsymbol\varepsilon(\boldsymbol v) \,\mathrm dV
# - \omega^2 \int_\Omega \rho\, \hat{\boldsymbol u}\cdot\boldsymbol v \,\mathrm dV
# = \int_{\Gamma_\mathrm{tip}} \hat{\boldsymbol t}\cdot\boldsymbol v \,\mathrm dA
# \quad \text{for all } \boldsymbol v ,
# \qquad
# \boldsymbol\sigma = (1 + i\eta)\left(\lambda\,\mathrm{tr}(\boldsymbol\varepsilon)\,\boldsymbol I
# + 2\mu\,\boldsymbol\varepsilon\right) ,
# ```
# with a vertical traction ``\hat{\boldsymbol t} = t_0\,\boldsymbol e_z``. The loss factor ``\eta`` makes the moduli
# complex: it is the simplest model of the damping of a material (the same at every frequency, which only makes sense
# in the frequency domain), and it keeps the amplitude finite at resonance. Beam theory gives the first natural
# frequency ``\omega_1`` (tutorial 4); near it the amplitude of the tip peaks, and the width of the peak, where the
# amplitude is ``1/\sqrt 2`` of its maximum, is ``\eta\,\omega_1``.
#
# ## 1. Mesh
# The beam of tutorial 4, and its tip face, where the traction acts.
using Gridap
using HyperFEM
using HyperFEMKernels

const L, W, H = 10.0, 1.0, 1.0
model = CartesianDiscreteModel((0, L, 0, W, 0, H), (20, 2, 2))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "clamped", CartesianTags.face0YZ⁺)
add_tag_from_tags!(labels, "tip", CartesianTags.face1YZ)
Ω = Triangulation(model)
dΩ = Measure(Ω, 4)                                  # quadrature of degree 4, for quadratic elements
Γ = BoundaryTriangulation(model, tags="tip")
dΓ = Measure(Γ, 4)

# ## 2. Material model and beam theory
# The material of tutorial 4 with a loss factor of 2 %, and the first natural frequency of beam theory. The stress
# of a strain at a point; `ε(u)` is the strain (symmetric gradient) of Gridap.
const λ, μ, ρ, η = 1.5, 1.0, 1.0, 0.02
const E = μ * (3λ + 2μ) / (λ + μ)
const ω₁ = 1.8751040687119611^2 * sqrt(E * (W * H^3 / 12) / (ρ * W * H * L^4))
σ(ε) = (1 + im * η) * (λ * tr(ε) * one(ε) + 2μ * ε)

# ## 3. Boundary conditions and complex finite element spaces
# The unknown is complex: the spaces store their values as `ComplexF64` (`vector_type`). The shape functions are
# the real quadratic ones of tutorial 4.
bcs = BoundaryConditions(BoundaryCondition("clamped", [0.0, 0.0, 0.0]))
reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, 2)
V = TestFESpace(Ω, reffe, bcs, conformity=:H1, vector_type=Vector{ComplexF64})
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# The forms are functions of the frequency: `a(ω)` returns the bilinear form and `l(ω)` the linear one, at that
# frequency. The forms are bilinear: nothing is conjugated. A real traction is in phase with ``\cos\omega t``; a
# complex one would shift its phase. It is small, so that the tip moves by about ``L/1000`` at resonance (the problem
# is linear: the response is proportional to it).
const t̂ = VectorValue(0.0, 0.0, 1.0e-7)
a(ω) = (u, v) -> ∫((σ ∘ ε(u)) ⊙ ε(v) - ω^2 * ρ * (u ⋅ v))dΩ
l(ω) = v -> ∫(t̂ ⋅ v)dΓ
problem = HarmonicModel(l, a, U, V, bcs; backend=:compiled)

# The first frequency builds the system and compiles the kernels; every other one only assembles it with the new
# value of ``\omega`` and factorises it. After each frequency the post-processor records the modulus and the phase
# of the mean vertical displacement of the tip face; the column `time` of its history holds the frequency.
const ez = VectorValue(0.0, 0.0, 1.0)
tip(uh) = sum(∫(uh ⋅ ez)dΓ) / (W * H)
post = PostProcessor(problem) do post
  z = tip(get_state(post))
  (; amplitude=abs(z), phase=angle(z))
end
sweep!(problem, range(0.9ω₁, 1.1ω₁; length=200); post)

# ## 5. Results
#md # ![Amplitude and phase of the tip against the frequency](../assets/harmonic_cantilever_result.svg)
#nb # ![Amplitude and phase of the tip against the frequency](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/harmonic_cantilever_result.svg)
#
# The resonance: the frequency of the largest amplitude, and the width of the peak, from the two frequencies where
# the amplitude crosses ``1/\sqrt 2`` of the maximum (found between two frequencies of the sweep by linear
# interpolation).
history = get_history(post)
ω, A, φ = history.time, history.amplitude, history.phase
k = argmax(A)
h = A[k] / sqrt(2)
i = findlast(<(h), A[1:k])                          # A[i] < h <= A[i+1], below the peak
j = k - 1 + findfirst(<(h), A[k:end])               # A[j-1] >= h > A[j], above it
ωa = ω[i] + (h - A[i]) * (ω[i+1] - ω[i]) / (A[i+1] - A[i])
ωb = ω[j-1] + (h - A[j-1]) * (ω[j] - ω[j-1]) / (A[j] - A[j-1])
println("peak at ω = ", ω[k], ", beam theory ω₁ = ", ω₁, "   (difference ", 100 * (ω[k] - ω₁) / ω₁, " %)")
println("width of the peak: ", (ωb - ωa) / ω₁, " ω₁   (η = ", η, ")")
@assert abs(ω[k] - ω₁) < 0.01 * ω₁
@assert abs((ωb - ωa) - η * ω₁) < 0.05 * η * ω₁

# The peak is 0.15 % below beam theory, which ignores shear and the 3D clamp; the frequencies of the sweep are
# 0.1 % apart. Below the resonance the tip moves with the force (phase near ``-\arctan\eta``, nearly 0, at low
# frequency); above it, against it (phase near ``-\pi``); at the resonance it lags by a quarter of a period.
println("phase below, at and above the peak: ", φ[1], ", ", φ[k], ", ", φ[end])
@assert φ[1] > -10η && φ[end] < -π + 10η && abs(φ[k] + π / 2) < 0.1

# The motion at the resonance, written as real part, imaginary part and modulus of the displacement. Open
# `results/harmonic_cantilever/peak_0000.vtu` in ParaView: the real part is the shape at ``t = 0`` (here almost
# straight), and minus the imaginary part the shape a quarter of a period later.
solve!(problem, ω[k])
writer = FieldWriter(Ω, "results/harmonic_cantilever/peak")
write_fields(writer, ω[k], complex_fields("u", get_state(problem))...)
close(writer)

# ## Try it yourself
# - Halve the loss factor: the peak doubles in height and halves in width.
# - Sweep `range(5.5ω₁, 6.5ω₁; length=200)` and remove the `@assert`s: the second bending mode peaks at about
#   ``6.0\,\omega_1``, with a width of about ``\eta`` times its frequency. Beam theory gives ``6.27\,\omega_1``: shear,
#   which it ignores, counts more in the shorter wave of the second mode.
# - Make the loss grow with the frequency, as a material with viscous damping (Kelvin–Voigt) does. With the loss of
#   the first resonance unchanged, its peak hardly changes, and higher modes are damped more:
#   ```julia
#   const τ = η / ω₁
#   σ(ε, ω) = (1 + im * ω * τ) * (λ * tr(ε) * one(ε) + 2μ * ε)
#   a(ω) = (u, v) -> ∫(((e -> σ(e, ω)) ∘ ε(u)) ⊙ ε(v) - ω^2 * ρ * (u ⋅ v))dΩ
#   ```
#md # - Validation example [E15](E15_Elastodynamics.md): the same beam in time, with several time schemes.
#nb # - Validation example [E15](https://multisimolab.github.io/HyperFEMTutorials/dev/tutorials/E15_Elastodynamics/):
#nb #   the same beam in time, with several time schemes.
