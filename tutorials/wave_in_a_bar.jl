# # A pressure wave in a bar
#
# A short pressure pulse hits one end of a long bar. A compression wave runs along the bar at the speed of sound of
# the material, reflects at the free far end and throws that end forward. We follow the wave with explicit time
# integration and measure its speed.
#
#md # ![The bar, the pressure pulse on its left end and the rollers on its sides](../assets/wave_in_a_bar_problem.svg)
#nb # ![The bar, the pressure pulse on its left end and the rollers on its sides](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/wave_in_a_bar_problem.svg)
#
# You will use: the explicit scheme `CentralDifference` with a lumped (diagonal) mass (`mass_lumping=true`), the
# critical time step, and a traction that changes in time.
#
# ## The problem
# Find the displacement ``\boldsymbol u(\boldsymbol X, t)`` of the bar ``\Omega = (0,L)\times(0,W)\times(0,H)``, at
# rest at ``t = 0``, such that
# ```math
# \int_\Omega \rho\,\ddot{\boldsymbol u}\cdot\boldsymbol v \,\mathrm dV
# + \int_\Omega \nabla_0 \boldsymbol v : \frac{\partial\Psi}{\partial\boldsymbol F} \,\mathrm dV
# - \int_{\Gamma_0} \sigma_0\, p(t)\, \boldsymbol e_x\cdot\boldsymbol v \,\mathrm dA = 0
# \quad \text{for all } \boldsymbol v , \qquad p(t) = \sin^2(\pi t / t_p) \ \text{ for } t \le t_p , \ 0 \text{ after,}
# ```
# with the neo-Hookean material of tutorial 2. The pulse acts on the end ``\Gamma_0`` (``X = 0``), the end ``X = L``
# is free and the four sides are rollers (``u_y = u_z = 0``). The bar cannot contract sideways, so its stiffness is
# ``\lambda + 2\mu`` instead of Young's modulus ``E``, and the wave travels at ``c = \sqrt{(\lambda + 2\mu)/\rho}``.
# Reflected at the free end, the pulse moves that end by ``u_L^\infty = \sigma_0 t_p/(\rho c)``, half of it at
# ``t_{1/2} = L/c + t_p/2``. Central differences compute the internal forces at each step and divide by a diagonal
# mass, with no linear solve. They are stable for ``\Delta t \le 2/\omega_{\max}``, with ``\omega_{\max}`` the highest
# frequency of the mesh: ``\Delta t \le h/c`` for linear elements of length ``h`` with a lumped mass.
#
# ## 1. Mesh
# One element across the section: with the rollers the motion is one-dimensional.
using Gridap
using HyperFEM
using HyperFEMKernels
using LinearAlgebra

const L, W, H, N = 10.0, 1.0, 1.0, 100
model = CartesianDiscreteModel((0, L, 0, W, 0, H), (N, 1, 1))
labels = get_face_labeling(model)
add_tag_from_tags!(labels, "sides", [CartesianTags.faceX0Z⁺; CartesianTags.faceX1Z⁺;
                                     CartesianTags.faceXY0⁺; CartesianTags.faceXY1⁺])
add_tag_from_tags!(labels, "loaded", CartesianTags.face0YZ)
add_tag_from_tags!(labels, "far", CartesianTags.face1YZ)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)
dΓ0 = Measure(BoundaryTriangulation(model, tags="loaded"), 2)

# ## 2. Material model and weak form
# The pulse is 2 long (a fifth of the bar) and strains the bar by ``10^{-3}``. The time ``t`` of the step enters the
# traction through `p(t)`, a number for each step.
const λ, μ, ρ = 1.5, 1.0, 1.0
Ψ, ∂Ψ∂F, ∂Ψ∂FF = NeoHookean3D(λ=λ, μ=μ)()
F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
const c = sqrt((λ + 2μ) / ρ)                         # wave speed
const σ0, tp = 1e-3 * (λ + 2μ), 0.2 * L / c          # amplitude and duration of the pulse
const ex = VectorValue(1.0, 0.0, 0.0)
p(t) = 0 <= t <= tp ? sin(π * t / tp)^2 : 0.0
res(t) = (u, v) -> ∫(∇(v)' ⊙ (∂Ψ∂F ∘ (F ∘ ∇(u)')))dΩ - ∫((σ0 * p(t)) * (ex ⋅ v))dΓ0
jac(t) = (u, du, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FF ∘ (F ∘ ∇(u)')) ⋅² ∇(du)'))dΩ
mass(a, v) = ∫(ρ * (a ⋅ v))dΩ

# ## 3. Boundary conditions and finite element spaces
# The rollers fix only the components ``y`` and ``z`` (`mask`). Linear elements, the usual partner of a lumped mass.
bcs = BoundaryConditions(BoundaryCondition("sides", [0.0, 0.0, 0.0]; mask=(false, true, true)))
V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), bcs, conformity=:H1)
U = TrialFESpace(V, bcs, 0.0)

# ## 4. Solve
# `mass_lumping=true` replaces the mass matrix by the diagonal of its row sums. There is no Newton iteration: `nls`
# only silences the log of every step. After each step we record the mean displacement of the far end ``\Gamma_L``,
# ``\boldsymbol\ell\cdot\boldsymbol x`` with ``\ell_i = \int_{\Gamma_L} \boldsymbol N_i\cdot\boldsymbol e_x\,\mathrm dA/(WH)``
# assembled once, and a VTK frame every 20 steps. The step is 90 % of the critical one.
problem = TransientModel(res, jac, U, V, bcs; scheme=CentralDifference(), mass, mass_lumping=true,
                         nls=NewtonRaphson(LUSolver(); verbose=0), backend=:compiled)
dΓL = Measure(BoundaryTriangulation(model, tags="far"), 2)
ℓ = assemble_vector(v -> ∫((v ⋅ ex) / (W * H))dΓL, V)
post = PostProcessor(problem; filepath="results/wave_in_a_bar", name="bar", when=Every(20)) do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh)
  (; far=dot(ℓ, get_free_dof_values(uh)))
end
const h = L / N
solve!(problem; stepping=TimeStepping(Δt=0.9h / c, t_end=1.5L / c), post)

# ## 5. Results
# Open `results/wave_in_a_bar/bar.pvd` in ParaView to watch the pulse travel. The far end stays at rest until the
# wave arrives at ``t = L/c``, then moves forward by ``u_L^\infty``.
#
#md # ![Displacement of the far end against time, computed and exact](../assets/wave_in_a_bar_result.svg)
#nb # ![Displacement of the far end against time, computed and exact](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/wave_in_a_bar_result.svg)
#
# The speed of the wave from the instant ``t_{1/2}`` at which the far end reaches half of ``u_L^\infty`` (found
# between two steps by linear interpolation), and the final displacement.
history = get_history(post)
t, u = history.time, history.far
const uL∞ = σ0 * tp / (ρ * c)
k = findfirst(i -> u[i] < uL∞ / 2 <= u[i+1], 1:length(u)-1)
t½ = t[k] + (uL∞ / 2 - u[k]) * (t[k+1] - t[k]) / (u[k+1] - u[k])
c_measured = L / (t½ - tp / 2)
println("steps: ", length(t), "   Δt = ", 0.9h / c, "   h/c = ", h / c)
println("wave speed: measured ", c_measured, ", exact ", c, "   (difference ", 100 * (c_measured - c) / c, " %)")
println("far-end displacement: computed ", u[end], ", exact ", uL∞)
@assert abs(c_measured - c) < 0.005 * c

# ## Try it yourself
# - Take a step 10 % above the limit, `Δt=1.1h / c`: nothing stops the run, but the solution grows without bound near
#   the loaded end (see it in ParaView) and is `NaN` before the wave reaches the far end. `u` goes from 0 to `NaN`, so
#   the line `k = …` fails: there is no arrival to measure.
# - Take exactly the limit, `Δt=h / c`: in one dimension the errors of the lumped mass and of central differences
#   cancel, and the measured speed is within 0.02 % of ``c``.
# - Make the pulse 100 times stronger, `const σ0, tp = 0.1 * (λ + 2μ), 0.2 * L / c`: strains of 10 %, at which the
#   neo-Hookean material stiffens under compression. The measured speed is 1.4 % above ``c``, and the `@assert` fails.
