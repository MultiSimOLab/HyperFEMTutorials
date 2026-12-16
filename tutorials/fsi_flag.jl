# # Fluid–structure interaction: a flag behind a cylinder
#
# The channel of tutorials 10 and 11 with an elastic flag clamped behind the cylinder. The vortices shed by the
# cylinder make the flag swing, and the flag changes the channel the liquid flows through. Fluid, solid and the motion
# of the fluid mesh are solved together, as one system (a *monolithic* solution), and the oscillation is compared
# with the published values of the benchmark (Turek & Hron 2006, case FSI2).
#
#md # ![The flag and the vortices over one period](../assets/fsi_flag_vortices.gif)
#nb # ![The flag and the vortices over one period](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_vortices.gif)
#
#md # ![The channel, the cylinder and the flag](../assets/fsi_flag_problem.svg)
#nb # ![The channel, the cylinder and the flag](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_problem.svg)
#
# You will use: fields on different subdomains in one `TransientModel` (the pressure lives in the fluid only), a
# fluid written on a moving mesh (arbitrary Lagrangian–Eulerian, ALE), constitutive models inside a weak form
# written by hand, forces computed from the residual, and a derived field projected for output (`L2Projector`).
#
# ## The problem
# The unknowns are the displacement ``\boldsymbol u`` (of the flag and, in the fluid, of the mesh), the velocity
# ``\boldsymbol v`` (of the liquid and of the flag) and the pressure ``p`` of the liquid. Both ``\boldsymbol u`` and
# ``\boldsymbol v`` are continuous across the interface, so the liquid sticks to the flag and, with one test function
# ``\boldsymbol\varphi`` for the momentum of both, the forces on the two sides balance: neither condition is written.
# Everything is integrated on the undeformed mesh, with ``\boldsymbol F = \boldsymbol I + \nabla\boldsymbol u``,
# ``J = \det\boldsymbol F`` and ``\boldsymbol H = J\boldsymbol F^{-T}`` (in 2D ``\boldsymbol H`` is linear in ``\nabla\boldsymbol u``):
# ```math
# \begin{aligned}
# r = {} & \int_{\Omega_f} \rho_f J\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi
#   + \rho_f\,\nabla\boldsymbol v\,\boldsymbol H^T(\boldsymbol v - \partial_t\boldsymbol u)\cdot\boldsymbol\varphi
#   + J\boldsymbol\sigma\boldsymbol F^{-T} : \nabla\boldsymbol\varphi - q\,\nabla\boldsymbol v : \boldsymbol H
#   + a\,\boldsymbol P_m(\boldsymbol F) : \nabla\boldsymbol\psi \,\mathrm d\Omega \\
# & + \int_{\Omega_s} \rho_s\,\partial_t\boldsymbol v\cdot\boldsymbol\varphi + \boldsymbol P(\boldsymbol F) : \nabla\boldsymbol\varphi
#   + (\partial_t\boldsymbol u - \boldsymbol v)\cdot\boldsymbol\psi \,\mathrm d\Omega = 0 ,
# \end{aligned}
# ```
# with ``J\boldsymbol\sigma\boldsymbol F^{-T} = -p\boldsymbol H + \frac{\mu_f}{J}(\nabla\boldsymbol v\,\boldsymbol H^T + \boldsymbol H\,\nabla\boldsymbol v^T)\boldsymbol H``.
# The liquid is convected with its velocity relative to the mesh, ``\boldsymbol v - \partial_t\boldsymbol u``. In the fluid
# ``\boldsymbol u`` only moves the mesh, as a fictitious solid that resists distortion and cannot be squeezed flat (the
# third medium of tutorial 13, ``\boldsymbol P_m``), stiffer in the small elements (``a \propto 1/|K|``), which then
# follow the flag almost rigidly: a plain Laplace equation turns an element inside out before the flag reaches its
# full swing. ``a`` is tiny (``10^{-12}`` in the largest element), so that the mesh equation, which shares the test
# function ``\boldsymbol\psi`` with ``\partial_t\boldsymbol u = \boldsymbol v`` at the interface nodes, does not load the
# flag. The flag is a compressible neo-Hookean solid in plane strain with the shear modulus and Poisson's ratio of the
# benchmark (which uses the Saint-Venant–Kirchhoff model; at the bending strains of this case, 2 %, the two agree).
# Data of FSI2: ``\rho_f = 10^3``, ``\rho_s = 10^4`` kg/m³, ``\mu_f = 1`` Pa s, ``\mu_s = 0.5`` MPa, ``\nu_s = 0.4``, mean
# inflow velocity ``\bar U = 2U_m/3 = 1`` m/s (``Re = 100``), switched on smoothly during the first two seconds.
#
# ## 1. Mesh
# 6 153 triangles made with Gmsh (`data/models/turek_fsi.jl`): surfaces `fluid` and `solid`, with the same nodes on
# the three free sides of the flag (`interface`); `clamp` is the arc where the flag is attached to the cylinder.
using Gridap
using GridapGmsh
using HyperFEM
using HyperFEMKernels

model = GmshDiscreteModel(joinpath(@__DIR__, "..", "data", "models", "turek_fsi.msh"))
Ωf, Ωs = Triangulation(model, tags="fluid"), Triangulation(model, tags="solid")
dΩf, dΩs = Measure(Ωf, 4), Measure(Ωs, 4)
areas = collect(get_cell_measure(Ωf))
a = CellField(1e-12 .* maximum(areas) ./ areas, Ωf)

# ## 2. Materials and kinematics
# `MooneyRivlin2D` with `μ2 = 0` is the compressible neo-Hookean model in plane strain; it gives ``\boldsymbol P`` and
# its tangent ``\mathbb A`` (tutorial 5). The mesh is the third medium of tutorial 13, `ARAP2D + LogBarrier`.
# `get_Kinematics` gives ``\boldsymbol F`` (as in the other tutorials), its cofactor ``\boldsymbol H`` and ``J``. The
# functions of the fluid take ``\boldsymbol F`` and ``\nabla\boldsymbol v`` at a point: the viscous part of
# ``J\boldsymbol\sigma\boldsymbol F^{-T}``, the convective term and ``J\,\mathrm{div}\,\boldsymbol v``, each linear in
# ``\nabla\boldsymbol v`` and in the convecting velocity ``\boldsymbol w``; the functions `d…` are their derivatives
# along a change `dGu` of ``\nabla\boldsymbol u``.
const ρf, μf, ρs, μs, νs, Um, Hc = 1e3, 1.0, 1e4, 0.5e6, 0.4, 1.5, 0.41   # Hc: height of the channel
_, P, A = MooneyRivlin2D(λ=2μs * νs / (1 - 2νs), μ1=μs, μ2=0.0)()
_, Pm, Am = (ARAP2D(μ=1.0) + LogBarrier(κ=1.0, p=2))()
const F, H, J = get_Kinematics(Kinematics(Mechano, Solid))   # F(∇u), H(F) = cof F, J(F) = det F
dJ(Fu, dGu) = H(Fu) ⊙ dGu
Σ(Fu, Gv) = (μf / J(Fu)) * ((Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv') ⋅ H(Fu))
conv(Fu, Gv, w) = Gv ⋅ (H(Fu)' ⋅ w)
divJ(Fu, Gv) = Gv ⊙ H(Fu)
function dΣ(Fu, Gv, p, dGu)                              # derivative of -p H + Σ along dGu (in 2D, dH = H(dGu))
  S, dH = Gv ⋅ H(Fu)' + H(Fu) ⋅ Gv', H(dGu)
  -p * dH + (μf / J(Fu)) * ((Gv ⋅ dH' + dH ⋅ Gv') ⋅ H(Fu) + S ⋅ dH - (dJ(Fu, dGu) / J(Fu)) * (S ⋅ H(Fu)))
end
dconv(Gv, w, dGu) = Gv ⋅ (H(dGu)' ⋅ w)
ddivJ(Gv, dGu) = Gv ⊙ H(dGu)
ω(Fu, Gv) = (L = Gv ⋅ H(Fu)' / J(Fu); L[2, 1] - L[1, 2])  # vorticity, from the spatial gradient ∇v F⁻¹

# ## 3. Weak form
# One residual per physics, with the time derivatives `ut`, `vt` as arguments, and the tangent of each (one trial
# function per term: `du`, `dv`, `dp` and the derivatives `dut`, `dvt`).
function r_fluid(u, v, p, ut, vt, φ, q)
  Fu = F ∘ ∇(u)'
  ∫(ρf * ((J ∘ Fu) * (vt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(v)', v - ut)) ⋅ φ) + (Σ ∘ (Fu, ∇(v)')) ⊙ ∇(φ)' -
    p * ((H ∘ Fu) ⊙ ∇(φ)') - q * (divJ ∘ (Fu, ∇(v)')))dΩf
end
r_mesh(u, ψ) = ∫(a * ((Pm ∘ (F ∘ ∇(u)')) ⊙ ∇(ψ)'))dΩf
j_mesh(u, du, ψ) = ∫(a * (((Am ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(ψ)'))dΩf
r_solid(u, v, ut, vt, ψ, φ) = ∫(ρs * (vt ⋅ φ) + (P ∘ (F ∘ ∇(u)')) ⊙ ∇(φ)' + (ut - v) ⋅ ψ)dΩs
function j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q)
  Fu = F ∘ ∇(u)'
  ∫(ρf * ((dJ ∘ (Fu, ∇(du)')) * (vt ⋅ φ)) + ρf * ((dconv ∘ (∇(v)', v - ut, ∇(du)')) ⋅ φ) -
    ρf * ((conv ∘ (Fu, ∇(v)', dut)) ⋅ φ) + (dΣ ∘ (Fu, ∇(v)', p, ∇(du)')) ⊙ ∇(φ)' - q * (ddivJ ∘ (∇(v)', ∇(du)')))dΩf +
  ∫(ρf * ((J ∘ Fu) * (dvt ⋅ φ)) + ρf * ((conv ∘ (Fu, ∇(dv)', v - ut)) ⋅ φ) + ρf * ((conv ∘ (Fu, ∇(v)', dv)) ⋅ φ) +
    (Σ ∘ (Fu, ∇(dv)')) ⊙ ∇(φ)' - q * (divJ ∘ (Fu, ∇(dv)')))dΩf - ∫(dp * ((H ∘ Fu) ⊙ ∇(φ)'))dΩf
end
j_solid(u, du, dv, dut, dvt, ψ, φ) =
  ∫(ρs * (dvt ⋅ φ) + ((A ∘ (F ∘ ∇(u)')) ⋅² ∇(du)') ⊙ ∇(φ)' + dut ⋅ ψ - dv ⋅ ψ)dΩs

# The forms of the model, with the time context of the displacement (`ctx[1]`) and of the velocity (`ctx[2]`).
res(ctx) = ((u, v, p), (ψ, φ, q)) -> begin
  ut, vt = ∂t(ctx[1], u), ∂t(ctx[2], v)
  r_fluid(u, v, p, ut, vt, φ, q) + r_mesh(u, ψ) + r_solid(u, v, ut, vt, ψ, φ)
end
jac(ctx) = ((u, v, p), (du, dv, dp), (ψ, φ, q)) -> begin
  ut, vt, dut, dvt = ∂t(ctx[1], u), ∂t(ctx[2], v), δ∂t(ctx[1], du), δ∂t(ctx[2], dv)
  j_fluid(u, v, p, ut, vt, du, dv, dp, dut, dvt, φ, q) + j_mesh(u, du, ψ) + j_solid(u, du, dv, dut, dvt, ψ, φ)
end

# ## 4. Boundary conditions and finite element spaces
# Quadratic ``\boldsymbol u`` and ``\boldsymbol v`` on the whole mesh and a linear pressure on the fluid (Taylor–Hood,
# tutorial 10). The mesh does not move on the outer boundary and on the cylinder; the inflow grows smoothly during
# the first two seconds.
v_in(x) = VectorValue(4Um * x[2] * (Hc - x[2]) / Hc^2, 0.0)
ramp(t) = t < 2 ? (1 - cos(π * t / 2)) / 2 : 1.0
fixed(tags...) = (BoundaryCondition(tag, [0.0, 0.0]) for tag in tags)
bcu = BoundaryConditions(fixed("inlet", "outlet", "wall", "cylinder", "clamp")...)
bcv = BoundaryConditions(BoundaryCondition("inlet", v_in, ramp), fixed("wall", "cylinder", "clamp")...)
bcs = MultiFieldBC([bcu, bcv, NothingBC()])
reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 2)
Vu = TestFESpace(model, reffe, bcu, conformity=:H1)
Vv = TestFESpace(model, reffe, bcv, conformity=:H1)
Vp = TestFESpace(Ωf, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
V = MultiFieldFESpace([Vu, Vv, Vp])
U = MultiFieldFESpace([TrialFESpace(Vu, bcu, 0.0), TrialFESpace(Vv, bcv, 0.0), TrialFESpace(Vp)])

# ## 5. Solve
# Second-order BDF with ``\Delta t = 0.01`` s. `t_end = 1` s is the start of the run (four or five minutes with the compilation); the whole
# run to the periodic regime, `t_end = 14.0`, takes about an hour, and its history (`t`, the tip, the forces and the
# smallest Jacobian of the fluid mesh every 0.01 s) is saved in `data/reference/fsi_flag_fsi2.csv`. The force of the liquid on the cylinder and the flag is minus the fluid
# residual tested with a function that is ``\boldsymbol e_x`` (drag) or ``\boldsymbol e_y`` (lift) on their surface
# and zero at the other nodes: more accurate than integrating the stress on the surface. The vorticity is a
# derivative and jumps between elements; it is written after a projection onto linear continuous functions (the
# lumped L2 projection of `L2Projector`, a weighted average at the nodes).
Δt, t_end = 0.01, 1.0
problem = TransientModel(res, jac, U, V, bcs; scheme=BDF(2), nls=NewtonRaphson(LUSolver(); atol=1e-7, rtol=1e-8, maxiter=15),
                         backend=:compiled)
Vw = TestFESpace(Ωf, reffe, dirichlet_tags=["cylinder", "clamp", "interface"], conformity=:H1)
ex, ey = zero(TrialFESpace(Vw, VectorValue(1.0, 0.0))), zero(TrialFESpace(Vw, VectorValue(0.0, 1.0)))
points = get_cell_points(dΩf)
proj = L2Projector(dΩf; backend=:compiled)
post = PostProcessor(problem; filepath="results/fsi_flag", name="flag", when=Every(10)) do post
  uh, vh, ph = get_state(post)
  un, vn, _ = get_previous_state(problem)
  ut, vt = (uh - un) / Δt, (vh - vn) / Δt
  ωh = L2_projection(ω ∘ (F ∘ ∇(uh)', ∇(vh)'), proj)
  write_step(post, Ωf, "u" => uh, "v" => vh, "p" => ph, "ω" => ωh; name="fluid")
  write_step(post, Ωs, "u" => uh, "v" => vh; name="solid")
  uA = uh(Point(0.6, 0.2))
  (; ux=uA[1], uy=uA[2], drag=-sum(r_fluid(uh, vh, ph, ut, vt, ex, 0.0)), lift=-sum(r_fluid(uh, vh, ph, ut, vt, ey, 0.0)),
     Jmin=minimum(minimum, (J ∘ (F ∘ ∇(uh)'))(points)))
end
solve!(problem; stepping=TimeStepping(; Δt, t_end), post)

# ## 6. Results
# Open `results/fsi_flag/flag.pvd` in ParaView: it holds the fluid and the flag as two parts (*Warp By Vector* with
# `u` shows the deformed mesh). The run above stops while the inflow is still growing.
history = get_history(post)
println("t = ", history.time[end], " s   ux(A) = ", history.ux[end], "   uy(A) = ", history.uy[end], "   drag = ",
        history.drag[end], "   lift = ", history.lift[end], "   min J = ", minimum(history.Jmin))

# From ``t \approx 3`` s the vortices shed by the cylinder make the flag swing; the swing grows by half in every period
# and is periodic from ``t \approx 11`` s. The saved history gives, over its last three seconds, the mean and the
# amplitude of the tip displacement and of the forces, as the benchmark reports them: (max + min)/2 ± (max − min)/2.
# The smallest Jacobian of the fluid mesh over the whole run is 0.48, at the widest swing.
#
#md # ![Tip displacement and lift in the periodic regime](../assets/fsi_flag_result.svg)
#nb # ![Tip displacement and lift in the periodic regime](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/fsi_flag_result.svg)
#
# | | this mesh | Turek & Hron (2006) |
# |:--|:--|:--|
# | ``u_y(A)`` | 1.20 ± 82.2 mm, 1.92 Hz | 1.23 ± 80.6 mm, 2.0 Hz |
# | ``u_x(A)`` | −15.3 ± 13.5 mm, 3.84 Hz | −14.58 ± 12.44 mm, 3.8 Hz |
# | drag | 213.0 ± 76.1 N/m, 3.84 Hz | 208.83 ± 73.75 N/m, 3.8 Hz |
# | lift | 1.5 ± 243.6 N/m, 1.92 Hz | 0.88 ± 234.2 N/m, 2.0 Hz |
#
# The flag swings 2 % wider than in the benchmark, the forces are 2 to 4 % larger and the horizontal motion of the
# tip 5 % larger on average (8 % in amplitude): the level of this mesh (the reference values come from much finer
# ones). The horizontal motion and the drag repeat twice in every swing, so
# their frequency is exactly twice that of ``u_y``: 3.84 and 1.92 Hz here. The benchmark lists 3.8 and 2.0 Hz, two
# rounded figures that cannot both be exact; ours agree with the first and are 4 % below the second.
saved = [parse.(Float64, split(line, ',')) for line in Iterators.drop(eachline(joinpath(@__DIR__, "..", "data", "reference", "fsi_flag_fsi2.csv")), 1)]
last3 = filter(s -> s[1] >= saved[end][1] - 3, saved)
for (name, k, unit) in (("ux(A)", 2, " m"), ("uy(A)", 3, " m"), ("drag", 4, " N/m"), ("lift", 5, " N/m"))
  lo, hi = extrema(getindex.(last3, k))
  println(name, " = ", (hi + lo) / 2, " ± ", (hi - lo) / 2, unit)
end

# ## Try it yourself
# - The whole run: `t_end = 14.0` (about an hour). Its history is the saved file. With `when=Every(2)` it writes a
#   frame every 0.02 s, as for the animation above: 1 400 files, about 330 MB.
# - A plain Laplace equation for the mesh, `r_mesh(u, ψ) = ∫(a * (∇(u)' ⊙ ∇(ψ)'))dΩf` and
#   `j_mesh(u, du, ψ) = r_mesh(du, ψ)`: nothing changes in the first second, but in the whole run an element next
#   to the flag turns inside out at ``t = 8.7`` s (`Jmin` < 0), before the swing is fully grown.
