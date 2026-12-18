# # Homogenisation of a magnetorheological elastomer: particle chains against random particles
#
# A magnetorheological elastomer (MRE) is a soft rubber filled with iron particles. If the rubber cures inside a
# magnetic field, the particles line up in chains and the material becomes stiffer along the chains than across them.
# We measure this on one periodic cell of the material: the same particles, in chains or at random, stretched along
# and across the chains.
#
#md # ![The two cells: particles in chains along y and the same particles at random](../assets/mre_homogenisation_problem.png)
#nb # ![The two cells: particles in chains along y and the same particles at random](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/mre_homogenisation_problem.png)
#
# You will use: HyperRVE to build periodic cells, a periodic Gmsh mesh, a mean deformation plus a periodic
# fluctuation as the unknown, and the mean stress of the cell.
#
# ## The problem
# **The cell.** A square of side ``\ell = 1`` in plane strain, with 28 % of its area taken by disks of radius
# ``0.05\,\ell``. Matrix and particles are neo-Hookean; the particles are 1000 times stiffer than the matrix, so they
# barely deform. In the first cell the disks form chains along ``y``, with a gap of ``0.01\,\ell`` between neighbours;
# in the second the same disks are placed at random.
#
# **Mean deformation and fluctuation.** The material is the cell repeated in both directions. We impose the mean
# deformation gradient ``\bar{\boldsymbol F}`` of the material, and inside the cell the motion is that mean part plus a
# periodic fluctuation ``\boldsymbol w``, the same on opposite sides of the cell:
# ```math
# \boldsymbol x = \bar{\boldsymbol F}\,\boldsymbol X + \boldsymbol w(\boldsymbol X) , \qquad
# \boldsymbol F = \bar{\boldsymbol F} + \nabla_0 \boldsymbol w .
# ```
# Since ``\boldsymbol w`` is periodic, ``\nabla_0\boldsymbol w`` averages to zero over the cell, and the mean of
# ``\boldsymbol F`` is ``\bar{\boldsymbol F}``. The fluctuation is how the material rearranges around the particles.
#
# **Equilibrium.** Find the periodic ``\boldsymbol w`` such that, for all periodic ``\boldsymbol v``,
# ```math
# \int_\Omega \nabla_0 \boldsymbol v : \frac{\partial \Psi}{\partial \boldsymbol F}\big(\bar{\boldsymbol F} + \nabla_0\boldsymbol w\big) \,\mathrm dA = 0 ,
# \qquad \text{with the tangent} \quad
# \int_\Omega \nabla_0 \boldsymbol v : \frac{\partial^2\Psi}{\partial\boldsymbol F\,\partial\boldsymbol F} : \nabla_0 \Delta\boldsymbol w \,\mathrm dA ,
# ```
# with ``\Psi`` that of the matrix or of the particles. A periodic ``\boldsymbol w`` is defined up to a constant (a rigid
# translation of the cell): we fix it at the corners.
#
# **Effective stress.** The stress that the material shows at the large scale is the mean first Piola–Kirchhoff
# stress of the cell,
# ```math
# \bar{\boldsymbol P} = \frac{1}{|\Omega|}\int_\Omega \frac{\partial \Psi}{\partial \boldsymbol F} \,\mathrm dA .
# ```
#
# **Loading.** We stretch the material along the chains, ``\bar{\boldsymbol F} = \mathrm{diag}(1, \lambda)``, or across
# them, ``\bar{\boldsymbol F} = \mathrm{diag}(\lambda, 1)``, with ``\lambda`` from 1 to 1.2. The other direction is held,
# so nothing is compressed (chains compressed along their axis buckle, which is another problem).
#
# ## 1. The two cells
# `particle_chains` places disks in chains along `axis`, adding chains until the area fraction is reached;
# `random_disks` places the same number of disks at random, without overlaps. `generate` meshes the cell with
# triangles, periodic in both directions, and writes a Gmsh file with the groups `matrix`, `particles` and `corners`.
# `refine` sets the element size at the surface of the particles, and `gaps = 2` puts about two elements across
# each thin gap between two particles, where the matrix is stretched the most.
using HyperRVE
using Gridap
using GridapGmsh
using HyperFEM
using Printf

mkpath("results/mre_homogenisation")
cell = Cell((1.0, 1.0))
r, gap = 0.05, 0.01
chains = particle_chains(cell; axis=2, radius=r, gap=gap, fraction=0.25, rng=6)
scattered = random_disks(cell; radius=r, n=length(chains), rng=6)
cells = Dict("chains" => chains, "random" => scattered)
for (name, disks) in cells
  generate(RVE(cell, Phase(:particles, disks; refine=0.015)); h=0.04, mesh=MeshOptions(gaps=2),
           output="results/mre_homogenisation/$name.msh")
end
println(length(chains), " particles, area fraction ", round(volume_fraction(chains, cell), digits=3))

# ## 2. Materials
# `MooneyRivlin2D` with ``\mu_2 = 0`` is the compressible neo-Hookean model in plane strain. Stresses are in units of
# the shear modulus of the matrix.
lame(μ, ν) = 2μ * ν / (1 - 2ν)
_, ∂Ψ∂Fm, ∂Ψ∂FFm = MooneyRivlin2D(λ=lame(1.0, 0.45), μ1=1.0, μ2=0.0)()        # matrix
_, ∂Ψ∂Fp, ∂Ψ∂FFp = MooneyRivlin2D(λ=lame(1000.0, 0.3), μ1=1000.0, μ2=0.0)()   # particles

# ## 3. One cell, one stretch
# The mesh read by `GmshDiscreteModel` is already periodic: the nodes of opposite sides are the same unknowns, so the
# space of ``\boldsymbol w`` is periodic with no extra work. Quadratic elements avoid the locking of linear triangles
# in the nearly incompressible matrix.
#
# The load factor ``\Lambda`` goes from 0 to 1 and gives ``\lambda = 1 + 0.2\Lambda``. `EvolutiveKinematics` is the
# kinematics of a problem whose ``\boldsymbol F`` changes with ``\Lambda``. It takes a function of ``\Lambda`` that
# returns ``\boldsymbol F`` as a function of ``\nabla_0\boldsymbol w``, here
# ``\boldsymbol F = \bar{\boldsymbol F}(\Lambda) + \nabla_0\boldsymbol w``, and `get_Kinematics(kinematics; Λ)` gives that
# ``\boldsymbol F`` at the load factor ``\Lambda``.
# After every increment the `PostProcessor` writes ``\boldsymbol w`` and the total displacement
# ``\boldsymbol u = (\bar{\boldsymbol F} - \boldsymbol I)\boldsymbol X + \boldsymbol w`` for ParaView, and returns
# ``\bar{\boldsymbol P}`` (the cell has area 1).
function stretch_cell(name, direction)
  model = GmshDiscreteModel("results/mre_homogenisation/$name.msh")
  Ω = Triangulation(model)
  dΩm = Measure(Triangulation(model, tags="matrix"), 4)
  dΩp = Measure(Triangulation(model, tags="particles"), 4)

  λ(Λ) = 1 + 0.2Λ
  F̄(Λ) = direction == :along ? TensorValue(1.0, 0.0, 0.0, λ(Λ)) : TensorValue(λ(Λ), 0.0, 0.0, 1.0)
  kinematics = EvolutiveKinematics(Mechano; F=Λ -> (∇w -> F̄(Λ) + ∇w))
  F(Λ) = get_Kinematics(kinematics; Λ)[1]

  bcs = BoundaryConditions(BoundaryCondition("corners", [0.0, 0.0]))
  reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 2)
  V = TestFESpace(Ω, reffe, bcs, conformity=:H1)
  W = TrialFESpace(V, bcs, 0.0)

  res(Λ) = (w, v) -> ∫(∇(v)' ⊙ (∂Ψ∂Fm ∘ (F(Λ) ∘ ∇(w)')))dΩm + ∫(∇(v)' ⊙ (∂Ψ∂Fp ∘ (F(Λ) ∘ ∇(w)')))dΩp
  jac(Λ) = (w, Δw, v) -> ∫(∇(v)' ⊙ ((∂Ψ∂FFm ∘ (F(Λ) ∘ ∇(w)')) ⋅² ∇(Δw)'))dΩm +
                         ∫(∇(v)' ⊙ ((∂Ψ∂FFp ∘ (F(Λ) ∘ ∇(w)')) ⋅² ∇(Δw)'))dΩp
  problem = StaticNonlinearModel(res, jac, W, V, bcs)

  post = PostProcessor(problem; filepath="results/mre_homogenisation", name="$(name)_$direction") do post
    w, Λ = get_state(post), get_time(post)
    u = CellField(X -> (F̄(Λ) - one(F̄(Λ))) ⋅ X, Ω) + w           # total displacement
    write_step(post, Ω, "w" => w, "u" => u)
    P̄ = sum(∫(∂Ψ∂Fm ∘ (F(Λ) ∘ ∇(w)'))dΩm) + sum(∫(∂Ψ∂Fp ∘ (F(Λ) ∘ ∇(w)'))dΩp)
    (; λ=λ(Λ), P=direction == :along ? P̄[2, 2] : P̄[1, 1])     # mean stress in the stretch direction
  end
  solve!(problem; stepping=LoadStepping(nsteps=10), post)
  get_history(post)
end

# ## 4. Solve
# Two cells, two directions: four problems of about 40 000 unknowns each, solved in 10 increments.
curves = Dict((name, d) => stretch_cell(name, d) for name in ("chains", "random"), d in (:along, :across))

open("results/mre_homogenisation/stress.csv", "w") do io
  println(io, "stretch,chains_along,chains_across,random_along,random_across")
  for i in eachindex(curves["chains", :along].λ)
    println(io, curves["chains", :along].λ[i], ",", join((curves[k].P[i] for k in
      (("chains", :along), ("chains", :across), ("random", :along), ("random", :across))), ","))
  end
end

# ## 5. Results
# The curves are in `results/mre_homogenisation/stress.csv`:
#
#md # ![Mean stress against stretch for the two cells and the two directions](../assets/mre_homogenisation_curve.svg)
#nb # ![Mean stress against stretch for the two cells and the two directions](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/mre_homogenisation_curve.svg)
for name in ("chains", "random")
  along, across = curves[name, :along].P[end], curves[name, :across].P[end]
  @printf("%-7s at λ = 1.2: along %.2f, across %.2f, ratio %.2f\n", name, along, across, along / across)
end

# The chains make the material about 23 % stiffer along them than across them; the random cell gives the same
# stress in both directions, and the same as the chains stretched across. Stretching along the chains, the particles
# cannot stretch, so all the stretch of a chain goes into the thin layers of matrix between its particles, which are
# pulled far more than the rest. Open `results/mre_homogenisation/chains_along.pvd` in ParaView and warp the mesh by
# `u` to see it:
#
#md # ![Deformed cells at λ = 1.2, coloured by the stress in the stretch direction](../assets/mre_homogenisation_cells.png)
#nb # ![Deformed cells at λ = 1.2, coloured by the stress in the stretch direction](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/mre_homogenisation_cells.png)
#
#md # ![Four copies of the chain cell stretched along the chains](../assets/mre_homogenisation.gif)
#nb # ![Four copies of the chain cell stretched along the chains](https://raw.githubusercontent.com/MultiSimOLab/HyperFEMTutorials/main/docs/src/assets/mre_homogenisation.gif)
#
# ## Try it yourself
# - Change the gap between the particles of a chain, `gap = 0.02`, and compare the ratio between the two directions.
# - Break or bend the chains, `particle_chains(...; occupancy=0.8)` or `waviness=0.3`, and compare again.
# - Stretch along the chains while compressing across them, ``\bar{\boldsymbol F} = \mathrm{diag}(1/\lambda, \lambda)``,
#   and the other way round: compressed along their axis, the chains buckle and the solver has to cut the increments.
