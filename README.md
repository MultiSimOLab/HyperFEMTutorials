<p align="center"><img src="https://github.com/MultiSimOLab/HyperFEM.jl/raw/main/docs/img/logo.png" width="20%"></p>

# HyperFEM tutorials

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://multisimolab.github.io/HyperFEMTutorials/dev/)
[![CI](https://github.com/MultiSimOLab/HyperFEMTutorials/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/MultiSimOLab/HyperFEMTutorials/actions/workflows/CI.yml?query=branch%3Amain)

Tutorials of [HyperFEM.jl](https://github.com/MultiSimOLab/HyperFEM.jl), a library of the
[Gridap](https://github.com/gridap/Gridap.jl) ecosystem for the finite-element simulation of multiphysics problems with
hyperelastic materials: thermo-, electro- and magneto-mechanics at finite strains, contact, fluids, transient problems
and solvers for large systems.

The tutorials ([`tutorials/`](tutorials/)) are short, self-contained Julia scripts to learn HyperFEM, in order, each
with the problem, the theory it needs and a simple implementation.

The [documentation](https://multisimolab.github.io/HyperFEMTutorials/dev/) turns each tutorial into a page, with a
Jupyter notebook generated from the same script.

## Getting started

Julia 1.12 or later is needed. Clone the repository and install the dependencies (HyperFEM 0.4.2, HyperFEMKernels 0.3.1, Gridap 0.20.8, …):

```
git clone https://github.com/MultiSimOLab/HyperFEMTutorials.git
cd HyperFEMTutorials
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run a tutorial from the root of the repository (several use threads):

```
julia -t 4 --project=. tutorials/poisson.jl
```

On Linux, PETSc has crashed with several threads: run tutorial 12 (`linear_solvers.jl`) with one thread there (`julia -t 1`).

The tutorials write their results (VTK files for [ParaView](https://www.paraview.org/)) to `results/<tutorial>/`.
When several Julia processes run at the same time, limit the BLAS threads (`OPENBLAS_NUM_THREADS=4`): the sparse LU factorisations
otherwise compete for the cores and become many times slower.

## Tutorials

| | Tutorial | What you learn |
|:--:|:--|:--|
| 1 | [Poisson equation](tutorials/poisson.jl) | mesh and tags, boundary conditions, finite element spaces, a linear problem, VTK output |
| 2 | [Stretching a hyperelastic bar](tutorials/hyperelastic_stretch.jl) | a constitutive model, loads that grow, the nonlinear solver, post-processing |
| 3 | [Bending a dielectric plate with a voltage](tutorials/dielectric_plate.jl) | two fields, a coupled electro-mechanical model, its weak form |
| 4 | [Free vibration of a cantilever](tutorials/cantilever_vibration.jl) | transient problems: mass, time scheme, time stepping, a history in time |
| 5 | [Choosing and writing a constitutive model](tutorials/constitutive_models.jl) | calling a model, stresses and tangents at a point, writing your own model and checking it |
| 6 | [A fibre-reinforced tube under pressure](tutorials/fibre_reinforced_tube.jl) | an anisotropic model, fibre directions as fields, a pressure that follows the surface |
| 7 | [A magnetic soft beam in a field](tutorials/magnetic_beam.jl) | a hard-magnetic material: a magnetic load written by hand and taken at the previous increment, a Gmsh mesh |
| 8 | [Creep of a viscoelastic actuator](tutorials/viscoelastic_creep.jl) | viscoelasticity: internal variables at the quadrature points, a time loop without inertia |
| 9 | [Heating a constrained bar](tutorials/heated_bar.jl) | thermo-mechanics: a coupled temperature field and transient heat conduction |
| 10 | [Stokes flow around a cylinder](tutorials/stokes_cylinder.jl) | a mixed velocity–pressure problem: Taylor–Hood elements, a field without boundary conditions, forces on a body |
| 11 | [Unsteady flow around a cylinder](tutorials/unsteady_cylinder.jl) | transient Navier–Stokes: forms with the time context of a step, stabilised linear elements, a benchmark value |
| 12 | [Changing the linear solver](tutorials/linear_solvers.jl) | an iterative solver from PETSc: conjugate gradients with algebraic multigrid and the rigid-body modes |
| 13 | [Contact through a third medium](tutorials/third_medium_contact.jl) | contact without contact search: two subdomains, a facet (skeleton) term, a line search that keeps elements valid |
| 14 | [Hard-magnetic beam bent by a field in vacuum](tutorials/staggered_two_fields.jl) | a staggered solution: three problems solved in turn (`StaggeredModel`), states shared between them, values moved between meshes |
| 15 | [Frequency response of a cantilever](tutorials/harmonic_cantilever.jl) | a time-harmonic problem: complex-valued spaces, a frequency sweep, complex fields in the VTK output |
| 16 | [Geometric multigrid for a bent bar](tutorials/multigrid_bar.jl) | a hierarchy of refined meshes and conjugate gradients with geometric multigrid, whose iterations hardly grow with the mesh |
| 17 | [A pressure wave in a bar](tutorials/wave_in_a_bar.jl) | explicit dynamics: central differences, a lumped mass, the critical time step, a traction that changes in time |
| 18 | [Turek–Hron FSI2 monolithic P2/P2/P1](tutorials/fsi_flag.jl) | a fluid on a moving mesh (ALE) and a hyperelastic flag in one system: fields on different subdomains, the third medium as mesh motion, forces from the residual |
| 19 | [Turek–Hron FSI2 monolithic stabilised P1/P1/P1](tutorials/fsi_flag_stabilised.jl) | the flag of tutorial 18 with linear elements for everything: SUPG, PSPG and LSIC on a moving mesh, the liquid on the predicted geometry (linear in every step), what each term does |
| 20 | [Turek–Hron FSI2, staggered stabilised P1/P1/P1](tutorials/fsi_flag_staggered.jl) | the flag of tutorial 19 with liquid, flag and mesh solved one after another: added mass, passes corrected with IQN-ILS, forces passed across the interface |
| 21 | [Brittle fracture of a notched plate with a hole](tutorials/fracture_plate.jl) | phase-field fracture: two cracks that appear by themselves, a history field at the integration points, displacement and crack solved in turn |
| 23 | [Band gaps of a periodic material: waves in a unit cell](tutorials/bloch_floquet.jl) | Bloch–Floquet waves on one periodic cell: periodic mesh, the wavevector inside the integrals, complex spaces, a Hermitian eigenvalue problem, a band gap |
| 24 | [Homogenisation of a magnetorheological elastomer: chains against random particles](tutorials/mre_homogenisation.jl) | a periodic cell built with HyperRVE: mean deformation plus a periodic fluctuation, the mean stress of the cell, particles in chains stiffen the material along them |
| 25 | [Bending a soft beam with flexoelectricity](tutorials/flexoelectric_cantilever.jl) | three coupled fields with a micro-deformation (micromorphic flexoelectricity), the residual and tangent of a three-field problem written by hand, a voltage that bends a beam |

## Notebooks

Every page of the documentation links to a Jupyter notebook (not executed) generated from the same script with
[Literate.jl](https://github.com/fredrikekre/Literate.jl). To use them, install
[IJulia](https://github.com/JuliaLang/IJulia.jl) and generate the notebooks inside your clone, so that the paths to
`data/` work:

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl notebooks     # writes notebooks/<name>.ipynb
```

## Tests

```
julia -t 4 --project=. -e 'using Pkg; Pkg.test()'
```

runs every tutorial as published. For developers, the tests also run the validation examples in
[`validation/`](validation/), internal checks of HyperFEM, in a reduced form (`HYPERFEM_TUTORIALS_FAST=1`, the default).
`HYPERFEM_TUTORIALS_GROUP` (`tutorials`, `basics`, `coupled`, `contact`, `fluids`, `solvers`, `dynamics`) and
`HYPERFEM_TUTORIALS_ONLY` (e.g. `E02,E10` or `hyperelastic`) select them; `HYPERFEM_TUTORIALS_PETSC=0` skips the parts
that use PETSc. See [Running and testing](https://multisimolab.github.io/HyperFEMTutorials/dev/running/).

## How to cite

If you use HyperFEM, please cite

C. Perez-Garcia, R. Ortigosa, J. Martínez-Frutos and D. Garcia-Gonzalez, **Topology and material optimization in
ultra-soft magnetoactive structures: making advantage of residual anisotropies.** Adv. Mater. (2025) e18489.
https://doi.org/10.1002/adma.202518489

along with the citations requested by [Gridap](https://github.com/gridap/Gridap.jl) (see [CITATION.cff](CITATION.cff)).

## Funding

Grants PID2022-141957OA-C22/PID2022-141957OB-C22 funded by MCIN/AEI/10.13039/501100011033 and by "ERDF A way of making
Europe".

<p align="center"><img src="https://github.com/MultiSimOLab/HyperFEM.jl/raw/main/docs/img/aei.png" width="70%"></p>

## Contact

Contact the project administrator [Jesús Martínez-Frutos](mailto:jesus.martinez@upct.es) for questions about licenses and
terms of use.
