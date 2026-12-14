<p align="center"><img src="https://github.com/MultiSimOLab/HyperFEM.jl/raw/main/docs/img/logo.png" width="20%"></p>

# HyperFEM tutorials

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://multisimolab.github.io/HyperFEMTutorials/dev/)
[![CI](https://github.com/MultiSimOLab/HyperFEMTutorials/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/MultiSimOLab/HyperFEMTutorials/actions/workflows/CI.yml?query=branch%3Amain)

Tutorials of [HyperFEM.jl](https://github.com/MultiSimOLab/HyperFEM.jl), a library of the
[Gridap](https://github.com/gridap/Gridap.jl) ecosystem for the finite-element simulation of multiphysics problems with
hyperelastic materials: thermo-, electro- and magneto-mechanics at finite strains, contact, fluids, transient problems
and solvers for large systems.

Two kinds of self-contained Julia scripts:

- **Tutorials** ([`tutorials/`](tutorials/)): short scripts to learn HyperFEM, in order, each with the problem, the
  theory it needs and a simple implementation. Start here.
- **Validation examples** ([`validation/`](validation/)): larger problems solved in full, with quantitative checks of their results
  (exact solutions, published benchmarks, conservation laws), which are also the test suite of this repository.

The [documentation](https://multisimolab.github.io/HyperFEMTutorials/dev/) turns each script into a page, with a
Jupyter notebook generated from the same script.

## Getting started

Julia 1.12 or later is needed. Clone the repository and install the dependencies (HyperFEM 0.4.2, HyperFEMKernels 0.3.1, Gridap 0.20.8, …):

```
git clone https://github.com/MultiSimOLab/HyperFEMTutorials.git
cd HyperFEMTutorials
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run a tutorial or a validation example from the root of the repository (several use threads):

```
julia -t 4 --project=. tutorials/poisson.jl
julia -t 4 --project=. validation/E02_Hyperelastic_stretch.jl
```

On Linux, PETSc has crashed with several threads: run tutorial 12 (`linear_solvers.jl`) with one thread there (`julia -t 1`).

The tutorials write their results (VTK files for [ParaView](https://www.paraview.org/)) to `results/<tutorial>/`, the
validation examples (VTK files, CSV tables) to `data/sims/<example>/`.
With `HYPERFEM_TUTORIALS_FAST=1` every validation example runs a reduced case that finishes in a few minutes at most. When several
Julia processes run at the same time, limit the BLAS threads (`OPENBLAS_NUM_THREADS=4`): the sparse LU factorisations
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

## Validation examples

| Nº | Example | What it shows |
|:--:|:--|:--|
| 01 | [Poisson equation](validation/E01_Poisson.jl) | linear problems, Dirichlet and Neumann conditions, convergence under refinement |
| 02 | [Uniaxial stretch of a hyperelastic bar](validation/E02_Hyperelastic_stretch.jl) | constitutive models, load stepping, Newton–Raphson, post-processing |
| 03 | [Fibre-reinforced cylinder under internal pressure](validation/E03_Fibre_reinforced_cylinder.jl) | anisotropic models, fibre fields, follower pressure |
| 04 | [Electro-mechanics of a dielectric elastomer](validation/E04_ElectroMechanics.jl) | multi-field problems, coupled weak forms |
| 05 | [Anisotropic electro-mechanics](validation/E05_ElectroMechanics_anisotropic.jl) | composition of models, extra arguments of the constitutive functions |
| 06 | [Third-medium contact](validation/E06_ThirdMedium_contact.jl) | contact through a soft medium, injectivity line search, hybrid Newton |
| 07 | Topology optimisation | in preparation ([HyperShape.jl](https://github.com/MultiSimOLab/HyperShape.jl)) |
| 08 | [Magneto-mechanical hMRE beam](validation/E08_MagnetoMechanical_beam.jl) | hard-magnetic soft materials, lagged loads |
| 09 | [hMRE beam in vacuum: staggered solution](validation/E09_hMRE_vacuum_staggered.jl) | staggered models, coupling between meshes, transfers |
| 10 | [Stokes flow around a cylinder](validation/E10_Stokes.jl) | mixed and stabilised formulations |
| 11 | [Transient Navier–Stokes flow around a cylinder](validation/E11_NavierStokes_transient.jl) | time integration with `TransientModel`, benchmarks |
| 12 | [Pulsatile blood flow in a patient aorta](validation/E12_Aorta_blood_flow.jl) | 3D transient flow, Windkessel outlet conditions |
| 13 | [Linear solvers for large problems](validation/E13_Solvers.jl) | direct, Krylov and algebraic multigrid solvers, inexact Newton |
| 14 | [Geometric h- and p-multigrid](validation/E14_Multigrid.jl) | mesh hierarchies, matrix-free p-multigrid |
| 15 | [Elastodynamics: free vibration of a cantilever](validation/E15_Elastodynamics.jl) | structural dynamics, energy conservation |
| 16 | [Visco-electro-mechanics: creep of a dielectric bimorph](validation/E16_ViscoElectroMechanics.jl) | generalised Maxwell viscoelasticity, internal variables, quasi-static time stepping |
| 17 | [Thermo-mechanics: transient heat conduction and thermal expansion](validation/E17_ThermoMechanics.jl) | coupled thermal and mechanical fields, weak forms from the energy, adaptive BDF2 |
| 18 | [Explicit dynamics: wave propagation in a bar](validation/E18_Explicit_wave_propagation.jl) | central differences, lumped mass, critical time step, wave speed |
| 19 | [Constitutive models: energies, stresses and tangents](validation/E19_Constitutive_models.jl) | the constitutive-model API, homogeneous tests, writing your own model |

## Notebooks

Every page of the documentation links to a Jupyter notebook (not executed) generated from the same script with
[Literate.jl](https://github.com/fredrikekre/Literate.jl). To use them, install
[IJulia](https://github.com/JuliaLang/IJulia.jl) and generate the notebooks inside your clone, so that the paths to
`data/` work:

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl notebooks     # writes notebooks/<name>.ipynb and notebooks/E<NN>_<Name>.ipynb
```

## Tests

```
julia -t 4 --project=. -e 'using Pkg; Pkg.test()'
```

runs every tutorial as published and every validation example in its reduced case. `HYPERFEM_TUTORIALS_GROUP`
(`tutorials`, `basics`, `coupled`, `contact`, `fluids`, `solvers`, `dynamics`) and `HYPERFEM_TUTORIALS_ONLY` (e.g.
`E02,E10` or `hyperelastic`) select them; `HYPERFEM_TUTORIALS_PETSC=0`
skips the parts that use PETSc. See [Running and testing](https://multisimolab.github.io/HyperFEMTutorials/dev/running/).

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
