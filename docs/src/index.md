# HyperFEM tutorials

Tutorials of [HyperFEM.jl](https://github.com/MultiSimOLab/HyperFEM.jl), a library of the
[Gridap](https://github.com/gridap/Gridap.jl) ecosystem for the finite-element simulation of multiphysics problems with
hyperelastic materials: thermo-, electro- and magneto-mechanics at finite strains, contact, fluids, transient
problems and solvers for large systems.

The **tutorials** are short scripts to learn HyperFEM, in order, each with the problem, the theory it needs and a
simple implementation. Every page links to its source and to a Jupyter notebook generated from the same script.

## Getting started

```
git clone https://github.com/MultiSimOLab/HyperFEMTutorials.git
cd HyperFEMTutorials
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia -t 4 --project=. tutorials/poisson.jl
```

The tutorials need Julia 1.12 or later and use HyperFEM 0.4.2, HyperFEMKernels 0.3.1 and Gridap 0.20.8. See
[Running and testing](running.md) for notebooks and tests.

## Tutorials

| | Tutorial | What you learn |
|:--:|:--|:--|
| 1 | [Poisson equation](tutorials/poisson.md) | mesh and tags, boundary conditions, finite element spaces, a linear problem, VTK output |
| 2 | [Stretching a hyperelastic bar](tutorials/hyperelastic_stretch.md) | a constitutive model, loads that grow, the nonlinear solver, post-processing |
| 3 | [Bending a dielectric plate with a voltage](tutorials/dielectric_plate.md) | two fields, a coupled electro-mechanical model, its weak form |
| 4 | [Free vibration of a cantilever](tutorials/cantilever_vibration.md) | transient problems: mass, time scheme, time stepping, a history in time |
| 5 | [Choosing and writing a constitutive model](tutorials/constitutive_models.md) | calling a model, stresses and tangents at a point, writing your own model and checking it |
| 6 | [A fibre-reinforced tube under pressure](tutorials/fibre_reinforced_tube.md) | an anisotropic model, fibre directions as fields, a pressure that follows the surface |
| 7 | [A magnetic soft beam in a field](tutorials/magnetic_beam.md) | a hard-magnetic material: a magnetic load written by hand and taken at the previous increment, a Gmsh mesh |
| 8 | [Creep of a viscoelastic actuator](tutorials/viscoelastic_creep.md) | viscoelasticity: internal variables at the quadrature points, a time loop without inertia |
| 9 | [Heating a constrained bar](tutorials/heated_bar.md) | thermo-mechanics: a coupled temperature field and transient heat conduction |
| 10 | [Stokes flow around a cylinder](tutorials/stokes_cylinder.md) | a mixed velocity–pressure problem: Taylor–Hood elements, a field without boundary conditions, forces on a body |
| 11 | [Unsteady flow around a cylinder](tutorials/unsteady_cylinder.md) | transient Navier–Stokes: forms with the time context of a step, stabilised linear elements, a benchmark value |
| 12 | [Changing the linear solver](tutorials/linear_solvers.md) | an iterative solver from PETSc: conjugate gradients with algebraic multigrid and the rigid-body modes |
| 13 | [Contact through a third medium](tutorials/third_medium_contact.md) | contact without contact search: two subdomains, a facet (skeleton) term, a line search that keeps elements valid |
| 14 | [Hard-magnetic beam bent by a field in vacuum](tutorials/staggered_two_fields.md) | a staggered solution: three problems solved in turn (`StaggeredModel`), states shared between them, values moved between meshes |
| 15 | [Frequency response of a cantilever](tutorials/harmonic_cantilever.md) | a time-harmonic problem: complex-valued spaces, a frequency sweep, complex fields in the VTK output |
| 16 | [Geometric multigrid for a bent bar](tutorials/multigrid_bar.md) | a hierarchy of refined meshes and conjugate gradients with geometric multigrid, whose iterations hardly grow with the mesh |
| 17 | [A pressure wave in a bar](tutorials/wave_in_a_bar.md) | explicit dynamics: central differences, a lumped mass, the critical time step, a traction that changes in time |
| 18 | [Turek–Hron FSI2 monolithic P2/P2/P1](tutorials/fsi_flag.md) | a fluid on a moving mesh (ALE) and a hyperelastic flag in one system: fields on different subdomains, the third medium as mesh motion, forces from the residual |
| 19 | [Turek–Hron FSI2 monolithic stabilised P1/P1/P1](tutorials/fsi_flag_stabilised.md) | the flag of tutorial 18 with linear elements for everything: SUPG, PSPG and LSIC on a moving mesh, the liquid on the predicted geometry (linear in every step), what each term does |
| 20 | [Turek–Hron FSI2, staggered stabilised P1/P1/P1](tutorials/fsi_flag_staggered.md) | the flag of tutorial 19 with liquid, flag and mesh solved one after another: added mass, passes corrected with IQN-ILS, forces passed across the interface |
| 21 | [Brittle fracture of a notched plate with a hole](tutorials/fracture_plate.md) | phase-field fracture: two cracks that appear by themselves, a history field at the integration points, displacement and crack solved in turn |
| 23 | [Band gaps of a periodic material: waves in a unit cell](tutorials/bloch_floquet.md) | Bloch–Floquet waves on one periodic cell: periodic mesh, the wavevector inside the integrals, complex spaces, a Hermitian eigenvalue problem, a band gap |
| 24 | [Homogenisation of a magnetorheological elastomer: chains against random particles](tutorials/mre_homogenisation.md) | a periodic cell built with HyperRVE: mean deformation plus a periodic fluctuation, the mean stress of the cell, particles in chains stiffen the material along them |
| 25 | [Bending a soft beam with flexoelectricity](tutorials/flexoelectric_cantilever.md) | three coupled fields with a micro-deformation (micromorphic flexoelectricity), the residual and tangent of a three-field problem written by hand, a voltage that bends a beam |

## How to cite

If you use HyperFEM, please cite

C. Perez-Garcia, R. Ortigosa, J. Martínez-Frutos and D. Garcia-Gonzalez, *Topology and material optimization in
ultra-soft magnetoactive structures: making advantage of residual anisotropies*, Adv. Mater. (2025) e18489,
<https://doi.org/10.1002/adma.202518489>,

together with the citations requested by [Gridap](https://github.com/gridap/Gridap.jl).
