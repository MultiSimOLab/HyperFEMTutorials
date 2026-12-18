"""
    HyperFEMTutorials

Tutorials of [HyperFEM.jl](https://github.com/MultiSimOLab/HyperFEM.jl): short self-contained scripts to learn
HyperFEM, `tutorials/<name>.jl` ([`SHORT_TUTORIALS`](@ref)), each runnable on its own
(`julia -t 4 --project=. tutorials/hyperelastic_stretch.jl`). The repository also holds validation examples,
`validation/E<NN>_<Name>.jl` ([`TUTORIALS`](@ref)): internal checks of HyperFEM with quantitative tests, run by the
test suite and not part of the documentation. This module only lists the scripts, for the test suite and the
documentation, and runs them on demand.
"""
module HyperFEMTutorials

export SHORT_TUTORIALS, TUTORIALS, tutorial_path, run_tutorial

"""
    SHORT_TUTORIALS

The short tutorials, in the order of learning: script `file` (in `tutorials/`), `title` and `example`, the
validation example used to check the same problem (a file of [`TUTORIALS`](@ref); internal, not shown to users).
"""
const SHORT_TUTORIALS = [
  (file="poisson.jl",                title="Poisson equation",                           example="E01_Poisson.jl"),
  (file="hyperelastic_stretch.jl",   title="Stretching a hyperelastic bar",              example="E02_Hyperelastic_stretch.jl"),
  (file="dielectric_plate.jl",       title="Bending a dielectric plate with a voltage",  example="E04_ElectroMechanics.jl"),
  (file="cantilever_vibration.jl",   title="Free vibration of a cantilever",             example="E15_Elastodynamics.jl"),
  (file="constitutive_models.jl",    title="Choosing and writing a constitutive model",  example="E19_Constitutive_models.jl"),
  (file="fibre_reinforced_tube.jl",  title="A fibre-reinforced tube under pressure",     example="E03_Fibre_reinforced_cylinder.jl"),
  (file="magnetic_beam.jl",          title="A magnetic soft beam in a field",            example="E08_MagnetoMechanical_beam.jl"),
  (file="viscoelastic_creep.jl",     title="Creep of a viscoelastic actuator",           example="E16_ViscoElectroMechanics.jl"),
  (file="heated_bar.jl",             title="Heating a constrained bar",                  example="E17_ThermoMechanics.jl"),
  (file="stokes_cylinder.jl",        title="Stokes flow around a cylinder",              example="E10_Stokes.jl"),
  (file="unsteady_cylinder.jl",      title="Unsteady flow around a cylinder",            example="E11_NavierStokes_transient.jl"),
  (file="linear_solvers.jl",         title="Changing the linear solver",                 example="E13_Solvers.jl"),
  (file="third_medium_contact.jl",   title="Contact through a third medium",             example="E06_ThirdMedium_contact.jl"),
  (file="staggered_two_fields.jl",   title="Hard-magnetic beam bent by a field in vacuum",                 example="E09_hMRE_vacuum_staggered.jl"),
  (file="harmonic_cantilever.jl",    title="Frequency response of a cantilever",         example="E15_Elastodynamics.jl"),
  (file="multigrid_bar.jl",          title="Geometric multigrid for a bent bar",         example="E14_Multigrid.jl"),
  (file="wave_in_a_bar.jl",          title="A pressure wave in a bar",                   example="E18_Explicit_wave_propagation.jl"),
  (file="fsi_flag.jl",               title="Turek–Hron FSI2 monolithic P2/P2/P1", example="E20_FSI_flag.jl"),
  (file="fsi_flag_stabilised.jl",    title="Turek–Hron FSI2 monolithic stabilised P1/P1/P1", example="E20_FSI_flag.jl"),
  (file="fsi_flag_staggered.jl",     title="Turek–Hron FSI2, staggered stabilised P1/P1/P1", example="E20_FSI_flag.jl"),
  (file="fracture_plate.jl",         title="Brittle fracture of a notched plate with a hole", example="E09_hMRE_vacuum_staggered.jl"),
  (file="bloch_floquet.jl",          title="Band gaps of a periodic material: waves in a unit cell", example="E21_Bloch_Floquet.jl"),
  (file="mre_homogenisation.jl",     title="Homogenisation of a magnetorheological elastomer: chains against random particles", example="E22_MRE_homogenisation.jl"),
  (file="flexoelectric_cantilever.jl", title="Bending a soft beam with flexoelectricity", example="E23_Flexoelectric_cantilever.jl"),
]

"""
    TUTORIALS

The validation examples (in `validation/`), internal checks of HyperFEM run by the test suite in a reduced form and
not published in the documentation. One entry each: `number`, script `file`, `title` and `group` (`:basics`,
`:coupled`, `:contact`, `:fluids`, `:solvers`, `:dynamics`); the test suite groups them by `group`.
"""
const TUTORIALS = [
  (number=1,  file="E01_Poisson.jl",                     title="Poisson equation",                                   group=:basics),
  (number=2,  file="E02_Hyperelastic_stretch.jl",        title="Uniaxial stretch of a hyperelastic bar",             group=:basics),
  (number=3,  file="E03_Fibre_reinforced_cylinder.jl",   title="Fibre-reinforced cylinder under internal pressure",  group=:basics),
  (number=4,  file="E04_ElectroMechanics.jl",            title="Electro-mechanics of a dielectric elastomer",        group=:coupled),
  (number=5,  file="E05_ElectroMechanics_anisotropic.jl", title="Anisotropic electro-mechanics",                     group=:coupled),
  (number=6,  file="E06_ThirdMedium_contact.jl",         title="Third-medium contact",                               group=:contact),
  (number=8,  file="E08_MagnetoMechanical_beam.jl",      title="Magneto-mechanical hMRE beam",                       group=:coupled),
  (number=9,  file="E09_hMRE_vacuum_staggered.jl",       title="hMRE beam in vacuum: staggered solution",            group=:coupled),
  (number=10, file="E10_Stokes.jl",                      title="Stokes flow around a cylinder",                      group=:fluids),
  (number=11, file="E11_NavierStokes_transient.jl",      title="Transient Navier–Stokes flow around a cylinder",     group=:fluids),
  (number=12, file="E12_Aorta_blood_flow.jl",            title="Pulsatile blood flow in a patient aorta",            group=:fluids),
  (number=13, file="E13_Solvers.jl",                     title="Linear solvers for large problems",                  group=:solvers),
  (number=14, file="E14_Multigrid.jl",                   title="Geometric h- and p-multigrid",                       group=:solvers),
  (number=15, file="E15_Elastodynamics.jl",              title="Elastodynamics: free vibration of a cantilever",     group=:dynamics),
  (number=16, file="E16_ViscoElectroMechanics.jl",       title="Visco-electro-mechanics: creep of a dielectric bimorph", group=:dynamics),
  (number=17, file="E17_ThermoMechanics.jl",             title="Thermo-mechanics: transient heat conduction and thermal expansion", group=:coupled),
  (number=18, file="E18_Explicit_wave_propagation.jl",   title="Explicit dynamics: wave propagation in a bar",        group=:dynamics),
  (number=19, file="E19_Constitutive_models.jl",         title="Constitutive models: energies, stresses and tangents", group=:basics),
  (number=20, file="E20_FSI_flag.jl",                    title="Fluid–structure interaction: the Turek–Hron flag (monolithic ALE)", group=:fluids),
  (number=21, file="E21_Bloch_Floquet.jl",               title="Bloch–Floquet waves on a periodic unit cell",         group=:dynamics),
  (number=22, file="E22_MRE_homogenisation.jl",          title="Homogenisation of a particle-filled elastomer on a periodic cell", group=:basics),
  (number=23, file="E23_Flexoelectric_cantilever.jl",     title="Flexoelectric soft cantilever bent by a voltage (micromorphic, finite strain)", group=:coupled),
]

"""
Absolute path of a script: the short tutorial named `n` (its file name without `.jl`, e.g. `"hyperelastic_stretch"`),
or the validation example with number `n` or whose file name starts with `n` (e.g. `"E02"`).
"""
function tutorial_path(n)
  if n isa AbstractString
    s = filter(t -> splitext(t.file)[1] == n, SHORT_TUTORIALS)
    isempty(s) || return joinpath(dirname(@__DIR__), "tutorials", only(s).file)
  end
  ts = n isa Integer ? filter(t -> t.number == n, TUTORIALS) : filter(t -> startswith(t.file, n), TUTORIALS)
  length(ts) == 1 || throw(ArgumentError("no single script for $(repr(n)): tutorials " *
    join((splitext(t.file)[1] for t in SHORT_TUTORIALS), ", ") * "; validation examples E01…E23 (number or prefix)"))
  joinpath(dirname(@__DIR__), "validation", only(ts).file)
end

"""
    run_tutorial(n; fast=false)

Run a script in a fresh module: a short tutorial (`"hyperelastic_stretch"`) or a validation example (number or
file-name prefix such as `"E02"`). With `fast = true` a validation example runs the reduced case of the test suite (environment variable `HYPERFEM_TUTORIALS_FAST=1`). Returns the module, whose
global variables hold the results of the script.
"""
function run_tutorial(n; fast::Bool=false)
  file = tutorial_path(n)
  m = Module(Symbol(splitext(basename(file))[1]))
  withenv("HYPERFEM_TUTORIALS_FAST" => (fast ? "1" : "0")) do
    Base.include(m, file)
  end
  m
end

end # module
