# Running and testing

## Running a tutorial or a validation example

From the root of a clone of the repository, after `julia --project=. -e 'using Pkg; Pkg.instantiate()'`:

```
julia -t 4 --project=. tutorials/hyperelastic_stretch.jl
julia -t 4 --project=. validation/E02_Hyperelastic_stretch.jl
```

Every script is self-contained. The tutorials write their results to `results/<tutorial>/`, the validation examples
(VTK files, CSV tables) to `data/sims/<example>/`; neither is versioned; open the `.pvd` collections with [ParaView](https://www.paraview.org/). The files of a run are named
by its post-processor and the step, `<name>_0001.vtu`, `<name>_0002.vtu`, ..., and listed with their load factor or time in `<name>.pvd`. Several tutorials assemble
or solve with threads: start Julia with `-t 4` or `-t auto`.

From the Julia REPL the same can be done with

```julia
using HyperFEMTutorials
run_tutorial("hyperelastic_stretch")   # a tutorial
run_tutorial(2)                         # a validation example, or run_tutorial("E02")
run_tutorial(2; fast=true)              # its reduced case
```

## Reduced cases

With the environment variable `HYPERFEM_TUTORIALS_FAST=1` every validation example runs a reduced case (coarser mesh, fewer
steps) that finishes in a few minutes at most. The test suite uses them.

## Notebooks

Each tutorial page links to a Jupyter notebook generated from the same script. To open them install
[IJulia](https://github.com/JuliaLang/IJulia.jl) and generate the notebooks inside your clone, so that the relative
paths to `data/` work:

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl notebooks     # writes notebooks/<name>.ipynb and notebooks/E<NN>_<Name>.ipynb
```

The notebooks are not executed: run the cells in order. Select a Julia kernel with threads (for example created
with `IJulia.installkernel("Julia 4 threads", env=Dict("JULIA_NUM_THREADS" => "4"))`) and activate the project of
the repository in the first cell (`using Pkg; Pkg.activate("..")`).

## Tests

```
julia -t 4 --project=. -e 'using Pkg; Pkg.test()'
```

runs every tutorial as published and every validation example in its reduced case, each in a fresh module; their
`@assert`s are the tests. Environment variables: `HYPERFEM_TUTORIALS_GROUP` (`tutorials`, `basics`, `coupled`,
`contact`, `fluids`, `solvers`, `dynamics`), `HYPERFEM_TUTORIALS_ONLY` (comma-separated prefixes, e.g. `E02,E10` or
`hyperelastic`), `HYPERFEM_TUTORIALS_FAST=0`
(the documented cases) and `HYPERFEM_TUTORIALS_PETSC=0` (skip the parts that use PETSc).

## PETSc

The solver tutorials use PETSc through GridapPETSc. The project pins `PETSc_jll` to 3.22.1, the version these tutorials are
tested with (newer builds failed to load on macOS with GridapPETSc 0.5.8); with `HYPERFEM_TUTORIALS_PETSC=0` those
parts are skipped.

## Threads of the linear algebra

Julia's OpenBLAS starts one thread per core by default. When several Julia processes run at the same time (for
example several tutorials, or the test groups in parallel), the sparse LU factorisations compete for the cores and
can become many times slower. Limit the BLAS threads in that case, e.g.

```
OPENBLAS_NUM_THREADS=4 julia -t 4 --project=. validation/E13_Solvers.jl
```

The times written in the headers of the tutorials were measured with 4 Julia threads and 4 BLAS threads
(Apple M5 Max).
