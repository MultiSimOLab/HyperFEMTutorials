# Runs every short tutorial as published and every validation example (internal checks) in its reduced (FAST) form, each in a fresh
# module, in one process (the compilation of Gridap and HyperFEM is shared). The checks are the `@assert`s of each.
#   HYPERFEM_TUTORIALS_GROUP = tutorials | basics | coupled | contact | fluids | solvers | dynamics | all (default)
#   HYPERFEM_TUTORIALS_ONLY  = comma-separated file prefixes, e.g. "E02,E10" or "hyperelastic"
#   HYPERFEM_TUTORIALS_FAST  = 0 runs the documented (full) cases instead
#   HYPERFEM_TUTORIALS_PETSC = 0 skips the PETSc parts (read by the tutorials that use it)
using Test
using HyperFEMTutorials
using Printf

group = Symbol(get(ENV, "HYPERFEM_TUTORIALS_GROUP", "all"))
only_ = filter(!isempty, split(get(ENV, "HYPERFEM_TUTORIALS_ONLY", ""), ','))
fast = get(ENV, "HYPERFEM_TUTORIALS_FAST", "1") == "1"

wanted(file) = isempty(only_) || any(p -> startswith(file, p), only_)
selected = filter(t -> (group === :all || t.group === group) && wanted(t.file), TUTORIALS)
selected_short = filter(t -> group in (:all, :tutorials) && wanted(t.file), SHORT_TUTORIALS)

# The lists of scripts, the files, the README and the documentation index must agree. The validation examples are
# internal checks: they must not appear in the README or the documentation index.
@testset "list of tutorials" begin
  srcdir = dirname(pathof(HyperFEMTutorials))
  scripts = sort(filter(f -> occursin(r"^E\d\d_.*\.jl$", f), readdir(joinpath(srcdir, "..", "validation"))))
  @test sort([t.file for t in TUTORIALS]) == scripts
  @test allunique(t.number for t in TUTORIALS) && allunique(t.file for t in TUTORIALS)
  @test all(t -> startswith(t.file, "E" * lpad(t.number, 2, '0') * "_"), TUTORIALS)
  @test all(t -> t.group in (:basics, :coupled, :contact, :fluids, :solvers, :dynamics), TUTORIALS)
  readme = read(joinpath(srcdir, "..", "README.md"), String)
  @test !any(t -> occursin("validation/$(t.file)", readme), TUTORIALS)
  index = read(joinpath(srcdir, "..", "docs", "src", "index.md"), String)
  @test !any(t -> occursin(splitext(t.file)[1], index), TUTORIALS)
  # short tutorials: the scripts in tutorials/, each in the README and the index, each with the validation example that
  # checks the same problem, which their text does not link
  shortdir = joinpath(srcdir, "..", "tutorials")
  @test sort([t.file for t in SHORT_TUTORIALS]) == sort(filter(endswith(".jl"), readdir(shortdir)))
  @test all(t -> occursin("tutorials/$(t.file)", readme), SHORT_TUTORIALS)
  @test all(t -> occursin("tutorials/$(splitext(t.file)[1]).md", index), SHORT_TUTORIALS)
  @test all(t -> any(e -> e.file == t.example, TUTORIALS), SHORT_TUTORIALS)
  @test !any(t -> occursin(r"\bE\d\d\b|[Vv]alidation example", read(joinpath(shortdir, t.file), String)), SHORT_TUTORIALS)
end

times = Tuple{String,Float64,Bool}[]
# a short tutorial, as published, in a temporary folder (it writes its results to results/ where it runs)
@testset "Short tutorials" begin
  for t in selected_short
    log = tempname() * ".log"
    t0 = time()
    @testset "$(t.file)" begin
      ok = try
        cd(mktempdir()) do
          open(log, "w") do io
            redirect_stdout(io) do
              redirect_stderr(io) do
                run_tutorial(splitext(t.file)[1])
              end
            end
          end
        end
        true
      catch err
        println("---- $(t.file) failed; last lines of its output:")
        foreach(println, last(readlines(log), 40))
        showerror(stdout, err, catch_backtrace())
        println()
        false
      end
      @test ok
      push!(times, (t.file, time() - t0, ok))
    end
    GC.gc()
  end
end

isempty(selected) && isempty(selected_short) && error("no tutorial selected (HYPERFEM_TUTORIALS_GROUP = $group, HYPERFEM_TUTORIALS_ONLY = $(join(only_, ',')))")
isempty(selected) || @testset "HyperFEMTutorials" begin
  for t in selected
    file = tutorial_path(t.number)
    if !isfile(file)
      @warn "missing tutorial $(t.file)"
      @test_broken isfile(file)
      continue
    end
    log = tempname() * ".log"
    ok = false
    t0 = time()
    @testset "$(t.file)" begin
      ok = try
        open(log, "w") do io
          redirect_stdout(io) do
            redirect_stderr(io) do
              run_tutorial(t.number; fast)
            end
          end
        end
        true
      catch err
        println("---- $(t.file) failed; last lines of its output:")
        foreach(println, last(readlines(log), 40))
        showerror(stdout, err, catch_backtrace())
        println()
        false
      end
      @test ok
    end
    push!(times, (t.file, time() - t0, ok))
    GC.gc()
  end
end

println("\nTutorial times ($(fast ? "FAST" : "full"), $(Threads.nthreads()) threads):")
for (f, s, ok) in times
  @printf("  %-40s %8.1f s  %s\n", f, s, ok ? "ok" : "FAILED")
end
