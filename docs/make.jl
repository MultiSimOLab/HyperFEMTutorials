# Builds the documentation: one page and one Jupyter notebook per short tutorial, tutorials/<name>.jl, generated with
# Literate (the code is not executed). The validation examples are internal checks and are not published. Usage, from
# the repository root:
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#   julia --project=docs docs/make.jl              # HTML in docs/build
#   julia --project=docs docs/make.jl notebooks    # only the notebooks, in notebooks/ at the repository root
using Literate

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "src", "HyperFEMTutorials.jl"))
using .HyperFEMTutorials: SHORT_TUTORIALS

const REPO = "https://github.com/MultiSimOLab/HyperFEMTutorials"
const SITE = "https://multisimolab.github.io/HyperFEMTutorials/dev"
const NBVIEWER = "https://nbviewer.org/urls/multisimolab.github.io/HyperFEMTutorials/dev/notebooks"

short = filter(t -> isfile(joinpath(ROOT, "tutorials", t.file)), SHORT_TUTORIALS)
stem(t) = splitext(t.file)[1]

# Links under the title of every page (markdown only: `#md` lines are dropped from the notebooks)
function add_links(t)
  content -> replace(content, r"^(# # [^\n]*\n)"m =>
    SubstitutionString("\\1#md #\n#md # [Source]($REPO/blob/main/tutorials/$(t.file)) · " *
                       "[Notebook]($SITE/notebooks/$(stem(t)).ipynb) · " *
                       "[nbviewer]($NBVIEWER/$(stem(t)).ipynb)\n"); count=1)
end

notebooks_only = "notebooks" in ARGS
nbdir = notebooks_only ? joinpath(ROOT, "notebooks") : joinpath(@__DIR__, "src", "notebooks")
for t in short
  file = joinpath(ROOT, "tutorials", t.file)
  Literate.notebook(file, nbdir; name=stem(t), execute=false, credit=false)
  notebooks_only && continue
  Literate.markdown(file, joinpath(@__DIR__, "src", "tutorials"); name=stem(t), execute=false, credit=false,
                    documenter=true, codefence="```julia" => "```", preprocess=add_links(t))
end
notebooks_only && exit()

using Documenter

pages = Any["Home" => "index.md",
            "Tutorials" => Any["$i · $(t.title)" => joinpath("tutorials", stem(t) * ".md") for (i, t) in enumerate(short)]]
push!(pages, "Running and testing" => "running.md")

makedocs(;
  sitename = "HyperFEM tutorials",
  authors = "MultiSimOLab",
  repo = Remotes.GitHub("MultiSimOLab", "HyperFEMTutorials"),
  format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true", canonical = SITE,
                           edit_link = "main", size_threshold_warn = 400 * 2^10, size_threshold = 800 * 2^10,
                           mathengine = Documenter.MathJax3()),
  pages,
  warnonly = [:missing_docs, :cross_references],
  checkdocs = :none,
)

deploydocs(; repo = "github.com/MultiSimOLab/HyperFEMTutorials.git", devbranch = "main", push_preview = false)
