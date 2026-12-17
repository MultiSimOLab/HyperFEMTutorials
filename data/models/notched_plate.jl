# Mesh of the notched plate with a hole used for brittle fracture (Ambati, Gerasimov and De Lorenzis 2015). Units: mm.
# Used by the fracture tutorial.
#
#   julia --project=. data/models/notched_plate.jl         # h = 1: writes data/models/notched_plate.msh
#   julia --project=. data/models/notched_plate.jl 0.5     # another size: data/models/notched_plate_h0.5.msh
#
# Plate 65 × 120 with a notch 10 × 0.5 on its left side at y = 65, a hole of radius 10 centred at (36.5, 51) and two
# loading pins of radius 5 centred at (20, 20) and (20, 100). The pins are meshed too (they are loaded at their centre
# nodes, so they can rotate). Uniform element size h everywhere; linear triangles.
#
# Physical surfaces: "plate", "pins". Physical points: "pin_bottom", "pin_top" (the centres of the pins).

using GridapGmsh: gmsh

function notched_plate(h::Real; file=joinpath(@__DIR__, h == 1 ? "notched_plate.msh" : "notched_plate_h$(h).msh"))
  gmsh.initialize()
  gmsh.option.setNumber("General.Terminal", 0)
  gmsh.model.add("notched_plate")
  geo = gmsh.model.geo
  W, H, a, w = 65.0, 120.0, 10.0, 0.5
  P(x, y) = geo.addPoint(x, y, 0, h)
  p = [P(0, 0), P(W, 0), P(W, H), P(0, H), P(0, 65 + w / 2), P(a, 65 + w / 2), P(a, 65 - w / 2), P(0, 65 - w / 2)]
  outer = [geo.addLine(p[i], p[mod1(i + 1, 8)]) for i in 1:8]
  function circle(cx, cy, r)
    c = P(cx, cy)
    q = [P(cx + r, cy), P(cx, cy + r), P(cx - r, cy), P(cx, cy - r)]
    c, [geo.addCircleArc(q[i], c, q[mod1(i + 1, 4)]) for i in 1:4]
  end
  _, hole = circle(36.5, 51.0, 10.0)
  cb, pinb = circle(20.0, 20.0, 5.0)
  ct, pint = circle(20.0, 100.0, 5.0)
  lb, lt = geo.addCurveLoop(pinb), geo.addCurveLoop(pint)
  plate = geo.addPlaneSurface([geo.addCurveLoop(outer), geo.addCurveLoop(hole), lb, lt])
  sb, st = geo.addPlaneSurface([lb]), geo.addPlaneSurface([lt])
  geo.synchronize()
  gmsh.model.mesh.embed(0, [cb], 2, sb)
  gmsh.model.mesh.embed(0, [ct], 2, st)
  gmsh.model.addPhysicalGroup(2, [plate], 1, "plate")
  gmsh.model.addPhysicalGroup(2, [sb, st], 2, "pins")
  gmsh.model.addPhysicalGroup(0, [cb], 3, "pin_bottom")
  gmsh.model.addPhysicalGroup(0, [ct], 4, "pin_top")
  f = gmsh.model.mesh.field                                    # the same size h everywhere
  c = f.add("MathEval")
  f.setString(c, "F", string(float(h)))
  f.setAsBackgroundMesh(c)
  for o in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")
    gmsh.option.setNumber("Mesh." * o, 0)
  end
  gmsh.option.setNumber("Mesh.Algorithm", 6)
  gmsh.model.mesh.generate(2)
  gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
  _, tags, _ = gmsh.model.mesh.getElements(2)
  println("h = $h: ", sum(length, tags), " triangles, ", length(gmsh.model.mesh.getNodes()[1]), " nodes → ", file)
  gmsh.write(file)
  gmsh.finalize()
end

notched_plate(isempty(ARGS) ? 1 : parse(Float64, ARGS[1]))
