# Mesh of the Turek & Hron (2006) fluid-structure benchmark: a channel with a rigid cylinder and an elastic flag clamped
# to its downstream side. Used by the FSI tutorial.
#
#   julia --project=. data/models/turek_fsi.jl          # h = 0.03: writes data/models/turek_fsi.msh
#   julia --project=. data/models/turek_fsi.jl 0.02     # another far-field size: data/models/turek_fsi_h0.02.msh
#
# Channel 2.5 × 0.41, cylinder of radius 0.05 centred at C = (0.2, 0.2), flag of length 0.35 (its tip at x = 0.6) and
# thickness 0.02 around the axis y = 0.2. The flag is clamped on the short arc of the circle between its two corners
# (0.2 + 0.05 cos θ0, 0.2 ± 0.01), so the fluid and the solid meshes share the nodes of the interface. Element sizes:
# h in the far field, 0.01 around the cylinder, 0.005 on the flag (four elements across its thickness). Linear triangles.
#
# Physical surfaces: "fluid", "solid". Physical curves (their end points are included): "inlet" (x = 0), "outlet"
# (x = 2.5), "wall" (y = 0 and y = 0.41; the corners of the inlet and the outlet belong to the wall too), "cylinder"
# (the free part of the circle), "clamp" (the arc where the flag is attached) and "interface" (the three free sides of
# the flag). Control points of the benchmark: A = (0.6, 0.2), the tip of the flag; B = (0.15, 0.2), in front of the cylinder.

using GridapGmsh: gmsh

function turek_fsi(h::Real; file=joinpath(@__DIR__, h == 0.03 ? "turek_fsi.msh" : "turek_fsi_h$(h).msh"))
  gmsh.initialize()
  gmsh.option.setNumber("General.Terminal", 0)
  gmsh.model.add("turek_fsi")
  geo = gmsh.model.geo
  L, H, cx, cy, r, xtip, t = 2.5, 0.41, 0.2, 0.2, 0.05, 0.6, 0.02
  hc, hs = 0.01, t / 4
  xb = cx + sqrt(r^2 - (t / 2)^2)                        # the flag meets the circle at (xb, cy ± t/2)

  p1 = geo.addPoint(0, 0, 0, h); p2 = geo.addPoint(L, 0, 0, h); p3 = geo.addPoint(L, H, 0, h); p4 = geo.addPoint(0, H, 0, h)
  bottom = geo.addLine(p1, p2); outlet = geo.addLine(p2, p3); top = geo.addLine(p3, p4); inlet = geo.addLine(p4, p1)

  c0 = geo.addPoint(cx, cy, 0, hc)
  pt = geo.addPoint(xb, cy + t / 2, 0, hs); pb = geo.addPoint(xb, cy - t / 2, 0, hs)
  pN = geo.addPoint(cx, cy + r, 0, hc); pW = geo.addPoint(cx - r, cy, 0, hc); pS = geo.addPoint(cx, cy - r, 0, hc)
  a1 = geo.addCircleArc(pt, c0, pN); a2 = geo.addCircleArc(pN, c0, pW)              # free part of the cylinder, counter-clockwise
  a3 = geo.addCircleArc(pW, c0, pS); a4 = geo.addCircleArc(pS, c0, pb)              # from the upper to the lower corner of the flag
  clamp = geo.addCircleArc(pb, c0, pt)                                              # short arc under the flag

  q1 = geo.addPoint(xtip, cy - t / 2, 0, hs); q2 = geo.addPoint(xtip, cy + t / 2, 0, hs)
  fb = geo.addLine(pb, q1); ftip = geo.addLine(q1, q2); ft = geo.addLine(q2, pt)   # lower side, tip and upper side

  solid = geo.addPlaneSurface([geo.addCurveLoop([fb, ftip, ft, -clamp])])
  fluid = geo.addPlaneSurface([geo.addCurveLoop([bottom, outlet, top, inlet]), geo.addCurveLoop([a1, a2, a3, a4, fb, ftip, ft])])
  geo.synchronize()

  gmsh.model.addPhysicalGroup(2, [fluid], 1, "fluid")
  gmsh.model.addPhysicalGroup(2, [solid], 2, "solid")
  gmsh.model.addPhysicalGroup(1, [inlet], 3, "inlet"); gmsh.model.addPhysicalGroup(0, [p1, p4], 3, "inlet")
  gmsh.model.addPhysicalGroup(1, [outlet], 4, "outlet"); gmsh.model.addPhysicalGroup(0, [p2, p3], 4, "outlet")
  gmsh.model.addPhysicalGroup(1, [bottom, top], 5, "wall"); gmsh.model.addPhysicalGroup(0, [p1, p2, p3, p4], 5, "wall")
  gmsh.model.addPhysicalGroup(1, [a1, a2, a3, a4], 6, "cylinder"); gmsh.model.addPhysicalGroup(0, [pN, pW, pS], 6, "cylinder")
  gmsh.model.addPhysicalGroup(1, [clamp], 7, "clamp"); gmsh.model.addPhysicalGroup(0, [pt, pb], 7, "clamp")
  gmsh.model.addPhysicalGroup(1, [fb, ftip, ft], 8, "interface"); gmsh.model.addPhysicalGroup(0, [q1, q2], 8, "interface")

  gmsh.model.mesh.generate(2)
  gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
  _, tags, _ = gmsh.model.mesh.getElements(2)
  println("triangles: ", sum(length, tags), ", nodes: ", length(gmsh.model.mesh.getNodes()[1]))
  gmsh.write(file)
  gmsh.finalize()
  println("written $file")
end

if abspath(PROGRAM_FILE) == @__FILE__
  turek_fsi(isempty(ARGS) ? 0.03 : parse(Float64, ARGS[1]))
end
