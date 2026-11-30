"""Flat-pack kit: split a finished (resolved, metres) ornament into face-up wall panels, an upright roof piece, a base
and flat railings, so the walls print in ~20 layers instead of ~900 (whole spools only: face-up inlays cannot use
layer-alternation colour mixes).

Geometry, for a convex footprint described by its facade planes d_k(p) = p.n_k - s_k (outward normals n_k):
  * f(p) = max_k d_k(p) ~ signed distance to the footprint prism.
  * wall panel k = solids with z <= z_roof, f >= -T and d_k = f (mitred corners: the bisector planes d_k = d_j), minus
    the roof seat below.
  * roof seat: the roof piece reaches down into the wall box as a 45-degree frustum {z_roof - T <= z, f <= z - z_roof}
    (minus clearance), and the panel tops are bevelled to match, so the roof locates itself and still prints upright
    without a horizontal ledge.
  * base: a 1 mm plate on the full footprint with a plug that fits inside the panels.
  * front railings (open lattices standing off the facade) are cut away by the builder and laid flat here.
"""
from __future__ import annotations
import os, json, datetime, zipfile, math
import numpy as np, trimesh
from shapely.geometry import box as sbox, Polygon
import orn
from orn import Manifold, union, to_trimesh

BIG = 200.0


def footprint_poly(facades, off):
    """Convex polygon {d_k <= off for all k} (2D, metres)."""
    P = sbox(-BIG, -BIG, BIG, BIG)
    for n, s in facades:
        n2 = np.asarray(n[:2], float)
        t = np.array([-n2[1], n2[0]])
        c = n2 * (s + off)                       # a point on the line d = off
        half = Polygon([c + t * BIG * 4, c - t * BIG * 4, c - t * BIG * 4 - n2 * BIG * 4, c + t * BIG * 4 - n2 * BIG * 4])
        P = P.intersection(half)
    return P


def prism(poly, z0, z1):
    return Manifold.extrude(orn.cs_shapely(poly), z1 - z0).translate([0, 0, z0])


def frustum(facades, z0, z1, off0, off1):
    """Convex solid between cross-sections {f <= off0} at z0 and {f <= off1} at z1."""
    a = np.array(footprint_poly(facades, off0).exterior.coords)[:-1]
    b = np.array(footprint_poly(facades, off1).exterior.coords)[:-1]
    pts = np.vstack([np.c_[a, np.full(len(a), z0)], np.c_[b, np.full(len(b), z1)]])
    return Manifold.hull_points(pts.tolist())


def keep(s, n, off):
    """Part of s with n . p >= off."""
    return s.trim_by_plane(list(map(float, n)), float(off))


def orient_face_up(n):
    """Rotation (3x3) taking outward normal n -> +z, facade u -> +x."""
    n = np.array([n[0], n[1], 0.0]); n /= np.linalg.norm(n)
    u = np.array([-n[1], n[0], 0.0]); w = np.cross(n, u)
    return np.vstack([u, w, n])


def apply(m: Manifold, R=None, scale=1.0):
    m = m.scale([scale] * 3)
    if R is None: return m
    M = np.c_[R, np.zeros(3)]
    return m.transform(M.tolist())


def clean(m: Manifold, min_vol):
    if m.is_empty(): return m
    return union([c for c in m.decompose() if c.volume() >= min_vol])


def build(solids: dict, facades: dict, S: float, T: float, z_roof: float, rails=(), clearance_mm=0.15,
          base_mm=1.0, plug_mm=2.5, base_key='white', plug_key='brick'):
    """solids: colour -> Manifold (metres, resolved). facades: name -> (n, s). S: mm per metre. T: panel thickness (m).
    rails: list of (n, Manifold) pieces to lay flat. Returns list of (piece name, {colour: Manifold in mm, print pose})
    plus an exploded assembly {colour: Manifold mm} for previews."""
    F = list(facades.values()); names = list(facades)
    cl = clearance_mm / S
    zlo = -1.0
    inner = prism(footprint_poly(F, -T), zlo, z_roof + 0.01)
    seat = frustum(F, z_roof - T, z_roof + 1e-4, -T, 0.0)                 # wall side of the 45-degree joint
    seat_cl = frustum(F, z_roof - T, z_roof + 1e-4, -T - cl, -cl)             # roof side, with clearance
    pieces, exploded = [], {}

    def add_exploded(col, m):
        exploded.setdefault(col, []).append(m)

    # ---- wall panels
    for i, k in enumerate(names):
        n, s = F[i]
        n3 = np.array([n[0], n[1], 0.0]); n3 /= np.linalg.norm(n3)
        part = {}
        for col, sol in solids.items():
            m = keep(sol, [0, 0, -1], -z_roof)                              # z <= z_roof
            m = keep(m, n3, s - T)                                         # d_k >= -T
            for j, (nj, sj) in enumerate(F):
                if j == i: continue
                nj3 = np.array([nj[0], nj[1], 0.0]); nj3 /= np.linalg.norm(nj3)
                m = keep(m, n3 - nj3, s - sj)                              # d_k >= d_j
            m = m - inner - seat
            m = clean(m, 1e-6)
            if not m.is_empty(): part[col] = m
        if not part: continue
        R = orient_face_up(n3)
        pose = {c: apply(m, R, S) for c, m in part.items()}
        pieces.append((f'wall-{k}', pose))
        for c, m in part.items(): add_exploded(c, m.translate((n3 * 2.0).tolist()).scale([S] * 3))

    # ---- roof (upright)
    roof_region = union([prism(sbox(-BIG, -BIG, BIG, BIG), z_roof, BIG), seat_cl])
    part = {}
    for col, sol in solids.items():
        m = clean(sol ^ roof_region, 1e-6)
        if not m.is_empty(): part[col] = m
    # the seat frustum is the building interior: make sure it is solid (it is, for a solid body) and one colour
    filled = union(list(part.values()))
    gap = seat_cl - filled
    if not gap.is_empty() and gap.volume() > 1e-6: part[plug_key] = union([part.get(plug_key, Manifold()), gap])
    pieces.append(('roof', {c: m.scale([S] * 3) for c, m in part.items()}))
    for c, m in part.items(): add_exploded(c, m.translate([0, 0, 2.5]).scale([S] * 3))

    # ---- base: thin plate on the full footprint + plug inside the panels
    plate = prism(footprint_poly(F, 0.0), -base_mm / S, 0.0)
    plug = prism(footprint_poly(F, -T - cl), 0.0, plug_mm / S)
    pieces.append(('base', {base_key: union([plate, plug]).scale([S] * 3)}))
    add_exploded(base_key, union([plate, plug]).translate([0, 0, -2.5]).scale([S] * 3))

    # ---- railings, flat
    for ri, (n, m) in enumerate(rails):
        n3 = np.array([n[0], n[1], 0.0]); n3 /= np.linalg.norm(n3)
        pieces.append((f'rail-{ri + 1:02d}', {'dark': apply(m, orient_face_up(n3), S)}))
        add_exploded('dark', m.translate((n3 * 2.0).tolist()).scale([S] * 3))
    return pieces, {c: union(v) for c, v in exploded.items()}


# ---------------------------------------------------------------- layout + 3mf

def layout(pieces, bed=(270.0, 270.0), gap=4.0, margin=8.0):
    """Shelf-pack pieces (each laid on z=0) onto the bed; returns [(name, {col: trimesh})] translated into place."""
    items = []
    for name, part in pieces:
        tms = {c: to_trimesh(m) for c, m in part.items() if not m.is_empty()}
        allv = np.vstack([t.vertices for t in tms.values()])
        mn, mx = allv.min(0), allv.max(0)
        # lay the long side along x
        if (mx[1] - mn[1]) > (mx[0] - mn[0]) * 1.05:
            Rz = trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1])
            for t in tms.values(): t.apply_transform(Rz)
            allv = np.vstack([t.vertices for t in tms.values()]); mn, mx = allv.min(0), allv.max(0)
        for t in tms.values(): t.apply_translation(-mn)
        items.append((name, tms, mx - mn))
    items.sort(key=lambda it: -it[2][1])
    x, y, row_h = margin, margin, 0.0
    out = []
    for name, tms, size in items:
        if x + size[0] > bed[0] - margin:
            x, y, row_h = margin, y + row_h + gap, 0.0
        for t in tms.values(): t.apply_translation([x, y, 0])
        out.append((name, tms))
        x += size[0] + gap; row_h = max(row_h, size[1])
    fits = y + row_h <= bed[1] - margin
    return out, fits


def write_kit_3mf(path, title, placed, palette):
    """One object per piece (one part per colour), all on plate 1, extruder = palette position."""
    keys = [k for k, _ in palette]; hexes = dict(palette)
    xml_objs, cfg_objs, inst, build = [], [], [], []
    oid = 1
    for name, tms in placed:
        comps = []
        allv = np.vstack([t.vertices for t in tms.values()]); c = (allv.min(0) + allv.max(0)) / 2; c[2] = allv.min(0)[2]
        for col in keys:
            if col not in tms: continue
            t = tms[col]
            v = '\n'.join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in t.vertices - c)
            f = '\n'.join(f'<triangle v1="{a}" v2="{b}" v3="{d}"/>' for a, b, d in t.faces)
            xml_objs.append(f'<object id="{oid}" name="{col}" type="model"><mesh><vertices>\n{v}\n</vertices><triangles>\n{f}\n</triangles></mesh></object>')
            comps.append((oid, col)); oid += 1
        parent = oid; oid += 1
        xml_objs.append(f'<object id="{parent}" name="{name}" type="model"><components>' +
                        ''.join(f'<component objectid="{i}"/>' for i, _ in comps) + '</components></object>')
        build.append(f'<item objectid="{parent}" transform="1 0 0 0 1 0 0 0 1 {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" printable="1"/>')
        parts_cfg = ''.join(f'<part id="{i}" subtype="normal_part"><metadata key="name" value="{col} ({hexes[col]})"/>'
                            f'<metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
                            f'<metadata key="extruder" value="{keys.index(col) + 1}"/></part>' for i, col in comps)
        cfg_objs.append(f'<object id="{parent}"><metadata key="name" value="{name}"/><metadata key="extruder" value="1"/>{parts_cfg}</object>')
        inst.append(f'<model_instance><metadata key="object_id" value="{parent}"/><metadata key="instance_id" value="0"/>'
                    f'<metadata key="identify_id" value="{parent}"/></model_instance>')
    model = f'''<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">
<metadata name="Application">map-recall2 ornament builder</metadata>
<metadata name="BambuStudio:3mfVersion">1</metadata>
<metadata name="Title">{title}</metadata>
<metadata name="CreationDate">{datetime.date.today().isoformat()}</metadata>
<resources>
{chr(10).join(xml_objs)}
</resources>
<build>{''.join(build)}</build>
</model>'''
    cfg = f'''<?xml version="1.0" encoding="UTF-8"?>
<config>
{chr(10).join(cfg_objs)}
  <plate><metadata key="plater_id" value="1"/><metadata key="locked" value="false"/>{''.join(inst)}</plate>
</config>'''
    project = json.dumps({"from": "project", "name": title, "filament_colour": ['#' + hexes[k].upper() for k in keys],
                          "filament_type": ["PLA"] * len(keys)}, indent=4)
    ct = '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/><Default Extension="config" ContentType="text/xml"/><Default Extension="png" ContentType="image/png"/></Types>'''
    rels = '''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'''
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', ct); z.writestr('_rels/.rels', rels)
        z.writestr('3D/3dmodel.model', model); z.writestr('Metadata/model_settings.config', cfg)
        z.writestr('Metadata/filament_colours.txt', ';'.join('#' + hexes[k].upper() for k in keys) + '\n')
        z.writestr('Metadata/project_settings.config', project)


def report(placed):
    """Per piece: size, layers at 0.1/0.2 mm, >45-degree overhang area (print pose), colours."""
    rep = {}
    for name, tms in placed:
        U = to_trimesh(union([orn.to_manifold(t) for t in tms.values()]))     # colour interfaces are not overhangs
        mn, mx = U.bounds
        n = U.face_normals; a = U.area_faces; zc = U.triangles_center[:, 2]
        over = (n[:, 2] < -0.72) & (zc > mn[2] + 0.3)
        rep[name] = dict(size_mm=(mx - mn).round(1).tolist(), colours=sorted(tms), overhang_mm2=round(float(a[over].sum()), 1),
                         overhang_by_z={int(z): round(float(a[over][np.round(zc[over] - mn[2]).astype(int) == z].sum()), 1)
                                        for z in np.unique(np.round(zc[over] - mn[2]).astype(int))})
    return rep


def finish_kit(model, S, out_dir, facades, T, z_roof, rails=(), ring=None):
    """model: orn.Model in metres with physical colours only. ring: kwargs for orn.hanging_ring + 'key'."""
    os.makedirs(out_dir, exist_ok=True)
    solids = {k: v for k, v in model.resolve().items() if not v.is_empty()}
    if ring:
        rk = ring.pop('key')
        body = union(list(solids.values()))
        ring_m, boss, _ = orn.hanging_ring(body, S, **ring)
        taken = union([v for k, v in solids.items() if k != rk])
        solids[rk] = union([solids[rk], union([ring_m, boss]) - taken])
    pieces, exploded = build(solids, facades, S, T, z_roof, rails)
    placed, fits = layout(pieces)
    write_kit_3mf(os.path.join(out_dir, f'{model.name}.3mf'), model.name, placed, model.palette)
    hexes = dict(model.palette)
    adir = os.path.join(out_dir, 'exploded'); os.makedirs(adir, exist_ok=True)
    for c, m in exploded.items(): to_trimesh(m).export(os.path.join(adir, f'{model.name}__{c}__{hexes[c]}.stl'))
    pdir = os.path.join(out_dir, 'plate'); os.makedirs(pdir, exist_ok=True)
    for c in hexes:
        ms = [tms[c] for _, tms in placed if c in tms]
        if ms: trimesh.util.concatenate(ms).export(os.path.join(pdir, f'{model.name}__{c}__{hexes[c]}.stl'))
    rep = dict(fits_one_plate=bool(fits), pieces=report(placed))
    json.dump(rep, open(os.path.join(out_dir, f'{model.name}-report.json'), 'w'), indent=1)
    return rep
