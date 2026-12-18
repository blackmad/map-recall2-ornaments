"""Borssenburgplein 127, 1078 WB (pand 0363100012135055, 2002, Rivierenbuurt) -> ornament of the north end of the block.

The BAG pand is a 60 m C-shaped block; 127 is the ground-floor flat at its round north-west corner, behind the
"oneven 127 t/m 163" entrance on the Borssenburgplein front. David chose the north end (2026-12-18): the BAG
footprint north of the line from the bay at (6.36, 48.78) to the courtyard corner (17.99, 52.47), which is also where
the side-street roof steps down to 12.46 m NAP in 3DBAG.

Evidence (ref/0363100012135055/), local metres from RD (122270, 484560), heights above ground (maaiveld 0.48 NAP):
  * BAG footprint; 3DBAG LoD2.2 roofs: main 14.87, side-street bay 11.98, lift/stair box 16.19.
  * Amsterdam 2025 panoramas 03004/03005 rectified onto the north front (north-rect-2025.jpg, 50 px/m) and
    03016-03020 unrolled along the side-street polyline (west-unrolled-2025.jpg, 40 px/m). Both north views agree.
North front (u from the end of the round corner, eastwards): dark brick for two storeys west of the entrance and
round the corner, for one storey east of it, pale yellow brick above; window rows at h 0.8-2.45, 3.4-5.4, 6.3-8.3,
9.2-11.3, 12.1-14.2; a stack of recessed loggias (u 2.1-4.3) with glass balustrades; the entrance in a tall dark
niche (u 8.5-10.3) with the house-number plate to its left; a five-pane ground-floor window to the right.
Side street: blank round corner drum, a full-height glazed bay folding in a V (concrete ledge at 5.5 m), a second
drum, a pair of front doors under a concrete canopy with a slot between the drums above, then (cut) the lower drum
and glazed bay. Not modelled: downpipes, street lamp, soldier courses. Courtyard (no photos; none exist in the city panoramas): windows invented on the same rows; galleries on the
street arm's courtyard wall from the PDOK aerial. Cut face and east end (against the old 1930s block): blank.
Rework 2026-12-18 after a blind review: model extended south to three street-side units (cut behind the third
drum pair); per unit (aerial photo + panoramas) a floor-to-roof glazed bay folded in a W, two pale-brick drums
meeting at a slot, and a dark two-storey door bay with a concrete canopy in front of the slot. Reviewed blind against
the panoramas on Fable until it passed.
Palette: slot 1 is a beige/tan spool for the pale yellow brick (load it instead of brick), green unused, dark, white
+ roofmix for the roof and loop. Only the roofs need 0.1 mm layers.
"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, trimesh
from shapely.geometry import Polygon as SP, Point, LineString, box as sbox
import orn
from glbbuild import Frame

NAME, LETTERS, LIT = orn.variant_name('borssenburgplein-127')
assert not LIT, 'solid version only'
PALETTE = [('buff', 'C2AE84'), ('green', '2D9E59'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676')]
MIXES = {'roofmix': ('white', 'dark', 60)}
BAG = json.load(open(os.path.join(ROOT, 'ref', '0363100012135055', 'bag.json')))['geometrie']['coordinates'][0]
V = {i: np.array([x - 122270, y - 484560]) for i, (x, y) in enumerate(BAG)}   # BAG vertex numbers, local metres
QCUT = np.array([21.527, 36.881])      # on the courtyard wall 9-10, square to the arm from vertex 57
FP = [tuple(QCUT)] + [tuple(V[i]) for i in range(10, 58)]
ROOFS = json.load(open(os.path.join(ROOT, 'ref', '0363100012135055', 'roofs.json')))   # 3DBAG LoD2.2, z above ground
ZM = 14.87
S = float(os.environ.get('ORN_SCALE', 3.0))                  # mm per m
MM = 1 / S
TIN, RECESS = 0.8 * MM, 0.4 * MM
FW = max(0.09, 0.5 * MM)
print(f'scale 1:{1000 / S:.0f}, 1 mm = {MM:.3f} m')

m = orn.Model(NAME, PALETTE)
m.set_priority(['buff', 'green', 'dark', 'white', 'roofmix']); m.fixed_slots = True; m.mixes = MIXES
m.print_settings = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                        top_shell_layers='4', bottom_shell_layers='3')
blk = SP(FP)
cuts, inl, proud = [], [], []      # proud: white bits standing out of the wall (sills, ledges, canopy)

class Face:
    """A straight wall from P0 to P1 of the footprint; d = metres from P0 along it, s = metres out of the wall."""
    def __init__(self, P0, P1, out=None):
        self.P0 = np.asarray(P0, float); P1 = np.asarray(P1, float)
        self.L = np.linalg.norm(P1 - self.P0); self.t = (P1 - self.P0) / self.L
        n = np.array([self.t[1], -self.t[0]]); mid = (self.P0 + P1) / 2
        if (out is None and blk.contains(Point(*(mid + 0.05 * n)))) or (out is not None and np.dot(n, out) < 0): n = -n
        self.fr = Frame([n[0], n[1], 0]); self.sw = float(self.P0 @ n)
        self.uP0 = float(self.P0 @ self.fr.u[:2]); self.du = float(self.t @ self.fr.u[:2])
    def u(self, d0, d1):
        a, b = self.uP0 + d0 * self.du, self.uP0 + d1 * self.du; return min(a, b), max(a, b)
    def box(self, d0, d1, z0, z1, s0, s1):
        u0, u1 = self.u(d0, d1); return self.fr.box(u0, u1, z0, z1, self.sw + s0, self.sw + s1)

def window(f, d0, d1, z0, z1, mull=(), trans=(), sill=True, col='dark', depth=RECESS, frame=True, fw=None):
    FW_ = fw or FW
    """dark pane recessed in a white frame; mull/trans: fractions across / up the opening"""
    u0, u1 = f.u(d0, d1); fr, sw = f.fr, f.sw
    poly = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    cuts.append(fr.prism(poly, sw - depth - TIN, sw + 3))
    inl.append((col, fr.prism(poly, sw - depth - TIN, sw - depth)))
    if frame:
        ring = SP(poly).difference(SP(poly).buffer(-FW_, join_style=2))
        inl.append(('white', fr.prism(orn.cs_shapely(ring), sw - depth - TIN, sw - 0.05 * MM)))
    bars = [sbox(u0 + a * (u1 - u0) - FW_ / 2, z0, u0 + a * (u1 - u0) + FW_ / 2, z1) for a in mull]
    bars += [sbox(u0, z0 + a * (z1 - z0) - FW_ / 2, u1, z0 + a * (z1 - z0) + FW_ / 2) for a in trans]
    for b in bars: inl.append(('white', fr.prism(orn.cs_shapely(b), sw - depth - TIN, sw - depth + 0.1 * MM)))
    if sill: proud.append(fr.box(u0 - 0.04, u1 + 0.04, z0 - 0.1, z0, sw - 0.05, sw + 0.25 * MM))

def loggia(f, d0, d1, z0, z1, deep=1.0):
    """recessed balcony: opening cut `deep` into the wall, glazed back wall, glass balustrade with a white top rail"""
    u0, u1 = f.u(d0, d1); fr, sw = f.fr, f.sw
    cuts.append(fr.box(u0, u1, z0, z1, sw - deep, sw + 3))
    window(Face(f.P0 - deep * np.array([f.fr.n[0], f.fr.n[1]]), f.P0 - deep * np.array([f.fr.n[0], f.fr.n[1]]) + f.t),
           d0 + 0.25, d1 - 0.25, z0, z1 - 0.1, mull=(0.5,), trans=(0.75,), sill=False)
    inl.append(('white', fr.box(u0, u1, z0 + 0.95, z0 + 0.95 + 0.5 * MM, sw - 0.15 - TIN, sw - 0.15)))

# ------------------------------------------------------------------ massing
def ext(poly, z):
    gs = [g for g in getattr(poly, 'geoms', [poly]) if g.area > 0.05]
    return orn.union([orn.to_manifold(trimesh.creation.extrude_polygon(g, z)) for g in gs])
regions = []                                           # (polygon clipped to the model, roof height) from 3DBAG
for r in ROOFS:
    g = SP(r['ring'], r['holes']).buffer(0).intersection(blk)
    if g.area > 0.3: regions.append((g, r['z']))
full = orn.union([ext(g, z) for g, z in regions])
ROOF_Z = sorted({z for _, z in regions})
def roof_at(P):
    return max([z for g, z in regions if g.buffer(0.3).contains(Point(*P))] or [ZM])
# Street side between the glazed bays (street panoramas; BAG traces only the roof edge here): two pale-brick
# half-cylinder drums standing 1.1 m proud of the chord b+2..b+7, meeting at a narrow slot over the entrance, and
# in front of the slot a dark-brick entrance piece, two storeys high, with a pair of doors and a curved canopy.
UNITS = (36, 43, 50)
extra, extra_dark, ENTR = [], [], []
for b in UNITS:
    A, B = V[b + 2], V[b + 7]; L = np.linalg.norm(B - A); t = (B - A) / L
    n = np.array([t[1], -t[0]]); n = n if n[0] < 0 else -n          # out, towards the street (west)
    r = 0.26 * L
    for c in (0.25, 0.75):
        C = A + c * L * t - (r - 1.1) * n          # drums are the dominant mass: 2.3 m across, 1.1 m proud
        disc = Point(*C).buffer(r, 48); zd = 12.9   # below the glass bays: jagged skyline
        extra.append((disc, zd)); extra_dark.append(disc)
    M_ = A + 0.5 * L * t
    ent = SP([M_ - 1.3 * t + 0.9 * n, M_ + 1.3 * t + 0.9 * n, M_ + 1.3 * t - 1.5 * n, M_ - 1.3 * t - 1.5 * n])
    extra.append((ent, 5.5)); extra_dark.append(ent); ENTR.append((M_, t, n))
    # glazed bay b..b+2 runs up to the main roof (panoramas), whatever 3DBAG measured on its glass top
    extra.append((blk.intersection(LineString([V[b], V[b + 1], V[b + 2]]).buffer(1.6, join_style=2)), ZM))
full = orn.union([full] + [ext(g, z) for g, z in extra])
regions_all = regions + extra
# dark brick: two storeys round the corner, along the side street and west of the entrance; one storey elsewhere
NF = Face(V[17], V[13])                               # north front, d = photo u
nN = np.array([NF.fr.n[0], NF.fr.n[1]]); P = V[17] + 10.3 * NF.t
west = SP([P + 10 * nN, P - 40 * nN, P - 40 * nN - 40 * NF.t, P + 10 * nN - 40 * NF.t])
dark = orn.union([ext(blk, 2.6), ext(blk.intersection(west), 5.4)] + [ext(g, 5.4) for g in extra_dark]) ^ full
skin = 0.9 * MM
for g, z in regions_all: inl.append(('roofmix', ext(g, skin).translate([0, 0, z - skin])))

# ------------------------------------------------------------------ north front (Borssenburgplein)
ROWS = [(0.8, 2.45), (3.4, 5.4), (6.3, 8.3), (9.2, 11.3), (12.1, 14.2)]
for z0, z1 in ROWS:                  # glass over an opaque lower panel reads as a wide, low window
    window(NF, 0.1, 1.16, z0, z1, trans=(0.3,))
    window(NF, 5.24, 7.4, z0, z1, mull=(0.5,), trans=(0.3,))
for z0, z1 in ROWS[2:]: window(NF, 8.3, 10.4, z0, z1, mull=(0.5,), trans=(0.3,))
for z0, z1 in ROWS[1:]:
    window(NF, 11.24, 13.36, z0, z1, mull=(0.5,), trans=(0.3,)); window(NF, 14.12, 16.2, z0, z1, mull=(0.5,), trans=(0.3,))
    loggia(NF, 2.1, 4.3, z0, z1 + 0.15)
window(NF, 2.1, 4.3, 0.8, 2.45, mull=(0.33, 0.67), depth=0.9 * RECESS + 0.3)       # ground-floor loggia glazing
window(NF, 11.24, 16.16, 0.8, 2.45, mull=(0.2, 0.4, 0.6, 0.8))                    # five-pane ground-floor window
# entrance: tall dark niche, door with glazing above it, white number plate on the left
cuts.append(NF.box(8.5, 10.3, 0.0, 5.4, -0.3, 3))
window(Face(V[17] - 0.3 * nN, V[17] - 0.3 * nN + NF.t), 8.6, 9.6, 0.0, 4.9, trans=(0.45,), sill=False, frame=False)
proud.append(NF.box(7.7, 8.35, 1.55, 1.9, -0.05, 0.15 * MM))

# ------------------------------------------------------------------ side street (Borssenburgstraat side)
# Every 7 BAG vertices repeat one 8.3 m unit (aerial photo + panoramas): b, b+1, b+2 = a glazed bay folded in a W
# (two glass faces meeting at the inner vertex b+1), b+2..b+4 a shallow curve back to the entrance face b+4..b+5
# (two front doors under a concrete canopy, a slot between the brick masses above), b+5..b+7 a rounded brick bay.
GFW = 0.75 * MM                        # glazed bays: chunky white frames, a white band at every floor
for b in UNITS:
    for f in (Face(V[b], V[b + 1]), Face(V[b + 1], V[b + 2])):
        zr = ZM - 0.15; d0, d1 = 0.06, f.L - 0.06
        window(f, d0, d1, 0.2, 5.45, trans=(0.22, 0.45, 0.72), sill=False, fw=GFW)
        fl = [5.95, 8.75, 11.6, zr]
        window(f, d0, d1, 5.95, zr, fw=GFW, sill=False,
               trans=[(z - 5.95) / (zr - 5.95) for z in fl[1:-1]] + [((a + c) / 2 - 5.95) / (zr - 5.95) for a, c in zip(fl, fl[1:])])
        proud.append(f.box(d0 - 0.05, d1 + 0.05, 5.45, 5.95, -0.05, 0.12))
for M_, t, n in ENTR:                # entrance bay: two doors, one tall paired window, heavy canopy, deep slot above
    E = Face(M_ - 1.3 * t + 0.9 * n, M_ + 1.3 * t + 0.9 * n, out=n)
    for d0, d1 in [(0.3, 1.15), (1.45, 2.3)]: window(E, d0, d1, 0.0, 2.3, sill=False, depth=2 * RECESS)
    for d0, d1 in [(0.3, 1.15), (1.45, 2.3)]: window(E, d0, d1, 2.5, 5.2, trans=(0.33, 0.66))
    u0, u1 = E.u(-0.3, E.L + 0.3)
    inl.append(('white', E.fr.side_prism([(E.sw - 0.6, 5.95), (E.sw + 0.6, 5.95), (E.sw + 0.6, 5.6),
                                          (E.sw + 0.25, 5.25), (E.sw - 0.6, 5.25)], u0, u1)))
    cuts.append(E.box(1.0, 1.6, 5.95, ZM + 1, -2.2, 3))

# ------------------------------------------------------------------ courtyard (no photos: same rows, invented)
CY = Face(V[10], V[11])
for z0, z1 in ROWS:
    for d0, d1 in [(1.0, 3.1), (4.0, 6.1), (7.0, 9.1)]: window(CY, d0, d1, z0, z1, mull=(0.5,), trans=(0.25,))
CW = Face(QCUT, V[10])
for k in range(5): window(CW, 0.9 + 3.1 * k, 3.1 + 3.1 * k, 0.05, 2.5, mull=(0.5,), sill=False)   # garden sliding doors
for z0, z1 in ROWS[1:]:
    for k in range(5): window(CW, 1.0 + 3.1 * k, 3.0 + 3.1 * k, z0, z1, mull=(0.5,), trans=(0.25,))
# Courtyard side of the street arm: the PDOK aerial shows a continuous gallery along the whole wall, its outer edge
# ~2.8 m out: a shaded gap by the wall with cross-pieces, then a sunlit 1.5 m walkway railed on both edges, posts and
# bridges ~4.1 m apart (only one real bridge on the top level). No courtyard
# photos exist; floor levels follow the street-side rows. Modelled as walkways on posts with bridges to the wall.
# Against the party wall on the north wing a sunlit deck ~3.8 x 1.8 m projects at top-floor level (also from the aerial).
gall = []
G0, G1 = 1.3, 2.8                    # walkway stands 1.3 m off the wall (a shaded gap), 1.5 m wide
BAYS = [CW.L - x for x in (0.85, 5.05, 9.05, 12.9)]          # posts and bridges ~4.1 m apart (aerial, from vertex 10)
for zs in (3.2, 6.1, 9.0, 11.9):
    gall.append(CW.box(0.0, CW.L - 0.4, zs, zs + 0.25, G0, G1))
    gall.append(CW.box(0.0, CW.L - 0.4, zs + 0.25, zs + 1.15, G1 - 0.5 * MM, G1))          # solid outer balustrade
    # top level: one real bridge (12.9 m south of vertex 10), thin ties elsewhere and an unbroken inner rail
    open_ = sorted(BAYS) if zs < 11 else [BAYS[3]]
    edges = [0.0] + [e for d in open_ for e in (d - 0.8, d + 0.8)] + [CW.L - 0.4]
    for e0, e1 in zip(edges[::2], edges[1::2]):                                            # inner rail, open at bridges
        gall.append(CW.box(e0, e1, zs + 0.25, zs + 1.15, G0, G0 + 0.5 * MM))
    for d in BAYS:
        w = 0.8 if d in open_ else 0.15
        gall.append(CW.box(d - w, d + w, zs, zs + 0.25, -0.05, G0 + 0.05))
for d in BAYS + [0.15]:
    for e in (G0, G1 - 0.3): gall.append(CW.box(d - 0.15, d + 0.15, 0.0, 11.9, e, e + 0.3))
d0, d1 = CY.L - 3.8, CY.L                                   # top-floor deck against the party wall
gall.append(CY.fr.side_prism([(CY.sw - 0.05, 11.9 - 1.85), (CY.sw + 1.8, 11.9), (CY.sw + 1.8, 12.15),
                              (CY.sw - 0.05, 12.15)], *CY.u(d0, d1)))
gall.append(CY.box(d0, d1, 12.15, 13.05, 1.8 - 0.5 * MM, 1.8))
gall.append(CY.box(d0, d0 + 0.5 * MM + 0.1, 12.15, 13.05, -0.05, 1.8))

# ------------------------------------------------------------------ assemble
# Courtyard walls (David's photos from the garden of no. 117): pale render above two storeys of yellow brick, sliding doors to the gardens, not the
# street side's dark plinth. Skins 0.8 mm deep on both courtyard faces; windows cut through them.
skins = []
for f in (CW, CY):
    skins.append(('buff', f.box(0.0, f.L, 0.0, 5.6, -TIN, 0.02)))          # yellow brick, two storeys
    skins.append(('white', f.box(0.0, f.L, 5.6, ZM - 0.01, -TIN, 0.02)))
cut = orn.union(cuts)
skin_all = orn.union([v for _, v in skins]) ^ full
m.add('dark', dark - cut - skin_all)
m.add('buff', (full - dark) - cut - skin_all)
for col, v in skins: m.add(col, (v ^ full) - cut)
# nothing may stand above the roof it belongs to (window rows, slots): clip to the massing grown 0.4 m sideways
env = orn.union([ext(g.buffer(0.4, join_style=2), z) for g, z in regions_all])
for col, s_ in inl: m.add(col, s_ ^ env)
for p in proud: m.add('white', p ^ env)
for g_ in gall: m.add('white', g_)
z_mm = lambda z: round(z * S, 1)
m.layer_ranges = [(z_mm(z - skin) - 0.2, z_mm(z) + 0.2 if z < ZM else 200, {'layer_height': '0.1'}) for z in ROOF_Z if z <= ZM]
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring_key='roofmix', ring_xy=(13.0, 50.0), ring_arch=True,
                            ring_od_mm=12.0, ring_tube_mm=2.2)
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
keys = [k for k, _ in PALETTE]
lines = [f'{NAME}: Snapmaker Orca filament slots', '']
for i, (k, h) in enumerate(PALETTE, 1):
    mx = MIXES.get(k)
    lines.append(f'  {i}  {k:9s} #{h}' + (f'   MIXED: filament {keys.index(mx[0]) + 1} ({mx[0]}) + filament {keys.index(mx[1]) + 1} ({mx[1]}), {mx[2]}% {mx[1]}' if mx else ''))
lines += ['', 'Open the 3mf in Snapmaker Orca. It carries the complete Snapmaker U1 (0.4) project: spool colours, the roof',
          'mix, 0.2 mm layers with 0.1 mm height-range modifiers only where the grey shows (side-street roof; main roof,',
          'drums, lift box, loop), 2 walls, 5% lightning infill. Load a BEIGE/TAN spool in slot 1 (instead of brick) for',
          'the pale yellow brick. Green (slot 2) is unused.']
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write('\n'.join(lines) + '\n')
