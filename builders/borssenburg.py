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
and glazed bay. Not modelled: downpipes, street lamp, soldier courses. Courtyard (garden photos of no. 117, Bing obliques, PDOK aerial): wall-hung
balconies with white railings on the street arm's courtyard wall, on posts so they print without sagging. Cut face and east end (against the old 1930s block): blank.
Rework 2026-12-18 after a blind review: model extended south to three street-side units (cut behind the third
drum pair); per unit (aerial photo + panoramas) a floor-to-roof glazed bay folded in a W, two pale-brick drums
meeting at a slot, and a dark two-storey door bay with a concrete canopy in front of the slot. Reviewed blind against
the panoramas on Fable until it passed.
Palette: the shared set brick (unused here), Sunburst yellow, black, white; the pale yellow brick is tanmix (yellow +
black + white 35/35/30, no buff spool in the inventory, user 2026-12-19), roof and loop roofmix. Mixed walls: 0.1 mm throughout.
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
# shared spool set (tools/plate.py, user 2026-12-19): brick, Sunburst yellow, black, white; grey = white + black,
# tan = yellow + black + white 35/35/30 layer cycle (no buff spool; the closest mix, CIEDE2000 2.4 from C2AE84)
PALETTE = [('brick', '8C4A3A'), ('yellow', 'F2B705'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676'), ('tanmix', 'C7AD85'),
           ('plinthmix', '573934')]
MIXES = {'roofmix': ('white', 'dark', 60), 'tanmix': (('yellow', 'dark', 'white'), (35, 35, 30)),
         'plinthmix': ('brick', 'dark', 50)}          # dark brown-grey plinth brick (2021/2025 panoramas)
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
m.set_priority(['tanmix', 'plinthmix', 'brick', 'yellow', 'dark', 'white', 'roofmix']); m.fixed_slots = True; m.mixes = MIXES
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

GFW = 0.75 * MM                        # chunky white frames: glazed bays, front doors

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
# Street side heights straight from 3DBAG (David's photos along the street, 2026-12-19): the brick fins run up to
# the main roof and stand above the glazed bays and entrances, which stop at the low roofs (~12 m); the skyline
# steps fin by fin.
full = orn.union([ext(g, z) for g, z in regions])
ROOF_Z = sorted({z for _, z in regions})
def roof_at(P):
    return max([z for g, z in regions if g.buffer(0.3).contains(Point(*P))] or [ZM])
# Street side (BAG outline + PDOK aerial + 2025 panoramas + David's photo, 2026-12-19): a sawtooth repeating every
# 7 BAG vertices (8.6 m). b..b+2 a glazed bay folded in a V notch ~1 m deep; b+2..b+4 a rounded pale-brick
# shoulder stepping 1 m back to the flat entrance face b+4..b+5 (a pair of doors under a concrete canopy, a narrow
# slot with the downpipe above it); b+5..b+7 a second rounded shoulder out to the tip of the next glazed bay.
# The brick shoulders rise to the 3DBAG low roofs (~12 m), the glass bays to the main roof. Earlier versions
# stood half-cylinder drums proud of this line; the BAG outline itself is the true wave.
UNITS = (36, 43, 50)
extra, extra_dark, ENTR = [], [], []
for b in UNITS:
    ENTR.append((V[b + 4], V[b + 5]))
full = orn.union([full] + [ext(g, z) for g, z in extra])
regions_all = regions + extra
# dark brown brick (brick spool, David 2026-12-19 from Street View): two storeys round the corner, along the side street and west of the entrance; one storey elsewhere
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
# deep porch (1 m) so it reads as the way in; door + glazing above in a chunky white frame at its back
cuts.append(NF.box(8.5, 10.3, 0.0, 5.4, -1.0, 3))
NB = Face(V[17] - 1.0 * nN, V[17] - 1.0 * nN + NF.t, out=nN)
window(NB, 8.6, 9.6, 0.0, 4.9, trans=(0.45,), sill=False, fw=GFW, depth=2 * RECESS)
proud.append(NF.box(8.5, 10.3, 0.0, 0.15, -1.05, 0.2))                                # white entrance step/threshold
proud.append(NF.box(7.7, 8.35, 1.55, 1.9, -0.05, 0.15 * MM))

# ------------------------------------------------------------------ side street (Borssenburgstraat side)
# Every 7 BAG vertices repeat one 8.3 m unit (aerial photo + panoramas): b, b+1, b+2 = a glazed bay folded in a W
# (two glass faces meeting at the inner vertex b+1), b+2..b+4 a shallow curve back to the entrance face b+4..b+5
# (two front doors under a concrete canopy, a slot between the brick masses above), b+5..b+7 a rounded brick bay.
for b in UNITS:
    for f in (Face(V[b], V[b + 1]), Face(V[b + 1], V[b + 2])):
        pm = f.P0 + f.t * f.L / 2 - 0.4 * np.array(f.fr.n[:2]); zr = max([z for g, z in regions if g.contains(Point(*pm))] or [ZM]) - 0.15; d0, d1 = 0.06, f.L - 0.06
        window(f, d0, d1, 0.2, 5.45, trans=(0.22, 0.45, 0.72), sill=False, fw=GFW)
        fl = [5.95, 8.75, 11.6, zr]
        window(f, d0, d1, 5.95, zr, fw=GFW, sill=False,
               trans=[(z - 5.95) / (zr - 5.95) for z in fl[1:-1]] + [((a + c) / 2 - 5.95) / (zr - 5.95) for a, c in zip(fl, fl[1:])])
        proud.append(f.box(d0 - 0.05, d1 + 0.05, 5.45, 5.95, -0.05, 0.12))
for P0_, P1_ in ENTR:                # entrance face: two doors, two tall windows, heavy canopy, narrow slot above
    E = Face(P0_, P1_)
    # each front door and the window above it sit in one tall chunky white frame with a white panel between them
    # (panoramas); the door leaf is plain dark, set back deeper than the glass so it reads as a door
    hw = E.L / 2
    for d0, d1 in [(hw - 1.12, hw - 0.1), (hw + 0.1, hw + 1.12)]:
        window(E, d0, d1, 0.0, 2.3, sill=False, depth=3 * RECESS, fw=GFW)
        window(E, d0, d1, 2.3, 5.2, trans=(0.4, 0.7), sill=False, fw=GFW)
        proud.append(E.box(d0 - 0.1, d1 + 0.1, 0.0, 0.12, -0.05, 0.35))                   # white door step
    u0, u1 = E.u(-0.3, E.L + 0.3)
    inl.append(('white', E.fr.side_prism([(E.sw - 0.6, 5.95), (E.sw + 0.6, 5.95), (E.sw + 0.6, 5.6),
                                          (E.sw + 0.25, 5.25), (E.sw - 0.6, 5.25)], u0, u1)))
    cuts.append(E.box(hw - 0.3, hw + 0.3, 5.95, ZM + 1, -1.2, 3))                       # slot with the downpipe

# ------------------------------------------------------------------ courtyard (no photos: same rows, invented)
CY = Face(V[10], V[11])
for z0, z1 in ROWS:
    for d0, d1 in [(1.0, 3.1), (4.0, 6.1), (7.0, 9.1)]: window(CY, d0, d1, z0, z1, mull=(0.5,), trans=(0.25,))
CW = Face(QCUT, V[10])
for k in range(5): window(CW, 0.9 + 3.1 * k, 3.1 + 3.1 * k, 0.05, 2.5, mull=(0.5,), sill=False)   # garden sliding doors
for z0, z1 in ROWS[1:]:
    for k in range(5): window(CW, 1.0 + 3.1 * k, 3.0 + 3.1 * k, z0, z1, mull=(0.5,), trans=(0.25,))
# Courtyard side of the street arm: David's garden photos from no. 117 and the Bing/aerial obliques show a balcony per
# floor along the whole wall, slabs fixed to the wall, ~1.8 m deep, with white railings. Modelled as continuous
# slabs tied into the wall with a solid outer balustrade, on square posts at the outer edge at every pier
# (piers between the sliding doors) so no slab spans more than ~3.1 m (no sag), posts standing on the build plate.
gall = []
BD, BT = 1.8, 0.25                                          # balcony depth off the wall, slab thickness (m)
PW = 0.45                                                   # post width (1.35 mm)
b0, b1 = 0.0, CW.L - 0.4
posts = [b0 + PW / 2, 3.55, 6.65, 9.75, 12.85, b1 - PW / 2]
posts = [p_ for p_ in posts if b0 + PW / 2 <= p_ <= b1 - PW / 2]
for zs in (3.2, 6.1, 9.0, 11.9):
    gall.append(CW.box(b0, b1, zs - BT, zs, -0.1, BD))                                     # slab, keyed into the wall
    gall.append(CW.box(b0, b1, zs, zs + 1.15, BD - 0.8 * MM, BD))                           # outer balustrade
    for e in (b0, b1 - 0.8 * MM):                                                          # end returns to the wall
        gall.append(CW.box(e, e + 0.8 * MM, zs, zs + 1.15, -0.1, BD))
for d in posts:
    gall.append(CW.box(d - PW / 2, d + PW / 2, 0.0, 11.9, BD - PW, BD))

# ------------------------------------------------------------------ assemble
# Courtyard walls (David's photos from the garden of no. 117): pale render above two storeys of yellow brick, sliding doors to the gardens, not the
# street side's dark plinth. Skins 0.8 mm deep on both courtyard faces; windows cut through them.
skins = []
for f in (CW, CY):
    skins.append(('tanmix', f.box(0.0, f.L, 0.0, 5.6, -TIN, 0.02)))          # yellow brick, two storeys
    skins.append(('white', f.box(0.0, f.L, 5.6, ZM - 0.01, -TIN, 0.02)))
cut = orn.union(cuts)
skin_all = orn.union([v for _, v in skins]) ^ full
m.add('plinthmix', dark - cut - skin_all)
m.add('tanmix', (full - dark) - cut - skin_all)
for col, v in skins: m.add(col, (v ^ full) - cut)
# nothing may stand above the roof it belongs to (window rows, slots): clip to the massing grown 0.4 m sideways
env = orn.union([ext(g.buffer(0.4, join_style=2), z) for g, z in regions_all])
for col, s_ in inl: m.add(col, s_ ^ env)
for p in proud: m.add('white', p ^ env)
for g_ in gall: m.add('white', g_)
z_mm = lambda z: round(z * S, 1)
m.layer_ranges = [(0.2, 200, {'layer_height': '0.1'})]   # the pale brick is the tan mix, so 0.1 mm all the way up
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring_key='roofmix', ring_xy=(13.0, 50.0), ring_arch=True,
                            ring_od_mm=12.0, ring_tube_mm=2.2)
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
keys = [k for k, _ in PALETTE]
lines = [f'{NAME}: Snapmaker Orca filament slots', '']
for i, (k, h) in enumerate(PALETTE, 1):
    lines.append(f'  {i}  {k:9s} #{h}' + orn.mix_desc(PALETTE, MIXES, k))
lines += ['', 'Open the 3mf in Snapmaker Orca. It carries the complete Snapmaker U1 (0.4) project: spool colours, the roof',
          'and tan mixes, 0.1 mm layers (the tan walls are a mix), 2 walls, 5% lightning infill.',
          'Load brown/brick, Sunburst yellow, black, white into toolheads 1-4.']
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write('\n'.join(lines) + '\n')
