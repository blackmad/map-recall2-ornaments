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
and glazed bay. Not modelled: downpipes, street lamp, soldier courses. Courtyard (no photos): windows invented on
the same rows. Cut face and east end (against the old 1930s block): blank.
Palette: user's spool order brick (unused), green (unused), dark, white + roofmix for the roof and loop. The pale
yellow brick prints in plain white so only the roof needs 0.1 mm layers.
"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, trimesh
from shapely.geometry import Polygon as SP, Point, box as sbox
import orn
from glbbuild import Frame

NAME, LETTERS, LIT = orn.variant_name('borssenburgplein-127')
assert not LIT, 'solid version only'
PALETTE = [('brick', '8C4A3A'), ('green', '2D9E59'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676')]
MIXES = {'roofmix': ('white', 'dark', 60)}
FP = [(17.985, 52.467), (27.652, 54.664), (25.347, 64.888), (24.969, 66.37), (17.51, 64.664), (15.969, 64.316),
      (15.328, 64.159), (7.736, 62.435), (7.478, 62.388), (7.222, 62.327), (6.97, 62.253), (6.65, 62.137), (6.339, 62.0),
      (6.038, 61.841), (5.596, 61.605), (5.443, 61.518), (5.294, 61.425), (5.147, 61.328), (4.935, 61.174), (4.73, 61.011),
      (4.534, 60.837), (3.825, 60.175), (3.716, 60.059), (3.667, 59.999), (3.548, 59.854), (3.085, 59.19), (2.958, 58.944),
      (4.468, 57.109), (3.914, 54.861), (4.503, 54.418), (5.057, 54.106), (5.608, 51.7), (5.23, 51.165), (4.888, 50.565),
      (6.357, 48.782)]
V = {i + 10: np.array(p) for i, p in enumerate(FP)}          # BAG vertex numbers 10..44
LOW = [(7.04, 45.39), (9.29, 47.2), (8.09, 52.62), (5.75, 50.91), (5.52, 51.57), (5.23, 51.17), (4.89, 50.57),
       (6.36, 48.78), (5.82, 46.55), (6.43, 46.09), (6.94, 45.8)]
LIFT = [(17.2, 55.76), (17.58, 55.87), (17.2, 57.79), (16.31, 57.35), (14.3, 57.53), (14.16, 56.68), (14.77, 55.11),
        (16.11, 55.47), (17.28, 55.39)]
ZM, ZL, ZS = 14.87, 11.98, 16.19                              # main roof, side-street bay roof, lift box
S = float(os.environ.get('ORN_SCALE', 3.8))                  # mm per m: 94 x 67 x 62 mm
MM = 1 / S
TIN, RECESS = 0.8 * MM, 0.4 * MM
FW = max(0.09, 0.5 * MM)
print(f'scale 1:{1000 / S:.0f}, 1 mm = {MM:.3f} m')

m = orn.Model(NAME, PALETTE)
m.set_priority(['brick', 'green', 'dark', 'white', 'roofmix']); m.fixed_slots = True; m.mixes = MIXES
m.print_settings = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                        top_shell_layers='4', bottom_shell_layers='3')
blk = SP(FP)
cuts, inl, proud = [], [], []      # proud: white bits standing out of the wall (sills, ledges, canopy)

class Face:
    """A straight wall from P0 to P1 of the footprint; d = metres from P0 along it, s = metres out of the wall."""
    def __init__(self, P0, P1):
        self.P0 = np.asarray(P0, float); P1 = np.asarray(P1, float)
        self.L = np.linalg.norm(P1 - self.P0); self.t = (P1 - self.P0) / self.L
        n = np.array([self.t[1], -self.t[0]]); mid = (self.P0 + P1) / 2
        if blk.contains(Point(*(mid + 0.05 * n))): n = -n
        self.fr = Frame([n[0], n[1], 0]); self.sw = float(self.P0 @ n)
        self.uP0 = float(self.P0 @ self.fr.u[:2]); self.du = float(self.t @ self.fr.u[:2])
    def u(self, d0, d1):
        a, b = self.uP0 + d0 * self.du, self.uP0 + d1 * self.du; return min(a, b), max(a, b)
    def box(self, d0, d1, z0, z1, s0, s1):
        u0, u1 = self.u(d0, d1); return self.fr.box(u0, u1, z0, z1, self.sw + s0, self.sw + s1)

def window(f, d0, d1, z0, z1, mull=(), trans=(), sill=True, col='dark', depth=RECESS):
    """dark pane recessed in a white frame; mull/trans: fractions across / up the opening"""
    u0, u1 = f.u(d0, d1); fr, sw = f.fr, f.sw
    poly = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    cuts.append(fr.prism(poly, sw - depth - TIN, sw + 3))
    inl.append((col, fr.prism(poly, sw - depth - TIN, sw - depth)))
    ring = SP(poly).difference(SP(poly).buffer(-FW, join_style=2))
    inl.append(('white', fr.prism(orn.cs_shapely(ring), sw - depth - TIN, sw - 0.05 * MM)))
    bars = [sbox(u0 + a * (u1 - u0) - FW / 2, z0, u0 + a * (u1 - u0) + FW / 2, z1) for a in mull]
    bars += [sbox(u0, z0 + a * (z1 - z0) - FW / 2, u1, z0 + a * (z1 - z0) + FW / 2) for a in trans]
    for b in bars: inl.append(('white', fr.prism(orn.cs_shapely(b), sw - depth - TIN, sw - depth + 0.1 * MM)))
    if sill: proud.append(fr.box(u0 - 0.04, u1 + 0.04, z0 - 0.1, z0, sw - 0.05, sw + 0.25 * MM))

def loggia(f, d0, d1, z0, z1, deep=1.0):
    """recessed balcony: opening cut `deep` into the wall, glazed back wall, glass balustrade with a white top rail"""
    u0, u1 = f.u(d0, d1); fr, sw = f.fr, f.sw
    cuts.append(fr.box(u0, u1, z0, z1, sw - deep, sw + 3))
    window(Face(f.P0 - deep * np.array([f.fr.n[0], f.fr.n[1]]), f.P0 - deep * np.array([f.fr.n[0], f.fr.n[1]]) + f.t),
           d0 + 0.25, d1 - 0.25, z0, z1 - 0.1, mull=(0.5,), trans=(0.75,), sill=False)
    inl.append(('dark', fr.box(u0, u1, z0, z0 + 0.95, sw - 0.15 - TIN, sw - 0.15)))
    inl.append(('white', fr.box(u0, u1, z0 + 0.95, z0 + 0.95 + 0.5 * MM, sw - 0.15 - TIN, sw - 0.15)))
    for e in ((u0, u0 + FW), (u1 - FW, u1)): inl.append(('white', fr.box(*e, z0, z0 + 0.95, sw - 0.15 - TIN, sw - 0.15)))

# ------------------------------------------------------------------ massing
def ext(poly, z):
    gs = [g for g in getattr(poly, 'geoms', [poly]) if g.area > 0.05]
    return orn.union([orn.to_manifold(trimesh.creation.extrude_polygon(g, z)) for g in gs])
low = blk.intersection(SP(LOW)).buffer(0); main = blk.difference(SP(LOW)).buffer(0)
full = orn.union([ext(main, ZM), ext(low, ZL), ext(SP(LIFT).intersection(main), ZS - 0.01)])
# dark brick: two storeys round the corner, along the side street and west of the entrance; one storey elsewhere
NF = Face(V[17], V[13])                               # north front, d = photo u
nN = np.array([NF.fr.n[0], NF.fr.n[1]]); P = V[17] + 10.3 * NF.t
west = SP([P + 10 * nN, P - 30 * nN, P - 30 * nN - 40 * NF.t, P + 10 * nN - 40 * NF.t])
dark = orn.union([ext(blk, 2.6), ext(blk.intersection(west), 5.4)])
skin = 0.9 * MM
inl += [('roofmix', ext(main, skin).translate([0, 0, ZM - skin])), ('roofmix', ext(low, skin).translate([0, 0, ZL - skin])),
        ('roofmix', ext(SP(LIFT).intersection(main), skin).translate([0, 0, ZS - skin]))]

# ------------------------------------------------------------------ north front (Borssenburgplein)
ROWS = [(0.8, 2.45), (3.4, 5.4), (6.3, 8.3), (9.2, 11.3), (12.1, 14.2)]
for z0, z1 in ROWS:
    window(NF, 0.1, 1.16, z0, z1, trans=(0.25,))
    window(NF, 5.24, 7.4, z0, z1, mull=(0.5,), trans=(0.25,))
for z0, z1 in ROWS[2:]: window(NF, 8.3, 10.4, z0, z1, mull=(0.5,), trans=(0.25,))
for z0, z1 in ROWS[1:]:
    window(NF, 11.24, 13.36, z0, z1, mull=(0.5,), trans=(0.25,)); window(NF, 14.12, 16.2, z0, z1, mull=(0.5,), trans=(0.25,))
    loggia(NF, 2.1, 4.3, z0, z1 + 0.15)
window(NF, 2.1, 4.3, 0.8, 2.45, mull=(0.33, 0.67), depth=0.9 * RECESS + 0.3)       # ground-floor loggia glazing
window(NF, 11.24, 16.16, 0.8, 2.45, mull=(0.2, 0.4, 0.6, 0.8))                    # five-pane ground-floor window
# entrance: tall dark niche, door with glazing above it, white number plate on the left
cuts.append(NF.box(8.5, 10.3, 0.0, 5.4, -0.3, 3))
window(Face(V[17] - 0.3 * nN, V[17] - 0.3 * nN + NF.t), 8.56, 9.3, 0.0, 4.9, trans=(0.43,), sill=False)
proud.append(NF.box(7.7, 8.35, 1.55, 1.9, -0.05, 0.15 * MM))

# ------------------------------------------------------------------ side street (photo s from vertex 44 northwards)
F4443, F4140, F3837, F3736 = Face(V[44], V[43]), Face(V[41], V[40]), Face(V[38], V[37]), Face(V[37], V[36])
# lower glazed bay (cut by the model edge): roof 11.98
for d0, d1 in [(0.05, 1.7)]:
    window(F4443, d0, d1, 0.25, 2.4, mull=(0.5,)); window(F4443, d0, d1, 2.6, 5.3, mull=(0.5,), trans=(0.45,))
    window(F4443, d0, d1, 6.1, 8.0, mull=(0.5,), sill=False); window(F4443, d0, d1, 8.15, 11.7, mull=(0.5,), trans=(0.8,), sill=False)
    proud.append(F4443.box(d0 - 0.05, d1, 5.5, 5.9, -0.05, 0.12))
# front doors under the concrete canopy, glazing above, slot between the drums up to the low roof
for d0, d1 in [(0.1, 1.1), (1.45, 2.45)]:
    window(F4140, d0, d1, 0.0, 2.4, trans=(0.35, 0.7), sill=False)
    window(F4140, d0, d1, 2.6, 5.4, trans=(0.33, 0.66), sill=False)
u0, u1 = F4140.u(-0.1, 2.55)
inl.append(('white', F4140.fr.side_prism([(F4140.sw - 0.05, 6.0), (F4140.sw + 0.35, 6.0), (F4140.sw + 0.35, 5.75),
                                          (F4140.sw + 0.1, 5.5), (F4140.sw - 0.05, 5.5)], u0, u1)))
cuts.append(F4140.box(1.1, 1.6, 6.0, ZM + 1, -0.6, 3))
inl.append(('dark', F4140.box(1.1, 1.6, 6.0, ZL - 0.3, -0.6 - TIN, -0.6)))
# tall glazed bay folding in a V at vertex 37, full height
for f, d0, d1 in [(F3837, 0.4, 2.25), (F3736, 0.06, 1.5)]:
    window(f, d0, d1, 0.25, 2.4, mull=(0.5,)); window(f, d0, d1, 2.6, 5.4, mull=(0.5,), trans=(0.45,))
    for z0, z1 in [(6.0, 8.5), (8.7, 11.1), (11.3, 13.8), (14.0, 14.7)]:
        window(f, d0, d1, z0, z1, mull=(0.5,), trans=(0.5,) if z1 - z0 > 2 else (), sill=False)
    proud.append(f.box(d0 - 0.05, d1 + 0.05, 5.5, 5.9, -0.05, 0.12))

# ------------------------------------------------------------------ courtyard (no photos: same rows, invented)
CY = Face(V[10], V[11])
for z0, z1 in ROWS:
    for d0, d1 in [(1.0, 3.1), (4.0, 6.1), (7.0, 9.1)]: window(CY, d0, d1, z0, z1, mull=(0.5,), trans=(0.25,))

# ------------------------------------------------------------------ assemble
cut = orn.union(cuts)
m.add('dark', dark - cut)
m.add('white', (full - dark) - cut)
for col, s_ in inl: m.add(col, s_)
for p in proud: m.add('white', p)
z_mm = lambda z: round(z * S, 1)
m.layer_ranges = [(z_mm(ZL - skin) - 0.2, z_mm(ZL) + 0.2, {'layer_height': '0.1'}),
                  (z_mm(ZM - skin) - 0.2, 200, {'layer_height': '0.1'})]
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring_key='roofmix', ring_xy=(20.5, 60.0), ring_arch=True,
                            ring_od_mm=12.0, ring_tube_mm=2.2)
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
keys = [k for k, _ in PALETTE]
lines = [f'{NAME}: Snapmaker Orca filament slots', '']
for i, (k, h) in enumerate(PALETTE, 1):
    mx = MIXES.get(k)
    lines.append(f'  {i}  {k:9s} #{h}' + (f'   MIXED: filament {keys.index(mx[0]) + 1} ({mx[0]}) + filament {keys.index(mx[1]) + 1} ({mx[1]}), {mx[2]}% {mx[1]}' if mx else ''))
lines += ['', 'Open the 3mf in Snapmaker Orca. It carries the complete Snapmaker U1 (0.4) project: spool colours, the roof',
          'mix, 0.2 mm layers with 0.1 mm height-range modifiers only where the grey shows (side-street roof; main roof,',
          'lift box, loop), 2 walls, 5% lightning infill. Brick and green (slots 1-2) are unused: same spool order as the',
          'other ornaments, no reloading. The pale yellow brick prints in plain white.']
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write('\n'.join(lines) + '\n')
