"""Frederiksstraat 35 (pand 0363100012165402, 1883, Willemspark, on the Vondelpark) -> ornament, modelled from scratch.

No. 35 is the corner house of a three-house block that reads as one building from the park: 35 (corner, long side on
Frederiksstraat) plus the two houses east of it (panden 0363100012165726, 0363100012161697). All three are modelled.

Evidence (ref/0363100012165402/):
  * BAG footprints, rotated so x runs east along the park front (19.5 degrees) and y north into the block: 35 is 4.7 x
    13.25 m, the other two 4.9 and 4.5 m wide and 11.65 m deep. Squared off (the Frederiksstraat wall leans 0.6 m over
    13 m, the front bows 0.3 m). 3DBAG: eaves 12.8 m, ridges 16.1 m above the pavement.
  * Frederiksstraat (west) front: 2025 panorama recording_2025-07-31_06-59-14_01221 rectified on the BAG wall line at
    60 px/m (west-rect-2025.jpg; three panoramas agree): four window columns, the second blind (white-painted panels),
    a double door, brick ground floor, white corner pilaster, a deep white cornice 11.3-12.8 m, one dormer on the
    west slope.
  * Park (south) front: winter panorama b_20250115_1006_Track01_Sphere_00266 (south-rect-2025-01.jpg): white rendered
    ground floor with a ledge, brick above with white pilasters at the corners and party walls, two windows per house per
    floor, the same cornice; a dormer on each house's front hip (user's aerial screenshots, Bing 3D).
  * Rear (courtyard, no street view): Bing 3D from the north (2026-12-19): each roof ends in a pointed gable, the rear
    walls and gables are pale (rendered), two windows per floor and one in the gable; the east wall above the lower
    neighbour is plain red brick. 35's north wall is a party wall with no. 33 (same height): plain brick here.
Palette: the shared set brick, Sunburst yellow, black, white + tilemix (brick + yellow 35%) for the orange pantile roofs
(user 2026-12-20 kept the orange mix over a plain red spool). To save tool changes the roofs, chimneys and no. 35's
party gable are solid tile mix (no brick core), so roof layers hold the mix + white only.
"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, trimesh
from shapely.geometry import Polygon as SP, box as sbox
import orn
from glbbuild import Frame

NAME, LETTERS, LIT = orn.variant_name('frederiksstraat-35')
assert not LIT, 'solid version only'
PALETTE = [('brick', '8C4A3A'), ('yellow', 'F2B705'), ('dark', '23292F'), ('white', 'EEEAE0'), ('tilemix', 'B07028')]
MIXES = {'tilemix': ('brick', 'yellow', 35)}
ZE, ZR = 12.84, 16.1            # eave (cornice top), ridge
ZCU = 11.27                     # cornice underside
S = float(os.environ.get('ORN_HEIGHT_MM', 80)) / ZR
MM = 1 / S
TIN, RECESS = 0.8 * MM, 1.0 * MM
WT = 1.6 * MM     # big white areas (render, pilasters, cornice): 0.8 mm let the brick show through (user 2026-12-20)
FW = 0.6 * MM                    # window bars >= 0.6 mm (blind review)
print(f'scale 1:{1000 / S:.0f}, 1 mm = {MM:.3f} m')

# ------------------------------------------------------------------ plan (x east along the park front, y north)
UNITS = [(0.0, 4.7, 13.25), (4.7, 9.6, 11.65), (9.6, 14.1, 11.65)]     # (x0, x1, rear y): no. 35, then east
W = 14.1
FLOORS = [(0.6, 2.45), (3.37, 5.32), (6.1, 8.1), (8.84, 10.8)]          # window sill / head, ground to 3rd floor

m = orn.Model(NAME, PALETTE)
m.set_priority(['brick', 'tilemix', 'yellow', 'dark', 'white']); m.fixed_slots = True; m.mixes = MIXES
m.print_settings = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                        top_shell_layers='4', bottom_shell_layers='3')
front, west, back, east = Frame([0, -1, 0]), Frame([-1, 0, 0]), Frame([0, 1, 0]), Frame([1, 0, 0])
cuts, inl, panels, pcuts = [], [], [], []   # panels: flush inlays (render, pilasters) that the windows cut through

RISE, ARCH_H, ARCH_X = 0.06, 0.33, 0.1   # segmental head rise; brick arch height and splay past the jambs (west-rect, 200 px/m)

def seg(u0, u1, z0, z1):
    return orn.seg_arch_poly(u0, u1, z0, z1 - RISE, RISE) if z1 - z0 > 0.6 else [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]

def brick_arch(fr, s_w, u0, u1, z1):
    """Segmental brick arch (radial header bricks) over an opening: follows the head, splays out past the jambs,
    stands 0.5 mm proud so it reads in the brick colour."""
    w = (u1 - u0) / 2; uc = (u0 + u1) / 2; R = (w * w + RISE * RISE) / (2 * RISE); cz = z1 - R
    def c(u): return cz + math.sqrt(max(R * R - (u - uc) ** 2, 0))
    us = np.linspace(u0, u1, 17)
    zt = z1 + ARCH_H                     # gauged band: curved underside on the head, flat top, splayed ends
    pts = [(u, c(u)) for u in us] + [(u1 + ARCH_X, zt), (u0 - ARCH_X, zt)]
    inl.append(("brick", fr.prism(pts, s_w - TIN, s_w + 0.5 * MM)))

def window(fr, s_w, u0, u1, z0, z1, mullion=True, transom=0.61, sill=True, door=False, arch=True, segm=True, full_mullion=False):
    """Sash window as photographed: segmental head, white frame, one-pane top sash over a two-pane bottom sash
    (mullion only below the transom), white sill, brick arch over the head."""
    poly = seg(u0, u1, z0, z1) if segm else [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    rec = RECESS * (1.5 if door else 1.0)
    cuts.append(fr.prism(poly, s_w - rec, s_w + 3)); pcuts.append(fr.prism(poly, s_w - 3, s_w + 3))
    inl.append(('dark', fr.prism(poly, s_w - rec - TIN, s_w - rec + 0.02 * MM)))
    ring = SP(poly).difference(SP(poly).buffer(-FW, join_style=2))
    inl.append(('white', fr.prism(orn.cs_shapely(ring), s_w - rec - 0.3 * MM, s_w - 0.05 * MM)))
    bars = []
    zt = z0 + transom * (z1 - z0) if transom else z1
    if mullion: uc = (u0 + u1) / 2; bars.append(sbox(uc - FW / 2, z0, uc + FW / 2, z1 if full_mullion else zt))
    if transom: bars.append(sbox(u0, zt - FW / 2, u1, zt + FW / 2))
    for b in bars: inl.append(('white', fr.prism(orn.cs_shapely(b), s_w - rec - 0.3 * MM, s_w - 0.4 * MM)))
    if sill: inl.append(('white', fr.box(u0 - 0.05, u1 + 0.05, z0 - 0.1, z0, s_w - TIN, s_w + 0.25 * MM)))
    if door: inl.append(('white', fr.box(u0 - FW, u1 + FW, 0.0, 0.12, s_w - TIN, s_w + 0.3 * MM)))   # step
    if arch: brick_arch(fr, s_w, u0, u1, z1)

# ------------------------------------------------------------------ walls
body = orn.union([orn.box(x0, x1, 0, y1, 0, ZE) for x0, x1, y1 in UNITS])

# roofs: one per house, hipped over the park front, ridge running back to a gable on the rear wall
ROOF_T = 1.5 * MM                       # vertical skin thickness (~0.9 mm across the 53-60 degree slopes)
roofs, gables = [], []
for x0, x1, y1 in UNITS:
    hw, xc = (x1 - x0) / 2, (x0 + x1) / 2
    run = hw                            # the front hip has the side slopes' pitch
    pts = [(x0, 0, ZE), (x1, 0, ZE), (x1, y1, ZE), (x0, y1, ZE), (xc, run, ZR), (xc, y1, ZR)]
    hull = orn.to_manifold(trimesh.convex.convex_hull(np.array(pts)))
    roofs.append(hull)
    gables.append([(x0, ZE), (x1, ZE), (xc, ZR)])
roof = orn.union(roofs)
inl.append(('tilemix', roof))       # solid tile-mix roof: no brick core, so roof layers hold the mix + white only

# ------------------------------------------------------------------ white cornice (park front, Frederiksstraat, east return)
def cornice(fr, u0, u1):
    prof = [(-WT, ZCU), (0.08, ZCU), (0.08, 11.85), (0.45, 12.22), (0.45, ZE), (-WT, ZE)]
    inl.append(('white', fr.side_prism(prof, u0, u1)))
cornice(front, -0.45, W + 0.45)
cornice(west, -13.25, 0.45)
cornice(east, 0.0, 0.6)
# chunky cream brackets under the cornice: paired at the pilasters on the park front, at the photographed spacing on
# Frederiksstraat (west-rect-2025.jpg)
BRK = [(0, 10.95), (0.08, 10.95), (0.3, 11.17), (0.3, 11.85), (0, 11.85)]
def brk(fr, u): inl.append(('white', fr.side_prism([(-TIN, z) if s_ == 0 else (s_, z) for s_, z in BRK], u, u + 0.22)))
for u0, u1 in [(0, 0.7), (4.4, 5.0), (9.3, 9.9), (13.4, W)]:
    brk(front, u0 + 0.04); brk(front, u1 - 0.26)
for y in (1.3, 3.7, 4.95, 7.2, 8.4, 10.7, 12.8): brk(west, -y - 0.11)
# black plinth along both street faces
inl.append(('dark', front.box(-0.05, W, 0, 0.35, -TIN, 0.25 * MM)))
inl.append(('dark', west.box(-13.25, 0.05, 0, 0.35, -TIN, 0.25 * MM)))

# ------------------------------------------------------------------ park front (south): render ground floor, pilasters
panels.append(('white', front.box(0, W, 0, 3.3, -WT, 0.02 * MM)))
inl.append(('white', front.side_prism([(-TIN, 2.95), (0.03, 2.95), (0.15, 3.07), (0.15, 3.3), (-TIN, 3.3)], -0.15, W + 0.15)))
for u0, u1 in [(0, 0.7), (4.4, 5.0), (9.3, 9.9), (13.4, W)]:
    panels.append(('white', front.box(u0, u1, 3.3, ZCU, -WT, 0.08)))
DOORS_S = {1, 2}                         # nos 37/39 have their front doors on the park side, in the east column
for i, (x0, x1, _) in enumerate(UNITS):
    xc = (x0 + x1) / 2
    for j, uc in enumerate((xc - 1.0, xc + 1.0)):
        for k, (z0, z1) in enumerate(FLOORS):
            if k == 0 and j == 1 and i in DOORS_S:
                window(front, 0.0, uc - 0.55, uc + 0.55, 0.0, 2.6, transom=0.78, sill=False, door=True, arch=False)
            elif k == 0:                 # park ground floor: tall windows nearly the storey height
                window(front, 0.0, uc - 0.52, uc + 0.52, 0.45, 2.7, arch=False)
            else:
                window(front, 0.0, uc - 0.52, uc + 0.52, z0, z1)

# ------------------------------------------------------------------ Frederiksstraat front (west), u = -y
panels.append(('white', west.box(-0.75, 0, 0, ZCU, -WT, 0.08)))      # corner pilaster
def wwin(y0, y1, z0, z1, **k): window(west, 0.0, -y1, -y0, z0, z1, **k)
for y0, y1 in [(2.3, 3.3), (9.13, 10.16), (11.43, 12.45)]:
    for z0, z1 in FLOORS: wwin(y0, y1, z0, z1)
for z0, z1 in FLOORS[1:]:                                                 # blind column: white-painted panels
    panels.append(('white', west.prism(seg(-6.75, -5.7, z0, z1), -TIN, 0.03 * MM))); brick_arch(west, 0.0, -6.75, -5.7, z1)
    inl.append(('white', west.box(-6.8, -5.65, z0 - 0.1, z0, -TIN, 0.25 * MM)))
wwin(6.57, 8.0, 0.0, 2.45, transom=0.8, sill=False, door=True, full_mullion=True)        # double front door of no. 35

# ------------------------------------------------------------------ rear (courtyard): pale rendered walls and gables
for x0, x1, y1 in UNITS[1:]:
    xc = (x0 + x1) / 2
    gab = [(-x1, 0), (-x0, 0), (-x0, ZE), (-xc, ZR), (-x1, ZE)]
    panels.append(('white', back.prism(gab, y1 - WT, y1 + 0.02 * MM)))
    for uc in (xc - 1.0, xc + 1.0):
        for z0, z1 in FLOORS: window(back, y1, -(uc + 0.48), -(uc - 0.48), z0, z1, arch=False)
    window(back, y1, -(xc + 0.4), -(xc - 0.4), 13.2, 14.6, transom=None, arch=False)      # gable window
# no. 35's north gable is the party wall with no. 33: plain brick up to the ridge
x0, x1, y1 = UNITS[0]
inl.append(('tilemix', back.prism([(-x1, ZE - 0.02), (-x0, ZE - 0.02), (-(x0 + x1) / 2, ZR)], y1 - 0.25, y1)))

# ------------------------------------------------------------------ dormers: one on each house's front hip, one west on 35
def dormer(fr, s_face, uc, depth=1.8):
    w2 = 0.9; z0, z1, zp = ZE - 0.05, 14.95, 15.65     # big white pedimented dormers standing on the eave (blind review)
    d = orn.union([fr.box(uc - w2, uc + w2, z0, z1, s_face - depth, s_face),
                   fr.prism([(uc - w2 - 0.08, z1), (uc + w2 + 0.08, z1), (uc, zp)], s_face - depth, s_face + 0.08)])
    inl.append(('white', d - fr.box(uc - 0.55, uc + 0.55, 13.05, 14.7, s_face - RECESS, s_face + 1)))
    window(fr, s_face, uc - 0.55, uc + 0.55, 13.05, 14.7, mullion=True, transom=None, sill=False, arch=False, segm=False)
    inl.append(('white', fr.box(uc - 0.11, uc + 0.11, 14.98, 15.22, s_face - 0.5, s_face + 0.4)))   # hoist beam
for x0, x1, _ in UNITS: dormer(front, 0.0, (x0 + x1) / 2)
dormer(west, 0.0, -6.25)

# rusticated render: horizontal grooves (0.4 mm, layer-aligned) in the park ground floor and the pilasters.
# V-section: flat bottom, 45-degree top, so the white above each groove never bridges (no sag).
GR = 0.4 * MM
def groove(fr, u0, u1, z, sf):
    return fr.side_prism([(sf + 0.3, z), (sf - GR, z), (sf, z + GR), (sf + 0.3, z + GR)], u0, u1)
grooves = [groove(front, -0.2, W + 0.2, z, 0.0) for z in np.arange(0.45, 2.9, 0.45)]
grooves += [groove(front, u0 - 0.01, u1 + 0.01, z, 0.08) for u0, u1 in [(0, 0.7), (4.4, 5.0), (9.3, 9.9), (13.4, W)]
            for z in np.arange(3.75, ZCU - 0.2, 0.45)]
grooves += [groove(west, -0.76, 0.2, z, 0.08) for z in np.arange(0.45, ZCU - 0.2, 0.45)]
pcuts.extend(grooves); cuts.extend(grooves)   # cut the brick behind the render too, so the groove floor stays white
# brick chimney stacks on the two party walls near the front (aerial)
for xp in (4.7, 9.6):
    inl.append(('tilemix', orn.box(xp - 0.35, xp + 0.35, 2.6, 3.4, ZE, ZR + 0.4)))
    inl.append(('white', orn.box(xp - 0.42, xp + 0.42, 2.53, 3.47, ZR + 0.25, ZR + 0.4)))

# ------------------------------------------------------------------ assemble
cut = orn.union(cuts)
m.add('brick', body - cut)
for col, s in inl:
    m.add(col, s - cut if col == 'tilemix' else s)
# 0.1 mm layers where the tile mix shows (it bands at 0.2 mm): from the cornice top up
m.layer_ranges = [(round(ZE * S - 0.3, 1), 200, {'layer_height': '0.1'})]
pcut = orn.union(pcuts)
for col, s in panels: m.add(col, s - pcut)
HXY = (7.15, 6.5)                       # middle house's ridge, loop along the ridge
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring_key='tilemix', ring_xy=HXY, ring_arch=True,
                            ring_od_mm=12.0, ring_tube_mm=2.2, ring_plane='yz')
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
lines = [f'{NAME}: Snapmaker Orca filament slots', '']
for i, (k, h) in enumerate(PALETTE, 1):
    lines.append(f'  {i}  {k:9s} #{h}' + orn.mix_desc(PALETTE, MIXES, k))
lines += ['', 'Open the 3mf in Snapmaker Orca. It carries the complete Snapmaker U1 (0.4) project: spool colours,',
          'the orange tile mix, 0.2 mm layers with 0.1 mm from the cornice top up (where the mix shows), 2 walls,',
          '5% lightning infill. Load brown/brick, Sunburst yellow, black, white into toolheads 1-4.']
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write('\n'.join(lines) + '\n')
