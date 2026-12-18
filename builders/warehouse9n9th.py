"""The Warehouse Apartments, 9 N 9th St, Philadelphia PA 19107 -> ornament.

Massing: the two OSM building ways 335512393 + 335512394 (8 storeys, 31 m), merged; nothing else is above the
roof line. Facades from Google Street View (2024-10 Filbert St, 2026-09 the 9th St car park):
  * west (to 9th St, across the car park) and north: cream precast, a brick plinth under the ground-floor
    windows, wide ribbon windows between pilasters, small red squares on the pilasters at every floor. The west
    front steps back 2.4 m halfway; the southern half's first bay is blank up to floor 6 (leasing banner) and a
    plain panel strip marks the step. Ground floor 4.5 m, floors 1-7 3.65 m; floors 1-3 have taller windows.
  * the old warehouse at the east end (way 335512394, south + east faces): red brick above a two-storey cream
    base, narrow paired windows, a cream cornice band.
Spools brick, green (unused), dark (glass), white (cream precast); the hanging loop is the grey white+dark mix, the
only mixed region, so it alone prints at 0.1 mm.
"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np
from manifold3d import Manifold
from shapely.geometry import Polygon
import orn

NAME = 'warehouse-9n9th'
PALETTE = [('brick', '8C4A3A'), ('green', '2D9E59'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676')]
MIXES = {'roofmix': ('white', 'dark', 60)}
SIZE_MM = float(os.environ.get('ORN_SIZE_MM', 85))    # longest side of the footprint

# footprint (metres, x east, y north, origin 39.95255 N 75.1541 W), OSM ways 335512393 + 335512394 merged
FOOT = [(-28.8, -18.8), (21.2, -27.1), (24.7, -6.8), (30.5, -7.8), (35.9, 23.5), (29.4, 24.6), (27.9, 16.2),
        (-19.3, 24.0), (-22.6, 3.8), (-25.0, 4.2)]
ZTOP, GF, FL = 31.0, 4.5, 3.65
S = SIZE_MM / 64.7                 # mm per metre
MM = 1 / S                         # metres per mm
INLAY, RECESS = 0.8 * MM, 0.3 * MM
print(f'scale 1:{1000 / S:.0f}, 1 mm = {MM:.2f} m')

def floors():                      # (z0, z1) of the window on every floor above the ground floor
    out = []
    for i in range(7):
        z = GF + i * FL
        out.append((z + 0.9, z + 3.1) if i < 3 else (z + 1.1, z + 2.85))
    return out

def prism(a, b, u0, u1, z0, z1, d0, d1):
    """Slab on edge a->b: u along the edge (m), d along the outward normal (m, + is outside)."""
    a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); t = (b - a) / L
    n = np.array([t[1], -t[0]])                 # outward for a counter-clockwise ring
    pts = [a + t * u0 + n * d0, a + t * u1 + n * d0, a + t * u1 + n * d1, a + t * u0 + n * d1]
    return Manifold.extrude(orn.cs_of(pts), z1 - z0).translate([0, 0, z0])

poly = Polygon(FOOT)
if not poly.exterior.is_ccw: FOOT = FOOT[::-1]
body = Manifold.extrude(orn.cs_of(FOOT), ZTOP)

cuts, dark, brick, squares = [], [], [], []
def window(e, u0, u1, z0, z1):
    a, b = e
    cuts.append(prism(a, b, u0, u1, z0, z1, -RECESS, 1.0))
    dark.append(prism(a, b, u0, u1, z0, z1, -RECESS - INLAY, -RECESS))

def cream_face(e, bays, ground=True, blank=(), widths=None):
    """bays across the edge, pilasters 1.1 m, red squares on the pilasters at every floor."""
    a, b = e; L = float(np.linalg.norm(np.subtract(b, a)))
    pil = 1.1; bw = (L - pil * (bays + 1)) / bays
    for j in range(bays):
        u0 = pil + j * (bw + pil); u1 = u0 + bw
        for i, (z0, z1) in enumerate(floors()):
            if (j, i) in blank: continue
            window(e, u0, u1, z0, z1)
        if ground: window(e, u0 + 0.3, u1 - 0.3, 1.2, 3.9)
    for j in range(bays + 1):
        uc = pil / 2 + j * (bw + pil)
        if uc < 0.6 or uc > L - 0.6: continue
        for z0, z1 in floors():
            q = 0.6
            squares.append(prism(a, b, uc - q / 2, uc + q / 2, z1 + 0.1, z1 + 0.1 + q, -INLAY, 0.0))
    brick.append(prism(a, b, 0, L, 0, 1.0, -INLAY, 0.0))           # brick plinth

def brick_face(e, cols, base=8.5):
    """old warehouse: brick above a cream two-storey base, narrow paired windows, cream cornice band."""
    a, b = e; L = float(np.linalg.norm(np.subtract(b, a)))
    brick.append(prism(a, b, 0, L, base, ZTOP - 0.9, -INLAY, 0.0))
    brick.append(prism(a, b, 0, L, 0, 1.0, -INLAY, 0.0))
    step = L / cols
    for j in range(cols):
        uc = (j + 0.5) * step
        for z0, z1 in floors():
            if z0 < base: z0, z1 = max(z0, 1.2), z1
            for du in (-0.75, 0.75):
                window(e, uc + du - 0.55, uc + du + 0.55, z0, z1)
        window(e, uc - 1.4, uc + 1.4, 1.2, 3.9)

E = list(zip(FOOT, FOOT[1:] + FOOT[:1]))
def edge(p, q):
    for a, b in E:
        if (np.allclose(a, p) and np.allclose(b, q)) or (np.allclose(a, q) and np.allclose(b, p)): return (a, b)
    raise KeyError((p, q))

# west front: southern half (first bay from the step blank up to floor 5), the step, northern half
cream_face(edge((-28.8, -18.8), (-25.0, 4.2)), 3, blank={(0, i) for i in range(5)})
cream_face(edge((-22.6, 3.8), (-19.3, 24.0)), 3)
# north side: cream, west block 7 bays, the warehouse's north faces cream too
cream_face(edge((-19.3, 24.0), (27.9, 16.2)), 7)
cream_face(edge((29.4, 24.6), (35.9, 23.5)), 1)
cream_face(edge((27.9, 16.2), (29.4, 24.6)), 1, ground=False)
# south side on Filbert St: cream west block, brick warehouse east of the old party wall at x = 2.7
south = edge((-28.8, -18.8), (21.2, -27.1))
a, b = south; Ls = float(np.linalg.norm(np.subtract(b, a)))
brick.append(prism(a, b, 0, Ls, 0, 1.0, -INLAY, 0.0))           # brick plinth
u_party = float(np.dot(np.subtract((2.7, -23.9), a), np.subtract(b, a)) / Ls)
pil = 1.1; bw = (u_party - pil * 6) / 5
for j in range(5):
    u0 = pil + j * (bw + pil)
    for z0, z1 in floors(): window(south, u0, u0 + bw, z0, z1)
    window(south, u0 + 0.3, u0 + bw - 0.3, 1.2, 3.9)
    for z0, z1 in floors():
        uc = u0 + bw + pil / 2
        if j < 4: squares.append(prism(a, b, uc - 0.3, uc + 0.3, z1 + 0.1, z1 + 0.7, -INLAY, 0.0))
brick.append(prism(a, b, u_party, Ls, 8.5, ZTOP - 0.9, -INLAY, 0.0))
step = (Ls - u_party) / 3
for j in range(3):
    uc = u_party + (j + 0.5) * step
    for z0, z1 in floors():
        for du in (-0.75, 0.75): window(south, uc + du - 0.55, uc + du + 0.55, z0, z1)
    window(south, uc - 1.4, uc + 1.4, 1.2, 3.9)
# warehouse east faces (against the parking garage): brick
brick_face(edge((21.2, -27.1), (24.7, -6.8)), 3)
brick_face(edge((24.7, -6.8), (30.5, -7.8)), 1)
brick_face(edge((30.5, -7.8), (35.9, 23.5)), 5)

m = orn.Model(NAME, PALETTE)
m.set_priority(['white', 'brick', 'dark', 'roofmix', 'green']); m.fixed_slots = True; m.mixes = MIXES
m.print_settings = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                        top_shell_layers='4', bottom_shell_layers='3')
m.add('white', body - orn.union(cuts))
m.add('brick', orn.union(brick + squares) - orn.union(cuts))
m.add('dark', orn.union(dark))
ARCH_OD, ARCH_TUBE = 12.0, 2.2
HXY = np.array(orn.to_trimesh(body).center_mass[:2])
m.layer_ranges = [(round(ZTOP * S - 0.4, 1), 200, {'layer_height': '0.1'})]     # the grey loop only
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring_key='roofmix', ring_xy=HXY, ring_arch=True,
                            ring_od_mm=ARCH_OD, ring_tube_mm=ARCH_TUBE)
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write(
    f'{NAME}: Snapmaker Orca filament slots\n\n  1  brick #8C4A3A\n  2  green #2D9E59 (unused)\n  3  dark  #23292F\n'
    '  4  white #EEEAE0\n  5  roofmix #747676   MIXED: filament 4 (white) + filament 3 (dark), 60% dark (hanging loop only)\n\n'
    'Open the 3mf in Snapmaker Orca: complete U1 project, 0.2 mm layers with 0.1 mm only over the grey loop,\n'
    '2 walls, 5% lightning infill. Load brick, green, black, white into toolheads 1-4.\n')
