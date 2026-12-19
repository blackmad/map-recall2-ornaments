"""The Warehouse Apartments, 9 N 9th St, Philadelphia PA 19107 -> ornament.

Massing: the two OSM building ways 335512393 + 335512394 (8 storeys, 31 m), merged; nothing else is above the
roof line. Facades from Google Street View (2024-10 Filbert St, 2026-09 the 9th St car park):
  * west (to 9th St, across the car park) and north: cream precast, a brick plinth under the ground-floor
    windows, wide ribbon windows between pilasters, small red squares on the pilasters at every floor. The west
    front steps back 2.4 m halfway; the southern half's first bay is blank up to floor 6 (leasing banner) and a
    plain panel strip marks the step. Ground floor 4.5 m, floors 1-7 3.65 m; floors 1-3 have taller windows.
  * the old warehouse at the east end (way 335512394): on Filbert St a brick bay over a two-storey cream base, a
    full-height cream strip and a brick corner pier down to the ground; the east side behind the parking garage and
    the narrow stair tower at the north-east end are plain brick with a few small windows; cream cornice band.
  * a brick plinth (1.5 m) under the ground-floor windows all round.
Roof and rear from 3D aerial views (user, 2026-12-18): the warehouse roof sits half a storey under the cream block,
with a row of six sawtooth skylights and two bulkheads; a light-well opens in the cream block's east side down to
floor 6; a full-storey penthouse stands at the cream block's north-east corner; the cream north face is blank panels
east of two window bays; the warehouse's east faces are brick with punched windows and one string course, cream
render on the lower floors at the south-east corner. Blind review (Fable) passed on round 2.
Windows (user 2026-12-18): the warehouse has its own floor grid so no window runs into its lower roof; the cream north
face is glazed in every bay (the aerial looked blank in shadow); west front wide, wide, narrow by the step.
Spools brick, yellow (unused here), dark (glass), white (cream precast); the hanging loop is the grey white+dark mix, the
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
# shared spool set (tools/plate.py, user 2026-12-19): brick, Sunburst yellow, black, white; grey = white + black,
# tan = yellow + black + white 35/35/30 layer cycle (no buff spool; the closest mix, CIEDE2000 2.4 from C2AE84)
PALETTE = [('brick', '8C4A3A'), ('yellow', 'F2B705'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676'), ('tanmix', 'C7AD85')]
MIXES = {'roofmix': ('white', 'dark', 60), 'tanmix': (('yellow', 'dark', 'white'), (35, 35, 30))}
SIZE_MM = float(os.environ.get('ORN_SIZE_MM', 85))    # longest side of the footprint

# footprint (metres, x east, y north, origin 39.95255 N 75.1541 W), OSM ways 335512393 + 335512394 merged
FOOT = [(-28.8, -18.8), (21.2, -27.1), (24.7, -6.8), (30.5, -7.8), (35.9, 23.5), (29.4, 24.6), (27.9, 16.2),
        (-19.3, 24.0), (-22.6, 3.8), (-25.0, 4.2)]
ZTOP, GF, FL = 31.0, 4.5, 3.75    # cream block: parapet band ~2/3 of a window height over the top row (Street View)
WFL = 3.6                          # warehouse floor pitch: its top-floor windows end 0.7 m under its lower roof
ZB = 29.4                          # old warehouse roof: half a storey under the cream block (aerials)
BANDS = ((10.4, 10.9), (19.4, 19.9)) # white string courses at a third and two thirds up the warehouse brick (aerial from the east)
PL = 1.5                           # brick plinth under the ground-floor windows (Street View: about half their height)
S = SIZE_MM / 64.7                 # mm per metre
MM = 1 / S                         # metres per mm
INLAY, RECESS = 0.8 * MM, 0.3 * MM
IREC = 0.5 * MM                      # bricked-over bays: infill panel recessed 0.5 mm so the pier-and-spandrel grid carries on
SKIN = 0.3 * MM                    # the cream grid (spandrels) stands 0.3 mm proud of the openings' plane...
PIL_P = 0.6 * MM                   # ...and the piers 0.6 mm, so glazed and bricked-over bays read as a framed grid
PROUD = 0.01                       # brick skins stand 0.013 mm proud so the white face under them subtracts cleanly
print(f'scale 1:{1000 / S:.0f}, 1 mm = {MM:.2f} m')

def floors():                      # (z0, z1) of the window on every floor above the ground floor
    out = []
    for i in range(7):
        z = GF + i * FL
        out.append((z + 0.55, z + 3.3) if i < 3 else (z + 1.0, z + 2.8))   # lower three rows ~1.5x taller (v_w3)
    return out

def wfloors():                     # the old warehouse's punched windows, floors 1-7 under its roof at ZB
    return [(GF + i * WFL + 0.6, GF + i * WFL + 2.7) for i in range(7)]

def prism(a, b, u0, u1, z0, z1, d0, d1):
    """Slab on edge a->b: u along the edge (m), d along the outward normal (m, + is outside)."""
    a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); t = (b - a) / L
    n = np.array([t[1], -t[0]])                 # outward for a counter-clockwise ring
    pts = [a + t * u0 + n * d0, a + t * u1 + n * d0, a + t * u1 + n * d1, a + t * u0 + n * d1]
    return Manifold.extrude(orn.cs_of(pts), z1 - z0).translate([0, 0, z0])

poly = Polygon(FOOT)
if not poly.exterior.is_ccw: FOOT = FOOT[::-1]
# cream block = way 335512393 at 31 m, old warehouse = way 335512394 at ZB; the warehouse tongue that OSM pushes into
# the cream block's east side (x -0.2..5, y -9..9) is really a light-well open down to floor 6 (aerials)
WEST = [(-28.8, -18.8), (2.7, -23.9), (5.2, -9.5), (-0.2, -8.6), (2.7, 9.6), (8.4, 8.7), (10.2, 19.2), (-19.3, 24.0),
        (-22.6, 3.8), (-25.0, 4.2)]
WEST = list(Polygon(WEST).intersection(Polygon(FOOT)).exterior.coords)[:-1]     # no sliver past the merged outline
body = Manifold.extrude(orn.cs_of(FOOT), ZB) + Manifold.extrude(orn.cs_of(WEST), ZTOP)
WELL = (-0.2, 5.0, -8.6, 9.4, 22.8)
body = body - orn.box(WELL[0], WELL[1], WELL[2], WELL[3], WELL[4], 99)
# full-storey stair/lift penthouse flush with the north face at the cream block's NE corner (tallest thing on the roof)
PENT = Manifold.extrude(orn.cs_of(list(Polygon(WEST).intersection(Polygon([(-4.5, 13.0), (5.8, 13.0), (5.8, 30), (-4.5, 30)])).exterior.coords)[:-1]), 3.4).translate([0, 0, ZTOP - 0.1])
roofadds = [PENT,
            orn.box(24.0, 29.0, -6.5, -1.5, ZB - 0.1, ZB + 2.4),            # bulkheads by the warehouse's rear jog
            orn.box(19.5, 23.5, -8.0, -4.0, ZB - 0.1, ZB + 1.8)]
# six sawtooth skylights in a row mid-way across the warehouse roof, a flat strip between them and the light-well: vertical glazed face to the north
for k in range(6):
    y0 = -22.0 + k * 3.6
    tri = orn.cs_of([(y0, 0), (y0 + 3.3, 0), (y0 + 3.3, 1.8)])
    roofadds.append(Manifold.extrude(tri, 6.0).rotate([90, 0, 90]).translate([11.0, 0, ZB - 0.1]))

cuts, dark, brick, squares, frames, skins = [], [], [], [], [], []
MB = 0.5 * MM                      # mullion / transom bar: 0.5 mm
def window(e, u0, u1, z0, z1, mull=True):
    """glass set RECESS deep; wide factory windows get white mullions about every 1.6 m and a transom (aerials:
    multi-pane steel sash in every bay, user 2026-12-19 'the building's vibe')"""
    a, b = e
    cuts.append(prism(a, b, u0, u1, z0, z1, -RECESS, 1.0))
    dark.append(prism(a, b, u0, u1, z0, z1, -RECESS - INLAY, -RECESS))
    if not mull: return
    w, h = u1 - u0, z1 - z0
    n = int(round(w / 1.25)) - 1     # one continuous ribbon per bay, divided into narrow lights by 0.5 mm mullions
    for k in range(1, n + 1):
        uc = u0 + w * k / (n + 1)
        frames.append(prism(a, b, uc - MB / 2, uc + MB / 2, z0, z1, -RECESS - INLAY, -RECESS + 0.1 * MM))

def infill(e, u0, u1, z0, z1):
    """a bricked-over window bay: the opening stays recessed but is filled with cream panel"""
    cuts.append(prism(e[0], e[1], u0, u1, z0, z1, -IREC, 1.0))

def cream_face(e, bays, ground=True, blank=(), widths=None, plinth=True):
    """bays across the edge, pilasters 1.1 m standing PIL_P proud, red squares on the pilasters at every floor;
    `blank` bays (j, floor) are bricked over: recessed cream infill, floor 0 = ground"""
    a, b = e; L = float(np.linalg.norm(np.subtract(b, a)))
    pil = 1.1; widths = widths or [1.0] * bays
    unit = (L - pil * (bays + 1)) / sum(widths); edges_u = np.cumsum([0] + [w * unit + pil for w in widths])
    for j in range(bays):
        u0 = pil + edges_u[j]; u1 = u0 + widths[j] * unit
        for i, (z0, z1) in enumerate(floors()):
            (infill if (j, i) in blank else window)(e, u0, u1, z0, z1)
        if ground: (infill if (j, 'g') in blank else window)(e, u0 + 0.3, u1 - 0.3, PL + 0.2, 3.9)
    skins.append(prism(a, b, 0, L, PL, ZTOP - 0.3, -0.05, SKIN))
    for j in range(bays + 1):
        uc = pil / 2 + edges_u[j]
        frames.append(prism(a, b, max(uc - pil / 2, 0), min(uc + pil / 2, L), PL, ZTOP - 0.3, -0.05, PIL_P))
        if uc < 0.6 or uc > L - 0.6: continue
        for z0, z1 in floors():
            q = 0.6
            squares.append(prism(a, b, uc - q / 2, uc + q / 2, z1 + 0.1, z1 + 0.1 + q, -INLAY, PIL_P + PROUD))
    if plinth: brick.append(prism(a, b, 0, L, 0, PL, -INLAY, PROUD))           # brick plinth
    else: skins.append(prism(a, b, 0, L, 0, PL + 0.01, -0.05, SKIN))         # cream to the ground

def punched(e, u0, u1, z0, z1):
    """warehouse window: white stone sill and lintel, a little wider than the opening (aerials 2026-12-19)"""
    window(e, u0, u1, z0, z1, mull=False)
    for lo, hi in ((z0 - 0.38, z0), (z1, z1 + 0.4)):
        frames.append(prism(e[0], e[1], u0 - 0.2, u1 + 0.2, lo, hi, -INLAY, PROUD))     # flush bands, no ledges

def brick_skin(e, u0, u1, z0, z1=None, bands=BANDS):
    """warehouse brick from z0 to the roof, broken by the white string courses"""
    a, b = e; z1 = ZB - 0.6 if z1 is None else z1      # a cream cornice band at the top
    cuts_z = [z0] + [z for bd in bands for z in bd if z0 < bd[0] < z1] + [z1]
    for lo, hi in zip(cuts_z[::2], cuts_z[1::2]): brick.append(prism(a, b, u0, u1, lo, hi, -INLAY, PROUD))

def brick_face(e, cols, u0=0.0, u1=None, ground=True, z0b=0.0, bands=BANDS, ww=1.7):
    """old warehouse side/back (aerial from the east): brick to the ground, punched windows in even columns on
    every floor, two white string courses"""
    a, b = e; L = float(np.linalg.norm(np.subtract(b, a))); u1 = L if u1 is None else u1
    brick_skin(e, u0, u1, z0b, bands=bands)
    frames.append(prism(e[0], e[1], u0, u1, ZB - 0.6, ZB, -INLAY, 0.4 * MM))     # cornice lip, 0.4 mm proud
    step = (u1 - u0) / max(cols, 1)
    for j in range(cols):
        uc = u0 + (j + 0.5) * step
        for z0, z1 in wfloors():
            if z0 >= z0b: punched(e, uc - ww / 2, uc + ww / 2, z0, z1)
        if ground: window(e, uc - 0.8, uc + 0.8, PL + 0.2, 3.6)


E = list(zip(FOOT, FOOT[1:] + FOOT[:1]))
def edge(p, q):
    for a, b in E:
        if (np.allclose(a, p) and np.allclose(b, q)) or (np.allclose(a, q) and np.allclose(b, p)): return (a, b)
    raise KeyError((p, q))

# west front: southern half (first bay from the step blank up to floor 5), the step, northern half
cream_face(edge((-28.8, -18.8), (-25.0, 4.2)), 3, blank={(0, i) for i in range(5)} | {(0, 'g')}, plinth=False)   # west front cream to the ground (v_w3, v_entrance)
cream_face(edge((-22.6, 3.8), (-19.3, 24.0)), 3, widths=[1.0, 1.0, 0.55], plinth=False)   # wide, wide, narrow by the step (v_w3)
# main entrance (Street View 2026-09 from the 9th St car park): a recessed glazed lobby under the middle bay of the
# northern half of the west front, double glass doors in the middle, a flat canopy over it. The door frame stands
# proud in white round one wide dark opening, under a dark fascia canopy, so it reads as the front door at ornament
# scale (user 2026-12-18: where's the door?)
ent = edge((-22.6, 3.8), (-19.3, 24.0)); a, b = ent; Le = float(np.linalg.norm(np.subtract(b, a)))
unit = (Le - 1.1 * 4) / 2.55; LU0 = 1.1 + unit + 1.1; LU1 = LU0 + unit; DC = (LU0 + LU1) / 2
LD = -3 * RECESS                                    # lobby glazing set back three times the window recess
cuts.append(prism(a, b, LU0, LU1, 0.0, 3.6, LD, 1.0))
dark.append(prism(a, b, LU0, LU1, 0.0, 3.6, LD - INLAY, LD))
FB = 0.45                                           # frame bar, 0.6 mm
for u0, u1, z0, z1 in [(DC - 1.1 - FB, DC - 1.1, 0.0, 2.9), (DC + 1.1, DC + 1.1 + FB, 0.0, 2.9),   # jambs
                       (DC - 1.1 - FB, DC + 1.1 + FB, 2.9, 2.9 + FB),                               # head
                       (LU0, LU1, 2.9 + FB, 3.6)]:                                                  # transom band
    frames.append(prism(a, b, u0, u1, z0, z1, LD - INLAY, 0.25 * MM))
canopy = prism(a, b, LU0 - 0.5, LU1 + 0.5, 3.5, 4.2, -INLAY, 0.75)        # dark bronze fascia canopy, 1 mm deep
lobby_void = prism(a, b, LU0, LU1, 0.0, 3.6, LD - INLAY - 0.05, 1.0)     # clears the brick plinth out of the lobby
# north side (aerial from the north): cream block ribbon windows on the ground floor all along but on the upper
# floors in every bay (Street View from the north-west; the aerial's blank-looking east half was shadowed texture);
# then the warehouse in brick, 4 window columns
north = edge((-19.3, 24.0), (27.9, 16.2)); a, b = north; Ln = float(np.linalg.norm(np.subtract(b, a)))
assert a[0] > b[0]                                      # counter-clockwise ring: the north edge runs east -> west
u_w = float(np.dot(np.subtract((10.2, 19.2), a), np.subtract(b, a)) / Ln)     # warehouse 0..u_w | cream u_w..Ln
pil = 1.1; nb = 5; bw = (Ln - u_w - pil * (nb + 1)) / nb
# cream one-storey base (no brick plinth) under a dark shadow line where the upper floors step out (aerial north)
dark.append(prism(a, b, u_w, Ln, 4.15, 4.6, -INLAY, -0.3 * MM)); cuts.append(prism(a, b, u_w, Ln, 4.15, 4.6, -0.3 * MM, 1.0))
for j in range(nb):        # east -> west; the three eastern bays are bricked over, ground floor too (aerial 2026-12-19)
    u0 = u_w + pil + j * (bw + pil); f = window if j >= nb - 2 else infill
    f(north, u0 + 0.3, u0 + bw - 0.3, 1.0, 3.7)
    for z0, z1 in floors(): f(north, u0, u0 + bw, z0, z1)
skins.append(prism(north[0], north[1], u_w, Ln, 4.6, ZTOP - 0.3, -0.05, SKIN))
for j in range(nb + 1):
    uc = u_w + pil / 2 + j * (bw + pil)
    frames.append(prism(north[0], north[1], uc - pil / 2, uc + pil / 2, PL, ZTOP - 0.3, -0.05, PIL_P))
    if j > 0:
        for z0, z1 in floors(): squares.append(prism(north[0], north[1], uc - 0.3, uc + 0.3, z1 + 0.1, z1 + 0.7, -INLAY, PIL_P + PROUD))
# warehouse north face (aerial north): cream ground floor, white lintel bands across the top two floors, cornice
brick_face(north, 4, 0, u_w, ground=False, z0b=4.5, bands=((GF + 5 * WFL + 2.6, GF + 5 * WFL + 3.1), (GF + 6 * WFL + 2.6, GF + 6 * WFL + 2.9)))
for j in range(4):
    uc = (j + 0.5) * u_w / 4; window(north, uc - 1.5, uc + 1.5, 1.0, 3.7, mull=False)   # ground-floor openings in cream
# south side on Filbert St: cream west block, brick warehouse east of the old party wall at x = 2.7
south = edge((-28.8, -18.8), (21.2, -27.1))
a, b = south; Ls = float(np.linalg.norm(np.subtract(b, a)))
brick.append(prism(a, b, 0, Ls, 0, PL, -INLAY, PROUD))           # brick plinth
u_party = float(np.dot(np.subtract((2.7, -23.9), a), np.subtract(b, a)) / Ls)
pil = 1.1; bw = (u_party - pil * 6) / 5
for j in range(5):
    u0 = pil + j * (bw + pil)
    for z0, z1 in floors(): window(south, u0, u0 + bw, z0, z1)
    window(south, u0 + 0.3, u0 + bw - 0.3, PL + 0.2, 3.9)
    for z0, z1 in floors():
        uc = u0 + bw + pil / 2
        if j < 4: squares.append(prism(a, b, uc - 0.3, uc + 0.3, z1 + 0.1, z1 + 0.7, -INLAY, PIL_P + PROUD))
skins.append(prism(a, b, 0, u_party, PL, ZTOP - 0.3, -0.05, SKIN))
for j in range(6):           # pilasters
    uc = pil / 2 + j * (bw + pil)
    frames.append(prism(a, b, max(uc - pil / 2, 0), uc + pil / 2, PL, ZTOP - 0.3, -0.05, PIL_P))
# old warehouse on Filbert St (Street View 2024-10, from 8th St and 9th St): from the party wall eastwards a brick
# bay with three narrow window columns, a full-height cream strip with one wide window column, and a blank brick
# corner pier that runs to the ground; a two-storey cream base under the brick bay and the strip, on the brick plinth
U_BAY, U_STRIP = 8.6, 14.6                      # offsets past the party wall
brick_skin(south, u_party, u_party + U_BAY, 8.8)
brick_skin(south, u_party + U_STRIP, Ls, 0)
for j in range(3):
    uc = u_party + (j + 0.5) * U_BAY / 3
    for z0, z1 in wfloors():
        if z0 >= 8.8: window(south, uc - 0.65, uc + 0.65, z0, z1)
# the cream base under the brick bay: wide ribbon windows on the ground floor and floor 1 (v_s)
for z0, z1 in [(PL + 0.2, 3.9)] + [w for w in wfloors() if w[0] < 8.8]:
    window(south, u_party + 0.6, u_party + U_BAY - 0.6, z0, z1)
uc = u_party + (U_BAY + U_STRIP) / 2
for z0, z1 in wfloors(): window(south, uc - 1.5, uc + 1.5, z0, z1)
window(south, uc - 1.5, uc + 1.5, PL + 0.2, 3.9)
# east side (aerial from the east, over the parking garage): brick with punched windows on every floor, 3 columns on
# the southern face (over cream render up to floor 3), 3 on the long northern one; the narrow brick stair tower at the north-east end
brick_face(edge((21.2, -27.1), (24.7, -6.8)), 3, ground=False)   # brick with windows down to floor 1 (aerial 882bf4f7; the
# pale patch in Street View v_s3 is sunlit brick behind the garage ramp, not render: user 2026-12-19 asked)
brick_face(edge((24.7, -6.8), (30.5, -7.8)), 1)
brick_face(edge((30.5, -7.8), (35.9, 23.5)), 3)
brick_face(edge((35.9, 23.5), (29.4, 24.6)), 2)
brick_face(edge((29.4, 24.6), (27.9, 16.2)), 1)
# light-well: brick on its east wall (the warehouse) between the well floor and the warehouse roof
brick.append(orn.box(WELL[1] - INLAY, WELL[1], WELL[2], WELL[3], WELL[4], ZB))

m = orn.Model(NAME, PALETTE)
m.set_priority(['white', 'brick', 'dark', 'roofmix', 'yellow', 'tanmix']); m.fixed_slots = True; m.mixes = MIXES
m.print_settings = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                        top_shell_layers='4', bottom_shell_layers='3')
m.add('white', orn.union([orn.union([body] + roofadds + skins) - orn.union(cuts)] + frames))
m.add('brick', orn.union(brick + squares) - orn.union(cuts + [lobby_void] + frames))
m.add('dark', orn.union(dark + [canopy]) - orn.union(frames))
ARCH_OD, ARCH_TUBE = 12.0, 2.2
# balance (user 2026-12-19): the loop goes over the printed ornament's centre of mass. With 2 walls, 4/3 shells and 5%
# infill the mass is mostly the shells, and every colour part has its own walls (print_com).
# That point falls over the light-well, so the loop is a wider half-ring centred on it in the xz plane (the wire runs
# north-south) that spans the well: its west foot sinks into the cream roof, its east foot stands on the warehouse roof.
def print_com(solids):
    """each colour part prints with its own 2 walls: shell = min(volume, area x 0.84 mm), the rest at 5% infill"""
    tot, acc = 0.0, np.zeros(3)
    for sol in solids:
        if sol.is_empty(): continue
        t = orn.to_trimesh(sol); sh = min(t.volume, t.area * 0.84 * MM); inf = max(t.volume - sh, 0) * 0.05
        c_sh = t.center_mass if sh >= t.volume else t.centroid
        acc += c_sh * sh + t.center_mass * inf; tot += sh + inf
    return acc / tot
COM = print_com(m.resolve().values())
r_t = ARCH_TUBE / 2 * MM
R_c = max(COM[0] - WELL[0] + r_t + 0.15, WELL[1] + r_t + 0.15 - COM[0], 6.0 * MM - r_t)   # both feet clear of the well
loop = orn.torus(R_c, r_t).rotate([90, 0, 0]).translate([COM[0], COM[1], ZB])
loop = loop - orn.box(-99, 99, -99, 99, -99, ZB - 0.02)
m.add('roofmix', loop)
print(f'centre of mass (m) {np.round(COM, 2)}; loop centred on it, outer diameter {2 * (R_c + r_t) * S:.1f} mm')
m.layer_ranges = [(round(ZB * S - 0.4, 1), 200, {'layer_height': '0.1'})]     # the grey loop only
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring=False)
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write(
    f'{NAME}: Snapmaker Orca filament slots\n\n  1  brick #8C4A3A\n  2  yellow #F2B705 (unused here)\n  3  dark  #23292F\n'
    '  4  white #EEEAE0\n  5  roofmix #747676   MIXED: filament 4 (white) + filament 3 (dark), 60% dark (hanging loop only)\n'
    '  6  tanmix #C7AD85   MIXED (layer cycle): 35% yellow + 35% dark + 30% white (unused here)\n\n'
    'Open the 3mf in Snapmaker Orca: complete U1 project, 0.2 mm layers with 0.1 mm only over the grey loop,\n'
    '2 walls, 5% lightning infill. Load brown/brick, Sunburst yellow, black, white into toolheads 1-4.\n')
