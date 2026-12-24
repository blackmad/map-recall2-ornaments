"""Gonca, old-style Bosphorus steam yacht -> toy-style hanging ornament (~74 mm), companion to builders/vapur.py.

From the user's reference renders (Downloads/gonca-old-style-yacht-1.snapshot.1, copied to ref/gonca/): black topsides
with a wooden rail cap and a strong sheer rising to a plumb stem, red below the waterline, a counter stern, a long
cream deckhouse with arched black windows, a brown wheelhouse forward and a brown aft cabin under a cream canopy, a tall
thin yellow-orange funnel with a flared black top and a black "C", orange vent cowls, two raked masts, gold scrollwork
on the bow. (The stern ensign is left off: a free-flying flag starts its first layer in mid-air.)

Shortened and chubby like the ferry. The funnel stands on the centre of mass and carries the hanging arch.
Units mm; x from the stern, y across, z up from the keel. ORN_RING=0: no ring. ORN_BROWN=1: 5th colour (brown wood);
the 4-colour version paints the wood red.
"""
import sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
os.environ.setdefault("ORN_SIMPLIFY", "0.0005")
import numpy as np
from manifold3d import Manifold, CrossSection
import orn
from orn import box, xz_prism, yz_prism, cs_of, union

RING = os.environ.get('ORN_RING', '1') == '1'
BROWN = os.environ.get('ORN_BROWN', '0') == '1'
NAME = 'gonca' + ('-brown' if BROWN else '') + ('' if RING else '-noring')
PALETTE = [('cream', 'EFE6CC'), ('black', '1C1C1E'), ('red', 'B3202A'), ('gold', 'E9A21B')] + ([('brown', '5A3725')] if BROWN else [])
WOOD = 'brown' if BROWN else 'red'
m = orn.Model(NAME, PALETTE)
m.set_priority(['cream'] + (['brown'] if BROWN else []) + ['red', 'black', 'gold'])   # later wins

INLAY = 0.6
L, B = 74.0, 20.0
HT = 18.0
BULW = 1.2
WL = 5.6           # waterline: red below

def rect(x0, y0, x1, y1): return cs_of([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
def U(cs_list): return CrossSection.batch_boolean(cs_list, orn.OpType.Add)

# ---------------------------------------------------------------- inlay painting (see vapur.py: cutters run outward)
CUT = {k: [] for k, _ in PALETTE}
def paint(key, base, cutter):
    m.add(key, base ^ cutter); CUT[key].append(cutter)
def _resolve():
    out = {}; taken = Manifold()
    for k in reversed(m.priority):
        s = union(m.parts[k])
        out[k] = s - taken if not taken.is_empty() else s
        taken = union([taken, s] + CUT[k])
    return out
m.resolve = _resolve
def outside(inner, region): return region - inner

# ---------------------------------------------------------------- hull: counter stern, plumb stem with round forefoot

def slice_pts(z, inset=0.0, n=37.67):
    Bz = B * (0.80 + 0.20 * min(1.0, z / 4.0)) + 0.3 * max(0.0, z - 4) / HT
    xs = 7.0 * max(0.0, 1 - z / 9.0) ** 1.3 + inset                 # cut-up counter stern
    xb = L - 3.2 * max(0.0, 1 - z / 5.0) ** 2 - inset * 1.8          # plumb stem, rounded forefoot
    hb = Bz / 2 - inset
    rs = hb * 0.95
    xb0 = xb - 0.34 * (xb - xs)
    out = []
    for x in np.linspace(xs, xb, int(n * 3)):
        if x < xs + rs:
            u = (xs + rs - x) / rs; b = hb * math.sqrt(max(0.0, 1 - u * u))
        elif x > xb0:
            t = (x - xb0) / (xb - xb0); b = hb * (1 - t ** 1.9)
        else:
            b = hb
        out.append((x, b))
    return [(x, y, z) for x, y in out] + [(x, -y, z) for x, y in out]

def ring_pts(z, inset):
    p = slice_pts(z, inset); h = len(p) // 2
    return p[:h] + p[h:][::-1][1:-1]

def hull_solid(inset=0.0):
    import trimesh
    zs = [0.0, 0.57, 1.13, 1.71, 2.47, 3.31, 4.13] + list(np.linspace(5.13, HT, 10))
    rings = [ring_pts(z, inset) for z in zs]
    n = len(rings[0]); V = np.array([p for r in rings for p in r], float)
    F = []
    for k in range(len(zs) - 1):
        a0, b0 = k * n, (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            F += [[a0 + i, a0 + j, b0 + j], [a0 + i, b0 + j, b0 + i]]
    cb = len(V); ct = cb + 1
    V = np.vstack([V, [V[:n].mean(0)], [V[-n:].mean(0)]])
    F += [[cb, (i + 1) % n, i] for i in range(n)]
    F += [[ct, (len(zs) - 1) * n + i, (len(zs) - 1) * n + (i + 1) % n] for i in range(n)]
    tm = trimesh.Trimesh(V, np.array(F), process=False)
    if tm.volume < 0: tm.invert()
    return orn.to_manifold(tm)

def sheer(x):   # strong sweep up to the bow, a little at the stern
    return 11.6 + 4.6 * max(0.0, (x - 40) / (L - 40)) ** 2 + 1.2 * max(0.0, (16 - x) / 16) ** 2

def above(fn, dz=0.0, x0=-10, x1=L + 10, n=140):
    xs = np.linspace(x0, x1, n)
    return xz_prism([(x, fn(x) + dz) for x in xs] + [(x1, 200), (x0, 200)], -100, 100)
def between(fn, dz0, dz1): return above(fn, dz0) - above(fn, dz1)

H_out = hull_solid(); H_in = hull_solid(INLAY); H_well = hull_solid(1.0)
hull = H_out - above(sheer, BULW) - (H_well ^ above(sheer, 0.0))
# hull base is wood (deck planking + rail cap); red bottom below the waterline, black topsides in between
m.add(WOOD, hull)
if BROWN: paint('red', hull, box(-50, L + 50, -50, 50, -50, WL))
deck_zone = H_in ^ above(sheer, -INLAY)     # 0.4 mm wood lining inside the bulwark; walls off the well (coplanar = pinch)
topsides = (hull_solid(-1.0) ^ box(-50, L + 50, -50, 50, WL, 100)) - above(sheer, BULW - 0.7) - deck_zone
paint('black', hull, topsides)
paint('gold', hull, outside(H_in, box(-50, L + 50, -50, 50, WL + 0.5, WL + 1.0)))    # thin gilt boot-top line

# gold scrollwork on each bow: a wavy vine with round leaves
def scroll_cs(x0, x1, zc, amp=0.75, w=0.55):
    """zc: function of x, so the vine follows the sheer."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    xs = np.linspace(x0, x1, 60)
    vine = LineString([(x, zc(x) + amp * math.sin((x - x0) / (x1 - x0) * 2.6 * math.pi)) for x in xs])
    geo = [vine.buffer(w / 2, cap_style=1)]
    for i, x in enumerate(np.linspace(x0 + 1.2, x1 - 0.8, 5)):
        z = zc(x) + amp * math.sin((x - x0) / (x1 - x0) * 2.6 * math.pi)
        geo.append(Point(x, z + (1.0 if i % 2 else -1.0)).buffer(0.62, 12))
        geo.append(LineString([(x, z), (x, z + (0.8 if i % 2 else -0.8))]).buffer(0.25))
    return orn.cs_shapely(unary_union(geo))
paint('gold', hull, outside(H_in, xz_prism(scroll_cs(L - 15.5, L - 4.0, lambda x: sheer(x) - 2.5), -50, 50)))

# ---------------------------------------------------------------- cream deckhouse with arched windows

DK = 11.6                     # deck level amidships
XH0, XH1 = 6.0, 59.0
HT1 = 19.6                    # deckhouse roof
fp_full = cs_of([(x, y) for x, y, _ in ring_pts(12.5, 1.15)])   # closed ring (slice_pts lists the two sides separately)   # off the well wall (inset 1.0): coplanar walls pinch
house_fp = fp_full ^ CrossSection.circle(36.0, 96).translate([XH1 - 36.0, 0]) ^ rect(XH0, -50, 200, 50)
house = house_fp.extrude(HT1 - (DK - 2)).translate([0, 0, DK - 2])
house_in = house_fp.offset(-INLAY, orn.JoinType.Round).extrude(40).translate([0, 0, DK - 3])
m.add('cream', house)
arches = [orn.arch_poly(x, x + 2.0, 13.6, 16.6, 10) for x in list(np.arange(9.0, 25.0, 3.1)) + list(np.arange(37.0, 56.0, 3.1))]
doors = [rect(28.6, DK + 0.2, 30.8, 17.8), rect(33.0, DK + 0.2, 35.2, 17.8)]
paint('black', house, outside(house_in, xz_prism(U([cs_of(a) for a in arches]), -50, 50)))
paint(WOOD, house, outside(house_in, xz_prism(U(doors), -50, 50)))
# upper deck: cream slab with a 45-degree underside, a little wider than the house
slab_fp = house_fp.offset(0.8, orn.JoinType.Round)
ST = HT1 + 1.2
m.add('cream', Manifold.batch_hull([house_fp.offset(-0.4, orn.JoinType.Round).extrude(0.01).translate([0, 0, HT1 - 1.2]),
                                    slab_fp.extrude(ST - HT1).translate([0, 0, HT1])]))

# forward wheelhouse (wood) with black windows and a cream roof
WX0, WX1, WY = 44.0, 54.0, 6.2
wh = box(WX0, WX1, -WY, WY, ST - 0.3, ST + 5.0)
wh_in = box(WX0 + INLAY, WX1 - INLAY, -WY + INLAY, WY - INLAY, ST - 1, ST + 7)
m.add(WOOD, wh)
paint('black', wh, outside(wh_in, xz_prism(U([rect(x, ST + 1.8, x + 2.0, ST + 4.0) for x in (45.3, 48.0, 50.7)]), -50, 50)))
paint('black', wh, outside(wh_in, yz_prism(U([rect(y, ST + 1.8, y + 2.2, ST + 4.0) for y in (-5.0, -1.1, 2.8)]), WX1 - 1, WX1 + 5)))
m.add('cream', Manifold.batch_hull([box(WX0, WX1, -WY, WY, ST + 4.6, ST + 5.0),
                                    box(WX0 - 0.6, WX1 + 0.6, -WY - 0.6, WY + 0.6, ST + 5.0, ST + 5.8)]))

# aft cabin (wood) under a long cream canopy
AX0, AX1, AY = 9.0, 19.0, 5.0
ac = box(AX0, AX1, -AY, AY, ST - 0.3, ST + 4.4)
ac_in = box(AX0 + INLAY, AX1 - INLAY, -AY + INLAY, AY - INLAY, ST - 1, ST + 7)
m.add(WOOD, ac)
paint('black', ac, outside(ac_in, xz_prism(U([rect(x, ST + 1.6, x + 1.8, ST + 3.6) for x in (10.6, 13.1, 15.6)]), -50, 50)))
# flat canopy on the cabin plus three posts at its after edge: the part aft of the cabin prints as short bridges
# (cabin wall -> posts), the sides overhang the cabin by only 1 mm
CY = AY + 1.0
canopy_fp = rect(XH0 - 1.0, -CY, AX1 + 1.0, CY).offset(-0.6, orn.JoinType.Round).offset(0.6, orn.JoinType.Round)
m.add('cream', canopy_fp.extrude(0.9).translate([0, 0, ST + 4.4]))
for y in (-CY + 0.5, 0.0, CY - 0.5):
    m.add('cream', box(XH0 - 0.7, XH0 + 0.3, y - 0.5, y + 0.5, ST - 0.3, ST + 4.6))

# vent cowls beside the funnel come after the COM; masts now (raked aft ~8 degrees)
def mast(x, z0, z1, r0=1.05, r1=0.7, rake=8.0):
    return Manifold.cylinder(z1 - z0, r0, r1, 20).rotate([0, -rake, 0]).translate([x, 0, z0])
m.add('gold', mast(25.0, ST - 0.3, 41.0))
m.add('gold', mast(52.0, ST + 5.0, 43.0))

# ---------------------------------------------------------------- funnel on the centre of mass, carrying the ring

body = union([s for v in m.parts.values() for s in v])
com = orn.to_trimesh(body).center_mass
FXC = float(round(com[0] * 2) / 2)
print(f'{NAME}: body COM x={com[0]:.2f} -> funnel at x={FXC}')
FR = 2.7
FZ0, FZB, FZ1 = ST - 0.3, ST + 15.0, ST + 17.4
funnel = union([Manifold.cylinder(FZB - FZ0, FR, FR, 48).translate([FXC, 0, FZ0]),
                Manifold.cylinder(FZ1 - FZB, FR, FR + 1.0, 48).translate([FXC, 0, FZB])])   # flared top (22 deg)
# black top and the black "C" are cut out of the gold by hand (black sits below gold in the priority)
f_in = Manifold.cylinder(40, FR - INLAY, FR - INLAY, 48).translate([FXC, 0, FZ0 - 1])
C = (CrossSection.circle(1.55, 40) - CrossSection.circle(0.85, 40)) - rect(0.2, -0.45, 3, 0.45)
blk = union([Manifold.cylinder(FZ1 - FZB + 3, FR + 3, FR + 3, 48).translate([FXC, 0, FZB - 0.8]),
             outside(f_in, xz_prism(C.translate([FXC, ST + 10.6]), -50, 50))])
m.add('gold', funnel - blk)
m.add('black', funnel ^ blk)
# boiler casing at the funnel foot and two vent cowls
m.add('gold', box(FXC - 4.2, FXC + 4.2, -3.4, 3.4, ST - 0.3, ST + 2.2))
for y in (-4.6, 4.6):
    cowl = union([Manifold.cylinder(6.5, 0.95, 0.95, 20).translate([FXC - 5.2, y, ST - 0.3]),
                  Manifold.cylinder(1.6, 0.95, 1.7, 20).translate([FXC - 5.2, y, ST + 6.2])])
    m.add('gold', cowl)

out = os.path.join(ROOT, 'out', NAME)
# half-circle arch for a wire hook, both feet sunk in (no brittle post)
parts, summary = orn.finish(m, 1.0, out, ring=RING, ring_key='black', ring_od_mm=7.0, ring_tube_mm=1.8, ring_arch=True)
import json
print(json.dumps({k: summary[k] for k in ('size_mm', 'extruders', 'dropped_slivers', 'overlaps_mm3')}, indent=1))
print('exterior bodies', summary['parts']['_exterior']['bodies'], 'overhang', summary['parts']['_exterior']['overhang_mm2'])
