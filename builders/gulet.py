"""Turkish gulet -> toy-style hanging ornament (~80 mm with the knee), companion to vapur.py and gonca.py.

From the user's reference photos (Bodrum charter gulets): varnished wood topsides over a white bottom with a white
rubbing strake, a raked clipper bow with a carved knee under the bowsprit, a rounded counter stern, teak deck, a low
varnished deckhouse with dark windows and a white roof, a white awning over the aft cockpit, and two wooden masts (tall
main forward, shorter mizzen aft).

Printability: the bowsprit is a solid knee whose underside rises at 45 degrees; the awning sits on a small aft doghouse
with 45-degree valances instead of floating on posts. Both masts carry a cap for real thread rigging (bow knee ->
mainmast -> mizzen -> stern). The hanging arch stands on the deckhouse roof at the centre of mass, between the masts.
Units mm; x from the stern, y across, z up from the keel. ORN_RING=0: no ring.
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
NAME = 'gulet' + ('' if RING else '-noring')
PALETTE = [('white', 'F3F1EA'), ('wood', '9A5B2C'), ('black', '1C1C1E')]
m = orn.Model(NAME, PALETTE)
m.set_priority(['white', 'wood', 'black'])   # later wins

INLAY = 0.6
L, B = 68.0, 21.0      # hull length at the rail (stem top), beam
HT = 16.0
BULW = 1.0
WOODZ = 6.4            # varnished topsides start here; white below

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
def outside(inner, region): return region - inner

# ---------------------------------------------------------------- hull: clipper bow raked 45 deg, rounded counter stern

def slice_pts(z, inset=0.0, n=37.67):
    Bz = B * (0.78 + 0.22 * min(1.0, z / 4.5)) + 0.3 * max(0.0, z - 4.5) / HT
    xs = 6.0 * max(0.0, 1 - z / 11.0) ** 1.2 + inset                 # counter stern
    xb = L - 11.5 * max(0.0, 1 - z / 12.0) - inset * 1.8               # clipper stem, 45 deg rake below the rail
    hb = Bz / 2 - inset
    rs = hb * 1.0
    xb0 = xb - 0.42 * (xb - xs)
    out = []
    for x in np.linspace(xs, xb, int(n * 3)):
        if x < xs + rs:
            u = (xs + rs - x) / rs; b = hb * math.sqrt(max(0.0, 1 - u * u))
        elif x > xb0:
            t = (x - xb0) / (xb - xb0); b = hb * (1 - t ** 1.7)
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

def sheer(x):   # gentle sweep, highest at the bow
    return 11.0 + 2.6 * max(0.0, (x - 36) / (L - 36)) ** 2 + 1.0 * max(0.0, (16 - x) / 16) ** 2

def above(fn, dz=0.0, x0=-10, x1=L + 20, n=140):
    xs = np.linspace(x0, x1, n)
    return xz_prism([(x, fn(x) + dz) for x in xs] + [(x1, 200), (x0, 200)], -100, 100)

H_out = hull_solid(); H_in = hull_solid(INLAY); H_well = hull_solid(1.0)
hull = H_out - above(sheer, BULW) - (H_well ^ above(sheer, 0.0))
m.add('white', hull)
# varnished topsides, rail cap and bulwark lining, teak deck; a white rubbing strake is left in the wood band
strake = box(-50, L + 50, -50, 50, 9.0, 9.55)
paint('wood', hull, (hull_solid(-1.0) ^ box(-50, L + 50, -50, 50, WOODZ, 100)) - above(sheer, BULW) - outside(H_in, strake))   # capped at the rail: above it the cutter would eat the white roofs
# portlights: small dark ovals along the wood band
ports = [rect(x, 7.4, x + 1.7, 8.3).offset(0.25, orn.JoinType.Round) for x in np.arange(14.0, 56.0, 4.2)]
paint('black', hull, outside(H_in, xz_prism(U(ports), -50, 50)))

# carved knee under the bowsprit: a stem plate whose underside rises at 45 degrees to the bowsprit tip
tipx, tipz = L + 3.0, sheer(L) + 1.4
# cutwater / gammon knee: a plate running parallel to the raked stem, 3 mm ahead of it, from the keel (on the bed) up
# to the bowsprit. The stem is raked ~46 degrees, so the plate's front never overhangs more than that.
def stem_x(z): return L - 11.5 * max(0.0, 1 - z / 12.0)
zs_k = list(np.linspace(0.0, 12.0, 16)) + [tipz - 1.1]
front = [(stem_x(z) + 3.0, z) for z in zs_k]
knee_poly = [(stem_x(0.0) - 1.5, 0.0)] + front + [(tipx, tipz), (L - 2.0, sheer(L - 2.0) + BULW), (stem_x(0.0) - 1.5, 3.0)]
kn = xz_prism(knee_poly, -0.8, 0.8)
m.add('wood', kn)
# bowsprit spar along the top of the knee (round, tapering), its underside carried by the knee
m.add('wood', Manifold.cylinder(tipx - L + 2.0, 0.85, 0.6, 20).rotate([0, 90, 0]).translate([L - 2.0, 0, tipz - 0.55]))

# ---------------------------------------------------------------- deckhouse, aft doghouse + awning

DK = 11.0
XD0, XD1, DY = 26.0, 52.0, 6.4
DH = DK + 4.6                                  # deckhouse top
dfp = rect(XD0, -DY, XD1, DY).offset(-1.5, orn.JoinType.Round).offset(1.5, orn.JoinType.Round)
dh = dfp.extrude(DH - (DK - 1.5)).translate([0, 0, DK - 1.5])
dh_in = dfp.offset(-INLAY, orn.JoinType.Round).extrude(40).translate([0, 0, DK - 3])
m.add('wood', dh)
wins = [rect(x, DK + 1.6, x + 3.2, DK + 3.4).offset(0.3, orn.JoinType.Round) for x in (28.5, 33.0, 37.5, 42.0, 46.5)]
paint('black', dh, outside(dh_in, xz_prism(U(wins), -50, 50)))
paint('black', dh, outside(dh_in, yz_prism(U([rect(-4.2, DK + 1.6, -1.0, DK + 3.4).offset(0.3, orn.JoinType.Round),
                                                rect(1.0, DK + 1.6, 4.2, DK + 3.4).offset(0.3, orn.JoinType.Round)]), XD1 - 1, XD1 + 5)))
m.add('white', dfp.offset(0.0, orn.JoinType.Round).extrude(0.9).translate([0, 0, DH - 0.3]))      # white roof, flush
RT = DH + 0.6

# aft doghouse (wood) carrying the white awning
XA0, XA1, AY = 10.0, 22.0, 5.0
ah = box(XA0, XA1, -AY, AY, DK - 1.5, DK + 5.6)
ah_in = box(XA0 + INLAY, XA1 - INLAY, -AY + INLAY, AY - INLAY, DK - 3, DK + 8)
m.add('wood', ah)
paint('black', ah, outside(ah_in, xz_prism(U([rect(x, DK + 2.2, x + 2.4, DK + 4.2) for x in (11.4, 14.6)]), -50, 50)))
AWZ = DK + 5.6
aw_lo = rect(XA0, -AY, XA1, AY)
aw_hi = rect(XA0 - 1.7, -AY - 1.7, XA1 + 1.7, AY + 1.7).offset(-1.0, orn.JoinType.Round).offset(1.0, orn.JoinType.Round)
m.add('white', Manifold.batch_hull([aw_lo.extrude(0.01).translate([0, 0, AWZ - 0.3]),
                                    aw_hi.extrude(0.7).translate([0, 0, AWZ + 1.7])]))   # 45-degree valance all round

# ---------------------------------------------------------------- masts with caps for thread rigging

def mast(x, z0, z1, r0=1.15, r1=0.75):
    return union([Manifold.cylinder(z1 - z0, r0, r1, 24).translate([x, 0, z0]),
                  Manifold.cylinder(0.6, r1, r1 + 0.6, 24).translate([x, 0, z1 - 0.2]),
                  Manifold.cylinder(0.5, r1 + 0.6, r1 + 0.6, 24).translate([x, 0, z1 + 0.4])])
MAINX, MIZX = 47.0, 16.0      # mizzen steps through the awning, as on real gulets; the ring stands between
m.add('wood', mast(MAINX, DH - 0.3, 52.0))
m.add('wood', mast(MIZX, DK - 0.5, 44.0))   # through the doghouse and awning
# a boom on each mast would be a horizontal cantilever: left off. 1 mm hole across the stern to tie the backstay.
HOLES = Manifold.cylinder(40, 0.5, 0.5, 20).rotate([90, 0, 0]).translate([2.6, 20, sheer(2.6) - 1.3])
HOLES = union([HOLES, Manifold.cylinder(4, 0.5, 0.5, 20).rotate([90, 0, 0]).translate([tipx - 1.2, 2, tipz - 0.55 - 1.7])])
m.resolve = lambda: {k: v - HOLES for k, v in _resolve().items()}

out = os.path.join(ROOT, 'out', NAME)
body = union([s for v in m.parts.values() for s in v])
com = orn.to_trimesh(body).center_mass
print(f'{NAME}: COM x={com[0]:.2f} (deckhouse {XD0}-{XD1}, masts {MIZX}/{MAINX})')
assert MIZX + 8 < com[0] < MAINX - 8, 'ring would foul a mast'
# half-circle arch for a wire hook, white so both feet sink into the white roof (no brittle post)
parts, summary = orn.finish(m, 1.0, out, ring=RING, ring_key='white', ring_od_mm=8.0, ring_tube_mm=2.0, ring_arch=True)
import json
print(json.dumps({k: summary[k] for k in ('size_mm', 'extruders', 'dropped_slivers', 'overlaps_mm3')}, indent=1))
print('exterior bodies', summary['parts']['_exterior']['bodies'], 'overhang', summary['parts']['_exterior']['overhang_mm2'],
      {k: v for k, v in summary['parts']['_exterior']['overhang_by_z'].items() if v > 2})
