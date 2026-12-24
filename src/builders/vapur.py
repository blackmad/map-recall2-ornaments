"""Şehir Hatları vapuru -> toy-style hanging ornament (~144 mm: modelled at ~72 mm, printed at 2x), after the İstanbul Oyuncak Müzesi wooden toy.

A chubby, shortened Bosphorus ferry: white hull with a red boot top and a gold rubbing strake, black window rows,
a red upper deck, yellow mast and deckhouses, and the stack in Şehir Hatları colours (white body with the red
crossed-anchor + crescent-and-star emblem, yellow band, black cap; tapered and raked like the company logo's stack). The stack sits on the centre of mass so the
arch can rise straight out of its cap.

Units are millimetres; x along the boat from the stern, y across (0 = centreline), z up from the keel.
ORN_RING=0 builds the ring-less version; ORN_GREEN=1 adds a 5th colour (dark green decks, like the toy).
ORN_SCALE=1.5 builds the mid-size ornament (~107 mm, `vapur-mid`): halfway between the original 1x (~71 mm, too small)
and the 2x print (~142 mm, too big). Its 3mf carries print settings for speed (see SPEED below).
"""
import sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
os.environ.setdefault("ORN_SIMPLIFY", "0.0005")   # curved hull: 0.01 lets the inlays drift apart; this only drops float32 slivers
import numpy as np
from manifold3d import Manifold, CrossSection, FillRule
import orn
from orn import box, xz_prism, yz_prism, cs_of, union

RING = os.environ.get('ORN_RING', '1') == '1'
GREEN = os.environ.get('ORN_GREEN', '0') == '1'
SCALE = float(os.environ.get('ORN_SCALE', '2.0'))
# LOOSE_MASTS (default for the mid size): the two thin yellow masts run through ~40 % of the layers and add a tool
# change to nearly every one of them. Printed instead lying flat beside the hull (yellow only in the first ~3 mm,
# where the plate is red anyway) and glued into 4 mm sockets. Balanced with the masts in place, so the arch is too.
# ORN_MASTS=0: no masts at all (and no thread-stay holes); the stack, and so the arch, move to the new centre of mass.
MASTS_ON = os.environ.get('ORN_MASTS', '1') == '1'
LOOSE_MASTS = MASTS_ON and os.environ.get('ORN_LOOSE_MASTS', '1' if SCALE == 1.5 else '0') == '1'
NAME = ('vapur' + ('-mid' if SCALE == 1.5 else '' if SCALE == 2.0 else f'-{SCALE:g}x') + ('-green' if GREEN else '')
        + ('-nomasts' if not MASTS_ON else '-onepiece' if SCALE == 1.5 and not LOOSE_MASTS else '') + ('' if RING else '-noring'))
PALETTE = [('white', 'F2F0EA'), ('red', 'C8102E'), ('black', '1C1C1E'), ('yellow', 'F2B705')] + ([('green', '1F4D3A')] if GREEN else [])
DECK = 'green' if GREEN else 'black'
m = orn.Model(NAME, PALETTE)
m.set_priority(['white', 'yellow', 'green', 'black', 'red'] if GREEN else ['white', 'yellow', 'black', 'red'])

INLAY = 0.6       # colour inlay depth
L, B = 72.0, 22.0  # length (at the rail), beam
HT = 16.0          # hull convex-hull top (cut down by the sheer)
BULW = 1.0         # bulwark height above the open decks

# ---------------------------------------------------------------- hull

def slice_pts(z, inset=0.0, n=37.67):
    """Planform polygon of the hull at height z: rounded cruiser stern, raked fine bow."""
    f = min(1.0, z / 2.5)
    Bz = B * (0.90 + 0.10 * f) + 0.25 * max(0, z - 2.5) / HT * 2   # bilge round-up, slight flare
    xs = 1.6 * (1 - z / HT) + inset                                 # stern overhangs a touch going up
    xb = (L - 4.5) + 4.5 * min(1.0, z / HT) - inset * 1.8           # raked stem
    hb = Bz / 2 - inset
    rs = hb * 0.85
    xb0 = xb - 0.36 * (xb - xs)
    xsx = np.linspace(xs, xb, int(n * 3))
    out = []
    for x in xsx:
        if x < xs + rs:
            u = (xs + rs - x) / rs; b = hb * math.sqrt(max(0.0, 1 - u * u))
        elif x > xb0:
            t = (x - xb0) / (xb - xb0); b = hb * (1 - t ** 2.1)
        else:
            b = hb
        out.append((x, b))
    return [(x, y, z) for x, y in out] + [(x, -y, z) for x, y in out]

def ring_pts(z, inset):
    """Closed planform outline at z: starboard stern->bow, then port bow->stern without the shared tips."""
    p = slice_pts(z, inset); h = len(p) // 2
    return p[:h] + p[h:][::-1][1:-1]

def hull_solid(inset=0.0):
    """Loft of planform rings (evenly sized quads: a convex hull of three slices gives long slivers that lose
    watertightness around the window inlays once written as float32 STL)."""
    import trimesh
    zs = [0.0, 0.57, 1.13, 1.71, 2.5] + list(np.linspace(3.37, HT, 9))   # off the inlay edges (5.5, 7.3, 8.4, 9.3 ...)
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

def sheer(x):
    return 10.0 + 3.6 * max(0.0, (x - 48) / (L - 48)) ** 2 + 1.0 * max(0.0, (14 - x) / 14) ** 2

def above(fn, dz=0.0, x0=-10, x1=L + 10, n=120):
    xs = np.linspace(x0, x1, n)
    poly = [(x, fn(x) + dz) for x in xs] + [(x1, 200), (x0, 200)]
    return xz_prism(poly, -100, 100)

def between(fn, dz0, dz1):
    return above(fn, dz0) - above(fn, dz1)

# Colour inlays: paint(key, base, cutter) adds base ^ cutter, and lower-priority colours are cut by the whole
# cutter, which runs out past the surface. Subtracting a piece whose faces lie exactly on the hull surface leaves
# zero-thickness pinches that weld into non-manifold edges in the STL.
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

def outside(inner, region):
    """Cutter for an inlay `INLAY` deep: region minus the inset solid (runs outward past the surface)."""
    return region - inner

H_out = hull_solid()
H_in = hull_solid(INLAY)
hull = H_out - above(sheer, BULW)
well = hull_solid(1.0) ^ above(sheer, 0.0)
hull = hull - well
BIG = box(-50, L + 50, -50, 50, -50, 200)

m.add('white', hull)
paint('red', hull, box(-50, L + 50, -50, 50, -50, 2.2))                    # boot top (whole solid, not a skin)
paint('yellow', hull, outside(H_in, box(-50, L + 50, -50, 50, 8.4, 9.3)))  # gold rubbing strake
if GREEN:   # the real ferries' green boot-top band over the red bottom (reference renders, ref/vapur)
    paint('green', hull, outside(H_in, box(-50, L + 50, -50, 50, 2.2, 3.4)))

# hull windows (lower saloon) and a few portholes forward
hw = [cs_of([(x, 5.5), (x + 1.6, 5.5), (x + 1.6, 7.3), (x, 7.3)]) for x in np.arange(14.5, 54.5, 3.4)]
pw = [CrossSection.circle(0.7, 16).translate([x, 6.4]) for x in (57.5, 60.5)]
paint('black', hull, outside(H_in, xz_prism(CrossSection.batch_boolean(hw + pw, orn.OpType.Add), -50, 50)))

# ---------------------------------------------------------------- emblem (crossed anchors, crescent and star)

def rect(x0, y0, x1, y1): return cs_of([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

def anchor_cs():
    """Upright anchor, roughly 1 unit tall, centred on the origin."""
    parts = [rect(-0.06, -0.42, 0.06, 0.36),                           # shank
             rect(-0.24, 0.20, 0.24, 0.30),                            # stock
             CrossSection.circle(0.10, 24).translate([0, 0.44]) - CrossSection.circle(0.045, 16).translate([0, 0.44])]
    arc = (CrossSection.circle(0.40, 48) - CrossSection.circle(0.29, 48)).translate([0, -0.05])
    parts.append(arc ^ rect(-1, -1, 1, -0.10))
    for s in (1, -1):
        parts.append(cs_of([(s * 0.26, -0.13), (s * 0.48, -0.16), (s * 0.44, 0.04)]))   # flukes
    return CrossSection.batch_boolean(parts, orn.OpType.Add)

def star_cs(r, n=5, k=0.45):
    pts = []
    for i in range(2 * n):
        a = math.pi / 2 + i * math.pi / n
        rr = r if i % 2 == 0 else r * k
        pts.append((rr * math.cos(a), rr * math.sin(a)))
    return cs_of(pts)

EMBLEM_SRC = os.path.join(ROOT, 'ref', 'vapur', 'stack_emblem_render.jpg')   # near-frontal render of the stack emblem

def emblem_cs(height):
    """Şehir Hatları emblem traced from the reference render, made printable as a wall inlay.
    The rope knotted round the anchors is far below a nozzle width at ornament scale, so the anchors are opened
    (rope gone, crossed anchors kept) and small leftovers dropped; crescent and star keep their outline. Everything
    is then widened along the wall (each perimeter colour run must be ~0.4 mm), barely in z (layers are fine)."""
    if not os.path.exists(EMBLEM_SRC):
        return emblem_cs_drawn(height)
    from PIL import Image
    from scipy import ndimage
    from skimage.morphology import disk
    from skimage.measure import find_contours
    im = np.asarray(Image.open(EMBLEM_SRC).convert('RGB')).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mask = (r > 150) & (g < 110) & (b < 110) & (r - g > 80)
    mask = ndimage.binary_opening(mask, np.ones((3, 3)))
    ys, xs = np.nonzero(mask); mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    hp = mask.shape[0]; px = height / hp
    lab, n = ndimage.label(mask)
    cents = ndimage.center_of_mass(mask, lab, range(1, n + 1))
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    top = np.zeros_like(mask)
    for i, (cy, cx) in enumerate(cents):
        if cy < 0.33 * hp and sizes[i] > 200: top |= lab == i + 1          # crescent + star
    anchors = ndimage.binary_opening(mask & ~top, disk(8))
    lab2, n2 = ndimage.label(anchors)
    sz2 = ndimage.sum(anchors, lab2, range(1, n2 + 1))
    anchors = np.isin(lab2, 1 + np.nonzero(sz2 >= 0.2 * sz2.max())[0])
    kx = int(round(0.09 / px)); kz = int(round(0.03 / px))
    out = ndimage.binary_dilation(anchors | top, np.ones((2 * kz + 1, 2 * kx + 1)))
    out = np.pad(out, 2).astype(float)
    conts = [np.c_[(c[:, 1] - 2) * px, (hp - (c[:, 0] - 2)) * px] for c in find_contours(out, 0.5) if len(c) > 8]
    e = CrossSection(conts, FillRule.EvenOdd).simplify(px * 1.5)
    (x0, y0, x1, y1) = e.bounds()
    return e.translate([-(x0 + x1) / 2, -(y0 + y1) / 2])

def emblem_cs_drawn(height):
    a = anchor_cs()
    cross = a.rotate(28) + a.rotate(-28)
    cres = CrossSection.circle(0.17, 32).translate([-0.05, 0.74]) - CrossSection.circle(0.135, 32).translate([0.01, 0.755])
    star = star_cs(0.085).rotate(-18).translate([0.10, 0.75])
    e = cross + cres + star
    (x0, y0, x1, y1) = e.bounds()
    s = height / (y1 - y0)
    return e.translate([-(x0 + x1) / 2, -(y0 + y1) / 2]).scale([s, s])

# ---------------------------------------------------------------- main-deck saloon + red upper deck

XC0, XC1 = 12.0, 56.0       # saloon aft end, front of its arc
CT = 18.0                   # saloon roof
ST = CT + 1.6               # upper deck top
# SOFT (default for the mid size): less boxy upper works, after the real ferries (ref photo). The saloon's aft end is
# rounded like its front and its walls lean in (tumblehome, ~4.5 deg); the red upper deck has a 45-degree chamfered
# edge; the wheelhouse has a rounded front and a chamfered roof; the aft deckhouse is rounded and the vents are round
# mushroom cowls. Everything leans inward or is chamfered at 45 degrees, so nothing new overhangs.
SOFT = os.environ.get('ORN_SOFT', '1' if SCALE == 1.5 else '0') == '1'
TUMBLE = 0.8 if SOFT else 0.0
def loft(fp_lo, z0, fp_hi, z1):
    """Hull of two convex footprints at z0 and z1 (a tapered prism)."""
    return Manifold.batch_hull([fp_lo.extrude(0.01).translate([0, 0, z0]), fp_hi.extrude(0.01).translate([0, 0, z1 - 0.01])])
def rnd(fp, r): return fp.offset(-r, orn.JoinType.Round).offset(r, orn.JoinType.Round)
top_fp = cs_of([(x, y) for x, y, _ in ring_pts(10.5, 0.25)])   # closed ring (slice_pts lists the two sides separately)
front_arc = CrossSection.circle(40.0, 96).translate([XC1 - 40.0, 0])
aft_arc = CrossSection.circle(40.0, 96).translate([XC0 + 40.0, 0]) if SOFT else rect(XC0, -50, 200, 50)
saloon_fp = top_fp ^ front_arc ^ aft_arc ^ rect(XC0, -50, 200, 50)
deck_fp = saloon_fp.offset(-TUMBLE, orn.JoinType.Round)            # footprint at the saloon roof
saloon = loft(saloon_fp, 8.0, deck_fp, CT)
saloon_in = loft(saloon_fp.offset(-INLAY, orn.JoinType.Round), 7.5, deck_fp.offset(-INLAY, orn.JoinType.Round), CT + 0.5)
m.add('white', saloon)
# SOFT: the rounded aft end wraps the first window round the corner, so the row starts one bay further forward
sw = [rect(x, 12.0, x + 2.3, 15.2) for x in np.arange(13.8 + (3.4 if SOFT else 0), 53.0, 3.4)]
paint('black', saloon, outside(saloon_in, xz_prism(CrossSection.batch_boolean(sw, orn.OpType.Add), -50, 50)))
# upper deck: red like the toy, flush with the saloon walls (no lip, nothing overhangs)
if SOFT:   # 45-degree chamfer round its top edge
    m.add('red', union([deck_fp.extrude(ST - CT - 0.6).translate([0, 0, CT]),
                        loft(deck_fp, ST - 0.61, deck_fp.offset(-0.6, orn.JoinType.Round), ST)]))
else:
    m.add('red', saloon_fp.extrude(ST - CT).translate([0, 0, CT]))

# wheelhouse: white with black windows, yellow roof
WX0, WX1, WY = 44.0, 51.5, 7.0
if SOFT:   # rounded front (arc across the beam), rounded aft corners, walls leaning in 0.4, chamfered roof
    wh_fp = rnd(rect(WX0, -WY, WX1, WY) ^ CrossSection.circle(16.0, 96).translate([WX1 - 16.0, 0]), 2.6)
    wh_top = wh_fp.offset(-0.4, orn.JoinType.Round)
    wh = loft(wh_fp, ST - 0.4, wh_top, ST + 4.6)
    wh_in = loft(wh_fp.offset(-INLAY, orn.JoinType.Round), ST - 1, wh_top.offset(-INLAY, orn.JoinType.Round), ST + 6)
    roof = union([wh_top.extrude(0.5).translate([0, 0, ST + 4.6]),
                  loft(wh_top, ST + 5.09, wh_top.offset(-0.5, orn.JoinType.Round), ST + 5.6)])
else:
    wh = box(WX0, WX1, -WY, WY, ST - 0.4, ST + 4.6)
    wh_in = box(WX0 + INLAY, WX1 - INLAY, -WY + INLAY, WY - INLAY, ST - 1, ST + 6)
    roof = box(WX0, WX1, -WY, WY, ST + 4.6, ST + 5.6)
m.add('white', wh)
front_w = [rect(y, ST + 1.8, y + 2.6, ST + 3.8) for y in (-6.0, -2.9, 0.3, 3.4)]
paint('black', wh, outside(wh_in, yz_prism(CrossSection.batch_boolean(front_w, orn.OpType.Add), WX1 - 3.0, WX1 + 5.0)))
side_w = [rect(x, ST + 1.8, x + 2.2, ST + 3.8) for x in (45.2, 48.2)]
paint('black', wh, outside(wh_in, xz_prism(CrossSection.batch_boolean(side_w, orn.OpType.Add), -50, 50)))
m.add('yellow', roof)

# aft deckhouse (yellow, as on the toy)
if SOFT:
    dh_fp = rnd(rect(15.0, -4.0, 22.0, 4.0), 1.5)
    m.add('yellow', union([dh_fp.extrude(3.1).translate([0, 0, ST - 0.4]),
                           loft(dh_fp, ST + 2.69, dh_fp.offset(-0.5, orn.JoinType.Round), ST + 3.2)]))
else:
    m.add('yellow', box(15.0, 22.0, -4.0, 4.0, ST - 0.4, ST + 3.2))

# foremast on the fore deck (yellow, like the real ferries' masts), tapered
MX = 61.5
mz0 = sheer(MX) - 1.0
def mast_with_truck(x, z0, z1):
    """Tapered mast with a small cone-and-cap truck on top: a knotted thread stay sits under it and can't slide off
    (the cone flares at 45 degrees, so it prints without support)."""
    return union([Manifold.cylinder(z1 - z0, 1.15, 0.8, 24).translate([x, 0, z0]),
                  Manifold.cylinder(0.6, 0.8, 1.4, 24).translate([x, 0, z1 - 0.2]),
                  Manifold.cylinder(0.5, 1.4, 1.4, 24).translate([x, 0, z1 + 0.4])])
# aft mast on the aft deckhouse, as on the toy
AMX = 18.5
MASTS = [(MX, mz0, 37.0, sheer(MX)), (AMX, ST + 2.8, 35.0, ST + 3.2)]   # x, foot, top, surface it stands on
for x, z0, z1, _ in (MASTS if MASTS_ON else []):
    m.add('yellow', mast_with_truck(x, z0, z1))
# thread stays (real thread, not printed): bow -> foremast truck, stern -> aft-mast truck. 1 mm holes across the
# hull just below the deck at the stem and the stern to tie them off (a mast-to-mast stay would run into the stack)
HOLES = union([Manifold.cylinder(40, 0.5, 0.5, 20).rotate([90, 0, 0]).translate([x, 20, sheer(x) - 1.3])
               for x in (L - 4.5, 3.2)])
_resolve_painted = m.resolve
if MASTS_ON: m.resolve = lambda: {k: v - HOLES for k, v in _resolve_painted().items()}

# SOFT: the open aft deck gets a white bench round the stern inside the bulwark and a capstan on the centreline
# (white is printing on these layers anyway, so no extra tool changes)
AFT_FURN = Manifold()
if SOFT:
    well_fp = cs_of([(x, y) for x, y, _ in ring_pts(10.5, 1.0)]) ^ rect(-50, -50, XC0 - 0.8, 50)
    bench = (well_fp - well_fp.offset(-1.6, orn.JoinType.Round)).extrude(6.0).translate([0, 0, 9.0]) - above(sheer, 0.9)
    capstan = union([Manifold.cylinder(2.0, 1.0, 1.0, 32).translate([5.0, 0, 9.5]),
                     Manifold.cylinder(0.4, 1.0, 1.35, 32).translate([5.0, 0, sheer(5.0) + 0.6]),
                     Manifold.cylinder(0.5, 1.35, 1.35, 32).translate([5.0, 0, sheer(5.0) + 0.99])])
    AFT_FURN = union([bench, capstan])
    m.add('white', AFT_FURN)

# deck planking in the open wells; the cutter rises a little into the empty well but stays off the saloon and mast
deck_cut = (hull_solid(1.0) ^ between(sheer, -INLAY, 0.5)) - saloon_fp.extrude(40) - AFT_FURN
if MASTS_ON: deck_cut = deck_cut - Manifold.cylinder(40, 1.2, 1.2, 24).translate([MX, 0, 0])
paint(DECK, hull, deck_cut)

# ---------------------------------------------------------------- stack on the centre of mass

body = union([s for v in m.parts.values() for s in v])
com = orn.to_trimesh(body).center_mass
SX = float(round(com[0] * 2) / 2)
print(f'{NAME}: body COM x={com[0]:.2f} -> stack at x={SX}')
# The Şehir Hatları stack silhouette (company logo, real ferries): an oval that tapers towards the top and rakes aft,
# yellow foot band, white field with the emblem, yellow band and a thin black cap.
SA0, SB0, SA1, SB1 = 8.0, 6.0, 5.4, 4.6      # half-axes (x, y) at the foot and at the top
RAKE = SA0 - SA1                             # top centre this far aft: the after edge is vertical, the front rakes ~18 deg
SZ0, SF1, SW1, SY1, SZ1 = ST - 0.4, ST + 3.4, ST + 13.6, ST + 15.4, ST + 16.8   # yellow foot / white / yellow / black tops
def stack_loft(da=0.0, z0=SZ0, z1=SZ1):
    lo = CrossSection.circle(1.0, 72).scale([SA0 + da, SB0 + da]).translate([SX + RAKE / 2, 0])
    hi = CrossSection.circle(1.0, 72).scale([SA1 + da, SB1 + da]).translate([SX - RAKE / 2, 0])
    return Manifold.batch_hull([lo.extrude(0.01).translate([0, 0, z0]), hi.extrude(0.01).translate([0, 0, z1 - 0.01])])
stack = stack_loft()
stack_in = stack_loft(-INLAY, SZ0 - 1, SZ1 + 1)
m.add('white', stack)
band = lambda za, zb: stack_loft(1.5, SZ0 - 1, SZ1 + 2) ^ box(-100, 200, -50, 50, za, zb)
paint('yellow', stack, band(SZ0 - 1, SF1))
paint('yellow', stack, band(SW1, SY1))
paint('black', stack, band(SY1, SZ1 + 2))
EZ = (SF1 + SW1) / 2
emb = emblem_cs(9.0).translate([SX + RAKE / 2 - RAKE * (EZ - SZ0) / (SZ1 - SZ0), EZ])
paint('red', stack, outside(stack_in, xz_prism(emb, -50, 50)))
# vent cowls behind the stack
for y in (-6.6, 6.6):
    if SOFT:   # mushroom cowl: round trunk, 45-degree flare, flat cap
        vx = SX - 9.3
        m.add('yellow', union([Manifold.cylinder(3.0, 1.0, 1.0, 32).translate([vx, y, ST - 0.4]),
                               Manifold.cylinder(0.5, 1.0, 1.5, 32).translate([vx, y, ST + 2.59]),
                               Manifold.cylinder(0.5, 1.5, 1.5, 32).translate([vx, y, ST + 3.08])]))
    else:
        m.add('yellow', box(SX - 10.6, SX - 8.0, y - 1.3, y + 1.3, ST - 0.4, ST + 3.6))   # aft of the stack's wide foot

# anchor on each bow, like the toy
bow_anchor = anchor_cs().scale([3.4, 3.4]).translate([65.0, 6.0])   # clear of the green band and the gold strake
paint('red', hull, outside(H_in, xz_prism(bow_anchor, -50, 50)))

# ---------------------------------------------------------------- loose masts

PEG = 4.0 / SCALE          # 4 mm socket
CLR = 0.2 / SCALE          # 0.2 mm radial clearance
FLAT = 0.6                 # lying masts are cut flat this far below their axis (thinnest radius 0.8: <= ~4 deg overhang)
if LOOSE_MASTS:
    def _loose(solids):
        installed = union([mast_with_truck(x, z0, z1) for x, z0, z1, _ in MASTS])
        sockets = union([Manifold.cylinder(PEG + 0.05 + 2.0, 1.15 + CLR, 1.15 + CLR, 32).translate([x, 0, top - PEG - 0.05])
                         for x, _, _, top in MASTS])
        out = {k: v - installed - sockets for k, v in solids.items()}
        lying = []
        for i, (x, z0, z1, top) in enumerate(MASTS):
            mast = union([mast_with_truck(0, top, z1), Manifold.cylinder(top - (top - PEG) + 0.01, 1.15, 1.15, 32).translate([0, 0, top - PEG])])
            mast = mast.translate([0, 0, -(top - PEG)]).rotate([0, 90, 0])            # foot at x=0, lying along +x
            mast = mast ^ box(-100, 100, -10, 10, -FLAT, 10)
            lying.append(mast.translate([6.0, -(B / 2 + 3.5 + 4.0 * i), FLAT]))       # beside the hull, flat on the bed
        out['yellow'] = union([out['yellow']] + lying)
        return out
    m.post_ring = _loose

# ---------------------------------------------------------------- print settings in the 3mf (mid size)
# 0.2 mm layers everywhere except the stack emblem, which gets 0.12 mm (a height-range modifier): at 1.5x the emblem
# is 3/4 the size of the 2x one that printed fine at 0.2, and 0.12 gives it more layers than that print had.
# Sparse lightning infill at 10 % and 2 walls: the ornament is a solid body, so most of its plastic is infill.
if SCALE == 1.5:
    m.print_settings = {'layer_height': '0.2', 'wall_loops': '2', 'sparse_infill_density': '10%',
                        'sparse_infill_pattern': 'lightning'}
    m.layer_ranges = [(round((EZ - 4.8) * SCALE, 1), round((EZ + 4.8) * SCALE, 1), {'layer_height': '0.12'})]

out = os.path.join(ROOT, 'out', NAME)
# printed at 2x the modelled size; a small half-circle arch on the stack cap for a wire hook
# (8 mm OD, 2 mm tube: a 4 x 2 mm opening, both feet sunk into the cap so there is no brittle post)
parts, summary = orn.finish(m, SCALE, out, ring=RING, ring_key='black', ring_od_mm=8.0, ring_tube_mm=2.0, ring_arch=True)
import json
print(json.dumps({k: summary[k] for k in ('size_mm', 'extruders', 'dropped_slivers', 'overlaps_mm3')}, indent=1))
print(json.dumps(summary['parts'], indent=1)[:1500])
