"""Albert Luthulistraat 28B, 1091 NW (pand 0363100012088339, 1930, Transvaalbuurt) -> ornament, modelled from scratch.

Evidence (ref/0363100012088339/):
  * BAG footprint: 12.63 m front x 9.02 m deep (its 0.11 m street step at x 4.76-7.78 is dropped), a 1.0 m deep
    rear bay (x 2.21-10.42). Local frame: x along the street front from the left (south-west) downpipe, y into the block.
  * 3DBAG LoD2.2: front strip 0.95 m deep at the cornice (12.8 m), the rest of the roof flat at 14.66 m, i.e. a top
    storey set back 0.95 m behind the street front (hidden from the pavement behind the cornice and railing; only its
    grey roof edge shows).
  * Amsterdam 2025 panoramas (recording_2025-06-20_08-09-45_04482..04484) projected onto the facade plane
    (front-rect-2025.jpg / front-left-2025.jpg, 80 px/m). Three camera positions line every window up to ~0.1 m, so the
    plane and scale are right. The facade is mirror-symmetric about x = 6.3 except the door; the right half is behind
    a tree and was checked against the left where visible.
Facade, street side: four storeys of brick; floors 1-3 have a pair of wide white-framed casements (centre mullion) at
each end and a small window either side of the stair; the stair column in the middle is a timber-clad (tan)
panel with three staggered stair windows, topped by a wider striped panel on floor 3; grey concrete blocks
(vent covers) stud the wall above the window heads; white concrete cornice; a white bar railing round a roof terrace
on the left half of the cornice ledge. Ground floor: two wide windows each side (wider than the upper ones, out to the party walls), a small one by the stair, door left of the stair axis with white
house-number plates either side.
Not modelled: the two black steel arms under the cornice (unsupported cantilevers), downpipes (on the party walls),
the dark mullion detail of the door. Rear: see the courtyard section.
Palette: the shared set brick, Sunburst yellow, black, white + roofmix (white + black 60%) + tanmix (yellow + black + white 35/35/30, the timber stair column)
for the grey roof, loop and concrete blocks; grey blocks left out (user 2026-12-18). Windows are bare 1 mm recesses
in white frames over dark glass.
"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import trimesh
from shapely.geometry import Polygon as SP, box as sbox
import orn
from glbbuild import Frame

NAME, LETTERS, LIT = orn.variant_name('albert-luthulistraat-28b')
assert not LIT, 'solid version only'
# shared spool set (tools/plate.py, user 2026-12-19): brick, Sunburst yellow, black, white; grey = white + black,
# tan = yellow + black + white 35/35/30 layer cycle (no buff spool; the closest mix, CIEDE2000 2.4 from C2AE84)
PALETTE = [('brick', '8C4A3A'), ('yellow', 'F2B705'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676'), ('tanmix', 'C7AD85')]
MIXES = {'roofmix': ('white', 'dark', 60), 'tanmix': (('yellow', 'dark', 'white'), (35, 35, 30))}
# The street front runs downpipe to downpipe (13.52 m; the outer ground-floor windows cross BAG's 12.63 m party-wall
# lines, so the brick module is wider than the registry outline): BAG x is stretched by KX, facade features measured on
# the photos are placed at photo u + 0.42 (left downpipe = 0).
KX = 13.52 / 12.632
FOOT = [(x * KX, y) for x, y in [(0, 0), (12.632, 0), (12.632, 9.018), (10.422, 9.018), (10.422, 10.015), (2.212, 10.015),
                                 (2.212, 9.012), (0, 9.012)]]   # BAG's 0.11 m street step at x 4.76-7.78 cuts through windows: dropped
W, AXIS = 13.52, 6.3        # AXIS in the measurement frame below (photo u - 0.075); DX shifts it onto the model
DX = 0.495
ZC, ZTOP, SET = 12.95, 14.66, 0.95     # cornice ledge, top-storey roof, top-storey setback
S = float(os.environ.get('ORN_HEIGHT_MM', 65)) / ZTOP   # 80 printed too big for a tree (user 2026-12-22)
MM = 1 / S
TIN, RECESS = 0.8 * MM, 1.0 * MM      # 1 mm deep window recesses read as dark shadow
FW = max(0.09, 0.5 * MM)
RT, KICK, TOPR = 0.55 * MM, 0.4 * MM, 0.4 * MM
print(f'scale 1:{1000 / S:.0f}, 1 mm = {MM:.3f} m')

m = orn.Model(NAME, PALETTE)
m.set_priority(['brick', 'yellow', 'roofmix', 'tanmix', 'dark', 'white']); m.fixed_slots = True; m.mixes = MIXES
# fast settings as Costakade (user 2026-12-17/18): 0.2 mm, 2 walls, 5% lightning; 0.1 mm only where the grey mix shows
m.print_settings = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                        top_shell_layers='4', bottom_shell_layers='3')
front, back = Frame([0, -1, 0]), Frame([0, 1, 0])
cuts, inl, panels, pcuts = [], [], [], []   # panels: flush inlays that windows cut right through (pcuts)

def fs(x):
    """front face s (= -y) at x: the centre bay stands 0.11 m proud"""
    return 0.0

def mir(a, b): return (2 * AXIS - b, 2 * AXIS - a)

def window(fr, s_w, u0, u1, z0, z1, mullion=False, transom=None, sill=True, reach=3):
    poly = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
    # dark glass at the back of the recess, white frame ring over it (user 2026-12-18: windows must read as windows)
    cuts.append(fr.prism(poly, s_w - RECESS, s_w + reach)); pcuts.append(fr.prism(poly, s_w - 3, s_w + 3))
    inl.append(('dark', fr.prism(poly, s_w - RECESS - TIN, s_w - RECESS + 0.02 * MM)))
    ring = SP(poly).difference(SP(poly).buffer(-FW, join_style=2))
    inl.append(('white', fr.prism(orn.cs_shapely(ring), s_w - RECESS - 0.3 * MM, s_w - 0.05 * MM)))
    bars = []
    if mullion: uc = (u0 + u1) / 2; bars.append(sbox(uc - FW / 2, z0, uc + FW / 2, z1))
    if transom: zt = z0 + transom * (z1 - z0); bars.append(sbox(u0, zt - FW / 2, u1, zt + FW / 2))
    for b in bars: inl.append(('white', fr.prism(orn.cs_shapely(b), s_w - RECESS - 0.3 * MM, s_w - 0.4 * MM)))
    if sill: inl.append(('white', fr.box(u0 - 0.04, u1 + 0.04, z0 - 0.1, z0, s_w - TIN, s_w + 0.25 * MM)))

def fwin(x0, x1, z0, z1, **k): window(front, 0.0, x0 + DX, x1 + DX, z0, z1, **k)
def flush(col, x0, x1, z0, z1, proud=0.0):
    panels.append((col, front.box(x0 + DX, x1 + DX, z0, z1, -TIN, proud)))

# ------------------------------------------------------------------ massing
body = orn.to_manifold(trimesh.creation.extrude_polygon(SP(FOOT), ZC))
# the rear roof edge is straight (2021/2024/2025 orthos): from the cornice up the wings are filled out to the bay plane,
# carried on a 45-degree brick corbel over the floor-3 balconies
top = SP(FOOT).intersection(sbox(-1, SET, W + 1, 9.012))   # rear: top storey on the wing plane, terrace over the bay
body = body + orn.to_manifold(trimesh.creation.extrude_polygon(top, ZTOP - ZC)).translate([0, 0, ZC - 0.01])
# grey roof skins: top-storey roof and the cornice ledge
inl.append(('roofmix', orn.to_manifold(trimesh.creation.extrude_polygon(top, 0.9 * MM)).translate([0, 0, ZTOP - 0.9 * MM])))
inl.append(('roofmix', orn.box(0, W, 0.15, SET + 0.01, ZC - 0.9 * MM, ZC)))
# top storey (set back 0.95 m): brick, with a row of low wide white-framed windows and a cream roof-edge cornice, as
# seen from across the street in the 15A listing photo (same 1930 design)
inl.append(('white', front.box(0, W, 14.1, ZTOP - 0.9 * MM, -SET - TIN, -SET + 0.08)))
# behind the terrace railing one white-framed glazed band ~3 m wide (Bing 3D street view); further right small
# low windows, faint in the Bing mesh
window(front, -SET, 1.0, 4.0, ZC + 0.1, 14.05, sill=False)
for xb in (1.75, 2.5, 3.25): inl.append(('white', front.box(xb - FW / 2, xb + FW / 2, ZC + 0.1, 14.05, -SET - RECESS - 0.3 * MM, -SET - 0.4 * MM)))
for xc in (6.9, 9.9, 12.9):
    window(front, -SET, xc - 0.5, xc + 0.5, 13.4, 13.95, sill=False)

# white cornice: straight front 0.33 m proud of the wall, 45-degree underside, top runs back 0.15 m onto the ledge
cor = [(0.15, ZC), (-0.33, ZC), (-0.33, 12.72), (-0.06, 12.45), (0.15, 12.45)]
inl.append(('white', orn.yz_prism(cor, 0, W)))

# roof-terrace railing on the left of the ledge (white, open: kick plate, hand rail, posts; returns to the top storey)
RX0, RX1, RY, RH = 0.05, 6.0, 0.2, 1.0    # photo: left downpipe to u 5.59
rail = [orn.box(RX0, RX1, RY, RY + RT, ZC - 0.02, ZC + KICK), orn.box(RX0, RX1, RY, RY + RT, ZC + RH - TOPR, ZC + RH)]
n_post = int(round((RX1 - RX0) / 0.4)) + 1
for i in range(n_post):
    xp = RX0 + (RX1 - RX0 - RT) * i / (n_post - 1); rail.append(orn.box(xp, xp + RT, RY, RY + RT, ZC - 0.02, ZC + RH))
for xe in (RX0, RX1 - RT):
    rail += [orn.box(xe, xe + RT, RY, SET + 0.02, ZC - 0.02, ZC + KICK), orn.box(xe, xe + RT, RY, SET + 0.02, ZC + RH - TOPR, ZC + RH),
             orn.box(xe, xe + RT, (RY + SET) / 2, (RY + SET) / 2 + RT, ZC - 0.02, ZC + RH)]
for r_ in rail: inl.append(('white', r_))

# ------------------------------------------------------------------ street front (x = photo u - 0.075)
FLOORS = [(3.91, 5.50), (6.96, 8.54), (10.04, 11.59)]          # big casement pairs, floors 1-3
SMALL = [(4.10, 5.35), (7.12, 8.41), (10.31, 11.56)]           # small windows beside the stair
for z0, z1 in FLOORS:
    for xs in [(0.10, 1.425), (1.765, 3.075)]:
        fwin(*xs, z0, z1, mullion=True); fwin(*mir(*xs), z0, z1, mullion=True)
for z0, z1 in SMALL:
    fwin(4.485, 5.335, z0, z1, transom=0.5); fwin(*mir(4.485, 5.335), z0, z1, transom=0.5)
# ground floor
# two wide mullioned windows each side (measured per side: the left outer one is behind a bush in most views,
# seen in recording 04481), then a small window beside the stair
for xs in [(-0.135, 1.31), (1.915, 3.355), (9.135, 10.555), (11.265, 12.655)]: fwin(*xs, 1.0, 2.6, mullion=True)
for xs in [(4.135, 5.015), mir(4.135, 5.015)]: fwin(*xs, 1.50, 2.60, transom=0.5)
# door (left of the stair axis): dark leaf in a white frame
DX0, DX1, DZ0, DZ1 = 5.615 + DX, 6.615 + DX, 0.2, 2.25
s_d = fs(6.0)
cuts.append(front.box(DX0, DX1, DZ0, DZ1, s_d - 1.5 * RECESS, s_d + 3))
dr = SP([(DX0 - FW, DZ0), (DX1 + FW, DZ0), (DX1 + FW, DZ1 + FW), (DX0 - FW, DZ1 + FW)]).buffer(0.06, join_style=2).difference(sbox(DX0, 0, DX1, DZ1))
# frame stands proud so the door reads at ornament scale; the leaf is the (dark red) brick at the back of the recess
# with a narrow dark glass panel, so it is not mistaken for a window (user 2026-12-18: door hard to see)
inl.append(('white', front.prism(orn.cs_shapely(dr), s_d - 1.5 * RECESS - 0.3 * MM, s_d + 0.3 * MM)))
xg = (DX0 + DX1) / 2
inl.append(('dark', front.box(xg - 0.17, xg + 0.17, 0.95, 2.0, s_d - 1.5 * RECESS - TIN, s_d - 1.5 * RECESS + 0.02 * MM)))
inl.append(('white', front.box(DX0 - FW, DX1 + FW, 0.0, DZ0, s_d - TIN, s_d + 0.25 * MM)))     # step
# stair column: pale brick panel with three staggered stair windows, wider striped panel above on floor 3
SX0, SX1 = 5.885, 6.735
flush('tanmix', SX0, SX1, 4.50, 10.37)      # the stair column is timber-clad (2025 panos), not white: tan mix
for b0, b1 in [(11.25, 11.62), (10.81, 11.14), (10.37, 10.70)]: flush('tanmix', 5.365, 7.235, b0, b1)   # timber slats
fwin(SX0, SX1, 9.00, 10.37, transom=0.5, sill=False); fwin(SX0, SX1, 5.94, 7.37, transom=0.5, sill=False)
fwin(SX0, SX1 + 0.04, 3.71, 4.50, sill=True)
# grey concrete blocks above the window heads (vent covers), 0.3 m cubes standing 0.12 m proud
# the small grey vent blocks above the window heads are left out: at 1:183 they read as stray specks (user 2026-12-18)
BLOCKS = []

# ------------------------------------------------------------------ rear (courtyard)
# No street panorama reaches the closed courtyard. The 2021 PDOK ortho (2021_orthoHR, rear-rect-2021-ortho.jpg) leans
# the rear wall into view: the two wings recessed 1 m behind the middle bay carry stacked balconies (long horizontal
# railing bands on at least four levels), the middle bay a grid of four window columns, and the roof edge runs
# straight across the wings (so the top storey fills the wing recesses; balconies on floors 1-3). Positions within the bay and the balcony
# doors are not resolvable there; the 30A listing photos (this building's garden) show a glazed balcony door with a
# side window in each wing, white railings, and white double casements.
YW, YB = 9.012, 10.015
WINGS = [(0.0, 2.212 * KX, 0.0), (10.422 * KX, W, W)]          # (x0, x1, open party-wall end)
FLOORS_R = [3.0, 6.05, 9.1]
for x0, x1, xend in WINGS:
    for f in FLOORS_R:
        inl.append(('white', orn.box(x0, x1, YW - 0.02, YB, f - 0.15, f)))                                  # slab
        D = YB - YW - 0.05                                                                                   # 45-degree brick brackets:
        br = [(YW - 0.02, f - 0.15), (YW + D, f - 0.15), (YW - 0.02, f - 0.15 - D - 0.02)]                   # both ends + middle
        xm = (x0 + x1) / 2
        # one 45-degree brick corbel under the whole slab (was three 1 mm brackets): in David's test print
        # (2026-12-22) the white slabs, touching the wall by only 0.1 mm and bridging between brackets, came away
        # from the wall; now each slab is printed on brick that is part of the wall, across its full width
        body = body + orn.yz_prism(br, x0, x1)
        rl = [orn.box(x0, x1, YB - RT, YB, f, f + KICK), orn.box(x0, x1, YB - RT, YB, f + 1.0 - TOPR, f + 1.0)]
        n_p = max(2, int(round((x1 - x0) / 0.4)) + 1)
        for i in range(n_p):
            xp = x0 + (x1 - x0 - RT) * i / (n_p - 1); rl.append(orn.box(xp, xp + RT, YB - RT, YB, f, f + 1.0))
        xe = xend if xend == 0.0 else xend - RT                                                              # side rail at the party wall
        rl += [orn.box(xe, xe + RT, YW - 0.02, YB, f, f + KICK), orn.box(xe, xe + RT, YW - 0.02, YB, f + 1.0 - TOPR, f + 1.0),
               orn.box(xe, xe + RT, (YW + YB) / 2, (YW + YB) / 2 + RT, f, f + 1.0)]
        for r_ in rl: inl.append(('white', r_))
    xa, xb = (x0 + 0.25, x0 + 1.05) if xend == 0.0 else (x1 - 1.05, x1 - 0.25)                            # balcony door
    xc, xd = (x0 + 1.3, x1 - 0.2) if xend == 0.0 else (x0 + 0.2, x1 - 1.3)                                # window
    for f in [0.2] + FLOORS_R:
        window(back, YW, -xb, -xa, f + 0.02, f + 2.2, sill=False, reach=0.05)
        window(back, YW, -xd, -xc, f + 0.95, f + 2.2, reach=0.05)
# middle bay: four equal two-pane windows per floor, two each side of a drainpipe on the centre line, ground floor to
# floor 3; blank brick on the top storey (Bing 3D courtyard view, 2021 ortho: four columns; 30A garden photo: two-pane
# casements). The narrow/wide/narrow triplet of the 15A listing is not what this building has.
for z0, z1 in [(1.30, 2.62), (3.91, 5.50), (6.96, 8.54), (10.04, 11.59)]:
    for f in (0.28, 0.43, 0.57, 0.72):
        window(back, YB, -(W * f + 0.65), -(W * f - 0.65), z0, z1, mullion=True)

# top storey on the courtyard side (Bing 3D close-up David sent): set back to the wing plane behind a dark railing on the
# middle bay's roof, with French doors and windows; the roof edge above runs straight
BX0, BX1 = 2.212 * KX, 10.422 * KX
inl.append(('roofmix', orn.box(BX0, BX1, YW - 0.02, YB, ZC - 0.9 * MM, ZC)))
# kept low (0.8 m) with posts every 0.5 m so it reads in front of the doors rather than across them (user 2026-12-18)
FH = 0.8
fence = [orn.box(BX0, BX1, YB - RT, YB, ZC - 0.02, ZC + KICK), orn.box(BX0, BX1, YB - RT, YB, ZC + FH - TOPR, ZC + FH)]
n_p = int(round((BX1 - BX0) / 0.5)) + 1
for i in range(n_p):
    xp = BX0 + (BX1 - BX0 - RT) * i / (n_p - 1); fence.append(orn.box(xp, xp + RT, YB - RT, YB, ZC - 0.02, ZC + FH))
for xe in (BX0, BX1 - RT):
    fence += [orn.box(xe, xe + RT, YW - 0.02, YB, ZC - 0.02, ZC + KICK), orn.box(xe, xe + RT, YW - 0.02, YB, ZC + FH - TOPR, ZC + FH)]
for r_ in fence: inl.append(('dark', r_))
for f, hw, z0 in [(0.3, 0.6, 13.0), (0.7, 0.6, 13.0), (0.5, 0.5, 13.5), (0.09, 0.45, 13.5), (0.91, 0.45, 13.5)]:
    window(back, YW, -(W * f + hw), -(W * f - hw), z0, 14.3, mullion=True, sill=z0 > 13.2, reach=0.05)

# ------------------------------------------------------------------ assemble
cut = orn.union(cuts)
m.add('brick', body - cut)
for col, s in inl: m.add(col, s)
pcut = orn.union(pcuts)
for col, s in panels: m.add(col, s - pcut)
# 0.1 mm only where the grey mix shows: the ledge skin, and from the top-storey roof edge up (roof + loop)
m.layer_ranges = [(round((ZC - 0.9 * MM) * S - 0.2, 1), round(ZC * S + 0.2, 1), {'layer_height': '0.1'}),
                  (round(14.1 * S - 0.2, 1), 200, {'layer_height': '0.1'})] + \
                 [(round(z0 * S - 0.2, 1), round(z1 * S + 0.2, 1), {'layer_height': '0.1'}) for z0, z1 in sorted(BLOCKS)]
m.layer_ranges.append((round(4.50 * S - 0.2, 1), round(11.62 * S + 0.2, 1), {'layer_height': '0.1'}))   # the tan stair column
m.layer_ranges.sort()
HXY = ((W / 2), (SET + 9.5) / 2 - 0.36)    # over the centre of mass with the full-width balcony corbels (2026-12-22)
parts, summary = orn.finish(m, S, os.path.join(ROOT, 'out', NAME), ring_key='roofmix', ring_xy=HXY, ring_arch=True,
                            ring_od_mm=12.0, ring_tube_mm=2.2)
print(json.dumps({k: summary[k] for k in ['size_mm', 'scale', 'dropped_slivers']}), json.dumps(summary['parts'].get('_exterior'))[:300])
keys = [k for k, _ in PALETTE]
lines = [f'{NAME}: Snapmaker Orca filament slots', '']
for i, (k, h) in enumerate(PALETTE, 1):
    lines.append(f'  {i}  {k:9s} #{h}' + orn.mix_desc(PALETTE, MIXES, k))
lines += ['', 'Open the 3mf in Snapmaker Orca. It carries the complete Snapmaker U1 (0.4) project: spool colours, the roof',
          'mix, 0.2 mm layers with 0.1 mm height-range modifiers only where the grey shows (cornice ledge; roof edge, roof, loop),',
          '2 walls, 5% lightning infill; also 0.1 mm over the tan stair column. Load brown/brick, Sunburst yellow, black, white into toolheads 1-4.']
open(os.path.join(ROOT, 'out', NAME, 'MIXES.txt'), 'w').write('\n'.join(lines) + '\n')
