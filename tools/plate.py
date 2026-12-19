"""Several ornaments on one Snapmaker U1 plate, all from the same four spools.

    python3 tools/plate.py                 # -> out/plates/<plate>.3mf for every plate in PLATES

Reads the per-colour STLs a builder wrote to out/<name>/ (so build those first), lays the ornaments out on the
270 x 270 mm bed clear of the prime tower (back-left corner), and writes one 3mf through orn.write_plate: the
complete U1 project with the shared spool colours, 0.2 mm layers, 2 walls, 5% lightning infill.

Shared set (user 2026-12-19, from the spool inventory): brick (brown), Sunburst yellow, black, white, plus the grey
roof mix (white + black) and a tan mix (yellow + white) for the buff that has no spool; tan matters (user), and grey +
yellow, the closest tan, would need a fifth head. Da Costakade needs green in slot 2 and the Vapur ferry red, so
neither fits; Da Costakade uses the same slots 1, 3, 4, so switching to it is one spool.

Layer heights: with a prime tower Snapmaker Orca slices every object on the plate at the same Z ("The prime tower is
only supported if all objects have the same variable layer height", Print.cpp), so each object gets the union of all
the objects' 0.1 mm height ranges (read from their own 3mfs).
"""
import os, sys, glob, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, trimesh
import orn

PALETTE = [('brick', '8C4A3A'), ('yellow', 'F2B705'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676'),
           ('tanmix', 'F0CD95')]
MIXES = {'roofmix': ('white', 'dark', 60), 'tanmix': ('yellow', 'white', 60)}
SETTINGS = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                top_shell_layers='4', bottom_shell_layers='3')
PLATES = {'brick-yellow-black-white': ['borssenburgplein-127', 'warehouse-9n9th', 'albert-luthulistraat-28b']}
BED, MARGIN, GAP = 270.0, 12.0, 14.0
TOWER = (0, 190, 75, 270)          # x0, y0, x1, y1 kept free for the prime tower (wipe_tower_x/y 15, 220)


def load(name):
    parts = {}
    for f in glob.glob(os.path.join(ROOT, 'out', name, f'{name}__*__*.stl')):
        key = os.path.basename(f).split('__')[1]
        assert key in dict(PALETTE), f'{f}: colour {key} is not in the shared set {[k for k, _ in PALETTE]}'
        parts[key] = trimesh.load(f)
    assert parts, f'no STLs in out/{name}: run its builder first'
    return parts


def layer_ranges(name):
    import re
    z = zipfile.ZipFile(os.path.join(ROOT, 'out', name, f'{name}-4colour.3mf'))
    if 'Metadata/layer_config_ranges.xml' not in z.namelist(): return []
    x = z.read('Metadata/layer_config_ranges.xml').decode()
    return [(float(a), float(b)) for a, b in re.findall(r'min_z="([\d.]+)" max_z="([\d.]+)"', x)]


def merge(ranges):
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], b))
        else: out.append((a, b))
    return out


def layout(sizes):
    """Shelf-pack (w, d) footprints from the front-left corner, rows going back; returns centres."""
    out, x, y, row_d = [], MARGIN, MARGIN, 0.0
    for w, d in sizes:
        if x + w > BED - MARGIN:
            x, y, row_d = MARGIN, y + row_d + GAP, 0.0
        if x < TOWER[2] and y + d > TOWER[1]:      # would sit on the prime tower: start right of it
            x = max(x, TOWER[2] + GAP)
        assert x + w <= BED - MARGIN and y + d <= BED - MARGIN, 'plate is full'
        out.append((x + w / 2, y + d / 2)); x += w + GAP; row_d = max(row_d, d)
    return out


def build(plate, names):
    objs = [dict(name=n, parts=load(n)) for n in names]
    sizes = []
    for o in objs:
        v = np.vstack([p.vertices for p in o['parts'].values()])
        sizes.append(tuple(v.max(0)[:2] - v.min(0)[:2]))
    fine = merge([r for n in names for r in layer_ranges(n)])
    for o, xy in zip(objs, layout(sizes)):
        o['xy'] = xy; o['layer_ranges'] = [(a, b, {'layer_height': '0.1'}) for a, b in fine]
    d = os.path.join(ROOT, 'out', 'plates'); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{plate}.3mf')
    used = orn.write_plate(path, objs, PALETTE, fixed_slots=True, mixes=MIXES, settings=SETTINGS)
    lines = [f'{plate}: {", ".join(names)}', '', 'Snapmaker Orca filament slots:']
    keys = [k for k, _ in PALETTE]
    for i, (k, h) in enumerate(PALETTE, 1):
        mx = MIXES.get(k)
        lines.append(f'  {i}  {k:8s} #{h}' + (f'   MIXED: filament {keys.index(mx[0]) + 1} ({mx[0]}) + filament {keys.index(mx[1]) + 1} ({mx[1]}), {mx[2]}% {mx[1]}' if mx else ''))
    lines += ['', 'Open the 3mf in Snapmaker Orca: complete U1 project with the spool colours and both mixes, 2 walls,',
              '5% lightning infill, 0.2 mm layers except 0.1 mm (on every object, the prime tower needs shared layers) over',
              '  ' + ', '.join(f'{a:g}-{b:g} mm' for a, b in fine),
              'Load brown/brick, Sunburst yellow, black, white into toolheads 1-4.',
              '', 'Placement (bed centre of each footprint, mm):']
    lines += [f'  {o["name"]:26s} {o["xy"][0]:6.1f} {o["xy"][1]:6.1f}   {w:.0f} x {dd:.0f}' for o, (w, dd) in zip(objs, sizes)]
    open(os.path.join(d, f'{plate}.txt'), 'w').write('\n'.join(lines) + '\n')
    print(path, used, [(o['name'], [round(c, 1) for c in o['xy']]) for o in objs])


if __name__ == '__main__':
    for plate, names in PLATES.items(): build(plate, names)
