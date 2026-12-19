"""Several ornaments on one Snapmaker U1 plate, all from the same four spools.

    python3 tools/plate.py                 # -> out/plates/<plate>.3mf for every plate in PLATES

Reads the per-colour STLs a builder wrote to out/<name>/ (so build those first), lays the ornaments out on the
270 x 270 mm bed clear of the prime tower (back-left corner), and writes one 3mf through orn.write_plate: the
complete U1 project with the shared spool colours, 0.2 mm layers, 2 walls, 5% lightning infill.

Shared set (user 2026-12-19, from the spool inventory): brick (brown), GREY, black, white. A real grey spool replaces
the white+black roof mix (so no mixed filaments and no 0.1 mm bands) and the buff spool that isn't in the inventory.
Da Costakade needs green in slot 2 (its bottle green and green mix) and the Vapur ferry needs red and yellow, so
neither fits this plate; Da Costakade uses the same slots 1, 3, 4, so switching to it is one spool.
"""
import os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, trimesh
import orn

PALETTE = [('brick', '8C4A3A'), ('grey', '8A8C8E'), ('dark', '23292F'), ('white', 'EEEAE0')]
SETTINGS = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                top_shell_layers='4', bottom_shell_layers='3')
PLATES = {'brick-grey-black-white': ['borssenburgplein-127', 'warehouse-9n9th', 'albert-luthulistraat-28b']}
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
    for o, xy in zip(objs, layout(sizes)): o['xy'] = xy
    d = os.path.join(ROOT, 'out', 'plates'); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{plate}.3mf')
    used = orn.write_plate(path, objs, PALETTE, fixed_slots=True, settings=SETTINGS)
    lines = [f'{plate}: {", ".join(names)}', '', 'Snapmaker Orca filament slots:']
    lines += [f'  {i}  {k:5s} #{h}' for i, (k, h) in enumerate(PALETTE, 1)]
    lines += ['', 'Open the 3mf in Snapmaker Orca: complete U1 project, plain spools only (no mixes), 0.2 mm layers,',
              '2 walls, 5% lightning infill. Load brown/brick, grey, black, white into toolheads 1-4.',
              '', 'Placement (bed centre of each footprint, mm):']
    lines += [f'  {o["name"]:26s} {o["xy"][0]:6.1f} {o["xy"][1]:6.1f}   {w:.0f} x {dd:.0f}' for o, (w, dd) in zip(objs, sizes)]
    open(os.path.join(d, f'{plate}.txt'), 'w').write('\n'.join(lines) + '\n')
    print(path, used, [(o['name'], [round(c, 1) for c in o['xy']]) for o in objs])


if __name__ == '__main__':
    for plate, names in PLATES.items(): build(plate, names)
