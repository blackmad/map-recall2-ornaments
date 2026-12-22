"""Several ornaments on one Snapmaker U1 plate, all from the same four spools.

    python3 tools/plate.py [plate ...]     # -> out/plates/<plate>.3mf for every (or each named) plate in PLATES

Reads the per-colour STLs a builder wrote to out/<name>/ (so build those first), lays the ornaments out on the
270 x 270 mm bed clear of the prime tower (back-left corner), and writes one 3mf through orn.write_plate: the
complete U1 project with the shared spool colours, 0.2 mm layers, 2 walls, 5% lightning infill.

Shared set (user 2026-12-19, from the spool inventory): brick (brown), Sunburst yellow, black, white, plus the grey
roof mix (white + black) and a tan mix (yellow + black + white 35/35/30 layer cycle, CIEDE2000 2.4 from the buff
C2AE84) for the buff that has no spool; tan matters (user). Da Costakade needs green in slot 2 and the Vapur ferry red, so
neither fits; Da Costakade uses the same slots 1, 3, 4, so switching to it is one spool.

Layer heights: with a prime tower Snapmaker Orca slices every object on the plate at the same Z ("The prime tower is
only supported if all objects have the same variable layer height", Print.cpp), so each object gets the union of all
the objects' 0.1 mm height ranges (read from their own 3mfs) as one plain layer height: even identical height-range
modifiers failed that check in Orca (user 2026-12-19).
"""
import os, sys, glob, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, trimesh
import orn

PALETTE = [('brick', '8C4A3A'), ('yellow', 'F2B705'), ('dark', '23292F'), ('white', 'EEEAE0'), ('roofmix', '747676'),
           ('tanmix', 'C7AD85'), ('plinthmix', '573934')]
MIXES = {'roofmix': ('white', 'dark', 60), 'tanmix': (('yellow', 'dark', 'white'), (35, 35, 30)),
         'plinthmix': ('brick', 'dark', 50)}
SETTINGS = dict(layer_height='0.2', wall_loops='2', sparse_infill_density='5%', sparse_infill_pattern='lightning',
                top_shell_layers='4', bottom_shell_layers='3')
PLATES = {'brick-yellow-black-white': ['borssenburgplein-127', 'warehouse-9n9th', 'albert-luthulistraat-28b'],
          # just the two tan houses (user 2026-12-21); David bought a real tan spool, so it takes slot 2 (yellow is
          # only in the tan mix for these two) and the ornaments' tanmix parts print from it
          'tan-two-house': dict(names=['borssenburgplein-127', 'albert-luthulistraat-28b'],
                                palette=[('brick', '8C4A3A'), ('tan', 'C2AE84'), ('dark', '23292F'), ('white', 'EEEAE0'),
                                         ('roofmix', '747676')],
                                mixes={'roofmix': ('white', 'dark', 60)},
                                rename={'tanmix': 'tan', 'plinthmix': 'brick'}),       # plinth in brick (user)
          # the same two (grey roofs, brick plinth) as two separate prints, each 0.2 mm with 0.1 mm only over its grey
          # roof bands (user 2026-12-21: "we can just print two plates")
          'tan-two-house-separate': dict(names=['borssenburgplein-127', 'albert-luthulistraat-28b'], single=True,
                                         palette=[('brick', '8C4A3A'), ('tan', 'C2AE84'), ('dark', '23292F'),
                                                  ('white', 'EEEAE0'), ('roofmix', '747676')],
                                         mixes={'roofmix': ('white', 'dark', 60)},
                                         rename={'tanmix': 'tan', 'plinthmix': 'brick'}),
          # Borssenburg at 85% (long side 83 mm, user 2026-12-22): built by ORN_SCALE=2.55 builders/borssenburg.py, so
          # the 0.1 mm roof bands are taken at the smaller size (scaling in Orca would leave them at the old heights)
          'tan-borssenburg-85': dict(names=['borssenburgplein-127-85'], single=True,
                                     palette=[('brick', '8C4A3A'), ('tan', 'C2AE84'), ('dark', '23292F'),
                                              ('white', 'EEEAE0'), ('roofmix', '747676')],
                                     mixes={'roofmix': ('white', 'dark', 60)},
                                     rename={'tanmix': 'tan', 'plinthmix': 'brick'}),
          # the same two with no mixes at all, so the plate can go to 0.2 mm layers (user 2026-12-21: 22 h was too
          # long): grey roofs print black, the dark brown plinth prints brick
          'tan-two-house-fast': dict(names=['borssenburgplein-127', 'albert-luthulistraat-28b'],
                                     palette=[('brick', '8C4A3A'), ('tan', 'C2AE84'), ('dark', '23292F'),
                                              ('white', 'EEEAE0')],
                                     mixes={}, rename={'tanmix': 'tan', 'roofmix': 'dark', 'plinthmix': 'brick'})}
BED, MARGIN, GAP = 270.0, 12.0, 14.0
TOWER = (0, 190, 75, 270)          # x0, y0, x1, y1 kept free for the prime tower (wipe_tower_x/y 15, 220)


def load(name, palette=PALETTE, rename={}):
    """Per-colour meshes from the ornament's own 3mf: indexed as Manifold wrote them. (An STL carries no indices, and
    re-merging its vertices by position fuses solids that only touch at an edge into non-manifold edges.)"""
    import re
    x = zipfile.ZipFile(os.path.join(ROOT, 'out', name, f'{name}-4colour.3mf')).read('3D/3dmodel.model').decode()
    parts = {}
    for key, vs, ts in re.findall(r'<object id="\d+" name="([^"]+)" type="model"><mesh><vertices>(.*?)</vertices>'
                                  r'<triangles>(.*?)</triangles>', x, re.S):
        key = rename.get(key, key)
        assert key in dict(palette), f'{name}: colour {key} is not in the plate set {[k for k, _ in palette]}'
        v = np.array(re.findall(r'x="([-\d.e]+)" y="([-\d.e]+)" z="([-\d.e]+)"', vs), float)
        f = np.array(re.findall(r'v1="(\d+)" v2="(\d+)" v3="(\d+)"', ts), int)
        m = trimesh.Trimesh(v, f, process=False)
        if key in parts:        # a rename folded two colours into one spool: one solid, no internal faces
            m = orn.to_trimesh(orn.union([orn.to_manifold(parts[key]), orn.to_manifold(m)]))
        parts[key] = m
    assert parts, f'no meshes in out/{name}: run its builder first'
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


def mix_ranges(parts, mixes, pad=0.3, gap=2.0):
    """z bands (mm, from the object's base) where any mixed colour shows: each connected piece of a mix part, grown by
    `pad`, bands closer than `gap` joined; 0.1 mm layers go only there."""
    z0 = min(p.vertices[:, 2].min() for p in parts.values())
    bands = [(c.bounds[0, 2] - z0 - pad, c.bounds[1, 2] - z0 + pad)
             for k, p in parts.items() if k in mixes for c in p.split(only_watertight=False)]
    out = []
    for a, b in sorted(bands):
        if out and a <= out[-1][1] + gap: out[-1] = (out[-1][0], max(out[-1][1], b))
        else: out.append((max(a, 0.0), b))
    return [(round(a, 2), round(b, 2)) for a, b in out]


def build_single(plate, names, palette=PALETTE, mixes=MIXES, rename={}):
    """One 3mf per ornament (its own print, so the prime tower allows height ranges): 0.2 mm layers with 0.1 mm only
    over the bands where a mix shows (user 2026-12-21: two prints beat one 22 h plate)."""
    d = os.path.join(ROOT, 'out', 'plates', plate); os.makedirs(d, exist_ok=True)
    lines = [f'{plate}: {", ".join(names)}, one print each', '', 'Snapmaker Orca filament slots:']
    for i, (k, h) in enumerate(palette, 1): lines.append(f'  {i}  {k:8s} #{h}' + orn.mix_desc(palette, mixes, k))
    spools = ', '.join(dict(brick='brown/brick', yellow='Sunburst yellow', dark='black').get(k, k) for k, _ in palette[:4])
    lines += ['', 'Open each 3mf in Snapmaker Orca: complete U1 project with the spool colours and the mixes, 2 walls,',
              '5% lightning infill, 0.2 mm layers with height-range modifiers to 0.1 mm where the mixes show:']
    for n in names:
        parts = load(n, palette, rename)
        rng = mix_ranges(parts, mixes)
        path = os.path.join(d, f'{n}.3mf')
        orn.write_3mf(path, n, parts, palette, fixed_slots=True, mixes=mixes, settings=SETTINGS,
                      layer_ranges=[(a, b, {'layer_height': '0.1'}) for a, b in rng])
        top = max(p.vertices[:, 2].max() for p in parts.values()) - min(p.vertices[:, 2].min() for p in parts.values())
        fine = sum(min(b, top) - a for a, b in rng)
        lines.append(f'  {n:26s} {top:5.1f} mm tall, 0.1 mm over ' + ', '.join(f'{a:.1f}-{b:.1f}' for a, b in rng)
                     + f' mm (~{fine / 0.1 + (top - fine) / 0.2:.0f} layers)')
        print(path, rng)
    lines += [f'Load {spools} into toolheads 1-4.']
    open(os.path.join(d, 'README.txt'), 'w').write('\n'.join(lines) + '\n')


def build(plate, names, palette=PALETTE, mixes=MIXES, rename={}, single=False):
    if single: return build_single(plate, names, palette, mixes, rename)
    objs = [dict(name=n, parts=load(n, palette, rename)) for n in names]
    sizes = []
    for o in objs:
        v = np.vstack([p.vertices for p in o['parts'].values()])
        sizes.append(tuple(v.max(0)[:2] - v.min(0)[:2]))
    # the ornaments' own 0.1 mm ranges are all there for their mixes: with no mix on the plate, 0.2 mm throughout
    fine = merge([r for n in names for r in layer_ranges(n)]) if any(k in mixes for o in objs for k in o['parts']) else []
    for o, xy in zip(objs, layout(sizes)): o['xy'] = xy
    # height-range modifiers, even identical ones, still tripped Orca's prime-tower check ("only supported if all
    # objects have the same variable layer height", user 2026-12-19): one plain layer height for the whole plate
    settings = dict(SETTINGS, layer_height='0.1' if fine else SETTINGS['layer_height'])
    d = os.path.join(ROOT, 'out', 'plates'); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{plate}.3mf')
    used = orn.write_plate(path, objs, palette, fixed_slots=True, mixes=mixes, settings=settings)
    lines = [f'{plate}: {", ".join(names)}', '', 'Snapmaker Orca filament slots:']
    for i, (k, h) in enumerate(palette, 1):
            lines.append(f'  {i}  {k:8s} #{h}' + orn.mix_desc(palette, mixes, k))
    spools = ', '.join(dict(brick='brown/brick', yellow='Sunburst yellow', dark='black').get(k, k) for k, _ in palette[:4])
    lines += ['', 'Open the 3mf in Snapmaker Orca: complete U1 project with the spool colours' + (' and the mixes' if mixes else '') + ', 2 walls,',
              f'5% lightning infill, {settings["layer_height"]} mm layers on every object' + (' (the prime tower needs one layer stack;'
              if fine else ' (no mixes, so nothing needs 0.1 mm).')] + (['the mixes need 0.1 mm).'] if fine else []) + [
              f'Load {spools} into toolheads 1-4.',
              '', 'Placement (bed centre of each footprint, mm):']
    lines += [f'  {o["name"]:26s} {o["xy"][0]:6.1f} {o["xy"][1]:6.1f}   {w:.0f} x {dd:.0f}' for o, (w, dd) in zip(objs, sizes)]
    open(os.path.join(d, f'{plate}.txt'), 'w').write('\n'.join(lines) + '\n')
    print(path, used, [(o['name'], [round(c, 1) for c in o['xy']]) for o in objs])


if __name__ == '__main__':
    for plate, names in PLATES.items():
        if len(sys.argv) > 1 and plate not in sys.argv[1:]: continue
        build(plate, **names) if isinstance(names, dict) else build(plate, names)
