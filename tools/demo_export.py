"""Export out/*/ STLs to demo/models/<name>.json (base64 float32 verts + uint32 faces per colour) and meta.json."""
import trimesh, glob, os, json, base64, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'demo'); os.makedirs(f'{D}/models', exist_ok=True)
ONLY = sys.argv[1:]          # optional: export just these out/<name> dirs and merge them into the existing meta.json
meta = json.load(open(f'{D}/meta.json')) if ONLY and os.path.exists(f'{D}/meta.json') else {}
for d in sorted(glob.glob(f'{ROOT}/out/*/')):
    n = os.path.basename(d.rstrip('/')); parts = []
    if ONLY and n not in ONLY: continue
    BOAT_Z = 2.0 if '-model' in n else 1.2
    if n.endswith('-boat') or n.endswith('-wheel'): continue   # shown moored inside its houseboat's model
    for f in sorted(glob.glob(f'{d}/*.stl')) + sorted(glob.glob(f'{d}/base/*.stl')) + sorted(glob.glob(f'{d.rstrip("/")}-boat/*.stl')) + sorted(glob.glob(f'{d.rstrip("/")}-wheel/*.stl')):
        k, h = os.path.basename(f)[:-4].split('__')[1:]
        m = trimesh.load(f)
        if '/base/' in f: k = 'base'; m.apply_translation([0, 0, -12])     # exploded view: the snap bottom below
        if '-boat/' in f: k = 'boat-' + k; m.apply_translation([0, 0, BOAT_Z])  # moored on its pins (water plate thickness)
        if '-wheel/' in f:                                                   # steering wheel on its console axle
            import numpy as np
            k = 'wheel-' + k; m.apply_transform(np.array(json.load(open(os.path.join(os.path.dirname(f), 'pose.json')))['matrix']))
            m.apply_translation([0, 0, BOAT_Z])
        sw = os.path.join(os.path.dirname(f), 'swap.json')
        if k == 'bluegrey' and os.path.exists(sw):   # one slot, spool swapped mid-print: show blue below, grey above
            sj = json.load(open(sw)); z = sj['swap_z_mm']
            pieces = [('blue', sj['below_hex'], m.slice_plane([0, 0, z], [0, 0, -1], cap=True)),
                      ('grey', sj['above_hex'], m.slice_plane([0, 0, z], [0, 0, 1], cap=True))]
        else:
            pieces = [(k, h, m)]
        for k, h, m in pieces:
            parts.append(dict(k=k, hex=h, p=base64.b64encode(m.vertices.astype('<f4').tobytes()).decode(),
                              i=base64.b64encode(m.faces.astype('<u4').tobytes()).decode()))
    if not parts: continue                                   # e.g. the flat-pack kit (plates only)
    json.dump(dict(parts=parts), open(f'{D}/models/{n}.json', 'w'))
    # downloadable GLB (glTF is y-up: rotate the z-up model), one coloured node per part
    import numpy as np
    sc = trimesh.Scene()
    for q in parts:
        v = np.frombuffer(base64.b64decode(q['p']), '<f4').reshape(-1, 3); f = np.frombuffer(base64.b64decode(q['i']), '<u4').reshape(-1, 3)
        pm = trimesh.Trimesh(v @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], 'f4').T, f, process=False)
        rgb = [int(q['hex'][j:j + 2], 16) for j in (0, 2, 4)]
        pm.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(name=q['k'], baseColorFactor=rgb + [255], roughnessFactor=0.8, metallicFactor=0.0))
        sc.add_geometry(pm, node_name=f"{q['k']}__{q['hex']}", geom_name=f"{q['k']}__{q['hex']}")
    sc.export(f'{D}/models/{n}.glb')
    rep = json.load(open(f'{d}/{n}-report.json'))
    scale = 'toy (not to scale)' if rep['scale'] in ('1:1000', '1:667', '1:500') else rep['scale']   # mm-unit toy builders (gonca at 1x, vapur at 1.5x / 2x)
    meta[n] = dict(size=rep['size_mm'], scale=scale, colours=rep['extruders'], overhang=round(rep['parts']['_exterior']['overhang_mm2']))
json.dump(meta, open(f'{D}/meta.json', 'w'), indent=1)
print('exported', len(meta))
# index.html carries its own inline copy of META (the page never fetches meta.json): keep it in step
import re
ip = f'{D}/index.html'; html = open(ip).read()
html, n = re.subn(r'^const META = .*;$', lambda _: 'const META = ' + json.dumps(meta, ensure_ascii=False) + ';', html, count=1, flags=re.M)
assert n == 1, 'inline META line not found in index.html'
open(ip, 'w').write(html)
