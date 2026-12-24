# Map Recall ornaments

Four-colour, 3D-printable Christmas ornaments of Amsterdam buildings (from the Map Recall game models plus photos
and open data), each with a hanging ring. Every building comes in a solid version and a **lit** version: a hollow
1.6 mm shell with thin white window panes, open at the bottom, plus a separate **snap-on bottom**
(`out/<name>-lit/base/`) so a small battery LED can sit inside.

| building | builder |
| --- | --- |
| Het Pakhuis, Haparandaweg 902–950 (with / without lettering) | `builders/pakhuis.py` |
| Eerste Helmersstraat 148 | `builders/helmers.py` |
| Da Costakade 13 | `builders/dacosta.py` |
| The Warehouse Apartments, 9 N 9th St, Philadelphia (solid only) | `builders/warehouse9n9th.py` |
| Albert Luthulistraat 28B (solid only) | `builders/luthuli.py` |
| Borssenburgplein 127 (north end of the block) | `builders/borssenburg.py` |
| Frederiksstraat 35 + its two neighbours on the Vondelpark (solid only) | `builders/frederiks35.py` |

## Build

```sh
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
ORN_LIT=0 ./venv/bin/python builders/dacosta.py        # -> out/da-costakade-13/
ORN_LIT=1 ./venv/bin/python builders/dacosta.py        # -> out/da-costakade-13-lit/ (+ base/)
ORN_KIT=1 ./venv/bin/python builders/dacosta.py        # -> out/da-costakade-13-kit/ flat-pack kit (tools/kit.py)
ORN_LETTERS=0 ORN_LIT=0 ./venv/bin/python builders/pakhuis.py
./venv/bin/python tools/demo_export.py                 # refresh demo/models (.json viewer + .glb download) + meta.json
python3 -m http.server -d demo 8765                    # viewer
```

`ORN_SCALE=1.5 ./venv/bin/python builders/vapur.py` builds the mid-size ferry (`out/vapur-mid/`, 107 mm, masts printed
loose; `ORN_LOOSE_MASTS=0` for `vapur-mid-onepiece`, `ORN_MASTS=0` for `vapur-mid-nomasts`). Its 3mf carries Orca object settings (0.2 mm layers, 2 walls, 10%
lightning infill) and a 0.12 mm height-range modifier over the stack emblem (`write_3mf(settings=, layer_ranges=)`).

Each `out/<name>/` holds one STL per colour, `<name>-4colour.3mf` (parts named with their hex colour), and a
printability report. Rendering previews: `blender -b -P tools/render.py -- out/<name> <prefix> q1,front,back`.

## Flat-pack kit (`tools/kit.py`, Da Costakade only so far)

Whole spools only (brick, green, black, white): face-up inlays can't use layer-alternation colour mixes. Walls are
2 mm panels printed face-up with mitred corners (~20-70 layers instead of ~900); front railings are flat lattices
glued onto the balcony slab edges; the roof prints upright and seats on the panels with a 45-degree bevel; a white
base plate with a plug squares up the bottom. `exploded/` and `plate/` hold per-colour STLs for previews.

## Snap-on bottom (`tools/basecap.py`)

A 1.6 mm plate flush with the footprint and a 5 mm plug that slides into the open bottom (0.2 mm clearance,
chamfered lead-in). A 0.3 mm bead round the plug clicks into a 0.35 mm groove cut inside the shell wall. A notch
under the longest edge takes a fingernail or coin to pop it off. Print it plate-down, no supports.

## Printability rules

45° undersides and ceilings, ≥0.5 mm features, 0.8 mm colour inlays, open railings (kick plate, top rail, posts).
