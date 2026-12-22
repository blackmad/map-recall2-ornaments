"""A complete Snapmaker Orca project_settings.config for the Snapmaker U1 (0.4 nozzle), so a 3mf OPENS as a project with
its colours, mixed filaments and print settings all in place.

Why complete: opened as a project, Snapmaker Orca takes Metadata/project_settings.config as the whole config and fills
any key it lacks with FullPrintConfig defaults. A partial file (colours + mixes only) therefore blanked the printer's
layer G-code and slicing failed with "Relative extruder addressing requires ... G92 E0 in layer_gcode" (user
2026-12-18). With every key present nothing falls back to a default.

The base lives in tools/orca/u1-0.4-project_settings.json (no Orca install needed to build). Regenerate it on a Mac
with Snapmaker Orca installed:  python3 tools/orca_project.py <any 3mf Snapmaker Orca saved for the U1 0.4>
That takes the saved file's config (all ~590 keys, printer G-code as the installed app writes it) and resets the
process and filament keys to the system presets PROCESS and FILAMENT, so nothing from that other project leaks in.
"""
import json, os, sys, glob, zipfile, copy

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'orca', 'u1-0.4-project_settings.json')
PRINTER = 'Snapmaker U1 (0.4 nozzle)'
PROCESS = '0.20mm Standard @Snapmaker U1 (0.4 nozzle)'
FILAMENT = 'Snapmaker PLA SnapSpeed @U1'
SYSTEM = os.path.expanduser('~/Library/Application Support/Snapmaker_Orca/system')
META = {'name', 'inherits', 'from', 'type', 'instantiation', 'setting_id', 'filament_id', 'version', 'compatible_printers',
        'compatible_printers_condition', 'compatible_prints', 'compatible_prints_condition', 'renamed_from', 'description'}


def _resolve(name, idx):
    d = json.load(open(idx[name], encoding='utf-8-sig'))
    out = _resolve(d['inherits'], idx) if d.get('inherits') else {}
    out.update(d)
    return out


def make_base(saved_3mf):
    t = json.loads(zipfile.ZipFile(saved_3mf).read('Metadata/project_settings.config'))
    assert t.get('printer_settings_id') == PRINTER, t.get('printer_settings_id')
    idx = {}
    for f in glob.glob(f'{SYSTEM}/Snapmaker/**/*.json', recursive=True):
        try: d = json.load(open(f, encoding='utf-8-sig'))
        except Exception: continue
        if isinstance(d, dict) and 'name' in d: idx.setdefault(d['name'], f)
    nf = len(t['filament_colour'])
    for preset, per_filament in ((_resolve(PROCESS, idx), False), (_resolve(FILAMENT, idx), True)):
        for k, v in preset.items():
            if k in META or k not in t: continue
            if per_filament and isinstance(t[k], list):
                v = v if isinstance(v, list) else [v]
                # two values = Standard / High Flow nozzle variants; the U1's four nozzles are Standard
                v = v if len(v) == nf else [v[0]] * nf
            elif isinstance(t[k], list) and not isinstance(v, list): v = [v]
            t[k] = v
    t.update(print_settings_id=PROCESS, filament_settings_id=[FILAMENT] * nf, name='project_settings', **{'from': 'project'})
    t['different_settings_to_system'] = [''] * len(t.get('different_settings_to_system', ['', '']))
    os.makedirs(os.path.dirname(BASE), exist_ok=True)
    json.dump(t, open(BASE, 'w'), indent=4, sort_keys=True)
    print('wrote', BASE, len(t), 'keys')


def _filament_keys(base):
    n = len(base['filament_colour'])
    return [k for k, v in base.items() if isinstance(v, list) and len(v) == n and
            (k.startswith('filament_') or k in ('nozzle_temperature', 'nozzle_temperature_initial_layer', 'hot_plate_temp',
             'textured_plate_temp', 'cool_plate_temp', 'eng_plate_temp', 'hot_plate_temp_initial_layer',
             'textured_plate_temp_initial_layer', 'cool_plate_temp_initial_layer', 'eng_plate_temp_initial_layer',
             'fan_max_speed', 'fan_min_speed', 'slow_down_layer_time', 'slow_down_min_speed', 'close_fan_the_first_x_layers',
             'overhang_fan_speed', 'overhang_fan_threshold', 'full_fan_speed_layer', 'reduce_fan_stop_start_freq',
             'additional_cooling_fan_speed', 'temperature_vitrification', 'required_nozzle_HRC', 'default_filament_colour'))]


def project_settings(colours, mixed_defs='', process=None):
    """colours: '#RRGGBB' per physical spool, slot order. mixed_defs: Snapmaker Orca mixed_filament_definitions.
    process: Orca process keys -> values set in the project (the process tab), e.g. layer_height."""
    base = json.load(open(BASE))
    p = copy.deepcopy(base)
    n0, n = len(base['filament_colour']), len(colours)
    if n != n0:
        for k in _filament_keys(base): p[k] = (base[k] * n)[:n]
        p['flush_volumes_matrix'] = [base['flush_volumes_matrix'][1] if i != j else '0' for i in range(n) for j in range(n)]
        p['flush_volumes_vector'] = (base['flush_volumes_vector'] * n)[:2 * n] if 'flush_volumes_vector' in base else None
        if p['flush_volumes_vector'] is None: del p['flush_volumes_vector']
    # David prints on a BIQU Glacier plate, set up as Orca's Cool Plate: 40 C at most (user 2026-12-22; the U1 PLA
    # preset's 60 C is too hot for it)
    # Orca can still slice with the printer's default bed type (Textured PEI Plate in David's screenshot, 2026-12-22),
    # so every plate type is capped at 40 C, first layer included
    for k in [k for k in p if k.endswith(('_plate_temp', '_plate_temp_initial_layer'))]:
        p[k] = [str(min(40, int(float(t)))) for t in p[k]][:n] if isinstance(p[k], list) else str(min(40, int(float(p[k]))))
        if isinstance(p[k], list) and len(p[k]) < n: p[k] = (p[k] * n)[:n]
    p['curr_bed_type'] = 'Cool Plate'
    # "external fan at 20%" (user 2026-12-22): the U1 profile has auxiliary_fan on, so Orca drives that fan with
    # M106 P2 at additional_cooling_fan_speed (preset 70); the exhaust fan (P3) only runs with air filtration, which
    # the profile leaves off, so it is not the fan he hears
    p['additional_cooling_fan_speed'] = ['20'] * n
    p['filament_colour'] = list(colours)
    if 'filament_multi_colors' in p: p['filament_multi_colors'] = list(colours)
    p['mixed_filament_definitions'] = mixed_defs
    for k, v in (process or {}).items():
        assert k in p, f'unknown Orca key {k}'
        p[k] = v if not isinstance(p[k], list) else [v] * len(p[k])
    if process: p['different_settings_to_system'][0] = ';'.join(sorted(process))
    return json.dumps(p, indent=4, sort_keys=True)


if __name__ == '__main__':
    make_base(sys.argv[1])
