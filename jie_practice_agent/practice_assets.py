"""Optional data paths, always relative to this practice bundle."""
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def configure(task, params, root=ROOT):
    if task == 'cone-angle':
        file = root / params['angle_net']
        params['angle_net'] = str(file) if file.is_file() else ''
        if not params['angle_net']:
            print('  network C absent, using the angle formula')
    if task.startswith('particle') and 'mems' in params.get('specimen_masks', {}):
        folder, sep, selector = params['specimen_masks']['mems'].partition('::')
        path = root / folder
        if sep and (path / 'meta.json').is_file():
            params['specimen_masks']['mems'] = str(path) + sep + selector
        else:
            params['specimen_masks'].pop('mems')
            print('  MEMS manifest absent, searching without a mask')


def check_atlas(path, det):
    """Validate only the hunt grid for the active detector. Never infer tilt or scale from filenames."""
    data = json.loads((path / 'meta.json').read_text())
    if 'warning' in data:
        raise ValueError('unverified reference metadata')
    seen = set()
    for row in data['frames']:
        name = row['file']
        if 'hunt_' + det + '_m300' not in name:
            continue
        if Path(name).name != name or not name.endswith('.png'):
            raise ValueError('bad tile filename')
        c = row['controls']
        pixel = float(row['readouts']['pixel'])
        if (not math.isclose(pixel, .127 / 300 / 1024, rel_tol=.02)
                or not abs(float(c['tilt'])) <= 1e-6
                or not math.cos(float(c['srot']) + float(c['rot'])) >= .9999995
                or c.get('detector', det) != det or float(c.get('mag', 300)) != 300):
            raise ValueError('unexpected tile geometry or detector')
        x, y = (round(float(c['stage' + key]) * 1e6) for key in 'XY')
        if (x,y) in seen or x not in (-400, 0, 400) or y not in (-450, -150, 150, 450):
            raise ValueError('unexpected MEMS coordinates')
        seen.add((x,y))
        with Image.open(path / name) as img:
            if img.size != (1024, 768) or len(img.getbands()) != 1:
                raise ValueError('unexpected reference format')
            img.verify()
    if len(seen) != 12:
        raise ValueError('incomplete MEMS grid')
    return data.get('source')


def registered(path, det, img, mag):
    """Independent 100x reference must match the live centre before using nominal grid coordinates."""
    import cv2
    import numpy as np
    if det not in ('bse','etd') or img.shape != (768,1024) or mag not in (100,150):
        return False
    name = '014_hunt_ov100_bse.png' if det == 'bse' else '001_hunt_ov100_etd.png'
    with Image.open(path / name) as f:
        overview = np.asarray(f,dtype=np.float32)
    if overview.shape != img.shape:
        return False
    yy, xx = np.mgrid[:768,:1024].astype('float32')
    ref = cv2.remap(overview, (xx-511.5)*(100/mag)+511.5, (yy-383.5)*(100/mag)+383.5, cv2.INTER_LINEAR)
    def texture(a):
        return cv2.GaussianBlur(a,(0,0),1.8)-cv2.GaussianBlur(a,(0,0),10)
    template = texture(ref)[64:-64,64:-64]
    if template.std() < 1:
        return False
    match = cv2.matchTemplate(texture(img.astype(np.float32)),template,cv2.TM_CCOEFF_NORMED)
    _, corr, _, (x,y) = cv2.minMaxLoc(match)
    return corr >= .50 and math.hypot(x-64, y-64) <= 2
