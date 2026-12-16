"""Compare frozen V5/V6 image checks on archived digital-twin frames.

Run with --archive v3/hunt_ui/release --low v3/hunt_ui/low --split validation
--out v6/wires. Labels are available to the evaluator only. Each native control
is the larger left/right strip disjoint from the entire annotated context box,
capped at half the field width. That strip can contain unlabelled anomalies.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from ..v5 import experts
from . import circuits

TASKS = {3: 'cracked_pad', 4: 'open_track', 5: 'short_circuit', 8: 'electrode_gap'}
TOLERANCE_UM = {3:1.5, 4:.6, 5:.6, 8:.45}


def inspect(method, gray, pitch, task):
    start = time.perf_counter()
    options = method.propose(gray, pitch, task)
    split = time.perf_counter()
    result = (method.verify(gray, pitch, task, options[0].x, options[0].y)
              if options else {'accepted': False, 'reason': 'no proposal'})
    stop = time.perf_counter()
    return dict(proposals=len(options), rank_ms=(split-start)*1000,
                verify_ms=(stop-split)*1000, total_ms=(stop-start)*1000,
                accepted=result['accepted'], reason=result['reason'],
                x=result.get('x'), y=result.get('y'),
                score=options[0].score if options else None)


def control_x(row, width):
    left, right = int(row['crop_left']), int(row['crop_right'])
    if not 0 <= left < right <= width:
        raise ValueError('invalid exclusion box')
    if left >= width-right:
        return 0, min(left, width//2)
    return max(right, width//2), width


def evaluate(archive, gain, split):
    with (archive/'manifest.csv').open(encoding='utf-8-sig') as f:
        manifest = [r for r in csv.DictReader(f) if int(r['task']) in TASKS]
    splits = {}
    for row in manifest:
        if splits.setdefault(row['seed'], row['split']) != row['split']:
            raise ValueError('seed leakage across splits')
    for row in manifest:
        if row['split'] != split:
            continue
        index = int(row['task'])
        pitch = float(row['effective_pixel_um'])
        path = archive / row['full_frame']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256_png']:
            raise ValueError(f'Input digest mismatch in {row["uid"]}')
        original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if original.dtype != np.uint16 or original.ndim != 2:
            raise ValueError('expected original single-channel uint16 frame')
        a = (original >> 8).astype(np.uint8)
        for case in ('full','off_target'):
            start, end = (0,a.shape[1]) if case == 'full' else control_x(row, a.shape[1])
            field = np.ascontiguousarray(a[:,start:end])
            for name, model in [('v5',experts), ('v6',circuits)]:
                result = inspect(model, field, pitch, TASKS[index])
                # The archived coordinate convention is centred at (0.5, 0.5).
                # Proposals use integer zero-based pixel centres.
                error, correct = None, None
                if case == 'full':
                    if result['x'] is not None:
                        error = pitch*math.hypot(result['x']+.5-float(row['center_x_px']),
                                                 result['y']+.5-float(row['center_y_px']))
                    correct = result['accepted'] and error <= TOLERANCE_UM[index]
                yield dict(uid=row['uid'], seed=row['seed'], task=index, gain=gain, split=split,
                           method=name, case=case, left_px=start, right_px=end,
                           pixel_um=pitch, tolerance_um=TOLERANCE_UM[index],
                           center_error_um=error, hit=correct, **result)


def summarize(rows):
    groups = []
    for gain in sorted({r['gain'] for r in rows}):
        for task in (*TASKS, 'all'):
            for method in ('v5', 'v6'):
                panel = [r for r in rows if r['gain'] == gain and r['method'] == method
                         and (r['task'] == task or task == 'all')]
                full = [r for r in panel if r['case'] == 'full']
                off = [r for r in panel if r['case'] == 'off_target']
                errors = [r['center_error_um'] for r in full if r['accepted']]
                groups.append(dict(gain=gain, task=task, method=method, n=len(full),
                                   proposed=sum(r['proposals'] > 0 for r in full),
                                   accepted=len(errors), hits=sum(r['hit'] for r in full),
                                   median_error_um=statistics.median(errors) if errors else None,
                                   off_target_n=len(off),
                                   off_target_alarms=sum(r['accepted'] for r in off),
                                   median_full_ms=statistics.median(r['total_ms'] for r in full),
                                   median_off_ms=statistics.median(r['total_ms'] for r in off)))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--low', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('train','validation','test'), default='validation')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = list(evaluate(args.archive, 'standard', args.split))
    if args.low:
        low = list(evaluate(args.low, 'reduced', args.split))
        if {(r['uid'],r['seed']) for r in rows} != {(r['uid'],r['seed']) for r in low}:
            raise ValueError('mismatched gain pairs')
        rows.extend(low)
    if not rows:
        raise ValueError('empty split')
    summary = summarize(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for label, records in [('frames',rows), ('summary',summary)]:
        with (args.out/f'{args.split}_{label}.csv').open('w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    hashes = {m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
              for m in (experts, circuits)}
    data = dict(split=args.split, code_sha256=hashes,
                n_specimens=len({r['seed'] for r in rows}), tolerance_um=TOLERANCE_UM,
                definition='Top proposed location accepted and within local distance tolerance.',
                interpretation=('Archived, target-guided digital-twin fields. No stage navigation. '
                                'Controls omit the annotated context box, not guaranteed clean. '
                                'Both gains share specimens. Timings exclude image I/O.'),
                panels=summary)
    (args.out/f'{args.split}.json').write_text(json.dumps(data, indent=2)+'\n')
    for z in summary:
        print(z['gain'], z['task'], z['method'], z['hits'], '/', z['n'],
              'off', z['off_target_alarms'], 'median ms', round(z['median_full_ms'],2))


if __name__ == '__main__':
    main()
