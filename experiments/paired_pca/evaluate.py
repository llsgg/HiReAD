"""Exact pooled pixel metrics and mask overlap of predeclared patch disagreement events."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BANDS = ['strict', 'joint_only', 'separate_only']
METHODS = ['joint', 'separate']
METRICS = ['i_auc', 'p_auc', 'p_ap']


def align(image, wh, grid, interpolation):
    w, h = wh
    if image.shape[:2] != (h, w):
        raise ValueError(f'Image/mask native geometry differs: {image.shape} vs {wh}')
    nw, nh = (448, int(h*448/w)) if w < h else (int(w*448/h), 448)
    resized = cv2.resize(image, (nw, nh), interpolation=interpolation)
    ph, pw = grid[0]*14, grid[1]*14
    y, x = (nh-ph)//2, (nw-pw)//2
    assert 0 <= y < 7 and 0 <= x < 7
    return resized[y:y+ph, x:x+pw]


def aligned_mask(rec, grid):
    if rec['mask'] is None:
        return np.zeros((grid[0]*14, grid[1]*14), dtype=np.uint8)
    mask = cv2.imread(rec['mask'], cv2.IMREAD_GRAYSCALE)
    if mask is None or not mask.any():
        raise ValueError(f'Missing or empty defect mask: {rec}')
    return (align(mask, rec['original_wh'], grid, cv2.INTER_NEAREST) > 0).astype('uint8')


def events(scores, q95, q99):
    joint_high = scores[0] > q99[0]
    sum_high = scores[1] > q99[1]
    return dict(strict=joint_high & (scores[2:] <= q95[2:, None, None]).all(0),
                joint_only=joint_high & ~sum_high, separate_only=sum_high & ~joint_high)


def pixel_metrics(gt, scores):
    # Only positive thresholds change recall. Count ties explicitly for both metrics.
    neg = np.sort(scores[~gt])
    pos, count = np.unique(scores[gt], return_counts=True)
    left = np.searchsorted(neg, pos)
    right = np.searchsorted(neg, pos, side='right')
    tp = np.cumsum(count[::-1])[::-1]
    ap = np.average(tp / (tp + len(neg) - left), weights=count)
    auc = np.average((left + right) / (2*len(neg)), weights=count)
    return 100*auc, 100*ap


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(path):
    manifest = json.loads((path/'manifest.json').read_text())
    q95, q99 = (np.array(manifest[k]) for k in ('normal_q95','normal_q99'))
    records = manifest['images']
    totals = dict(dataset=manifest['dataset'], category=manifest['category'],
                  n=len(records), rank=manifest['rank'],
                  segment_ranks='/'.join(map(str,manifest['segment_ranks'])))
    rows = []
    spatial = np.empty((2,len(records),400,400), np.float32)
    gt = np.empty((len(records),400,400), bool)
    image_scores = np.empty((2,len(records)), np.float64)
    labels = []
    with np.load(path/'maps.npz') as arrays:
        for i, rec in enumerate(records):
            scores = arrays[rec['key']]
            grid = scores.shape[-2:]
            mask = aligned_mask(rec, grid)
            gt[i] = cv2.resize(mask, (400,400), interpolation=cv2.INTER_NEAREST)
            labels.append(rec['mask'] is not None)
            defects = mask.reshape(grid[0],14,grid[1],14).sum((1,3))
            row = dict(image=rec['image'], defect_pixels=int(defects.sum()), pixels=int(mask.size))
            for event, selected in events(scores, q95, q99).items():
                row[event+'_pixels'] = int(selected.sum()*196)
                row[event+'_defect_pixels'] = int(defects[selected].sum())
            rows.append(row)
            for j in range(2):
                up = cv2.resize(scores[j], (400,400), interpolation=cv2.INTER_LINEAR)
                gaussian_filter(up, sigma=4, output=spatial[j,i])
                flat = spatial[j,i].ravel()
                image_scores[j,i] = np.partition(flat, -1600)[-1600:].mean()
    for j, method in enumerate(METHODS):
        ia = 100*roc_auc_score(labels, image_scores[j])
        pa, ap = pixel_metrics(gt, spatial[j])
        for metric, value in zip(METRICS, (ia,pa,ap)):
            totals[method+'_'+metric] = value
    for m in METRICS:
        totals['delta_'+m] = totals['joint_'+m] - totals['separate_'+m]
    for k in rows[0]:
        if k != 'image':
            totals[k] = sum(r[k] for r in rows)
    write_csv(path/'by_image.csv', rows)
    (path/'metrics.tmp').write_text(json.dumps(totals,indent=2))
    (path/'metrics.tmp').replace(path/'metrics.json')
    print(path.parent.name, path.name, {m: round(totals['delta_'+m],3) for m in METRICS}, flush=True)


def summarize():
    all_rows = [json.loads(p.read_text()) for p in sorted((HERE/'outputs').glob('*/*/metrics.json'))]
    write_csv(HERE/'by_class.csv', all_rows)
    summary = []
    for ds, n in [('visa',12),('mvtec',15)]:
        rows = [r for r in all_rows if r['dataset']==ds]
        assert len(rows) == n, (ds,len(rows))
        s = dict(dataset=ds, classes=n, images=sum(r['n'] for r in rows))
        for prefix in METHODS+['delta']:
            for m in METRICS:
                k = prefix+'_'+m
                s[k] = np.mean([r[k] for r in rows])
        s['wins_p_ap'] = sum(r['delta_p_ap']>0 for r in rows)
        for k in ('defect_pixels','pixels'):
            s[k] = sum(r[k] for r in rows)
        for b in BANDS:
            det = sum(r[b+'_pixels'] for r in rows)
            hit = sum(r[b+'_defect_pixels'] for r in rows)
            s[b+'_selected_pixels'] = det
            s[b+'_hit_pixels'] = hit
            s[b+'_precision_pct'] = 100*hit/det if det else None
            s[b+'_defect_recall_pct'] = 100*hit/s['defect_pixels']
            s[b+'_normal_fpr_pct'] = 100*(det-hit)/(s['pixels']-s['defect_pixels'])
        summary.append(s)
    write_csv(HERE/'summary.csv', summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['visa','mvtec'])
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.dataset:
        for file in sorted((HERE/'outputs'/args.dataset).glob('*/manifest.json')):
            if not (file.parent/'metrics.json').exists():
                evaluate(file.parent)
    else:
        summarize()
