"""Recompute all metrics from a saved admatch npz (GPU-accelerated, no re-inference).

Usage: python recompute_metrics.py <npz_path> [gpu_id]
"""
import os
import sys

import numpy as np

CWD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CWD)

OFFICIAL_IAUROC = {
    'candle': 87.78, 'capsules': 98.23, 'cashew': 78.46, 'chewinggum': 98.26,
    'fryum': 95.52, 'macaroni1': 85.52, 'macaroni2': 60.13, 'pcb1': 88.16,
    'pcb2': 85.21, 'pcb3': 84.74, 'pcb4': 86.10, 'pipe_fryum': 88.58,
}


def main():
    npz_path = sys.argv[1]
    gpu = sys.argv[2] if len(sys.argv) > 2 else "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    from utils.metrics import metric_cal_img, metric_cal_pix, compute_aupro
    from utils.metrics_gpu import compute_aupro_gpu, metric_cal_pix_gpu, roc_auc_gpu

    d = np.load(npz_path, allow_pickle=False)
    scores, labels = d['scores'], d['labels']
    maps, gts = d['maps'], d['gts']
    classes = [str(c) for c in d['classes']]
    cls_index = d['cls_index']

    # Per-class I-AUROC
    print(f"\n{'class':<14}{'ours':>8}{'official':>10}{'diff':>8}")
    iau, diffs = [], []
    for i, cls in enumerate(classes):
        m = cls_index == i
        au = 100.0 * roc_auc_gpu(labels[m], scores[m])
        off = OFFICIAL_IAUROC.get(cls, float('nan'))
        iau.append(au)
        diffs.append(au - off)
        print(f"{cls:<14}{au:>8.2f}{off:>10.2f}{au-off:>8.2f}")
    print(f"{'MEAN':<14}{np.nanmean(iau):>8.2f}{np.nanmean(list(OFFICIAL_IAUROC.values())):>10.2f}{np.nanmean(diffs):>8.2f}")

    # Per-class pixel metrics (AU-PRO omitted per request)
    pc_roc, pc_ap, pc_f1 = {}, {}, {}
    for i, cls in enumerate(classes):
        m = cls_index == i
        maps_cls = maps[m]
        gts_cls = list(gts[m])
        pr = metric_cal_pix_gpu(maps_cls, gts_cls)
        pc_roc[cls] = pr['p_roc']
        pc_ap[cls] = pr['p_aupr']
        pc_f1[cls] = pr['p_f1']
    print(f"\nPer-class pixel metrics:\n{'class':<14}{'P-AUROC':>9}{'P-AP':>9}{'P-F1':>9}")
    for cls in classes:
        print(f"{cls:<14}{pc_roc[cls]:>9.2f}{pc_ap[cls]:>9.2f}{pc_f1[cls]:>9.2f}")
    print(f"{'MEAN':<14}{np.nanmean(list(pc_roc.values())):>9.2f}{np.nanmean(list(pc_ap.values())):>9.2f}{np.nanmean(list(pc_f1.values())):>9.2f}")


if __name__ == "__main__":
    main()
