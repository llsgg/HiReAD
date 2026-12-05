"""GPU-accelerated metric computation (torch).

Numerically equivalent to the CPU implementations in metrics.py:
- roc_auc_gpu       == sklearn roc_auc_score (Mann-Whitney U with tie handling)
- ap_f1_gpu         == calculate_pr_metrics (sklearn precision_recall_curve AP / max-F1)
- compute_aupro_gpu == compute_aupro (SubspaceAD PRO protocol)

Sorting 20M+ pixels on GPU takes <0.1s vs tens of seconds on CPU, and the four
eval jobs no longer fight over CPU cores.
"""
import numpy as np
import torch
from scipy.ndimage import generate_binary_structure, label as cc_label


def _to_gpu(arr, device, dtype=torch.float64):
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)


def roc_auc_gpu(gt, scores, device="cuda"):
    """AUROC via Mann-Whitney U: P(pos>neg) + 0.5*P(pos==neg). Exact, tie-safe."""
    g = torch.from_numpy(np.asarray(gt).ravel().astype(np.bool_)).to(device)
    s = _to_gpu(scores.ravel(), device)
    pos = s[g]
    neg = s[~g]
    n_pos, n_neg = pos.numel(), neg.numel()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    neg_sorted = neg.sort().values
    left = torch.searchsorted(neg_sorted, pos)                    # #(neg < pos)
    right = torch.searchsorted(neg_sorted, pos, right=True)       # #(neg <= pos)
    # U = sum(left) + 0.5*sum(right-left) = (sum(left)+sum(right))/2
    u = (left.sum(dtype=torch.int64) + right.sum(dtype=torch.int64)).double() / 2.0
    return float(u / (n_pos * n_neg))


def ap_f1_gpu(gt, scores, device="cuda"):
    """Average precision (non-interpolated PR integral) and max F1.

    Matches sklearn precision_recall_curve: ties collapse to the last sample of
    each equal-score group, curve starts at (recall=0, precision=1).
    """
    g = torch.from_numpy(np.asarray(gt).ravel().astype(np.bool_)).to(device)
    s = _to_gpu(scores.ravel(), device)
    n_pos = int(g.sum())
    if n_pos == 0:
        return float("nan"), float("nan")
    s_sorted, idx = torch.sort(s, descending=True, stable=True)
    g_sorted = g[idx]
    # keep only the last position of each tie group (sklearn behaviour)
    is_last = torch.ones_like(s_sorted, dtype=torch.bool)
    is_last[:-1] = s_sorted[:-1] != s_sorted[1:]
    tp = torch.cumsum(g_sorted.long(), 0)[is_last].double()
    fp = torch.cumsum((~g_sorted).long(), 0)[is_last].double()
    precision = tp / (tp + fp)
    recall = tp / n_pos
    # prepend (recall=0, precision=1)
    recall_full = torch.cat([torch.zeros(1, device=device, dtype=torch.float64), recall])
    precision_full = torch.cat([torch.ones(1, device=device, dtype=torch.float64), precision])
    ap = float(((recall_full[1:] - recall_full[:-1]) * precision_full[1:]).sum())
    denom = precision + recall
    f1 = torch.where(denom > 0, 2 * precision * recall / denom.clamp_min(1e-12),
                     torch.zeros_like(denom))
    max_f1 = float(f1.max())
    return ap, max_f1


def compute_aupro_gpu(anomaly_maps, gt_masks, fpr_limit=0.3, num_thresholds=300,
                      connectivity=8, device="cuda"):
    """Region-overlap AUC (SubspaceAD protocol), GPU-accelerated threshold sweep.

    Connected-component labelling stays on CPU (milliseconds per image); the
    expensive negative-score sort and the per-region threshold search run on GPU.
    """
    preds = np.stack([np.asarray(m, dtype=np.float32) for m in anomaly_maps])
    gts = np.stack([np.asarray(g, dtype=np.uint8) for g in gt_masks])
    if preds.shape != gts.shape:
        raise ValueError(f"shape mismatch: {preds.shape} vs {gts.shape}")
    if not np.isfinite(preds).all():
        return float("nan")

    structure = generate_binary_structure(2, 2 if connectivity == 8 else 1)
    region_sorted_scores = []
    for i in range(gts.shape[0]):
        if gts[i].sum() == 0:
            continue
        labeled, region_count = cc_label(gts[i], structure=structure)
        for r in range(1, region_count + 1):
            region_sorted_scores.append(
                np.sort(preds[i][labeled == r]).astype(np.float64)
            )
    if not region_sorted_scores:
        return float("nan")

    neg_np = preds[gts == 0]
    if neg_np.size == 0:
        return float("nan")
    neg = _to_gpu(neg_np, device).sort().values
    negative_count = neg.numel()

    target_fprs = torch.linspace(0.0, fpr_limit, num_thresholds + 1,
                                 device=device, dtype=torch.float64)[1:]
    quantile_indices = torch.clamp(
        ((1.0 - target_fprs) * (negative_count - 1)).floor().long(),
        0, negative_count - 1,
    )
    thresholds = neg[quantile_indices]
    false_positive_counts = negative_count - torch.searchsorted(neg, thresholds)
    fprs = false_positive_counts.double() / negative_count

    pros = torch.zeros(num_thresholds, device=device, dtype=torch.float64)
    for rs in region_sorted_scores:
        t = torch.from_numpy(rs).to(device)
        overlap = t.numel() - torch.searchsorted(t, thresholds)
        pros += overlap.double() / t.numel()
    pros /= len(region_sorted_scores)

    order = torch.argsort(fprs)
    fprs = torch.cat([torch.zeros(1, device=device, dtype=torch.float64), fprs[order]])
    pros = torch.cat([torch.zeros(1, device=device, dtype=torch.float64), pros[order]])
    if float(fprs[-1]) > fpr_limit:
        cut = int(torch.searchsorted(fprs, torch.tensor(fpr_limit, device=device,
                                                        dtype=torch.float64), right=True))
        f0, f1 = float(fprs[cut - 1]), float(fprs[cut])
        p0, p1 = float(pros[cut - 1]), float(pros[cut])
        boundary_pro = p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0) if f1 > f0 else p0
        fprs = torch.cat([fprs[:cut], torch.tensor([fpr_limit], device=device,
                                                   dtype=torch.float64)])
        pros = torch.cat([pros[:cut], torch.tensor([boundary_pro], device=device,
                                                   dtype=torch.float64)])
    elif float(fprs[-1]) < fpr_limit:
        fprs = torch.cat([fprs, torch.tensor([fpr_limit], device=device,
                                             dtype=torch.float64)])
        pros = torch.cat([pros, pros[-1:]])
    return float(torch.trapezoid(pros, fprs) / fpr_limit)


def metric_cal_pix_gpu(map_scores, gt_mask_list, device="cuda"):
    """GPU equivalent of metric_cal_pix (P-AUROC / P-AP / P-F1max, in %)."""
    gt_flat = np.asarray(gt_mask_list, dtype=int).ravel()
    score_flat = np.asarray(map_scores, dtype=np.float32).ravel()
    p_roc = roc_auc_gpu(gt_flat, score_flat, device) * 100
    if gt_flat.sum() == 0:
        p_aupr, p_f1 = float("nan"), float("nan")
    else:
        ap, f1 = ap_f1_gpu(gt_flat, score_flat, device)
        p_aupr, p_f1 = ap * 100, f1 * 100
    return {"p_roc": p_roc, "p_aupr": p_aupr, "p_f1": p_f1}
