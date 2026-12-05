"""Exp1: Why can inter-layer discrepancy distinguish anomalous patches?

For each test image with GT mask:
1. Extract DINOv2 4-layer features [3, 6, 9, 12]
2. Compute 3 inter-layer differences: ||F3-F6||, ||F6-F9||, ||F9-F12||
3. Use GT mask (resized to patch grid) to split patches into normal vs anomalous
4. Compare the distribution of inter-layer discrepancy magnitude

Outputs:
- histograms/ : per-class histogram PNG (normal vs anomaly distribution)
- boxplots/ : per-class boxplot (3 diff pairs + multi-avg)
- exp1_stats.csv : numerical statistics table
"""
import os
import sys
import csv
import math

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, "/data2/zhangheyao/AAA/TRY-7/PromptAD dinov2 complex")

from datasets import dataset_classes
from datasets import get_dataloader_from_args

PYTHON = "/data2/zhangheyao/miniconda3/envs/prompt_ad/bin/python"
CWD = "/data2/zhangheyao/AAA/TRY-7/PromptAD dinov2 complex"
ROOT = "/data2/zhangheyao/AAA/TRY-7/PromptAD backup/result_cls/aupr_111"

# Representative classes: hard (screw), medium (metal_nut), texture (carpet)
TEST_CLASSES = ["screw", "metal_nut", "carpet"]

# --- Helpers ---

def compute_diff_magnitudes(feats_list, extractor):
    """Compute per-patch L2 norm of inter-layer differences.

    Parameters
    ----------
    feats_list : List[Tensor[B, H, W, C]]  (from extract_patch_tokens)
    extractor : DINOv2FeatureExtractor

    Returns
    -------
    diffs : dict of {pair_name: Tensor[B, H*W]}  L2 norm per patch
    multi_avg : Tensor[B, H*W]  average of all pairs
    """
    layers = extractor.layers  # e.g. [3, 6, 9, 12]
    # Map layer index to position in feats_list
    layer_pos = {l: i for i, l in enumerate(layers)}

    pairs = [(3, 6), (6, 9), (9, 12)]
    diffs = {}
    diff_tensors = []

    for (lo, hi) in pairs:
        f_lo = feats_list[layer_pos[lo]]   # [B, H, W, C]
        f_hi = feats_list[layer_pos[hi]]   # [B, H, W, C]
        diff = f_lo - f_hi                 # [B, H, W, C]
        # L2 norm per patch: sqrt(sum(C))
        mag = diff.float().norm(dim=-1)    # [B, H, W]
        name = f"F{lo}-F{hi}"
        diffs[name] = mag.reshape(mag.shape[0], -1)  # [B, H*W]
        diff_tensors.append(mag)

    # Multi-diff average
    multi = torch.stack(diff_tensors, dim=0).mean(dim=0)  # [B, H, W]
    diffs["multi_avg"] = multi.reshape(multi.shape[0], -1)

    return diffs


def resize_mask_to_patches(mask_np, grid_h, grid_w):
    """Resize GT mask to patch grid using nearest neighbor.

    Parameters
    ----------
    mask_np : np.ndarray [H_orig, W_orig]  (0=normal, >0=anomaly)
    grid_h, grid_w : int

    Returns
    -------
    patch_mask : np.ndarray [grid_h * grid_w]  (0=normal, 1=anomaly)
    """
    mask_t = torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    mask_resized = F.interpolate(mask_t, size=(grid_h, grid_w), mode="nearest")
    patch_mask = mask_resized.squeeze().numpy().flatten()
    patch_mask = (patch_mask > 0.5).astype(np.int32)
    return patch_mask


def cohens_d(normal_vals, anomaly_vals):
    """Compute Cohen's d effect size."""
    n1, n2 = len(normal_vals), len(anomaly_vals)
    if n1 == 0 or n2 == 0:
        return 0.0
    m1, m2 = normal_vals.mean(), anomaly_vals.mean()
    v1, v2 = normal_vals.var(), anomaly_vals.var()
    pooled_std = math.sqrt((v1 * n1 + v2 * n2) / (n1 + n2))
    if pooled_std < 1e-8:
        return 0.0
    return (m2 - m1) / pooled_std


def kl_divergence(p, q, eps=1e-10):
    """KL(P||Q) for histograms."""
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def main():
    import argparse

    import argparse
    args = argparse.Namespace(
        dataset="mvtec",
        k_shot=1,
        seed=111,
        backbone="ViT-B-16-plus-240",
        pretrained_dataset="laion400m_e32",
        n_ctx=4,
        n_ctx_ab=1,
        n_pro=3,
        n_pro_ab=4,
        img_resize=240,
        img_cropsize=240,
        resolution=400,
        load_memory=True,
        root_dir=ROOT,
        use_cpu=0,
        device="cuda",
        perturbed=False,
        batch_size=8,
    )
    device = "cuda"

    from dinov2_vad import DINOv2FeatureExtractor

    extractor = DINOv2FeatureExtractor(
        model_name="dinov2_vitb14",
        input_size=448,
        layer=[3, 6, 9, 12],
        device=device,
    )
    grid_h, grid_w = 32, 32  # 448/14

    # Output dirs
    out_dir = os.path.join(CWD, "exp1_interpretability")
    hist_dir = os.path.join(out_dir, "histograms")
    box_dir = os.path.join(out_dir, "boxplots")
    os.makedirs(hist_dir, exist_ok=True)
    os.makedirs(box_dir, exist_ok=True)

    all_stats = []

    for cls in TEST_CLASSES:
        print(f"\n{'='*60}")
        print(f"Processing: {cls}")
        print(f"{'='*60}")

        args.class_name = cls
        args.dataset = "mvtec"

        # Get test dataloader
        kwargs = vars(args)
        test_dataloader, _ = get_dataloader_from_args(phase="test", **kwargs)

        # Collect diff magnitudes per patch, split by normal/anomaly
        pair_names = ["F3-F6", "F6-F9", "F9-F12", "multi_avg"]
        normal_diffs = {name: [] for name in pair_names}
        anomaly_diffs = {name: [] for name in pair_names}

        n_images = 0
        n_anomaly_images = 0

        with torch.inference_mode():
            for (data, mask, label, name, img_type) in tqdm(
                test_dataloader, desc=f"Extracting {cls}"
            ):
                # data: [B, C, H, W] CLIP-normalized
                data = data.to(device)

                # Extract DINOv2 features
                feats_list, grid = extractor.extract_patch_tokens(data)
                # feats_list: List[Tensor[B, H, W, C]]

                # Compute diff magnitudes
                diffs = compute_diff_magnitudes(feats_list, extractor)

                b = data.shape[0]
                for i in range(b):
                    m_np = mask[i].numpy()
                    m_np[m_np > 0] = 1

                    # Check if this image has anomaly
                    has_anomaly = m_np.sum() > 0
                    if has_anomaly:
                        n_anomaly_images += 1

                    # Resize mask to patch grid
                    patch_mask = resize_mask_to_patches(m_np, grid_h, grid_w)

                    for pname in pair_names:
                        mag = diffs[pname][i].cpu().numpy()  # [H*W]
                        normal_mask = patch_mask == 0
                        anomaly_mask = patch_mask == 1

                        if normal_mask.sum() > 0:
                            normal_diffs[pname].extend(mag[normal_mask].tolist())
                        if anomaly_mask.sum() > 0:
                            anomaly_diffs[pname].extend(mag[anomaly_mask].tolist())

                    n_images += 1

        print(f"  Total images: {n_images} (anomaly: {n_anomaly_images})")

        # Convert to arrays
        for pname in pair_names:
            normal_diffs[pname] = np.array(normal_diffs[pname])
            anomaly_diffs[pname] = np.array(anomaly_diffs[pname])

        # --- Print stats ---
        print(f"\n  {'Pair':<12} {'Normal μ':>10} {'Anomaly μ':>10} "
              f"{'Normal σ':>10} {'Anomaly σ':>10} {'Cohen d':>8} {'KL':>8}")
        print("  " + "-" * 78)

        for pname in pair_names:
            n_val = normal_diffs[pname]
            a_val = anomaly_diffs[pname]

            n_mean = n_val.mean() if len(n_val) > 0 else 0
            a_mean = a_val.mean() if len(a_val) > 0 else 0
            n_std = n_val.std() if len(n_val) > 0 else 0
            a_std = a_val.std() if len(a_val) > 0 else 0
            cd = cohens_d(n_val, a_val) if len(a_val) > 0 else 0

            # KL divergence on histograms
            if len(n_val) > 10 and len(a_val) > 10:
                all_vals = np.concatenate([n_val, a_val])
                bins = np.linspace(all_vals.min(), all_vals.max(), 50)
                p_hist, _ = np.histogram(n_val, bins=bins, density=True)
                q_hist, _ = np.histogram(a_val, bins=bins, density=True)
                kl = kl_divergence(p_hist, q_hist)
            else:
                kl = 0.0

            print(f"  {pname:<12} {n_mean:>10.4f} {a_mean:>10.4f} "
                  f"{n_std:>10.4f} {a_std:>10.4f} {cd:>8.3f} {kl:>8.4f}")

            all_stats.append({
                "class": cls,
                "diff_pair": pname,
                "n_normal": len(n_val),
                "n_anomaly": len(a_val),
                "normal_mean": round(n_mean, 6),
                "anomaly_mean": round(a_mean, 6),
                "normal_std": round(n_std, 6),
                "anomaly_std": round(a_std, 6),
                "cohens_d": round(cd, 4),
                "kl_div": round(kl, 6),
            })

        # --- Save histograms ---
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            axes = axes.flatten()

            for idx, pname in enumerate(pair_names):
                ax = axes[idx]
                n_val = normal_diffs[pname]
                a_val = anomaly_diffs[pname]

                if len(n_val) > 0 and len(a_val) > 0:
                    all_vals = np.concatenate([n_val, a_val])
                    bins = np.linspace(all_vals.min(), all_vals.max(), 60)

                    ax.hist(n_val, bins=bins, alpha=0.6, color="steelblue",
                            label=f"Normal (n={len(n_val)})", density=True)
                    ax.hist(a_val, bins=bins, alpha=0.6, color="crimson",
                            label=f"Anomaly (n={len(a_val)})", density=True)

                    cd = cohens_d(n_val, a_val)
                    ax.set_title(f"{pname}  (Cohen's d={cd:.2f})", fontsize=12)
                    ax.set_xlabel("Inter-layer Discrepancy Magnitude")
                    ax.set_ylabel("Density")
                    ax.legend(fontsize=9)
                else:
                    ax.set_title(f"{pname} (no anomaly patches)")

            fig.suptitle(f"Inter-layer Discrepancy Distribution: {cls}", fontsize=14, fontweight="bold")
            plt.tight_layout()
            hist_path = os.path.join(hist_dir, f"hist_{cls}.png")
            plt.savefig(hist_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"\n  Histogram saved: {hist_path}")

            # --- Save boxplots ---
            fig, ax = plt.subplots(figsize=(10, 6))

            positions = list(range(1, len(pair_names) + 1))
            bp_normal = ax.boxplot(
                [normal_diffs[p] if len(normal_diffs[p]) > 0 else [0] for p in pair_names],
                positions=[p - 0.15 for p in positions],
                widths=0.25, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor="lightsteelblue", edgecolor="steelblue"),
                medianprops=dict(color="navy"),
            )
            bp_anomaly = ax.boxplot(
                [anomaly_diffs[p] if len(anomaly_diffs[p]) > 0 else [0] for p in pair_names],
                positions=[p + 0.15 for p in positions],
                widths=0.25, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor="lightcoral", edgecolor="crimson"),
                medianprops=dict(color="darkred"),
            )

            ax.set_xticks(positions)
            ax.set_xticklabels(pair_names)
            ax.set_ylabel("Inter-layer Discrepancy Magnitude")
            ax.set_title(f"Normal vs Anomaly Patch Discrepancy: {cls}", fontsize=13, fontweight="bold")

            # Legend
            from matplotlib.patches import Patch
            ax.legend(handles=[
                Patch(facecolor="lightsteelblue", edgecolor="steelblue", label="Normal patches"),
                Patch(facecolor="lightcoral", edgecolor="crimson", label="Anomaly patches"),
            ], fontsize=10)

            plt.tight_layout()
            box_path = os.path.join(box_dir, f"box_{cls}.png")
            plt.savefig(box_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  Boxplot saved: {box_path}")

        except ImportError:
            print("  [WARNING] matplotlib not available, skipping plots")

    # --- Save CSV ---
    csv_path = os.path.join(out_dir, "exp1_stats.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "class", "diff_pair", "n_normal", "n_anomaly",
            "normal_mean", "anomaly_mean", "normal_std", "anomaly_std",
            "cohens_d", "kl_div",
        ])
        writer.writeheader()
        writer.writerows(all_stats)
    print(f"\n{'='*60}")
    print(f"Stats CSV saved: {csv_path}")
    print(f"Total rows: {len(all_stats)}")
    print("Done!")


if __name__ == "__main__":
    main()
