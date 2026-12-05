"""Exp0: Visualize normal vs anomaly deviation in hierarchical residual space.

This visualization comes BEFORE HRS in the paper narrative. It shows that
normalized hierarchical residuals already separate normal from anomaly patches,
motivating the use of residual direction as an anomaly-sensitive representation.

For each representative class, produces:
  - nn_dist_{class}.png       : 1-NN distance distributions (3 pairs + multi)
  - scatter_2d_{class}.png    : 2D PCA scatter of normalized residuals (viz only)
  - exp0_stats.csv            : separation statistics
"""
import os
import sys
import csv
import glob

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

CWD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CWD)

from dinov2_vad import (
    DINOv2FeatureExtractor,
    load_images_direct_448,
    expand_reference_images,
)

DATA_ROOT = "/data2/zhangheyao/test_auro/data/mvtec"
TEST_CLASSES = ["carpet", "screw", "metal_nut"]
LAYERS = [3, 6, 9, 12]
DIFF_PAIRS = [(3, 6), (6, 9), (9, 12)]
PAIR_NAMES = ["F3-F6", "F6-F9", "F9-F12"]
INPUT_SIZE = 448
K_SHOT = 1
SEED = 0


def get_ref_paths(cls, k_shot, seed):
    folder = f"{DATA_ROOT}/{cls}/train/good"
    all_paths = sorted(glob.glob(f"{folder}/*.png"))
    n = len(all_paths)
    start = seed % max(1, n - 8 + 1)
    return all_paths[start:start + k_shot]


def get_test_paths(cls):
    ext = ".png"
    test_dir = f"{DATA_ROOT}/{cls}/test"
    gt_dir = f"{DATA_ROOT}/{cls}/ground_truth"
    img_paths, gt_paths, labels = [], [], []
    for subdir in sorted(os.listdir(test_dir)):
        sub_path = f"{test_dir}/{subdir}"
        if not os.path.isdir(sub_path):
            continue
        imgs = sorted(glob.glob(f"{sub_path}/*{ext}"))
        for img in imgs:
            img_paths.append(img)
            if subdir == "good":
                gt_paths.append(None)
                labels.append(0)
            else:
                base = os.path.basename(img)[:-len(ext)]
                gt = f"{gt_dir}/{subdir}/{base}_mask.png"
                gt_paths.append(gt if os.path.exists(gt) else None)
                labels.append(1)
    return img_paths, gt_paths, labels


def load_gt_mask(gt_path, grid_h, grid_w):
    import cv2
    if gt_path is None:
        return np.zeros((grid_h, grid_w), dtype=np.uint8)
    mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
    mask[mask > 0] = 1
    return mask


def compute_1nn_distance(query, memory_bank, chunk=2048):
    """Cosine 1-NN distance: (1 - max_cos_sim) / 2."""
    query = F.normalize(query.float(), dim=-1)
    scores = torch.empty(query.shape[0], dtype=torch.float32, device=query.device)
    for start in range(0, query.shape[0], chunk):
        end = min(start + chunk, query.shape[0])
        sim = query[start:end] @ memory_bank.t()
        scores[start:end] = (1.0 - sim.max(dim=-1).values) / 2.0
    return scores


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA as SKPCA

    device = "cuda"
    extractor = DINOv2FeatureExtractor(
        model_name="dinov2_vitb14",
        input_size=INPUT_SIZE,
        layer=LAYERS,
        device=device,
    )

    out_dir = os.path.join(CWD, "exp0_residual_deviation")
    os.makedirs(out_dir, exist_ok=True)
    all_stats = []

    for cls in TEST_CLASSES:
        print(f"\n{'='*60}\nProcessing: {cls}\n{'='*60}")

        # 1. Build residual memory banks from normal reference
        ref_paths = get_ref_paths(cls, K_SHOT, SEED)
        ref_images = load_images_direct_448(ref_paths, input_size=INPUT_SIZE, device=device)
        expanded = expand_reference_images(ref_images, augment=True, augment_mode="rotate8")

        with torch.inference_mode():
            ref_feats, _ = extractor.extract_patch_tokens(expanded)

        layer_pos = {l: i for i, l in enumerate(extractor.layers)}
        memory_banks = {}
        for pi, (lo, hi) in enumerate(DIFF_PAIRS):
            f_lo = ref_feats[layer_pos[lo]]
            f_hi = ref_feats[layer_pos[hi]]
            diff = F.normalize((f_lo - f_hi).float(), dim=-1)
            b, h, w, c = diff.shape
            memory_banks[pi] = F.normalize(diff.reshape(-1, c), dim=-1).contiguous()
            print(f"  {PAIR_NAMES[pi]} memory: {memory_banks[pi].shape}")

        # 2. Extract test features and compute per-patch residuals + 1-NN distances
        test_paths, gt_paths, labels = get_test_paths(cls)
        grid_h, grid_w = 32, 32

        # Collect per-pair: residuals (subsampled for PCA viz), 1-NN distances (all patches)
        pair_viz_residuals = {pi: [] for pi in range(3)}  # subsampled for scatter
        pair_viz_labels = {pi: [] for pi in range(3)}
        pair_all_distances = {pi: [] for pi in range(3)}   # all patches for histogram
        pair_all_labels = {pi: [] for pi in range(3)}

        batch_size = 8
        for batch_start in tqdm(range(0, len(test_paths), batch_size), desc=f"Extracting {cls}"):
            batch_end = min(batch_start + batch_size, len(test_paths))
            batch_paths = test_paths[batch_start:batch_end]
            batch_gts = gt_paths[batch_start:batch_end]

            imgs = load_images_direct_448(batch_paths, input_size=INPUT_SIZE, device=device)
            with torch.inference_mode():
                feats, _ = extractor.extract_patch_tokens(imgs)

            b = imgs.shape[0]
            pair_dists = []
            for pi, (lo, hi) in enumerate(DIFF_PAIRS):
                f_lo = feats[layer_pos[lo]]
                f_hi = feats[layer_pos[hi]]
                diff = F.normalize((f_lo - f_hi).float(), dim=-1)
                bb, hh, ww, cc = diff.shape
                flat = diff.reshape(bb, hh * ww, cc)

                # 1-NN distance for all patches
                dists = compute_1nn_distance(flat.reshape(-1, cc), memory_banks[pi])
                dists = dists.reshape(bb, hh * ww)

                for i in range(b):
                    gt_mask = load_gt_mask(batch_gts[i], grid_h, grid_w)
                    is_anom = gt_mask.flatten().astype(bool)

                    # All-patch distances for histogram
                    pair_all_distances[pi].append(dists[i].cpu().numpy())
                    pair_all_labels[pi].append(is_anom)

                    # Subsampled residuals for PCA scatter: all anomaly + 2000 normal
                    patch_res = flat[i].cpu()
                    anom_idx = np.where(is_anom)[0]
                    normal_idx = np.where(~is_anom)[0]
                    n_sample = min(len(normal_idx), 2000)
                    if n_sample > 0:
                        perm = np.random.RandomState(42).permutation(len(normal_idx))[:n_sample]
                        normal_idx = normal_idx[perm]
                    sel_idx = np.concatenate([anom_idx, normal_idx])
                    pair_viz_residuals[pi].append(patch_res[sel_idx])
                    pair_viz_labels[pi].append(np.concatenate([
                        np.ones(len(anom_idx), dtype=bool),
                        np.zeros(len(normal_idx), dtype=bool)
                    ]))

                pair_dists.append(dists.reshape(bb, 1, hh, ww))

        # --- Figure 1: 1-NN distance distributions ---
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
        for pi in range(3):
            ax = axes[pi]
            dists = np.concatenate(pair_all_distances[pi])
            labels_arr = np.concatenate(pair_all_labels[pi])
            normal_d = dists[~labels_arr]
            anomaly_d = dists[labels_arr]

            bins = np.linspace(dists.min(), np.percentile(dists, 99), 60)
            ax.hist(normal_d, bins=bins, alpha=0.5, color="steelblue",
                    label=f"Normal (n={len(normal_d)})", density=True)
            ax.hist(anomaly_d, bins=bins, alpha=0.5, color="crimson",
                    label=f"Anomaly (n={len(anomaly_d)})", density=True)

            # SNR
            n_p95 = np.percentile(normal_d, 95)
            a_mean = anomaly_d.mean()
            snr = a_mean / (n_p95 + 1e-8)
            ax.set_title(f"{PAIR_NAMES[pi]}  SNR={snr:.3f}", fontsize=12)
            ax.set_xlabel("1-NN cosine distance")
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)

            all_stats.append({
                "class": cls, "pair": PAIR_NAMES[pi],
                "n_normal": len(normal_d), "n_anomaly": len(anomaly_d),
                "normal_mean": round(normal_d.mean(), 6),
                "anomaly_mean": round(a_mean, 6),
                "normal_p95": round(n_p95, 6),
                "snr": round(snr, 4),
            })

        # Multi column
        ax = axes[3]
        all_dists_list = [np.concatenate(pair_all_distances[pi]) for pi in range(3)]
        multi_d = np.mean(all_dists_list, axis=0)
        labels_arr = np.concatenate(pair_all_labels[0])
        normal_d = multi_d[~labels_arr]
        anomaly_d = multi_d[labels_arr]
        bins = np.linspace(multi_d.min(), np.percentile(multi_d, 99), 60)
        ax.hist(normal_d, bins=bins, alpha=0.5, color="steelblue",
                label=f"Normal (n={len(normal_d)})", density=True)
        ax.hist(anomaly_d, bins=bins, alpha=0.5, color="crimson",
                label=f"Anomaly (n={len(anomaly_d)})", density=True)
        n_p95 = np.percentile(normal_d, 95)
        snr = anomaly_d.mean() / (n_p95 + 1e-8)
        ax.set_title(f"Multi-Diff  SNR={snr:.3f}", fontsize=12)
        ax.set_xlabel("1-NN cosine distance (3-pair avg)")
        ax.legend(fontsize=8)
        all_stats.append({
            "class": cls, "pair": "multi",
            "n_normal": len(normal_d), "n_anomaly": len(anomaly_d),
            "normal_mean": round(normal_d.mean(), 6),
            "anomaly_mean": round(anomaly_d.mean(), 6),
            "normal_p95": round(n_p95, 6),
            "snr": round(snr, 4),
        })

        fig.suptitle(f"1-NN Distance Distributions: {cls}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"nn_dist_{cls}.png"), dpi=200)
        plt.close()

        # --- Figure 2: 2D PCA scatter of normalized residuals ---
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        for pi in range(3):
            ax = axes[pi]
            residuals = torch.cat(pair_viz_residuals[pi], dim=0).numpy()
            stored_labels = np.concatenate(pair_viz_labels[pi])

            # PCA for visualization (fit on normal only)
            normal_mask = ~stored_labels
            if normal_mask.sum() > 10 and stored_labels.sum() > 0:
                pca = SKPCA(n_components=2, random_state=42)
                pca.fit(residuals[normal_mask])
                proj = pca.transform(residuals)

                ax.scatter(proj[normal_mask, 0], proj[normal_mask, 1],
                          c="steelblue", s=3, alpha=0.15, label=f"Normal")
                ax.scatter(proj[stored_labels, 0], proj[stored_labels, 1],
                          c="crimson", s=8, alpha=0.6, label=f"Anomaly")
                ax.set_title(f"{PAIR_NAMES[pi]}", fontsize=12)
            else:
                ax.set_title(f"{PAIR_NAMES[pi]} (insufficient data)")
            ax.set_xlabel("PC1 (viz only)")
            ax.set_ylabel("PC2")
            ax.legend(fontsize=9, markerscale=4)

        fig.suptitle(f"Normalized Residual Direction: {cls}\n"
                     f"(PCA fitted on normal patches, for visualization only)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"scatter_2d_{cls}.png"), dpi=200)
        plt.close()

        print(f"  Figures saved to {out_dir}/")

    # Save CSV
    csv_path = os.path.join(out_dir, "exp0_stats.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "class", "pair", "n_normal", "n_anomaly",
            "normal_mean", "anomaly_mean", "normal_p95", "snr",
        ])
        writer.writeheader()
        writer.writerows(all_stats)
    print(f"\nCSV: {csv_path}")
    print("Done!")


if __name__ == "__main__":
    main()
