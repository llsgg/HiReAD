"""Exp3: Visualize normal vs anomaly patches in HRS subspace.

Produces SubspaceAD-style figures showing that anomaly patches deviate
from the normal PCA subspace fitted on hierarchical residual descriptors.

Outputs (per class):
  - pca_2d_{class}.png        : PC1 vs PC2 scatter, normal=blue / anomaly=red
  - pca_3d_{class}.png        : PC1 vs PC2 vs Q-statistic 3D scatter
  - pca_2d_qcolor_{class}.png : PC1 vs PC2 with Q-statistic as color
  - exp3_subspace_stats.csv   : separation statistics
"""
import os
import sys
import csv
import glob

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm

CWD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CWD)

from dinov2_vad import (
    DINOv2FeatureExtractor,
    load_images_direct_448,
    expand_reference_images,
    build_memory_bank,
    build_multi_diff_memory_banks,
)
from hierarchical_residual_subspace import (
    build_joint_hierarchical_residual_descriptor,
    fit_hierarchical_residual_subspace,
)

DATA_ROOTS = {
    "mvtec": "/data2/zhangheyao/test_auro/data/mvtec",
    "visa": "/data2/zhangheyao/test_auro/data/VisA_pytorch/1cls",
}
IMG_EXTS = {"mvtec": ".png", "visa": ".JPG"}
MASK_SUFFIX = {"mvtec": "_mask.png", "visa": ".png"}

# Representative classes: carpet (strongest d=1.45), screw (hardest), metal_nut (structural)
TEST_CONFIGS = [
    ("mvtec", "carpet"),
    ("mvtec", "screw"),
    ("mvtec", "metal_nut"),
]

LAYERS = [3, 6, 9, 12]
DIFF_PAIRS = [([3], [6]), ([6], [9]), ([9], [12])]
INPUT_SIZE = 448
K_SHOT = 1
SEED = 0


def get_ref_paths(dataset, cls, k_shot, seed):
    import glob
    ext = IMG_EXTS[dataset]
    folder = f"{DATA_ROOTS[dataset]}/{cls}/train/good"
    all_paths = sorted(glob.glob(f"{folder}/*{ext}"))
    n = len(all_paths)
    K_MAX = 8
    start = seed % max(1, n - K_MAX + 1)
    return all_paths[start:start + k_shot]


def get_test_paths(dataset, cls):
    ext = IMG_EXTS[dataset]
    mask_suffix = MASK_SUFFIX[dataset]
    test_dir = f"{DATA_ROOTS[dataset]}/{cls}/test"
    gt_dir = f"{DATA_ROOTS[dataset]}/{cls}/ground_truth"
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
                gt = f"{gt_dir}/{subdir}/{base}{mask_suffix}"
                gt_paths.append(gt if os.path.exists(gt) else None)
                labels.append(1)
    return img_paths, gt_paths, labels


def load_gt_mask(gt_path, grid_h, grid_w):
    if gt_path is None:
        return np.zeros((grid_h, grid_w), dtype=np.uint8)
    mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
    mask[mask > 0] = 1
    return mask


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    device = "cuda"
    extractor = DINOv2FeatureExtractor(
        model_name="dinov2_vitb14",
        input_size=INPUT_SIZE,
        layer=LAYERS,
        device=device,
    )

    out_dir = os.path.join(CWD, "exp3_subspace_viz")
    os.makedirs(out_dir, exist_ok=True)

    all_stats = []

    for dataset, cls in TEST_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Processing: {dataset}/{cls}")
        print(f"{'='*60}")

        # 1. Build HRS model from normal reference
        ref_paths = get_ref_paths(dataset, cls, K_SHOT, SEED)
        ref_images = load_images_direct_448(ref_paths, input_size=INPUT_SIZE, device=device)

        hrs_model = fit_hierarchical_residual_subspace(
            extractor,
            ref_images,
            DIFF_PAIRS,
            augment_mode="rotate8",
            explained_variance=0.99,
            batch_size=8,
        )
        print(f"  HRS: rank={hrs_model.rank}/{hrs_model.dimension}, "
              f"retained={hrs_model.variance_ratio:.5f}")

        # 2. Extract descriptors for all test patches
        test_paths, gt_paths, labels = get_test_paths(dataset, cls)
        grid_h, grid_w = 32, 32  # 448/14

        all_pc1 = []
        all_pc2 = []
        all_q = []
        all_is_anomaly = []

        batch_size = 8
        for batch_start in tqdm(range(0, len(test_paths), batch_size), desc=f"Extracting {cls}"):
            batch_end = min(batch_start + batch_size, len(test_paths))
            batch_paths = test_paths[batch_start:batch_end]
            batch_gts = gt_paths[batch_start:batch_end]
            batch_labels = labels[batch_start:batch_end]

            img_tensor = load_images_direct_448(batch_paths, input_size=INPUT_SIZE, device=device)
            patch_features, _ = extractor.extract_patch_tokens(img_tensor)

            # Build HRS descriptor
            descriptor = build_joint_hierarchical_residual_descriptor(
                patch_features,
                extractor.layers,
                DIFF_PAIRS,
            )
            b, h, w, c = descriptor.shape
            flat = descriptor.reshape(b, h * w, c)  # [B, 1024, 2304]

            # Project onto PCA basis
            mean = hrs_model.mean.to(device)
            basis = hrs_model.basis.to(device)
            centered = flat - mean
            coefficients = centered @ basis  # [B, 1024, rank]

            # Q-statistic (reconstruction residual)
            reconstruction = coefficients @ basis.t()
            residual = (centered - reconstruction).square().sum(dim=-1)  # [B, 1024]

            # Calibrate Q
            q_median = hrs_model.score_median.to(device)
            q_scale = hrs_model.score_scale.to(device)
            q_calibrated = (residual - q_median) / q_scale.clamp_min(1e-8)

            for i in range(b):
                # Get GT mask at patch resolution
                gt_mask = load_gt_mask(batch_gts[i], grid_h, grid_w)
                patch_labels = gt_mask.flatten()  # [1024], 0=normal, 1=anomaly

                pc1 = coefficients[i, :, 0].cpu().numpy()
                pc2 = coefficients[i, :, 1].cpu().numpy() if coefficients.shape[-1] > 1 else np.zeros_like(pc1)
                q_vals = q_calibrated[i].cpu().numpy()
                is_anom = patch_labels.astype(bool)

                all_pc1.extend(pc1.tolist())
                all_pc2.extend(pc2.tolist())
                all_q.extend(q_vals.tolist())
                all_is_anomaly.extend(is_anom.tolist())

        all_pc1 = np.array(all_pc1)
        all_pc2 = np.array(all_pc2)
        all_q = np.array(all_q)
        all_is_anomaly = np.array(all_is_anomaly)

        normal_mask = ~all_is_anomaly
        anomaly_mask = all_is_anomaly

        n_normal = normal_mask.sum()
        n_anomaly = anomaly_mask.sum()
        print(f"  Patches: {n_normal} normal, {n_anomaly} anomaly")

        # Compute separation statistics
        q_normal = all_q[normal_mask]
        q_anomaly = all_q[anomaly_mask]
        q_normal_p95 = np.percentile(q_normal, 95)
        q_anomaly_mean = q_anomaly.mean()
        snr = q_anomaly_mean / (q_normal_p95 + 1e-8)

        # Cohen's d on Q-statistic
        pooled_std = np.sqrt(
            (q_normal.var() * len(q_normal) + q_anomaly.var() * len(q_anomaly))
            / (len(q_normal) + len(q_anomaly))
        )
        cohens_d = (q_anomaly.mean() - q_normal.mean()) / (pooled_std + 1e-8)

        print(f"  Q-stat: normal μ={q_normal.mean():.3f}, anomaly μ={q_anomaly.mean():.3f}")
        print(f"  Cohen's d (Q) = {cohens_d:.3f}, SNR = {snr:.3f}")

        all_stats.append({
            "dataset": dataset,
            "class": cls,
            "n_normal": n_normal,
            "n_anomaly": n_anomaly,
            "q_normal_mean": round(q_normal.mean(), 4),
            "q_anomaly_mean": round(q_anomaly.mean(), 4),
            "q_normal_p95": round(q_normal_p95, 4),
            "cohens_d": round(cohens_d, 4),
            "snr": round(snr, 4),
            "hrs_rank": hrs_model.rank,
        })

        # --- Figure 1: 2D scatter PC1 vs PC2 ---
        fig, ax = plt.subplots(figsize=(8, 6))
        # Subsample normal for visibility
        n_show = min(n_normal, 10000)
        normal_idx = np.random.choice(n_normal, n_show, replace=False)
        ax.scatter(
            all_pc1[normal_mask][normal_idx],
            all_pc2[normal_mask][normal_idx],
            c="steelblue", s=3, alpha=0.15, label=f"Normal (n={n_normal})"
        )
        ax.scatter(
            all_pc1[anomaly_mask], all_pc2[anomaly_mask],
            c="crimson", s=8, alpha=0.6, label=f"Anomaly (n={n_anomaly})"
        )
        ax.set_xlabel(f"PC1 (largest variance direction)")
        ax.set_ylabel(f"PC2")
        ax.set_title(f"HRS Subspace: {cls} (Cohen's d={cohens_d:.2f})", fontsize=13)
        ax.legend(fontsize=9, markerscale=4)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"pca_2d_{cls}.png"), dpi=200)
        plt.close()

        # --- Figure 2: 3D scatter PC1 vs PC2 vs Q-statistic ---
        fig = plt.figure(figsize=(10, 8))
        ax3d = fig.add_subplot(111, projection="3d")
        ax3d.scatter(
            all_pc1[normal_mask][normal_idx],
            all_pc2[normal_mask][normal_idx],
            q_normal[normal_idx],
            c="steelblue", s=2, alpha=0.1, label=f"Normal"
        )
        ax3d.scatter(
            all_pc1[anomaly_mask], all_pc2[anomaly_mask],
            q_anomaly,
            c="crimson", s=8, alpha=0.6, label=f"Anomaly"
        )
        ax3d.set_xlabel("PC1")
        ax3d.set_ylabel("PC2")
        ax3d.set_zlabel("Q-statistic (calibrated)")
        ax3d.set_title(f"HRS Subspace 3D: {cls}", fontsize=13)
        ax3d.legend(fontsize=9, markerscale=4)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"pca_3d_{cls}.png"), dpi=200)
        plt.close()

        # --- Figure 3: 2D scatter with Q as color ---
        fig, ax = plt.subplots(figsize=(8, 6))
        # Normal patches: colored by Q
        sc1 = ax.scatter(
            all_pc1[normal_mask][normal_idx],
            all_pc2[normal_mask][normal_idx],
            c=q_normal[normal_idx], cmap="Blues", s=3, alpha=0.3,
            vmin=all_q.min(), vmax=np.percentile(all_q[anomaly_mask], 50)
        )
        # Anomaly patches: red, sized by Q
        ax.scatter(
            all_pc1[anomaly_mask], all_pc2[anomaly_mask],
            c="red", s=q_anomaly / max(q_anomaly.max(), 1e-8) * 30 + 5,
            alpha=0.7, edgecolors="darkred", linewidths=0.3,
            label=f"Anomaly (n={n_anomaly})"
        )
        plt.colorbar(sc1, label="Q-statistic (normal patches)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"HRS Q-statistic Map: {cls}", fontsize=13)
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"pca_2d_qcolor_{cls}.png"), dpi=200)
        plt.close()

        # --- Figure 4: Q-statistic histogram (normal vs anomaly) ---
        fig, ax = plt.subplots(figsize=(8, 5))
        bins = np.linspace(all_q.min(), np.percentile(all_q, 99), 80)
        ax.hist(q_normal, bins=bins, alpha=0.6, color="steelblue",
                label=f"Normal (n={n_normal})", density=True)
        ax.hist(q_anomaly, bins=bins, alpha=0.6, color="crimson",
                label=f"Anomaly (n={n_anomaly})", density=True)
        ax.axvline(q_normal_p95, color="navy", linestyle="--", alpha=0.7,
                   label=f"Normal p95={q_normal_p95:.2f}")
        ax.set_xlabel("Calibrated Q-statistic")
        ax.set_ylabel("Density")
        ax.set_title(f"HRS Q-statistic Distribution: {cls} "
                     f"(d={cohens_d:.2f}, SNR={snr:.2f})", fontsize=13)
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"q_hist_{cls}.png"), dpi=200)
        plt.close()

        print(f"  Figures saved to {out_dir}/")

    # Save stats CSV
    csv_path = os.path.join(out_dir, "exp3_subspace_stats.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "class", "n_normal", "n_anomaly",
            "q_normal_mean", "q_anomaly_mean", "q_normal_p95",
            "cohens_d", "snr", "hrs_rank",
        ])
        writer.writeheader()
        writer.writerows(all_stats)
    print(f"\nStats CSV: {csv_path}")
    print("Done!")


if __name__ == "__main__":
    main()
