"""Compose multi-row figure panels for paper.

Row 1: 1-NN distance distributions (carpet | screw | metal_nut)
Row 2: 3D subspace visualization    (carpet | screw | metal_nut)
Row 3: Q-statistic histogram         (carpet | screw | metal_nut)

Each row is a single figure file, 3 columns.
"""
import os
import sys

CWD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CWD)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
import numpy as np
import csv
import torch
import torch.nn.functional as F
import glob

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from dinov2_vad import (
    DINOv2FeatureExtractor,
    load_images_direct_448,
    expand_reference_images,
)
from hierarchical_residual_subspace import (
    build_joint_hierarchical_residual_descriptor,
    fit_hierarchical_residual_subspace,
)

DATA_ROOT = "/data2/zhangheyao/test_auro/data/mvtec"
CLASSES = ["carpet", "screw", "metal_nut"]
LAYERS = [3, 6, 9, 12]
DIFF_PAIRS = [([3], [6]), ([6], [9]), ([9], [12])]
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
    query = F.normalize(query.float(), dim=-1)
    scores = torch.empty(query.shape[0], dtype=torch.float32, device=query.device)
    for start in range(0, query.shape[0], chunk):
        end = min(start + chunk, query.shape[0])
        sim = query[start:end] @ memory_bank.t()
        scores[start:end] = (1.0 - sim.max(dim=-1).values) / 2.0
    return scores


def collect_class_data(extractor, cls):
    """Collect 1-NN distances, HRS projections, and Q-statistics for one class."""
    device = extractor.device

    # Build memory banks
    ref_paths = get_ref_paths(cls, K_SHOT, SEED)
    ref_images = load_images_direct_448(ref_paths, input_size=INPUT_SIZE, device=device)
    expanded = expand_reference_images(ref_images, augment=True, augment_mode="rotate8")

    with torch.inference_mode():
        ref_feats, _ = extractor.extract_patch_tokens(expanded)

    layer_pos = {l: i for i, l in enumerate(extractor.layers)}
    diff_memory_banks = {}
    for pi, (lo, hi) in enumerate(DIFF_PAIRS):
        f_lo = ref_feats[layer_pos[lo[0]]]
        f_hi = ref_feats[layer_pos[hi[0]]]
        diff = F.normalize((f_lo - f_hi).float(), dim=-1)
        b, h, w, c = diff.shape
        diff_memory_banks[pi] = F.normalize(diff.reshape(-1, c), dim=-1).contiguous()

    # Fit HRS
    hrs_model = fit_hierarchical_residual_subspace(
        extractor, ref_images, DIFF_PAIRS,
        augment_mode="rotate8", explained_variance=0.99, batch_size=8,
    )

    # Extract test data
    test_paths, gt_paths, labels = get_test_paths(cls)
    grid_h, grid_w = 32, 32

    pair_distances = {pi: [] for pi in range(3)}
    pair_labels = {pi: [] for pi in range(3)}
    all_pc1 = []
    all_pc2 = []
    all_q = []
    all_is_anom = []

    batch_size = 8
    for bs in range(0, len(test_paths), batch_size):
        be = min(bs + batch_size, len(test_paths))
        batch_paths = test_paths[bs:be]
        batch_gts = gt_paths[bs:be]
        imgs = load_images_direct_448(batch_paths, input_size=INPUT_SIZE, device=device)

        with torch.inference_mode():
            feats, _ = extractor.extract_patch_tokens(imgs)

        b = imgs.shape[0]
        batch_pair_dists = []
        for pi, (lo, hi) in enumerate(DIFF_PAIRS):
            f_lo = feats[layer_pos[lo[0]]]
            f_hi = feats[layer_pos[hi[0]]]
            diff = F.normalize((f_lo - f_hi).float(), dim=-1)
            bb, hh, ww, cc = diff.shape
            flat = diff.reshape(bb, hh * ww, cc)
            dists = compute_1nn_distance(flat.reshape(-1, cc), diff_memory_banks[pi])
            dists = dists.reshape(bb, hh * ww)
            for i in range(b):
                gt_mask = load_gt_mask(batch_gts[i], grid_h, grid_w)
                is_anom = gt_mask.flatten().astype(bool)
                pair_distances[pi].append(dists[i].cpu().numpy())
                pair_labels[pi].append(is_anom)
            batch_pair_dists.append(dists.reshape(bb, 1, hh, ww))

        # HRS descriptor
        descriptor = build_joint_hierarchical_residual_descriptor(
            feats, extractor.layers, DIFF_PAIRS,
        )
        bb, hh, ww, cc = descriptor.shape
        flat = descriptor.reshape(bb, hh * ww, cc)
        mean = hrs_model.mean.to(device)
        basis = hrs_model.basis.to(device)
        centered = flat - mean
        coefficients = centered @ basis
        reconstruction = coefficients @ basis.t()
        residual = (centered - reconstruction).square().sum(dim=-1)
        q_median = hrs_model.score_median.to(device)
        q_scale = hrs_model.score_scale.to(device)
        q_cal = (residual - q_median) / q_scale.clamp_min(1e-8)

        for i in range(b):
            gt_mask = load_gt_mask(batch_gts[i], grid_h, grid_w)
            is_anom = gt_mask.flatten().astype(bool)
            all_pc1.append(coefficients[i, :, 0].cpu().numpy())
            all_pc2.append(coefficients[i, :, 1].cpu().numpy() if coefficients.shape[-1] > 1 else np.zeros(1024))
            all_q.append(q_cal[i].cpu().numpy())
            all_is_anom.append(is_anom)

    # Aggregate
    result = {
        "nn_dists": {},
        "nn_labels": {},
        "pc1": np.concatenate(all_pc1),
        "pc2": np.concatenate(all_pc2),
        "q": np.concatenate(all_q),
        "is_anom": np.concatenate(all_is_anom),
        "hrs_rank": hrs_model.rank,
    }
    multi_dists = []
    for pi in range(3):
        d = np.concatenate(pair_distances[pi])
        l = np.concatenate(pair_labels[pi])
        result["nn_dists"][pi] = d
        result["nn_labels"][pi] = l
        multi_dists.append(d)
    result["multi_dists"] = np.mean(multi_dists, axis=0)
    result["multi_labels"] = np.concatenate(pair_labels[0])

    # Cohen's d on Q
    q_normal = result["q"][~result["is_anom"]]
    q_anomaly = result["q"][result["is_anom"]]
    pooled_std = np.sqrt(
        (q_normal.var() * len(q_normal) + q_anomaly.var() * len(q_anomaly))
        / (len(q_normal) + len(q_anomaly))
    )
    result["cohens_d"] = (q_anomaly.mean() - q_normal.mean()) / (pooled_std + 1e-8)
    result["q_normal"] = q_normal
    result["q_anomaly"] = q_anomaly

    return result


def main():
    device = "cuda"
    extractor = DINOv2FeatureExtractor(
        model_name="dinov2_vitb14", input_size=INPUT_SIZE,
        layer=LAYERS, device=device,
    )

    out_dir = os.path.join(CWD, "paper_figures")
    os.makedirs(out_dir, exist_ok=True)

    # Collect data for all classes
    all_data = {}
    for cls in CLASSES:
        print(f"\n{'='*60}\nProcessing: {cls}\n{'='*60}")
        all_data[cls] = collect_class_data(extractor, cls)

    # ================================================================
    # Figure 1: 1-NN distance distributions (3 columns × 4 rows)
    # ================================================================
    fig, axes = plt.subplots(4, 3, figsize=(13, 13))
    for col, cls in enumerate(CLASSES):
        data = all_data[cls]
        configs = [
            ("F3-F6", data["nn_dists"][0], data["nn_labels"][0]),
            ("F6-F9", data["nn_dists"][1], data["nn_labels"][1]),
            ("F9-F12", data["nn_dists"][2], data["nn_labels"][2]),
            ("Multi-Diff", data["multi_dists"], data["multi_labels"]),
        ]
        for row, (name, dists, labels_arr) in enumerate(configs):
            ax = axes[row, col]
            normal_d = dists[~labels_arr]
            anomaly_d = dists[labels_arr]
            bins = np.linspace(dists.min(), np.percentile(dists, 99), 50)
            ax.hist(normal_d, bins=bins, alpha=0.5, color="steelblue", density=True, label="Normal")
            ax.hist(anomaly_d, bins=bins, alpha=0.5, color="crimson", density=True, label="Anomaly")
            n_p95 = np.percentile(normal_d, 95)
            snr = anomaly_d.mean() / (n_p95 + 1e-8)
            if col == 0:
                ax.set_ylabel("Density", fontsize=9)
            if row == 0:
                ax.set_title(f"{cls}", fontsize=11, fontweight="bold")
            ax.set_title(f"{name}  SNR={snr:.2f}", fontsize=8)
            ax.tick_params(labelsize=7)
            if row == 3:
                ax.set_xlabel("1-NN cosine distance", fontsize=8)
            if col == 2 and row == 0:
                ax.legend(fontsize=6, loc="upper right")

    fig.suptitle("1-NN Distance Distributions of Hierarchical Residual Directions", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "fig_nn_dist_panel.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved fig_nn_dist_panel.png")

    # ================================================================
    # Figure 2: 3D subspace visualization (3 columns)
    # ================================================================
    fig = plt.figure(figsize=(14, 4.5))
    for col, cls in enumerate(CLASSES):
        data = all_data[cls]
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        normal_mask = ~data["is_anom"]
        anomaly_mask = data["is_anom"]
        n_show = min(normal_mask.sum(), 5000)
        normal_idx = np.random.choice(normal_mask.sum(), n_show, replace=False)
        pc1_n = data["pc1"][normal_mask][normal_idx]
        pc2_n = data["pc2"][normal_mask][normal_idx]
        q_n = data["q"][normal_mask][normal_idx]
        ax.scatter(pc1_n, pc2_n, q_n, c="steelblue", s=1.5, alpha=0.08)
        ax.scatter(
            data["pc1"][anomaly_mask], data["pc2"][anomaly_mask], data["q"][anomaly_mask],
            c="crimson", s=5, alpha=0.5,
        )
        ax.set_xlabel("PC1", fontsize=7, labelpad=1)
        ax.set_ylabel("PC2", fontsize=7, labelpad=1)
        ax.set_zlabel("Q-statistic", fontsize=7, labelpad=1)
        ax.set_title(f"{cls} (d={data['cohens_d']:.1f})", fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=6, pad=0)
        ax.view_init(elev=20, azim=135)

    fig.suptitle("HRS Subspace: Normal (blue) vs Anomaly (red) Patches", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_3d_subspace_panel.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved fig_3d_subspace_panel.png")

    # ================================================================
    # Figure 3: Q-statistic histograms (3 columns)
    # ================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for col, cls in enumerate(CLASSES):
        ax = axes[col]
        data = all_data[cls]
        q_n = data["q_normal"]
        q_a = data["q_anomaly"]
        bins = np.linspace(min(q_n.min(), q_a.min()), np.percentile(np.concatenate([q_n, q_a]), 99), 60)
        ax.hist(q_n, bins=bins, alpha=0.5, color="steelblue", density=True, label=f"Normal (n={len(q_n)})")
        ax.hist(q_a, bins=bins, alpha=0.5, color="crimson", density=True, label=f"Anomaly (n={len(q_a)})")
        p95 = np.percentile(q_n, 95)
        ax.axvline(p95, color="navy", linestyle="--", alpha=0.7, linewidth=1)
        ax.set_title(f"{cls}  (Cohen's d={data['cohens_d']:.2f})", fontsize=10)
        ax.set_xlabel("Calibrated Q-statistic", fontsize=8)
        if col == 0:
            ax.set_ylabel("Density", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)

    fig.suptitle("Q-statistic Distributions: Normal vs Anomaly", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_q_hist_panel.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved fig_q_hist_panel.png")

    print(f"\nAll figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
