"""Generate normal-only 3D subspace figure for carpet."""
import os
import sys
import glob

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import numpy as np
import torch
import cv2
from tqdm import tqdm

CWD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CWD)

from dinov2_vad import (
    DINOv2FeatureExtractor,
    load_images_direct_448,
)
from hierarchical_residual_subspace import (
    build_joint_hierarchical_residual_descriptor,
    fit_hierarchical_residual_subspace,
)

DATA_ROOT = "/data2/zhangheyao/test_auro/data/mvtec"
LAYERS = [3, 6, 9, 12]
DIFF_PAIRS = [([3], [6]), ([6], [9]), ([9], [12])]
INPUT_SIZE = 448
K_SHOT = 1
SEED = 0
CLS = "carpet"


def get_ref_paths(cls, k_shot, seed):
    folder = f"{DATA_ROOT}/{cls}/train/good"
    all_paths = sorted(glob.glob(f"{folder}/*.png"))
    n = len(all_paths)
    K_MAX = 8
    start = seed % max(1, n - K_MAX + 1)
    return all_paths[start:start + k_shot]


def get_test_paths(cls):
    test_dir = f"{DATA_ROOT}/{cls}/test"
    gt_dir = f"{DATA_ROOT}/{cls}/ground_truth"
    img_paths, gt_paths, labels = [], [], []
    for subdir in sorted(os.listdir(test_dir)):
        sub_path = f"{test_dir}/{subdir}"
        if not os.path.isdir(sub_path):
            continue
        imgs = sorted(glob.glob(f"{sub_path}/*.png"))
        for img in imgs:
            img_paths.append(img)
            if subdir == "good":
                gt_paths.append(None)
                labels.append(0)
            else:
                base = os.path.basename(img)[:-4]
                gt = f"{gt_dir}/{subdir}/{base}_mask.png"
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

    # 1. Build HRS model
    ref_paths = get_ref_paths(CLS, K_SHOT, SEED)
    ref_images = load_images_direct_448(ref_paths, input_size=INPUT_SIZE, device=device)
    hrs_model = fit_hierarchical_residual_subspace(
        extractor, ref_images, DIFF_PAIRS,
        augment_mode="rotate8", explained_variance=0.99, batch_size=8,
    )
    print(f"HRS: rank={hrs_model.rank}/{hrs_model.dimension}")

    # 2. Extract descriptors for all test patches
    test_paths, gt_paths, labels = get_test_paths(CLS)
    grid_h, grid_w = 32, 32

    all_pc1, all_pc2, all_q, all_is_anomaly = [], [], [], []

    for batch_start in tqdm(range(0, len(test_paths), 8), desc=f"Extracting {CLS}"):
        batch_end = min(batch_start + 8, len(test_paths))
        batch_paths = test_paths[batch_start:batch_end]
        batch_gts = gt_paths[batch_start:batch_end]

        img_tensor = load_images_direct_448(batch_paths, input_size=INPUT_SIZE, device=device)
        patch_features, _ = extractor.extract_patch_tokens(img_tensor)

        descriptor = build_joint_hierarchical_residual_descriptor(
            patch_features, extractor.layers, DIFF_PAIRS,
        )
        b, h, w, c = descriptor.shape
        flat = descriptor.reshape(b, h * w, c)

        mean = hrs_model.mean.to(device)
        basis = hrs_model.basis.to(device)
        centered = flat - mean
        coefficients = centered @ basis

        reconstruction = coefficients @ basis.t()
        residual = (centered - reconstruction).square().sum(dim=-1)

        q_median = hrs_model.score_median.to(device)
        q_scale = hrs_model.score_scale.to(device)
        q_calibrated = (residual - q_median) / q_scale.clamp_min(1e-8)

        for i in range(b):
            gt_mask = load_gt_mask(batch_gts[i], grid_h, grid_w)
            patch_labels = gt_mask.flatten()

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
    n_normal = normal_mask.sum()
    print(f"Normal patches: {n_normal}")

    # 3. Plot normal-only 3D figure
    fig = plt.figure(figsize=(10, 8))
    ax3d = fig.add_subplot(111, projection="3d")

    n_show = min(n_normal, 10000)
    normal_idx = np.random.choice(n_normal, n_show, replace=False)

    q_normal = all_q[normal_mask]
    q_min = q_normal[normal_idx].min()
    q_max = np.percentile(q_normal[normal_idx], 95)
    sc = ax3d.scatter(
        all_pc1[normal_mask][normal_idx],
        all_pc2[normal_mask][normal_idx],
        q_normal[normal_idx],
        c=q_normal[normal_idx], cmap="Blues", s=4, alpha=0.6,
        vmin=q_min, vmax=q_max,
    )

    ax3d.set_xlabel("PC1")
    ax3d.set_ylabel("PC2")
    ax3d.set_zlabel("Q-statistic (calibrated)")
    ax3d.set_title(f"HRS Subspace 3D (Normal Only): {CLS}", fontsize=13)
    plt.colorbar(sc, label="Q-statistic", shrink=0.6, pad=0.1)
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"pca_3d_{CLS}_normal_only.png")
    fig.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
