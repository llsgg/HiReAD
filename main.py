"""Training-free DINOv2 VAD with Multi-Diff (HRM) and HRS residual subspace.

Usage:
    python main.py <gpu> <dataset> <k_shot> [seed] [alpha] --hrs
"""
import argparse
import os
import sys
import glob


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training-free DINOv2 Multi-Diff + HRM + HRS evaluation",
    )
    parser.add_argument("gpu", help="Physical GPU id exposed to this process")
    parser.add_argument("dataset", choices=("mvtec", "visa"))
    parser.add_argument("k_shot", type=int)
    parser.add_argument("seed", type=int, nargs="?", default=0)
    parser.add_argument("alpha", type=float, nargs="?", default=0.3)
    parser.add_argument(
        "--classes", default="",
        help="Comma-separated subset; empty evaluates every dataset class",
    )
    parser.add_argument("--augment-mode", default="rotate8",
                        choices=("flip", "rotate", "rotate8", "flip_rotate"))
    parser.add_argument("--test-batch-size", type=int, default=8)
    parser.add_argument(
        "--hrs", action="store_true",
        help="Fit PCA to the joint Multi-Diff hierarchical residual descriptor",
    )
    parser.add_argument("--hrs-variance", type=float, default=0.99)
    parser.add_argument(
        "--hrs-descriptor", default="direction", choices=("direction", "raw"),
        help="Normalized residual direction or raw magnitude-preserving residual",
    )
    parser.add_argument(
        "--hrs-score", default="q", choices=("q", "dual"),
        help="PCA residual Q statistic or calibrated Q/T2 dual statistic",
    )
    parser.add_argument("--hrs-t2-weight", type=float, default=0.5)
    parser.add_argument(
        "--hrs-fusion-alpha", type=float, default=None,
        help="HRS weight; default: 0.01 for MVTec and 0.05 for VisA",
    )
    parser.add_argument(
        "--hrs-pixel-only", action="store_true",
        help="Keep Multi-Diff image scores and fuse HRS only into pixel maps",
    )
    return parser.parse_args()


ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu

import numpy as np
import torch
import torch.nn.functional as F
import cv2

DATASET = ARGS.dataset
K_SHOT = ARGS.k_shot
SEED = ARGS.seed
ALPHA = ARGS.alpha
HRS_FUSION_ALPHA = (
    ARGS.hrs_fusion_alpha
    if ARGS.hrs_fusion_alpha is not None
    else (0.01 if DATASET == "mvtec" else 0.05)
)

CWD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CWD)

from dinov2_vad import (
    DINOv2FeatureExtractor,
    load_images_direct_448,
    build_memory_bank,
    build_multi_diff_memory_banks,
    compute_multi_diff_vad_map,
    compute_multi_diff_branch_maps,
    compute_multi_diff_branch_maps_from_features,
    expand_reference_images,
)
from hierarchical_residual_subspace import fit_hierarchical_residual_subspace
from scipy.ndimage import gaussian_filter
from utils.metrics import metric_cal_img
from utils.metrics_gpu import metric_cal_pix_gpu

# --- Config ---
LAYERS = [3, 6, 9, 12]
DIFF_PAIRS = [([3], [6]), ([6], [9]), ([9], [12])]
INPUT_SIZE = 448
GAUSSIAN_SIGMA = 4
RESOLUTION = 400
TEST_BATCH_SIZE = ARGS.test_batch_size

if not 0.0 <= HRS_FUSION_ALPHA <= 1.0:
    raise ValueError("--hrs-fusion-alpha must lie in [0,1]")

if DATASET == "mvtec":
    DATA_ROOT = "/data2/zhangheyao/test_auro/data/mvtec"
    CLASSES = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()
    IMG_EXT = ".png"
    MASK_SUFFIX = "_mask.png"
elif DATASET == "visa":
    DATA_ROOT = "/data2/zhangheyao/test_auro/data/VisA_pytorch/1cls"
    CLASSES = "candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum".split()
    IMG_EXT = ".JPG"
    MASK_SUFFIX = ".png"
else:
    raise ValueError(f"Unknown dataset: {DATASET}")

if ARGS.classes:
    requested = [item.strip() for item in ARGS.classes.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(CLASSES))
    if unknown:
        raise ValueError(f"Unknown {DATASET} classes: {unknown}")
    CLASSES = requested


def get_ref_paths(cls, k_shot, seed):
    """Nested reference image selection: sorted[seed : seed+k].

    Ensures k=2 includes k=1's image, k=4 includes k=2's images, etc.
    Uses a FIXED K_MAX for modulo so nesting is preserved across k values.
    """
    K_MAX = 8  # Maximum k-shot we'll ever use; ensures same modulo for all k ≤ K_MAX
    folder = f"{DATA_ROOT}/{cls}/train/good"
    all_paths = sorted(glob.glob(f"{folder}/*{IMG_EXT}"))
    n = len(all_paths)
    if k_shot == -1:
        return all_paths
    start = seed % max(1, n - K_MAX + 1)
    end = start + k_shot
    selected = all_paths[start:end]
    print(f"  [ref] {cls}: k={k_shot} seed={seed} indices=[{start}:{end}] of {n} -> {[os.path.basename(p) for p in selected]}")
    return selected


def get_test_paths(cls):
    """Get all test image paths, GT mask paths, and labels."""
    test_dir = f"{DATA_ROOT}/{cls}/test"
    gt_dir = f"{DATA_ROOT}/{cls}/ground_truth"
    img_paths, gt_paths, labels = [], [], []
    for subdir in sorted(os.listdir(test_dir)):
        sub_path = f"{test_dir}/{subdir}"
        if not os.path.isdir(sub_path):
            continue
        imgs = sorted(glob.glob(f"{sub_path}/*{IMG_EXT}"))
        for img in imgs:
            img_paths.append(img)
            if subdir == "good":
                gt_paths.append(None)
                labels.append(0)
            else:
                base = os.path.basename(img)[:-len(IMG_EXT)]
                gt = f"{gt_dir}/{subdir}/{base}{MASK_SUFFIX}"
                gt_paths.append(gt if os.path.exists(gt) else None)
                labels.append(1)
    return img_paths, gt_paths, labels


def mean_top1p(distances):
    """Mean of top 1% values."""
    d = np.asarray(distances).reshape(-1)
    k = max(1, int(len(d) * 0.01))
    return float(np.partition(d, len(d) - k)[-k:].mean())


def load_gt_mask(gt_path, target_shape):
    """Load GT mask, resize to target shape."""
    if gt_path is None:
        return np.zeros(target_shape, dtype=np.uint8)
    mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    mask[mask > 0] = 1
    return mask


def fit_baseline_normal_calibration(extractor, ref_images):
    """Estimate a robust normal tail scale without querying exact self tokens."""
    calibration_memory = build_memory_bank(
        extractor, ref_images, batch_size=8, augment=False,
    )
    calibration_diff = build_multi_diff_memory_banks(
        extractor, ref_images, DIFF_PAIRS, batch_size=8, augment=False,
    )
    expanded = expand_reference_images(
        ref_images, augment=True, augment_mode=ARGS.augment_mode,
    )
    views_per_reference = expanded.shape[0] // ref_images.shape[0]
    keep = [
        index for index in range(expanded.shape[0])
        if index % views_per_reference != 0
    ]
    calibration_images = expanded[keep] if keep else expanded
    maps = []
    for start in range(0, calibration_images.shape[0], TEST_BATCH_SIZE):
        maps.append(compute_multi_diff_vad_map(
            extractor,
            calibration_images[start:start + TEST_BATCH_SIZE],
            calibration_memory,
            calibration_diff,
            DIFF_PAIRS,
            topk=1,
            query_chunk_size=1024,
            diff_alpha=ALPHA,
        ).cpu())
    values = torch.cat(maps).float().reshape(-1)
    median = values.median().to(extractor.device)
    scale = (torch.quantile(values, 0.99) - median).clamp_min(1e-8).to(
        extractor.device,
    )
    return median, scale


def run_class(extractor, cls):
    """Run VAD for one class, return metrics dict."""
    device = extractor.device

    # 1. Build memory banks
    ref_paths = get_ref_paths(cls, K_SHOT, SEED)
    ref_images = load_images_direct_448(ref_paths, input_size=INPUT_SIZE, device=device)

    memory_banks = build_memory_bank(
        extractor, ref_images, batch_size=8,
        augment=True, augment_mode=ARGS.augment_mode,
    )
    diff_memory_banks = build_multi_diff_memory_banks(
        extractor, ref_images, DIFF_PAIRS, batch_size=8,
        augment=True, augment_mode=ARGS.augment_mode,
    )

    hrs_model = None
    baseline_calibration = None
    if ARGS.hrs:
        hrs_model = fit_hierarchical_residual_subspace(
            extractor,
            ref_images,
            DIFF_PAIRS,
            augment_mode=ARGS.augment_mode,
            explained_variance=ARGS.hrs_variance,
            batch_size=TEST_BATCH_SIZE,
            preserve_magnitude=(ARGS.hrs_descriptor == "raw"),
            score_mode=ARGS.hrs_score,
            t2_weight=ARGS.hrs_t2_weight,
        )
        baseline_calibration = fit_baseline_normal_calibration(
            extractor, ref_images,
        )
        print(
            f"[HRS] {cls}: descriptor={ARGS.hrs_descriptor}, "
            f"score={ARGS.hrs_score}, t2_weight={ARGS.hrs_t2_weight:.2f}, "
            f"rank={hrs_model.rank}/{hrs_model.dimension}, "
            f"retained={hrs_model.variance_ratio:.5f}, baseline median="
            f"{float(baseline_calibration[0]):.6f}, tail_scale="
            f"{float(baseline_calibration[1]):.6f}",
            flush=True,
        )

    # 2. Test (batched inference)
    test_paths, gt_paths, labels = get_test_paths(cls)
    scores_img = []
    score_maps = []
    gt_masks = []
    n_test = len(test_paths)

    for batch_start in range(0, n_test, TEST_BATCH_SIZE):
        batch_end = min(batch_start + TEST_BATCH_SIZE, n_test)
        batch_paths = test_paths[batch_start:batch_end]
        batch_gts = gt_paths[batch_start:batch_end]
        batch_labels = labels[batch_start:batch_end]

        # Load batch of test images (same class → same size)
        img_tensor = load_images_direct_448(batch_paths, input_size=INPUT_SIZE, device=device)

        image_score_maps = None
        if hrs_model is not None:
            patch_features, _ = extractor.extract_patch_tokens(img_tensor)
            branch_maps = compute_multi_diff_branch_maps_from_features(
                patch_features,
                extractor.layers,
                memory_banks,
                diff_memory_banks,
                DIFF_PAIRS,
                topk=1,
                query_chunk_size=1024,
            )
            n_layers = len(memory_banks)
            baseline_maps = (
                (1.0 - ALPHA)
                * branch_maps[:, :n_layers].mean(dim=1, keepdim=True)
                + ALPHA
                * branch_maps[:, n_layers:].mean(dim=1, keepdim=True)
            )
            median, scale = baseline_calibration
            # scale-matched: keep kNN branch raw (no (map-median)/scale calibration,
            # which destroys pixel ranking — fryum P-AUROC 96.9->47.8). HRS is scaled
            # down to kNN distance magnitude via calibration scale (~0.09).
            hrs_maps = hrs_model.anomaly_map(patch_features)
            beta = HRS_FUSION_ALPHA
            anomaly_maps = (1.0 - beta) * baseline_maps + beta * scale * hrs_maps
            if ARGS.hrs_pixel_only:
                image_score_maps = baseline_maps
            anomaly_maps = F.interpolate(
                anomaly_maps, size=(RESOLUTION, RESOLUTION),
                mode="bilinear", align_corners=False,
            )
        else:
            anomaly_maps = compute_multi_diff_vad_map(
                extractor, img_tensor, memory_banks, diff_memory_banks,
                DIFF_PAIRS, topk=1, query_chunk_size=1024,
                target_grid=(RESOLUTION, RESOLUTION),
                diff_alpha=ALPHA,
            )
        if image_score_maps is not None:
            image_score_maps = F.interpolate(
                image_score_maps, size=(RESOLUTION, RESOLUTION),
                mode="bilinear", align_corners=False,
            )
        for j in range(img_tensor.shape[0]):
            amap = anomaly_maps[j, 0].cpu().numpy()  # [H, W]
            amap = gaussian_filter(amap, sigma=GAUSSIAN_SIGMA)
            if image_score_maps is None:
                image_amap = amap
                image_score = mean_top1p(image_amap)
            else:
                image_amap = gaussian_filter(
                    image_score_maps[j, 0].cpu().numpy(), sigma=GAUSSIAN_SIGMA,
                )
                image_score = mean_top1p(image_amap)
            scores_img.append(image_score)
            score_maps.append(amap)
            gt_masks.append(load_gt_mask(batch_gts[j], amap.shape))

    # 3. Metrics
    gt_list = np.array(labels, dtype=int)
    result = {}
    result.update(metric_cal_img(np.array(scores_img), gt_list, np.array(score_maps), use_top1p=True))
    result.update(metric_cal_pix_gpu(np.array(score_maps), gt_masks))
    result["p_pro"] = float('nan')  # AU-PRO skipped per request (GPU metrics)
    return result


def main():
    print(f"GPU={ARGS.gpu}, Dataset={DATASET}, K-shot={K_SHOT}, Seed={SEED}, Alpha={ALPHA}")
    print(f"Config: multi-diff a={ALPHA}, {ARGS.augment_mode}, direct{INPUT_SIZE}, "
          f"top1p, seed={SEED}, HRS={ARGS.hrs}, "
          f"HRS-desc={ARGS.hrs_descriptor}, HRS-score={ARGS.hrs_score}, "
          f"HRS-t2={ARGS.hrs_t2_weight}, HRS-beta={HRS_FUSION_ALPHA}")
    print(f"{'Class':15s} {'I-AUROC':>8s} {'I-AP':>8s} {'I-F1max':>8s} "
          f"{'P-AUROC':>8s} {'P-AP':>8s} {'P-F1max':>8s} {'AU-PRO':>8s}", flush=True)
    print("-" * 91, flush=True)

    device = "cuda"
    extractor = DINOv2FeatureExtractor(
        model_name="dinov2_vitb14",
        input_size=INPUT_SIZE,
        layer=LAYERS,
        device=device,
    )

    results = []
    for cls in CLASSES:
        try:
            r = run_class(extractor, cls)
            print(f"{cls:15s} {r['i_roc']:8.2f} {r['i_aupr']:8.2f} {r['i_f1']:8.2f} "
                  f"{r['p_roc']:8.2f} {r['p_aupr']:8.2f} {r['p_f1']:8.2f} "
                  f"{r['p_pro']:8.2f}", flush=True)
            results.append({"class": cls, **r})
        except Exception as e:
            print(f"{cls:15s} ERROR: {e}", flush=True)
            results.append({"class": cls, "i_roc": -1, "i_aupr": -1,
                            "i_f1": -1, "p_roc": -1, "p_aupr": -1,
                            "p_f1": -1, "p_pro": -1})

    # Summary
    valid = [r for r in results if r["i_roc"] >= 0]
    if valid:
        mi = np.mean([r["i_roc"] for r in valid])
        ma = np.mean([r["i_aupr"] for r in valid])
        mif1 = np.mean([r["i_f1"] for r in valid])
        mp = np.mean([r["p_roc"] for r in valid])
        mpa = np.mean([r["p_aupr"] for r in valid])
        mpf1 = np.mean([r["p_f1"] for r in valid])
        mpro = np.mean([r["p_pro"] for r in valid])
        print(f"\n{'Mean':15s} {mi:8.2f} {ma:8.2f} {mif1:8.2f} "
              f"{mp:8.2f} {mpa:8.2f} {mpf1:8.2f} {mpro:8.2f} "
              f"({len(valid)}/{len(CLASSES)} classes)", flush=True)
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
