"""Exp2: Why must we use multi-pair ensemble instead of single pair?

For each test image:
1. Build diff memory bank from 1-shot reference (single pair or multi-pair)
2. Compute 1-NN anomaly scores for each diff configuration
3. Use GT mask to split patches into normal / anomaly
4. Compare:
   - Normal patch: p95 score (false positive level), mean, std
   - Anomaly patch: mean score (detection level)
   - SNR = anomaly_mean / normal_p95

If multi_avg has lower normal_p95 but similar anomaly_mean → higher SNR → proves ensemble necessity.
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

from datasets import get_dataloader_from_args
import argparse

CWD = "/data2/zhangheyao/AAA/TRY-7/PromptAD dinov2 complex"
ROOT = "/data2/zhangheyao/AAA/TRY-7/PromptAD backup/result_cls/aupr_111"

# Representative: carpet (texture, single hurts), screw (hard, single helps), toothbrush (object)
TEST_CLASSES = ["carpet", "screw", "toothbrush"]

# 4 diff configurations to compare
DIFF_CONFIGS = [
    ("F3-F6",  [(3, 6)]),
    ("F6-F9",  [(6, 9)]),
    ("F9-F12", [(9, 12)]),
    ("multi",  [(3, 6), (6, 9), (9, 12)]),
]


def extract_all_features(extractor, dataloader, device):
    """Extract DINOv2 features for all test images.

    Returns list of (feats_list, mask_np, label_np) per image.
    """
    all_data = []
    with torch.inference_mode():
        for (data, mask, label, name, img_type) in tqdm(dataloader, desc="Extracting"):
            data = data.to(device)
            feats_list, grid = extractor.extract_patch_tokens(data)
            b = data.shape[0]
            for i in range(b):
                m_np = mask[i].numpy()
                m_np[m_np > 0] = 1
                all_data.append({
                    "feats": [f[i].cpu() for f in feats_list],  # List of [H, W, C]
                    "mask": m_np,
                    "label": label[i].item(),
                    "name": name[i],
                })
    return all_data, grid


def build_diff_memory(extractor, ref_images, diff_pairs, device):
    """Build diff memory bank(s) from reference images."""
    with torch.inference_mode():
        feats_list, grid = extractor.extract_patch_tokens(ref_images.to(device))

    n_pairs = len(diff_pairs)
    banks = []
    for (lo, hi) in diff_pairs:
        layer_pos = {l: i for i, l in enumerate(extractor.layers)}
        f_lo = feats_list[layer_pos[lo]]
        f_hi = feats_list[layer_pos[hi]]
        diff = f_lo - f_hi
        diff = F.normalize(diff.float(), dim=-1)
        b, h, w, c = diff.shape
        diff_flat = diff.reshape(-1, c)
        bank = F.normalize(diff_flat, dim=-1).contiguous().to(device)
        banks.append(bank)

    return banks


def compute_1nn_scores(query_feats, memory_bank, device, chunk=2048):
    """Compute 1-NN anomaly scores for query patches.

    query_feats: [N, C] (L2-normalized)
    memory_bank: [M, C] (L2-normalized)
    Returns: [N] scores in [0, 1]
    """
    query = query_feats.float().to(device)
    bank = memory_bank.float().to(device)
    n = query.shape[0]
    scores = torch.empty(n, dtype=torch.float32, device=device)

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        chunk_q = query[start:end]
        sim = chunk_q @ bank.t()
        max_sim = sim.max(dim=-1).values
        scores[start:end] = (1.0 - max_sim) / 2.0

    return scores.cpu().numpy()


def resize_mask_to_patches(mask_np, grid_h, grid_w):
    """Resize GT mask to patch grid."""
    mask_t = torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0)
    mask_resized = F.interpolate(mask_t, size=(grid_h, grid_w), mode="nearest")
    patch_mask = mask_resized.squeeze().numpy().flatten()
    return (patch_mask > 0.5).astype(np.int32)


def main():
    device = "cuda"

    from dinov2_vad import DINOv2FeatureExtractor

    extractor = DINOv2FeatureExtractor(
        model_name="dinov2_vitb14",
        input_size=448,
        layer=[3, 6, 9, 12],
        device=device,
    )
    grid_h, grid_w = 32, 32

    args = argparse.Namespace(
        dataset="mvtec", k_shot=1, seed=111,
        backbone="ViT-B-16-plus-240", pretrained_dataset="laion400m_e32",
        n_ctx=4, n_ctx_ab=1, n_pro=3, n_pro_ab=4,
        img_resize=240, img_cropsize=240, resolution=400,
        load_memory=True, root_dir=ROOT, use_cpu=0,
        device="cuda", perturbed=False, batch_size=8,
    )

    out_dir = os.path.join(CWD, "exp2_snr")
    os.makedirs(out_dir, exist_ok=True)

    all_stats = []

    for cls in TEST_CLASSES:
        print(f"\n{'='*60}")
        print(f"Processing: {cls}")
        print(f"{'='*60}")

        args.class_name = cls
        kwargs = vars(args)

        # Build reference memory banks for each config
        train_dataloader, _ = get_dataloader_from_args(phase="train", **kwargs)
        ref_images = []
        for (data, mask, label, name, img_type) in train_dataloader:
            ref_images.append(data)
        ref_images = torch.cat(ref_images, dim=0)
        print(f"  Reference images: {ref_images.shape}")

        # Build 4 diff memory bank configs
        config_banks = {}
        for config_name, diff_pairs in DIFF_CONFIGS:
            banks = build_diff_memory(extractor, ref_images, diff_pairs, device)
            config_banks[config_name] = banks
            total = sum(b.shape[0] for b in banks)
            print(f"  {config_name}: {len(banks)} bank(s), {total} total patches")

        # Get test dataloader
        test_dataloader, _ = get_dataloader_from_args(phase="test", **kwargs)

        # Extract all test features
        all_data, grid = extract_all_features(extractor, test_dataloader, device)
        print(f"  Test images: {len(all_data)}")

        # For each config, compute 1-NN scores and split by mask
        config_normal_scores = {name: [] for name, _ in DIFF_CONFIGS}
        config_anomaly_scores = {name: [] for name, _ in DIFF_CONFIGS}

        layer_pos = {l: i for i, l in enumerate(extractor.layers)}

        for item in tqdm(all_data, desc=f"Scoring {cls}"):
            feats = item["feats"]  # List of [H, W, C] on CPU
            mask_np = item["mask"]
            has_anomaly = mask_np.sum() > 0

            patch_mask = resize_mask_to_patches(mask_np, grid_h, grid_w)
            normal_idx = np.where(patch_mask == 0)[0]
            anomaly_idx = np.where(patch_mask == 1)[0]

            for config_name, diff_pairs in DIFF_CONFIGS:
                # Compute diff features for this config
                if len(diff_pairs) == 1:
                    # Single pair
                    lo, hi = diff_pairs[0]
                    f_lo = feats[layer_pos[lo]]  # [H, W, C]
                    f_hi = feats[layer_pos[hi]]
                    diff = f_lo - f_hi
                    diff = F.normalize(diff.float(), dim=-1)
                    h, w, c = diff.shape
                    query = diff.reshape(-1, c).to(device)
                    bank = config_banks[config_name][0]
                    scores = compute_1nn_scores(query, bank, device)
                else:
                    # Multi pair: average scores
                    score_sum = np.zeros(grid_h * grid_w, dtype=np.float32)
                    for pidx, (lo, hi) in enumerate(diff_pairs):
                        f_lo = feats[layer_pos[lo]]
                        f_hi = feats[layer_pos[hi]]
                        diff = f_lo - f_hi
                        diff = F.normalize(diff.float(), dim=-1)
                        h, w, c = diff.shape
                        query = diff.reshape(-1, c).to(device)
                        bank = config_banks[config_name][pidx]
                        s = compute_1nn_scores(query, bank, device)
                        score_sum += s
                    scores = score_sum / len(diff_pairs)

                if len(normal_idx) > 0:
                    config_normal_scores[config_name].extend(scores[normal_idx].tolist())
                if len(anomaly_idx) > 0:
                    config_anomaly_scores[config_name].extend(scores[anomaly_idx].tolist())

        # Compute stats
        print(f"\n  {'Config':<10} {'Normal μ':>10} {'Normal σ':>10} {'Normal p95':>10} "
              f"{'Anomaly μ':>10} {'SNR':>8} {'FPR@80%TPR':>12}")
        print("  " + "-" * 82)

        for config_name, _ in DIFF_CONFIGS:
            n_scores = np.array(config_normal_scores[config_name])
            a_scores = np.array(config_anomaly_scores[config_name])

            if len(n_scores) == 0 or len(a_scores) == 0:
                print(f"  {config_name:<10}  (insufficient data)")
                continue

            n_mean = n_scores.mean()
            n_std = n_scores.std()
            n_p95 = np.percentile(n_scores, 95)
            a_mean = a_scores.mean()

            # SNR: anomaly mean / normal p95 (higher = better separation)
            snr = a_mean / (n_p95 + 1e-8)

            # FPR @ 80% TPR: find threshold where 80% of anomaly patches are detected,
            # then compute what % of normal patches exceed that threshold
            tpr_threshold = np.percentile(a_scores, 20)  # 80% of anomaly above this
            fpr = (n_scores > tpr_threshold).mean()

            print(f"  {config_name:<10} {n_mean:>10.4f} {n_std:>10.4f} {n_p95:>10.4f} "
                  f"{a_mean:>10.4f} {snr:>8.3f} {fpr:>12.4f}")

            all_stats.append({
                "class": cls,
                "config": config_name,
                "n_normal": len(n_scores),
                "n_anomaly": len(a_scores),
                "normal_mean": round(n_mean, 6),
                "normal_std": round(n_std, 6),
                "normal_p95": round(n_p95, 6),
                "anomaly_mean": round(a_mean, 6),
                "snr": round(snr, 4),
                "fpr_at_80tpr": round(fpr, 6),
            })

    # Save CSV
    csv_path = os.path.join(out_dir, "exp2_snr_stats.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "class", "config", "n_normal", "n_anomaly",
            "normal_mean", "normal_std", "normal_p95",
            "anomaly_mean", "snr", "fpr_at_80tpr",
        ])
        writer.writeheader()
        writer.writerows(all_stats)
    print(f"\n{'='*60}")
    print(f"CSV saved: {csv_path}")
    print(f"Total rows: {len(all_stats)}")
    print("Done!")


if __name__ == "__main__":
    main()
