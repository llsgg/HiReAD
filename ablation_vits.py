"""Quick test: ViT-S ablation on VisA 1-shot, seed 0, 4 configs."""
import os
import sys
import glob
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=["base", "hrs", "hrm", "full"])
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import numpy as np
    import torch
    import torch.nn.functional as F
    import cv2
    from scipy.ndimage import gaussian_filter

    CWD = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, CWD)

    from dinov2_vad import (
        DINOv2FeatureExtractor, load_images_direct_448, expand_reference_images,
        build_memory_bank, build_multi_diff_memory_banks,
        compute_multi_diff_vad_map, compute_multi_diff_branch_maps_from_features,
    )
    from hierarchical_residual_subspace import fit_hierarchical_residual_subspace
    from utils.metrics import compute_aupro, metric_cal_img, metric_cal_pix

    # Config
    MODEL = "dinov2_vits14"  # ViT-S!
    LAYERS = [3, 6, 9, 12]
    DIFF_PAIRS = [([3], [6]), ([6], [9]), ([9], [12])]
    BASE_LAYER_IDX = -1  # Use only last layer for base (matching AnomalyDINO)
    INPUT_SIZE = 448
    K_SHOT = 1
    SEED = 0
    RESOLUTION = 400
    GAUSSIAN_SIGMA = 4

    # Config-specific params
    if args.config == "base":
        ALPHA, USE_HRS = 0.0, False
    elif args.config == "hrs":
        ALPHA, USE_HRS = 0.0, True
    elif args.config == "hrm":
        ALPHA, USE_HRS = 0.5, False
    elif args.config == "full":
        ALPHA, USE_HRS = 0.5, True

    BETA = 0.05  # VisA
    DATA_ROOT = "/data2/zhangheyao/test_auro/data/VisA_pytorch/1cls"
    USE_BG_MASK = False  # isolate preprocessing fix

    device = "cuda"
    extractor = DINOv2FeatureExtractor(
        model_name=MODEL, input_size=INPUT_SIZE, layer=LAYERS, device=device,
    )
    print(f"[{args.config}] model={MODEL}, alpha={ALPHA}, hrs={USE_HRS}, beta={BETA}")

    # Get ref paths
    def get_ref_paths(cls, k_shot, seed):
        folder = f"{DATA_ROOT}/{cls}/train/good"
        all_paths = sorted(glob.glob(f"{folder}/*.JPG"))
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
            imgs = sorted(glob.glob(f"{sub_path}/*.JPG"))
            for img in imgs:
                img_paths.append(img)
                if subdir == "good":
                    gt_paths.append(None)
                    labels.append(0)
                else:
                    base = os.path.basename(img)[:-4]
                    gt = f"{gt_dir}/{subdir}/{base}.png"
                    gt_paths.append(gt if os.path.exists(gt) else None)
                    labels.append(1)
        return img_paths, gt_paths, labels

    from sklearn.decomposition import PCA as SkPCA

    def compute_bg_mask(features_np, grid_h, grid_w, threshold=10, border=0.2):
        """AnomalyDINO-style PCA background masking."""
        pca = SkPCA(n_components=1, svd_solver='randomized')
        first_pc = pca.fit_transform(features_np.astype(np.float32)).flatten()
        mask = first_pc > threshold
        # Check center crop
        mask_2d = mask.reshape(grid_h, grid_w)
        bh, bw = int(grid_h * border), int(grid_w * border)
        center = mask_2d[bh:grid_h-bh, bw:grid_w-bw]
        if center.sum() <= center.size * 0.35:
            mask = -first_pc > threshold
            mask_2d = mask.reshape(grid_h, grid_w)
        # Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        mask_2d = cv2.dilate(mask_2d.astype(np.uint8), kernel).astype(bool)
        mask_2d = cv2.morphologyEx(mask_2d.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        return mask_2d.flatten()

    CLASSES = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(f"{DATA_ROOT}/{d}/test")])

    def build_masked_memory_banks(ref_imgs):
        """Build memory banks with PCA background masking on both ref and test."""
        expanded = expand_reference_images(ref_imgs, augment=True, augment_mode="rotate8")
        n_layers = len(extractor.layers)
        layer_feats = [[] for _ in range(n_layers)]
        diff_feats = [[] for _ in range(len(DIFF_PAIRS))]

        for i in range(expanded.shape[0]):
            single = expanded[i:i+1]
            # Normalized features (for memory bank)
            feats_list, _ = extractor.extract_patch_tokens(single)
            # Raw features (for PCA mask)
            with torch.inference_mode():
                raw = extractor.model.get_intermediate_layers(
                    extractor.preprocess(single)[0].to(device), n=1, reshape=True,
                )[0].permute(0, 2, 3, 1).contiguous()

            b, gh, gw, c = feats_list[0].shape
            raw_flat = raw[0].reshape(-1, c).cpu().numpy()
            bg_mask = compute_bg_mask(raw_flat, gh, gw)
            mask_t = torch.from_numpy(bg_mask).to(device)

            for l in range(n_layers):
                flat = feats_list[l][0].reshape(-1, feats_list[l].shape[-1])
                layer_feats[l].append(flat[mask_t].cpu())

            layer_pos = {lay: idx for idx, lay in enumerate(extractor.layers)}
            for pi, (lo, hi) in enumerate(DIFF_PAIRS):
                f_lo = feats_list[layer_pos[lo[0]]][0]
                f_hi = feats_list[layer_pos[hi[0]]][0]
                diff = F.normalize(f_lo - f_hi, dim=-1)
                diff_flat = diff.reshape(-1, diff.shape[-1])
                diff_feats[pi].append(diff_flat[mask_t].cpu())

            print(f"    ref img {i}: {mask_t.sum().item()}/{mask_t.numel()} foreground patches", flush=True)

        mem_banks = [torch.cat(lf, dim=0).to(device) for lf in layer_feats]
        d_banks = [torch.cat(df, dim=0).to(device) for df in diff_feats]
        return mem_banks, d_banks

    # Build memory
    all_scores, all_maps, all_gts, all_labels = [], [], [], []

    for cls in CLASSES:
        ref_paths = get_ref_paths(cls, K_SHOT, SEED)
        ref_images = load_images_direct_448(ref_paths, input_size=INPUT_SIZE, device=device)

        if USE_BG_MASK:
            memory_banks, diff_memory_banks = build_masked_memory_banks(ref_images)
        else:
            memory_banks = build_memory_bank(extractor, ref_images, batch_size=8, augment=True, augment_mode="rotate8")
            diff_memory_banks = build_multi_diff_memory_banks(extractor, ref_images, DIFF_PAIRS, batch_size=8, augment=True, augment_mode="rotate8")

        hrs_model = None
        median, scale = None, None
        if USE_HRS:
            hrs_model = fit_hierarchical_residual_subspace(
                extractor, ref_images, DIFF_PAIRS,
                augment_mode="rotate8", explained_variance=0.99, batch_size=8,
            )
            # Calibration
            cal_memory = build_memory_bank(extractor, ref_images, batch_size=8, augment=False)
            cal_diff = build_multi_diff_memory_banks(extractor, ref_images, DIFF_PAIRS, batch_size=8, augment=False)
            expanded = expand_reference_images(ref_images, augment=True, augment_mode="rotate8")
            vpr = expanded.shape[0] // ref_images.shape[0]
            keep = [i for i in range(expanded.shape[0]) if i % vpr != 0]
            cal_images = expanded[keep] if keep else expanded
            maps = []
            for s in range(0, cal_images.shape[0], 8):
                maps.append(compute_multi_diff_vad_map(
                    extractor, cal_images[s:s+8], cal_memory, cal_diff, DIFF_PAIRS,
                    topk=1, query_chunk_size=1024, diff_alpha=ALPHA,
                ).cpu())
            vals = torch.cat(maps).float().reshape(-1)
            median = vals.median().to(device)
            scale = (torch.quantile(vals, 0.99) - median).clamp_min(1e-8).to(device)

        # Test
        test_paths, gt_paths, labels = get_test_paths(cls)
        for bs in range(0, len(test_paths), 8):
            be = min(bs + 8, len(test_paths))
            batch_paths = test_paths[bs:be]
            batch_gts = gt_paths[bs:be]
            batch_labels = labels[bs:be]
            img_tensor = load_images_direct_448(batch_paths, input_size=INPUT_SIZE, device=device)

            # Extract features for both HRS path and background masking
            patch_features, _ = extractor.extract_patch_tokens(img_tensor)
            # Raw features for PCA background masking (LayerNorm applied, no L2 norm)
            raw_features = None
            if USE_BG_MASK:
                with torch.inference_mode():
                    raw_all = extractor.model.get_intermediate_layers(
                        extractor.preprocess(img_tensor)[0].to(device),
                        n=1, reshape=True,
                    )
                    raw_features = [raw_all[0].permute(0, 2, 3, 1).contiguous()]

            if USE_HRS:
                branch_maps = compute_multi_diff_branch_maps_from_features(
                    patch_features, extractor.layers, memory_banks, diff_memory_banks,
                    DIFF_PAIRS, topk=1, query_chunk_size=1024,
                )
                n_layers = len(memory_banks)
                anomaly_maps = (1.0 - ALPHA) * branch_maps[:, :n_layers].mean(dim=1, keepdim=True) + ALPHA * branch_maps[:, n_layers:].mean(dim=1, keepdim=True)
                # scale-matched: keep kNN branch raw (no (map-median)/scale calibration,
                # which destroys pixel ranking — fryum P-AUROC 96.9->47.8). HRS is
                # scaled down to kNN distance magnitude via calibration scale (~0.09).
                hrs_maps = hrs_model.anomaly_map(patch_features)
                anomaly_maps = (1.0 - BETA) * anomaly_maps + BETA * scale * hrs_maps
            else:
                anomaly_maps = compute_multi_diff_branch_maps_from_features(
                    patch_features, extractor.layers, memory_banks, diff_memory_banks,
                    DIFF_PAIRS, topk=1, query_chunk_size=1024,
                )
                n_layers = len(memory_banks)
                if ALPHA == 0:
                    # Base: use only last layer (matching AnomalyDINO)
                    anomaly_maps = anomaly_maps[:, n_layers-1:n_layers]
                else:
                    anomaly_maps = (1.0 - ALPHA) * anomaly_maps[:, :n_layers].mean(dim=1, keepdim=True) + ALPHA * anomaly_maps[:, n_layers:].mean(dim=1, keepdim=True)

            # Background masking BEFORE interpolation (at patch resolution)
            if USE_BG_MASK:
                anomaly_maps = anomaly_maps.clone()
                for j in range(img_tensor.shape[0]):
                    last_feat = raw_features[-1][j]
                    gh, gw = last_feat.shape[0], last_feat.shape[1]
                    last_feat_flat = last_feat.reshape(-1, last_feat.shape[-1]).cpu().numpy()
                    bg_mask = compute_bg_mask(last_feat_flat, gh, gw)
                    mask_tensor = torch.from_numpy(bg_mask.reshape(gh, gw)).to(anomaly_maps.device).float()
                    anomaly_maps[j, 0] = anomaly_maps[j, 0] * mask_tensor

            anomaly_maps = F.interpolate(anomaly_maps, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False)

            for j in range(img_tensor.shape[0]):
                amap = anomaly_maps[j, 0].cpu().numpy()
                amap = gaussian_filter(amap, sigma=GAUSSIAN_SIGMA)
                score = amap.mean() if amap.max() == amap.min() else float(np.mean(np.sort(amap.ravel())[-max(1, int(0.01 * amap.size)):]))
                all_scores.append(score)
                all_maps.append(amap)
                all_labels.append(batch_labels[j])

                gt = batch_gts[j]
                if gt is not None and os.path.exists(gt):
                    mask = cv2.imread(gt, cv2.IMREAD_GRAYSCALE)
                    mask = cv2.resize(mask, (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_NEAREST)
                    mask = (mask > 0).astype(np.uint8)
                else:
                    mask = np.zeros((RESOLUTION, RESOLUTION), dtype=np.uint8)
                all_gts.append(mask)

        print(f"  {cls}: done ({len(test_paths)} imgs)", flush=True)

    # Compute metrics
    gt_list = np.array(all_labels, dtype=int)
    img_result = metric_cal_img(np.array(all_scores), gt_list, np.array(all_maps), use_top1p=True)
    pix_result = metric_cal_pix(np.array(all_maps), all_gts)
    p_pro = 100.0 * compute_aupro(all_maps, all_gts)

    print(f"\n[{args.config}] ViT-S VisA 1-shot seed0:")
    print(f"  I-AUROC={img_result['i_roc']:.2f}  I-AP={img_result['i_aupr']:.2f}  I-F1max={img_result['i_f1']:.2f}")
    print(f"  P-AUROC={pix_result['p_roc']:.2f}  P-AP={pix_result['p_aupr']:.2f}  P-F1max={pix_result['p_f1']:.2f}  AU-PRO={p_pro:.2f}")


if __name__ == "__main__":
    main()
