"""Quick test: ViT-S ablation on VisA 1-shot, seed 0, fully matching AnomalyDINO pipeline."""
import os
import sys
import glob
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=["base", "hrs", "hrm", "full"])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model", default="dinov2_vits14",
                        choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"])
    parser.add_argument("--no-mask", action="store_true",
                        help="disable PCA background masking everywhere (ref bank + test)")
    parser.add_argument("--layers", default=None,
                        help="comma-separated 1-based layer indices, e.g. 28,32,36,40; default: proportional 1/4..4/4 depth")
    parser.add_argument("--input-size", type=int, default=448,
                        help="input resolution (must be a multiple of 14 for clean patch grids)")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import numpy as np
    import torch
    # Limit CPU threads per process: 4 parallel jobs x default OMP threads
    # oversubscribes the machine and saturates all cores.
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    import torch.nn.functional as F
    import cv2
    from PIL import Image
    from torchvision import transforms
    from scipy.ndimage import gaussian_filter
    from sklearn.decomposition import PCA as SkPCA

    CWD = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, CWD)

    from dinov2_vad import (
        DINOv2FeatureExtractor, expand_reference_images,
        build_multi_diff_memory_banks,
        compute_multi_diff_branch_maps_from_features,
    )
    from hierarchical_residual_subspace import fit_hierarchical_residual_subspace
    from utils.metrics import compute_aupro, metric_cal_img, metric_cal_pix
    from utils.metrics_gpu import compute_aupro_gpu, metric_cal_pix_gpu, roc_auc_gpu

    # Config
    MODEL = args.model
    # Layers at 1/4, 2/4, 3/4, 4/4 depth (vits/b: 12 blocks, vitl: 24, vitg: 40)
    N_BLOCKS = {"dinov2_vits14": 12, "dinov2_vitb14": 12,
                "dinov2_vitl14": 24, "dinov2_vitg14": 40}[MODEL]
    if args.layers is not None:
        LAYERS = [int(v) for v in args.layers.split(",")]
        assert len(LAYERS) == 4 and all(1 <= l <= N_BLOCKS for l in LAYERS)
    else:
        LAYERS = [N_BLOCKS * i // 4 for i in range(1, 5)]
    DIFF_PAIRS = [([LAYERS[0]], [LAYERS[1]]), ([LAYERS[1]], [LAYERS[2]]), ([LAYERS[2]], [LAYERS[3]])]
    INPUT_SIZE = args.input_size
    K_SHOT = 1
    SEED = 0
    RESOLUTION = 400
    GAUSSIAN_SIGMA = 4
    PATCH_SIZE = 14

    if args.config == "base":
        ALPHA, USE_HRS = 0.0, False
    elif args.config == "hrs":
        ALPHA, USE_HRS = 0.0, True
    elif args.config == "hrm":
        ALPHA, USE_HRS = 0.5, False
    elif args.config == "full":
        ALPHA, USE_HRS = 0.5, True

    BETA = 0.05
    DATA_ROOT = "/data2/zhangheyao/test_auro/data/VisA_pytorch/1cls"
    USE_BG_MASK = not args.no_mask

    device = "cuda"
    extractor = DINOv2FeatureExtractor(
        model_name=MODEL, input_size=INPUT_SIZE, layer=LAYERS, device=device,
    )
    print(f"[{args.config}] model={MODEL}, alpha={ALPHA}, hrs={USE_HRS}, beta={BETA}, bg_mask={USE_BG_MASK}")

    # === AnomalyDINO-exact preprocessing ===
    imagenet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    resize_transform = transforms.Resize(size=INPUT_SIZE, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)

    def load_and_augment_anomalydino(path):
        """Load image and create 8 rotated views, exactly like AnomalyDINO.
        AnomalyDINO: read original → rotate original → preprocess each rotation.
        """
        # Read original image as RGB numpy (like AnomalyDINO)
        img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        angles = [0, 45, 90, 135, 180, 225, 270, 315]
        results = []
        for angle in angles:
            if angle == 0:
                rotated = img
            else:
                h, w = img.shape[:2]
                center = (w / 2, h / 2)
                rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(img, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT)
            # Preprocess: PIL → Resize(BICUBIC, antialias) → ToTensor → Normalize → top-left crop
            pil_img = Image.fromarray(rotated)
            pil_img = resize_transform(pil_img)
            t = transforms.functional.to_tensor(pil_img)
            t = imagenet_norm(t)
            ch = t.shape[1] - (t.shape[1] % PATCH_SIZE)
            cw = t.shape[2] - (t.shape[2] % PATCH_SIZE)
            t = t[:, :ch, :cw]
            results.append(t.unsqueeze(0).to(device))
        return torch.cat(results, dim=0)

    def load_image_anomalydino(path):
        """Load single image (for test images)."""
        img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img)
        pil_img = resize_transform(pil_img)
        t = transforms.functional.to_tensor(pil_img)
        t = imagenet_norm(t)
        h, w = t.shape[1:]
        crop_h = h - (h % PATCH_SIZE)
        crop_w = w - (w % PATCH_SIZE)
        t = t[:, :crop_h, :crop_w]
        return t.unsqueeze(0).to(device)

    def extract_features_anomalydino(img_tensor):
        """Extract features exactly like AnomalyDINO: get_intermediate_layers(n=1, norm=True)."""
        with torch.inference_mode():
            tokens = extractor.model.get_intermediate_layers(img_tensor, n=1, reshape=True)
            # tokens[0]: [B, C, H, W] with LayerNorm applied (norm=True default)
            feats = tokens[0].permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        return feats

    def compute_bg_mask(features_np, grid_h, grid_w, threshold=10, border=0.2):
        """AnomalyDINO PCA background masking — EXACT official behavior.
        NOTE: the official code applies morphology to the FLATTENED [N,1] mask
        (a quirk/bug in AnomalyDINO), NOT to the 2D grid. We replicate it."""
        pca = SkPCA(n_components=1, svd_solver='randomized')
        first_pc = pca.fit_transform(features_np.astype(np.float32))  # [N, 1]
        mask = first_pc > threshold  # [N, 1]
        # Center-region check uses the reshaped grid (official slice convention)
        center = mask.reshape(grid_h, grid_w)[
            int(grid_h * border):int(grid_h * (1 - border)),
            int(grid_w * border):int(grid_w * (1 - border))]
        if center.sum() <= center.size * 0.35:
            mask = -first_pc > threshold
        # Morphology on the flattened [N,1] array, exactly like the official code
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        return mask.squeeze()

    def mean_top1p(dists):
        """Official AnomalyDINO image score: top-1% over ALL patches (incl. background zeros)."""
        flat = np.asarray(dists).flatten()
        k = int(len(flat) * 0.01)
        if k == 0:
            return float(np.max(flat))
        return float(np.mean(sorted(flat, reverse=True)[:k]))

    def get_ref_paths(cls, k_shot, seed):
        folder = f"{DATA_ROOT}/{cls}/train/good"
        all_paths = sorted(glob.glob(f"{folder}/*.JPG"))
        # Match AnomalyDINO: sorted listdir[seed*k:(seed+1)*k]
        return all_paths[seed * k_shot:(seed + 1) * k_shot]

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

    CLASSES = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(f"{DATA_ROOT}/{d}/test")])

    # === Build memory bank with AnomalyDINO pipeline ===
    def build_memory_anomalydino(augmented):
        """Build last-layer memory bank from augmented images.
        Official AnomalyDINO does NOT mask reference images (mask_ref_images=False)."""
        all_feats = []
        for i in range(augmented.shape[0]):
            feats = extract_features_anomalydino(augmented[i:i+1])
            b, gh, gw, c = feats.shape
            # Reference images are NEVER masked in the official pipeline
            feat_flat = feats[0].reshape(-1, c).float()
            feat_flat = F.normalize(feat_flat, dim=-1)
            all_feats.append(feat_flat.cpu())

        memory = torch.cat(all_feats, dim=0).to(device)
        return memory

    # Also need multi-layer features for HRM/HRS
    def build_multilayer_memory(augmented):
        """Build multi-layer memory banks for HRM diff pairs."""
        n_layers = len(LAYERS)
        layer_feats = [[] for _ in range(n_layers)]
        diff_feats = [[] for _ in range(len(DIFF_PAIRS))]

        for i in range(augmented.shape[0]):
            single = augmented[i:i+1]
            # Extract multi-layer features (L2-normalized, like our pipeline)
            feats_list, _ = extractor.extract_patch_tokens(single)
            # Raw features for masking
            raw = extract_features_anomalydino(single)
            b, gh, gw, c = feats_list[0].shape
            raw_flat = raw[0].reshape(-1, c).cpu().numpy()
            if USE_BG_MASK:
                bg_mask = compute_bg_mask(raw_flat, gh, gw)
            else:
                bg_mask = np.ones(gh * gw, dtype=bool)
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

        mem_banks = [torch.cat(lf, dim=0).to(device) for lf in layer_feats]
        d_banks = [torch.cat(df, dim=0).to(device) for df in diff_feats]
        return mem_banks, d_banks

    all_scores, all_maps, all_gts, all_labels = [], [], [], []
    per_class = {}  # cls -> dict with per-class scores/labels for comparison

    for cls in CLASSES:
        ref_paths = get_ref_paths(cls, K_SHOT, SEED)
        print(f"\n=== {cls} ===", flush=True)

        # Load reference image
        ref_imgs = [load_image_anomalydino(p) for p in ref_paths]

        # Load reference image and create augmented views
        ref_augmented = load_and_augment_anomalydino(ref_paths[0])

        # Build memory banks
        if ALPHA == 0 and not USE_HRS:
            last_layer_mem = build_memory_anomalydino(ref_augmented)
            memory_banks, diff_memory_banks = build_multilayer_memory(ref_augmented)
        else:
            memory_banks, diff_memory_banks = build_multilayer_memory(ref_augmented)

        hrs_model = None
        median, scale = None, None
        if USE_HRS:
            hrs_model = fit_hierarchical_residual_subspace(
                extractor, ref_imgs[0], DIFF_PAIRS,
                augment_mode="rotate8", explained_variance=0.99, batch_size=8,
            )
            # Calibration: reuse the already-loaded 8 rotated views of the reference image
            cal_imgs = ref_augmented
            cal_feats_list, _ = extractor.extract_patch_tokens(cal_imgs[:4])
            n_layers = len(memory_banks)
            maps = []
            for s in range(0, cal_imgs[:4].shape[0], 4):
                batch = cal_imgs[s:s+4]
                bf, _ = extractor.extract_patch_tokens(batch)
                bm = compute_multi_diff_branch_maps_from_features(
                    bf, extractor.layers, memory_banks, diff_memory_banks,
                    DIFF_PAIRS, topk=1, query_chunk_size=1024,
                )
                am = (1.0 - ALPHA) * bm[:, :n_layers].mean(dim=1, keepdim=True) + ALPHA * bm[:, n_layers:].mean(dim=1, keepdim=True)
                maps.append(am.cpu())
            vals = torch.cat(maps).float().reshape(-1)
            median = vals.median().to(device)
            scale = (torch.quantile(vals, 0.99) - median).clamp_min(1e-8).to(device)

        # Test
        test_paths, gt_paths, labels = get_test_paths(cls)
        for bs_idx in range(0, len(test_paths), 1):
            img_path = test_paths[bs_idx]
            gt_path = gt_paths[bs_idx]
            label = labels[bs_idx]

            # Load test image (AnomalyDINO style)
            img_tensor = load_image_anomalydino(img_path)

            # Extract features
            if ALPHA == 0 and not USE_HRS:
                # Base: use last layer only (AnomalyDINO style)
                raw_feats = extract_features_anomalydino(img_tensor)  # [1, H, W, C]
                b, gh, gw, c = raw_feats.shape
                feat_flat = raw_feats[0].reshape(-1, c).float()
                feat_flat = F.normalize(feat_flat, dim=-1)  # L2 normalize

                # kNN: 1-NN cosine distance (matching AnomalyDINO)
                sims = feat_flat @ last_layer_mem.T  # [H*W, N_mem]
                max_sims = sims.max(dim=1).values  # [H*W]
                dists = (1.0 - max_sims) / 2.0  # cosine distance / 2 (matching AnomalyDINO)

                # Background mask
                raw_flat = raw_feats[0].reshape(-1, c).cpu().numpy()
                if USE_BG_MASK:
                    bg_mask = compute_bg_mask(raw_flat, gh, gw)
                else:
                    bg_mask = np.ones(gh * gw, dtype=bool)

                # Create output distances (background = 0, matching AnomalyDINO)
                output_dists = dists.cpu().numpy().copy()
                output_dists[~bg_mask] = 0.0

                # Anomaly map at patch resolution
                amap_patch = output_dists.reshape(gh, gw)
                # Image score: top-1% over ALL patches incl. background zeros (official)
                score = mean_top1p(output_dists)

                # Upsample and smooth for pixel metrics
                amap = cv2.resize(amap_patch, (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_LINEAR)
                amap = gaussian_filter(amap, sigma=GAUSSIAN_SIGMA)

            else:
                # HRM/HRS path: use multi-layer features
                patch_features, _ = extractor.extract_patch_tokens(img_tensor)
                raw_feats = extract_features_anomalydino(img_tensor)

                branch_maps = compute_multi_diff_branch_maps_from_features(
                    patch_features, extractor.layers, memory_banks, diff_memory_banks,
                    DIFF_PAIRS, topk=1, query_chunk_size=1024,
                )
                n_layers = len(memory_banks)
                anomaly_maps = (1.0 - ALPHA) * branch_maps[:, :n_layers].mean(dim=1, keepdim=True) + ALPHA * branch_maps[:, n_layers:].mean(dim=1, keepdim=True)

                if USE_HRS:
                    # No (map-median)/scale calibration on the kNN branch: it
                    # destroys pixel-level ranking (fryum P-AUROC 96.9 -> 47.8).
                    # Instead scale-match in the OTHER direction: bring the
                    # internally-calibrated HRS map (unit scale ~ a few) down to
                    # the raw kNN distance scale via the calibration `scale`
                    # factor (knn q99-median ~ 0.09), so the 0.05 fusion weight
                    # means the same thing on both branches.
                    hrs_maps = hrs_model.anomaly_map(patch_features)
                    anomaly_maps = (1.0 - BETA) * anomaly_maps + BETA * scale * hrs_maps

                # Background masking
                b, gh, gw, c = raw_feats.shape
                raw_flat = raw_feats[0].reshape(-1, c).cpu().numpy()
                if USE_BG_MASK:
                    bg_mask = compute_bg_mask(raw_flat, gh, gw)
                    anomaly_maps = anomaly_maps.clone()
                    mask_t = torch.from_numpy(bg_mask.reshape(gh, gw)).to(device).float()
                    anomaly_maps[0, 0] = anomaly_maps[0, 0] * mask_t

                anomaly_maps = F.interpolate(anomaly_maps, size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False)
                amap = anomaly_maps[0, 0].cpu().numpy()
                amap = gaussian_filter(amap, sigma=GAUSSIAN_SIGMA)
                score = float(np.mean(np.sort(amap.ravel())[-max(1, int(0.01 * amap.size)):]))

            all_scores.append(score)
            all_maps.append(amap)
            all_labels.append(label)

            if gt_path is not None and os.path.exists(gt_path):
                mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0).astype(np.uint8)
            else:
                mask = np.zeros((RESOLUTION, RESOLUTION), dtype=np.uint8)
            all_gts.append(mask)

        n_test = len(test_paths)
        per_class[cls] = {
            'scores': all_scores[-n_test:],
            'labels': all_labels[-n_test:],
            'maps': all_maps[-n_test:],
            'gts': all_gts[-n_test:],
        }
        print(f"  {cls}: done ({n_test} imgs)", flush=True)

    # Per-class I-AUROC comparison with official AnomalyDINO run
    from sklearn.metrics import roc_auc_score
    official_iauroc = {
        'candle': 87.78, 'capsules': 98.23, 'cashew': 78.46, 'chewinggum': 98.26,
        'fryum': 95.52, 'macaroni1': 85.52, 'macaroni2': 60.13, 'pcb1': 88.16,
        'pcb2': 85.21, 'pcb3': 84.74, 'pcb4': 86.10, 'pipe_fryum': 88.58,
    }
    print(f"\n{'class':<14}{'ours':>8}{'official':>10}{'diff':>8}")
    diffs = []
    for cls in CLASSES:
        pc = per_class[cls]
        try:
            au = 100.0 * roc_auc_score(np.array(pc['labels'], dtype=int), np.array(pc['scores']))
        except Exception:
            au = float('nan')
        off = official_iauroc.get(cls, float('nan'))
        diffs.append(au - off)
        print(f"{cls:<14}{au:>8.2f}{off:>10.2f}{au-off:>8.2f}")
    print(f"{'MEAN':<14}{np.nanmean([100.0 * roc_auc_score(np.array(per_class[c]['labels'], dtype=int), np.array(per_class[c]['scores'])) for c in CLASSES]):>8.2f}{np.nanmean(list(official_iauroc.values())):>10.2f}{np.nanmean(diffs):>8.2f}")

    # Per-class averaged pixel-level metrics (AU-PRO omitted per request)
    pc_roc, pc_ap, pc_f1 = {}, {}, {}
    for cls in CLASSES:
        pc = per_class[cls]
        maps_cls = np.stack(pc['maps']).astype(np.float32)
        gts_cls = list(pc['gts'])
        pr = metric_cal_pix_gpu(maps_cls, gts_cls)
        pc_roc[cls] = pr['p_roc']
        pc_ap[cls] = pr['p_aupr']
        pc_f1[cls] = pr['p_f1']

    print(f"\nPer-class pixel metrics:\n{'class':<14}{'P-AUROC':>9}{'P-AP':>9}{'P-F1':>9}")
    for cls in CLASSES:
        print(f"{cls:<14}{pc_roc[cls]:>9.2f}{pc_ap[cls]:>9.2f}{pc_f1[cls]:>9.2f}")
    print(f"{'MEAN':<14}{np.nanmean(list(pc_roc.values())):>9.2f}{np.nanmean(list(pc_ap.values())):>9.2f}{np.nanmean(list(pc_f1.values())):>9.2f}")


if __name__ == "__main__":
    main()
