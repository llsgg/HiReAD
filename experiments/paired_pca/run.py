"""Matched-rank joint and segmentwise PCA using the same layer-difference tokens."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from dinov2_vad import expand_reference_images, load_images_direct_448, _rotate_tensor
from hierarchical_residual_subspace import build_joint_hierarchical_residual_descriptor

ROOTS = {
    'visa': Path('/data2/zhangheyao/test_auro/data/VisA_pytorch/1cls'),
    'mvtec': Path('/data2/zhangheyao/test_auro/data/mvtec'),
}
LAYERS = [3, 6, 9, 12]
PAIRS = [([a], [b]) for a, b in zip(LAYERS, LAYERS[1:])]
SEED = 0
WEIGHT_SHA = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'


def get_descriptors(model, images):
    layers = model.get_intermediate_layers(images, n=[i-1 for i in LAYERS], reshape=True)
    layers = [F.normalize(x.permute(0, 2, 3, 1).float(), dim=-1) for x in layers]
    return build_joint_hierarchical_residual_descriptor(layers, LAYERS, PAIRS)


def fit(normal):
    normal = normal.flatten(0, -2)
    mean = normal.mean(0)
    x = normal - mean
    covariance = (x.T @ x) / (len(x)-1)
    # CPU double precision eigendecomposition avoids device-specific solver limits.
    covariance = covariance.cpu().double()
    vals, vecs = torch.linalg.eigh(covariance)
    desc = vals.flip(0).clamp_min(0)
    rank = int(torch.searchsorted(desc.cumsum(0), .99 * desc.sum())) + 1
    joint = vecs[:, -rank:].to(x).contiguous()
    c = x.shape[-1] // 3
    eig = [torch.linalg.eigh(covariance[i:i+c, i:i+c]) for i in range(0, 3*c, c)]
    all_vals = torch.cat([v for v, _ in eig])
    retained = torch.topk(all_vals, rank).indices
    ranks = torch.bincount(retained // c, minlength=3).tolist()
    segments = [v[:, c-r:].to(x).contiguous() for (_, v), r in zip(eig, ranks)]
    assert sum(ranks) == joint.shape[1]
    return (mean, joint, segments), dict(rank=rank, segment_ranks=ranks,
        joint_variance=float(desc[:rank].sum()/desc.sum()),
        segment_variance=float(all_vals[retained].sum()/all_vals.sum()))


def residual(x, basis):
    return (x - (x @ basis) @ basis.T).square().sum(-1)


def score(x, fitted):
    mean, joint, segments = fitted
    x = x - mean
    parts = [residual(a, b) for a, b in zip(x.chunk(3, dim=-1), segments)]
    return torch.stack([residual(x, joint), sum(parts), *parts], dim=1)


def run_class(args, model, name):
    base = ROOTS[args.dataset] / name
    dest = HERE / 'outputs' / args.dataset / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'manifest.json').is_file():
        print('completed previously', name, flush=True)
        return
    ext = '.png' if args.dataset == 'mvtec' else '.JPG'
    ref = sorted((base/'train/good').glob('*'+ext))[SEED]
    imgs = load_images_direct_448([str(ref)], device=args.device)
    fit_imgs = expand_reference_images(imgs, True, 'rotate8')
    def reference_features(views):
        return torch.cat([get_descriptors(model, v) for v in views.split(args.batch)])
    normal = reference_features(fit_imgs)
    fitted, stats = fit(normal)
    # Disjoint rotation angles of the same support image. No test data set a threshold.
    heldout = torch.stack([_rotate_tensor(imgs[0], 22.5 + 45*i) for i in range(8)])
    calibration = score(reference_features(heldout), fitted).transpose(0, 1).flatten(1)
    quantiles = torch.quantile(calibration, torch.tensor([.95, .99], device=args.device), dim=1)
    paths = sorted((base/'test').glob('*/*'+ext))
    assert paths
    # Batch only equal image geometries. The shared preprocessing preserves aspect ratio.
    groups = {}
    for path in paths:
        with Image.open(path) as img:
            groups.setdefault(img.size, []).append(path)
    records, arrays = [], {}
    for size, group in groups.items():
        for start in range(0, len(group), args.batch):
            batch = group[start:start+args.batch]
            images = load_images_direct_448([str(p) for p in batch], device=args.device)
            maps = score(get_descriptors(model, images), fitted).cpu().numpy()
            if not np.isfinite(maps).all():
                raise ValueError('nonfinite score')
            for path, scores in zip(batch, maps):
                key = str(len(records))
                mask = None
                if path.parent.name != 'good':
                    suffix = '_mask.png' if args.dataset == 'mvtec' else '.png'
                    mask = base/'ground_truth'/path.parent.name/(path.stem + suffix)
                    if not mask.is_file():
                        raise FileNotFoundError(mask)
                records.append(dict(key=key, image=str(path), mask=str(mask) if mask else None,
                                    original_wh=size))
                arrays[key] = scores
    with (dest/'maps.tmp').open('wb') as file:
        np.savez(file, **arrays)
    (dest/'maps.tmp').replace(dest/'maps.npz')
    meta = dict(dataset=args.dataset, category=name, seed=SEED, shot=1,
                backbone='dinov2_vits14', weights_sha256=WEIGHT_SHA, layers=LAYERS,
                size=448, fit_rotations=list(range(0,360,45)),
                threshold_rotations=[22.5+45*i for i in range(8)],
                channels=['joint','separate_sum','d36','d69','d912'],
                normal_q95=quantiles[0].tolist(), normal_q99=quantiles[1].tolist(),
                reference=str(ref), **stats, images=records)
    (dest/'manifest.tmp').write_text(json.dumps(meta, indent=2))
    (dest/'manifest.tmp').replace(dest/'manifest.json')
    print(args.dataset, name, 'images', len(records), stats, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=ROOTS, required=True)
    parser.add_argument('--repo', default='/data2/zhangheyao/AAA/NAGL/NAGL/dinov2')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--classes', nargs='+')
    args = parser.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHT_SHA:
        raise ValueError('unexpected ViT-S checkpoint')
    model = torch.hub.load(args.repo, 'dinov2_vits14', source='local', pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(args.device)
    names = args.classes or sorted(p.name for p in ROOTS[args.dataset].iterdir() if (p/'test').is_dir())
    for name in names:
        run_class(args, model, name)


if __name__ == '__main__':
    main()
