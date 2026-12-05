# HiReAD: Hierarchical Residual Anomaly Detection with DINOv2

Training-free few-shot industrial anomaly detection. Combines DINOv2 patch features with:
- **Multi-Diff (HRM)** — hierarchical residual memory banks capturing cross-layer feature evolution
- **HRS** — hierarchical residual subspace anomaly map (PCA reconstruction residual on the residual descriptor)
- **Scale-matched fusion** — HRS is scaled to the kNN distance magnitude before β-fusion (keeps kNN pixel ranking intact)

![Framework](framework_three_panel.png)

## Installation

```bash
conda create -n prompt_ad python=3.10
conda activate prompt_ad
# PyTorch (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# Core dependencies
pip install opencv-python scikit-learn scikit-image scipy pandas matplotlib
```

## Datasets

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and
[VisA](https://github.com/amazon-science/spot-diff#data-download).

VisA needs conversion to the 1-class layout:

```bash
python datasets/prepare_visa_public.py
```

Update `DATA_ROOT` in `main.py` / `ablation.py` to point to your dataset location.

## Usage

### Main pipeline (base + HRM + HRS)

```bash
# ViT-B, VisA, 1-shot, seed 0, alpha=0.5, HRS on  (=> "full" config)
python main.py 0 visa 1 0 0.5 --hrs

# MVTec
python main.py 0 mvtec 1 0 0.5 --hrs

# Single class for debugging
python main.py 0 visa 1 0 0.5 --hrs --classes candle
```

Positional args: `gpu dataset k_shot [seed] [alpha]`. `--hrs` enables the HRS branch;
without it only the Multi-Diff (HRM) kNN branch runs.

### Ablation (AnomalyDINO-aligned, per-class metrics, GPU-accelerated)

```bash
# ViT-B full config (HRM+HRS, scale-matched, background mask)
python ablation.py --config full --model dinov2_vitb14 --gpu 0

# ViT-S base, no background mask
python ablation.py --config base --model dinov2_vits14 --gpu 1 --no-mask
```

Configs: `base` / `hrs` (base+HRS) / `hrm` (HRM) / `full` (HRM+HRS).
The script saves an `.npz` of raw scores/maps under `logs/` for reproducibility.

### Recompute metrics from a saved npz

```bash
python recompute_metrics.py logs/vitb_full.npz 0
```

## Results (VisA 1-shot, per-class average, seed 0)

| Model | Config    | I-AUROC | P-AUROC |
|-------|-----------|---------|---------|
| ViT-S | base      | 86.39   | 97.85   |
| ViT-S | +HRS      | 89.99   | 98.09   |
| ViT-S | HRM       | 89.66   | 97.88   |
| ViT-S | **full**  | **90.10** | **98.10** |
| ViT-B | base      | 88.47   | 97.71   |
| ViT-B | +HRS      | 91.61   | 98.03   |
| ViT-B | HRM       | 89.72   | 97.61   |
| ViT-B | **full**  | **92.26** | **98.01** |

`base` reproduces AnomalyDINO bit-exactly (I-AUROC 86.39 = official 86.39 on ViT-S).
`full` = HRM (α=0.5 Multi-Diff) + HRS (β=0.05 scale-matched fusion).

## Code Structure

| File | Description |
|------|-------------|
| `dinov2_vad.py` | DINOv2 feature extractor, memory banks, kNN anomaly |
| `hierarchical_residual_subspace.py` | HRS subspace model |
| `main.py` | Main evaluation pipeline (base + HRM + HRS) |
| `ablation.py` | Ablation with AnomalyDINO-aligned preprocessing + background mask |
| `ablation_vits.py` | Lightweight ViT-S ablation variant |
| `recompute_metrics.py` | Recompute metrics from saved npz (GPU) |
| `utils/metrics_gpu.py` | GPU-accelerated AUROC / AP / F1 |
| `datasets/` | MVTec / VisA data loaders |
| `viz_*.py` | Visualization scripts for paper figures |

## Citation

```
@article{hiread2025,
  title={Hierarchical Residual Anomaly Detection with DINOv2},
  author={...},
  year={2025}
}
```

## Acknowledgements

Built on [DINOv2](https://github.com/facebookresearch/dinov2) and benchmarked against
[AnomalyDINO](https://github.com/juwalcelik/AnomalyDINO).
