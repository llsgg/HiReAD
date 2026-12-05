# Scale-Matched Results (VisA 1-shot, seed 0, per-class average)

All numbers are **per-class averaged** (macro-mean over 12 VisA classes), not global-mixed.
Method: `ablation.py` with AnomalyDINO-aligned preprocessing + scale-matched HRS fusion
(kNN branch raw, HRS × scale). `base` reproduces AnomalyDINO bit-exactly (86.39 = official).

Legend: `base` = L12 kNN only · `hrs` = base+HRS · `hrm` = HRM(α=0.5) · `full` = HRM+HRS

---

## ViT-S /14 (dinov2_vits14) — with background mask

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| base   | 86.39   | 97.85   | 39.49 | 44.50 | 91.77 |
| +HRS   | 89.99   | 98.09   | 45.38 | 49.71 | 92.68 |
| HRM    | 89.66   | 97.88   | 44.01 | 48.70 | 92.33 |
| **full** | **90.10** | **98.10** | **45.36** | **49.69** | **93.16** |

## ViT-S /14 — without background mask

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| base   | 82.16   | 96.80   | 31.35 | 36.66 | 86.38 |
| +HRS   | 87.97   | 97.97   | 38.53 | 43.62 | 90.67 |
| HRM    | 88.26   | 98.05   | 38.50 | 43.71 | 91.16 |
| full   | 88.26   | 98.05   | 38.50 | 43.71 | 91.16 |

> Without mask, `full` == `hrm` (HRS contribution drowned out by background kNN values).

---

## ViT-B /14 (dinov2_vitb14) — with background mask

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| base   | 88.47   | 97.71   | 42.39 | 46.53 | — |
| +HRS   | 91.61   | 98.03   | 48.02 | 52.23 | — |
| HRM    | 89.72   | 97.61   | 46.11 | 50.73 | — |
| **full** | **92.26** | **98.01** | **48.16** | **52.38** | — |

## ViT-B /14 — without background mask

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| base   | 83.34   | 95.98   | 32.29 | 37.23 | — |
| +HRS   | 89.97   | 98.05   | 42.65 | 47.33 | — |
| HRM    | 90.39   | 98.03   | 43.05 | 47.66 | — |
| full   | 90.39   | 98.03   | 43.05 | 47.66 | — |

> ViT-B AU-PRO not computed (skipped per experiment config). `full`==`hrm` without mask, same as ViT-S.

---

## ViT-g /14 (dinov2_vitg14) — with background mask, layers [10,20,30,40]

Layers auto-scaled to 1/4..4/4 depth of the 40-block backbone (proportional to [3,6,9,12] on ViT-S/B).

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| base   | 90.39   | 96.90   | 41.02 | 46.26 | — |
| **+HRS** | **93.61** | **97.55** | **48.69** | **52.28** | — |
| HRM    | 91.74   | 96.83   | 45.96 | 50.67 | — |
| full   | 93.44   | 97.53   | 48.12 | 51.74 | — |

> On ViT-g, **hrs alone is optimal** (full < hrs): the HRM branch collapses on candle
> (89.49 base → 77.25 hrm, −12.2) and drags full down. With 40 blocks the proportional
> layers sit 10 blocks apart, so diff pairs span a much larger semantic gap than on ViT-S/B.

## ViT-g /14 — deep-layer variant, layers [28,32,36,40]

Control experiment: narrow the diff span to match ViT-S/B (interval 4 vs 10 blocks).

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| +HRS   | 92.49   | 97.55   | 44.96 | 49.28 | — |
| HRM    | 90.95   | 96.87   | 42.45 | 47.49 | — |
| full   | 92.12   | 97.50   | 44.59 | 48.85 | — |

> The narrow span partially fixes candle (hrm 77.25 → 84.33) confirming the diff-span
> hypothesis, but losing the mid-level layers (10/20) costs ~1.1 I-AUROC and ~3.7 P-AP
> across the board. Proportional layers remain the better trade-off for ViT-g.

---

## ViT-S /14 @ 672 input — with background mask

Higher resolution: 48×48 patch grid (vs 32×32 @ 448). Same layers [3,6,9,12].

| Config | I-AUROC | P-AUROC | P-AP | P-F1 | AU-PRO |
|--------|---------|---------|------|------|--------|
| base   | 87.89   | 98.12   | 44.61 | 48.72 | — |
| +HRS   | 89.61   | 98.16   | 48.31 | 52.42 | — |
| HRM    | 89.22   | 98.07   | 47.74 | 52.07 | — |
| **full** | 89.57 | **98.20** | **48.97** | **52.97** | — |

> 672 boosts pixel metrics across all configs (+3~5 P-AP; full @672 P-AP 48.97 even beats
> ViT-B @448 full 48.16), and base I-AUROC gains +1.50. But multi-layer configs lose
> ~0.4-0.5 I-AUROC: macaroni1/macaroni2 degrade because the top-1% image-score pool grows
> with resolution (2304 → 5184 patches), diluting small-anomaly signals with background
> noise. For image-level metrics 448 full (90.10) remains the ViT-S optimum.

---

## Main pipeline verification (`main.py`, no mask)

`main.py` is the clean open-source pipeline (base+HRM+HRS, no background mask, cv2 preprocessing).
It does not use AnomalyDINO-style mask, so it matches the "no mask" rows above.

| Model | Config | I-AUROC | P-AUROC | P-AP | P-F1 |
|-------|--------|---------|---------|------|------|
| ViT-B | full (HRM+HRS) | 90.95 | 98.44 | 45.11 | 49.45 |

Slightly higher than `ablation.py` no-mask full (90.39) due to differences in memory-bank
construction / kNN implementation details between the two scripts; core logic identical.

---

## Key findings

1. **Background mask is essential**: +4.23 (ViT-S) / +5.13 (ViT-B) I-AUROC, verified against
   official AnomalyDINO (mask-off 82.16 = official 82.16, bit-exact).
2. **Scale-matched fusion**: kNN branch kept raw (no `(map-median)/scale` calibration, which
   destroyed pixel ranking — fryum P-AUROC 96.9→47.8); HRS scaled to kNN magnitude via `scale`.
3. **full > hrs > hrm > base** on both ViT-S and ViT-B (with mask), overturning the earlier
   "ViT-B HRS-only beats full" conclusion (that was under old global-mixed protocol + old calibration).
4. **Without mask, HRS is drowned**: full degenerates to hrm (HRS × 0.05 × scale ≈ 0.015,
   negligible vs background kNN values 0.1-0.5). Mask is a prerequisite for scale-matched HRS.
5. **ViT-g scales up cleanly for base/hrs** (base 90.39, hrs 93.61 — best I-AUROC overall),
   but HRM does not transfer: proportional layers put diff pairs 10 blocks apart and the
   branch collapses on candle. On ViT-g use **hrs without HRM**; deep-layer selection
   [28,32,36,40] fixes candle but loses more elsewhere.
6. **Resolution trades image-level for pixel-level** (ViT-S 448→672): P-AP +3~5 for all
   configs (672 full 48.97 > ViT-B@448 full 48.16), but multi-layer I-AUROC drops ~0.5 as
   the proportional top-1% scoring pool dilutes small anomalies (macaroni1/2).
