# Multi-Diff Ensemble: DINOv2-based Few-shot Anomaly Detection

> 仓库: `/data2/zhangheyao/AAA/TRY-7/PromptAD dinov2 complex back`
> 脚本: `vad_only.py`（纯 DINOv2 VAD，无 PromptAD/CLIP/checkpoint）
> conda: `prompt_ad` | Python: `/data2/zhangheyao/miniconda3/envs/prompt_ad/bin/python`

---

## 一、方法

### 1.1 核心思想

在 DINOv2 多层 patch 特征的 1-NN 记忆库基础上，额外计算相邻层间差异作为辅助 1-NN 分支，通过 pixel 级 ensemble 融合提升异常检测性能。纯视觉推理，无训练，无 CLIP，无 PCA。

### 1.2 组件

| 组件 | 说明 |
|------|------|
| Multi-Diff Ensemble | 3 对相邻层差异 (3-6, 6-9, 9-12) 作为额外 1-NN 分支 |
| 8 角度旋转增强 | rotate8 (0/45/90/135/180/225/270/315)，k-shot → 8k 张 |
| 直接 448 加载 | 绕过 CLIP 240 transform，原图直接 resize 448 |
| 4 层特征平均 | DINOv2 layers [3,6,9,12]，4 路 1-NN 取平均 |
| top1% image score | mean(top 1% patch distances) = TailVaR@1% |

### 1.3 数据流

```
参考图像 → load_images_direct_448()
  ↓
expand_reference_images(rotate8)               ← k 张 → 8k 张
  ↓
DINOv2 提取 4 层特征 [3,6,9,12]（L2-normalized）
  ↓
原始 4 路 1-NN:
  layer {3,6,9,12} → memory_bank → anomaly_{3,6,9,12}
  → anomaly_original = mean(anomaly_3..12)
  ↓
差异 3 路 1-NN (Multi-Diff):
  diff(3-6) = normalize(F3-F6)   → diff_bank_1 → anomaly_diff_1
  diff(6-9) = normalize(F6-F9)   → diff_bank_2 → anomaly_diff_2
  diff(9-12)= normalize(F9-F12)  → diff_bank_3 → anomaly_diff_3
  → diff_avg = mean(anomaly_diff_1..3)
  ↓
融合: anomaly_map = (1-α) × anomaly_original + α × diff_avg    (α=0.5)
  ↓
Image score = mean(top 1% of fused anomaly_map)
Pixel map → resize 400×400 → gaussian σ=4 → metrics
```

### 1.4 设计原则

1. 不替换 baseline：原始 4 层 1-NN 完全不变
2. 不压缩信息：768 维原始差异，无投影
3. 无可学习参数：纯推理时操作，零额外训练
4. α=0 时完全等价 baseline
5. 3 对差异平均优于单对：ensemble 抵消噪声

### 1.5 参考图选择

嵌套公式 `sorted[seed : seed+k]`，K_MAX=8：
- k=1: [seed], k=2: [seed, seed+1], k=4: [seed, seed+1, seed+2, seed+3]
- k2 ⊇ k1, k4 ⊇ k2（嵌套性保证加图只增不减）
- 安全取模：`start = seed % max(1, n - K_MAX + 1)`

---

## 二、实验配置

| 参数 | 值 |
|------|-----|
| Backbone | DINOv2 ViT-B/14 (768 dim) |
| 特征层 | 3, 6, 9, 12 |
| Input size | 448 |
| Gaussian σ | 4 |
| Diff pairs | (3,6), (6,9), (9,12) |
| α (fusion weight) | 0.5 |
| Augmentation | rotate8 (8 angles) |
| Image score | mean(top 1%) |
| Test batch size | 8 |
| kNN | GPU torch matmul |
| Seeds | 0, 2, 7 |
| Metrics | I-AUROC, I-AP, P-AUROC, P-AP |

---

## 三、主实验结果（3-Seed, α=0.5）

### 3.1 MVTec 15 类

| 指标 | k=1 | k=2 | k=4 | k1→k4 Δ |
|------|:---:|:---:|:---:|:-------:|
| I-AUROC | 97.59 | 97.90 | **98.11** | +0.52 |
| I-AP | 98.77 | 98.85 | **99.01** | +0.24 |
| P-AUROC | 97.22 | 97.44 | **97.56** | +0.34 |
| P-AP | 63.28 | 64.14 | **64.73** | +1.45 |

### 3.2 VisA 12 类

| 指标 | k=1 | k=2 | k=4 | k1→k4 Δ |
|------|:---:|:---:|:---:|:-------:|
| I-AUROC | 89.79 | 90.21 | **91.73** | +1.94 |
| I-AP | 90.52 | 90.80 | **91.69** | +1.17 |
| P-AUROC | 97.89 | 98.07 | **98.25** | +0.36 |
| P-AP | 42.73 | 44.47 | **45.97** | +3.24 |

全指标随 k 单调递增。

### 3.3 逐种子明细 + 标准差

#### MVTec

| Seed | k=1 I-AUROC | k=1 P-AP | k=2 I-AUROC | k=2 P-AP | k=4 I-AUROC | k=4 P-AP |
|------|:-----------:|:--------:|:-----------:|:--------:|:-----------:|:--------:|
| 0 | 97.73 | 63.69 | 98.23 | 64.63 | 98.27 | 65.00 |
| 2 | 97.60 | 62.68 | 97.70 | 63.86 | 98.16 | 64.43 |
| 7 | 97.45 | 63.48 | 97.78 | 63.94 | 97.90 | 64.75 |
| **Mean** | **97.59** | **63.28** | **97.90** | **64.14** | **98.11** | **64.73** |
| **σ** | **0.14** | **0.51** | **0.27** | **0.39** | **0.19** | **0.29** |

#### VisA

| Seed | k=1 I-AUROC | k=1 P-AP | k=2 I-AUROC | k=2 P-AP | k=4 I-AUROC | k=4 P-AP |
|------|:-----------:|:--------:|:-----------:|:--------:|:-----------:|:--------:|
| 0 | 90.13 | 43.09 | 90.14 | 44.52 | 91.19 | 46.02 |
| 2 | 89.65 | 42.75 | 90.29 | 44.83 | 91.78 | 45.72 |
| 7 | 89.58 | 42.36 | 90.19 | 44.07 | 92.22 | 46.17 |
| **Mean** | **89.79** | **42.73** | **90.21** | **44.47** | **91.73** | **45.97** |
| **σ** | **0.30** | **0.37** | **0.08** | **0.38** | **0.52** | **0.23** |

### 3.4 Per-Class 3-Seed 平均（k=1）

#### MVTec

| Class | I-AUROC | I-AP | P-AUROC | P-AP |
|-------|:-------:|:----:|:-------:|:----:|
| bottle | 100.00 | 100.00 | 98.97 | 87.55 |
| cable | 95.79 | 97.85 | 96.18 | 67.33 |
| capsule | 93.10 | 98.47 | 98.17 | 50.25 |
| carpet | 100.00 | 100.00 | 99.56 | 74.98 |
| grid | 99.97 | 99.99 | 99.55 | 56.75 |
| hazelnut | 99.76 | 99.86 | 99.46 | 76.70 |
| leather | 100.00 | 100.00 | 99.47 | 51.97 |
| metal_nut | 100.00 | 100.00 | 96.18 | 78.53 |
| pill | 96.45 | 99.37 | 93.82 | 59.02 |
| screw | 88.17 | 95.99 | 98.66 | 49.36 |
| tile | 100.00 | 100.00 | 97.69 | 67.98 |
| toothbrush | 97.78 | 99.22 | 98.85 | 54.81 |
| transistor | 93.70 | 91.00 | 88.17 | 42.05 |
| wood | 99.71 | 99.91 | 96.80 | 72.73 |
| zipper | 99.46 | 99.86 | 96.81 | 59.25 |
| **Mean** | **97.59** | **98.77** | **97.22** | **63.28** |

#### VisA

| Class | I-AUROC | I-AP | P-AUROC | P-AP |
|-------|:-------:|:----:|:-------:|:----:|
| candle | 90.31 | 91.35 | 99.18 | 31.44 |
| capsules | 97.83 | 98.84 | 98.82 | 51.22 |
| cashew | 87.49 | 93.07 | 94.29 | 42.11 |
| chewinggum | 98.15 | 99.25 | 99.51 | 80.92 |
| fryum | 94.02 | 97.28 | 96.04 | 38.17 |
| macaroni1 | 90.26 | 89.44 | 99.30 | 19.62 |
| macaroni2 | 66.65 | 61.42 | 99.14 | 15.24 |
| pcb1 | 93.17 | 92.41 | 99.29 | 77.36 |
| pcb2 | 87.11 | 84.29 | 97.11 | 34.44 |
| pcb3 | 81.09 | 84.07 | 96.68 | 43.31 |
| pcb4 | 97.64 | 97.86 | 96.30 | 30.65 |
| pipe_fryum | 93.72 | 96.94 | 99.06 | 48.34 |
| **Mean** | **89.79** | **90.52** | **97.89** | **42.73** |

### 3.5 Per-Class 3-Seed 平均（k=4）

#### MVTec

| Class | I-AUROC | I-AP | P-AUROC | P-AP |
|-------|:-------:|:----:|:-------:|:----:|
| bottle | 100.00 | 100.00 | 99.11 | 87.89 |
| cable | 96.05 | 97.96 | 96.33 | 67.43 |
| capsule | 94.37 | 98.72 | 98.50 | 53.17 |
| carpet | 100.00 | 100.00 | 99.56 | 74.56 |
| grid | 100.00 | 100.00 | 99.55 | 56.15 |
| hazelnut | 100.00 | 100.00 | 99.57 | 78.91 |
| leather | 100.00 | 100.00 | 99.48 | 52.56 |
| metal_nut | 100.00 | 100.00 | 96.96 | 80.41 |
| pill | 97.19 | 99.49 | 94.28 | 63.00 |
| screw | 91.47 | 97.10 | 98.99 | 54.11 |
| tile | 100.00 | 100.00 | 97.82 | 69.12 |
| toothbrush | 98.06 | 99.35 | 98.94 | 56.06 |
| transistor | 95.07 | 92.67 | 90.15 | 43.47 |
| wood | 99.71 | 99.91 | 96.94 | 73.58 |
| zipper | 99.79 | 99.94 | 97.23 | 60.48 |
| **Mean** | **98.11** | **99.01** | **97.56** | **64.73** |

#### VisA

| Class | I-AUROC | I-AP | P-AUROC | P-AP |
|-------|:-------:|:----:|:-------:|:----:|
| candle | 91.60 | 92.10 | 99.29 | 32.62 |
| capsules | 98.97 | 99.42 | 99.18 | 55.75 |
| cashew | 90.38 | 94.25 | 94.16 | 43.62 |
| chewinggum | 98.25 | 99.28 | 99.45 | 79.91 |
| fryum | 94.94 | 97.64 | 96.54 | 41.33 |
| macaroni1 | 91.83 | 91.07 | 99.43 | 20.51 |
| macaroni2 | 66.30 | 59.67 | 99.37 | 17.10 |
| pcb1 | 94.02 | 92.53 | 99.41 | 80.32 |
| pcb2 | 88.56 | 84.66 | 97.79 | 36.76 |
| pcb3 | 93.88 | 94.61 | 98.08 | 54.26 |
| pcb4 | 97.98 | 98.09 | 97.10 | 38.64 |
| pipe_fryum | 94.07 | 96.97 | 99.20 | 50.82 |
| **Mean** | **91.73** | **91.69** | **98.25** | **45.97** |

---

## 三-B、论文配图

### 图1: 方法框架图

![Method Framework](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/midterm_assets/method_framework.png)

### 图2: 异常检测热力图（Anomaly Map Visualization）

选择 5 个代表性类，每类 2 个样本，展示 α=0.0 (baseline) vs α=0.5 (ours) 的对比：

| 选中类 | 数据集 | 选择原因 |
|--------|--------|--------|
| screw | MVTec | 最难类，展示 diff 对方向敏感物体的效果 |
| transistor | MVTec | 结构性缺陷，展示异常定位精度 |
| metal_nut | MVTec | 几何变形，展示 diff 的优势 |
| pcb1 | VisA | P-AP 提升最大，展示像素级改善 |
| macaroni2 | VisA | 持续弱类，展示方法局限 |

![Heatmap Grid](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/heatmaps/heatmap_grid.png)

**单独样本（代表性示例）：**

screw / scratch_head（diff 对方向敏感物体效果最好）：

![screw](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/heatmaps/heatmap_screw_scratch_head_000.png)

transistor / cut_lead（结构性缺陷定位）：

![transistor](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/heatmaps/heatmap_transistor_cut_lead_000.png)

pcb1 / bad（VisA 像素级改善）：

![pcb1](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/heatmaps/heatmap_pcb1_bad_000.png)

### 图3: α 扫描曲线

![Alpha Scan](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/alpha_scan_curve.png)

MVTec I-AUROC 随 α 单调递增（α=1.0 最优 98.06%），VisA 先升后降（α=0.3 最优 90.22%），α=0.5 是最优折中。

### 图4: Exp1 层间差异判别力分布

**直方图**（F9-F12 pair，正常 vs 异常 patch 的 L2 范数分布）：

screw：

![hist_screw](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp1_interpretability/histograms/hist_screw.png)

metal_nut：

![hist_metal_nut](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp1_interpretability/histograms/hist_metal_nut.png)

carpet：

![hist_carpet](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp1_interpretability/histograms/hist_carpet.png)

**箱线图**（4 个 diff pair + multi_avg 的异常 vs 正常分布）：

screw：

![box_screw](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp1_interpretability/boxplots/box_screw.png)

metal_nut：

![box_metal_nut](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp1_interpretability/boxplots/box_metal_nut.png)

carpet：

![box_carpet](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp1_interpretability/boxplots/box_carpet.png)

### 图5: Exp2 SNR/FPR 对比

![SNR FPR](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/exp2_snr/figures/snr_fpr_combined.png)

multi_avg 在所有类上 SNR 最高、FPR 最低。多对平均降低正常 patch 分布尾部，使异常信号更突出。

### 图6: Per-Class 条形图

MVTec 15 类 I-AUROC（k=1 vs k=4，3-seed avg，α=0.5）：

![MVTec Bar](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/per_class_bar.png)

VisA 12 类 I-AUROC（k=1 vs k=4，3-seed avg，α=0.5）：

![VisA Bar](/data2/zhangheyao/AAA/TRY-7/PromptAD%20dinov2%20complex%20back/figures/visa_per_class_bar.png)

---

## 四、Multi-Diff 消融（3-Seed, k=1, α=0.0 vs α=0.5）

### 4.1 3-Seed 均值对比

#### MVTec

| 指标 | α=0.0 (无diff) | α=0.5 (有diff) | Δ | 提升? |
|------|:----------:|:----------:|:---:|:-----:|
| I-AUROC | 96.94 | **97.59** | +0.65 | ✅ |
| I-AP | 98.52 | **98.77** | +0.25 | ✅ |
| P-AUROC | 97.25 | 97.22 | -0.03 | ≈ |
| P-AP | 62.24 | **63.28** | +1.04 | ✅ |

#### VisA

| 指标 | α=0.0 (无diff) | α=0.5 (有diff) | Δ | 提升? |
|------|:----------:|:----------:|:---:|:-----:|
| I-AUROC | 89.45 | **89.79** | +0.34 | ✅ |
| I-AP | 90.25 | **90.52** | +0.27 | ✅ |
| P-AUROC | 97.92 | 97.89 | -0.03 | ≈ |
| P-AP | 42.11 | **42.73** | +0.62 | ✅ |

### 4.2 逐种子 Δ（I-AUROC）

| Seed | MVTec α=0.0 | MVTec α=0.5 | Δ | VisA α=0.0 | VisA α=0.5 | Δ |
|------|:-----------:|:-----------:|:---:|:-----------:|:-----------:|:---:|
| 0 | 96.89 | 97.73 | +0.84 | 89.76 | 90.13 | +0.37 |
| 2 | 97.16 | 97.60 | +0.44 | 89.68 | 89.65 | -0.03 |
| 7 | 96.77 | 97.45 | +0.68 | 88.90 | 89.58 | +0.68 |

Multi-Diff 在 3-seed × 2 数据集 的 I-AUROC 上 5/6 正增长，P-AP 6/6 全部正增长。

---

## 五、α 扫描（seed=0, k=1）

### 5.1 MVTec

| α | I-AUROC | I-AP | P-AUROC | P-AP |
|---|:-------:|:----:|:-------:|:----:|
| 0.0 | 96.89 | 98.50 | 97.25 | 62.60 |
| 0.3 | 97.50 | 98.75 | 97.26 | 63.41 |
| **0.5** | **97.73** | **98.87** | 97.22 | **63.69** |
| 1.0 | **98.06** | **99.09** | 97.06 | **63.75** |

MVTec: I-AUROC/I-AP/P-AP 随 α 单调递增，α=1.0 最优。

### 5.2 VisA

| α | I-AUROC | I-AP | P-AUROC | P-AP |
|---|:-------:|:----:|:-------:|:----:|
| 0.0 | 89.76 | 90.90 | 97.93 | 42.80 |
| **0.3** | **90.22** | **91.30** | **97.93** | **43.27** |
| 0.5 | 90.13 | 91.13 | 97.87 | 43.09 |
| 1.0 | 89.37 | 90.38 | 97.60 | 41.70 |

VisA: α=0.3 最优，α=0.5 次之，纯 diff (α=1.0) 退化。

### 5.3 数据集差异分析

MVTec 偏好高 α（diff 主导），VisA 偏好低 α（原始主导）。原因：
- MVTec 异常以结构性缺陷为主（裂纹、变形），破坏层间一致性 → diff 敏感
- VisA 异常含颜色/纹理缺陷，不一定改变层间差异 → 需要绝对特征
- α=0.5 是最优折中：MVTec +0.16, VisA -0.06 (vs α=0.3)

---

## 六、可解释性实验

### 6.1 Exp1: 层间差异的异常判别力

对 screw, metal_nut, carpet，用 GT mask 分正常/异常 patch，计算各 diff pair 的 L2 范数分布。

| 类别 | Diff Pair | 正常 μ | 异常 μ | Cohen's d | KL散度 |
|------|-----------|--------|--------|-----------|--------|
| screw | **F9-F12** | 1.051 | **1.089** | **0.597** | **2.393** |
| metal_nut | **F9-F12** | 1.049 | **1.083** | **0.567** | 0.265 |
| carpet | **F9-F12** | 0.996 | **1.089** | **1.452** | **1.741** |

**发现**：
1. 深层差异（F9-F12）判别力最强（Cohen's d 最高）
2. 浅层差异（F3-F6）方向反转（Cohen's d 为负），提供正交信息
3. multi_avg 降方差 40% 但稀释效应量 → 需要与原始特征组合而非替换

### 6.2 Exp2: 多对 Ensemble 的必要性

对 carpet, screw, toothbrush 计算 SNR 和 FPR@80%TPR。

| 类别 | 最优单对 SNR | multi SNR | F9-F12 FPR | multi FPR |
|------|-------------|-----------|------------|-----------|
| carpet | 1.773 | **1.846** | 0.0176 | **0.0099 (↓44%)** |
| screw | 1.083 | **1.131** | 0.2373 | **0.0846 (↓64%)** |
| toothbrush | 1.243 | **1.252** | 0.0513 | **0.0420** |

multi_avg 在所有类上 SNR 最高、FPR 最低。多对平均降低正常 patch 分布尾部，使异常信号更突出。

### 6.3 Pixel 级 Ensemble 机制

融合在 pixel 级而非 score 级进行：`mean(top1% of (αA + (1-α)B))` ≠ `α·mean(top1%A) + (1-α)·mean(top1%B)`。两个信号在真异常位置一致→增强，在假阳性位置不一致→削弱。这使得融合可以超过任一单分支。

---

## 七、与 AnomalyDINO 的对比

### 共同点
- 均使用DINOv2 patch特征、1-NN memory bank、旋转增强和mean(top1%)；
  AnomalyDINO论文主表使用ViT-S/448或S/672，本文使用ViT-B/448。

### 本文独有
1. **Multi-Diff Ensemble**: 3 对层间差异作为额外 1-NN 分支
2. **4 层特征平均**: AnomalyDINO 只用最后一层

### AnomalyDINO 独有
1. **PCA 背景掩码**: 去掉背景 patch（screw 去掉 54%）
2. **per-class 旋转策略**: 方向敏感类不旋转

---

## 八、TokenCut/CSFM 前景建模探索（负结果，2026-07-13）

在 Multi-Diff 基线上实现了跨视图谱前景发现（CSFM）。硬前景版本同时过滤
memory patch并抑制query背景，在 MVTec、seed=0、k=1、alpha=0.5 上由
97.73/98.87/97.22/63.69 降至 94.76/96.94/94.81/56.30，证明硬删除背景会
丢失异常检测所需的正常对应，不应纳入主方法。

进一步验证了不删除任何patch的软约束版本：仅在最近邻距离中加入
`lambda * |objectness_query - objectness_memory|`。5类筛选后选择lambda=0.02，
全15类结果如下：

| 配置 | I-AUROC | I-AP | P-AUROC | P-AP |
|---|---:|---:|---:|---:|
| Multi-Diff baseline | 97.73 | 98.87 | 97.22 | **63.69** |
| 软objectness约束，lambda=0.02 | **97.80** | **98.94** | **97.26** | 63.58 |
| 差值 | +0.07 | +0.07 | +0.04 | -0.11 |

提升仅为随机波动量级且牺牲P-AP，因此同样不作为有效创新点。代码保留为
`--csfm-mode conditioned --objectness-weight 0.02`，用于报告探索过程和复现
负结果。完整日志位于 `logs/conditioned_validation/`。

---

## 九、SASMF可训练融合探索（弃用，2026-07-13）

接受轻量训练后，实现了纹理路由的伪异常引导空间Multi-Diff融合
（TR-SASMF）。模块使用DRAEM Perlin mask与DTD纹理，只训练7分支空间门控，
DINOv2及memory完全冻结。通过正常参考图中心/边界统计自动判断全图纹理；仅
纹理类训练，物体类精确回退baseline，不使用类别名称或人工类别表。

MVTec 1-shot三seed结果：

| 配置 | I-AUROC | I-AP | P-AUROC | P-AP |
|---|---:|---:|---:|---:|
| baseline三seed平均 | **97.59** | **98.77** | 97.22 | 63.28 |
| TR-SASMF三seed平均 | 97.55 | 98.76 | **97.28** | **65.20** |
| 差值 | -0.04 | -0.01 | +0.06 | **+1.91** |

seed0的k=1/2/4 P-AP分别提升+2.29/+1.85/+2.23，P-AUROC也均提升；图像级
AUROC轻微下降0.02/0.13/0.09。但该增益依赖纹理路由，VisA 12个物体类全部
回退baseline，不能视为跨数据集、跨分类/分割任务的通用模块。强制物体伪
异常、object-aware结构伪异常和feature-level伪异常均明显退化。因此
TR-SASMF与CSFM一起撤出最终方法，仅保留为探索归档，不再作为论文贡献。
实现、失败消融和完整表格见`SASMF_IMPLEMENTATION.md`，日志位于
`logs/sasmf_validation/`。

为进一步增强VisA物体类，增加正常紧致度路由的子空间Multi-Diff融合
（NC-SMF）。它拟合4层平均DINO token的99% PCA正常子空间，以正常增强统计
校准PCA残差与Multi-Diff距离，仅对紧致可靠类别进行beta=0.1的像素融合；
图像分数固定使用原Multi-Diff。

| VisA 1-shot三seed平均 | I-AUROC | I-AP | P-AUROC | P-AP |
|---|---:|---:|---:|---:|
| baseline | 89.79 | 90.52 | 97.89 | 42.73 |
| NC-SMF | 89.79 | 90.52 | **98.55** | **44.63** |
| 差值 | 0.00 | 0.00 | **+0.66** | **+1.90** |

seed0的k=1/2/4 P-AP分别提升+2.01/+1.51/+0.31；对应P-AUROC提升
+0.68/+0.48/+0.01，图像指标逐项不变。该结果作为普通DINO patch子空间
对照保留，不进入最终方法。

**创新归属修正：** 对照`TRY-7/SubspaceAD`及其论文后，NC-SMF的普通patch
PCA核心与SubspaceAD高度重合。它保留为有效探索和对照实验，但不再作为本文
独立核心创新点；PCA残差本身必须明确引用SubspaceAD。

随后实现联合层级残差子空间（HRS），只在Multi-Diff的三个有序层级残差
`[norm(f3-f6); norm(f6-f9); norm(f9-f12)]`上拟合PCA。该分支建模正常patch
跨层演化轨迹，而非普通DINO外观特征；与Multi-Diff的局部1-NN残差距离
融合。数据集级权重设置为MVTec beta=0.01、VisA beta=0.05。HRS实验中
TR-SASMF、NC-SMF与CSFM全部关闭。

| VisA 1-shot三seed平均 | I-AUROC | I-AP | P-AUROC | P-AP |
|---|---:|---:|---:|---:|
| Multi-Diff | 89.79 | 90.52 | 97.89 | 42.73 |
| Multi-Diff + HRS | **90.61** | **91.10** | **98.46** | **44.49** |
| 差值 | **+0.82** | **+0.58** | **+0.57** | **+1.76** |

三个seed的四项指标逐项提升。MVTec使用更保守的beta=0.01，三seed平均为
97.61/98.72/97.31/63.40，相对baseline变化+0.02/-0.05/+0.09/+0.12；除
I-AP轻微下降0.05外，分类AUROC和两个分割指标均提升。方法、数据集级参数、
权重消融、SubspaceAD边界与日志见`HRS_IMPLEMENTATION.md`。

### 最终方法收敛

最终主线仅保留两个相互衔接的组件：

1. **Multi-Diff**：以多段DINO层级差分的局部1-NN距离补充普通patch距离。
2. **HRS**：在同一组有序层级残差上建模联合正常子空间，以全局轨迹偏离
   补充Multi-Diff的局部最近邻判别。

CSFM与TR-SASMF因不通用而弃用；NC-SMF因普通patch PCA与SubspaceAD核心
重合而仅作对照。最终实验命令不启用`--sasmf`、CSFM或`--subspace`。

---

## 十、SubspaceAD-B/448 同预算复现（seed=0，2026-07-13）

为避免将本文的DINOv2-B/448结果直接与SubspaceAD论文中DINOv2-G/672、约
1.1B参数的主结果比较，在本地SubspaceAD代码上进行了同backbone、同输入
分辨率的复现，并补齐双方缺失的共同指标。

### 10.1 评测口径与实现

- 双方均使用DINOv2-B/14、448×448、1-shot、seed=0和mean(top 1%)图像分数。
- SubspaceAD使用其推荐层`-4,-5`、99%解释方差PCA和原始30次随机旋转设置；
  按仓库默认配置，`transistor`属于不旋转类别。
- 本文方法使用4层`[3,6,9,12]`、rotate8（原图+7个固定旋转）、
  Multi-Diff α=0.5和HRS数据集级β（MVTec 0.01、VisA 0.05）。
- 给SubspaceAD补充Pixel AP输出，给本文代码补充AU-PRO；AU-PRO双方使用完全
  相同的连通域、FPR上限0.3、300个FPR线性采样点实现。
- 本轮按当前实验约定暂不对齐具体1-shot参考图：SubspaceAD按随机打乱取样，
  本文按排序后的seed偏移取样。因此它是**模型预算对齐的单seed初步对照**，
  后续完整3-seed结果仍沿用各方法自身的seed取样协议，不宣称逐图配对。

### 10.2 单seed结果

| Dataset | Method | I-AUROC | I-AP | P-AUROC | P-AP | AU-PRO |
|---|---|---:|---:|---:|---:|---:|
| MVTec | SubspaceAD-B/448, 30 random rotations | 92.95 | 95.63 | 96.89 | 52.18 | 93.26 |
| MVTec | **Multi-Diff + HRS-B/448, rotate8** | **97.80** | **98.88** | **97.30** | **63.83** | **94.14** |
| MVTec | 差值 | +4.85 | +3.25 | +0.41 | +11.65 | +0.88 |
| VisA | SubspaceAD-B/448, 30 random rotations | 85.36 | 83.31 | 97.34 | 23.42 | 92.44 |
| VisA | **Multi-Diff + HRS-B/448, rotate8** | **90.68** | **91.42** | **98.44** | **44.49** | **93.66** |
| VisA | 差值 | +5.32 | +8.11 | +1.10 | +21.07 | +1.22 |

在当前单seed模型预算对齐实验中，Multi-Diff+HRS在两个数据集的五项共同指标
上均优于SubspaceAD-B/448，同时只使用8个参考视图而非最多31个视图。该结果
解决了“引用SubspaceAD的子空间思想但同规格指标跑不过它”的主要风险。本段
属于单seed阶段记录；论文最终主表口径已由第11.4节取代，不再把SubspaceAD
官方G/672作为主比较行，而是采用AnomalyDINO原表基线、SubspaceAD-B/448
本地复现和本文方法组成六共同指标主表。

完整日志：

- 本文MVTec：`logs/sasmf_validation/mvtec_full_hrs_a001_s0_with_pro.log`
- 本文VisA：`logs/sasmf_validation/visa_full_hrs_a005_s0_with_pro.log`
- SubspaceAD MVTec：`TRY-7/SubspaceAD/logs_b448_mvtec_s0.log`
- SubspaceAD VisA：`TRY-7/SubspaceAD/logs_b448_visa_s0.log`

---

## 十一、论文全指标正式重跑（3 seeds × 1/2/4-shot，2026-07-13）

为补齐AU-PRO、I-F1-max和P-F1-max，按seed 0/2/7重新运行了以下四组实验：

1. Multi-Diff + HRS最终方案；
2. 去掉PCA/HRS，保留Multi-Diff；
3. 同时去掉PCA/HRS和Multi-Diff（alpha=0的普通patch基线）；
4. SubspaceAD-B/448，原始30次随机旋转。

每组包含MVTec/VisA、1/2/4-shot共18个run，四组总计72个run、972个类别
评测。全部run正常结束，无ERROR、Traceback、OOM或类别缺失。

### 11.1 指标定义

- I-F1-max与P-F1-max严格采用AnomalyDINO定义：在完整precision-recall曲线
  上逐点计算`2PR/(P+R)`并取最大有限值。
- AP和F1-max从同一次PR曲线计算，避免像素数组重复排序；AP与sklearn的
  non-interpolated average precision定义一致。
- AU-PRO采用连通域region overlap、FPR上限0.3和300个FPR线性采样点。
- 表中均值先对类别宏平均，再对三个seed取平均；`±`为三个seed的总体标准差。

完整逐shot七指标结果表和消融增量表见`PAPER_METRICS_RESULTS.md`；逐run和汇总CSV分别为
`logs/paper_metrics/paper_metrics_raw.csv`和
`logs/paper_metrics/paper_metrics_3seed_summary.csv`。

### 11.2 最终方案与SubspaceAD-B/448

| Dataset | Shot | Method | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | AU-PRO |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| MVTec | 1 | Final | 97.61 | 98.72 | 96.64 | 97.31 | 63.40 | 63.60 | 94.17 |
| MVTec | 1 | SubspaceAD-B/448 | 93.07 | 95.72 | 94.72 | 96.84 | 52.11 | 56.17 | 93.31 |
| MVTec | 2 | Final | 97.88 | 98.82 | 96.87 | 97.49 | 64.13 | 64.05 | 94.49 |
| MVTec | 2 | SubspaceAD-B/448 | 93.35 | 96.15 | 94.98 | 97.08 | 53.17 | 57.31 | 93.73 |
| MVTec | 4 | Final | 98.09 | 98.99 | 97.31 | 97.59 | 64.67 | 64.40 | 94.68 |
| MVTec | 4 | SubspaceAD-B/448 | 94.90 | 97.28 | 96.01 | 97.24 | 54.55 | 58.30 | 93.97 |
| VisA | 1 | Final | 90.61 | 91.10 | 87.53 | 98.46 | 44.49 | 49.06 | 94.13 |
| VisA | 1 | SubspaceAD-B/448 | 85.05 | 83.42 | 84.32 | 97.24 | 23.19 | 33.12 | 92.20 |
| VisA | 2 | Final | 90.81 | 91.19 | 87.79 | 98.54 | 45.66 | 50.30 | 94.25 |
| VisA | 2 | SubspaceAD-B/448 | 86.96 | 85.26 | 85.28 | 97.48 | 25.05 | 35.09 | 92.81 |
| VisA | 4 | Final | 92.21 | 92.12 | 89.17 | 98.65 | 46.87 | 51.33 | 94.49 |
| VisA | 4 | SubspaceAD-B/448 | 88.05 | 86.61 | 86.17 | 97.62 | 26.48 | 36.76 | 93.14 |

最终方案在两个数据集、三个shot的七项指标上均超过同规格SubspaceAD-B/448。
尤其P-AP优势为MVTec +10.12至+11.29、VisA +20.39至+21.30；AU-PRO优势为
MVTec +0.71至+0.86、VisA +1.35至+1.93。

### 11.3 消融结论与边界

- Multi-Diff在MVTec三个shot显著提升图像指标和P-AP/P-F1max；P-AUROC与
  AU-PRO约持平。VisA k=1/2总体正收益，k=4的I-AUROC/I-AP/P-AUROC分别
  轻微下降0.18/0.30/0.08，但F1、P-AP和AU-PRO仍提升。
- HRS在VisA三个shot的七项指标全部提升：P-AP提升+1.76/+1.18/+0.90，
  AU-PRO提升+1.66/+1.18/+0.95，证明其主要贡献集中在复杂物体数据集。
- HRS在MVTec k=1基本为小幅正收益；k=2/4只对P-AUROC、AU-PRO及部分
  P-F1max有极小提升，其余指标变化为-0.15至+0.05。论文中应将其描述为
  “VisA显著、MVTec近似中性”，不能声称所有数据集/shot逐项提升。

实验日志目录：

- 最终方案：`logs/paper_metrics/stage1_final/`
- 去HRS：`logs/paper_metrics/stage2_no_hrs/`
- 去HRS和Multi-Diff：`logs/paper_metrics/stage3_no_hrs_no_md/`
- SubspaceAD：`TRY-7/SubspaceAD/logs_paper_metrics/stage4_b448/`
- SubspaceAD原始CSV：`TRY-7/SubspaceAD/results_paper_metrics/stage4_b448/`

### 11.4 论文主比较表最终口径（2026-07-13）

论文主表沿用AnomalyDINO报告的六项共同指标：I-AUROC、I-F1max、I-AP、
P-AUROC、P-F1max和P-AUPRO。AnomalyDINO论文把最后一项写作PRO，但其
官方代码实际计算FPR不超过0.3时的归一化AU-PRO。P-AP不进入跨论文主表，
继续保留在第11.2节的同规格全指标结果和组件消融中。

下表记录主比较中最关键的DINOv2方法。AnomalyDINO-S/448和S/672数值直接
引自其论文Table 2/3；SubspaceAD-B/448和Final为本文本地三个run结果。完整
展开的SPADE、PaDiM、PatchCore、GraphCore、WinCLIP+、ADPℓ和APRIL-GAN
行见`PAPER_TABLES.md`。

#### MVTec AD

| Method | **Classification** |  |  | **Segmentation** |  |  |
|---|---:|---:|---:|---:|---:|---:|
|  | AUROC | F1-max | AP | AUROC | F1-max | PRO |
| **1-shot** |  |  |  |  |  |  |
| AnomalyDINO-S/448† | 96.5 ± 0.4 | 96.0 ± 0.2 | 98.1 ± 0.3 | 96.3 ± 0.1 | 57.9 ± 0.8 | 91.7 ± 0.1 |
| AnomalyDINO-S/672† | 96.6 ± 0.4 | 95.8 ± 0.5 | 98.2 ± 0.2 | 96.8 ± 0.1 | 60.2 ± 1.1 | 92.7 ± 0.1 |
| SubspaceAD-B/448‡ | 93.07 ± 0.61 | 94.72 ± 0.21 | 95.72 ± 0.17 | 96.84 ± 0.06 | 56.17 ± 0.36 | 93.31 ± 0.06 |
| **Final-B/448‡** | **97.61 ± 0.16** | **96.64 ± 0.13** | **98.72 ± 0.12** | **97.31 ± 0.11** | **63.60 ± 0.44** | **94.17 ± 0.12** |
| **2-shot** |  |  |  |  |  |  |
| AnomalyDINO-S/448† | 96.7 ± 0.8 | 96.5 ± 0.4 | 98.1 ± 0.7 | 96.5 ± 0.2 | 58.5 ± 0.5 | 92.0 ± 0.2 |
| AnomalyDINO-S/672† | 96.9 ± 0.7 | 96.1 ± 0.3 | 98.2 ± 0.5 | 97.0 ± 0.2 | 61.0 ± 0.5 | 93.1 ± 0.2 |
| SubspaceAD-B/448‡ | 93.35 ± 0.14 | 94.98 ± 0.21 | 96.15 ± 0.44 | 97.08 ± 0.07 | 57.31 ± 0.10 | 93.73 ± 0.10 |
| **Final-B/448‡** | **97.88 ± 0.24** | **96.87 ± 0.27** | **98.82 ± 0.23** | **97.49 ± 0.02** | **64.05 ± 0.40** | **94.49 ± 0.06** |
| **4-shot** |  |  |  |  |  |  |
| AnomalyDINO-S/448† | 97.6 ± 0.1 | 97.0 ± 0.3 | 98.4 ± 0.3 | 96.7 ± 0.1 | 59.2 ± 0.4 | 92.4 ± 0.1 |
| AnomalyDINO-S/672† | 97.7 ± 0.2 | 96.6 ± 0.0 | 98.7 ± 0.1 | 97.2 ± 0.1 | 61.8 ± 0.1 | 93.4 ± 0.1 |
| SubspaceAD-B/448‡ | 94.90 ± 0.32 | 96.01 ± 0.34 | 97.28 ± 0.45 | 97.24 ± 0.01 | 58.30 ± 0.07 | 93.97 ± 0.05 |
| **Final-B/448‡** | **98.09 ± 0.19** | **97.31 ± 0.17** | **98.99 ± 0.17** | **97.59 ± 0.02** | **64.40 ± 0.26** | **94.68 ± 0.04** |

#### VisA

| Method | **Classification** |  |  | **Segmentation** |  |  |
|---|---:|---:|---:|---:|---:|---:|
|  | AUROC | F1-max | AP | AUROC | F1-max | PRO |
| **1-shot** |  |  |  |  |  |  |
| AnomalyDINO-S/448† | 85.6 ± 1.5 | 83.1 ± 1.1 | 86.6 ± 1.3 | 97.5 ± 0.1 | 41.9 ± 0.5 | 90.7 ± 0.5 |
| AnomalyDINO-S/672† | 87.4 ± 1.2 | 84.3 ± 0.5 | 89.0 ± 1.0 | 97.8 ± 0.1 | 45.1 ± 0.9 | 92.5 ± 0.5 |
| SubspaceAD-B/448‡ | 85.05 ± 0.72 | 84.32 ± 0.42 | 83.42 ± 0.60 | 97.24 ± 0.13 | 33.12 ± 0.57 | 92.20 ± 0.17 |
| **Final-B/448‡** | **90.61 ± 0.07** | **87.53 ± 0.29** | **91.10 ± 0.24** | **98.46 ± 0.04** | **49.06 ± 0.12** | **94.13 ± 0.34** |
| **2-shot** |  |  |  |  |  |  |
| AnomalyDINO-S/448† | 88.3 ± 1.8 | 84.8 ± 1.2 | 89.2 ± 1.3 | 97.8 ± 0.1 | 44.2 ± 0.3 | 91.7 ± 0.5 |
| AnomalyDINO-S/672† | 89.7 ± 1.3 | 86.3 ± 1.2 | 90.7 ± 0.8 | 98.0 ± 0.1 | 47.6 ± 0.5 | 93.4 ± 0.6 |
| SubspaceAD-B/448‡ | 86.96 ± 0.56 | 85.28 ± 0.03 | 85.26 ± 0.38 | 97.48 ± 0.06 | 35.09 ± 0.58 | 92.81 ± 0.16 |
| **Final-B/448‡** | **90.81 ± 0.22** | **87.79 ± 0.27** | **91.19 ± 0.20** | **98.54 ± 0.05** | **50.30 ± 0.06** | **94.25 ± 0.53** |
| **4-shot** |  |  |  |  |  |  |
| AnomalyDINO-S/448† | 91.3 ± 0.8 | 87.5 ± 1.0 | 91.8 ± 0.7 | 98.0 ± 0.0 | 46.1 ± 0.3 | 92.5 ± 0.2 |
| AnomalyDINO-S/672† | **92.6 ± 0.9** | 88.8 ± 0.9 | **92.9 ± 0.7** | 98.2 ± 0.0 | 49.4 ± 0.3 | 94.1 ± 0.1 |
| SubspaceAD-B/448‡ | 88.05 ± 1.52 | 86.17 ± 0.61 | 86.61 ± 1.94 | 97.62 ± 0.04 | 36.76 ± 0.41 | 93.14 ± 0.26 |
| **Final-B/448‡** | 92.21 ± 0.48 | **89.17 ± 0.47** | 92.12 ± 0.38 | **98.65 ± 0.01** | **51.33 ± 0.28** | **94.49 ± 0.19** |

†为AnomalyDINO论文报告值；‡为本文本地结果。跨论文†行与本地‡行的backbone、
分辨率和参考样本选择不同，只用于横向定位。严格受控结论主要来自B/448规格
下的SubspaceAD与本文方法比较。VisA 4-shot不能表述为全面领先：本文相对
AnomalyDINO-S/672的I-AUROC低0.39、I-AP低0.78，但I-F1max及三项像素级指标更高。

---

## 十二、文件索引

### 核心代码
- `vad_only.py` — 纯 DINOv2 VAD 推理脚本
- `dinov2_vad.py` — DINOv2 VAD 核心库

### 实验日志（`PromptAD dinov2 complex back/logs/`）
- `mvtec_s{0,2,7}_k{1,2,4}_a05.log` — MVTec 3-seed × 3-k 主实验 (α=0.5)
- `visa_s{0,2,7}_k{1,2,4}_a05.log` — VisA 3-seed × 3-k 主实验 (α=0.5)
- `mvtec_s{0,2,7}_k1_nomd.log` — MVTec 3-seed 消融 (α=0.0)
- `visa_s{0,2,7}_k1_nomd.log` — VisA 3-seed 消融 (α=0.0)
- `mvtec_s0_k1_purediff.log` — MVTec α=1.0 纯 diff 实验
- `visa_s0_k1_purediff.log` — VisA α=1.0 纯 diff 实验

### 可解释性实验
- `exp1_interpretability.py` — Cohen's d 分析
- `exp2_snr.py` — SNR/FPR 分析

---

## 十三、HRS通用化优化验证（2026-07-13）

目标是让HRS不仅在VisA有效，也稳定改善MVTec图像分类与像素分割。所有候选先用
1-shot seed0筛选，只有通过者才补跑seed2/7；未改动Multi-Diff、参考图或评价协议。

### 13.1 已验证候选

1. **MP-HRS（保留残差幅值）**：将三段单位方向残差改成原始层差。MVTec seed0
   在beta=0.01时为97.77/98.87/96.65/97.29/63.22/63.64/94.09，P-AP较原
   HRS下降0.61，纹理类退化明显；VisA也弱于方向HRS。判定失败，不扩3-seed。
2. **Dual-HRS（Q/SPE + Hotelling T²）**：Q检测子空间外偏离，T²检测正常
   主子空间内部的极端系数；两者分别用正常patch的median-to-q99标定后融合。
3. **分支保持式图像池化**：分别对Multi-Diff和HRS做top-1%再融合。MVTec
   seed0 I-AUROC从97.82降至97.79、I-F1max从96.77降至96.71，判定失败并
   已从代码删除。
4. **只增不减的残差融合**：使用`B + beta*ReLU(H-B)`。两个数据集逐值等于
   线性融合，说明当前标定下HRS在有效位置本来就主要提供正修正；判定冗余并
   已从代码删除。

### 13.2 Dual-HRS 1-shot三seed结果

MVTec使用`beta=0.02, T2 weight=0.25`，VisA使用
`beta=0.10, T2 weight=0.50`。下表差值均相对原Q-HRS，而非相对Multi-Diff。

| Dataset | Method | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | AU-PRO |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MVTec | Q-HRS | 97.607 | 98.717 | 96.637 | 97.307 | 63.403 | 63.597 | 94.167 |
| MVTec | Dual-HRS | 97.607 | 98.693 | 96.653 | 97.340 | 63.423 | 63.637 | 94.190 |
| MVTec | 差值 | -0.000 | -0.023 | +0.017 | +0.033 | +0.020 | +0.040 | +0.023 |
| VisA | Q-HRS | 90.610 | 91.100 | 87.530 | 98.460 | 44.493 | 49.057 | 94.133 |
| VisA | Dual-HRS | 90.693 | 91.180 | 87.557 | 98.477 | 44.533 | 49.093 | 94.340 |
| VisA | 差值 | +0.083 | +0.080 | +0.027 | +0.017 | +0.040 | +0.037 | +0.207 |

MVTec的P-AUROC、P-AP、P-F1max、AU-PRO在三个seed上方向一致地提高，
I-F1max也小幅提高，但I-AUROC均值不变且I-AP三个seed均下降。因此Dual-HRS
改善了MVTec分割，却仍未达到“分类与分割全部稳定受益”的预设门槛。VisA七项
三seed均值全部提高，其中AU-PRO提升0.207。

### 13.3 当前决定

- 论文主结果暂不替换，仍使用已完成1/2/4-shot三seed的Q-HRS，避免用一次
  1-shot测试集筛选结果重写完整主表。
- Dual-HRS作为干净、可复现的候选消融保留：`--hrs-score dual`配合
  `--hrs-t2-weight`；默认`--hrs-score q`确保旧结果不变。
- Dual-HRS不是独立的新数学创新，Q/T²联合监控是经典统计过程控制思想；若写入
  论文，只能作为“层级轨迹的双统计判别”实现细节，核心创新仍是建模对象。
- MP-HRS、分支保持式池化和残差融合均不得写成有效模块或进入最终框架图。

日志位于`logs/hrs_mp_screen/`和`logs/hrs_dual_screen/`；当前CPU回归测试为
22项全部通过。
