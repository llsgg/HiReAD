"""
DINOv2-based Vision-guided Anomaly Detection (VAD) module.

This module provides a drop-in replacement for PromptAD's CLIP-based VAD branch.
It extracts DINOv2 patch features from normal reference images to build a memory
bank, and computes anomaly maps via nearest-neighbor matching at test time.

Key design:
  - Frozen DINOv2 backbone, no trainable parameters.
  - All inference under torch.inference_mode().
  - Cosine similarity in float32 for numerical stability.
  - Chunked computation to avoid OOM on large memory banks.
"""

import math
import os
import hashlib
from dataclasses import dataclass
from typing import Optional, Tuple, Union, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class AugmentationSpec:
    """Geometric transform used to create one reference-memory view."""

    angle: float = 0.0
    hflip: bool = False


@dataclass
class SpectralMaskConfig:
    """Configuration for cross-view spectral foreground discovery.

    The graph is built from the final selected DINOv2 layer.  ``topk`` keeps
    the graph sparse, while four-neighbour spatial edges keep it connected.
    All thresholds operate on normal-reference statistics only.
    """

    cosine_threshold: float = 0.45
    topk: int = 32
    affinity_power: float = 2.0
    spatial_weight: float = 0.05
    temperature: float = 0.35
    gap_threshold: float = 0.01
    min_area: float = 0.08
    max_area: float = 0.92
    min_view_consistency: float = 0.55
    max_border_fraction: float = 0.65
    hard_memory_threshold: float = 0.50
    memory_gate_threshold: float = 0.50
    query_mode: str = "spectral"  # spectral | prototype
    mask_strength: float = 1.0
    use_cross_view_consensus: bool = True
    use_reference_guidance: bool = True
    use_confidence_gate: bool = True
    filter_memory: bool = True
    mask_query: bool = True
    condition_matching: bool = False
    objectness_weight: float = 0.05


@dataclass
class SpectralForegroundState:
    """Normal-reference foreground prior used during query inference."""

    config: SpectralMaskConfig
    foreground_prototype: torch.Tensor
    background_prototype: torch.Tensor
    reference_gate: float
    foreground_ratio: float
    average_gap: float
    view_consistency: float
    canonical_probabilities: List[torch.Tensor]
    grid_size: Tuple[int, int]
    memory_objectness: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# DINOv2 feature extractor
# ---------------------------------------------------------------------------

class DINOv2FeatureExtractor:
    """Wraps a frozen DINOv2 model for patch-token extraction.

    Parameters
    ----------
    model_name : str
        DINOv2 model name, e.g. ``dinov2_vitb14``, ``dinov2_vits14``.
    input_size : int
        Images are resized so the shorter edge equals *input_size*, then
        center-cropped to a multiple of ``patch_size``.
    layer : int
        Which intermediate layer to return.  ``-1`` (default) = last layer.
    device : str
        Device to place the model on.
    """

    # ImageNet normalisation constants (DINOv2 default)
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        input_size: int = 518,
        layer: Union[int, List[int]] = -1,
        device: str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.input_size = input_size
        self.device = device

        # Normalise layer spec: -1 => [last]; int => [that layer from end];
        # list => explicit layer indices (1-based from start, e.g. [3,6,9,12])
        n_blocks = 12  # ViT-B has 12 blocks; will be updated after load
        if isinstance(layer, int):
            if layer == -1:
                self.layers: List[int] = [n_blocks]  # placeholder, corrected after load
            else:
                self.layers = [layer]
        else:
            self.layers = list(layer)

        # Load DINOv2 from local cache (falls back to online hub)
        hub_dir = os.path.expanduser("~/.cache/torch/hub")
        local_repo = os.path.join(hub_dir, "facebookresearch_dinov2_main")
        if os.path.isdir(local_repo):
            self.model = torch.hub.load(
                local_repo, model_name, source="local"
            )
        else:
            self.model = torch.hub.load(
                "facebookresearch/dinov2", model_name
            )

        self.model.eval()
        self.model.requires_grad_(False)
        self.model = self.model.to(device)

        self.patch_size: int = self.model.patch_size
        self.embed_dim: int = self.model.embed_dim
        self.n_blocks: int = len(self.model.blocks)

        # Correct layer indices if they were placeholders
        if isinstance(layer, int) and layer == -1:
            self.layers = [self.n_blocks]  # last layer (1-based)
        # Convert 1-based indices to 0-based for internal use
        self._layer_indices_0based = [l - 1 for l in self.layers]

        # n_register_tokens (DINOv2-reg models); 0 for vanilla DINOv2
        self.n_register_tokens: int = getattr(
            self.model, "num_register_tokens", 0
        )

        print(f"[DINOv2] model={model_name}, blocks={self.n_blocks}, "
              f"layers={self.layers}, patch={self.patch_size}, dim={self.embed_dim}")

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Preprocess a batch of images for DINOv2.

        Parameters
        ----------
        images : Tensor[B, C, H, W]  (already a tensor, any normalisation)
            OR  Tensor[B, H, W, C] uint8 (raw pixel array)

        Returns
        -------
        preprocessed : Tensor[B, C, H_crop, W_crop]
        grid_size : (h_patch, w_patch)
        """
        from torchvision import transforms

        # Fast path: input is already fully preprocessed by load_images_direct_448
        # (float CHW tensor, ImageNet-normalised, spatial dims already multiples
        # of patch_size). Re-running resize/denorm/renorm here would double-
        # process the image and distort features, so pass it through unchanged.
        if (
            torch.is_tensor(images)
            and images.dtype != torch.uint8
            and images.ndim == 4
            and images.shape[1] == 3
            and images.shape[2] % self.patch_size == 0
            and images.shape[3] % self.patch_size == 0
            and float(images.min()) < -0.5
        ):
            grid_h = images.shape[2] // self.patch_size
            grid_w = images.shape[3] // self.patch_size
            return images, (grid_h, grid_w)

        # Convert to float [0,1] if needed
        if images.dtype == torch.uint8:
            imgs = images.float() / 255.0
        else:
            imgs = images.float()

        # Handle [B, H, W, C] -> [B, C, H, W]
        if imgs.ndim == 4 and imgs.shape[-1] in (1, 3):
            imgs = imgs.permute(0, 3, 1, 2)

        # Denormalize from CLIP normalisation if values are outside [0,1]
        # (Heuristic: if min < -0.5, assume normalised)
        if imgs.min() < -0.5:
            clip_mean = torch.tensor(
                [0.48145466, 0.4578275, 0.40821073],
                device=imgs.device, dtype=imgs.dtype,
            ).view(1, 3, 1, 1)
            clip_std = torch.tensor(
                [0.26862954, 0.26130258, 0.27577711],
                device=imgs.device, dtype=imgs.dtype,
            ).view(1, 3, 1, 1)
            imgs = imgs * clip_std + clip_mean  # back to [0, 1]

        # Clamp to valid range
        imgs = imgs.clamp(0.0, 1.0)

        # Resize shorter edge to input_size
        b, c, h, w = imgs.shape
        if h <= w:
            new_h = self.input_size
            new_w = int(w * self.input_size / h)
        else:
            new_w = self.input_size
            new_h = int(h * self.input_size / w)
        imgs = F.interpolate(
            imgs, size=(new_h, new_w),
            mode="bilinear", align_corners=False,
        )

        # Center crop to multiple of patch_size
        crop_h = new_h - (new_h % self.patch_size)
        crop_w = new_w - (new_w % self.patch_size)
        top = (new_h - crop_h) // 2
        left = (new_w - crop_w) // 2
        imgs = imgs[:, :, top:top + crop_h, left:left + crop_w]

        # Normalise with ImageNet stats
        mean = torch.tensor(
            self.MEAN, device=imgs.device, dtype=imgs.dtype,
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            self.STD, device=imgs.device, dtype=imgs.dtype,
        ).view(1, 3, 1, 1)
        imgs = (imgs - mean) / std

        grid_h = crop_h // self.patch_size
        grid_w = crop_w // self.patch_size
        return imgs, (grid_h, grid_w)

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def extract_patch_tokens(
        self, images: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], Tuple[int, int]]:
        """Extract L2-normalised patch tokens from a batch of images.

        Parameters
        ----------
        images : Tensor[B, C, H, W] or Tensor[B, H, W, C]

        Returns
        -------
        patch_features_list : List[Tensor[B, H_patch, W_patch, C]]
            One tensor per selected layer (float32, L2-normalised).
        grid_size : (h_patch, w_patch)
        """
        preprocessed, grid = self.preprocess(images)
        preprocessed = preprocessed.to(self.device)

        # Get all intermediate layers in one forward pass
        all_layers = self.model.get_intermediate_layers(
            preprocessed, n=self.n_blocks, reshape=True,
        )  # tuple of (B, C, H, W), length = n_blocks

        # Select desired layers and normalise
        features_list = []
        for idx_0 in self._layer_indices_0based:
            feat = all_layers[idx_0]  # (B, C, H, W)
            feat = feat.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
            feat = F.normalize(feat.float(), dim=-1)
            features_list.append(feat)

        return features_list, grid

    @torch.inference_mode()
    def extract_patch_tokens_raw(
        self, images: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], Tuple[int, int]]:
        """Extract RAW (un-normalised) patch tokens from a batch of images.

        Same as extract_patch_tokens but WITHOUT L2 normalisation.
        Used for PCA foreground masking.
        """
        preprocessed, grid = self.preprocess(images)
        preprocessed = preprocessed.to(self.device)

        # DINOv2 applies its final LayerNorm to every returned intermediate
        # layer by default.  PCA/energy experiments need the actual residual
        # stream, hence norm=False is essential here.
        all_layers = self.model.get_intermediate_layers(
            preprocessed, n=self.n_blocks, reshape=True, norm=False,
        )

        features_list = []
        for idx_0 in self._layer_indices_0based:
            feat = all_layers[idx_0]  # (B, C, H, W)
            feat = feat.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
            features_list.append(feat)  # NOT normalised

        return features_list, grid

    @torch.inference_mode()
    def extract_cls_token(
        self, images: torch.Tensor,
    ) -> torch.Tensor:
        """Extract L2-normalised CLS token from DINOv2.

        Parameters
        ----------
        images : Tensor[B, C, H, W]

        Returns
        -------
        cls_token : Tensor[B, C]  (L2-normalised, float32)
        """
        preprocessed, _ = self.preprocess(images)
        preprocessed = preprocessed.to(self.device)

        out = self.model.forward_features(preprocessed)
        cls = out["x_norm_clstoken"]  # [B, C]
        cls = F.normalize(cls.float(), dim=-1)
        return cls

    @torch.inference_mode()
    def extract_patch_tokens_flat(
        self, images: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], Tuple[int, int]]:
        """Same as *extract_patch_tokens* but returns flattened tokens per layer.

        Returns
        -------
        patch_features_list : List[Tensor[B, N_patch, C]]
        grid_size : (h_patch, w_patch)
        """
        features_list, grid = self.extract_patch_tokens(images)
        flat_list = []
        for feat in features_list:
            b, h, w, c = feat.shape
            flat_list.append(feat.reshape(b, h * w, c))
        return flat_list, grid


# ---------------------------------------------------------------------------
# Memory bank construction
# ---------------------------------------------------------------------------

def get_augmentation_specs(
    augment: bool = False,
    augment_mode: str = "flip",
) -> List[AugmentationSpec]:
    """Return transforms in exactly the order used by memory expansion."""
    if not augment:
        return [AugmentationSpec()]
    if augment_mode == "flip":
        return [AugmentationSpec(), AugmentationSpec(hflip=True)]
    if augment_mode == "rotate":
        return [AugmentationSpec(angle=a) for a in (0, 90, 180, 270)]
    if augment_mode == "rotate8":
        return [AugmentationSpec(angle=a) for a in range(0, 360, 45)]
    if augment_mode == "flip_rotate":
        return [
            AugmentationSpec(angle=a, hflip=flip)
            for flip in (False, True)
            for a in (0, 90, 180, 270)
        ]
    raise ValueError(f"Unknown augmentation mode: {augment_mode}")

def expand_reference_images(
    reference_images: torch.Tensor,
    augment: bool = False,
    augment_mode: str = "flip",
) -> torch.Tensor:
    """Expand reference images with augmented copies.

    Parameters
    ----------
    reference_images : Tensor[N, C, H, W]
    augment : bool
    augment_mode : str
        ``flip`` = horizontal flip only (N×2)
        ``rotate`` = 90°/180°/270° rotation (N×4)
        ``flip_rotate`` = flip + rotation (N×8)

    Returns
    -------
    expanded_images : Tensor[N_expanded, C, H, W]
    """
    if not augment:
        return reference_images

    n = reference_images.shape[0]
    specs = get_augmentation_specs(augment=True, augment_mode=augment_mode)
    image_list = []
    for i in range(n):
        img = reference_images[i]
        for spec in specs:
            transformed = torch.flip(img, dims=[-1]) if spec.hflip else img
            image_list.append(_rotate_tensor(transformed, spec.angle))

    n_total = len(image_list)
    aug_count = n_total - n
    print(f"[DINO-VAD] Memory expanded: {n_total} images "
          f"({n} original + {aug_count} augmented, mode={augment_mode if augment else 'none'})")
    return torch.stack(image_list, dim=0)


def _rotate_tensor(img: torch.Tensor, angle: float) -> torch.Tensor:
    """Rotate a [C, H, W] tensor by arbitrary angle, preserving output shape.

    Uses cv2.warpAffine internally (same as AnomalyDINO), so the output
    has the same H×W as the input regardless of angle. Empty border regions
    are filled with reflect padding.
    """
    if angle == 0:
        return img
    if angle % 360 == 0:
        return img

    import cv2
    import numpy as np

    # Convert [C, H, W] tensor → [H, W, C] numpy (uint8 for cv2)
    c, h, w = img.shape
    img_np = img.detach().cpu().permute(1, 2, 0).numpy()

    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img_np, rot_mat, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    if rotated.ndim == 2:
        rotated = rotated[:, :, None]

    # Back to [C, H, W] tensor on original device/dtype
    result = torch.from_numpy(rotated).permute(2, 0, 1).to(img.device, dtype=img.dtype)
    return result


def _transform_map(
    probability: torch.Tensor,
    spec: AugmentationSpec,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply a reference augmentation to a 2-D soft mask.

    ``expand_reference_images`` applies horizontal flip followed by rotation.
    The inverse therefore applies the inverse rotation followed by the flip.
    Bilinear sampling keeps the consensus soft and differentiability is not
    required because this entire branch is training-free.
    """
    if probability.ndim != 2:
        raise ValueError(f"Expected [H,W] probability map, got {probability.shape}")
    # Use exactly the same OpenCV geometry, centre convention and reflection
    # padding as _rotate_tensor.  A torch affine_grid implementation differs
    # by roughly half a pixel and makes 45-degree view consensus blurry.
    import cv2

    device = probability.device
    dtype = probability.dtype
    value = probability.detach().float().cpu().numpy()
    h, w = value.shape

    def rotate(array: np.ndarray, angle: float) -> np.ndarray:
        if angle % 360 == 0:
            return array
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(
            array, matrix, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    if inverse:
        value = rotate(value, -spec.angle)
        if spec.hflip:
            value = np.flip(value, axis=1).copy()
    else:
        if spec.hflip:
            value = np.flip(value, axis=1).copy()
        value = rotate(value, spec.angle)
    return torch.from_numpy(np.ascontiguousarray(value)).to(
        device=device, dtype=dtype,
    ).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Direct 448 image loader (bypass CLIP transform)
# ---------------------------------------------------------------------------

def load_images_direct_448(
    img_paths: list,
    input_size: int = 448,
    device: str = "cuda",
) -> torch.Tensor:
    """Load images directly from disk at DINOv2 resolution.

    Bypasses the CLIP transform (which resizes to 240 then CLIP-normalises).
    Instead: read raw image → resize shorter edge to input_size → center crop
    to multiple of 14 → ImageNet normalise.

    Parameters
    ----------
    img_paths : list of str
    input_size : int
    device : str

    Returns
    -------
    images : Tensor[N, 3, H, W]  (ImageNet-normalised, float32)
    """
    import cv2

    mean = torch.tensor([0.485, 0.456, 0.406],
                        dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225],
                       dtype=torch.float32).view(1, 3, 1, 1)
    patch_size = 14

    tensors = []
    for path in img_paths:
        img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        # Resize shorter edge to input_size
        if h <= w:
            new_h = input_size
            new_w = int(w * input_size / h)
        else:
            new_w = input_size
            new_h = int(h * input_size / w)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        # Center crop to multiple of patch_size
        crop_h = new_h - (new_h % patch_size)
        crop_w = new_w - (new_w % patch_size)
        top = (new_h - crop_h) // 2
        left = (new_w - crop_w) // 2
        img = img[top:top + crop_h, left:left + crop_w]
        # Preserve the established main.py preprocessing used by the
        # existing baseline tables. Changing this path requires rerunning all
        # baselines and is intentionally kept outside the CSFM ablation.
        t = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        t = (t - mean) / std
        tensors.append(t)

    return torch.cat(tensors, dim=0).to(device)


@torch.inference_mode()
def build_memory_bank(
    extractor: DINOv2FeatureExtractor,
    reference_images: torch.Tensor,
    batch_size: int = 4,
    augment: bool = False,
    augment_mode: str = "flip",
) -> List[torch.Tensor]:
    """Build per-layer normal memory banks from reference images.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    reference_images : Tensor[N, C, H, W]  (all k-shot normal images)
    batch_size : int
    augment : bool
        If True, add augmented copies for memory expansion.
    augment_mode : str
        ``flip`` = horizontal flip only (N×2)
        ``rotate`` = 90°/180°/270° rotation (N×4)
        ``flip_rotate`` = flip + rotation (N×8)

    Returns
    -------
    memory_banks : List[Tensor[N_memory, C]]
        One memory bank per selected layer (float32, L2-normalised, on device).
    """
    expanded = expand_reference_images(reference_images, augment, augment_mode)
    n = expanded.shape[0]
    n_layers = len(extractor.layers)
    per_layer_features: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = expanded[start:end]
        feats_list, _ = extractor.extract_patch_tokens(batch)
        for i, feats in enumerate(feats_list):
            b, h, w, c = feats.shape
            per_layer_features[i].append(feats.reshape(-1, c))

    memory_banks = []
    for i in range(n_layers):
        mb = torch.cat(per_layer_features[i], dim=0)
        mb = F.normalize(mb.float(), dim=-1).contiguous()
        memory_banks.append(mb)

    return memory_banks


# ---------------------------------------------------------------------------
# Cross-view consistent spectral foreground memory (CSFM)
# ---------------------------------------------------------------------------

def _mask_orientation_score(probability: torch.Tensor) -> float:
    """Objectness prior used only to resolve the sign of a spectral cut."""
    h, w = probability.shape
    border_h = max(1, int(round(h * 0.15)))
    border_w = max(1, int(round(w * 0.15)))
    border = torch.zeros_like(probability, dtype=torch.bool)
    border[:border_h] = True
    border[-border_h:] = True
    border[:, :border_w] = True
    border[:, -border_w:] = True

    center = probability[
        int(h * 0.25):max(int(h * 0.75), int(h * 0.25) + 1),
        int(w * 0.25):max(int(w * 0.75), int(w * 0.25) + 1),
    ]
    center_mean = float(center.mean()) if center.numel() else float(probability.mean())
    border_mean = float(probability[border].mean())
    area = float((probability >= 0.5).float().mean())
    # A weak area prior prevents selecting tiny numerical components.  The
    # center-minus-border term remains dominant and is class agnostic.
    area_penalty = max(0.0, 0.04 - area) + max(0.0, area - 0.96)
    return center_mean - border_mean - 2.0 * area_penalty


def compute_spectral_foreground_probability(
    features: torch.Tensor,
    grid_size: Tuple[int, int],
    config: Optional[SpectralMaskConfig] = None,
) -> Tuple[torch.Tensor, float]:
    """Compute an unsigned TokenCut-style soft partition from DINO patches.

    The returned partition may represent foreground or background; orientation
    is deliberately resolved later using cross-view normal consensus and the
    reference foreground prototype.
    """
    config = config or SpectralMaskConfig()
    h, w = grid_size
    n = h * w
    if features.ndim != 2 or features.shape[0] != n:
        raise ValueError(
            f"Expected features [{n},C] for grid {grid_size}, got {features.shape}"
        )
    if n < 4:
        probability = torch.ones(h, w, dtype=torch.float32)
        return probability, 0.0

    feats = F.normalize(features.detach().float(), dim=-1)
    similarity = (feats @ feats.t()).clamp(min=0.0, max=1.0).cpu().numpy()
    np.fill_diagonal(similarity, 0.0)

    # Retain only reliable, local-in-feature-space graph edges.
    k = min(max(2, config.topk), n - 1)
    topk_indices = np.argpartition(similarity, -k, axis=1)[:, -k:]
    row_indices = np.repeat(np.arange(n), k)
    col_indices = topk_indices.reshape(-1)
    values = similarity[row_indices, col_indices]
    keep = values >= config.cosine_threshold
    row_indices = row_indices[keep]
    col_indices = col_indices[keep]
    values = np.power(values[keep], config.affinity_power).astype(np.float64)

    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import eigsh

    affinity = coo_matrix(
        (values, (row_indices, col_indices)), shape=(n, n), dtype=np.float64,
    ).tocsr()
    affinity = affinity.maximum(affinity.T)

    # Spatial edges stop a highly selective cosine threshold from producing
    # disconnected one-token islands.
    if config.spatial_weight > 0:
        spatial_rows, spatial_cols = [], []
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if x + 1 < w:
                    spatial_rows.extend((idx, idx + 1))
                    spatial_cols.extend((idx + 1, idx))
                if y + 1 < h:
                    spatial_rows.extend((idx, idx + w))
                    spatial_cols.extend((idx + w, idx))
        spatial_values = np.full(
            len(spatial_rows), config.spatial_weight, dtype=np.float64,
        )
        spatial = coo_matrix(
            (spatial_values, (spatial_rows, spatial_cols)), shape=(n, n),
        ).tocsr()
        affinity = affinity.maximum(spatial)

    degree = np.asarray(affinity.sum(axis=1)).reshape(-1)
    degree = np.maximum(degree, 1e-12)
    inv_sqrt = diags(1.0 / np.sqrt(degree))
    normalized_affinity = inv_sqrt @ affinity @ inv_sqrt

    try:
        v0 = np.linspace(0.5, 1.5, n, dtype=np.float64)
        eigenvalues, eigenvectors = eigsh(
            normalized_affinity, k=3, which="LA", v0=v0, tol=1e-4,
            maxiter=max(300, n * 2),
        )
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
    except Exception:
        dense = normalized_affinity.toarray()
        eigenvalues, eigenvectors = np.linalg.eigh(dense)
        order = np.argsort(eigenvalues)[::-1][:3]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

    fiedler = eigenvectors[:, 1]
    threshold = float(fiedler.mean())
    partition = fiedler > threshold
    seed = int(np.argmax(np.abs(fiedler - threshold)))
    if not partition[seed]:
        partition = ~partition

    # TokenCut keeps the connected component containing the most distinctive
    # spectral seed.  Without this step a near-zero Fiedler value can assign
    # arbitrary isolated background pixels to the foreground half.
    from scipy.ndimage import label
    labels, _ = label(partition.reshape(h, w), structure=np.array([
        [0, 1, 0], [1, 1, 1], [0, 1, 0],
    ], dtype=np.uint8))
    seed_label = labels.reshape(-1)[seed]
    component = labels == seed_label if seed_label > 0 else partition.reshape(h, w)

    signed_distance = np.abs(fiedler - threshold) / (np.std(fiedler) + 1e-6)
    temperature = max(config.temperature, 1e-3)
    confidence = 1.0 / (1.0 + np.exp(-np.clip(signed_distance / temperature, -30, 30)))
    probability = component.reshape(-1).astype(np.float64) * confidence
    gap = float(max(0.0, eigenvalues[1] - eigenvalues[2]))
    return torch.from_numpy(probability.astype(np.float32)).reshape(h, w), gap


def build_cross_view_spectral_consensus(
    probabilities: List[torch.Tensor],
    specs: List[AugmentationSpec],
    spectral_gaps: List[float],
    config: Optional[SpectralMaskConfig] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor], float, float]:
    """Align the sign and geometry of spectral cuts from augmented views."""
    config = config or SpectralMaskConfig()
    if not probabilities or len(probabilities) != len(specs):
        raise ValueError("probabilities and augmentation specs must be non-empty and aligned")
    if len(spectral_gaps) != len(probabilities):
        raise ValueError("One spectral gap is required per probability map")

    canonical_raw = [
        _transform_map(probability, spec, inverse=True).cpu()
        for probability, spec in zip(probabilities, specs)
    ]
    if config.use_cross_view_consensus and len(canonical_raw) > 1:
        anchor_idx = int(np.argmax(spectral_gaps))
        anchor = canonical_raw[anchor_idx]
        aligned = []
        for candidate in canonical_raw:
            direct_error = float((candidate - anchor).square().mean())
            flipped_error = float(((1.0 - candidate) - anchor).square().mean())
            aligned.append(candidate if direct_error <= flipped_error else 1.0 - candidate)

        gaps = torch.tensor(spectral_gaps, dtype=torch.float32)
        weights = (gaps / max(config.gap_threshold, 1e-6)).clamp(0.1, 5.0)
        stacked = torch.stack(aligned)
        consensus = (stacked * weights[:, None, None]).sum(0) / weights.sum()
    else:
        # Single-view ablation: discover the foreground from the untransformed
        # normal reference only, then propagate that canonical mask to every
        # augmented memory view.
        aligned = [canonical_raw[0]]
        stacked = torch.stack(aligned)
        consensus = aligned[0]

    # Resolve the remaining global sign ambiguity in canonical coordinates.
    if _mask_orientation_score(1.0 - consensus) > _mask_orientation_score(consensus):
        consensus = 1.0 - consensus
        aligned = [1.0 - item for item in aligned]
        stacked = 1.0 - stacked

    consensus_binary = consensus >= 0.5
    ious = []
    for item in aligned:
        binary = item >= 0.5
        intersection = float((binary & consensus_binary).sum())
        union = float((binary | consensus_binary).sum())
        ious.append(intersection / max(union, 1.0))
    view_consistency = float(np.mean(ious))
    average_gap = float(
        np.mean(spectral_gaps) if config.use_cross_view_consensus
        else spectral_gaps[0]
    )
    return consensus.clamp(0.0, 1.0), aligned, average_gap, view_consistency


def _reference_mask_gate(
    consensus: torch.Tensor,
    average_gap: float,
    view_consistency: float,
    config: SpectralMaskConfig,
) -> float:
    area = float((consensus >= config.hard_memory_threshold).float().mean())
    if area < config.min_area or area > config.max_area:
        return 0.0

    if not config.use_confidence_gate:
        return 1.0

    h, w = consensus.shape
    border_h = max(1, int(round(h * 0.15)))
    border_w = max(1, int(round(w * 0.15)))
    border = torch.zeros_like(consensus, dtype=torch.bool)
    border[:border_h] = True
    border[-border_h:] = True
    border[:, :border_w] = True
    border[:, -border_w:] = True
    border_fraction = float((consensus[border] >= 0.5).float().mean())
    border_confidence = max(
        0.0, min(1.0, (config.max_border_fraction - border_fraction) /
                      max(config.max_border_fraction, 1e-6)),
    )
    gap_confidence = min(1.0, average_gap / max(config.gap_threshold, 1e-6))
    consistency_confidence = min(
        1.0, view_consistency / max(config.min_view_consistency, 1e-6),
    )
    return float(gap_confidence * consistency_confidence * border_confidence)


@torch.inference_mode()
def build_spectral_foreground_memory_banks(
    extractor: DINOv2FeatureExtractor,
    reference_images: torch.Tensor,
    diff_pairs: Optional[List[Tuple[List[int], List[int]]]] = None,
    batch_size: int = 4,
    augment: bool = False,
    augment_mode: str = "rotate8",
    config: Optional[SpectralMaskConfig] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], SpectralForegroundState]:
    """Build ordinary and Multi-Diff banks from one shared spectral mask.

    Each normal sample is segmented independently across its augmented views.
    The views are inverse-warped to canonical coordinates, sign-aligned and
    averaged.  The resulting consensus is then forward-warped to filter every
    ordinary and difference memory with exactly the same foreground support.
    """
    config = config or SpectralMaskConfig()
    diff_pairs = diff_pairs or []
    specs = get_augmentation_specs(augment, augment_mode)
    expanded = expand_reference_images(reference_images, augment, augment_mode)
    views_per_reference = len(specs)
    expected = reference_images.shape[0] * views_per_reference
    if expanded.shape[0] != expected:
        raise RuntimeError(f"Unexpected expanded reference count: {expanded.shape[0]} != {expected}")

    n_layers = len(extractor.layers)
    all_view_features: List[List[torch.Tensor]] = []
    grid_size = None
    for start in range(0, expanded.shape[0], batch_size):
        batch = expanded[start:min(start + batch_size, expanded.shape[0])]
        feats_list, grid = extractor.extract_patch_tokens(batch)
        grid_size = grid
        for batch_idx in range(batch.shape[0]):
            all_view_features.append([
                feats[batch_idx].detach().cpu() for feats in feats_list
            ])
    if grid_size is None:
        raise ValueError("Cannot build a spectral memory from an empty reference set")

    ordinary_features: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    diff_features: List[List[torch.Tensor]] = [[] for _ in diff_pairs]
    foreground_vectors, background_vectors = [], []
    memory_objectness: List[torch.Tensor] = []
    canonical_probabilities: List[torch.Tensor] = []
    reference_gates, ratios, gaps_all, consistencies = [], [], [], []

    for reference_idx in range(reference_images.shape[0]):
        start = reference_idx * views_per_reference
        view_features = all_view_features[start:start + views_per_reference]
        probabilities, spectral_gaps = [], []
        for features_per_layer in view_features:
            last = features_per_layer[-1]
            probability, gap = compute_spectral_foreground_probability(
                last.reshape(-1, last.shape[-1]), grid_size, config,
            )
            probabilities.append(probability)
            spectral_gaps.append(gap)

        consensus, _, average_gap, view_consistency = build_cross_view_spectral_consensus(
            probabilities, specs, spectral_gaps, config,
        )
        gate = _reference_mask_gate(consensus, average_gap, view_consistency, config)
        # Memory filtering is binary.  Convert an uncertain soft gate to an
        # explicit zero so query masking and memory construction share the
        # same fallback semantics.
        effective_gate = (
            gate if gate >= config.memory_gate_threshold else 0.0
        )
        ratio = float((consensus >= config.hard_memory_threshold).float().mean())
        canonical_probabilities.append(consensus)
        reference_gates.append(effective_gate)
        ratios.append(ratio)
        gaps_all.append(average_gap)
        consistencies.append(view_consistency)

        for view_idx, (features_per_layer, spec) in enumerate(zip(view_features, specs)):
            view_probability = _transform_map(consensus, spec, inverse=False)
            # A confidence of zero carries no foreground/background evidence.
            # Blending towards 0.5 makes the conditioned distance penalty
            # exactly zero when both sides are uninformative.
            calibrated_objectness = (
                0.5 + effective_gate * (view_probability - 0.5)
            ).reshape(-1)
            memory_objectness.append(calibrated_objectness)
            hard_mask = view_probability.reshape(-1) >= config.hard_memory_threshold
            # Low-confidence spectral partitions must reduce exactly to the
            # unmasked baseline instead of deleting arbitrary texture patches.
            if (not config.filter_memory or effective_gate <= 0.0
                    or int(hard_mask.sum()) == 0):
                hard_mask = torch.ones_like(hard_mask)

            last_flat = features_per_layer[-1].reshape(-1, features_per_layer[-1].shape[-1])
            soft = view_probability.reshape(-1, 1)
            foreground_vectors.append((last_flat * soft).sum(0) / soft.sum().clamp_min(1e-6))
            background_soft = 1.0 - soft
            background_vectors.append(
                (last_flat * background_soft).sum(0) /
                background_soft.sum().clamp_min(1e-6)
            )

            for layer_idx, features in enumerate(features_per_layer):
                flat = features.reshape(-1, features.shape[-1])
                ordinary_features[layer_idx].append(flat[hard_mask])

            for pair_idx, (low_idx, high_idx) in enumerate(diff_pairs):
                f_low = _select_group_features(
                    [item.unsqueeze(0) for item in features_per_layer],
                    extractor.layers, low_idx,
                ).squeeze(0)
                f_high = _select_group_features(
                    [item.unsqueeze(0) for item in features_per_layer],
                    extractor.layers, high_idx,
                ).squeeze(0)
                diff = F.normalize((f_low - f_high).float(), dim=-1)
                diff_features[pair_idx].append(diff.reshape(-1, diff.shape[-1])[hard_mask])

    device = extractor.device
    memory_banks = [
        F.normalize(torch.cat(items).float(), dim=-1).contiguous().to(device)
        for items in ordinary_features
    ]
    diff_memory_banks = [
        F.normalize(torch.cat(items).float(), dim=-1).contiguous().to(device)
        for items in diff_features
    ]
    foreground_prototype = F.normalize(
        torch.stack(foreground_vectors).mean(0).float(), dim=0,
    ).to(device)
    background_prototype = F.normalize(
        torch.stack(background_vectors).mean(0).float(), dim=0,
    ).to(device)
    state = SpectralForegroundState(
        config=config,
        foreground_prototype=foreground_prototype,
        background_prototype=background_prototype,
        reference_gate=float(np.mean(reference_gates)),
        foreground_ratio=float(np.mean(ratios)),
        average_gap=float(np.mean(gaps_all)),
        view_consistency=float(np.mean(consistencies)),
        canonical_probabilities=canonical_probabilities,
        grid_size=grid_size,
        memory_objectness=torch.cat(memory_objectness).float().to(device),
    )
    kept = memory_banks[0].shape[0]
    total = expanded.shape[0] * grid_size[0] * grid_size[1]
    print(
        f"[DINO-VAD] CSFM: kept {kept}/{total} patches ({100*kept/max(total,1):.0f}%), "
        f"fg_ratio={state.foreground_ratio:.3f}, gap={state.average_gap:.4f}, "
        f"view_iou={state.view_consistency:.3f}, gate={state.reference_gate:.3f}"
    )
    return memory_banks, diff_memory_banks, state


def compute_spectral_query_masks(
    last_layer_features: torch.Tensor,
    state: SpectralForegroundState,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Orient query partitions with the normal foreground prototype."""
    b, h, w, c = last_layer_features.shape
    config = state.config
    probabilities, gates = [], []
    for idx in range(b):
        features = last_layer_features[idx].reshape(-1, c).float()
        if config.query_mode == "prototype":
            fg_similarity = features @ state.foreground_prototype.to(features.device)
            bg_similarity = features @ state.background_prototype.to(features.device)
            probability = torch.sigmoid((fg_similarity - bg_similarity) / 0.05).reshape(h, w).cpu()
            gap = state.average_gap
        else:
            probability, gap = compute_spectral_foreground_probability(
                features, (h, w), config,
            )

        def prototype_score(candidate: torch.Tensor) -> float:
            weights = candidate.reshape(-1, 1).to(features.device)
            prototype = F.normalize(
                (features * weights).sum(0) / weights.sum().clamp_min(1e-6), dim=0,
            )
            fg = float(prototype @ state.foreground_prototype.to(features.device))
            bg = float(prototype @ state.background_prototype.to(features.device))
            return fg - bg + 0.15 * _mask_orientation_score(candidate)

        if config.use_reference_guidance:
            direct_score = prototype_score(probability)
            inverse_score = prototype_score(1.0 - probability)
        else:
            # Objectness-only ablation: use the same class-agnostic
            # centre/border prior as the reference cut, without prototypes.
            direct_score = _mask_orientation_score(probability)
            inverse_score = _mask_orientation_score(1.0 - probability)
        if inverse_score > direct_score:
            probability = 1.0 - probability
            direct_score, inverse_score = inverse_score, direct_score

        area = float((probability >= 0.5).float().mean())
        area_gate = 1.0 if config.min_area <= area <= config.max_area else 0.0
        if config.use_confidence_gate:
            gap_gate = min(1.0, gap / max(config.gap_threshold, 1e-6))
            orientation_margin = max(0.0, direct_score - inverse_score)
            orientation_gate = min(1.0, orientation_margin / 0.10)
            gate = state.reference_gate * area_gate * gap_gate * orientation_gate
        else:
            gate = state.reference_gate * area_gate
        probabilities.append(probability)
        gates.append(gate)

    return torch.stack(probabilities).to(last_layer_features.device), torch.tensor(
        gates, dtype=torch.float32, device=last_layer_features.device,
    )


def apply_spectral_foreground_to_anomaly_map(
    anomaly_map: torch.Tensor,
    last_layer_features: torch.Tensor,
    state: Optional[SpectralForegroundState],
) -> torch.Tensor:
    """Softly suppress background scores; confidence zero is exact baseline."""
    if (state is None or state.reference_gate <= 0
            or not state.config.mask_query):
        return anomaly_map
    probabilities, gates = compute_spectral_query_masks(last_layer_features, state)
    strength = max(0.0, min(1.0, state.config.mask_strength))
    multiplier = 1.0 - strength * gates[:, None, None] * (1.0 - probabilities)
    return anomaly_map * multiplier[:, None]


# ---------------------------------------------------------------------------
# PCA foreground masking (adapted from AnomalyDINO)
# ---------------------------------------------------------------------------

def compute_pca_foreground_mask(
    features: torch.Tensor,
    grid_size: Tuple[int, int],
    threshold: float = 10.0,
    border: float = 0.2,
) -> torch.Tensor:
    """Compute foreground mask using PCA on patch features.

    Uses the first principal component to separate foreground from background.
    Foreground patches typically have high first-PC values.

    Parameters
    ----------
    features : Tensor[N_patch, C]  (raw, NOT L2-normalised preferred)
    grid_size : (h, w)
    threshold : float
    border : float  (fraction of border to check for adaptive flipping)

    Returns
    -------
    mask : Tensor[N_patch]  (bool, True = foreground)
    """
    from sklearn.decomposition import PCA
    import numpy as np

    feats_np = features.cpu().numpy().astype(np.float32)
    pca = PCA(n_components=1, svd_solver="randomized")
    first_pc = pca.fit_transform(feats_np).flatten()  # [N_patch]

    mask = first_pc > threshold

    # Adaptive: check if center crop is mostly background, flip if needed
    h, w = grid_size
    mask_2d = mask.reshape(h, w)
    center = mask_2d[int(h * border):int(h * (1 - border)),
                     int(w * border):int(w * (1 - border))]
    if center.sum() <= center.size * 0.35:
        mask = first_pc <= threshold  # flip

    return torch.from_numpy(mask).bool()


@torch.inference_mode()
def build_memory_bank_with_masking(
    extractor: DINOv2FeatureExtractor,
    reference_images: torch.Tensor,
    batch_size: int = 4,
    augment: bool = False,
    augment_mode: str = "flip",
    pca_threshold: float = 10.0,
) -> List[torch.Tensor]:
    """Build per-layer memory banks with PCA foreground masking.

    Only keeps foreground patches (determined by PCA on the LAST layer features).
    The same mask is applied to all layers.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    reference_images : Tensor[N, C, H, W]
    batch_size : int
    augment : bool
    augment_mode : str
    pca_threshold : float

    Returns
    -------
    memory_banks : List[Tensor[N_memory_fg, C]]
    """
    expanded = expand_reference_images(reference_images, augment, augment_mode)
    n = expanded.shape[0]
    n_layers = len(extractor.layers)
    per_layer_features: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    total_kept = 0
    total_total = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = expanded[start:end]
        # Get RAW features for PCA masking
        raw_feats_list, grid = extractor.extract_patch_tokens_raw(batch)
        # Get normalised features for memory bank
        norm_feats_list = []
        for rf in raw_feats_list:
            norm_feats_list.append(F.normalize(rf.float(), dim=-1))

        # Compute mask from LAST layer raw features (most semantic)
        last_feat = raw_feats_list[-1]  # [B, H, W, C] (un-normalised)
        b, h, w, c = last_feat.shape

        for j in range(b):
            feat_flat = last_feat[j].reshape(h * w, c)
            mask = compute_pca_foreground_mask(feat_flat, (h, w), threshold=pca_threshold)
            total_kept += mask.sum().item()
            total_total += mask.numel()

            for i in range(n_layers):
                feat = norm_feats_list[i][j]  # [H, W, C] (normalised)
                feat_flat = feat.reshape(h * w, c)
                per_layer_features[i].append(feat_flat[mask])

    print(f"[DINO-VAD] PCA masking: kept {total_kept}/{total_total} patches "
          f"({100*total_kept/max(total_total,1):.0f}% foreground)")

    memory_banks = []
    for i in range(n_layers):
        mb = torch.cat(per_layer_features[i], dim=0)
        mb = F.normalize(mb.float(), dim=-1).contiguous()
        memory_banks.append(mb)

    return memory_banks


@torch.inference_mode()
def build_cls_memory_bank(
    extractor: DINOv2FeatureExtractor,
    reference_images: torch.Tensor,
    batch_size: int = 4,
    augment: bool = False,
    augment_mode: str = "flip",
) -> torch.Tensor:
    """Build CLS token memory bank from reference images.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    reference_images : Tensor[N, C, H, W]
    batch_size : int
    augment : bool
    augment_mode : str

    Returns
    -------
    cls_memory : Tensor[N_memory, C]  (L2-normalised, on device)
    """
    expanded = expand_reference_images(reference_images, augment, augment_mode)
    n = expanded.shape[0]
    cls_list = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = expanded[start:end]
        cls = extractor.extract_cls_token(batch)  # [B, C]
        cls_list.append(cls.cpu())

    cls_memory = torch.cat(cls_list, dim=0)
    cls_memory = F.normalize(cls_memory.float(), dim=-1).contiguous()
    return cls_memory.to(extractor.device)

@torch.inference_mode()
def compute_nearest_neighbor_anomaly(
    query_features: torch.Tensor,
    memory_bank: torch.Tensor,
    topk: int = 1,
    query_chunk_size: int = 1024,
    use_faiss: bool = False,  # faiss-cpu is slow; GPU torch matmul is 10x+ faster
    query_objectness: Optional[torch.Tensor] = None,
    memory_objectness: Optional[torch.Tensor] = None,
    objectness_weight: float = 0.0,
) -> torch.Tensor:
    """Compute anomaly score for each query patch.

    anomaly = 1 - mean(topk cosine similarities to memory bank)

    Parameters
    ----------
    query_features : Tensor[B, N_query, C]  (L2-normalised, float32)
    memory_bank : Tensor[N_memory, C]  (L2-normalised, float32)
    topk : int
    query_chunk_size : int
    use_faiss : bool
        If True and faiss is available, use FAISS for faster 1-NN search.

    Returns
    -------
    patch_anomaly : Tensor[B, N_query]  (float32)
    """
    b, n_q, c = query_features.shape
    query_features = query_features.float()
    memory_bank = memory_bank.float()
    device = query_features.device
    memory_bank = memory_bank.to(device)
    topk = min(topk, memory_bank.shape[0])
    conditioned = (
        objectness_weight > 0
        and query_objectness is not None
        and memory_objectness is not None
    )
    if conditioned:
        if query_objectness.shape != (b, n_q):
            raise ValueError(
                f"query_objectness must be {(b, n_q)}, got "
                f"{tuple(query_objectness.shape)}"
            )
        if memory_objectness.numel() != memory_bank.shape[0]:
            raise ValueError(
                "memory_objectness must align one-to-one with memory_bank: "
                f"{memory_objectness.numel()} != {memory_bank.shape[0]}"
            )
        query_objectness = query_objectness.float().to(device).reshape(-1)
        memory_objectness = memory_objectness.float().to(device).reshape(-1)

    # --- FAISS path (CPU, faster for large memory banks) ---
    if use_faiss and topk == 1 and not conditioned:
        try:
            import faiss
            query_flat = query_features.reshape(b * n_q, c).cpu().numpy().astype('float32')
            bank_np = memory_bank.cpu().numpy().astype('float32')

            # Both are L2-normalised, so L2 distance = 2 - 2*cos_sim
            # FAISS IndexFlatL2 with normalized vectors = cosine search
            index = faiss.IndexFlatL2(c)
            index.add(bank_np)
            distances, _ = index.search(query_flat, k=1)  # (B*N, 1)
            # L2 dist for normalized vectors: d = 2 - 2*cos_sim
            # So cos_sim = 1 - d/2, and anomaly = (1 - cos_sim) / 2 = d / 4
            anomaly_flat = distances.flatten() / 4.0
            all_anomaly = torch.from_numpy(anomaly_flat).reshape(b, n_q).to(device)
            return all_anomaly
        except ImportError:
            pass  # fall through to torch path

    # --- Torch path (GPU, fallback) ---
    all_anomaly = torch.empty(b, n_q, dtype=torch.float32, device=device)
    total_queries = b * n_q
    query_flat = query_features.reshape(total_queries, c)

    for start in range(0, total_queries, query_chunk_size):
        end = min(start + query_chunk_size, total_queries)
        chunk = query_flat[start:end]
        sim = chunk @ memory_bank.t()
        if conditioned:
            feature_distance = (1.0 - sim) / 2.0
            objectness_distance = (
                query_objectness[start:end, None] -
                memory_objectness[None, :]
            ).abs()
            distance = feature_distance + objectness_weight * objectness_distance
            if topk == 1:
                score = distance.min(dim=-1).values
            else:
                score = distance.topk(k=topk, dim=-1, largest=False).values.mean(dim=-1)
            all_anomaly.reshape(-1)[start:end] = score
        elif topk == 1:
            max_sim = sim.max(dim=-1).values
            all_anomaly.reshape(-1)[start:end] = (1.0 - max_sim) / 2.0
        else:
            max_sim = sim.topk(k=topk, dim=-1).values.mean(dim=-1)
            all_anomaly.reshape(-1)[start:end] = (1.0 - max_sim) / 2.0

    return all_anomaly


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------

def _cache_key(
    dataset: str,
    category: str,
    shot: int,
    seed: int,
    model_name: str,
    layer: int,
    input_size: int,
) -> str:
    """Generate a unique cache file name."""
    return (
        f"{dataset}_{category}_k{shot}_seed{seed}"
        f"_{model_name}_layer{layer}_size{input_size}.pt"
    )


def _layer_str(layer: Union[int, List[int]]) -> str:
    """Convert layer spec to cache-safe string."""
    if isinstance(layer, list):
        return "_".join(str(l) for l in layer)
    return str(layer)


def save_cache(
    cache_dir: str,
    dataset: str,
    category: str,
    shot: int,
    seed: int,
    model_name: str,
    layer: Union[int, List[int]],
    input_size: int,
    memory_banks: List[torch.Tensor],
) -> str:
    """Save memory banks to cache. Returns the cache file path."""
    os.makedirs(cache_dir, exist_ok=True)
    layer_s = _layer_str(layer)
    fname = (
        f"{dataset}_{category}_k{shot}_seed{seed}"
        f"_{model_name}_layer{layer_s}_size{input_size}.pt"
    )
    path = os.path.join(cache_dir, fname)
    torch.save(
        {
            "memory_banks": [mb.cpu() for mb in memory_banks],
            "category": category,
            "shot": shot,
            "seed": seed,
            "model_name": model_name,
            "layer": layer,
            "input_size": input_size,
        },
        path,
    )
    return path


def load_cache(
    cache_dir: str,
    dataset: str,
    category: str,
    shot: int,
    seed: int,
    model_name: str,
    layer: Union[int, List[int]],
    input_size: int,
) -> Optional[List[torch.Tensor]]:
    """Load memory banks from cache. Returns None if not found or mismatched."""
    layer_s = _layer_str(layer)
    fname = (
        f"{dataset}_{category}_k{shot}_seed{seed}"
        f"_{model_name}_layer{layer_s}_size{input_size}.pt"
    )
    path = os.path.join(cache_dir, fname)
    if not os.path.isfile(path):
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    for key, expected in [
        ("category", category),
        ("shot", shot),
        ("seed", seed),
        ("model_name", model_name),
        ("layer", layer),
        ("input_size", input_size),
    ]:
        if data.get(key) != expected:
            print(f"[DINO-VAD] Cache metadata mismatch: {key}="
                  f"{data.get(key)} vs expected {expected}, skipping cache.")
            return None
    return data["memory_banks"]


# ---------------------------------------------------------------------------
# High-level VAD: anomaly map from DINOv2 features
# ---------------------------------------------------------------------------

@torch.inference_mode()
def compute_dinov2_vad_map(
    extractor: DINOv2FeatureExtractor,
    images: torch.Tensor,
    memory_banks: Union[torch.Tensor, List[torch.Tensor]],
    topk: int = 1,
    query_chunk_size: int = 1024,
    target_grid: Optional[Tuple[int, int]] = None,
    pca_masking: bool = False,
    pca_threshold: float = 10.0,
    spectral_state: Optional[SpectralForegroundState] = None,
) -> torch.Tensor:
    """Compute DINOv2-based VAD anomaly map for a batch of test images.

    Supports multi-layer memory banks: computes per-layer anomaly maps
    and averages them (analogous to CLIP-VAD's two-layer approach).

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    images : Tensor[B, C, H, W]
    memory_banks : Tensor[N_memory, C] or List[Tensor[N_memory, C]]
    topk : int
    query_chunk_size : int
    target_grid : (h, w) or None
    pca_masking : bool
        If True, apply PCA foreground masking to query images.
        Background patches get anomaly score 0.
    pca_threshold : float

    Returns
    -------
    anomaly_map : Tensor[B, 1, target_h, target_w] or Tensor[B, 1, h_patch, w_patch]
    """
    # Normalise to list
    if isinstance(memory_banks, torch.Tensor):
        memory_banks = [memory_banks]

    # Extract DINOv2 patch features (one per layer)
    patch_feats_list, grid = extractor.extract_patch_tokens(images)
    b, h_p, w_p, c = patch_feats_list[0].shape

    # Compute PCA foreground masks for query images (using RAW features)
    if pca_masking:
        raw_feats_list, _ = extractor.extract_patch_tokens_raw(images)
        query_masks = []
        for j in range(b):
            last_feat = raw_feats_list[-1][j]  # [H, W, C] (un-normalised)
            feat_flat = last_feat.reshape(h_p * w_p, c)
            mask = compute_pca_foreground_mask(feat_flat, (h_p, w_p), threshold=pca_threshold)
            query_masks.append(mask)
    else:
        query_masks = [None] * b

    # Compute per-layer anomaly maps and average
    anomaly_maps = []
    for feats, mb in zip(patch_feats_list, memory_banks):
        # Build query per image, applying mask if needed
        per_img_anomaly = []
        for j in range(b):
            feat = feats[j]  # [H, W, C]
            feat_flat = feat.reshape(h_p * w_p, c)
            mask = query_masks[j]
            if mask is not None:
                feat_masked = feat_flat[mask].unsqueeze(0)  # [1, N_fg, C]
            else:
                feat_masked = feat_flat.unsqueeze(0)  # [1, N_patch, C]
            anomaly = compute_nearest_neighbor_anomaly(
                feat_masked, mb, topk=topk, query_chunk_size=query_chunk_size,
            )  # [1, N_fg or N_patch]
            per_img_anomaly.append((j, mask, anomaly.squeeze(0)))

        # Reconstruct full anomaly map (background = 0)
        layer_map = torch.zeros(b, h_p * w_p, dtype=torch.float32, device=images.device)
        for j, mask, anomaly in per_img_anomaly:
            if mask is not None:
                layer_map[j][mask] = anomaly
            else:
                layer_map[j] = anomaly
        anomaly_maps.append(layer_map.reshape(b, 1, h_p, w_p))

    # Average across layers
    anomaly_map = sum(anomaly_maps) / len(anomaly_maps)
    anomaly_map = apply_spectral_foreground_to_anomaly_map(
        anomaly_map, patch_feats_list[-1], spectral_state,
    )

    # Interpolate to target grid if specified
    if target_grid is not None:
        anomaly_map = F.interpolate(
            anomaly_map, size=target_grid,
            mode="bilinear", align_corners=False,
        )

    return anomaly_map


def _select_group_features(
    feats_list: List[torch.Tensor],
    extractor_layers: List[int],
    target_layer_indices: List[int],
) -> torch.Tensor:
    """Select and average features for a group of layers.

    Parameters
    ----------
    feats_list : List[Tensor[B, H, W, C]]  (from extract_patch_tokens)
    extractor_layers : [3, 6, 9, 12]  (1-based layer indices)
    target_layer_indices : [3, 6]  (subset to average)

    Returns
    -------
    group_feat : Tensor[B, H, W, C]  (averaged over selected layers)
    """
    selected = []
    for target in target_layer_indices:
        if target not in extractor_layers:
            raise ValueError(
                f"Layer {target} not in extractor layers {extractor_layers}"
            )
        pos = extractor_layers.index(target)
        selected.append(feats_list[pos])
    return torch.stack(selected, dim=0).mean(dim=0)


# ===========================================================================
# Layer-diff memory: raw cross-layer difference as extra 1-NN branch
# ===========================================================================

@torch.inference_mode()
def build_layer_diff_memory_bank(
    extractor: "DINOv2FeatureExtractor",
    reference_images: torch.Tensor,
    low_layer_indices: List[int],
    high_layer_indices: List[int],
    batch_size: int = 4,
    augment: bool = False,
    augment_mode: str = "flip",
) -> torch.Tensor:
    """Build memory bank from raw layer-difference features.

    For each patch, computes F_low - F_high (768-dim, no projection),
    L2-normalises, and stores as a single memory bank.

    This provides a complementary signal to the per-layer 1-NN pipeline:
    it captures *what changed between layers* rather than *what each layer sees*.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    reference_images : Tensor[N, C, H, W]
    low_layer_indices : e.g. [3, 6]
    high_layer_indices : e.g. [9, 12]
    batch_size : int
    augment : bool
    augment_mode : str

    Returns
    -------
    memory_bank : Tensor[N_memory, C]  (L2-normalised, on device)
    """
    device = extractor.device
    expanded = expand_reference_images(reference_images, augment, augment_mode)
    n = expanded.shape[0]
    all_diffs: List[torch.Tensor] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = reference_images[start:end]
        feats_list, grid = extractor.extract_patch_tokens(batch)

        f_low = _select_group_features(
            feats_list, extractor.layers, low_layer_indices,
        )   # [B, H, W, C]
        f_high = _select_group_features(
            feats_list, extractor.layers, high_layer_indices,
        )   # [B, H, W, C]

        # Raw difference, L2-normalised
        diff = f_low - f_high                          # [B, H, W, C]
        diff = F.normalize(diff.float(), dim=-1)        # per-pixel L2

        b, h, w, c = diff.shape
        all_diffs.append(diff.reshape(-1, c).cpu())

    memory_bank = torch.cat(all_diffs, dim=0)
    memory_bank = F.normalize(memory_bank, dim=-1).contiguous()
    return memory_bank.to(device)


@torch.inference_mode()
def compute_layer_diff_vad_map(
    extractor: "DINOv2FeatureExtractor",
    images: torch.Tensor,
    memory_banks: Union[torch.Tensor, List[torch.Tensor]],
    diff_memory_bank: torch.Tensor,
    low_layer_indices: List[int],
    high_layer_indices: List[int],
    topk: int = 1,
    query_chunk_size: int = 1024,
    target_grid: Optional[Tuple[int, int]] = None,
    diff_alpha: float = 0.0,
    spectral_state: Optional[SpectralForegroundState] = None,
) -> torch.Tensor:
    """Compute anomaly map: original N-layer 1-NN + layer-diff 1-NN.

    The original per-layer pipeline runs completely unchanged.
    The diff branch computes F_low - F_high for query images, does 1-NN
    against the diff memory bank, and fuses:

        anomaly = (1 - alpha) * original_avg + alpha * diff_anomaly

    When alpha=0.0, output is identical to baseline.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    images : Tensor[B, C, H, W]
    memory_banks : List[Tensor[N_memory, C]]  (original per-layer banks)
    diff_memory_bank : Tensor[N_memory, C]  (layer-diff bank)
    low_layer_indices : e.g. [3, 6]
    high_layer_indices : e.g. [9, 12]
    topk : int
    query_chunk_size : int
    target_grid : (h, w) or None
    diff_alpha : float
        Weight of diff branch (0.0=pure baseline, 1.0=pure diff).

    Returns
    -------
    anomaly_map : Tensor[B, 1, target_h, target_w]
    """
    # --- Original pipeline (unchanged) ---
    if isinstance(memory_banks, torch.Tensor):
        memory_banks = [memory_banks]

    patch_feats_list, grid = extractor.extract_patch_tokens(images)
    b, h_p, w_p, c = patch_feats_list[0].shape

    anomaly_maps = []
    for feats, mb in zip(patch_feats_list, memory_banks):
        query = feats.reshape(b, h_p * w_p, c)
        anomaly = compute_nearest_neighbor_anomaly(
            query, mb, topk=topk, query_chunk_size=query_chunk_size,
        )
        anomaly_maps.append(anomaly.reshape(b, 1, h_p, w_p))

    anomaly_original = sum(anomaly_maps) / len(anomaly_maps)

    # --- Layer-diff branch ---
    f_low = _select_group_features(
        patch_feats_list, extractor.layers, low_layer_indices,
    )
    f_high = _select_group_features(
        patch_feats_list, extractor.layers, high_layer_indices,
    )

    diff = f_low - f_high                         # [B, H, W, C]
    diff = F.normalize(diff.float(), dim=-1)
    query_diff = diff.reshape(b, h_p * w_p, c)

    anomaly_diff = compute_nearest_neighbor_anomaly(
        query_diff, diff_memory_bank,
        topk=topk, query_chunk_size=query_chunk_size,
    )
    anomaly_diff = anomaly_diff.reshape(b, 1, h_p, w_p)

    # --- Fusion modes ---
    # diff_alpha < 0: merge mode, diff gets weight |alpha|/(N+|alpha|)
    #   e.g. alpha=-1 with N=4: diff weight = 1/5 = 0.2
    #   e.g. alpha=-2 with N=4: diff weight = 2/6 = 0.333
    # diff_alpha > 0: weighted mode, (1-a)*orig + a*diff
    # diff_alpha = 0: pure baseline
    if diff_alpha < 0:
        # Merge mode: diff gets proportional weight
        n_original = len(anomaly_maps)
        w = abs(diff_alpha)
        anomaly_map = (anomaly_original * n_original + anomaly_diff * w) / (n_original + w)
    elif diff_alpha > 0:
        # Weighted mode: (1-a)*orig + a*diff
        anomaly_map = (1.0 - diff_alpha) * anomaly_original + diff_alpha * anomaly_diff
    else:
        anomaly_map = anomaly_original

    anomaly_map = apply_spectral_foreground_to_anomaly_map(
        anomaly_map, patch_feats_list[-1], spectral_state,
    )

    if target_grid is not None:
        anomaly_map = F.interpolate(
            anomaly_map, size=target_grid,
            mode="bilinear", align_corners=False,
        )

    return anomaly_map


# ===========================================================================
# Multi-diff ensemble: N original layers + M diff pairs, all averaged
# ===========================================================================


@torch.inference_mode()
def build_multi_diff_memory_banks(
    extractor: "DINOv2FeatureExtractor",
    reference_images: torch.Tensor,
    diff_pairs: List[Tuple[List[int], List[int]]],
    batch_size: int = 4,
    augment: bool = False,
    augment_mode: str = "flip",
) -> List[torch.Tensor]:
    """Build multiple layer-diff memory banks, one per diff pair.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    reference_images : Tensor[N, C, H, W]
    diff_pairs : List of (low_indices, high_indices)
        e.g. [([3],[6]), ([6],[9]), ([9],[12])]
    batch_size : int
    augment : bool
    augment_mode : str

    Returns
    -------
    memory_banks : List[Tensor[N_memory, C]]  (one per pair)
    """
    device = extractor.device
    expanded = expand_reference_images(reference_images, augment, augment_mode)
    n = expanded.shape[0]
    n_pairs = len(diff_pairs)
    per_pair_diffs: List[List[torch.Tensor]] = [[] for _ in range(n_pairs)]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = expanded[start:end]
        feats_list, grid = extractor.extract_patch_tokens(batch)

        for pidx, (low_idx, high_idx) in enumerate(diff_pairs):
            f_low = _select_group_features(feats_list, extractor.layers, low_idx)
            f_high = _select_group_features(feats_list, extractor.layers, high_idx)
            diff = f_low - f_high
            diff = F.normalize(diff.float(), dim=-1)
            b, h, w, c = diff.shape
            per_pair_diffs[pidx].append(diff.reshape(-1, c).cpu())

    memory_banks = []
    for pidx in range(n_pairs):
        mb = torch.cat(per_pair_diffs[pidx], dim=0)
        mb = F.normalize(mb, dim=-1).contiguous()
        memory_banks.append(mb.to(device))

    return memory_banks


@torch.inference_mode()
def compute_multi_diff_branch_maps_from_features(
    patch_feats_list: List[torch.Tensor],
    extractor_layers: List[int],
    memory_banks: Union[torch.Tensor, List[torch.Tensor]],
    diff_memory_banks: List[torch.Tensor],
    diff_pairs: List[Tuple[List[int], List[int]]],
    topk: int = 1,
    query_chunk_size: int = 1024,
    target_grid: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Return anomaly branches from already extracted DINO patch features."""
    if not patch_feats_list:
        raise ValueError("patch_feats_list cannot be empty")
    if isinstance(memory_banks, torch.Tensor):
        memory_banks = [memory_banks]
    if len(memory_banks) == 0:
        raise ValueError("At least one ordinary memory bank is required")
    if len(diff_memory_banks) != len(diff_pairs):
        raise ValueError(
            "diff_memory_banks and diff_pairs must have the same length: "
            f"{len(diff_memory_banks)} != {len(diff_pairs)}"
        )

    b, h_p, w_p, c = patch_feats_list[0].shape
    if len(patch_feats_list) != len(memory_banks):
        raise ValueError(
            "Ordinary feature layers and memories must align: "
            f"{len(patch_feats_list)} != {len(memory_banks)}"
        )
    for features in patch_feats_list:
        if features.shape[:3] != (b, h_p, w_p):
            raise ValueError("Every feature layer must share batch and patch grid")

    branches: List[torch.Tensor] = []
    for feats, memory in zip(patch_feats_list, memory_banks):
        query = feats.reshape(b, h_p * w_p, feats.shape[-1])
        anomaly = compute_nearest_neighbor_anomaly(
            query, memory, topk=topk, query_chunk_size=query_chunk_size,
        )
        branches.append(anomaly.reshape(b, 1, h_p, w_p))

    for pair_idx, (low_idx, high_idx) in enumerate(diff_pairs):
        f_low = _select_group_features(
            patch_feats_list, extractor_layers, low_idx,
        )
        f_high = _select_group_features(
            patch_feats_list, extractor_layers, high_idx,
        )
        diff = F.normalize((f_low - f_high).float(), dim=-1)
        query = diff.reshape(b, h_p * w_p, diff.shape[-1])
        anomaly = compute_nearest_neighbor_anomaly(
            query, diff_memory_banks[pair_idx],
            topk=topk, query_chunk_size=query_chunk_size,
        )
        branches.append(anomaly.reshape(b, 1, h_p, w_p))

    branch_maps = torch.cat(branches, dim=1)
    if target_grid is not None:
        branch_maps = F.interpolate(
            branch_maps, size=target_grid,
            mode="bilinear", align_corners=False,
        )
    return branch_maps


@torch.inference_mode()
def compute_multi_diff_branch_maps(
    extractor: "DINOv2FeatureExtractor",
    images: torch.Tensor,
    memory_banks: Union[torch.Tensor, List[torch.Tensor]],
    diff_memory_banks: List[torch.Tensor],
    diff_pairs: List[Tuple[List[int], List[int]]],
    topk: int = 1,
    query_chunk_size: int = 1024,
    target_grid: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Extract features and return every anomaly branch separately.

    The channel order is the selected ordinary DINO layers followed by the
    configured layer-difference pairs.  Keeping the raw branch maps exposes
    the exact signals used by fixed-alpha fusion to a lightweight learnable
    fusion module without updating the frozen DINOv2 backbone or memories.

    Returns
    -------
    branch_maps : Tensor[B, N_layer + N_diff, H, W]
    """
    patch_feats_list, _ = extractor.extract_patch_tokens(images)
    return compute_multi_diff_branch_maps_from_features(
        patch_feats_list,
        extractor.layers,
        memory_banks,
        diff_memory_banks,
        diff_pairs,
        topk=topk,
        query_chunk_size=query_chunk_size,
        target_grid=target_grid,
    )


@torch.inference_mode()
def compute_multi_diff_vad_map(
    extractor: "DINOv2FeatureExtractor",
    images: torch.Tensor,
    memory_banks: Union[torch.Tensor, List[torch.Tensor]],
    diff_memory_banks: List[torch.Tensor],
    diff_pairs: List[Tuple[List[int], List[int]]],
    topk: int = 1,
    query_chunk_size: int = 1024,
    target_grid: Optional[Tuple[int, int]] = None,
    diff_alpha: float = 0.0,
    spectral_state: Optional[SpectralForegroundState] = None,
) -> torch.Tensor:
    """Compute anomaly map: original N-layer 1-NN + M diff-pair 1-NN.

    All diff pairs are averaged, then fused with original:
        anomaly = (1-alpha)*original + alpha*diff_avg

    When diff_alpha=0, pure baseline.

    Parameters
    ----------
    extractor : DINOv2FeatureExtractor
    images : Tensor[B, C, H, W]
    memory_banks : List[Tensor]  (original per-layer banks)
    diff_memory_banks : List[Tensor]  (one per diff pair)
    diff_pairs : List of (low, high)
    topk : int
    query_chunk_size : int
    target_grid : (h, w) or None
    diff_alpha : float
        Total weight for all diff pairs combined.
    Returns
    -------
    anomaly_map : Tensor[B, 1, target_h, target_w]
    """
    # --- Original pipeline ---
    if isinstance(memory_banks, torch.Tensor):
        memory_banks = [memory_banks]

    patch_feats_list, grid = extractor.extract_patch_tokens(images)
    b, h_p, w_p, c = patch_feats_list[0].shape

    # Optional soft objectness conditioning.  Unlike the failed hard CSFM
    # ablation, this keeps every memory/query patch and only discourages a
    # foreground patch from matching a background patch (and vice versa).
    query_objectness = None
    memory_objectness = None
    objectness_weight = 0.0
    if (spectral_state is not None
            and spectral_state.config.condition_matching
            and spectral_state.reference_gate > 0
            and spectral_state.memory_objectness is not None):
        probabilities, gates = compute_spectral_query_masks(
            patch_feats_list[-1], spectral_state,
        )
        calibrated = 0.5 + gates[:, None, None] * (probabilities - 0.5)
        query_objectness = calibrated.reshape(b, h_p * w_p)
        memory_objectness = spectral_state.memory_objectness
        objectness_weight = spectral_state.config.objectness_weight

    # Original per-layer anomaly maps
    anomaly_maps = []
    for feats, mb in zip(patch_feats_list, memory_banks):
        query = feats.reshape(b, h_p * w_p, c)
        anomaly = compute_nearest_neighbor_anomaly(
            query, mb, topk=topk, query_chunk_size=query_chunk_size,
            query_objectness=query_objectness,
            memory_objectness=memory_objectness,
            objectness_weight=objectness_weight,
        )
        anomaly_maps.append(anomaly.reshape(b, 1, h_p, w_p))

    anomaly_original = sum(anomaly_maps) / len(anomaly_maps)

    # Diff-pair anomaly maps
    n_pairs = len(diff_pairs)

    if diff_alpha > 0 and n_pairs > 0:
        diff_anomaly_sum = torch.zeros_like(anomaly_original)
        for pidx, (low_idx, high_idx) in enumerate(diff_pairs):
            f_low = _select_group_features(patch_feats_list, extractor.layers, low_idx)
            f_high = _select_group_features(patch_feats_list, extractor.layers, high_idx)
            diff = f_low - f_high
            diff = F.normalize(diff.float(), dim=-1)
            query_diff = diff.reshape(b, h_p * w_p, c)

            anomaly_diff = compute_nearest_neighbor_anomaly(
                query_diff, diff_memory_banks[pidx],
                topk=topk, query_chunk_size=query_chunk_size,
                query_objectness=query_objectness,
                memory_objectness=memory_objectness,
                objectness_weight=objectness_weight,
            )
            diff_anomaly_sum += anomaly_diff.reshape(b, 1, h_p, w_p)

        diff_avg = diff_anomaly_sum / n_pairs
        anomaly_map = (1.0 - diff_alpha) * anomaly_original + diff_alpha * diff_avg
    else:
        anomaly_map = anomaly_original

    anomaly_map = apply_spectral_foreground_to_anomaly_map(
        anomaly_map, patch_feats_list[-1], spectral_state,
    )
    if target_grid is not None:
        anomaly_map = F.interpolate(
            anomaly_map, size=target_grid,
            mode="bilinear", align_corners=False,
        )
    return anomaly_map
