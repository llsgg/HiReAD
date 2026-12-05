"""Normal subspace modeling for Multi-Diff hierarchical residual descriptors."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


DiffPair = Tuple[Sequence[int], Sequence[int]]


def _select_group_features(
    patch_features: List[torch.Tensor],
    extractor_layers: Sequence[int],
    selected_layers: Sequence[int],
) -> torch.Tensor:
    """Average the patch tensors corresponding to a configured layer group."""
    indices = []
    for layer in selected_layers:
        if layer not in extractor_layers:
            raise ValueError(
                f"Layer {layer} is absent from extractor layers {extractor_layers}"
            )
        indices.append(extractor_layers.index(layer))
    if not indices:
        raise ValueError("A hierarchical residual layer group cannot be empty")
    return torch.stack([patch_features[index] for index in indices], dim=0).mean(0)


def build_joint_hierarchical_residual_descriptor(
    patch_features: List[torch.Tensor],
    extractor_layers: Sequence[int],
    diff_pairs: Sequence[DiffPair],
    preserve_magnitude: bool = False,
) -> torch.Tensor:
    """Concatenate layer-transition residuals at every patch.

    Direction HRS normalizes every transition. Magnitude-preserving HRS keeps
    the raw difference between already normalized DINO features, retaining
    both transition direction and inter-layer disagreement strength.
    """
    if not patch_features:
        raise ValueError("patch_features cannot be empty")
    if not diff_pairs:
        raise ValueError("diff_pairs cannot be empty")

    reference_shape = patch_features[0].shape[:-1]
    residuals = []
    for low_layers, high_layers in diff_pairs:
        low = _select_group_features(
            patch_features, extractor_layers, low_layers,
        )
        high = _select_group_features(
            patch_features, extractor_layers, high_layers,
        )
        if low.shape != high.shape or low.shape[:-1] != reference_shape:
            raise ValueError("Every hierarchical residual must share one patch grid")
        difference = (low - high).float()
        residuals.append(
            difference if preserve_magnitude else F.normalize(difference, dim=-1)
        )
    return torch.cat(residuals, dim=-1)


@dataclass
class HierarchicalResidualSubspace:
    """PCA model of the normal joint Multi-Diff residual trajectory."""

    mean: torch.Tensor
    basis: torch.Tensor
    variance_ratio: float
    score_median: torch.Tensor
    score_scale: torch.Tensor
    extractor_layers: Tuple[int, ...]
    diff_pairs: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]
    preserve_magnitude: bool = False
    score_mode: str = "q"
    retained_eigenvalues: Optional[torch.Tensor] = None
    t2_score_median: Optional[torch.Tensor] = None
    t2_score_scale: Optional[torch.Tensor] = None
    t2_weight: float = 0.5

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    @property
    def dimension(self) -> int:
        return self.basis.shape[0]

    @torch.inference_mode()
    def anomaly_map(self, patch_features: List[torch.Tensor]) -> torch.Tensor:
        descriptor = build_joint_hierarchical_residual_descriptor(
            patch_features,
            self.extractor_layers,
            self.diff_pairs,
            preserve_magnitude=self.preserve_magnitude,
        )
        centered = descriptor - self.mean.to(descriptor.device)
        basis = self.basis.to(descriptor.device)
        coefficients = centered @ basis
        reconstruction = coefficients @ basis.t()
        residual = (centered - reconstruction).square().sum(dim=-1)
        q_calibrated = (
            residual - self.score_median.to(residual.device)
        ) / self.score_scale.to(residual.device).clamp_min(1e-8)
        if self.score_mode == "q":
            return q_calibrated.unsqueeze(1)
        if self.score_mode != "dual":
            raise ValueError(f"Unsupported HRS score mode: {self.score_mode}")
        if (
            self.retained_eigenvalues is None
            or self.t2_score_median is None
            or self.t2_score_scale is None
        ):
            raise ValueError("Dual HRS requires retained eigenvalues and T2 calibration")
        eigenvalues = self.retained_eigenvalues.to(coefficients.device)
        t2 = (
            coefficients.square() / eigenvalues.clamp_min(1e-8)
        ).sum(dim=-1)
        t2_calibrated = (
            t2 - self.t2_score_median.to(t2.device)
        ) / self.t2_score_scale.to(t2.device).clamp_min(1e-8)
        combined = (
            (1.0 - self.t2_weight) * q_calibrated
            + self.t2_weight * t2_calibrated
        )
        return combined.unsqueeze(1)


@torch.inference_mode()
def fit_hierarchical_residual_subspace(
    extractor,
    reference_images: torch.Tensor,
    diff_pairs: Sequence[DiffPair],
    augment_mode: str = "rotate8",
    explained_variance: float = 0.99,
    batch_size: int = 8,
    preserve_magnitude: bool = False,
    score_mode: str = "q",
    t2_weight: float = 0.5,
) -> HierarchicalResidualSubspace:
    """Fit PCA to concatenated normal Multi-Diff residual patch descriptors."""
    from dinov2_vad import expand_reference_images

    if not 0.0 < explained_variance < 1.0:
        raise ValueError("explained_variance must lie in (0,1)")
    if score_mode not in ("q", "dual"):
        raise ValueError("score_mode must be 'q' or 'dual'")
    if not 0.0 <= t2_weight <= 1.0:
        raise ValueError("t2_weight must lie in [0,1]")

    expanded = expand_reference_images(
        reference_images, augment=True, augment_mode=augment_mode,
    )
    descriptors = []
    for start in range(0, expanded.shape[0], batch_size):
        patch_features, _ = extractor.extract_patch_tokens(
            expanded[start:start + batch_size],
        )
        descriptor = build_joint_hierarchical_residual_descriptor(
            patch_features,
            extractor.layers,
            diff_pairs,
            preserve_magnitude=preserve_magnitude,
        )
        descriptors.append(descriptor.reshape(-1, descriptor.shape[-1]).cpu())

    normal = torch.cat(descriptors).float().to(reference_images.device)
    mean = normal.mean(dim=0)
    centered = normal - mean
    covariance = centered.t() @ centered / max(centered.shape[0] - 1, 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0.0)
    eigenvectors = eigenvectors[:, order]
    cumulative = eigenvalues.cumsum(0) / eigenvalues.sum().clamp_min(1e-12)
    rank = int(torch.searchsorted(
        cumulative,
        torch.tensor(explained_variance, device=cumulative.device),
    ).item()) + 1
    basis = eigenvectors[:, :rank].contiguous()
    retained_eigenvalues = eigenvalues[:rank].contiguous()
    retained = float(cumulative[rank - 1])

    coefficients = centered @ basis
    reconstruction = coefficients @ basis.t()
    normal_scores = (centered - reconstruction).square().sum(dim=-1)
    score_median = normal_scores.median()
    score_scale = (
        torch.quantile(normal_scores, 0.99) - score_median
    ).clamp_min(1e-8)
    normal_t2_scores = (
        coefficients.square() / retained_eigenvalues.clamp_min(1e-8)
    ).sum(dim=-1)
    t2_score_median = normal_t2_scores.median()
    t2_score_scale = (
        torch.quantile(normal_t2_scores, 0.99) - t2_score_median
    ).clamp_min(1e-8)

    frozen_pairs = tuple(
        (tuple(low), tuple(high)) for low, high in diff_pairs
    )
    return HierarchicalResidualSubspace(
        mean=mean,
        basis=basis,
        variance_ratio=retained,
        score_median=score_median,
        score_scale=score_scale,
        extractor_layers=tuple(extractor.layers),
        diff_pairs=frozen_pairs,
        preserve_magnitude=preserve_magnitude,
        score_mode=score_mode,
        retained_eigenvalues=retained_eigenvalues,
        t2_score_median=t2_score_median,
        t2_score_scale=t2_score_scale,
        t2_weight=t2_weight,
    )
