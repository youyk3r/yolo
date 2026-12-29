# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""RGB and infrared dual-branch modules."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from .block import C2f, SPPF
from .conv import CBAM, Conv, CoordinateAttention, DWConv, ECAttention, EMAAttention

__all__ = (
    "BGF",
    "MFB",
    "DualInputBackbone",
    "MultiScaleDualInputBackbone",
    "P3ToP2Residual",
    "ResCGAFFP2Backbone",
    "CMAEnhance",
    "ASPPEnhance",
    "NonLocalEnhance",
    "E19WMFBBackbone",
    "E19WMFBPreBackbone",
)


def _make_modality_stem(channels: int) -> nn.Sequential:
    """Build one modality branch from a three-channel input to P3/8 features."""
    return nn.Sequential(
        Conv(3, channels // 4, 3, 2),
        Conv(channels // 4, channels // 2, 3, 2),
        C2f(channels // 2, channels // 2, n=1, shortcut=True),
        Conv(channels // 2, channels, 3, 2),
        C2f(channels, channels, n=1, shortcut=True),
    )


def _make_modality_stage(in_channels: int, out_channels: int, repeats: int) -> nn.Sequential:
    """Downsample and refine one modality at the next feature scale."""
    return nn.Sequential(
        Conv(in_channels, out_channels, 3, 2),
        C2f(out_channels, out_channels, n=repeats, shortcut=True),
    )


class AFF(nn.Module):
    """Attentional feature fusion for two same-scale modality features."""

    def __init__(self, channels: int, out_channels: int, reduction: int = 4):
        """Initialize AFF with local/global attention and a concat projection."""
        super().__init__()
        hidden_channels = max(channels // reduction, 8)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.act = nn.Sigmoid()
        self.project = Conv(channels * 2, out_channels, 1, 1)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Weight each modality adaptively, then keep both streams before projection."""
        mixed = rgb + ir
        weights = self.act(self.local_att(mixed) + self.global_att(mixed))
        return self.project(torch.cat((rgb * weights, ir * (1.0 - weights)), dim=1))


class ResidualAFF(nn.Module):
    """Residual AFF-v2 fusion that preserves the baseline concat path."""

    def __init__(self, channels: int, out_channels: int, reduction: int = 4, alpha: float = 0.1):
        """Initialize a baseline fusion path plus a learnable AFF residual."""
        super().__init__()
        self.base = Conv(channels * 2, out_channels, 1, 1)
        self.aff = AFF(channels, out_channels, reduction)
        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Fuse with Cat + 1x1 Conv as the main path and AFF-v2 as residual enhancement."""
        return self.base(torch.cat((rgb, ir), dim=1)) + self.alpha * self.aff(rgb, ir)


class ConcatGatedAFF(nn.Module):
    """Concat-gated AFF that predicts modality weights from RGB/IR contrast."""

    def __init__(
        self,
        channels: int,
        out_channels: int,
        reduction: int = 4,
        attention_mode: str = "ours_ours",
        weight_mode: str = "complement",
    ):
        """Initialize concat-gated AFF with local/global attention and a concat projection."""
        super().__init__()
        if attention_mode not in {"rfc_rfc", "ours_ours", "rfc_ours", "ours_rfc"}:
            raise ValueError(f"attention_mode must be one of rfc_rfc, ours_ours, rfc_ours, ours_rfc, got {attention_mode!r}")
        if weight_mode not in {"complement", "softmax", "independent", "norm_independent"}:
            raise ValueError(
                f"weight_mode must be one of complement, softmax, independent, norm_independent, got {weight_mode!r}"
            )
        self.attention_mode = attention_mode
        self.weight_mode = weight_mode
        hidden_channels = max(channels // reduction, 8)
        gate_channels = channels * 2
        self.local_att = nn.Sequential(
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.rfc_channel = nn.Sequential(
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.rfc_spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.modality_local = nn.Sequential(
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels * 2, 1, bias=True),
        )
        self.modality_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels * 2, 1, bias=True),
        )
        self.act = nn.Sigmoid()
        self.project = Conv(gate_channels, out_channels, 1, 1)

    def forward(self, Frgb: torch.Tensor, Fir: torch.Tensor) -> torch.Tensor:
        """Fuse feature inputs with ``Fcat=[Frgb,Fir]`` and a learned modality gate.

        The gate follows ``A=sigmoid(A_local(Fcat)+A_global(Fcat))``. The returned feature is
        ``P([Frgb*A,Fir*(1-A)])`` for complementary weights, or the selected two-stream
        weighting variant for other ``weight_mode`` values.
        """
        if Frgb.ndim != 4 or Fir.ndim != 4 or Frgb.shape != Fir.shape:
            raise ValueError(
                "ResCGAFF expects matching [B, C, H, W] Frgb/Fir tensors, "
                f"got {tuple(Frgb.shape)} and {tuple(Fir.shape)}"
            )
        mixed = torch.cat((Frgb, Fir), dim=1)
        if self.weight_mode == "complement":
            if self.attention_mode == "ours_ours":
                weights = self.act(self.local_att(mixed) + self.global_att(mixed))
            else:
                channel_pool = torch.cat((mixed.mean(dim=1, keepdim=True), mixed.amax(dim=1, keepdim=True)), dim=1)
                rfc_spatial = self.rfc_spatial(channel_pool)
                rfc_channel = self.rfc_channel(mixed.mean(dim=(2, 3), keepdim=True)) + self.rfc_channel(
                    mixed.amax(dim=(2, 3), keepdim=True)
                )
                if self.attention_mode == "rfc_rfc":
                    weights = self.act(rfc_channel) * self.act(rfc_spatial)
                elif self.attention_mode == "rfc_ours":
                    weights = self.act(rfc_channel + self.local_att(mixed))
                else:  # ours_rfc
                    weights = self.act(self.global_att(mixed)) * self.act(rfc_spatial)
            rgb_weight, ir_weight = weights, 1.0 - weights
        else:
            logits = self.modality_local(mixed) + self.modality_global(mixed)
            logits = logits.reshape(logits.shape[0], 2, -1, logits.shape[2], logits.shape[3])
            if self.weight_mode == "softmax":
                modality_weights = torch.softmax(logits, dim=1)
                rgb_weight, ir_weight = modality_weights[:, 0], modality_weights[:, 1]
            else:
                rgb_weight, ir_weight = torch.sigmoid(logits[:, 0]), torch.sigmoid(logits[:, 1])
                if self.weight_mode == "norm_independent":
                    total = rgb_weight + ir_weight + 1e-6
                    rgb_weight = 2.0 * rgb_weight / total
                    ir_weight = 2.0 * ir_weight / total
        return self.project(torch.cat((Frgb * rgb_weight, Fir * ir_weight), dim=1))


class ResidualConcatGatedAFF(nn.Module):
    """Residual concat-gated AFF fusion that preserves the baseline concat path."""

    def __init__(
        self,
        channels: int,
        out_channels: int,
        reduction: int = 4,
        alpha: float = 0.1,
        attention_mode: str = "ours_ours",
        weight_mode: str = "complement",
        residual_attention: nn.Module | None = None,
        fusion: str = "r3",
        gate_init: float = -2.0,
    ):
        """Initialize ResCGAFF with optional attention inside its residual enhancement path."""
        super().__init__()
        self.base = Conv(channels * 2, out_channels, 1, 1)
        self.aff = ConcatGatedAFF(channels, out_channels, reduction, attention_mode, weight_mode)
        self.residual_attention = residual_attention or nn.Identity()
        _configure_residual_fusion(self, fusion, out_channels, alpha, gate_init)

    def forward(self, Frgb: torch.Tensor, Fir: torch.Tensor) -> torch.Tensor:
        """Apply the ResCGAFF equation ``Fout=B([Frgb,Fir])+alpha*P([Frgb*A,Fir*(1-A)])``."""
        if Frgb.ndim != 4 or Fir.ndim != 4 or Frgb.shape != Fir.shape:
            raise ValueError(
                "ResCGAFF expects matching [B, C, H, W] Frgb/Fir tensors, "
                f"got {tuple(Frgb.shape)} and {tuple(Fir.shape)}"
            )
        residual = self.residual_attention(self.aff(Frgb, Fir))
        return _apply_residual_fusion(self, self.base(torch.cat((Frgb, Fir), dim=1)), residual)


class PostFusionAttention(nn.Module):
    """Apply attention after a complete two-input fusion, including its residual addition."""

    def __init__(self, fusion: nn.Module, attention: nn.Module):
        """Compose an existing fusion module with output attention."""
        super().__init__()
        self.fusion = fusion
        self.attention = attention

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Refine the fused feature before it feeds the neck and shared backbone."""
        return self.attention(self.fusion(rgb, ir))


class CMAEnhance(nn.Module):
    """Bidirectional cross-modal attention enhancement with a fixed output width."""

    def __init__(self, channels: int, out_channels: int, reduction: int = 4):
        """Initialize cross-attention projections for RGB-to-IR and IR-to-RGB updates."""
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.rgb_q = nn.Conv2d(channels, hidden, 1, bias=False)
        self.ir_k = nn.Conv2d(channels, hidden, 1, bias=False)
        self.ir_v = nn.Conv2d(channels, hidden, 1, bias=False)
        self.ir_q = nn.Conv2d(channels, hidden, 1, bias=False)
        self.rgb_k = nn.Conv2d(channels, hidden, 1, bias=False)
        self.rgb_v = nn.Conv2d(channels, hidden, 1, bias=False)
        self.project = Conv(hidden * 2, out_channels, 1, 1)
        self.scale = hidden**-0.5

    def _cross(self, query, key, value):
        """Compute scaled cross-attention over flattened spatial tokens."""
        b, _, h, w = query.shape
        q = query.flatten(2).transpose(1, 2)
        k = key.flatten(2)
        v = value.flatten(2).transpose(1, 2)
        return torch.softmax(q @ k * self.scale, dim=-1) @ v, h, w

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Return projected bidirectional cross-modal attention features."""
        rgb_to_ir, h, w = self._cross(self.rgb_q(rgb), self.ir_k(ir), self.ir_v(ir))
        ir_to_rgb, _, _ = self._cross(self.ir_q(ir), self.rgb_k(rgb), self.rgb_v(rgb))
        enhanced = torch.cat((rgb_to_ir.transpose(1, 2).reshape(rgb.shape[0], -1, h, w),
                              ir_to_rgb.transpose(1, 2).reshape(rgb.shape[0], -1, h, w)), dim=1)
        return self.project(enhanced)


class ASPPEnhance(nn.Module):
    """Apply shared-width atrous context branches independently to both modalities."""

    def __init__(self, channels: int, out_channels: int, reduction: int = 4):
        """Initialize three atrous branches and a final projection."""
        super().__init__()
        hidden = max(out_channels // (3 * reduction), 8)
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=dilation, dilation=dilation, bias=False),
                          nn.BatchNorm2d(hidden), nn.SiLU(inplace=True))
            for dilation in (1, 2, 3)
        )
        self.project = Conv(hidden * len(self.branches) * 2, out_channels, 1, 1)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Return concatenated RGB/IR multi-dilation context projected to output width."""
        features = [branch(stream) for stream in (rgb, ir) for branch in self.branches]
        return self.project(torch.cat(features, dim=1))


class NonLocalEnhance(nn.Module):
    """Model long-range intra-modal dependencies with reduced query/key channels."""

    def __init__(self, channels: int, out_channels: int, reduction: int = 4):
        """Initialize independent RGB and IR non-local projections."""
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.q = nn.Conv2d(channels, hidden, 1, bias=False)
        self.k = nn.Conv2d(channels, hidden, 1, bias=False)
        self.v = nn.Conv2d(channels, hidden, 1, bias=False)
        self.project = Conv(hidden * 2, out_channels, 1, 1)
        self.scale = hidden**-0.5

    def _self(self, stream):
        """Compute reduced non-local self-attention for one modality."""
        b, _, h, w = stream.shape
        q = self.q(stream).flatten(2).transpose(1, 2)
        k = self.k(stream).flatten(2)
        v = self.v(stream).flatten(2).transpose(1, 2)
        return (torch.softmax(q @ k * self.scale, dim=-1) @ v).transpose(1, 2).reshape(b, -1, h, w)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Return projected RGB/IR non-local responses."""
        return self.project(torch.cat((self._self(rgb), self._self(ir)), dim=1))


def _configure_residual_fusion(module: nn.Module, fusion: str, channels: int, alpha: float, gate_init: float) -> None:
    """Configure an R1-R5 residual injection rule on a fusion module."""
    fusion = fusion.lower()
    if fusion not in {"r1", "r2", "r3", "r4", "r5"}:
        raise ValueError(f"Unknown residual fusion {fusion!r}")
    module.fusion_name = fusion
    if fusion == "r3":
        module.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
    elif fusion == "r4":
        module.channel_alpha = nn.Parameter(torch.full((1, channels, 1, 1), alpha))
    elif fusion == "r5":
        module.gate = nn.Conv2d(channels * 2, channels, 1)
        nn.init.constant_(module.gate.bias, gate_init)


def _apply_residual_fusion(module: nn.Module, base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Inject a residual tensor into its base tensor using the configured R1-R5 rule."""
    if module.fusion_name == "r1":
        return base + residual
    if module.fusion_name == "r2":
        return base + 0.1 * residual
    if module.fusion_name == "r3":
        return base + module.alpha * residual
    if module.fusion_name == "r4":
        return base + module.channel_alpha * residual
    gate = torch.sigmoid(module.gate(torch.cat((base, residual), dim=1)))
    return base + gate * residual


class DualStreamEnhanceFusion(nn.Module):
    """Fuse two modality streams with a selectable enhancement and residual rule."""

    def __init__(self, channels: int, out_channels: int, module: str = "none", fusion: str = "r0",
                 reduction: int = 4, alpha: float = 0.1, gate_init: float = -2.0):
        """Initialize a shared base path and one explicitly configured residual path."""
        super().__init__()
        module = module.lower()
        fusion = fusion.lower()
        modules = {"cma": CMAEnhance, "aspp": ASPPEnhance, "nonlocal": NonLocalEnhance}
        if module not in ("none", *modules):
            raise ValueError(f"Unknown enhancement module {module!r}")
        if fusion not in {"r0", "r1", "r2", "r3", "r4", "r5"}:
            raise ValueError(f"Unknown residual fusion {fusion!r}")
        if module == "none" and fusion != "r0":
            raise ValueError("An enhancement module is required for residual modes other than r0")
        self.module_name = module
        self.base = Conv(channels * 2, out_channels, 1, 1)
        self.enhance = modules[module](channels, out_channels, reduction) if module != "none" else None
        if self.enhance is not None:
            _configure_residual_fusion(self, fusion, out_channels, alpha, gate_init)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Return the configured base plus residual enhancement output."""
        base = self.base(torch.cat((rgb, ir), dim=1))
        if self.enhance is None:
            return base
        return _apply_residual_fusion(self, base, self.enhance(rgb, ir))


class BGF(nn.Module):
    """Bilateral guided fusion base branch with sigmoid guidance and cross-modal residual updates."""

    def __init__(self, channels: int, out_channels: int):
        """Initialize BGF for two same-scale modality features."""
        super().__init__()
        self.rgb_conv = Conv(channels, channels, 3, 1)
        self.ir_conv = Conv(channels, channels, 3, 1)
        self.rgb_gate = nn.Sequential(Conv(channels, channels, 3, 1), nn.Sigmoid())
        self.ir_gate = nn.Sequential(Conv(channels, channels, 3, 1), nn.Sigmoid())
        self.rgb_add = Conv(channels, channels, 3, 1)
        self.ir_add = Conv(channels, channels, 3, 1)
        self.project = Conv(channels * 2, out_channels, 3, 1)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Fuse modalities with independent gates, bilateral additions, and final refinement."""
        if rgb.ndim != 4 or ir.ndim != 4 or rgb.shape != ir.shape:
            raise ValueError(f"BGF expects matching [B, C, H, W] tensors, got {tuple(rgb.shape)} and {tuple(ir.shape)}")
        rgb_m = self.rgb_conv(rgb) * self.rgb_gate(rgb)
        ir_m = self.ir_conv(ir) * self.ir_gate(ir)
        return self.project(torch.cat((rgb_m + self.rgb_add(ir), ir_m + self.ir_add(rgb)), dim=1))


class MFB(nn.Module):
    """Multi-modal factorized bilinear fusion base branch."""

    def __init__(self, channels: int, out_channels: int):
        """Initialize factorized cross-modal multiplicative fusion."""
        super().__init__()
        self.rgb_conv = Conv(channels, channels, 3, 1)
        self.ir_conv = Conv(channels, channels, 3, 1)
        self.rgb_factor = Conv(channels, channels, 3, 1)
        self.ir_factor = Conv(channels, channels, 3, 1)
        self.rgb_add = Conv(channels, channels, 3, 1)
        self.ir_add = Conv(channels, channels, 3, 1)
        self.project = Conv(channels * 2, out_channels, 3, 1)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Fuse modalities with factorized elementwise cross-modal interactions and refinement."""
        if rgb.ndim != 4 or ir.ndim != 4 or rgb.shape != ir.shape:
            raise ValueError(f"MFB expects matching [B, C, H, W] tensors, got {tuple(rgb.shape)} and {tuple(ir.shape)}")
        rgb_m = self.rgb_conv(rgb) * self.ir_factor(ir) + self.rgb_add(rgb)
        ir_m = self.ir_conv(ir) * self.rgb_factor(rgb) + self.ir_add(ir)
        return self.project(torch.cat((rgb_m, ir_m), dim=1))


class ESeriesFusion(nn.Module):
    """Select an E-series base branch and optionally add the unchanged current attention branch."""

    def __init__(
        self, channels: int, out_channels: int, base_branch: str = "cat", use_attention: bool = True,
        reduction: int = 4, alpha: float = 0.1,
    ):
        """Initialize one E0-E5 P3 fusion configuration."""
        super().__init__()
        if base_branch == "cat":
            self.base = Conv(channels * 2, out_channels, 1, 1)
        elif base_branch == "bgf":
            self.base = BGF(channels, out_channels)
        elif base_branch == "mfb":
            self.base = MFB(channels, out_channels)
        else:
            raise ValueError(f"base_branch must be cat, bgf, or mfb, got {base_branch!r}")
        self.base_branch = base_branch
        self.use_attention = use_attention
        if use_attention:
            self.attention = ConcatGatedAFF(channels, out_channels, reduction, "ours_ours", "complement")
            self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Return base fusion, optionally augmented by the current complementary attention branch."""
        base = self.base(torch.cat((rgb, ir), dim=1)) if self.base_branch == "cat" else self.base(rgb, ir)
        return base + self.alpha * self.attention(rgb, ir) if self.use_attention else base


class DifferenceAwareAFF(nn.Module):
    """Difference-aware concat-gated AFF for RGB/IR modality fusion."""

    def __init__(self, channels: int, out_channels: int, reduction: int = 4, mode: str = "full"):
        """Initialize difference-aware AFF with selectable difference and consistency cues."""
        super().__init__()
        if mode not in {"full", "difference", "consistency"}:
            raise ValueError(f"mode must be 'full', 'difference', or 'consistency', got {mode!r}")

        self.use_difference = mode in {"full", "difference"}
        self.use_consistency = mode in {"full", "consistency"}
        hidden_channels = max(channels // reduction, 8)
        gate_channels = channels * (2 + int(self.use_difference) + int(self.use_consistency))
        self.local_att = nn.Sequential(
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gate_channels, hidden_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        self.act = nn.Sigmoid()
        self.project = Conv(channels * 2, out_channels, 1, 1)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Fuse RGB/IR features using modality, difference, and consistency cues."""
        cues = [rgb, ir]
        if self.use_difference:
            cues.append(torch.abs(rgb - ir))
        if self.use_consistency:
            cues.append(rgb * ir)
        mixed = torch.cat(cues, dim=1)
        weights = self.act(self.local_att(mixed) + self.global_att(mixed))
        return self.project(torch.cat((rgb * weights, ir * (1.0 - weights)), dim=1))


class ResidualDifferenceAwareAFF(nn.Module):
    """Residual difference-aware fusion that preserves the baseline concat path."""

    def __init__(
        self, channels: int, out_channels: int, reduction: int = 4, alpha: float = 0.1, mode: str = "full"
    ):
        """Initialize a baseline fusion path plus a learnable difference-aware residual."""
        super().__init__()
        self.base = Conv(channels * 2, out_channels, 1, 1)
        self.aff = DifferenceAwareAFF(channels, out_channels, reduction, mode)
        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Fuse with Cat + 1x1 Conv as the main path and difference-aware AFF as residual enhancement."""
        return self.base(torch.cat((rgb, ir), dim=1)) + self.alpha * self.aff(rgb, ir)


class P3ToP2Residual(nn.Module):
    """Inject projected Neck P3 into the P2 lateral feature with an optional gate."""

    def __init__(self, channels: int, gain: float = 0.1, gated: bool = False):
        """Set the fixed residual gain and initialize the optional gate to unit weight."""
        super().__init__()
        self.gain = gain
        self.gate = nn.Conv2d(2 * channels, channels, 1) if gated else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Resize the projected P3 to P2 resolution and add the residual to P2."""
        p2, p3 = features
        residual = nn.functional.interpolate(p3, size=p2.shape[-2:], mode="nearest")
        if self.gate is not None:
            residual = residual * (2.0 * self.gate(torch.cat((p2, residual), dim=1)).sigmoid())
        return p2 + self.gain * residual


class P2Fusion(nn.Module):
    """Fuse P2 RGB/IR features with a baseline, difference residual, or frequency-conditioned modality gate."""

    modality_modes = {"modality_gate", "independent_modality_gate", "high_frequency_gate", "low_frequency_gate"}

    def __init__(
        self, channels: int, out_channels: int, reduction: int = 4, alpha: float = 0.1, mode: str = "baseline"
    ):
        """Initialize the selected P2 fusion mode."""
        super().__init__()
        modes = {"baseline", "difference", "base_difference", "base_difference_gate", *self.modality_modes}
        if mode not in modes:
            raise ValueError(
                f"P2 fusion mode must be one of {tuple(sorted(modes))}, got {mode!r}"
            )
        self.mode = mode
        self.base = Conv(channels * 2, out_channels, 1, 1)
        if mode in {"difference", "base_difference", "base_difference_gate"}:
            self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
            branch_channels = channels if mode == "difference" else channels + out_channels
            self.difference = nn.Sequential(
                DWConv(branch_channels, branch_channels, 3, 1),
                Conv(branch_channels, out_channels, 1, 1),
            )
        if mode == "base_difference_gate":
            self.gate = nn.Sequential(Conv(out_channels * 2, out_channels, 1, 1), nn.Sigmoid())
        if mode in self.modality_modes:
            hidden_channels = max(channels // reduction, 8)
            self.modality_gate = nn.Sequential(
                nn.Conv2d(channels * 4, hidden_channels, 1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden_channels, channels * 2, 1, bias=True),
            )
            nn.init.zeros_(self.modality_gate[-1].weight)
            nn.init.zeros_(self.modality_gate[-1].bias)
            kernel = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
            self.register_buffer("lowpass_kernel", kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

    def _frequency_cues(self, rgb: torch.Tensor, ir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return matched joint-strength and cross-modal difference cues for the selected frequency band."""
        if self.mode in {"modality_gate", "independent_modality_gate"}:
            return torch.zeros_like(rgb), torch.zeros_like(ir)
        rgb_low = nn.functional.conv2d(rgb, self.lowpass_kernel, padding=1, groups=rgb.shape[1])
        ir_low = nn.functional.conv2d(ir, self.lowpass_kernel, padding=1, groups=ir.shape[1])
        if self.mode == "high_frequency_gate":
            rgb_band, ir_band = rgb - rgb_low, ir - ir_low
        else:
            rgb_band, ir_band = rgb_low, ir_low
        return (rgb_band.abs() + ir_band.abs()) * 0.5, (rgb_band - ir_band).abs()

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Fuse P2 streams with the configured baseline, residual, or modality-weighting path."""
        if self.mode in self.modality_modes:
            joint, difference = self._frequency_cues(rgb, ir)
            logits = self.modality_gate(torch.cat((rgb, ir, joint, difference), dim=1))
            logits = logits.reshape(logits.shape[0], 2, -1, *logits.shape[2:])
            weights = (
                1.0 + 0.5 * logits.tanh() if self.mode == "independent_modality_gate" else 2.0 * logits.softmax(dim=1)
            )
            return self.base(torch.cat((rgb * weights[:, 0], ir * weights[:, 1]), dim=1))
        base = self.base(torch.cat((rgb, ir), dim=1))
        if self.mode == "baseline":
            return base
        difference = torch.abs(rgb - ir)
        branch_input = difference if self.mode == "difference" else torch.cat((base, difference), dim=1)
        enhanced = self.difference(branch_input)
        if self.mode == "base_difference_gate":
            enhanced = self.gate(torch.cat((base, enhanced), dim=1)) * enhanced
        return base + self.alpha * enhanced


class DualInputBackbone(nn.Module):
    """Extract multi-scale features from separate RGB and infrared branches.

    The input is a six-channel tensor with RGB in channels 0:3 and infrared data in channels 3:6. Each modality has an
    independent stem through the P3 stage, after which the branches are fused and processed by shared layers.
    """

    def __init__(
        self,
        p3_channels: int = 64,
        p4_channels: int = 128,
        p5_channels: int = 256,
        use_aff: bool = False,
        aff_reduction: int = 4,
        residual_aff: bool = False,
        residual_alpha: float = 0.1,
        residual_cgaff: bool = False,
        residual_daff: bool = False,
        da_mode: str = "full",
        cgaff_attention: str = "ours_ours",
        cgaff_weight: str = "complement",
    ):
        """Initialize the dual-branch backbone."""
        super().__init__()
        # P3 output is concatenated from RGB/IR branches, so each branch first produces half the channels.
        branch_channels = p3_channels // 2
        if branch_channels < 8 or p3_channels % 2:
            raise ValueError("p3_channels must be an even integer of at least 16")

        # RGB/IR stems have the same structure but independent parameters for modality-specific features.
        self.rgb_stem = _make_modality_stem(branch_channels)
        self.ir_stem = _make_modality_stem(branch_channels)

        # Fuse RGB/IR at P3. Residual variants keep Cat + 1x1 Conv as the main path.
        if residual_daff:
            self.fuse = ResidualDifferenceAwareAFF(
                branch_channels, p3_channels, aff_reduction, residual_alpha, da_mode
            )
        elif residual_cgaff:
            self.fuse = ResidualConcatGatedAFF(
                branch_channels, p3_channels, aff_reduction, residual_alpha, cgaff_attention, cgaff_weight
            )
        elif residual_aff:
            self.fuse = ResidualAFF(branch_channels, p3_channels, aff_reduction, residual_alpha)
        elif use_aff:
            self.fuse = AFF(branch_channels, p3_channels, aff_reduction)
        else:
            self.fuse = Conv(p3_channels, p3_channels, 1, 1)

        # Shared backbone after fusion produces P4/16 and P5/32 features.
        self.p4 = nn.Sequential(
            Conv(p3_channels, p4_channels, 3, 2),
            C2f(p4_channels, p4_channels, n=2, shortcut=True),
        )
        self.p5 = nn.Sequential(
            Conv(p4_channels, p5_channels, 3, 2),
            C2f(p5_channels, p5_channels, n=1, shortcut=True),
            SPPF(p5_channels, p5_channels, 5),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return fused P3, P4, and P5 feature maps."""
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"DualInputBackbone expects [B, 6, H, W], got {tuple(x.shape)}")

        # The six-channel input stores RGB in the first three channels and infrared in the last three channels.
        rgb = self.rgb_stem(x[:, :3])
        ir = self.ir_stem(x[:, 3:6])

        # AFF variants receive the two modalities directly; the plain baseline uses Cat + 1x1 Conv.
        p3 = (
            self.fuse(rgb, ir)
            if isinstance(
                self.fuse,
                (
                    AFF,
                    ResidualAFF,
                    ConcatGatedAFF,
                    ResidualConcatGatedAFF,
                    DifferenceAwareAFF,
                    ResidualDifferenceAwareAFF,
                ),
            )
            else self.fuse(torch.cat((rgb, ir), dim=1))
        )

        p4 = self.p4(p3)
        p5 = self.p5(p4)
        return [p3, p4, p5]


class P2FrequencyResidual(nn.Module):
    """Build a P2 residual from independently gated, locally decomposed RGB/IR bands."""

    def __init__(self, channels: int, out_channels: int):
        """Initialize four independent band gates and a zero residual gain."""
        super().__init__()
        self.gate = nn.Conv2d(6 * channels, 4 * channels, 1)
        self.proj = nn.Conv2d(4 * channels, out_channels, 1)
        self.alpha = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _lowpass(x: torch.Tensor) -> torch.Tensor:
        """Approximate the low-frequency band with replicate-padded local averaging."""
        return nn.functional.avg_pool2d(nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Return the scaled contribution without changing the original P2 feature."""
        rgb_low, ir_low = self._lowpass(rgb), self._lowpass(ir)
        rgb_high, ir_high = rgb - rgb_low, ir - ir_low
        bands = torch.cat((rgb_low, rgb_high, ir_low, ir_high), dim=1)
        cues = torch.cat((bands, (rgb_low - ir_low).abs(), (rgb_high - ir_high).abs()), dim=1)
        return self.alpha * self.proj(bands * self.gate(cues).sigmoid())


class CrossScaleSemanticResidual(nn.Module):
    """Supply gated higher-level semantics to a finer feature before the Neck."""

    def __init__(
        self,
        target_channels: int,
        source_channels: int,
        width: int,
        difference_aware: bool = False,
        spatial_gate: bool = False,
        sample_adaptive_alpha: bool = False,
    ):
        """Initialize cross-scale projections and the selected residual controls."""
        super().__init__()
        self.source = nn.Conv2d(source_channels, width, 1)
        self.condition = nn.Conv2d(target_channels, width, 1)
        self.difference_aware = difference_aware
        self.spatial_gate = spatial_gate
        self.sample_adaptive_alpha = sample_adaptive_alpha
        gate_channels = 1 if spatial_gate else width
        cue_count = 3 if difference_aware else 2
        self.gate = nn.Conv2d(cue_count * width, gate_channels, 1)
        self.proj = nn.Conv2d(width, target_channels, 1)
        if sample_adaptive_alpha:
            hidden = max(width // 4, 1)
            self.alpha_head = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.alpha_head[-1].weight)
            nn.init.constant_(self.alpha_head[-1].bias, -4.595)
        else:
            self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Return a gated semantic residual, optionally scaled per sample."""
        source = nn.functional.interpolate(self.source(source), size=target.shape[-2:], mode="nearest")
        condition = self.condition(target)
        cues = (condition, source, torch.abs(condition - source)) if self.difference_aware else (condition, source)
        gate = self.gate(torch.cat(cues, dim=1)).sigmoid()
        residual = self.proj(gate * source)
        alpha = (
            self.alpha_head(source.mean(dim=(-2, -1))).sigmoid().view(-1, 1, 1, 1)
            if self.sample_adaptive_alpha
            else self.alpha
        )
        return alpha * residual

# Preserve the class lookup used by existing BT checkpoints.
P5ToP4SemanticResidual = CrossScaleSemanticResidual


class ResCGAFFP2Backbone(nn.Module):
    """Fuse P2/P3 as before, then preserve RGB/IR streams for configurable P4/P5 enhancement."""

    def __init__(
        self,
        p2_channels: int = 32,
        p3_channels: int = 64,
        p4_channels: int = 128,
        p5_channels: int = 256,
        aff_reduction: int = 4,
        residual_alpha: float = 0.1,
        base_branch: str = "cat",
        use_attention: bool = True,
        p2_rescgaff: bool = False,
        p3_attention: str = "none",
        p4_enhance: str = "none",
        p4_fusion: str = "r0",
        p5_enhance: str = "none",
        p5_fusion: str = "r0",
        enhance_reduction: int = 4,
        gate_init: float = -2.0,
        p2_mode: str = "baseline",
        p2_fusion: str = "r3",
        p3_fusion: str = "r3",
        p2_frequency: bool = False,
        p5_to_p4_width: int = 0,
        p3_to_p2_width: int = 0,
        p3_to_p2_difference_aware: bool = False,
        p3_to_p2_spatial_gate: bool = False,
        p3_to_p2_sample_adaptive_alpha: bool = False,
    ):
        """Initialize separate RGB/IR P2-P3 stages and independent P4/P5 dual streams."""
        super().__init__()
        output_channels = (p2_channels, p3_channels, p4_channels, p5_channels)
        if any(channels < 16 or channels % 2 for channels in output_channels):
            raise ValueError("P2, P3, P4, and P5 channels must be even integers of at least 16")

        branch_p2 = p2_channels // 2
        branch_p3 = p3_channels // 2
        stem_channels = branch_p2 // 2
        if stem_channels < 8:
            raise ValueError("p2_channels must be at least 32")

        self.rgb_p2 = nn.Sequential(
            Conv(3, stem_channels, 3, 2),
            Conv(stem_channels, branch_p2, 3, 2),
            C2f(branch_p2, branch_p2, n=1, shortcut=True),
        )
        self.ir_p2 = nn.Sequential(
            Conv(3, stem_channels, 3, 2),
            Conv(stem_channels, branch_p2, 3, 2),
            C2f(branch_p2, branch_p2, n=1, shortcut=True),
        )
        self.fuse_p2 = (
            ResidualConcatGatedAFF(
                branch_p2, p2_channels, aff_reduction, residual_alpha, fusion=p2_fusion, gate_init=gate_init
            )
            if p2_rescgaff
            else (
                Conv(p2_channels, p2_channels, 1, 1)
                if p2_mode == "baseline"
                else P2Fusion(branch_p2, p2_channels, aff_reduction, residual_alpha, p2_mode)
            )
        )

        self.rgb_p3 = _make_modality_stage(branch_p2, branch_p3, repeats=1)
        self.ir_p3 = _make_modality_stage(branch_p2, branch_p3, repeats=1)
        attention_modules = {"cbam": CBAM, "ema": EMAAttention, "ca": CoordinateAttention, "eca": ECAttention}
        if p3_attention not in ("none", *attention_modules):
            raise ValueError(f"Unknown P3 attention {p3_attention!r}; choose from {tuple(attention_modules)}")
        if base_branch == "cat" and use_attention:
            residual_attention = (
                attention_modules[p3_attention](p3_channels) if p3_attention != "none" else None
            )
            self.fuse_p3 = ResidualConcatGatedAFF(
                branch_p3,
                p3_channels,
                aff_reduction,
                residual_alpha,
                residual_attention=residual_attention,
                fusion=p3_fusion,
                gate_init=gate_init,
            )
        else:
            self.fuse_p3 = ESeriesFusion(branch_p3, p3_channels, base_branch, use_attention, aff_reduction, residual_alpha)
            if p3_attention != "none":
                self.fuse_p3 = PostFusionAttention(self.fuse_p3, attention_modules[p3_attention](p3_channels))

        self.rgb_p4 = _make_modality_stage(branch_p3, p4_channels, repeats=2)
        self.ir_p4 = _make_modality_stage(branch_p3, p4_channels, repeats=2)
        self.fuse_p4 = DualStreamEnhanceFusion(
            p4_channels, p4_channels, p4_enhance, p4_fusion, enhance_reduction, residual_alpha, gate_init
        )
        self.rgb_p5 = nn.Sequential(
            Conv(p4_channels, p5_channels, 3, 2),
            C2f(p5_channels, p5_channels, n=1, shortcut=True),
        )
        self.ir_p5 = nn.Sequential(
            Conv(p4_channels, p5_channels, 3, 2),
            C2f(p5_channels, p5_channels, n=1, shortcut=True),
        )
        self.fuse_p5 = DualStreamEnhanceFusion(
            p5_channels, p5_channels, p5_enhance, p5_fusion, enhance_reduction, residual_alpha, gate_init
        )
        self.sppf = SPPF(p5_channels, p5_channels, 5)
        if p2_frequency:
            self.p2_frequency = P2FrequencyResidual(branch_p2, p2_channels)
        if p5_to_p4_width:
            self.p5_to_p4 = CrossScaleSemanticResidual(p4_channels, p5_channels, p5_to_p4_width)
        if p3_to_p2_width:
            self.p3_to_p2 = CrossScaleSemanticResidual(
                p2_channels,
                p3_channels,
                p3_to_p2_width,
                difference_aware=p3_to_p2_difference_aware,
                spatial_gate=p3_to_p2_spatial_gate,
                sample_adaptive_alpha=p3_to_p2_sample_adaptive_alpha,
            )

    def _fuse_p2(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        """Use the configured P2 fusion interface."""
        if isinstance(self.fuse_p2, (ResidualConcatGatedAFF, P2Fusion)):
            return self.fuse_p2(rgb, ir)
        return self.fuse_p2(torch.cat((rgb, ir), dim=1))

    def _fuse_scale(
        self, level: int, rgb: torch.Tensor, ir: torch.Tensor, fuse: Callable[..., torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the fused feature and unchanged modality streams for the next scale."""
        return fuse(rgb, ir), rgb, ir

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return fused P2, P3, P4, and P5 feature maps."""
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"{type(self).__name__} expects [B, 6, H, W], got {tuple(x.shape)}")

        rgb, ir = x[:, :3], x[:, 3:6]
        outputs = []
        for level in range(2, 6):
            rgb = getattr(self, f"rgb_p{level}")(rgb)
            ir = getattr(self, f"ir_p{level}")(ir)
            fuse = self._fuse_p2 if level == 2 else getattr(self, f"fuse_p{level}")
            fused, rgb, ir = self._fuse_scale(level, rgb, ir, fuse)
            outputs.append(fused)
            if level == 2:
                rgb_p2, ir_p2 = rgb, ir

        p2, p3, p4, p5 = outputs
        p5 = self.sppf(p5)
        # Use the original fused P2 as the semantic condition, even when frequency enhancement is enabled.
        if (p3_to_p2 := self._modules.get("p3_to_p2")) is not None:
            p2 = p2 + p3_to_p2(p2, p3)
        if (p2_frequency := self._modules.get("p2_frequency")) is not None:
            p2 = p2 + p2_frequency(rgb_p2, ir_p2)
        if (p5_to_p4 := self._modules.get("p5_to_p4")) is not None:
            p4 = p4 + p5_to_p4(p4, p5)
        return [p2, p3, p4, p5]


class AlternatingConvDFM(nn.Module):
    """Apply shared gated main/auxiliary fusion in both RGB-primary and IR-primary directions.

    The spatial mixer is a depthwise convolution so the module has no extra selective-scan dependency. It keeps the
    alternating main/auxiliary idea from WaveMamba, but it is not the paper's SS2D implementation.
    """

    def __init__(self, channels: int):
        """Create the primary and auxiliary feature processing paths."""
        super().__init__()
        self.primary = nn.Sequential(DWConv(channels, channels, 3, 1), Conv(channels, channels, 1, 1))
        self.auxiliary = nn.Sequential(DWConv(channels, channels, 3, 1), Conv(channels, channels, 1, 1))

    def _one_way(self, primary: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        """Fuse one primary/auxiliary ordering with a primary-derived spatial-channel gate."""
        gate = primary.sigmoid()
        return gate * self.primary(primary) + (1.0 - gate) * self.auxiliary(auxiliary)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both RGB-primary and IR-primary outputs using shared weights."""
        return self._one_way(rgb, ir), self._one_way(ir, rgb)


class HaarWavelet:
    """Single-level orthonormal Haar DWT and IDWT with odd-size support."""

    @staticmethod
    def dwt(x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[int, int]]:
        """Return LL, (LH, HL, HH), and the original spatial size."""
        height, width = x.shape[-2:]
        if height % 2 or width % 2:
            x = nn.functional.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
        a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
        c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
        low = (a + b + c + d) * 0.5
        high = ((a - b + c - d) * 0.5, (a + b - c - d) * 0.5, (a - b - c + d) * 0.5)
        return low, high, (height, width)

    @staticmethod
    def idwt(low: torch.Tensor, high: tuple[torch.Tensor, ...], size: tuple[int, int]) -> torch.Tensor:
        """Reconstruct a tensor from LL/LH/HL/HH and crop padding added for odd dimensions."""
        lh, hl, hh = high
        a = (low + lh + hl + hh) * 0.5
        b = (low - lh + hl - hh) * 0.5
        c = (low + lh - hl - hh) * 0.5
        d = (low - lh - hl + hh) * 0.5
        top = torch.stack((a, b), dim=-1).flatten(-2)
        bottom = torch.stack((c, d), dim=-1).flatten(-2)
        return torch.stack((top, bottom), dim=-2).flatten(-3, -2)[..., : size[0], : size[1]]


class SemanticBandRecalibration(nn.Module):
    """S1-A0: recalibrate signed Haar coefficients for one modality at one scale."""

    def __init__(self, channels: int):
        """Build independent channel heads in LL, LH, HL, HH order."""
        super().__init__()
        hidden = max(8, (channels + 15) // 16)
        self.heads = nn.ModuleList()
        for width in (channels, 2 * channels, 2 * channels, 2 * channels):
            head = nn.Sequential(nn.Conv2d(width, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, channels, 1))
            nn.init.normal_(head[-1].weight, std=1e-3)
            nn.init.zeros_(head[-1].bias)
            self.heads.append(head)

    def forward(self, bands: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Return four candidates without modifying or reconstructing the input coefficients."""
        ll, lh, hl, hh = bands
        outputs = []
        for i, (band, head) in enumerate(zip((ll, lh, hl, hh), self.heads)):
            desc = band.mean(dim=(-2, -1), keepdim=True)
            if i:
                desc = torch.cat((desc, band.abs().mean(dim=(-2, -1), keepdim=True)), dim=1)
            outputs.append(band * (1 + 0.25 * head(desc).tanh()))
        return tuple(outputs)


class _DirectionalSemanticGate(nn.Module):
    """Build one direction-specific receiver/donor gate and donor projection."""

    def __init__(self, channels: int):
        """Create independent demand, confidence, relation, and value projections."""
        super().__init__()
        self.receiver_demand = nn.Conv2d(channels, channels, 1)
        self.donor_confidence = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(channels * 6, channels, 1)
        self.donor_value = nn.Conv2d(channels, channels, 1)

    def forward(self, receiver: torch.Tensor, donor: torch.Tensor) -> torch.Tensor:
        """Return a bounded relation gate applied to the aligned donor representation."""
        relation = torch.cat((receiver, donor, (receiver - donor).abs(), receiver * donor), dim=1)
        demand = self.receiver_demand(receiver)
        confidence = self.donor_confidence(donor)
        gate = torch.sigmoid(self.gate(torch.cat((relation, demand, confidence), dim=1)))
        return gate * self.donor_value(donor)


class SemanticCrossModalComplement(nn.Module):
    """S2-C: form independent bidirectional complements in a shared relation space."""

    def __init__(self, rgb_channels: int, ir_channels: int, relation_channels: int):
        """Build per-band shared projections and independent directional relation heads."""
        super().__init__()
        align_channels = max(rgb_channels, ir_channels)
        self.rgb_channels = rgb_channels
        self.ir_channels = ir_channels
        self.relation_channels = relation_channels
        self.bands = nn.ModuleList()
        self.ir_to_rgb = nn.ModuleList()
        self.rgb_to_ir = nn.ModuleList()
        for _ in range(4):
            band = nn.ModuleDict()
            for role in ("c", "a"):
                if rgb_channels == ir_channels:
                    band[f"{role}_rgb_adapter"] = nn.Identity()
                    band[f"{role}_ir_adapter"] = nn.Identity()
                else:
                    band[f"{role}_rgb_adapter"] = nn.Conv2d(rgb_channels, align_channels, 1)
                    band[f"{role}_ir_adapter"] = nn.Conv2d(ir_channels, align_channels, 1)
                band[f"p_{role}"] = nn.Conv2d(align_channels, relation_channels, 1)
            band["q_rel"] = nn.Conv2d(relation_channels * 2, relation_channels, 1)
            self.bands.append(band)
            self.ir_to_rgb.append(_DirectionalSemanticGate(relation_channels))
            self.rgb_to_ir.append(_DirectionalSemanticGate(relation_channels))

    @staticmethod
    def _validate_bands(bands: tuple[torch.Tensor, ...], channels: int, name: str) -> None:
        """Validate a four-band tuple before any cross-modal projection."""
        if len(bands) != 4:
            raise ValueError(f"{name} must contain LL, LH, HL, HH; got {len(bands)} bands")
        for index, band in enumerate(bands):
            if band.ndim != 4 or band.shape[1] != channels:
                raise ValueError(f"{name}[{index}] must have shape [B, {channels}, H, W], got {tuple(band.shape)}")

    def _project(self, band_index: int, coeff: torch.Tensor, candidate: torch.Tensor, modality: str) -> torch.Tensor:
        """Map one modality's raw and S1 features through shared role-specific projections."""
        band = self.bands[band_index]
        c_aligned = band[f"c_{modality}_adapter"](coeff)
        a_aligned = band[f"a_{modality}_adapter"](candidate)
        return band["q_rel"](torch.cat((band["p_c"](c_aligned), band["p_a"](a_aligned)), dim=1))

    def forward(
        self,
        rgb_coeffs: tuple[torch.Tensor, ...],
        rgb_candidates: tuple[torch.Tensor, ...],
        ir_coeffs: tuple[torch.Tensor, ...],
        ir_candidates: tuple[torch.Tensor, ...],
        return_relations: bool = False,
    ):
        """Return `(M_ir_to_rgb, M_rgb_to_ir)`, optionally with shared-space diagnostics."""
        self._validate_bands(rgb_coeffs, self.rgb_channels, "rgb_coeffs")
        self._validate_bands(rgb_candidates, self.rgb_channels, "rgb_candidates")
        self._validate_bands(ir_coeffs, self.ir_channels, "ir_coeffs")
        self._validate_bands(ir_candidates, self.ir_channels, "ir_candidates")
        outputs_ir_to_rgb, outputs_rgb_to_ir = [], []
        rgb_relations, ir_relations = [], []
        for index in range(4):
            tensors = (rgb_coeffs[index], rgb_candidates[index], ir_coeffs[index], ir_candidates[index])
            # Compare sizes directly to keep tensor dimensions traceable through ONNX export.
            batch, _, height, width = tensors[0].shape
            if any((x.shape[0], *x.shape[-2:]) != (batch, height, width) for x in tensors[1:]):
                raise ValueError(f"RGB/IR C/A band {index} must share batch and spatial dimensions")
            rgb_relation = self._project(index, rgb_coeffs[index], rgb_candidates[index], "rgb")
            ir_relation = self._project(index, ir_coeffs[index], ir_candidates[index], "ir")
            outputs_ir_to_rgb.append(self.ir_to_rgb[index](rgb_relation, ir_relation))
            outputs_rgb_to_ir.append(self.rgb_to_ir[index](ir_relation, rgb_relation))
            rgb_relations.append(rgb_relation)
            ir_relations.append(ir_relation)
        result = (tuple(outputs_ir_to_rgb), tuple(outputs_rgb_to_ir))
        if return_relations:
            return (*result, (tuple(rgb_relations), tuple(ir_relations)))
        return result


class SemanticBandContext(nn.Module):
    """Build fusion-only S3-B context candidates on a single wavelet grid."""

    def __init__(self, rgb_channels, ir_channels, relation_channels, mid_dilation, use_m_condition=True, use_edge_b=True):
        """Fix the input widths, receptive fields and optional conditioning paths at construction."""
        super().__init__()
        d = relation_channels
        self.rgb = nn.ModuleList(nn.Conv2d(rgb_channels, d, 1) for _ in range(4))
        self.ir = nn.ModuleList(nn.Conv2d(ir_channels, d, 1) for _ in range(4))
        self.ll = nn.Conv2d(2 * d, d, 1)

        def branch(rate):
            return nn.Sequential(
                nn.Conv2d(d, d, 3, padding=rate, dilation=rate, groups=d), nn.Conv2d(d, d, 1), nn.SiLU()
            )

        self.local, self.mid = branch(1), branch(mid_dilation)
        self.mix = nn.Conv2d(2 * d, d, 1)
        self.direction = nn.ModuleList(nn.Conv2d(4 * d, d, 1) for _ in range(2)) if use_m_condition else None
        self.condition = nn.Conv2d(2 * d, d, 1) if use_m_condition else None
        self.edge = nn.ModuleList(nn.Conv2d(2 * d, d, 1) for _ in range(3)) if use_edge_b else None
        self.read_ll = nn.Conv2d(2 * d, d, 1)
        self.read_high = nn.ModuleList(nn.Conv2d((4 if use_edge_b else 3) * d, d, 1) for _ in range(3))

    def forward(self, rgb_candidates, ir_candidates, m_ir_to_rgb, m_rgb_to_ir):
        """Read aligned A and raw bidirectional M; return K in LL, LH, HL, HH order."""
        if len(rgb_candidates) != 4 or len(ir_candidates) != 4:
            raise ValueError("Expected four A bands per modality")
        pairs = [torch.cat((self.rgb[i](rgb_candidates[i]), self.ir[i](ir_candidates[i])), 1) for i in range(4)]
        base = self.ll(pairs[0])
        ctx = self.mix(torch.cat((self.local(base), self.mid(base)), 1))
        if self.condition is not None:
            if len(m_ir_to_rgb) != 4 or len(m_rgb_to_ir) != 4:
                raise ValueError("Expected four M bands per direction")
            directions = [head(torch.cat(bands, 1)) for head, bands in zip(self.direction, (m_ir_to_rgb, m_rgb_to_ir))]
            q = self.condition(torch.cat(directions, 1))
            if q.shape != ctx.shape:
                raise ValueError("M condition must match the A context grid")
            ctx = ctx * (1 + 0.25 * q.tanh())
        output = [self.read_ll(torch.cat((base, ctx), 1))]
        for i, pair in enumerate(pairs[1:]):
            inputs = (ctx, pair) if self.edge is None else (ctx, pair, self.edge[i](pair))
            output.append(self.read_high[i](torch.cat(inputs, 1)))
        return tuple(output)


class WaveletHighFrequencyEnhance(nn.Module):
    """Select the stronger RGB/IR high-frequency coefficient and refine it residually."""

    def __init__(self, in_channels: int, out_channels: int):
        """Create high-frequency projection and zero-start refinement."""
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        if in_channels == out_channels:
            with torch.no_grad():
                self.project.weight.zero_()
                self.project.weight[:, :, 0, 0].copy_(torch.eye(in_channels))
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels * 3, 3, padding=1, groups=out_channels * 3, bias=False),
            nn.BatchNorm2d(out_channels * 3),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels * 3, out_channels * 3, 1, bias=False),
        )
        self.alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def _refine(self, bands: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Project and jointly refine the three directional bands."""
        projected = tuple(self.project(band) for band in bands)
        packed = torch.cat(projected, dim=1)
        packed = packed + self.alpha * self.refine(packed)
        return packed.chunk(3, dim=1)

    def forward(self, rgb: tuple[torch.Tensor, ...], ir: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Select the larger-magnitude coefficient at each direction, channel, and location."""
        selected = tuple(torch.where(r.abs() >= i.abs(), r, i) for r, i in zip(rgb, ir))
        return self._refine(selected)

    def forward_single(self, bands: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Refine one modality's high-frequency bands for its next-scale stream."""
        return self._refine(bands)


class WaveletScaleFusion(nn.Module):
    """Process one scale with E19 low-frequency fusion, alternating DFM, and high-frequency reconstruction."""

    def __init__(self, channels: int, out_channels: int):
        """Create low-frequency stream enhancement and current-scale fusion paths."""
        super().__init__()
        self.dfm = AlternatingConvDFM(channels)
        self.stream_projection = nn.Conv2d(channels * 2, channels, 1, bias=True)
        with torch.no_grad():
            self.stream_projection.weight.zero_()
            self.stream_projection.bias.zero_()
            self.stream_projection.weight[:, :channels, 0, 0].copy_(torch.eye(channels))
        self.fusion_residual = nn.Conv2d(channels * 2, out_channels, 1, bias=False)
        self.fusion_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.stream_high = WaveletHighFrequencyEnhance(channels, channels)
        self.fused_high = WaveletHighFrequencyEnhance(channels, out_channels)

    def forward(
        self, rgb: torch.Tensor, ir: torch.Tensor, fuse: Callable[..., torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return current fused output and reconstructed RGB/IR streams for the next scale."""
        low_rgb, high_rgb, size = HaarWavelet.dwt(rgb)
        low_ir, high_ir, _ = HaarWavelet.dwt(ir)
        base = fuse(low_rgb, low_ir)

        # Exchange channel groups before evaluating both main/auxiliary orderings.
        split = low_rgb.shape[1] // 2
        exchanged_rgb = torch.cat((low_rgb[:, :split], low_ir[:, split:]), dim=1)
        exchanged_ir = torch.cat((low_ir[:, :split], low_rgb[:, split:]), dim=1)
        delta_rgb, delta_ir = self.dfm(exchanged_rgb, exchanged_ir)

        fused_low = base + self.fusion_alpha * self.fusion_residual(torch.cat((delta_rgb, delta_ir), dim=1))
        fused_high = self.fused_high(high_rgb, high_ir)
        fused = HaarWavelet.idwt(fused_low, fused_high, size)

        # Each enhanced stream is concatenated with its original low-frequency stream and projected back.
        next_rgb_low = self.stream_projection(torch.cat((low_rgb, delta_rgb), dim=1))
        next_ir_low = self.stream_projection(torch.cat((low_ir, delta_ir), dim=1))
        next_rgb_high = self.stream_high.forward_single(high_rgb)
        next_ir_high = self.stream_high.forward_single(high_ir)
        next_rgb = HaarWavelet.idwt(next_rgb_low, next_rgb_high, size)
        next_ir = HaarWavelet.idwt(next_ir_low, next_ir_high, size)
        return fused, next_rgb, next_ir


class WaveletFeatureEnhance(nn.Module):
    """Enhance RGB/IR streams in the wavelet domain before an E19 scale stage."""

    def __init__(self, channels: int):
        """Create bidirectional low-frequency fusion and separate high-frequency refinement."""
        super().__init__()
        self.dfm = AlternatingConvDFM(channels)
        self.stream_projection = nn.Conv2d(channels * 2, channels, 1, bias=True)
        with torch.no_grad():
            self.stream_projection.weight.zero_()
            self.stream_projection.bias.zero_()
            self.stream_projection.weight[:, :channels, 0, 0].copy_(torch.eye(channels))
        self.high = WaveletHighFrequencyEnhance(channels, channels)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct separately enhanced RGB and IR features at the original spatial size."""
        low_rgb, high_rgb, size = HaarWavelet.dwt(rgb)
        low_ir, high_ir, _ = HaarWavelet.dwt(ir)
        split = low_rgb.shape[1] // 2
        exchanged_rgb = torch.cat((low_rgb[:, :split], low_ir[:, split:]), dim=1)
        exchanged_ir = torch.cat((low_ir[:, :split], low_rgb[:, split:]), dim=1)
        delta_rgb, delta_ir = self.dfm(exchanged_rgb, exchanged_ir)
        next_rgb_low = self.stream_projection(torch.cat((low_rgb, delta_rgb), dim=1))
        next_ir_low = self.stream_projection(torch.cat((low_ir, delta_ir), dim=1))
        next_rgb = HaarWavelet.idwt(next_rgb_low, self.high.forward_single(high_rgb), size)
        next_ir = HaarWavelet.idwt(next_ir_low, self.high.forward_single(high_ir), size)
        return next_rgb, next_ir


class E19WMFBBackbone(ResCGAFFP2Backbone):
    """E19 backbone with the complete Haar WMFB at selected P2-P5 scales."""

    def __init__(
        self,
        p2_channels: int = 32,
        p3_channels: int = 64,
        p4_channels: int = 128,
        p5_channels: int = 256,
        *args,
        wmfb_scales: tuple[int, ...] = (2, 3, 4, 5),
        **kwargs,
    ):
        """Add WMFB only at the specified levels; YAML may supply the levels as a trailing list."""
        if args and isinstance(args[-1], list):
            *args, wmfb_scales = args
        levels = set(wmfb_scales)
        if len(levels) != len(wmfb_scales) or not levels.issubset({2, 3, 4, 5}):
            raise ValueError(f"WMFB scales must be distinct levels from 2 to 5, got {wmfb_scales!r}")

        super().__init__(p2_channels, p3_channels, p4_channels, p5_channels, *args, **kwargs)
        for level, channels in enumerate((p2_channels, p3_channels, p4_channels, p5_channels), start=2):
            if level in levels:
                branch_channels = channels // 2 if level < 4 else channels
                self.add_module(f"wavelet_p{level}", WaveletScaleFusion(branch_channels, channels))

    def _fuse_scale(
        self, level: int, rgb: torch.Tensor, ir: torch.Tensor, fuse: Callable[..., torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the complete WMFB only at levels where it was instantiated."""
        wavelet = self._modules.get(f"wavelet_p{level}")
        if wavelet is not None:
            return wavelet(rgb, ir, fuse)
        return super()._fuse_scale(level, rgb, ir, fuse)


class E19WMFBPreBackbone(ResCGAFFP2Backbone):
    """Apply per-scale DWT/WMFB/IDWT before the original E19 modality and fusion stages."""

    def __init__(
        self,
        p2_channels: int = 32,
        p3_channels: int = 64,
        p4_channels: int = 128,
        p5_channels: int = 256,
        *args,
        wmfb_scales: tuple[int, ...] = (2, 3, 4, 5),
        **kwargs,
    ):
        """Install WMFB at selected scale inputs while retaining all original E19 stages."""
        if args and isinstance(args[-1], list):
            *args, wmfb_scales = args
        levels = set(wmfb_scales)
        if len(levels) != len(wmfb_scales) or not levels.issubset({2, 3, 4, 5}):
            raise ValueError(f"WMFB scales must be distinct levels from 2 to 5, got {wmfb_scales!r}")

        super().__init__(p2_channels, p3_channels, p4_channels, p5_channels, *args, **kwargs)
        input_channels = {2: 3, 3: p2_channels // 2, 4: p3_channels // 2, 5: p4_channels}
        for level in levels:
            self.add_module(f"wavelet_pre_p{level}", WaveletFeatureEnhance(input_channels[level]))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Enhance each selected scale input, then execute the original E19 scale and fusion modules."""
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"{type(self).__name__} expects [B, 6, H, W], got {tuple(x.shape)}")

        rgb, ir = x[:, :3], x[:, 3:6]
        outputs = []
        rgb_p2, ir_p2 = None, None
        for level in range(2, 6):
            wavelet = self._modules.get(f"wavelet_pre_p{level}")
            if wavelet is not None:
                rgb, ir = wavelet(rgb, ir)
            rgb = getattr(self, f"rgb_p{level}")(rgb)
            ir = getattr(self, f"ir_p{level}")(ir)
            fuse = self._fuse_p2 if level == 2 else getattr(self, f"fuse_p{level}")
            fused = fuse(rgb, ir)
            outputs.append(fused)
            if level == 2:
                rgb_p2, ir_p2 = rgb, ir

        p2, p3, p4, p5 = outputs
        p5 = self.sppf(p5)
        if (p3_to_p2 := self._modules.get("p3_to_p2")) is not None:
            p2 = p2 + p3_to_p2(p2, p3)
        if (p2_frequency := self._modules.get("p2_frequency")) is not None:
            p2 = p2 + p2_frequency(rgb_p2, ir_p2)
        if (p5_to_p4 := self._modules.get("p5_to_p4")) is not None:
            p4 = p4 + p5_to_p4(p4, p5)
        return [p2, p3, p4, p5]


class MultiScaleDualInputBackbone(nn.Module):
    """Extract and fuse independent RGB/infrared features at the P3, P4, and P5 scales."""

    def __init__(
        self,
        p3_channels: int = 64,
        p4_channels: int = 128,
        p5_channels: int = 256,  
        aff_reduction: int = 4,
        residual_alpha: float = 0.1,
        fusion_pattern: str = "RRR",
        cgaff_attention: str = "ours_ours",
        cgaff_weight: str = "complement",
    ):
        """Initialize modality-specific stages and the requested P3/P4/P5 residual fusion pattern."""
        super().__init__()
        output_channels = (p3_channels, p4_channels, p5_channels)
        if any(channels < 16 or channels % 8 for channels in output_channels):
            raise ValueError("P3, P4, and P5 channels must be multiples of 8 and at least 16")
        fusion_pattern = fusion_pattern.upper()
        if len(fusion_pattern) != 3 or any(mode not in "RDC" for mode in fusion_pattern):
            raise ValueError(f"fusion_pattern must contain three R/D/C modes for P3/P4/P5, got {fusion_pattern!r}")

        branch_p3 = p3_channels // 2
        branch_p4 = p4_channels * 5 // 8
        branch_p5 = p5_channels * 5 // 8

        # P3 remains half-width; 5/8-width deep branches match the parameter budget of the P3-only baseline.
        self.rgb_stem = _make_modality_stem(branch_p3)
        self.ir_stem = _make_modality_stem(branch_p3)
        self.rgb_p4 = _make_modality_stage(branch_p3, branch_p4, repeats=2)
        self.ir_p4 = _make_modality_stage(branch_p3, branch_p4, repeats=2)
        self.rgb_p5 = _make_modality_stage(branch_p4, branch_p5, repeats=1)
        self.ir_p5 = _make_modality_stage(branch_p4, branch_p5, repeats=1)

        # Each scale selects R=ResCGAFF, D=difference-aware, or C=consistency-aware residual fusion.
        self.fusion_pattern = fusion_pattern
        self.fuse_p3 = self._make_fusion(
            fusion_pattern[0], branch_p3, p3_channels, aff_reduction, residual_alpha, cgaff_attention, cgaff_weight
        )
        self.fuse_p4 = self._make_fusion(
            fusion_pattern[1], branch_p4, p4_channels, aff_reduction, residual_alpha, cgaff_attention, cgaff_weight
        )
        self.fuse_p5 = self._make_fusion(
            fusion_pattern[2], branch_p5, p5_channels, aff_reduction, residual_alpha, cgaff_attention, cgaff_weight
        )
        self.sppf = SPPF(p5_channels, p5_channels, 5)

    @staticmethod
    def _make_fusion(
        mode: str, channels: int, out_channels: int, reduction: int, alpha: float, attention_mode: str, weight_mode: str
    ) -> nn.Module:
        """Build one scale's residual fusion module from its compact mode code."""
        if mode == "R":
            return ResidualConcatGatedAFF(channels, out_channels, reduction, alpha, attention_mode, weight_mode)
        da_mode = "difference" if mode == "D" else "consistency"
        return ResidualDifferenceAwareAFF(channels, out_channels, reduction, alpha, da_mode)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return independently fused P3, P4, and P5 feature maps."""
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"MultiScaleDualInputBackbone expects [B, 6, H, W], got {tuple(x.shape)}")

        rgb_p3 = self.rgb_stem(x[:, :3])
        ir_p3 = self.ir_stem(x[:, 3:6])
        p3 = self.fuse_p3(rgb_p3, ir_p3)

        rgb_p4 = self.rgb_p4(rgb_p3)
        ir_p4 = self.ir_p4(ir_p3)
        p4 = self.fuse_p4(rgb_p4, ir_p4)

        rgb_p5 = self.rgb_p5(rgb_p4)
        ir_p5 = self.ir_p5(ir_p4)
        p5 = self.sppf(self.fuse_p5(rgb_p5, ir_p5))
        return [p3, p4, p5]
