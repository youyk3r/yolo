"""S4-C/W-D readout and experimental S1-S4 P4/P5 assembly."""

import math

import torch
from torch import nn

from .d_wmfb import E19DetailWMFBBackbone
from .rgbt import (
    HaarWavelet,
    SemanticBandContext,
    SemanticBandRecalibration,
    SemanticCrossModalComplement,
)


class _Source(nn.Module):
    """Read one source for one use and band; M additionally reads receiver and donor relations."""

    def __init__(self, channels, d, out, directional):
        super().__init__()
        self.cand = nn.Conv2d(channels, d, 1)
        self.value = nn.Conv2d(channels, out, 1)
        self.roles = nn.ModuleList(nn.Conv2d(d, d, 1) for _ in range(2 if directional else 0))
        self.gate = nn.Sequential(nn.Conv2d((4 + len(self.roles)) * d, 1, 1), nn.Sigmoid())
        nn.init.zeros_(self.gate[0].bias)
        nn.init.normal_(self.value.weight, std=1e-3)
        nn.init.zeros_(self.value.bias)

    def forward(self, x, ref, receiver=None, donor=None):
        cand = self.cand(x)
        desc = [ref, cand, (ref - cand).abs(), ref * cand]
        if self.roles:
            desc.extend((self.roles[0](receiver), self.roles[1](donor)))
        return self.gate(torch.cat(desc, 1)) * self.value(x)


class _Use(nn.Module):
    """Own four band-specific sets of sources, their references, and one injection strength."""

    def __init__(self, widths, ref_width, d, out):
        super().__init__()
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.refs = nn.ModuleList(nn.Conv2d(ref_width, d, 1) for _ in range(4))
        self.bands = nn.ModuleList(
            nn.ModuleDict({s: _Source(c, d, out, s in ('to_rgb', 'to_ir')) for s, c in widths.items()})
            for _ in range(4)
        )

    def forward(self, sources, references, relations, size, coeffs=None):
        bands = []
        alpha = self.raw_alpha.sigmoid()
        for b, heads in enumerate(self.bands):
            ref = self.refs[b](references[b])
            hr, hi = relations[0][b], relations[1][b]
            parts = []
            for s, head in heads.items():
                roles = (hr, hi) if s == 'to_rgb' else (hi, hr) if s == 'to_ir' else ()
                parts.append(head(sources[s][b], ref, *roles))
            delta = sum(parts)
            bands.append(delta if coeffs is None else coeffs[b] + alpha * delta)
        spatial = HaarWavelet.idwt(bands[0], bands[1:], size)
        return alpha * spatial if coeffs is None else spatial


class SemanticResidualReadout(nn.Module):
    """S4 at P4 (return_modal=True) or P5 (False); consume aligned four-band producer outputs."""

    def __init__(self, rgb_channels, ir_channels, relation_channels, fused_channels, return_modal):
        super().__init__()
        cr, ci, d = rgb_channels, ir_channels, relation_channels
        self.widths = (cr, ci, d)
        self.base = nn.Conv2d(4 * (cr + ci), fused_channels, 1)
        nn.init.zeros_(self.base.bias)  # Keep PyTorch's default Conv2d weight initialization.
        self.fused = _Use(dict(rgb=cr, ir=ci, to_rgb=d, to_ir=d, k=d), cr + ci, d, fused_channels)
        self.rgb = _Use(dict(rgb=cr, to_rgb=d), cr, d, cr) if return_modal else None
        self.ir = _Use(dict(ir=ci, to_ir=d), ci, d, ci) if return_modal else None

    def spatial_base(self, rgb, ir, size):
        """Read RGB then IR in LL/LH/HL/HH order and expand coarse cells, not wavelet coefficients."""
        coarse = self.base(torch.cat((*rgb, *ir), 1))
        return nn.functional.interpolate(coarse, scale_factor=2, mode="nearest")[..., : size[0], : size[1]]

    def forward(self, rgb_a, ir_a, to_rgb, to_ir, relations, k, size, rgb_c=None, ir_c=None):
        """Return P4 (RGB, IR, fused) or the P5 fused tensor. Only P4 requires raw C."""
        cr, ci, d = self.widths
        if len(size) != 2 or min(size) < 1 or len(relations) != 2 or len(rgb_a) != 4:
            raise ValueError('Expected positive original H/W, two relation groups and four bands')
        if self.rgb is not None and (rgb_c is None or ir_c is None):
            raise ValueError('P4 requires raw RGB and IR coefficient groups')
        batch = rgb_a[0].size(0)
        h, w = ((v + 1) // 2 for v in size)
        groups = [(rgb_a, cr), (ir_a, ci), (to_rgb, d), (to_ir, d), (k, d), *((g, d) for g in relations)]
        if self.rgb is not None:
            groups.extend(((rgb_c, cr), (ir_c, ci)))
        for group, width in groups:
            if len(group) != 4 or any(t.shape != (batch, width, h, w) for t in group):
                raise ValueError(f'Expected four bands of shape {(batch, width, h, w)}')
        sources = dict(rgb=rgb_a, ir=ir_a, to_rgb=to_rgb, to_ir=to_ir, k=k)
        refs = [torch.cat(pair, 1) for pair in zip(rgb_a, ir_a)]
        base = self.spatial_base(rgb_a, ir_a, size)
        correction = self.fused(sources, refs, relations, size)
        if (base.shape, base.dtype, base.device) != (correction.shape, correction.dtype, correction.device):
            raise ValueError('Spatial base and correction must match before injection')
        fused = base + correction
        if self.rgb is None:
            return fused
        return self.rgb(sources, rgb_c, relations, size, rgb_c), self.ir(sources, ir_c, relations, size, ir_c), fused


class SemanticWMFBScale(nn.Module):
    """Compose the frozen S1-A0, S2-C, S3-B, and S4-C/W-D mechanisms at one scale."""

    def __init__(self, channels, relation_channels, mid_dilation, return_modal):
        super().__init__()
        self.channels = channels
        self.relation_channels = relation_channels
        self.return_modal = return_modal
        self.s1_rgb = SemanticBandRecalibration(channels)
        self.s1_ir = SemanticBandRecalibration(channels)
        self.s2 = SemanticCrossModalComplement(channels, channels, relation_channels)
        self.s3 = SemanticBandContext(channels, channels, relation_channels, mid_dilation)
        self.s4 = SemanticResidualReadout(channels, channels, relation_channels, channels, return_modal)

    def forward(self, rgb, ir):
        """Run one DWT per modality, route C/A/H/M/K, and return the approved S4 outputs."""
        if rgb.ndim != 4 or ir.ndim != 4 or rgb.shape != ir.shape:
            raise ValueError("RGB and IR scale inputs must have identical BCHW shapes")
        if rgb.shape[1] != self.channels:
            raise ValueError(f"Expected {self.channels} channels per modality")
        ll_rgb, high_rgb, size = HaarWavelet.dwt(rgb)
        ll_ir, high_ir, ir_size = HaarWavelet.dwt(ir)
        if size != ir_size:
            raise ValueError("RGB and IR DWT metadata must match")
        # HaarWavelet.dwt returns LL and a tuple containing LH, HL, HH.
        c_rgb = (ll_rgb, *high_rgb)
        c_ir = (ll_ir, *high_ir)
        a_rgb, a_ir = self.s1_rgb(c_rgb), self.s1_ir(c_ir)
        m_ir_to_rgb, m_rgb_to_ir, relations = self.s2(c_rgb, a_rgb, c_ir, a_ir, return_relations=True)
        k = self.s3(a_rgb, a_ir, m_ir_to_rgb, m_rgb_to_ir)
        return self.s4(a_rgb, a_ir, m_ir_to_rgb, m_rgb_to_ir, relations, k, size, c_rgb, c_ir)


class SemanticWMFBBackbone(E19DetailWMFBBackbone):
    """Experimental P4/P5 S-WMFB assembly over the unchanged D-WMFB P2/P3 backbone."""

    def __init__(self, p2, p3, p4, p5, k_p2, k_p3, beta_p2, beta_p3):
        super().__init__(p2, p3, p4, p5, k_p2, k_p3, beta_p2, beta_p3)
        # S4 replaces E19's P4/P5 fusion outputs; unused E19 fusion and post-fusion SPPF are removed.
        del self.fuse_p4, self.fuse_p5, self.sppf
        self.swmfb_p4 = SemanticWMFBScale(p4, p4 // 4, mid_dilation=2, return_modal=True)
        self.swmfb_p5 = SemanticWMFBScale(p5, p5 // 4, mid_dilation=3, return_modal=False)

    def forward(self, x):
        """Return D-WMFB P2/P3 and S-WMFB P4/P5 fused maps for the Neck."""
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"{type(self).__name__} expects [B, 6, H, W], got {tuple(x.shape)}")
        rgb, ir = x[:, :3], x[:, 3:6]
        outputs = []
        for level in (2, 3):
            rgb = getattr(self, f"rgb_p{level}")(rgb)
            ir = getattr(self, f"ir_p{level}")(ir)
            fuse = self.fuse_p2 if level == 2 else self.fuse_p3
            fused, rgb, ir = self._fuse_scale(level, rgb, ir, fuse)
            outputs.append(fused)

        rgb, ir = self.rgb_p4(rgb), self.ir_p4(ir)
        rgb, ir, p4_fused = self.swmfb_p4(rgb, ir)
        p5_rgb, p5_ir = self.rgb_p5(rgb), self.ir_p5(ir)
        p5_fused = self.swmfb_p5(p5_rgb, p5_ir)
        return [*outputs, p4_fused, p5_fused]
