# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Detail-oriented wavelet multimodal feature block for P2/P3."""

from __future__ import annotations

import torch
import torch.nn as nn

from .rgbt import HaarWavelet, ResCGAFFP2Backbone
from .conv import Conv


class DetailD1(nn.Module):
    """D1-B bounded LL-conditioned high-frequency detail enhancement."""

    def __init__(self, channels: int, beta: float):
        """Initialize D1-B."""
        super().__init__()
        if not 0 <= beta < 1:
            raise ValueError("beta must satisfy 0 <= beta < 1")
        self.channels = channels
        self.beta = float(beta)
        self.p_ll = nn.Conv2d(channels, channels, 1)
        self.p_b = nn.ModuleList(nn.Conv2d(channels, channels, 1) for _ in range(3))
        self.p_h = nn.ModuleList(nn.Conv2d(channels, channels, 1) for _ in range(3))
        self.p_c = nn.Conv2d(channels, channels, 1)
        self.q = nn.ModuleList(nn.Conv2d(2 * channels, channels, 1, bias=True) for _ in range(3))
        for layer in self.q:
            nn.init.zeros_(layer.bias)

    def forward(self, ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor):
        """Return enhanced LL/LH/HL/HH bands."""
        highs = (lh, hl, hh)
        ll_out = self.p_ll(ll)
        low_condition = self.p_c(ll)
        outputs = [ll_out]
        for band, p_b, p_h, q in zip(highs, self.p_b, self.p_h, self.q):
            base = p_b(band)
            description = p_h(band)
            gate = torch.sigmoid(q(torch.cat((low_condition, description), dim=1)))
            outputs.append(base * (1 + self.beta * (2 * gate - 1)))
        return tuple(outputs)


class DetailD2Band(nn.Module):
    """D2-C bidirectional complementary candidate generator for one frequency band."""

    def __init__(self, rgb_channels: int, ir_channels: int, common_channels: int):
        """Initialize one-band D2-C."""
        super().__init__()
        self.rgb_channels = rgb_channels
        self.ir_channels = ir_channels
        self.common_channels = common_channels
        skip_adapter = rgb_channels == ir_channels == common_channels
        self.rgb_a_adapter = None if skip_adapter else nn.Conv2d(rgb_channels, common_channels, 1, bias=False)
        self.ir_a_adapter = None if skip_adapter else nn.Conv2d(ir_channels, common_channels, 1, bias=False)
        self.rgb_c_adapter = None if skip_adapter else nn.Conv2d(rgb_channels, common_channels, 1, bias=False)
        self.ir_c_adapter = None if skip_adapter else nn.Conv2d(ir_channels, common_channels, 1, bias=False)
        self.p_a_shared = nn.Conv2d(common_channels, common_channels, 1, bias=False)
        self.p_c_shared = nn.Conv2d(common_channels, common_channels, 1, bias=False)
        self.g_rgb_to_ir = nn.Conv2d(4 * common_channels, common_channels, 1)
        self.g_ir_to_rgb = nn.Conv2d(4 * common_channels, common_channels, 1)
        self.t_rgb_to_ir = nn.Conv2d(2 * common_channels, common_channels, 1, bias=False)
        self.t_ir_to_rgb = nn.Conv2d(2 * common_channels, common_channels, 1, bias=False)

    def _adapt(self, x, adapter):
        return x if adapter is None else adapter(x)

    def forward(self, c_rgb, a_rgb, c_ir, a_ir):
        """Return IR to RGB and RGB to IR candidates."""
        u_rgb = self.p_a_shared(self._adapt(a_rgb, self.rgb_a_adapter))
        u_ir = self.p_a_shared(self._adapt(a_ir, self.ir_a_adapter))
        v_rgb = self.p_c_shared(self._adapt(c_rgb, self.rgb_c_adapter))
        v_ir = self.p_c_shared(self._adapt(c_ir, self.ir_c_adapter))
        du, dv = u_rgb - u_ir, v_rgb - v_ir
        au, av = du.abs(), dv.abs()
        gate_ir = self.g_ir_to_rgb(torch.cat((-du, au, -dv, av), dim=1)).sigmoid()
        gate_rgb = self.g_rgb_to_ir(torch.cat((du, au, dv, av), dim=1)).sigmoid()
        m_ir_to_rgb = gate_ir * self.t_ir_to_rgb(torch.cat((u_ir, v_ir), dim=1))
        m_rgb_to_ir = gate_rgb * self.t_rgb_to_ir(torch.cat((u_rgb, v_rgb), dim=1))
        return m_ir_to_rgb, m_rgb_to_ir


class DetailD3ReceiverBand(nn.Module):
    """D3-C receiver-side residual formation for one receiving modality and band."""

    def __init__(self, receiver_channels: int, common_channels: int, eps: float = 1e-6):
        """Initialize D3-C."""
        super().__init__()
        self.receiver_channels = receiver_channels
        self.common_channels = common_channels
        self.eps = float(eps)
        self.p_a_d3 = nn.Conv2d(receiver_channels, receiver_channels, 1)
        self.p_c_d3 = nn.Conv2d(receiver_channels, receiver_channels, 1)
        self.conv_a = nn.Conv2d(2 * receiver_channels, receiver_channels, 1)
        self.p_m = nn.Conv2d(common_channels, receiver_channels, 1, bias=False)
        self.p_a_cond = nn.Conv2d(receiver_channels, receiver_channels, 1)
        self.p_c_cond = nn.Conv2d(receiver_channels, receiver_channels, 1)
        self.conv_cond = nn.Conv2d(2 * receiver_channels, receiver_channels, 1)
        self.conv_t = nn.Conv2d(2 * receiver_channels, receiver_channels, 1)

    def forward(self, a_receiver_band, c_receiver_band, m_to_receiver_band):
        """Return local and cross-modal residuals."""
        r_a = self.conv_a(torch.cat((self.p_a_d3(a_receiver_band), self.p_c_d3(c_receiver_band)), dim=1))
        m_content = self.p_m(m_to_receiver_band)
        c_raw = torch.cat((self.p_a_cond(a_receiver_band), self.p_c_cond(c_receiver_band)), dim=1)
        c_m = self.conv_cond(c_raw)
        t_m = self.conv_t(torch.cat((m_content, c_m), dim=1))
        with torch.autocast(device_type=m_content.device.type, enabled=False):
            z = m_content.float().abs().mean(dim=1, keepdim=True)
            phi = z / (z + self.eps)
        return r_a, phi.to(dtype=t_m.dtype) * t_m


class DetailD4ReceiverBand(nn.Module):
    """D4-D static source weights for one receiving modality and band."""

    def __init__(self, receiver_channels: int):
        """Initialize D4-D."""
        super().__init__()
        self.g_a_logits = nn.Parameter(torch.zeros(1, receiver_channels, 1, 1))
        self.g_m_logits = nn.Parameter(torch.zeros(1, receiver_channels, 1, 1))

    def forward(self, r_a, r_m):
        """Combine local and cross-modal residuals."""
        return torch.sigmoid(self.g_a_logits) * r_a + torch.sigmoid(self.g_m_logits) * r_m


class DetailWMFBScale(nn.Module):
    """Complete D-WMFB scale with fixed four-band topology."""

    def __init__(
        self,
        rgb_channels: int,
        ir_channels: int,
        fused_channels: int,
        common_channels: int,
        beta: float,
        eps: float = 1e-6,
    ):
        """Initialize one P2 or P3 D-WMFB scale."""
        super().__init__()
        self.rgb_channels = rgb_channels
        self.ir_channels = ir_channels
        self.common_channels = common_channels
        self.d1_rgb = DetailD1(rgb_channels, beta)
        self.d1_ir = DetailD1(ir_channels, beta)
        self.d2_bands = nn.ModuleList(
            DetailD2Band(rgb_channels, ir_channels, common_channels) for _ in range(4)
        )
        self.d3_rgb = nn.ModuleList(DetailD3ReceiverBand(rgb_channels, common_channels, eps) for _ in range(4))
        self.d3_ir = nn.ModuleList(DetailD3ReceiverBand(ir_channels, common_channels, eps) for _ in range(4))
        self.d4_rgb = nn.ModuleList(DetailD4ReceiverBand(rgb_channels) for _ in range(4))
        self.d4_ir = nn.ModuleList(DetailD4ReceiverBand(ir_channels) for _ in range(4))
        self.alpha_rgb = nn.Parameter(torch.zeros(()))
        self.alpha_ir = nn.Parameter(torch.zeros(()))
        self.fused_readout = Conv(rgb_channels + ir_channels, fused_channels, 1, 1)

    @staticmethod
    def _bands(dwt_output):
        ll, high, original_hw = dwt_output
        return (ll, *high), original_hw

    def forward(self, x_rgb: torch.Tensor, x_ir: torch.Tensor):
        """Return RGB, IR and fused outputs."""
        rgb_bands, rgb_hw = self._bands(HaarWavelet.dwt(x_rgb))
        ir_bands, ir_hw = self._bands(HaarWavelet.dwt(x_ir))
        if rgb_hw != ir_hw or any(a.shape[-2:] != b.shape[-2:] for a, b in zip(rgb_bands, ir_bands)):
            raise ValueError("RGB and IR inputs must have matching spatial shapes")
        a_rgb = self.d1_rgb(*rgb_bands)
        a_ir = self.d1_ir(*ir_bands)
        m_ir_to_rgb, m_rgb_to_ir = zip(
            *(band(c_rgb, a_rgb, c_ir, a_ir) for band, c_rgb, a_rgb, c_ir, a_ir in zip(
                self.d2_bands, rgb_bands, a_rgb, ir_bands, a_ir
            ))
        )
        delta_rgb = []
        delta_ir = []
        for index in range(4):
            r_a, r_m = self.d3_rgb[index](a_rgb[index], rgb_bands[index], m_ir_to_rgb[index])
            delta_rgb.append(self.d4_rgb[index](r_a, r_m))
            r_a, r_m = self.d3_ir[index](a_ir[index], ir_bands[index], m_rgb_to_ir[index])
            delta_ir.append(self.d4_ir[index](r_a, r_m))
        delta_x_rgb = HaarWavelet.idwt(delta_rgb[0], tuple(delta_rgb[1:]), rgb_hw)
        delta_x_ir = HaarWavelet.idwt(delta_ir[0], tuple(delta_ir[1:]), ir_hw)
        f_rgb = x_rgb + self.alpha_rgb * delta_x_rgb
        f_ir = x_ir + self.alpha_ir * delta_x_ir
        f_fused = self.fused_readout(torch.cat((f_rgb, f_ir), dim=1))
        return f_rgb, f_ir, f_fused


class E19DetailWMFBBackbone(ResCGAFFP2Backbone):
    """Use detail-oriented fusion at P2/P3 with the E19 CMA/ASPP stages at P4/P5."""

    def __init__(self, p2, p3, p4, p5, k_p2, k_p3, beta_p2, beta_p3):
        super().__init__(p2, p3, p4, p5, p4_enhance="cma", p4_fusion="r4", p5_enhance="aspp", p5_fusion="r3")
        for level, width, k, beta, base in ((2, p2, k_p2, beta_p2, self.fuse_p2),
                                            (3, p3, k_p3, beta_p3, self.fuse_p3.base)):
            block = DetailWMFBScale(width // 2, width // 2, width, k, beta)
            block.fused_readout = base
            setattr(self, f"fuse_p{level}", block)

    def _fuse_scale(self, level, rgb, ir, fuse):
        if level in (2, 3):
            rgb, ir, fused = getattr(self, f"fuse_p{level}")(rgb, ir)
            return fused, rgb, ir
        return super()._fuse_scale(level, rgb, ir, fuse)
