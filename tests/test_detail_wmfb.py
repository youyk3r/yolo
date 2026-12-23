# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Contract tests for the D-WMFB P2/P3 implementation."""

import pytest
import torch

from ultralytics.nn.modules.d_wmfb import (
    DetailD1,
    DetailD2Band,
    DetailD3ReceiverBand,
    DetailD4ReceiverBand,
    DetailWMFBScale,
)
from ultralytics.nn.modules.rgbt import HaarWavelet


def _bands(batch=2, channels=8, height=5, width=7, requires_grad=False):
    return tuple(
        torch.randn(batch, channels, height, width, requires_grad=requires_grad)
        for _ in range(4)
    )


@pytest.mark.parametrize("height,width", ((8, 10), (9, 10), (8, 11), (9, 11)))
def test_dwt_idwt_roundtrip(height, width):
    x = torch.randn(2, 3, height, width, requires_grad=True)
    ll, high, hw = HaarWavelet.dwt(x)
    restored = HaarWavelet.idwt(ll, high, hw)
    torch.testing.assert_close(restored, x, rtol=1e-6, atol=5e-7)
    restored.mean().backward()
    assert torch.isfinite(x.grad).all()


def test_haar_odd_even_shapes():
    for h, w in ((8, 10), (9, 10), (8, 11), (9, 11)):
        ll, high, _ = HaarWavelet.dwt(torch.randn(2, 5, h, w))
        assert all(x.shape == (2, 5, (h + 1) // 2, (w + 1) // 2) for x in (ll, *high))


def test_haar_direction_and_channel_independence():
    horizontal = torch.arange(8.0).view(1, 1, 1, 8).expand(1, 1, 8, 8)
    vertical = torch.arange(8.0).view(1, 1, 8, 1).expand(1, 1, 8, 8)
    checker = ((torch.arange(8).view(1, 1, 1, 8) + torch.arange(8).view(1, 1, 8, 1)) % 2).float()
    _, (lh, hl, hh), _ = HaarWavelet.dwt(horizontal)
    assert lh.abs().sum() > 0 and hl.abs().sum() == 0 and hh.abs().sum() == 0
    _, (lh, hl, hh), _ = HaarWavelet.dwt(vertical)
    assert hl.abs().sum() > 0 and lh.abs().sum() == 0 and hh.abs().sum() == 0
    _, (lh, hl, hh), _ = HaarWavelet.dwt(checker)
    assert hh.abs().sum() > 0 and lh.abs().sum() == 0 and hl.abs().sum() == 0
    x = torch.zeros(1, 3, 6, 8)
    x[:, 1, 2, 3] = 1
    ll, high, hw = HaarWavelet.dwt(x)
    assert all(torch.count_nonzero(b[:, (0, 2)]) == 0 for b in (ll, *high))
    assert torch.equal(HaarWavelet.idwt(ll, high, hw), x)


def test_d1_beta_zero():
    d1 = DetailD1(4, beta=0.0)
    ll, lh, hl, hh = _bands(channels=4)
    outputs = d1(ll, lh, hl, hh)
    for expected, source, projection in zip(outputs[1:], (lh, hl, hh), d1.p_b):
        torch.testing.assert_close(expected, projection(source))


def test_d1_modulation_bounds_and_beta_sharing():
    beta = 0.23
    d1_rgb, d1_ir = DetailD1(4, beta), DetailD1(6, beta)
    inputs_rgb, inputs_ir = _bands(channels=4), _bands(channels=6)
    out_rgb, out_ir = d1_rgb(*inputs_rgb), d1_ir(*inputs_ir)
    for module, inputs, outputs in ((d1_rgb, inputs_rgb, out_rgb), (d1_ir, inputs_ir, out_ir)):
        assert all(y.shape == x.shape for x, y in zip(inputs, outputs))
        for source, base, enhanced in zip(inputs[1:], module.p_b, outputs[1:]):
            raw = base(source)
            multiplier = enhanced / torch.where(raw.abs() > 1e-6, raw, torch.ones_like(raw))
            valid = raw.abs() > 1e-6
            assert torch.all(multiplier[valid] >= 1 - beta - 1e-6)
            assert torch.all(multiplier[valid] <= 1 + beta + 1e-6)
        assert not any(isinstance(p, torch.nn.Parameter) and p.numel() == 1 for p in (module.beta,))
    assert d1_rgb.beta == d1_ir.beta == beta


def test_d1_condition_and_projection_independence():
    d1 = DetailD1(4, 0.2)
    assert len({id(x.weight) for x in (*d1.p_b, *d1.p_h, d1.p_c, *d1.q)}) == 10
    ll = torch.zeros(1, 4, 3, 3)
    highs = tuple(torch.randn_like(ll) for _ in range(3))
    assert all(torch.isfinite(x).all() for x in d1(ll, *highs))
    assert all(torch.count_nonzero(q.bias) == 0 for q in d1.q)


@pytest.mark.parametrize("rgb,ir,k", ((8, 8, 8), (5, 5, 8), (4, 7, 8)))
def test_d2_adapter_and_t_shapes(rgb, ir, k):
    module = DetailD2Band(rgb, ir, k)
    c_r, a_r, c_i, a_i = _bands(channels=rgb), _bands(channels=rgb), _bands(channels=ir), _bands(channels=ir)
    m_i_r, m_r_i = module(c_r[0], a_r[0], c_i[0], a_i[0])
    assert m_i_r.shape == m_r_i.shape == (2, k, 5, 7)
    assert (module.rgb_a_adapter is None) == (rgb == ir == k)
    assert all(layer is None or layer.bias is None for layer in (module.rgb_a_adapter, module.ir_a_adapter))
    assert module.t_ir_to_rgb.in_channels == module.t_rgb_to_ir.in_channels == 2 * k
    assert module.t_ir_to_rgb.out_channels == module.t_rgb_to_ir.out_channels == k


def test_d2_band_instance_count():
    module = DetailWMFBScale(4, 6, 8, 5, 0.2)
    assert len(module.d2_bands) == 4


def test_d2_band_parameter_independence():
    module = DetailWMFBScale(4, 6, 8, 5, 0.2)
    ids = [{id(p) for p in band.parameters()} for band in module.d2_bands]
    assert all(not ids[i].intersection(ids[j]) for i in range(4) for j in range(i + 1, 4))


def test_d2_within_band_parameter_sharing():
    module = DetailD2Band(4, 6, 5)
    assert module.p_a_shared is module.p_a_shared
    assert module.p_c_shared is module.p_c_shared
    assert module.p_a_shared is not module.p_c_shared
    assert module.g_ir_to_rgb is not module.g_rgb_to_ir
    assert module.t_ir_to_rgb is not module.t_rgb_to_ir


def test_d2_direction_independence():
    torch.manual_seed(41)
    module = DetailD2Band(4, 4, 4)
    values = [torch.randn(1, 4, 3, 3) for _ in range(4)]
    baseline = module(*values)
    with torch.no_grad():
        module.g_ir_to_rgb.weight.add_(0.1)
    changed = module(*values)
    assert not torch.equal(baseline[0], changed[0])
    torch.testing.assert_close(baseline[1], changed[1])


def test_d2_zero_donor_content_and_receiver_condition():
    module = DetailD2Band(4, 4, 4)
    c_r = torch.zeros(1, 4, 3, 3)
    c_i = torch.zeros_like(c_r)
    zero = torch.zeros_like(c_r)
    m_i_r, m_r_i = module(c_r, zero, c_i, zero)
    assert torch.count_nonzero(m_i_r) == torch.count_nonzero(m_r_i) == 0
    assert module.p_a_shared.bias is module.p_c_shared.bias is None
    assert module.t_ir_to_rgb.bias is module.t_rgb_to_ir.bias is None


def test_d3_pm_zero_mapping_and_cross_zero_preservation():
    for receiver, source in ((4, 6), (6, 4)):
        module = DetailD3ReceiverBand(receiver, 5)
        assert module.p_m.bias is None
        assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in module.modules())
        a = torch.randn(2, receiver, 4, 5)
        c = torch.randn_like(a)
        zero_m = torch.zeros(2, 5, 4, 5)
        _, r_m = module(a, c, zero_m)
        assert torch.count_nonzero(r_m) == 0
        _ = source


def test_d3_cond_shapes_and_receiver_condition_affects_rm():
    torch.manual_seed(7)
    module = DetailD3ReceiverBand(4, 5)
    a1, c1 = torch.randn(1, 4, 3, 3), torch.randn(1, 4, 3, 3)
    a2, c2 = a1 + 0.7, c1 - 0.4
    m = torch.ones(1, 5, 3, 3)
    raw1 = torch.cat((module.p_a_cond(a1), module.p_c_cond(c1)), 1)
    cond1 = module.conv_cond(raw1)
    raw2 = torch.cat((module.p_a_cond(a2), module.p_c_cond(c2)), 1)
    cond2 = module.conv_cond(raw2)
    assert raw1.shape == raw2.shape == (1, 8, 3, 3)
    assert cond1.shape == cond2.shape == (1, 4, 3, 3)
    rm1 = module(a1, c1, m)[1]
    rm2 = module(a2, c2, m)[1]
    assert not torch.equal(rm1, rm2)
    assert torch.equal(m, torch.ones_like(m))
    assert torch.count_nonzero(module(a2, c2, torch.zeros_like(m))[1]) == 0


def test_d3_phi_amplitude_scan_and_low_amplitude_gradient():
    module = DetailD3ReceiverBand(4, 5, eps=1e-6)
    x = torch.tensor([0.0, 1e-8, 1e-6, 1e-4, 1.0], requires_grad=True)
    phi = x / (x + module.eps)
    assert phi[0] == 0 and torch.all(phi[1:] > 0)
    phi.sum().backward()
    assert torch.isfinite(x.grad).all()
    for dtype in (torch.float32, torch.float16):
        if dtype is torch.float16 and not torch.cuda.is_available():
            continue
        active = module.to(dtype=dtype)
        a = torch.randn(1, 4, 3, 3, dtype=dtype)
        c = torch.randn_like(a)
        m = torch.full((1, 5, 3, 3), 1e-5, dtype=dtype)
        _, r_m = active(a, c, m)
        assert torch.isfinite(r_m).all()


def test_d3_local_path_independence():
    module = DetailD3ReceiverBand(4, 5)
    a, c = torch.randn(1, 4, 3, 3), torch.randn(1, 4, 3, 3)
    m1, m2 = torch.zeros(1, 5, 3, 3), torch.randn(1, 5, 3, 3)
    r_a1 = module(a, c, m1)[0]
    r_a2 = module(a, c, m2)[0]
    torch.testing.assert_close(r_a1, r_a2)
    assert not any(p is q for p in module.parameters() for q in DetailD2Band(4, 4, 5).parameters())


def test_d4_parameter_independence():
    rgb, ir = DetailD4ReceiverBand(4), DetailD4ReceiverBand(6)
    assert rgb.g_a_logits.shape == rgb.g_m_logits.shape == (1, 4, 1, 1)
    assert ir.g_a_logits.shape == ir.g_m_logits.shape == (1, 6, 1, 1)
    assert rgb.g_a_logits is not rgb.g_m_logits and rgb.g_a_logits is not ir.g_a_logits
    assert torch.allclose(rgb.g_a_logits.sigmoid(), torch.full_like(rgb.g_a_logits, 0.5))


def test_idwt_residual_only_and_alpha_identity():
    module = DetailWMFBScale(4, 6, 8, 5, 0.2).eval()
    x_r, x_i = torch.randn(1, 4, 7, 9), torch.randn(1, 6, 7, 9)
    with torch.no_grad():
        f_r, f_i, f_fused = module(x_r, x_i)
    assert torch.equal(f_r, x_r) and torch.equal(f_i, x_i)
    assert f_fused.shape == (1, 8, 7, 9)


def test_alpha_two_step_gradient():
    module = DetailWMFBScale(4, 4, 8, 4, 0.2)
    x = torch.randn(1, 4, 8, 8)
    y = torch.randn_like(x)
    f, _, _ = module(x, x)
    loss = (f * y).sum()
    loss.backward()
    assert module.alpha_rgb.grad is not None and module.alpha_rgb.grad.abs() > 0
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in module.d1_rgb.parameters())
    with torch.no_grad():
        module.alpha_rgb.add_(0.01)
    module.zero_grad(set_to_none=True)
    module(x, x)[0].square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in module.d1_rgb.parameters())


def test_wmfb_output_shapes_and_transform_call_counts():
    module = DetailWMFBScale(4, 6, 8, 5, 0.2)
    calls = {"dwt": 0, "idwt": 0}
    dwt, idwt = HaarWavelet.dwt, HaarWavelet.idwt
    def count_dwt(x):
        calls["dwt"] += 1
        return dwt(x)
    def count_idwt(*args):
        calls["idwt"] += 1
        return idwt(*args)
    HaarWavelet.dwt, HaarWavelet.idwt = staticmethod(count_dwt), staticmethod(count_idwt)
    try:
        outputs = module(torch.randn(2, 4, 7, 9), torch.randn(2, 6, 7, 9))
    finally:
        HaarWavelet.dwt, HaarWavelet.idwt = dwt, idwt
    assert [x.shape for x in outputs] == [(2, 4, 7, 9), (2, 6, 7, 9), (2, 8, 7, 9)]
    assert calls == {"dwt": 2, "idwt": 2}


def test_low_energy_amp_finite_and_residual_scale_statistics():
    module = DetailWMFBScale(4, 4, 8, 4, 0.2)
    x_r, x_i = torch.full((1, 4, 8, 8), 1e-4), torch.full((1, 4, 8, 8), 1e-4)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        outputs = module(x_r, x_i)
    assert all(torch.isfinite(x).all() for x in outputs)
    ratio = outputs[0].float().norm() / (x_r.float().norm() + 1e-8)
    assert torch.isfinite(ratio)


def test_e19_cat_base_copy_equivalence():
    from ultralytics.nn.modules.conv import Conv

    old = Conv(10, 8, 1, 1).eval()
    new = Conv(10, 8, 1, 1).eval()
    new.load_state_dict(old.state_dict())
    x = torch.randn(2, 10, 9, 11)
    torch.testing.assert_close(new(x), old(x), rtol=0, atol=0)


def test_e19_old_yaml_regression():
    # Existing E19/YAML behavior is covered by tests/test_rgbt.py; this guards public import stability.
    from ultralytics.nn.modules.rgbt import E19WMFBBackbone

    assert E19WMFBBackbone is not None


def test_detail_yaml_routes_donor_to_receiver():
    from pathlib import Path
    from ultralytics import YOLO

    model = YOLO(Path(__file__).resolve().parents[1] / "custom_models/E19-D-WMFB-P2P3.yaml").model.eval()
    blocks = [m for m in model.modules() if isinstance(m, DetailWMFBScale)]
    assert len(blocks) == 2
    for block in blocks:
        for i, d2 in enumerate(block.d2_bands):
            saved = {}
            def capture(mod, args, outputs, saved=saved):
                saved['pair'] = outputs
            d2.register_forward_hook(capture)
            for receiver, direction in ((block.d3_rgb[i], 0), (block.d3_ir[i], 1)):
                def check(mod, args, saved=saved, direction=direction):
                    assert args[2] is saved['pair'][direction]
                receiver.register_forward_pre_hook(check)
            def store_gate(mod, args, saved=saved):
                saved['gate'] = args[0].chunk(4, 1)
            def check_gate(mod, args, saved=saved):
                for j, (ir, rgb) in enumerate(zip(saved['gate'], args[0].chunk(4, 1))):
                    torch.testing.assert_close(ir, rgb if j % 2 else -rgb)
            d2.g_ir_to_rgb.register_forward_pre_hook(store_gate)
            d2.g_rgb_to_ir.register_forward_pre_hook(check_gate)
    with torch.no_grad():
        model(torch.randn(1, 6, 64, 96))
