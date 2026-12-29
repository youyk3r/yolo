from pathlib import Path

import pytest
import torch

from ultralytics.nn.modules.rgbt import HaarWavelet, P2FrequencyResidual, ResidualConcatGatedAFF, ResCGAFFP2Backbone, SemanticBandRecalibration, SemanticCrossModalComplement
from ultralytics.nn.tasks import DetectionModel


@pytest.mark.parametrize("fusion", ("r1", "r2", "r3", "r4", "r5"))
def test_rescgaff_residual_fusion(fusion):
    module = ResidualConcatGatedAFF(8, 16, fusion=fusion)
    rgb = torch.randn(2, 8, 10, 10, requires_grad=True)
    ir = torch.randn(2, 8, 10, 10, requires_grad=True)
    output = module(rgb, ir)

    assert output.shape == (2, 16, 10, 10)
    output.mean().backward()
    assert rgb.grad is not None and ir.grad is not None
    if fusion == "r3":
        assert module.alpha.item() == pytest.approx(0.1)
        assert module.alpha.grad is not None
    elif fusion == "r4":
        assert module.channel_alpha.shape == (1, 16, 1, 1)
        assert module.channel_alpha.grad is not None
    elif fusion == "r5":
        assert torch.allclose(module.gate.bias, torch.full_like(module.gate.bias, -2.0))
        assert module.gate.weight.grad is not None


@pytest.mark.parametrize("p2_fusion,p3_fusion", (("r1", "r3"), ("r4", "r3"), ("r5", "r3"), ("r3", "r1"), ("r3", "r4"), ("r3", "r5")))
def test_rescgaff_backbone_fusion_modes(p2_fusion, p3_fusion):
    model = ResCGAFFP2Backbone(
        p2_rescgaff=True,
        p4_enhance="cma",
        p4_fusion="r4",
        p5_enhance="aspp",
        p5_fusion="r3",
        p2_fusion=p2_fusion,
        p3_fusion=p3_fusion,
    )
    outputs = model(torch.randn(1, 6, 64, 64))

    assert [tuple(output.shape) for output in outputs] == [
        (1, 32, 16, 16),
        (1, 64, 8, 8),
        (1, 128, 4, 4),
        (1, 256, 2, 2),
    ]


def test_rescgaff_backbone_legacy_defaults():
    model = ResCGAFFP2Backbone(p2_rescgaff=True)

    assert model.fuse_p2.fusion_name == "r3"
    assert model.fuse_p3.fusion_name == "r3"


@pytest.mark.parametrize(
    "filename,branch_name,level",
    (
        ("ST-stage1-E19-S-P2-LH.yaml", "p2_frequency", 0),
        ("BT-stage1-E19-M1-54.yaml", "p5_to_p4", 2),
    ),
)
def test_e19_residual_variant(filename, branch_name, level):
    configs = Path(__file__).resolve().parents[1] / "custom_models"
    baseline_path = configs / "stage4-E19-P4-CMA-R4-learnable-channel-weight-P5-ASPP-R3-learnable-scalar.yaml"
    baseline = DetectionModel(str(baseline_path), ch=6, verbose=False).eval()
    variant = DetectionModel(str(configs / filename), ch=6, verbose=False).eval()
    base_state = baseline.state_dict()
    branch = getattr(variant.model[0], branch_name)
    prefix = f"model.0.{branch_name}."
    assert set(variant.state_dict()) - set(base_state) == {prefix + key for key in branch.state_dict()}
    missing, unexpected = variant.load_state_dict(base_state, strict=False)
    assert set(missing) == {prefix + key for key in branch.state_dict()}
    assert not unexpected
    for key, value in base_state.items():
        torch.testing.assert_close(variant.state_dict()[key], value, rtol=0, atol=0)

    x = torch.randn(1, 6, 96, 128)
    assert branch.alpha.item() == 0
    with torch.no_grad():
        base_features = baseline.model[0](x)
        for actual, expected in zip(variant.model[0](x), base_features):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(variant(x)[0], baseline(x)[0], rtol=0, atol=0)

    variant.requires_grad_(False)
    branch.requires_grad_(True)
    variant.model[0](x)[level].square().mean().backward()
    assert torch.isfinite(branch.alpha.grad) and branch.alpha.grad.abs() > 0
    with torch.no_grad():
        branch.alpha.fill_(0.1)
    branch.zero_grad()
    features = variant.model[0](x)
    for index, (actual, expected) in enumerate(zip(features, base_features)):
        if index == level:
            assert not torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    features[level].square().mean().backward()
    assert torch.isfinite(branch.proj.weight.grad).all() and branch.proj.weight.grad.abs().sum() > 0


def test_p2_frequency_lowpass_preserves_constant_edges():
    x = torch.full((1, 16, 5, 7), 2.0)
    torch.testing.assert_close(P2FrequencyResidual._lowpass(x), x, rtol=0, atol=0)


@pytest.mark.parametrize("height,width", ((8, 10), (9, 10), (8, 11), (9, 11)))
def test_haar_wavelet_roundtrip_shapes_and_gradients(height, width):
    x = torch.randn(2, 3, height, width, requires_grad=True)

    ll, (lh, hl, hh), original_size = HaarWavelet.dwt(x)
    reconstructed = HaarWavelet.idwt(ll, (lh, hl, hh), original_size)

    expected_band_shape = (2, 3, (height + 1) // 2, (width + 1) // 2)
    assert original_size == (height, width)
    assert all(band.shape == expected_band_shape for band in (ll, lh, hl, hh))
    assert reconstructed.shape == x.shape
    torch.testing.assert_close(reconstructed, x, rtol=1e-6, atol=5e-7)
    reconstructed.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_haar_wavelet_band_direction_order():
    horizontal_ramp = torch.arange(8, dtype=torch.float32).view(1, 1, 1, 8).expand(1, 1, 8, 8)
    vertical_ramp = torch.arange(8, dtype=torch.float32).view(1, 1, 8, 1).expand(1, 1, 8, 8)
    checkerboard = ((torch.arange(8).view(1, 1, 1, 8) + torch.arange(8).view(1, 1, 8, 1)) % 2).float()

    _, (h_lh, h_hl, h_hh), _ = HaarWavelet.dwt(horizontal_ramp)
    _, (v_lh, v_hl, v_hh), _ = HaarWavelet.dwt(vertical_ramp)
    _, (c_lh, c_hl, c_hh), _ = HaarWavelet.dwt(checkerboard)

    assert h_lh.abs().sum() > 0 and h_hl.abs().sum() == 0 and h_hh.abs().sum() == 0
    assert v_hl.abs().sum() > 0 and v_lh.abs().sum() == 0 and v_hh.abs().sum() == 0
    assert c_hh.abs().sum() > 0 and c_lh.abs().sum() == 0 and c_hl.abs().sum() == 0


def test_haar_wavelet_channel_independence():
    x = torch.zeros(1, 3, 6, 8)
    x[:, 1, 2, 3] = 1.0

    bands = HaarWavelet.dwt(x)
    reconstructed = HaarWavelet.idwt(bands[0], bands[1], bands[2])

    assert all(torch.count_nonzero(band[:, (0, 2)]) == 0 for band in (bands[0], *bands[1]))
    torch.testing.assert_close(reconstructed, x, rtol=0, atol=0)


def test_haar_wavelet_signed_coefficients_and_replicated_edges():
    x = torch.tensor([[1., 2., 3.], [4., 8., 6.], [7., 8., 9.]]).reshape(1, 1, 3, 3)
    ll, high, size = HaarWavelet.dwt(x)
    expected = (
        [[7.5, 9.], [15., 18.]],
        [[-2.5, 0.], [-1., 0.]],
        [[-4.5, -3.], [0., 0.]],
        [[1.5, 0.], [0., 0.]],
    )
    for band, values in zip((ll, *high), expected):
        torch.testing.assert_close(band[0, 0], x.new_tensor(values), atol=0, rtol=0)
    torch.testing.assert_close(HaarWavelet.idwt(ll, high, size), x, atol=0, rtol=0)


def test_haar_wavelet_coefficient_synthesis_linearity():
    gen = torch.Generator().manual_seed(32)
    base, delta = (torch.randn(4, 2, 3, 5, 6, generator=gen) for _ in range(2))
    size = (9, 11)
    alpha = 0.1

    def synth(bands):
        return HaarWavelet.idwt(bands[0], tuple(bands[1:]), size)

    torch.testing.assert_close(synth(base + alpha * delta), synth(base) + alpha * synth(delta), rtol=1e-6, atol=5e-7)


def test_s1_a0_statistics_and_independence():
    """Check the signed mean, HF absolute mean, and band-specific gain against a scalar oracle."""
    module = SemanticBandRecalibration(1)
    x = torch.tensor([[[[-2., 2.]]], [[[1., 3.]]]])
    with torch.no_grad():
        for i, head in enumerate(module.heads):
            head[0].weight.zero_()
            head[0].bias.zero_()
            head[0].weight[0, 0] = 1
            if i:
                head[0].weight[0, 1] = 0.5
            head[-1].weight.zero_()
            head[-1].weight[0, 0] = (i + 1) / 4
    outputs = module((x,) * 4)
    for i, out in enumerate(outputs):
        desc = x.new_tensor([1., 3.] if i else [0., 2.]).reshape(2, 1, 1, 1)
        expected_gain = 1 + 0.25 * ((i + 1) / 4 * desc * desc.sigmoid()).tanh()
        torch.testing.assert_close(out, x * expected_gain)
    changed = module((x + 3, x, x, x))
    for old, new in zip(outputs[1:], changed[1:]):
        torch.testing.assert_close(new, old, atol=0, rtol=0)


@pytest.mark.parametrize("channels,height,width", [(3, 1, 1), (129, 9, 10)])
def test_s1_a0_interface_init_and_update(channels, height, width):
    torch.manual_seed(32)
    module = SemanticBandRecalibration(channels)
    x = torch.randn(2, channels, height, width, requires_grad=True)
    low, high, _ = HaarWavelet.dwt(x)
    bands = (low, *high)
    originals = [band.detach().clone() for band in bands]
    outputs = module(bands)
    gains = []
    for i, (band, saved, out, head) in enumerate(zip(bands, originals, outputs, module.heads)):
        assert head[0].in_channels == channels * (1 if i == 0 else 2)
        assert head[0].out_channels == max(8, (channels + 15) // 16)
        assert 0 < head[-1].weight.std() < 0.003 and not head[-1].bias.any()
        torch.testing.assert_close(band, saved, rtol=0, atol=0)
        assert out.shape == saved.shape and out.dtype == saved.dtype and out.device == saved.device
        assert torch.isfinite(out).all()
        if (saved != 0).any():
            gains.append((out[saved != 0] / saved[saved != 0]).detach())
        torch.testing.assert_close(out[saved == 0], saved[saved == 0])
    gain = torch.cat(gains)
    print(f'C={channels} initial gain range: {gain.min().item():.8f}..{gain.max().item():.8f}')
    assert (gain - 1).abs().max() < 0.02
    sum((out * torch.randn_like(out)).mean() for out in outputs).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
    if height > 1:  # A replicated 1x1 input has exactly zero HF, hence no HF-head gradient.
        before = [p.detach().clone() for p in module.parameters()]
        norms = [p.grad.norm().item() for p in module.parameters()]
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0 for p in module.parameters())
        torch.optim.SGD(module.parameters(), lr=0.1).step()
        assert all(not torch.equal(p, old) for p, old in zip(module.parameters(), before))
        print(f'Parameter gradient norms: {min(norms):.3e}..{max(norms):.3e}; all tensors updated')


@pytest.mark.parametrize("rgb_channels,ir_channels", [(8, 8), (5, 9)])
def test_s2_shared_relation_space_and_direction_independence(rgb_channels, ir_channels):
    """Check shared projections, aligned unequal channels, and isolated directional parameters."""
    torch.manual_seed(41)
    module = SemanticCrossModalComplement(rgb_channels, ir_channels, relation_channels=7)
    rgb_c = tuple(torch.randn(2, rgb_channels, 4, 5) for _ in range(4))
    rgb_a = tuple(torch.randn_like(x) for x in rgb_c)
    ir_c = tuple(torch.randn(2, ir_channels, 4, 5) for _ in range(4))
    ir_a = tuple(torch.randn_like(x) for x in ir_c)
    m_ir_rgb, m_rgb_ir, (r_rgb, r_ir) = module(rgb_c, rgb_a, ir_c, ir_a, return_relations=True)

    assert len(m_ir_rgb) == len(m_rgb_ir) == 4
    assert all(x.shape == (2, 7, 4, 5) and torch.isfinite(x).all() for x in (*m_ir_rgb, *m_rgb_ir))
    assert all(x.shape == (2, 7, 4, 5) for x in (*r_rgb, *r_ir))
    for band in module.bands:
        assert band["p_c"] is not band["p_a"]
        assert band["q_rel"] is not band["p_c"]
    assert all(module.bands[i]["p_c"] is not module.bands[j]["p_c"] for i in range(4) for j in range(i + 1, 4))
    assert all(module.bands[i]["p_a"] is not module.bands[j]["p_a"] for i in range(4) for j in range(i + 1, 4))
    assert all(module.bands[i]["q_rel"] is not module.bands[j]["q_rel"] for i in range(4) for j in range(i + 1, 4))
    assert module.ir_to_rgb[0].gate.weight is not module.rgb_to_ir[0].gate.weight
    assert module.ir_to_rgb[0].donor_value.weight is not module.rgb_to_ir[0].donor_value.weight
    if rgb_channels == ir_channels:
        _, _, (same_rgb, same_ir) = module(rgb_c, rgb_a, rgb_c, rgb_a, return_relations=True)
        for left, right in zip(same_rgb, same_ir):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    for direction in (*module.ir_to_rgb, *module.rgb_to_ir):
        rel = torch.randn(2, 7, 4, 5)
        descriptor = torch.cat((rel, rel, rel.abs(), rel * rel,
                                direction.receiver_demand(rel), direction.donor_confidence(rel)), dim=1)
        gate = direction.gate(descriptor).sigmoid()
        assert gate.shape == rel.shape and ((gate >= 0) & (gate <= 1)).all()
        gate_receiver = direction.gate(descriptor).sigmoid()
        changed_descriptor = descriptor.clone()
        changed_descriptor[:, 0] += 2  # perturb the receiver component of the relation descriptor
        gate_changed = direction.gate(changed_descriptor).sigmoid()
        assert not torch.equal(gate_receiver, gate_changed)

    before_rgb_ir = tuple(x.detach().clone() for x in m_rgb_ir)
    before_ir_rgb = tuple(x.detach().clone() for x in m_ir_rgb)
    with torch.no_grad():
        module.ir_to_rgb[0].donor_value.bias.add_(0.5)
    after_ir_rgb, after_rgb_ir = module(rgb_c, rgb_a, ir_c, ir_a)
    assert not torch.equal(after_ir_rgb[0], before_ir_rgb[0])
    for old, new in zip(before_rgb_ir, after_rgb_ir):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_s2_traces_with_aligned_bands():
    """Legacy ONNX tracing must accept equal sizes from distinct C/A tensors."""
    module = SemanticCrossModalComplement(3, 5, relation_channels=4).eval()
    inputs = tuple(tuple(torch.rand(1, c, 4, 5) for _ in range(4)) for c in (3, 3, 5, 5))
    with torch.no_grad():
        traced = torch.jit.trace(module, inputs, check_trace=False)
        torch.testing.assert_close(traced(*inputs), module(*inputs))


def test_semantic_wmfb_s4_allows_amp_dtype_promotion():
    """S4 adds FP32 spatial bases to autocast corrections using PyTorch promotion."""
    from ultralytics.nn.modules.s_wmfb import SemanticWMFBScale

    module = SemanticWMFBScale(8, 4, mid_dilation=2, return_modal=True).eval()
    inputs = (torch.rand(2, 8, 20, 20), torch.rand(2, 8, 20, 20))
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        outputs = module(*inputs)
    assert all(output.shape == (2, 8, 20, 20) for output in outputs)
    assert all(torch.isfinite(output).all() for output in outputs)


def test_semantic_wmfb_onnx_preserves_bchw(tmp_path):
    """S4 base expansion and Haar reconstruction must both export as BCHW."""
    from ultralytics.nn.modules.s_wmfb import SemanticWMFBScale
    from ultralytics.utils.export.engine import torch2onnx

    onnx = pytest.importorskip("onnx")
    module = SemanticWMFBScale(8, 4, mid_dilation=2, return_modal=True).eval()
    inputs = (torch.rand(1, 8, 20, 20), torch.rand(1, 8, 20, 20))
    path = tmp_path / "swmfb.onnx"
    torch2onnx(module, inputs, path, input_names=["rgb", "ir"], output_names=["rgb_out", "ir_out", "fused"])
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    for output in graph.graph.output:
        assert tuple(dim.dim_value for dim in output.type.tensor_type.shape.dim) == (1, 8, 20, 20)


@pytest.mark.parametrize("rgb_channels,ir_channels", [(4, 4), (3, 5)])
def test_s2_shape_validation_and_gradient_flow(rgb_channels, ir_channels):
    """Check C/A input contracts, bad-grid rejection, and trainable bidirectional paths."""
    torch.manual_seed(42)
    module = SemanticCrossModalComplement(rgb_channels, ir_channels, relation_channels=6)
    rgb_c = tuple(torch.randn(2, rgb_channels, 3, 4, requires_grad=True) for _ in range(4))
    rgb_a = tuple(torch.randn(2, rgb_channels, 3, 4, requires_grad=True) for _ in range(4))
    ir_c = tuple(torch.randn(2, ir_channels, 3, 4, requires_grad=True) for _ in range(4))
    ir_a = tuple(torch.randn(2, ir_channels, 3, 4, requires_grad=True) for _ in range(4))
    out_a, out_b = module(rgb_c, rgb_a, ir_c, ir_a)
    probes_a = [torch.randn_like(x) for x in out_a]
    probes_b = [torch.randn_like(x) for x in out_b]
    sum((x * p).mean() for x, p in zip((*out_a, *out_b), (*probes_a, *probes_b))).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
               for x in (*rgb_c, *rgb_a, *ir_c, *ir_a))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert all(p.grad.abs().max() > 0 for p in module.parameters())

    bad_ir = (*ir_c[:3], torch.randn(2, ir_channels, 2, 4))
    with pytest.raises(ValueError, match="share batch and spatial"):
        module(rgb_c, rgb_a, bad_ir, ir_a)
    with pytest.raises(ValueError, match="must contain"):
        module(rgb_c[:3], rgb_a[:3], ir_c[:3], ir_a[:3])


@pytest.mark.parametrize(("width", "grid", "rate"), [(256, 8, 2), (512, 4, 3)])
def test_s3_context_flow(width, grid, rate):
    from ultralytics.nn.modules.rgbt import SemanticBandContext

    torch.manual_seed(19)
    d = width // 4
    module = SemanticBandContext(width, width, d, rate)
    inputs = [tuple(torch.randn(1, c, grid, grid, requires_grad=True) for _ in range(4)) for c in (width, width, d, d)]
    seen = {}

    def capture(name):
        def hook(layer, args, out):
            seen[name] = (args[0], out)
        return hook

    hooks = [getattr(module, name).register_forward_hook(capture(name)) for name in ('local', 'mid', 'mix', 'condition', 'read_ll')]
    output = module(*inputs)
    for hook in hooks:
        hook.remove()
    assert seen['local'][0] is seen['mid'][0]
    expected = seen['mix'][1] * (1 + 0.25 * seen['condition'][1].tanh())
    torch.testing.assert_close(seen['read_ll'][0][:, d:], expected)
    assert len(output) == 4 and all(t.shape == (1, d, grid, grid) and t.isfinite().all() for t in output)
    sum((t * torch.randn_like(t)).sum() for t in output).backward()
    for t in [*module.parameters(), *(t for bands in inputs for t in bands)]:
        assert t.grad is not None and t.grad.isfinite().all() and t.grad.abs().sum() > 0
    changed = list(inputs[0]); changed[2] = changed[2] + 1
    actual = module(changed, *inputs[1:])
    assert [not torch.equal(x, y) for x, y in zip(actual, output)] == [False, False, True, False]
    # Count valid taps independently at every grid point with a unit depthwise kernel.
    conv = module.mid[0]
    with torch.no_grad():
        conv.weight.fill_(1); conv.bias.zero_()
    counts = torch.tensor([sum(0 <= i + off < grid for off in (-rate, 0, rate)) for i in range(grid)])
    torch.testing.assert_close(conv(torch.ones(1, d, grid, grid))[0, 0], (counts[:, None] * counts).float())


@pytest.mark.parametrize('m,edge', [(False, True), (True, False), (False, False)])
def test_s3_ablation(m, edge):
    from ultralytics.nn.modules.rgbt import SemanticBandContext

    module = SemanticBandContext(3, 5, 4, 3, use_m_condition=m, use_edge_b=edge)
    args = [tuple(torch.randn(2, c, 1, 1) for _ in range(4)) for c in (3, 5, 4, 4)]
    out = module(*args)
    assert all(t.shape == (2, 4, 1, 1) and t.isfinite().all() for t in out)
    assert (module.edge is not None) == edge
    if not m:
        assert module.condition is module.direction is None
        for a, b in zip(out, module(*args[:2], None, None)):
            torch.testing.assert_close(a, b)
    sum(t.sum() for t in out).backward()
    assert all(branch[1].weight.grad.abs().sum() > 0 for branch in (module.local, module.mid))
