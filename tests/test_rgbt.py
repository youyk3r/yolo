from pathlib import Path

import pytest
import torch

from ultralytics.nn.modules.rgbt import HaarWavelet, P2FrequencyResidual, ResidualConcatGatedAFF, ResCGAFFP2Backbone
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
