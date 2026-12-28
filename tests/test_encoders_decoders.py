"""Tests for per-modality encoders and decoders, including strict 1D tactile causality."""

from __future__ import annotations

import torch

from vtwm.config import DecoderConfig, EncoderConfig
from vtwm.models import (
    DepthDecoder,
    DepthEncoder,
    MultiModalDecoders,
    MultiModalEncoders,
    ProprioDecoder,
    ProprioEncoder,
    RGBDecoder,
    RGBEncoder,
    TactileDecoder,
    TactileEncoder,
)


def test_individual_encoder_decoder_shapes() -> None:
    b, t = 2, 4
    rgb_enc = RGBEncoder(d_model=512, init="scratch")
    rgb_in = torch.rand(b, t, 3, 224, 224)
    assert rgb_enc(rgb_in).shape == (b, t, 512)

    depth_enc = DepthEncoder(d_model=512)
    depth_in = torch.rand(b, t, 1, 224, 224)
    assert depth_enc(depth_in).shape == (b, t, 512)

    prop_enc = ProprioEncoder(proprio_dim=21, d_model=512)
    prop_in = torch.randn(b, t, 21)
    assert prop_enc(prop_in).shape == (b, t, 512)

    tac_enc = TactileEncoder(in_dim=15, d_model=512, kernel_size=5, channels=(32, 64, 128))
    tac_in = torch.randn(b, t, 32, 15)
    assert tac_enc(tac_in).shape == (b, t, 512)

    tok = torch.randn(b, t, 512)
    assert RGBDecoder(512, 112)(tok).shape == (b, t, 3, 112, 112)
    assert DepthDecoder(512, 112)(tok).shape == (b, t, 1, 112, 112)
    assert ProprioDecoder(512, 21)(tok).shape == (b, t, 21)
    tac_sig, tac_cls = TactileDecoder(512, 30, 2)(tok)
    assert tac_sig.shape == (b, t, 30)
    assert tac_cls.shape == (b, t, 2)


def test_tactile_cnn_is_strictly_causal() -> None:
    torch.manual_seed(0)
    enc = TactileEncoder(in_dim=15, d_model=512, kernel_size=5, channels=(32, 64, 128)).eval()
    x1 = torch.randn(2, 15, 32)
    x2 = x1.clone()
    # Perturb only future samples (index >= 16)
    x2[:, :, 16:] += 5.0
    with torch.no_grad():
        y1 = enc.forward_sequence(x1)
        y2 = enc.forward_sequence(x2)
    assert torch.allclose(y1[:, :, :16], y2[:, :, :16], atol=1e-6)
    assert not torch.allclose(y1[:, :, 16:], y2[:, :, 16:])


def test_multimodal_encoders_zero_tactile_and_gradients() -> None:
    cfg = EncoderConfig(d_model=512, rgb_init="scratch", share_rgb_encoders=True)
    encoders = MultiModalEncoders(cfg)
    decoders = MultiModalDecoders(DecoderConfig(d_model=512))

    b, t = 2, 3
    tokens = encoders(
        rgb_third=torch.rand(b, t, 3, 224, 224),
        rgb_wrist=torch.rand(b, t, 3, 224, 224),
        depth=torch.rand(b, t, 1, 224, 224),
        proprio=torch.randn(b, t, 21),
        tactile_left=torch.randn(b, t, 32, 15),
        tactile_right=torch.randn(b, t, 32, 15),
        zero_tactile=True,
    )
    assert tokens.shape == (b, t, 6, 512)
    assert torch.count_nonzero(tokens[:, :, 4:6, :]) == 0

    out = decoders(tokens)
    loss = out["rgb_third"].mean() + out["depth"].mean() + out["proprio"].mean() + out["tactile"].mean()
    loss.backward()
    assert encoders.proprio.net[0].weight.grad is not None
