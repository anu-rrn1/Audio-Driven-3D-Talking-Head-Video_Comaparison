"""Unit checks for the Audio2Motion layer mix, the seed ensemble and their checkpoints.
Needs no external data and downloads no model.

    python tests/test_audio2motion.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from tinypt.audio.audio2motion import (
    Audio2Motion,
    Audio2MotionEnsemble,
    load_audio2motion,
    predict_coefficients,
)
from tinypt.audio import features
from tinypt.audio.features import resample_features

torch.manual_seed(0)
rng = np.random.default_rng(0)


def check(name, cond, info=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {'' if cond else info}")
    if not cond:
        check.failed += 1


check.failed = 0

# Resampling keeps the dtype and works on multi-layer features.
f = rng.standard_normal((50, 13, 8)).astype(np.float16)
r = resample_features(f, 50.0, 30, 30)
check("resampled multi-layer features: shape, dtype", r.shape == (30, 13, 8), str(r.dtype))
check("resampled multi-layer features stay float16", r.dtype == np.float16)
check(
    "resampling on the source grid returns the source frames",
    np.allclose(resample_features(f, 50.0, 50, 50).astype(np.float32), f.astype(np.float32)),
)
f1 = rng.standard_normal((50, 8)).astype(np.float32)
check("single-layer features stay float32", resample_features(f1, 50.0, 30, 30).dtype == np.float32)

# Multi-layer extraction, with a tiny random wav2vec 2.0 in place of the download.
try:
    import transformers
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    tiny_cfg = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8,) * 7,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
    )
    tiny = Wav2Vec2Model(tiny_cfg).eval()
    real_from_pretrained = transformers.AutoModel.from_pretrained
    transformers.AutoModel.from_pretrained = lambda name: tiny
    try:
        audio = [rng.standard_normal(16000).astype(np.float32)]  # 1 s
        (h,), rate = features.extract_features(audio, "wav2vec2_mix")
        (last,), _ = features.extract_features(audio, "wav2vec2")
    finally:
        transformers.AutoModel.from_pretrained = real_from_pretrained
    check(
        "all-layer features are [T, layers, C] float16",
        h.shape == (last.shape[0], 3, 16) and h.dtype == np.float16 and rate == 50.0,
        f"{h.shape} {h.dtype} vs last layer {last.shape}",
    )
    norm = h.astype(np.float32)
    check(
        "each layer is normalised per frame",
        np.allclose(norm.mean(-1), 0, atol=1e-2) and np.allclose(norm.std(-1), 1, atol=1e-2),
    )
except ImportError:
    print("[skip] transformers not installed: multi-layer extraction not checked")

# Layer mix: starts as the plain average, and identical layers give the single-layer model.
kw = dict(k=6, n_styles=2, d=16, layers=1, dropout=0.0)  # checkpoints keep the default heads
mix = Audio2Motion(8, n_feat_layers=13, **kw).eval()
torch.nn.init.normal_(mix.out.weight, std=0.1)  # zero at init: the output would ignore x
w = mix.layer_weights
check("initial layer weights are uniform", np.allclose(w, 1 / 13) and np.isclose(w.sum(), 1))
single = Audio2Motion(8, **kw).eval()
state = {k: v for k, v in mix.state_dict().items() if k != "layer_logits"}
single.load_state_dict(state)
with torch.no_grad():
    mix.layer_logits.copy_(torch.randn(13))
x = torch.randn(2, 20, 8)
style = torch.tensor([2, 2])
with torch.no_grad():
    copies = x[:, :, None].expand(-1, -1, 13, -1)
    same = torch.allclose(mix(copies, style), single(x, style), atol=1e-5)
check("mixing 13 copies of one layer = the single-layer model", same)
check("single-layer model has no layer weights", single.layer_weights is None)
mix.train()
mix.zero_grad()
mix(torch.randn(2, 20, 13, 8), style).square().mean().backward()
grad = mix.layer_logits.grad
check("gradients reach the layer weights", grad is not None and grad.abs().sum() > 0)
mix.eval()

# The ensemble averages its members.
members = [Audio2Motion(8, n_feat_layers=13, **kw).eval() for _ in range(3)]
for m in members:
    torch.nn.init.normal_(m.out.weight, std=0.1)
ens = Audio2MotionEnsemble(members).eval()
x4 = torch.randn(2, 20, 13, 8)
with torch.no_grad():
    mean = torch.stack([m(x4, style) for m in members]).mean(0)
    check("ensemble = mean of member predictions", torch.allclose(ens(x4, style), mean, atol=1e-6))
check("ensemble neutral style and mean pose", ens.neutral_style == 2 and ens.c_mean.shape == (6,))

# Checkpoints: single, ensemble, and an old one without n_feat_layers.
extra = dict(in_dim=8, k=6, train_spk=["a", "b"], fps=30)
args = dict(d=16, layers=1, dropout=0.0, feature="wav2vec2_mix")
with tempfile.TemporaryDirectory() as tmp:
    p_single = Path(tmp) / "single.pt"
    torch.save(dict(model=members[0].state_dict(), n_feat_layers=13, args=args, **extra), p_single)
    p_ens = Path(tmp) / "ensemble.pt"
    torch.save(
        dict(members=[m.state_dict() for m in members], n_feat_layers=13, args=args, **extra), p_ens
    )
    p_old = Path(tmp) / "old.pt"
    torch.save(dict(model=single.state_dict(), args=dict(args, feature="wav2vec2"), **extra), p_old)
    loaded = []
    for p in (p_single, p_ens, p_old):
        try:
            loaded.append(load_audio2motion(p)[0])
        except Exception as e:  # noqa: BLE001
            loaded.append(e)
check("single-model checkpoint loads", isinstance(loaded[0], Audio2Motion), repr(loaded[0]))
check("ensemble checkpoint loads", isinstance(loaded[1], Audio2MotionEnsemble), repr(loaded[1]))
check("old single-layer checkpoint loads", isinstance(loaded[2], Audio2Motion), repr(loaded[2]))
if isinstance(loaded[1], Audio2MotionEnsemble):
    feats = rng.standard_normal((20, 13, 8)).astype(np.float16)
    c = predict_coefficients(loaded[1], feats)
    with torch.no_grad():
        ref = ens(torch.tensor(feats, dtype=torch.float32)[None], torch.tensor([2]))[0].numpy()
    ok = c.shape == (20, 6) and np.allclose(c, ref, atol=1e-5)
    check("float16 features through a loaded ensemble", ok, f"max diff {np.abs(c - ref).max()}")

print("all checks passed" if not check.failed else f"{check.failed} check(s) failed")
sys.exit(1 if check.failed else 0)
