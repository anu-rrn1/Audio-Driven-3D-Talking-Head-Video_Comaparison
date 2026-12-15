"""Audio-to-motion network: speech features -> per-frame PCA coefficients of FLAME vertex
displacements (see tinypt.audio.vocaset for the motion representation).

    audio features [B, T, C] -> linear + 1D conv (local co-articulation context)
        -> + speaker style token + sinusoidal positions
        -> non-causal Transformer encoder -> PCA coefficients [B, T, K]

Multi-layer features [B, T, L, C] (tinypt.audio.features, "*_mix") are first reduced to
[B, T, C] by a learned softmax-weighted sum over the L layers.

One learned style token per training speaker plus a "neutral" token (the last index),
which is used for unseen speakers and for new audio. Audio2MotionEnsemble averages the
predictions of several trained models (e.g. the same configuration with different seeds).
"""

import math

import torch
import torch.nn as nn

from .features import extract_features, resample_features

MOTION_FPS = 30


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=4000):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class Audio2Motion(nn.Module):
    def __init__(
        self, in_dim, k=128, n_styles=8, d=256, layers=4, heads=4, dropout=0.1, n_feat_layers=1
    ):
        super().__init__()
        self.n_styles = n_styles
        if n_feat_layers > 1:  # starts as the plain average of the layers
            self.layer_logits = nn.Parameter(torch.zeros(n_feat_layers))
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout))
        self.conv = nn.Conv1d(d, d, 5, padding=2)
        self.style = nn.Embedding(n_styles + 1, d)
        self.pos = PositionalEncoding(d)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, k)
        nn.init.zeros_(self.out.weight)  # start at the mean pose
        nn.init.zeros_(self.out.bias)
        # PCA coefficients differ in scale by orders of magnitude: the network predicts
        # standardised values that are rescaled with these training statistics.
        self.register_buffer("c_mean", torch.zeros(k))
        self.register_buffer("c_std", torch.ones(k))

    @property
    def neutral_style(self):
        return self.n_styles

    @property
    def layer_weights(self):
        """Learned weight of each feature layer (None for single-layer features)."""
        if not hasattr(self, "layer_logits"):
            return None
        return self.layer_logits.detach().softmax(0).cpu().numpy()

    def forward(self, feat, style, pad_mask=None):
        if feat.dim() == 4:
            feat = torch.einsum("btlc,l->btc", feat, self.layer_logits.softmax(0))
        h = self.inp(feat)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pos(h + self.style(style)[:, None])
        return self.c_mean + self.c_std * self.out(self.enc(h, src_key_padding_mask=pad_mask))


class Audio2MotionEnsemble(nn.Module):
    """Mean of the PCA coefficients predicted by several Audio2Motion models. The coefficients
    map linearly to vertices, so this is also the mean of the predicted meshes."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    @property
    def neutral_style(self):
        return self.members[0].neutral_style

    @property
    def c_mean(self):
        """Training mean pose; identical for all members (same training data)."""
        return self.members[0].c_mean

    def forward(self, feat, style, pad_mask=None):
        return torch.stack([m(feat, style, pad_mask) for m in self.members]).mean(0)


def build_audio2motion(ckpt):
    """An untrained Audio2Motion with the architecture stored in a checkpoint."""
    args = ckpt["args"]
    return Audio2Motion(
        ckpt["in_dim"],
        ckpt["k"],
        len(ckpt["train_spk"]),
        args.get("d", 256),
        args.get("layers", 4),
        dropout=args.get("dropout", 0.1),
        n_feat_layers=ckpt.get("n_feat_layers", 1),
    )


def load_audio2motion(path, device="cpu"):
    """Load a checkpoint written by the training script: one model ("model") or an ensemble
    ("members"). Returns (model in eval mode, ckpt). Both expose neutral_style and c_mean."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    states = ckpt["members"] if "members" in ckpt else [ckpt["model"]]
    members = []
    for state in states:
        member = build_audio2motion(ckpt)
        member.load_state_dict(state)
        members.append(member)
    model = members[0] if "model" in ckpt else Audio2MotionEnsemble(members)
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_coefficients(model, feats):
    """PCA coefficients [T, K] for features already resampled to MOTION_FPS, neutral style."""
    x = torch.tensor(feats, dtype=torch.float32)[None]
    return model(x, torch.tensor([model.neutral_style]))[0].numpy()


def predict_from_audio(model, audio_list, n_frames_list, feature="wav2vec2"):
    """Predict coefficients for several 16 kHz waveforms (features are extracted in one pass)."""
    raw, rate = extract_features(audio_list, feature)
    return [
        predict_coefficients(model, resample_features(r, rate, n, MOTION_FPS))
        for r, n in zip(raw, n_frames_list)
    ]


def apply_gain(coeffs, c_mean, gain):
    """Articulation gain around the training mean pose: c' = c_mean + gain * (c - c_mean)."""
    return c_mean + gain * (coeffs - c_mean)
