"""Audio feature extraction: MFCC (librosa) or a frozen self-supervised speech model
(transformers).

Features:
    mfcc          40 MFCCs + deltas, [T, 80] at 100 Hz
    wav2vec2      last layer of wav2vec 2.0 fine-tuned for speech recognition, [T, 768] at 50 Hz
    *_mix         all 13 hidden states (CNN output + 12 Transformer layers) of a base model,
                  [T, 13, 768] at 50 Hz, each layer normalised per frame (layer norm without
                  weights) and stored as float16; the training step learns a weighted mix
                  of the layers (as in the SUPERB benchmark, Yang et al. 2021)
        wav2vec2_mix  the same model as wav2vec2
        hubert_mix    HuBERT base (Hsu et al. 2021)
        wavlm_mix     WavLM base+ (Chen et al. 2022)
"""

import numpy as np

SAMPLE_RATE = 16000
WAV2VEC2_MODEL = "facebook/wav2vec2-base-960h"
SSL_RATE = 50.0  # output frames per second of the self-supervised models
WAV2VEC2_RATE = SSL_RATE
MFCC_RATE = 100.0

# name -> (Hugging Face model, keep all layers, normalise the waveform to zero mean and
# unit variance: do_normalize of the model's Hugging Face preprocessor config)
SSL_FEATURES = {
    "wav2vec2": (WAV2VEC2_MODEL, False, True),
    "wav2vec2_mix": (WAV2VEC2_MODEL, True, True),
    "hubert_mix": ("facebook/hubert-base-ls960", True, True),
    "wavlm_mix": ("microsoft/wavlm-base-plus", True, False),
}
FEATURES = ["mfcc", *SSL_FEATURES]


def ssl_features(audio_list, kind, device="cpu"):
    """Hidden states of a frozen self-supervised speech model for a list of 16 kHz waveforms:
    [T, 768] (last layer) or [T, n_layers, 768] (all layers, float16) at 50 Hz."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    name, all_layers, normalize = SSL_FEATURES[kind]
    model = AutoModel.from_pretrained(name).to(device).eval()
    out = []
    with torch.no_grad():
        for x in audio_list:
            x = np.asarray(x, np.float32)
            if normalize:  # as Wav2Vec2FeatureExtractor(do_normalize=True)
                x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
            values = torch.from_numpy(x)[None].to(device)
            if all_layers:
                hidden = model(values, output_hidden_states=True).hidden_states
                h = torch.stack(hidden, 2)[0].float()  # [T, n_layers, 768]
                h = F.layer_norm(h, h.shape[-1:])
                out.append(h.half().cpu().numpy())
            else:
                out.append(model(values).last_hidden_state[0].float().cpu().numpy())
    return out, SSL_RATE


def wav2vec2_features(audio_list, device="cpu"):
    """Frozen wav2vec 2.0 last hidden state ([T, 768] at 50 Hz)."""
    return ssl_features(audio_list, "wav2vec2", device)


def mfcc_features(audio_list):
    """40 MFCCs + deltas ([T, 80] at 100 Hz) for a list of 16 kHz waveforms."""
    import librosa

    out = []
    for x in audio_list:
        mfcc = librosa.feature.mfcc(y=x, sr=SAMPLE_RATE, n_mfcc=40, hop_length=160, n_fft=400)
        delta = librosa.feature.delta(mfcc)
        out.append(np.concatenate([mfcc, delta]).T.astype(np.float32))
    return out, MFCC_RATE


def extract_features(audio_list, kind, device="cpu"):
    if kind == "mfcc":
        return mfcc_features(audio_list)
    if kind not in SSL_FEATURES:
        raise ValueError(f"unknown audio feature {kind!r}; choose from {FEATURES}")
    return ssl_features(audio_list, kind, device)


def resample_features(feat, rate, n_frames, fps):
    """Linearly interpolate a [T, ...] feature sequence sampled at `rate` onto n_frames at
    fps. The dtype is kept."""
    t_src = np.arange(len(feat)) / rate
    t_dst = np.arange(n_frames) / fps
    idx = np.clip(np.searchsorted(t_src, t_dst) - 1, 0, len(feat) - 2)
    w = np.clip((t_dst - t_src[idx]) * rate, 0, 1).reshape(-1, *([1] * (feat.ndim - 1)))
    return ((1 - w) * feat[idx] + w * feat[idx + 1]).astype(feat.dtype)
