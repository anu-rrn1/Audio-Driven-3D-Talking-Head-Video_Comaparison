"""Step 4b: train the audio-to-motion network on VOCASET (GPU recommended).

    16 kHz audio -> frozen speech model (50 Hz, 768-d) -> resampled to 30 fps
        -> Audio2Motion Transformer (tinypt/audio/audio2motion.py) -> 128 PCA coefficients
        -> displacements = mean + coeffs @ basis, added to any FLAME identity

Audio features (--feature, see tinypt/audio/features.py): all layers of WavLM (default),
HuBERT or wav2vec 2.0 mixed with learned weights (wavlm_mix, hubert_mix, wav2vec2_mix), the
last layer of wav2vec 2.0 (wav2vec2), or MFCCs.

Loss (in mm^2): full-face vertex MSE (equal to the coefficient MSE, the basis is
orthonormal) + lip-vertex MSE + velocity MSE, optionally + a motion-spread loss (--w_amp)
matching the per-sequence temporal std of every PCA mode. Optional augmentations, off by
default: speed perturbation (--speeds, with the motion time-stretched to match) and
SpecAugment-style time masking (--time_mask). Style: one token per
training speaker and a neutral token, used with probability 0.15 during training and
always for unseen speakers.

Seeds: with --seeds N, N models are trained with seeds seed, seed+1, ... and their
predictions are averaged (an ensemble). Averaging lowers the error that is random from run
to run, but also shrinks the motion range a little: re-fit the articulation gain (step 4c)
for an ensemble checkpoint.

The defaults reproduce the model used by steps 04c and 07
(outputs/flame_pipeline/04b_audio2motion_v3_wavlm_mix_ensemble). WavLM was chosen on the
validation speakers from the feature sweep in outputs/flame_pipeline/04b_feature_seed_sweep
(notebooks/04b_train_kaggle_v3_feature_seed_sweep.ipynb).

Evaluation on the unseen speakers at 30 fps, neutral style, against the PCA-128
reconstruction of the scans (which itself adds 0.81 mm, step 4a):
    - LVE: max L2 error over the lip vertices per frame, averaged; also for zero-motion and
      mean-pose baselines
    - correlation of PCA mode 1 (jaw opening) and its amplitude ratio (pred / recorded)
    - lip gap (middle upper to lower inner-lip vertex, on each speaker's own template):
      correlation, std ratio, and mean temporal misalignment of opening and closing
      events (MTM, tinypt/lipsync.py)
The validation LVE selects the best epoch of each run; the test speakers are used only for
the final report.

Usage:
    python scripts/flame_pipeline/04b_train_audio2motion.py              # full training
    python scripts/flame_pipeline/04b_train_audio2motion.py --feature hubert_mix --seeds 5
    python scripts/flame_pipeline/04b_train_audio2motion.py --feature mfcc --epochs 3 --quick
"""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from tinypt import visualization as viz
from tinypt.audio.audio2motion import MOTION_FPS, Audio2Motion, Audio2MotionEnsemble
from tinypt.audio.features import FEATURES, extract_features, resample_features
from tinypt.audio.vocaset import iter_sequences
from tinypt.config import DATA_DIR, FLAME_OUTPUTS
from tinypt.lipsync import mean_temporal_misalignment, temporal_misalignment

N_VERTICES = 5023
PCA_FLOOR_LVE_MM = 0.81  # representation error of PCA-128 on the test speakers (step 4a)
QUICK_SEQUENCES = {"train": 24, "val": 6, "test": 6}
# Middle upper and lower inner-lip vertices of the FLAME topology, as found by step 02
# (tinypt/geometry/mouth.py: split_upper_lower) and used for the lip gap in steps 04c and 07.
LIP_UP_MID, LIP_LO_MID = 3514, 3497


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=str(DATA_DIR / "vocaset_motion" / "vocaset_motion.npz"))
    parser.add_argument(
        "--out", default=str(FLAME_OUTPUTS / "04b_audio2motion_v3_wavlm_mix_ensemble")
    )
    parser.add_argument(
        "--cache_dir", default=None, help="where audio features are cached (default: --out)"
    )
    parser.add_argument("--feature", default="wavlm_mix", choices=FEATURES)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--mix_lr_scale", type=float, default=30.0, help="learning-rate factor of the layer mix"
    )
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--w_amp", type=float, default=0.0, help="motion-spread loss weight")
    parser.add_argument(
        "--speeds",
        default="1.0",
        help="speed-perturbation factors starting with 1.0, e.g. 1.0,0.9,1.1",
    )
    parser.add_argument(
        "--time_mask", type=int, default=0, help="masked feature spans per training sequence"
    )
    parser.add_argument("--neutral_p", type=float, default=0.15)
    parser.add_argument("--quick", action="store_true", help="few sequences, for a smoke test")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first model")
    parser.add_argument(
        "--seeds", type=int, default=5, help="models to train and average (seed, seed+1, ...)"
    )
    return parser.parse_args()


# Data


def change_speed(x, coeffs, speed):
    """Play the audio `speed` times faster (tempo and pitch, like Kaldi's speed perturbation)
    and time-stretch the motion to match."""
    if speed == 1.0:
        return x, coeffs
    xs = np.interp(np.arange(0, len(x) - 1, speed), np.arange(len(x)), x).astype(np.float32)
    n = max(2, int(round(len(coeffs) / speed)))
    t_new = np.linspace(0, len(coeffs) - 1, n)
    cs = np.stack(
        [np.interp(t_new, np.arange(len(coeffs)), coeffs[:, k]) for k in range(coeffs.shape[1])], 1
    )
    return xs, cs.astype(np.float32)


def take_quick_subset(items):
    """The first few sequences of each split, in dataset order."""
    count = {k: 0 for k in QUICK_SEQUENCES}
    kept = []
    for it in items:
        count[it["split"]] += 1
        if count[it["split"]] <= QUICK_SEQUENCES[it["split"]]:
            kept.append(it)
    return kept


def load_dataset(path, feature, device, cache_dir, quick=False, speeds=(1.0,)):
    """Sequences with audio features at 30 fps. Each item keeps a list of variants
    (features, coeffs), one per speed; extra speeds are added only for training sequences.
    Features are cached in `cache_dir`."""
    data = np.load(path)
    subjects, split = list(data["subjects"]), list(data["split"])
    train_speakers = [str(s) for s, p in zip(subjects, split) if p == "train"]
    items = list(iter_sequences(data))
    if quick:
        items = take_quick_subset(items)
    for it in items:
        it["var"] = []
    for speed in speeds:
        group = [it for it in items if speed == 1.0 or it["split"] == "train"]
        pairs = [change_speed(it["audio"], it["coeffs"], speed) for it in group]
        cache = Path(cache_dir) / f"features_{feature}_x{speed:g}{'_quick' if quick else ''}.npz"
        if cache.exists():
            cached = np.load(cache)
            feats = [cached[f"f{i}"] for i in range(len(group))]
            print(f"audio features (speed {speed:g}) loaded from {cache}")
        else:
            t = time.time()
            raw, rate = extract_features([p[0] for p in pairs], feature, device)
            feats = [resample_features(f, rate, len(p[1]), MOTION_FPS) for f, p in zip(raw, pairs)]
            np.savez(cache, **{f"f{i}": f for i, f in enumerate(feats)})
            print(
                f"audio features ({feature}, speed {speed:g}) computed in "
                f"{time.time() - t:.0f}s -> {cache}"
            )
        for it, f, p in zip(group, feats, pairs):
            it["var"].append((f, p[1]))
    for it in items:
        it["feat"], it["coeffs"] = it["var"][0]  # speed 1.0, used for evaluation
        del it["audio"]
    templates = data["templates"].reshape(len(subjects), N_VERTICES, 3)
    basis = dict(
        basis=torch.from_numpy(data["basis"]),
        mean=torch.from_numpy(data["mean"]),
        lips=data["lips"],
        explained=float(data["explained_variance"][: data["basis"].shape[0]].sum()),
        # Rest-pose vector from the lower to the upper middle lip vertex, per speaker.
        rest_gap={
            str(s): templates[i, LIP_UP_MID] - templates[i, LIP_LO_MID]
            for i, s in enumerate(subjects)
        },
    )
    return items, train_speakers, basis


def features_to_device(items, device):
    """Keep all features on the GPU when they fit in half of its memory: the multi-layer
    features are about 20 KB per frame, and copying them for every batch is slow."""
    if device.type != "cuda":
        return
    size = sum(f.nbytes for it in items for f, _ in it["var"])
    if size > 0.5 * torch.cuda.get_device_properties(device).total_memory:
        print(f"features ({size / 1e9:.1f} GB) stay in CPU memory")
        return
    for it in items:
        it["var"] = [(torch.from_numpy(f).to(device), c) for f, c in it["var"]]
        it["feat"] = it["var"][0][0]
    print(f"features ({size / 1e9:.2f} GB) moved to {device}")


def batches(items, batch_size, shuffle, rng):
    order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for b in range(0, len(order), batch_size):
        yield [items[j] for j in order[b : b + batch_size]]


def collate(group, train_speakers, device, neutral_p=0.0, rng=None):
    """Pad a group of sequences. Returns features, targets, padding mask and style ids."""
    T = max(len(it["coeffs"]) for it in group)
    B, K = len(group), group[0]["coeffs"].shape[1]
    feat = torch.zeros(B, T, *group[0]["feat"].shape[1:], device=device)
    target = torch.zeros(B, T, K)
    pad = torch.ones(B, T, dtype=torch.bool)
    style = torch.full((B,), len(train_speakers), dtype=torch.long)  # neutral by default
    for i, it in enumerate(group):
        n = len(it["coeffs"])
        feat[i, :n] = torch.as_tensor(it["feat"], device=device)
        target[i, :n] = torch.from_numpy(it["coeffs"])
        pad[i, :n] = False
        # Training speakers get their own style token, except with probability neutral_p.
        if it["spk"] in train_speakers and not (rng is not None and rng.random() < neutral_p):
            style[i] = train_speakers.index(it["spk"])
    return feat, target.to(device), pad.to(device), style.to(device)


def time_mask(feat, pad, rng, spans=2, max_frac=0.1):
    """SpecAugment-style masking: zero `spans` random time spans (each at most `max_frac`
    of the sequence) per sample."""
    for i in range(feat.shape[0]):
        n = int((~pad[i]).sum())
        for _ in range(spans):
            w = int(rng.integers(0, max(1, int(n * max_frac)) + 1))
            s = int(rng.integers(0, max(1, n - w)))
            feat[i, s : s + w] = 0
    return feat


# Losses and metrics


def vertex_columns(vertices):
    """Columns of the flattened [5023 * 3] displacement vector for the given vertices."""
    vertices = np.asarray(vertices)
    return torch.as_tensor(np.stack([3 * vertices, 3 * vertices + 1, 3 * vertices + 2], 1))


class LipGeometry:
    """Maps PCA coefficients to lip-vertex displacements and to the lip gap."""

    def __init__(self, basis, device):
        B, mean = basis["basis"].to(device), basis["mean"].to(device)
        idx = vertex_columns(basis["lips"]).reshape(-1).to(device)
        self.basis_lips, self.mean_lips = B[:, idx], mean[idx]
        self.n_lips = len(basis["lips"])
        up = vertex_columns([LIP_UP_MID])[0].to(device)
        lo = vertex_columns([LIP_LO_MID])[0].to(device)
        self.basis_gap, self.mean_gap = B[:, up] - B[:, lo], mean[up] - mean[lo]
        self.rest_gap = {s: torch.as_tensor(v, device=device) for s, v in basis["rest_gap"].items()}

    def lips(self, c):
        return (c @ self.basis_lips + self.mean_lips).reshape(*c.shape[:-1], self.n_lips, 3)

    def gap_mm(self, c, spk):
        """Lip gap [T] in mm: distance between the middle upper and lower inner-lip vertices
        on the speaker's own template."""
        v = self.rest_gap[spk] + c @ self.basis_gap + self.mean_gap
        return (v.norm(dim=-1) * 1000).cpu().numpy()


def sequence_std(x, valid):
    """Temporal std of each coefficient over the valid frames: [B, T, K] -> [B, K]."""
    n = valid.sum(1).clamp_min(1)
    m = (x * valid).sum(1) / n
    return (((x - m[:, None]) ** 2 * valid).sum(1) / n + 1e-12).sqrt()


def loss_fn(pred, target, pad, geo, w_lip=1.0, w_vel=0.5, w_amp=0.0):
    """All terms are mean squared per-vertex errors in mm^2. The basis rows are orthonormal,
    so ||c_pred - c_gt||^2 is the summed squared vertex error.

    The motion-spread term matches each sequence's temporal std per PCA mode: plain MSE
    rewards hedging towards the mean pose, which shows up as under-articulated lips.
    """
    valid = (~pad).float()[..., None]
    n = valid.sum()
    l_face = ((((pred - target) * 1000) ** 2) * valid).sum() / n / N_VERTICES
    lip_err = ((geo.lips(pred) - geo.lips(target)) * 1000) ** 2
    l_lip = (lip_err.sum(-1).mean(-1, keepdim=True) * valid).sum() / n
    pair_valid = valid[:, 1:] * valid[:, :-1]
    vel_err = (pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])
    l_vel = (((vel_err * 1000) ** 2) * pair_valid).sum() / (pair_valid.sum() + 1e-8) / N_VERTICES
    std_err = (sequence_std(pred, valid) - sequence_std(target, valid)) * 1000
    l_amp = (std_err**2).sum(-1).mean() / N_VERTICES
    total = l_face + w_lip * l_lip + w_vel * l_vel + w_amp * l_amp
    return total, dict(face=l_face.item(), lip=l_lip.item(), vel=l_vel.item(), amp=l_amp.item())


def max_lip_error_mm(geo, c, lips_target):
    return ((geo.lips(c) - lips_target).norm(dim=-1).max(-1).values * 1000).cpu().numpy()


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else None


@torch.no_grad()
def evaluate(model, items, train_speakers, geo, device, train_mean_c, timing=False):
    """LVE of the model (neutral style) and of the zero-motion / mean-pose baselines; the
    correlation and amplitude ratio of the jaw mode (PCA mode 1) and of the lip gap; with
    timing, also the mean temporal misalignment (MTM) of the lip gap."""
    model.eval()
    lve, lve_zero, lve_mean, per_sequence, clips = [], [], [], [], []
    jaw_r, jaw_amp, gap_r, gap_amp = [], [], [], []
    for it in items:
        feat, target, pad, style = collate([it], train_speakers, device)
        style[:] = len(train_speakers)
        pred = model(feat, style, pad)[0]
        lips_target = geo.lips(target[0])
        e = max_lip_error_mm(geo, pred, lips_target)
        lve.append(e)
        lve_zero.append((lips_target.norm(dim=-1).max(-1).values * 1000).cpu().numpy())
        lve_mean.append(max_lip_error_mm(geo, train_mean_c.expand_as(target[0]), lips_target))
        p0, t0 = pred[:, 0].cpu().numpy(), target[0, :, 0].cpu().numpy()
        if correlation(p0, t0) is not None:
            jaw_r.append(correlation(p0, t0))
            jaw_amp.append(p0.std() / t0.std())
        gap_p, gap_t = geo.gap_mm(pred, it["spk"]), geo.gap_mm(target[0], it["spk"])
        if correlation(gap_p, gap_t) is not None:
            gap_r.append(correlation(gap_p, gap_t))
            gap_amp.append(gap_p.std() / gap_t.std())
        if timing:
            clips.append(temporal_misalignment(gap_p, gap_t, MOTION_FPS))
        per_sequence.append(
            dict(spk=it["spk"], sent=it["sent"], lve=float(e.mean()), pred_jaw=p0, gt_jaw=t0)
        )
    metrics = dict(
        lve_mm=float(np.concatenate(lve).mean()),
        lve_zero_mm=float(np.concatenate(lve_zero).mean()),
        lve_meanpose_mm=float(np.concatenate(lve_mean).mean()),
        jaw_mode_corr=float(np.mean(jaw_r)) if jaw_r else 0.0,
        jaw_amplitude_ratio=float(np.mean(jaw_amp)) if jaw_amp else 0.0,
        lipgap_corr=float(np.mean(gap_r)) if gap_r else 0.0,
        lipgap_std_ratio=float(np.mean(gap_amp)) if gap_amp else 0.0,
        frames=int(sum(len(x) for x in lve)),
    )
    if timing:
        metrics["mtm"] = mean_temporal_misalignment(clips)
    return metrics, per_sequence


# Training


def build_model(in_shape, k, train_speakers, args, all_train, device):
    """Audio2Motion for features of shape [C] or [L, C], with the coefficient statistics
    of the training set."""
    model = Audio2Motion(
        in_shape[-1],
        k,
        len(train_speakers),
        args.d,
        args.layers,
        dropout=args.dropout,
        n_feat_layers=in_shape[0] if len(in_shape) == 2 else 1,
    ).to(device)
    model.c_mean.copy_(torch.from_numpy(all_train.mean(0)))
    model.c_std.copy_(torch.from_numpy(all_train.std(0) + 1e-6))
    return model


def train(model, train_items, val_items, train_speakers, geo, args, device, rng, train_mean_c):
    """Train with AdamW + one-cycle LR. Returns the history, the epoch with the lowest
    validation LVE, the training time and the model weights at that epoch."""
    # The layer-mix logits get a larger learning rate (Adam moves each weight by about lr
    # per step, and the best epoch comes after a few hundred steps) and no weight decay,
    # which would pull the mix back to uniform.
    mix = [p for n, p in model.named_parameters() if n == "layer_logits"]
    rest = [p for n, p in model.named_parameters() if n != "layer_logits"]
    groups, max_lr = [dict(params=rest)], [args.lr]
    if mix:
        groups.append(dict(params=mix, weight_decay=0.0))
        max_lr.append(args.lr * args.mix_lr_scale)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(train_items) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=steps, pct_start=0.1)
    history, best, best_state, t0 = [], (1e9, -1), None, time.time()
    for epoch in range(args.epochs):
        model.train()
        parts_log = []
        for group in batches(train_items, args.bs, True, rng):
            # Pick one speed variant per sequence.
            group = [
                dict(it, feat=v[0], coeffs=v[1])
                for it in group
                for v in [it["var"][rng.integers(len(it["var"]))]]
            ]
            feat, target, pad, style = collate(group, train_speakers, device, args.neutral_p, rng)
            if args.time_mask:
                feat = time_mask(feat, pad, rng, args.time_mask)
            feat = feat + 0.01 * torch.randn_like(feat) * feat.std()  # light feature noise
            loss, parts = loss_fn(model(feat, style, pad), target, pad, geo, w_amp=args.w_amp)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            parts_log.append(parts)

        val, _ = evaluate(model, val_items, train_speakers, geo, device, train_mean_c)
        row = dict(
            epoch=epoch + 1,
            **{f"train_{k}": float(np.mean([p[k] for p in parts_log])) for k in parts_log[0]},
            val_lve_mm=val["lve_mm"],
        )
        history.append(row)
        if val["lve_mm"] < best[0]:
            best = (val["lve_mm"], epoch + 1)
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % max(1, args.epochs // 15) == 0 or epoch + 1 == args.epochs:
            print(
                f"ep {epoch + 1:4d}  train lip {row['train_lip']:.3f}  "
                f"val LVE {val['lve_mm']:.3f} mm  jaw amp {val['jaw_amplitude_ratio']:.2f}  "
                f"(best {best[0]:.3f} @ {best[1]})  {time.time() - t0:.0f}s",
                flush=True,
            )
    return history, best[1], time.time() - t0, best_state


# Reporting

SUMMARY_KEYS = ["lve_mm", "jaw_mode_corr", "lipgap_corr", "lipgap_std_ratio", "mtm_ms"]


def flat(metrics):
    """The summary metrics of one evaluation, with MTM taken out of its sub-dict."""
    out = {k: metrics[k] for k in SUMMARY_KEYS if k in metrics}
    out["mtm_ms"] = metrics.get("mtm", {}).get("mtm_ms")
    return out


def seed_summary(runs):
    """Mean and std over the single models, per split and metric."""
    summary = {}
    for split in ("val", "test"):
        rows = [flat(r[split]) for r in runs]
        summary[split] = {
            k: dict(
                mean=float(np.mean([r[k] for r in rows if r[k] is not None])),
                std=float(np.std([r[k] for r in rows if r[k] is not None])),
            )
            for k in SUMMARY_KEYS
            if any(r[k] is not None for r in rows)
        }
    return summary


def print_table(runs, final, n_models):
    def fmt(m):
        f = flat(m)
        mtm = f"{f['mtm_ms']:7.1f}" if f["mtm_ms"] is not None else "      -"
        return (
            f"{f['lve_mm']:8.3f} {f['jaw_mode_corr']:7.3f} {f['lipgap_corr']:9.3f} "
            f"{f['lipgap_std_ratio']:9.2f} {mtm}"
        )

    head = "    LVE mm   jaw r  lipgap r  gap std   MTM ms"
    print(f"\n{'model':<14}|{'test':<46}|{'val'}\n{'':<14}|{head:<46}|{head}")
    for r in runs:
        print(f"{'seed ' + str(r['seed']):<14}|{fmt(r['test']):<46}|{fmt(r['val'])}")
    if n_models > 1:
        name = f"ensemble ({n_models})"
        print(f"{name:<14}|{fmt(final['test']):<46}|{fmt(final['val'])}")


def plot_results(out, histories, seeds, val, test, per_sequence, runs):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for seed, history in zip(seeds, histories):
        epochs = [h["epoch"] for h in history]
        ax[0].plot(epochs, [h["train_lip"] for h in history], label=f"seed {seed}")
        ax[1].plot(epochs, [h["val_lve_mm"] for h in history], label=f"seed {seed}")
    ax[0].set_yscale("log")
    ax[0].set_title("train lip MSE (mm$^2$)")
    ax[0].set_xlabel("epoch")
    ax[0].legend(fontsize=7)
    ax[1].axhline(val["lve_zero_mm"], ls=":", c="gray", label="zero motion")
    ax[1].axhline(val["lve_meanpose_mm"], ls="--", c="gray", label="mean pose")
    ax[1].set_title("val LVE (mm)")
    ax[1].set_xlabel("epoch")
    ax[1].legend(fontsize=7)
    median = sorted(per_sequence, key=lambda r: r["lve"])[len(per_sequence) // 2]
    t = np.arange(len(median["gt_jaw"])) / MOTION_FPS
    ax[2].plot(t, median["gt_jaw"], label="ground truth")
    ax[2].plot(t, median["pred_jaw"], label="predicted from audio")
    ax[2].set_title(
        f"jaw mode, median test sequence ({median['spk'][-12:]} "
        f"s{median['sent']:02d}, LVE {median['lve']:.2f} mm)"
    )
    ax[2].set_xlabel("time (s)")
    ax[2].legend()
    viz.save_figure(fig, out / "01_training_and_jaw.png", dpi=110)

    names = ["zero motion", "mean pose"]
    values = [test["lve_zero_mm"], test["lve_meanpose_mm"]]
    errors = [0, 0]
    if len(runs) > 1:
        single = [r["test"]["lve_mm"] for r in runs]
        names += ["single model\n(mean of seeds)", f"ensemble of {len(runs)}"]
        values += [float(np.mean(single)), test["lve_mm"]]
        errors += [float(np.std(single)), 0]
    else:
        names.append("ours (audio)")
        values.append(test["lve_mm"])
        errors.append(0)
    fig = plt.figure(figsize=(1.6 * len(names) + 1.5, 4))
    colors = ["#bbb", "#999", "#2a7", "#185"][: len(names)]
    plt.bar(names, values, yerr=errors, color=colors, capsize=4)
    for i, v in enumerate(values):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    plt.ylabel("lip vertex error, unseen speakers (mm)")
    viz.save_figure(fig, out / "02_test_lve.png", dpi=110)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir or out)
    cache_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed, args.seed + args.seeds))
    print(f"device {device}, feature {args.feature}, seeds {seeds}")

    speeds = [float(s) for s in args.speeds.split(",")]
    assert speeds[0] == 1.0, "--speeds must start with 1.0"
    items, train_speakers, basis = load_dataset(
        args.data, args.feature, device, cache_dir, args.quick, speeds
    )
    features_to_device(items, device)
    splits = {s: [it for it in items if it["split"] == s] for s in ("train", "val", "test")}
    n_train_frames = sum(len(it["coeffs"]) for it in splits["train"])
    print(
        f"sequences: train {len(splits['train'])}, val {len(splits['val'])}, "
        f"test {len(splits['test'])}  ({n_train_frames} train frames @ {MOTION_FPS} fps)"
    )
    geo = LipGeometry(basis, device)
    all_train = np.concatenate([it["coeffs"] for it in splits["train"]])
    train_mean_c = torch.from_numpy(all_train.mean(0)).to(device)
    in_shape, k = tuple(splits["train"][0]["feat"].shape[1:]), splits["train"][0]["coeffs"].shape[1]

    def score(model):
        return {
            split: evaluate(model, splits[split], train_speakers, geo, device, train_mean_c, True)
            for split in ("val", "test")
        }

    members, runs, histories = [], [], []
    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_model(in_shape, k, train_speakers, args, all_train, device)
        if seed == seeds[0]:
            print(f"model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
        history, best_epoch, seconds, best_state = train(
            model,
            splits["train"],
            splits["val"],
            train_speakers,
            geo,
            args,
            device,
            rng,
            train_mean_c,
        )
        model.load_state_dict(best_state)
        scores = score(model)
        weights = model.layer_weights
        runs.append(
            dict(
                seed=seed,
                best_epoch=best_epoch,
                train_seconds=seconds,
                val=scores["val"][0],
                test=scores["test"][0],
                layer_weights=None if weights is None else [float(w) for w in weights],
            )
        )
        members.append(model)
        histories.append(history)

    ckpt_extra = dict(
        in_dim=in_shape[-1],
        n_feat_layers=in_shape[0] if len(in_shape) == 2 else 1,
        train_spk=train_speakers,
        fps=MOTION_FPS,
        k=k,
        args=vars(args),
    )
    if len(members) == 1:
        final = members[0]
        val, test = runs[0]["val"], runs[0]["test"]
        _, per_sequence = evaluate(final, splits["test"], train_speakers, geo, device, train_mean_c)
        torch.save(dict(model=final.state_dict(), **ckpt_extra), out / "audio2motion.pt")
    else:
        final = Audio2MotionEnsemble(members)
        scores = score(final)
        (val, _), (test, per_sequence) = scores["val"], scores["test"]
        torch.save(
            dict(members=[m.state_dict() for m in members], seeds=seeds, **ckpt_extra),
            out / "audio2motion.pt",
        )

    metrics = dict(
        test=test,
        val=val,
        n_models=len(members),
        representation_floor_lve_mm=PCA_FLOOR_LVE_MM,
        pca_explained_variance=basis["explained"],
        feature=args.feature,
        epochs=args.epochs,
        train_seconds=float(sum(r["train_seconds"] for r in runs)),
        args=vars(args),
        note=(
            "LVE vs PCA-128 reconstruction of the scans; unseen test speakers, neutral style; "
            "test/val are the ensemble when n_models > 1, articulation gain 1"
        ),
    )
    if len(members) == 1:
        metrics["best_epoch"] = runs[0]["best_epoch"]
        if runs[0]["layer_weights"] is not None:
            metrics["layer_weights"] = runs[0]["layer_weights"]
    else:
        metrics["single_models"] = seed_summary(runs)
        metrics["per_seed"] = runs
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print_table(runs, dict(val=val, test=test), len(members))
    for r in runs:
        if r["layer_weights"] is not None:
            w = np.array(r["layer_weights"])
            print(f"seed {r['seed']} layer weights (layer 0 = CNN output):", np.round(w, 3))
    plot_results(out, histories, seeds, val, test, per_sequence, runs)
    print("saved ->", out)


if __name__ == "__main__":
    main()
