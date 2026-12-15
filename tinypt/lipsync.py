"""Lip-sync timing metric: Mean Temporal Misalignment (MTM).

After Chae-Yeon et al., "Perceptually Accurate 3D Talking Head Generation: New Definitions,
Speech-Mesh Representation, and Evaluation Metrics", CVPR 2025. The predicted and recorded
lip-opening series are aligned with Derivative Dynamic Time Warping (DDTW, Keogh & Pazzani
2001). The mouth opening and closing events of the recording (local maxima and minima of
its lip gap) are carried through the alignment to the prediction, and the time offsets of
matching events are averaged: first within a clip, then over clips.

The paper leaves some details to its supplementary material; here they are:
  - signal: distance between the middle upper- and lower-lip vertices (lip gap); both
    series are z-normalised, so the alignment follows timing, not amplitude
  - DDTW with a Sakoe-Chiba band (default +-0.5 s)
  - events: local extrema of the recorded lip gap with a prominence of at least 1 mm
  - an event's time in the prediction: the mean DDTW-matched frame, moved to the nearest
    local extremum of the same kind in the prediction within +-3 frames (100 ms at 30 fps)

Signed offsets are reported as well: positive means the predicted mouth moves later than
the recorded one. Viewers notice audio leading the lips by more than about 50 ms
(Vatakis & Spence 2006).
"""

import numpy as np
from scipy.signal import find_peaks


def ddtw_derivative(x):
    """Keogh & Pazzani's derivative estimate; the end points copy their neighbours."""
    x = np.asarray(x, float)
    d = np.empty_like(x)
    d[1:-1] = ((x[1:-1] - x[:-2]) + (x[2:] - x[:-2]) / 2) / 2
    d[0], d[-1] = d[1], d[-2]
    return d


def dtw_path(a, b, band):
    """Optimal warping path [(i, j), ...] between 1D series a and b under a squared cost,
    restricted to |i - j| <= band (widened to |len(a) - len(b)| if needed)."""
    n, m = len(a), len(b)
    band = max(int(band), abs(n - m))
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        cost = (a[i - 1] - b[lo - 1 : hi]) ** 2
        for j in range(lo, hi + 1):
            C[i, j] = cost[j - lo] + min(C[i - 1, j - 1], C[i - 1, j], C[i, j - 1])
    i, j, path = n, m, [(n - 1, m - 1)]
    while i > 1 or j > 1:
        _, i, j = min(
            [(C[i - 1, j - 1], i - 1, j - 1), (C[i - 1, j], i - 1, j), (C[i, j - 1], i, j - 1)],
            key=lambda s: s[0],
        )
        path.append((i - 1, j - 1))
    return path[::-1]


def _extrema(x, prominence):
    """Indices of local maxima (opening peaks) and minima (closures)."""
    return find_peaks(x, prominence=prominence)[0], find_peaks(-x, prominence=prominence)[0]


def temporal_misalignment(gap_pred, gap_gt, fps, band_s=0.5, prominence_mm=1.0, refine=3):
    """Temporal misalignment of one clip from its lip-gap series (mm, same length and fps).

    Returns dict(mtm_ms = mean |offset|, offset_ms = mean signed offset, n_events), or
    mtm_ms = None when the recording has no opening or closing event.
    """
    gap_pred, gap_gt = np.asarray(gap_pred, float), np.asarray(gap_gt, float)
    none = dict(mtm_ms=None, offset_ms=None, n_events=0)
    if len(gap_gt) < 3 or gap_gt.std() < 1e-9 or gap_pred.std() < 1e-9:
        return none
    zp = (gap_pred - gap_pred.mean()) / gap_pred.std()
    zg = (gap_gt - gap_gt.mean()) / gap_gt.std()
    prominence = prominence_mm / gap_gt.std()  # the mm threshold in z units
    path = np.array(
        dtw_path(ddtw_derivative(zg), ddtw_derivative(zp), int(round(band_s * fps)))
    )
    gt_events = _extrema(zg, prominence)
    pred_events = _extrema(zp, prominence)
    offsets = []
    for gt_idx, pred_idx in zip(gt_events, pred_events):
        for i in gt_idx:
            j = path[path[:, 0] == i, 1].mean()
            near = pred_idx[np.abs(pred_idx - j) <= refine]
            if len(near):
                j = near[np.argmin(np.abs(near - j))]
            offsets.append((j - i) / fps * 1000)
    if not offsets:
        return none
    offsets = np.array(offsets)
    return dict(
        mtm_ms=float(np.abs(offsets).mean()),
        offset_ms=float(offsets.mean()),
        n_events=len(offsets),
    )


def mean_temporal_misalignment(clips):
    """MTM over clips: the mean of the per-clip values (clips without events are skipped)."""
    valid = [c for c in clips if c["mtm_ms"] is not None]
    if not valid:
        return dict(mtm_ms=None, offset_ms=None, clips=0, events=0)
    return dict(
        mtm_ms=float(np.mean([c["mtm_ms"] for c in valid])),
        offset_ms=float(np.mean([c["offset_ms"] for c in valid])),
        clips=len(valid),
        events=int(sum(c["n_events"] for c in valid)),
    )
