"""Unit checks for the lip-sync timing metric (MTM). Needs no external data.

    python tests/test_lipsync.py
"""

import sys

import numpy as np

from tinypt.lipsync import dtw_path, mean_temporal_misalignment, temporal_misalignment

FPS = 30
FRAME_MS = 1000 / FPS
rng = np.random.default_rng(0)


def check(name, cond, info=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name} {info}")
    if not cond:
        check.failed += 1


check.failed = 0


def lip_gap(seconds=5.0):
    """Synthetic lip gap (mm): a closed mouth with random openings of 3-9 mm."""
    t = np.arange(int(seconds * FPS)) / FPS
    gap = np.full_like(t, 1.0)
    for c in np.arange(0.4, seconds - 0.4, 0.33) + rng.uniform(-0.05, 0.05):
        gap += rng.uniform(3, 9) * np.exp(-0.5 * ((t - c) / 0.07) ** 2)
    return gap


def shift(x, k):
    """Delay x by k frames (k < 0: advance), repeating the edge values."""
    return np.concatenate([np.full(k, x[0]), x[:-k]]) if k > 0 else np.concatenate(
        [x[-k:], np.full(-k, x[-1])]
    )


a = rng.standard_normal(40)
path = dtw_path(a, a, 5)
check("DTW of a series with itself is the diagonal", all(i == j for i, j in path))
path = dtw_path(a, rng.standard_normal(43), 5)
check("DTW path spans both series", path[0] == (0, 0) and path[-1] == (39, 42))

gt = lip_gap()
r = temporal_misalignment(gt, gt, FPS)
check("identical motion: MTM = 0", r["mtm_ms"] == 0 and r["n_events"] > 10, str(r))

r = temporal_misalignment(0.5 * gt + 2.0, gt, FPS)
check("half the amplitude, same timing: MTM = 0", r["mtm_ms"] == 0, str(r))

for k in (3, -2):
    r = temporal_misalignment(shift(gt, k), gt, FPS)
    check(
        f"prediction shifted by {k:+d} frames: offset = {k * FRAME_MS:+.0f} ms",
        abs(r["offset_ms"] - k * FRAME_MS) < 0.5 * FRAME_MS
        and abs(r["mtm_ms"] - abs(k) * FRAME_MS) < 0.5 * FRAME_MS,
        str(r),
    )

r = temporal_misalignment(np.full(100, 2.0), lip_gap(100 / FPS), FPS)
check("motionless prediction gives no value", r["mtm_ms"] is None)

agg = mean_temporal_misalignment(
    [dict(mtm_ms=20.0, offset_ms=10.0, n_events=4), dict(mtm_ms=40.0, offset_ms=-30.0, n_events=6),
     dict(mtm_ms=None, offset_ms=None, n_events=0)]  # fmt: skip
)
check(
    "MTM averages per-clip values and skips empty clips",
    agg == dict(mtm_ms=30.0, offset_ms=-10.0, clips=2, events=10),
    str(agg),
)

print("\nall checks passed" if check.failed == 0 else f"\n{check.failed} check(s) FAILED")
sys.exit(check.failed > 0)
