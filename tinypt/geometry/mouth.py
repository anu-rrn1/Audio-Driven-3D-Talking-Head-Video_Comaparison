"""Mouth structure on a FLAME-topology mesh (y up, z towards the camera, metres).

- Inner-lip ring: the boundary loop of the mouth hole, found topologically.
- Upper / lower inner lip: split by the line through the mouth corners.
- Proxy geometry: an oral cavity, 28 teeth on upper / lower dental arches with their gums,
  and a tongue, skinned to the FLAME skeleton (upper teeth and gums follow the head; lower
  teeth, gums and tongue follow the jaw) as in GaussianAvatars, so the open mouth has
  surfaces for Gaussians to live on.

Teeth and tongue are sized from average adult anatomy (in mm) and scaled by the identity's
inner-lip width.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from . import mesh as M

NECK, JAW = 1, 2  # FLAME joint indices
REF_MOUTH_WIDTH = 0.05  # inner-lip width (m) the anatomical sizes below are given for
MM = 1e-3

# Permanent dentition, one side from the midline: (type, crown width, crown height,
# labio-lingual thickness) in mm. Average adult values (Wheeler's Dental Anatomy).
UPPER_TEETH = [
    ("incisor", 8.5, 10.5, 7.0),
    ("incisor", 6.5, 9.0, 6.0),
    ("canine", 7.5, 10.0, 8.0),
    ("premolar", 7.0, 8.5, 9.0),
    ("premolar", 6.5, 8.5, 9.0),
    ("molar", 10.0, 7.5, 11.0),
    ("molar", 9.0, 7.0, 11.0),
]
LOWER_TEETH = [
    ("incisor", 5.0, 9.0, 6.0),
    ("incisor", 5.5, 9.5, 6.0),
    ("canine", 7.0, 11.0, 7.5),
    ("premolar", 7.0, 8.5, 7.5),
    ("premolar", 7.0, 8.0, 8.0),
    ("molar", 11.0, 7.5, 10.5),
    ("molar", 10.5, 7.0, 10.0),
]
# Centre line of the upper dental arch, one side: (x from the midline, distance back) in mm.
UPPER_ARCH = [(0, 0), (4.3, 0.8), (11.5, 3.6), (16.5, 8.3), (19.6, 14.5), (21.7, 21.2),
              (23.8, 29.6), (25.0, 39.0), (25.6, 47.0)]  # fmt: skip
LOWER_ARCH_X = 0.92  # lower arch is narrower: its teeth sit inside the upper ones
LOWER_ARCH_BACK = 2.5  # mm: lower incisors sit behind the upper ones (overjet)
OVERBITE = 1.5  # mm: vertical overlap of upper and lower incisors

# Crown profile from the gum line (h = 0) to the incisal edge / cusp (h = 1); h < 0 is
# hidden in the gum. Width and thickness factors per row, labial tilt (fraction of crown
# height) and the height of the closing vertex (edge, cusp tip or occlusal fossa).
CROWN_ROWS = np.array([-0.2, 0.0, 0.3, 0.65, 0.9, 1.0])
CROWN = {
    "incisor": dict(w=[0.75, 0.78, 0.92, 1.0, 1.0, 0.97], t=[0.8, 0.85, 0.8, 0.55, 0.3, 0.2],
                    tilt=0.25, tip=1.0),
    "canine": dict(w=[0.75, 0.78, 0.95, 1.0, 0.75, 0.35], t=[0.8, 0.85, 0.85, 0.7, 0.5, 0.3],
                   tilt=0.15, tip=1.05),
    "premolar": dict(w=[0.75, 0.78, 0.95, 1.0, 0.95, 0.85], t=[0.8, 0.85, 0.95, 1.0, 0.95, 0.85],
                     tilt=0.05, tip=0.97),
    "molar": dict(w=[0.8, 0.82, 0.97, 1.0, 0.97, 0.9], t=[0.85, 0.9, 1.0, 1.0, 0.97, 0.9],
                  tilt=0.0, tip=0.93),
}  # fmt: skip
TOOTH_GAP = 0.98  # crown width used / space on the arch: thin gaps between the teeth

# Oral cavity cross-sections behind the inner lip: (depth as a fraction of cavity_depth,
# blend from the lip ring to the section, blend of the ring's own depth curve to flat,
# half-width, top, bottom in mm). The section encloses the arches, gums and tongue.
CAVITY = [
    (0.02, 0.6, 0.0, 28, 24, -24),
    (0.06, 1.0, 0.3, 31, 25, -25),
    (0.18, 1.0, 0.7, 34, 25, -25),
    (0.42, 1.0, 1.0, 35, 25, -25),
    (0.68, 1.0, 1.0, 33, 23, -23),
    (0.88, 1.0, 1.0, 24, 18, -18),
]


def inner_lip_loop(V, F, lips_idx):
    """Boundary loop of the mesh closest to the centroid of the lip region."""
    centre = V[lips_idx].mean(0)
    loops = [loop for loop in M.boundary_loops(F) if len(loop) >= 8]
    dist = [np.linalg.norm(V[loop].mean(0) - centre) for loop in loops]
    best = int(np.argmin(dist))
    if dist[best] > 0.5 * np.ptp(V[lips_idx], 0).max():
        raise RuntimeError(
            "no mouth-hole boundary loop near the lips; is this a FLAME-topology mesh?"
        )
    return loops[best]


def split_upper_lower(V, loop):
    """Upper / lower inner-lip vertices, the two mouth corners and the mid-line vertex pair
    used to measure mouth opening."""
    P = V[loop]
    i_left, i_right = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    a, b = P[i_left], P[i_right]
    t = (P[:, 0] - a[0]) / (b[0] - a[0] + 1e-12)
    line_y = a[1] + t * (b[1] - a[1])
    not_corner = (np.arange(len(loop)) != i_left) & (np.arange(len(loop)) != i_right)
    up = loop[(P[:, 1] >= line_y) & not_corner]
    lo = loop[(P[:, 1] < line_y) & not_corner]
    cx = 0.5 * (a[0] + b[0])
    up_mid = int(up[np.argmin(np.abs(V[up, 0] - cx))])
    lo_mid = int(lo[np.argmin(np.abs(V[lo, 0] - cx))])
    return dict(
        up=up, lo=lo, corners=np.array([loop[i_left], loop[i_right]]), up_mid=up_mid, lo_mid=lo_mid
    )


def openness(V, up_mid, lo_mid, scale):
    """Vertical inner-lip gap divided by `scale`. V has shape [..., n_vertices, 3]."""
    return (V[..., up_mid, 1] - V[..., lo_mid, 1]) / scale




# Proxy geometry


PROXY_ALBEDO = {
    "cavity": (0.22, 0.07, 0.07),  # dark red
    "upper_teeth": (0.88, 0.85, 0.78),  # off-white
    "lower_teeth": (0.88, 0.85, 0.78),
    "upper_gums": (0.70, 0.36, 0.38),  # pink
    "lower_gums": (0.70, 0.36, 0.38),
    "tongue": (0.66, 0.30, 0.32),
}


def _orient_outward(V, F):
    """Flip a closed triangle mesh (or a set of them) so its normals point outwards."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    volume = np.einsum("ij,ij->i", v0 - V.mean(0), np.cross(v1 - v0, v2 - v0)).sum()
    return F[:, [0, 2, 1]] if volume < 0 else F


def _loft(rings, start=None, end=None):
    """Closed tube through rings [R, n, 3] of matching vertex order, capped by fans to the
    points `start` / `end` (default: the end rings' centroids), normals outwards."""
    R, n = rings.shape[:2]
    start = rings[0].mean(0) if start is None else np.asarray(start)
    end = rings[-1].mean(0) if end is None else np.asarray(end)
    V = np.concatenate([rings.reshape(-1, 3), start[None], end[None]])
    a, b, last = R * n, R * n + 1, (R - 1) * n
    F = []
    for i in range(n):
        j = (i + 1) % n
        for r in range(R - 1):
            p, q = r * n + i, r * n + j
            F += [[p, p + n, q], [q, p + n, q + n]]
        F += [[a, i, j], [b, last + j, last + i]]
    return V, _orient_outward(V, np.array(F))


def _superellipse(n, p):
    """n points (cos-like, sin-like) on the unit superellipse |x|^p + |y|^p = 1."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    return np.sign(c) * np.abs(c) ** (2 / p), np.sign(s) * np.abs(s) ** (2 / p)


class _Arch:
    """Centre line of one dental arch, parametrised by arc length from the midline."""

    def __init__(self, scale, x_factor=1.0):
        P = np.asarray(UPPER_ARCH, float) * [x_factor, 1.0]
        P = np.concatenate([P[:0:-1] * [-1, 1], P])  # mirrored: lateral tangent at the midline
        u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        spline = CubicSpline(u, P)
        uu = np.linspace(u[len(UPPER_ARCH) - 1], u[-1], 4000)
        self.Q = spline(uu) * MM * scale  # (x, distance back)
        self.T = spline(uu, 1)
        self.s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.Q, axis=0), axis=1))])

    def __call__(self, s):
        """(x, back) and unit tangent (away from the midline) at arc lengths s >= 0."""
        q = np.stack([np.interp(s, self.s, self.Q[:, k]) for k in range(2)], -1)
        t = np.stack([np.interp(s, self.s, self.T[:, k]) for k in range(2)], -1)
        return q, t / np.linalg.norm(t, axis=-1, keepdims=True)


class _Dentition:
    """One dental arch (right side; the left side is its mirror image) in world space:
    tooth centres on the arch, crown sizes, and the per-tooth values interpolated along the
    arch for the gums."""

    def __init__(self, table, arch, scale, cx, z0, y_occ, up):
        self.table, self.arch, self.cx, self.z0, self.up = table, arch, cx, z0, up
        mm = MM * scale
        self.width = np.array([t[1] for t in table]) * mm
        self.height = np.array([t[2] for t in table]) * mm
        self.thick = np.array([t[3] for t in table]) * mm
        self.tilt = np.array([CROWN[t[0]]["tilt"] for t in table])
        self.edges = np.concatenate([[0], np.cumsum(self.width)])
        self.centres = 0.5 * (self.edges[1:] + self.edges[:-1])
        overlap = np.array([t[0] in ("incisor", "canine") for t in table]) * 0.5 * OVERBITE * mm
        self.y_tip = y_occ + up * overlap  # upper (up = -1) tips below, lower tips above
        self.y_gum = self.y_tip - up * self.height  # gum line of each crown

    def frame(self, s):
        """Point on the centre line (y = 0), unit tangent and labial normal at arc lengths s."""
        q, t = self.arch(s)
        P = np.stack([self.cx + q[..., 0], np.zeros_like(q[..., 0]), self.z0 - q[..., 1]], -1)
        T = np.stack([t[..., 0], np.zeros_like(t[..., 0]), -t[..., 1]], -1)
        N = np.stack([t[..., 1], np.zeros_like(t[..., 0]), t[..., 0]], -1)
        return P, T, N

    def along(self, values, s):
        return np.interp(s, self.centres, values)

    def mirror(self, X):
        return X * [-1, 1, 1] + [2 * self.cx, 0, 0]


def _tooth(kind, width, height, thick, P, T, N, y_gum, up, n_sec=12):
    """Closed crown mesh around the centre-line point P (tangent T, labial normal N), from
    below the gum line y_gum to the tip, growing in direction `up` (+1 lower, -1 upper)."""
    prof = CROWN[kind]
    sx, sn = _superellipse(n_sec, 4.0)  # boxy, rounded crown cross-section
    rings = []
    for h, fw, ft in zip(CROWN_ROWS, prof["w"], prof["t"]):
        # Thinning keeps the labial face in place; the tilt leans the crown labially.
        off = 0.5 * thick * (1 - ft) + prof["tilt"] * height * (h - 0.5)
        c = P + N * off + [0, y_gum + up * height * h, 0]
        rings.append(
            c + np.outer(sx * 0.5 * width * TOOTH_GAP * fw, T) + np.outer(sn * 0.5 * thick * ft, N)
        )
    off = 0.5 * thick * (1 - prof["t"][-1]) + 0.5 * prof["tilt"] * height
    tip = P + N * off + [0, y_gum + up * height * prof["tip"], 0]
    return _loft(np.array(rings), end=tip)


def _teeth(dent):
    """All crowns of one arch, both sides: vertices [m, 3] and faces (local indices)."""
    V, F = [], []
    for k, (kind, *_rest) in enumerate(dent.table):
        P, T, N = dent.frame(dent.centres[k])
        Vt, Ft = _tooth(
            kind, dent.width[k], dent.height[k], dent.thick[k], P, T, N, dent.y_gum[k], dent.up
        )
        for side in (Vt, dent.mirror(Vt)):
            F.append(_orient_outward(side, Ft) + sum(len(v) for v in V))
            V.append(side)
    return np.concatenate(V), np.concatenate(F)


def _gums(dent, scale, step_mm=0.6):
    """Labial gum strip along one arch, both sides, with papillae between the crowns."""
    mm = MM * scale
    s_right = np.arange(0, dent.edges[-1], step_mm * mm)
    s = np.concatenate([-s_right[:0:-1], s_right])  # signed arc length, left to right
    a = np.abs(s)
    P, _, N = dent.frame(a)
    left = s < 0
    P[left], N[left] = dent.mirror(P[left]), N[left] * [-1, 1, 1]
    k = np.clip(np.searchsorted(dent.edges, a, side="right") - 1, 0, len(dent.width) - 1)
    phase = (a - dent.edges[k]) / dent.width[k]
    height, thick = dent.along(dent.height, a), dent.along(dent.thick, a)
    tilt = dent.along(dent.tilt, a)
    papilla = 0.3 * height * (1 - np.sin(np.pi * phase)) ** 2
    margin = dent.along(dent.y_gum, a) + dent.up * papilla
    labial = 0.5 * thick - 0.5 * tilt * height  # crown surface at the gum line

    rows = [(0.0, 0.2), (1.5, 0.5), (4.0, 0.9), (7.0, 1.1)]  # (mm beyond margin, mm proud)
    V = np.concatenate(
        [
            P + N * (labial + proud * mm)[:, None]
            + np.stack([0 * a, margin - dent.up * beyond * mm, 0 * a], 1)
            for beyond, proud in rows
        ]
    )
    n, F = len(s), []
    for r in range(len(rows) - 1):
        for i in range(n - 1):
            p = r * n + i
            F += [[p, p + n, p + 1], [p + 1, p + n, p + n + 1]]
    F = np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (fn * np.tile(N, (len(rows), 1))[F[:, 0]]).sum(1) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F


def _tongue(dent, scale, n_sec=16, n_rings=16, length_mm=46.0):
    """Tongue resting on the floor of the mouth inside the lower arch, tip behind the
    lower incisors."""
    mm = MM * scale
    # Lingual surface of the lower crowns: the tongue fills the arch up to it.
    s = np.linspace(0, dent.edges[-1], 200)
    P, _, N = dent.frame(s)
    inner = P - N * (0.5 * dent.along(dent.thick, s))[:, None]
    x_in = inner[:, 0] - dent.cx
    z_in = np.minimum.accumulate(inner[:, 2])  # monotonic for np.interp
    z_tip = z_in[0] - 1.0 * mm
    y_tip = dent.y_tip[0]  # lower incisal edge
    y_floor, y_mid = y_tip - 16 * mm, y_tip - 13 * mm

    sx, sy = _superellipse(n_sec, 2.5)
    rings = []
    d_all = 0.5 * mm + (length_mm * mm - 0.5 * mm) * np.linspace(0, 1, n_rings) ** 1.4
    for d in d_all:
        z = z_tip - d
        half = np.interp(-z, -z_in, x_in) - 1.5 * mm
        tip_round = np.sqrt(1 - (1 - min(d / (6 * mm), 1)) ** 2)
        back = d - (length_mm - 8) * mm
        back_round = np.sqrt(max(1 - (back / (8.5 * mm)) ** 2, 0.05)) if back > 0 else 1.0
        half = max(half, 1 * mm) * tip_round * back_round
        top = y_tip - 2.5 * mm + 6.5 * mm * min(d / (40 * mm), 1) ** 0.8 - y_mid
        top *= 0.6 + 0.4 * tip_round
        x = half * sx
        y = np.where(sy > 0, top * sy, (y_mid - y_floor) * sy)
        y -= 0.8 * mm * np.exp(-((sx / 0.2) ** 2)) * np.clip(sy, 0, 1) ** 2  # median groove
        rings.append(np.stack([dent.cx + x, y_mid + y, np.full(n_sec, z)], 1))
    tip = [dent.cx, y_mid + 0.5 * (rings[0][:, 1].max() - y_mid), z_tip]
    return _loft(np.array(rings), start=tip)


def _cavity(V, loop, split, y_occ, depth, scale):
    """Oral cavity: rings from the inner lip back to the throat, enclosing arches, gums and
    tongue. Returns ring vertices [k, len(loop), 3], the back point and jaw weights."""
    ring = V[loop]
    centre = ring.mean(0)
    rel = (ring - centre) / np.maximum(np.ptp(ring, 0), 1e-9)
    phi = np.arctan2(rel[:, 1], rel[:, 0])
    sx, sy = np.sign(np.cos(phi)) * np.abs(np.cos(phi)) ** 0.5, np.sin(phi)
    sy = np.sign(sy) * np.abs(sy) ** 0.5  # superellipse, exponent 4
    lower = np.isin(loop, split["lo"]).astype(float)
    smooth = 0.5 - 0.5 * np.clip(1.5 * np.sin(phi), -1, 1)
    rings, jaw = [], []
    for frac, alpha, beta, half, top, bottom in CAVITY:
        x = centre[0] + half * MM * scale * sx
        y = y_occ + np.where(sy >= 0, top, -bottom) * MM * scale * sy
        rings.append(
            np.stack(
                [
                    (1 - alpha) * ring[:, 0] + alpha * x,
                    (1 - alpha) * ring[:, 1] + alpha * y,
                    (1 - beta) * ring[:, 2] + beta * centre[2] - frac * depth,
                ],
                1,
            )
        )
        jaw.append((1 - alpha) * lower + alpha * smooth)
    back = np.array([centre[0], y_occ, centre[2] - depth])
    return np.array(rings), back, np.array(jaw)


def build_proxies(V, loop, split, n_base, cfg=None):
    """Oral cavity, 28 teeth with gums on two dental arches, and a tongue.

    Returns rest positions [m, 3], LBS weights [m, 5], faces indexing the concatenation
    [base vertices; proxy vertices], and a part label per proxy vertex (keys of
    PROXY_ALBEDO). Cavity faces point into the cavity; teeth, gums and tongue outwards.
    """
    cfg = cfg or {}
    ring = V[loop]
    width = np.ptp(ring[:, 0])
    scale = width / REF_MOUTH_WIDTH
    up_mid, lo_mid = V[split["up_mid"]], V[split["lo_mid"]]
    y_occ = 0.5 * (up_mid[1] + lo_mid[1]) + cfg.get("occlusal_offset", 0.0) * width
    z_lip = 0.5 * (up_mid[2] + lo_mid[2])
    cx = ring.mean(0)[0]

    # Upper incisors' labial surface sits teeth_depth behind the inner-lip midline.
    z_upper = z_lip - cfg.get("teeth_depth", 0.06) * width - 0.5 * UPPER_TEETH[0][3] * MM * scale
    upper = _Dentition(UPPER_TEETH, _Arch(scale), scale, cx, z_upper, y_occ, up=-1)
    lower = _Dentition(
        LOWER_TEETH,
        _Arch(scale, LOWER_ARCH_X),
        scale,
        cx,
        z_upper - LOWER_ARCH_BACK * MM * scale,
        y_occ,
        up=+1,
    )

    parts = [
        ("upper_teeth", NECK, *_teeth(upper)),
        ("upper_gums", NECK, *_gums(upper, scale)),
        ("lower_teeth", JAW, *_teeth(lower)),
        ("lower_gums", JAW, *_gums(lower, scale)),
        ("tongue", JAW, *_tongue(lower, scale)),
    ]

    # Cavity: ring 0 is the inner lip itself (base vertices).
    rings, back, jaw = _cavity(V, loop, split, y_occ, cfg.get("cavity_depth", 1.25) * width, scale)
    k, n = rings.shape[:2]
    P = [rings.reshape(-1, 3), back[None]]
    jaw = np.concatenate([jaw.ravel(), [0.5]])
    weights = [np.stack([0 * jaw, 1 - jaw, jaw, 0 * jaw, 0 * jaw], 1)]
    ids = np.concatenate([[loop], n_base + np.arange(k * n).reshape(k, n)])
    tip = n_base + k * n
    F = []
    for r in range(k):
        for i in range(n):
            j = (i + 1) % n
            F += [[ids[r, i], ids[r + 1, i], ids[r, j]], [ids[r, j], ids[r + 1, i], ids[r + 1, j]]]
    F_back = [[tip, ids[k, j], ids[k, i]] for i, j in zip(range(n), np.roll(range(n), -1))]
    F = np.array(F + F_back)
    V_all = np.concatenate([V, *P])
    fn = np.cross(V_all[F[:, 1]] - V_all[F[:, 0]], V_all[F[:, 2]] - V_all[F[:, 0]])
    if fn[-n:, 2].sum() < 0:  # the back wall faces the mouth opening (+z)
        F = F[:, [0, 2, 1]]
    F = [F]
    part = ["cavity"] * (k * n + 1)

    offset = n_base + k * n + 1
    for name, joint, Vp, Fp in parts:
        P.append(Vp)
        w = np.zeros((len(Vp), 5))
        w[:, joint] = 1
        weights.append(w)
        F.append(Fp + offset)
        part += [name] * len(Vp)
        offset += len(Vp)
    return (
        np.concatenate(P),
        np.concatenate(weights),
        np.concatenate(F).astype(np.int64),
        np.array(part),
    )
