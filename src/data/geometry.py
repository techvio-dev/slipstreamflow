"""Track geometry: reference path, arc-length projection, rigid alignment to TUMFTM.

Conventions
-----------
* F1 X/Y/Z arrive in decimetres; everything here is metres.
* The reference path is the *qualifying* fastest lap of the same weekend (it is driven
  before the race, so it carries no race information) resampled at 1 m.  Arc length
  s=0 is the timing line (lap start).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def is_int(a: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    return np.isfinite(a) & (np.abs(a - np.round(a)) < tol)


def raw_pos_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows that are genuine position samples (FastF1 merge keeps raw X/Y/Z as integers)."""
    return is_int(df["X"].to_numpy()) & is_int(df["Y"].to_numpy()) & is_int(df["Z"].to_numpy())


def position_rows(df: pd.DataFrame, min_frac: float = 0.10) -> tuple[np.ndarray, bool]:
    """Rows usable as position fixes and whether they are interpolated.

    2023+ TracingInsights files keep raw position samples (integer decimetres). Older seasons
    (e.g. 2018) only store positions already interpolated onto car-data timestamps; then every
    finite X/Y row is used and the caller must apply a causal guard band (interpolation looks at
    most one position sample, about 0.27 s, into the future).
    """
    m = raw_pos_mask(df)
    if m.mean() >= min_frac:
        return m, False
    return np.isfinite(df["X"].to_numpy()) & np.isfinite(df["Y"].to_numpy()), True


def raw_car_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows that are genuine car-data samples (raw Speed and RPM are integers)."""
    return is_int(df["Speed"].to_numpy()) & is_int(df["RPM"].to_numpy())


@dataclass
class RefPath:
    xy: np.ndarray        # (N,2) metres, 1 m spacing, closed loop
    s: np.ndarray         # (N,) arc length
    length: float
    tangent: np.ndarray   # (N,2) unit
    curvature: np.ndarray  # (N,) 1/m, smoothed
    v_ref: np.ndarray     # (N,) m/s reference (qualifying) speed profile
    brake_ref: np.ndarray  # (N,) bool reference braking zones
    tree: cKDTree
    dist_scale: float = 1.0  # arc length / FastF1 integrated distance on the reference lap

    def project_sequential(self, xy: np.ndarray, t: np.ndarray, v: np.ndarray, s_first: float | None = None,
                           k: int = 24, tol: float = 60.0, reset_gap_s: float = 5.0):
        """Strictly causal projection: each sample picks, among its k nearest vertices, the one
        closest (circularly) to the prediction s_prev + v * dt from the previous sample.
        v must be a causal speed estimate (last car sample at or before t)."""
        d, idx = self.tree.query(xy, k=k)
        sc = self.s[idx]
        L = self.length
        best = np.empty(len(xy), np.int64)
        prev = s_first
        for i in range(len(xy)):
            if prev is None or (i > 0 and t[i] - t[i - 1] > reset_gap_s):
                j = 0
            else:
                pred = (prev + v[i] * (t[i] - t[i - 1] if i > 0 else 0.0)) % L
                ds = np.abs(((sc[i] - pred) + L / 2) % L - L / 2)
                # prediction only selects the branch; then the nearest vertex on it wins
                score = np.where((ds < tol) & (d[i] < 40.0), d[i], np.inf)
                j = int(np.argmin(score)) if np.isfinite(score).any() else 0
            best[i] = idx[i, j]
            prev = self.s[best[i]]
        return self._refine(xy, best)

    def _refine(self, xy: np.ndarray, best: np.ndarray):
        n = len(self.s)
        res = []
        for a, b in (((best - 1) % n, best), (best, (best + 1) % n)):
            pa, pb = self.xy[a], self.xy[b]
            seg = pb - pa
            L2 = np.maximum((seg ** 2).sum(1), 1e-9)
            u = np.clip(((xy - pa) * seg).sum(1) / L2, 0, 1)
            dist = np.linalg.norm(xy - (pa + u[:, None] * seg), axis=1)
            sv = self.s[a] + u * np.sqrt(L2)
            cross = seg[:, 0] * (xy - pa)[:, 1] - seg[:, 1] * (xy - pa)[:, 0]
            res.append((dist, sv % self.length, np.sign(cross) * dist))
        pick = res[0][0] <= res[1][0]
        return np.where(pick, res[0][1], res[1][1]), np.where(pick, res[0][2], res[1][2])

    def project(self, xy: np.ndarray, s_prior: np.ndarray | None = None,
                k: int = 24, prior_tol: float = 120.0) -> tuple[np.ndarray, np.ndarray]:
        """Project points to (arc length, signed lateral offset; +left of travel).

        With ``s_prior`` the candidate whose arc length is closest (circularly) to the prior
        is chosen among the k nearest vertices - this prevents branch jumps where two parts
        of the circuit run close together.
        """
        d, idx = self.tree.query(xy, k=k)
        if s_prior is None:
            best = idx[:, 0]
        else:
            ds = np.abs(((self.s[idx] - s_prior[:, None]) + self.length / 2) % self.length - self.length / 2)
            ok = (ds < prior_tol) & (d < 60.0)
            score = np.where(ok, d, np.inf)
            j = np.argmin(score, axis=1)
            best = np.where(np.isfinite(score[np.arange(len(j)), j]), idx[np.arange(len(j)), j], idx[:, 0])
        n = len(self.s)
        # refine on the two adjacent segments
        res = []
        for a, b in (((best - 1) % n, best), (best, (best + 1) % n)):
            pa, pb = self.xy[a], self.xy[b]
            seg = pb - pa
            L2 = np.maximum((seg ** 2).sum(1), 1e-9)
            u = np.clip(((xy - pa) * seg).sum(1) / L2, 0, 1)
            dist = np.linalg.norm(xy - (pa + u[:, None] * seg), axis=1)
            sv = self.s[a] + u * np.sqrt(L2)
            cross = seg[:, 0] * (xy - pa)[:, 1] - seg[:, 1] * (xy - pa)[:, 0]
            res.append((dist, sv % self.length, np.sign(cross) * dist))
        pick = res[0][0] <= res[1][0]
        return np.where(pick, res[0][1], res[1][1]), np.where(pick, res[0][2], res[1][2])


def build_refpath(ref_tel: pd.DataFrame, smooth_m: float = 3.0) -> RefPath:
    """Reference path from the fastest qualifying lap (raw position samples only)."""
    lap = ref_tel.sort_values("LapTime").iloc[0]
    df = ref_tel[(ref_tel["Driver"] == lap["Driver"]) & (ref_tel["LapNumber"] == lap["LapNumber"])]
    df = df.sort_values("SessionTime").drop_duplicates("SessionTime")
    pm, _ = position_rows(df)
    p = df.loc[pm, ["X", "Y"]].to_numpy() / 10.0
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(seg) > 0.05]
    p, seg = p[keep], seg[keep]
    # close the loop: append first point at the end
    gap = np.linalg.norm(p[-1] - p[0])
    p = np.vstack([p, p[:1]])
    seg = np.r_[seg, seg[-1] + gap]
    L = seg[-1]
    s = np.arange(0, L, 1.0)
    x = np.interp(s, seg, p[:, 0])
    y = np.interp(s, seg, p[:, 1])
    sig = smooth_m / 1.0
    x = gaussian_filter1d(x, sig, mode="wrap")
    y = gaussian_filter1d(y, sig, mode="wrap")
    xy = np.c_[x, y]
    # re-parameterise exactly by arc length after smoothing
    seg2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1))]
    L2 = seg2[-1]
    s2 = np.arange(0, L2, 1.0)
    xy = np.c_[np.interp(s2, seg2, np.r_[xy[:, 0], xy[0, 0]]),
               np.interp(s2, seg2, np.r_[xy[:, 1], xy[0, 1]])]
    d1 = np.gradient(xy, axis=0)
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-12)
    ang = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
    curv = gaussian_filter1d(np.gradient(ang), 8.0, mode="wrap")
    # reference speed / braking profile from the same lap, mapped by projected arc length
    tmp = RefPath(xy, s2, L2, d1, curv, np.zeros(len(s2)), np.zeros(len(s2), bool), cKDTree(xy))
    allxy = df[["X", "Y"]].to_numpy() / 10.0
    sp, _ = tmp.project(allxy, s_prior=df["Distance"].to_numpy() * (L2 / max(df["Distance"].max(), 1)))
    o = np.argsort(sp)
    v = df["Speed"].to_numpy()[o] / 3.6
    b = df["Brake"].to_numpy()[o].astype(float)
    v_ref = np.interp(s2, sp[o], v, period=L2)
    brake_ref = np.interp(s2, sp[o], b, period=L2) > 0.5
    return RefPath(xy, s2, L2, d1, curv, gaussian_filter1d(v_ref, 3, mode="wrap"), brake_ref, cKDTree(xy),
                   dist_scale=float(L2 / max(df["Distance"].max(), 1.0)))


# ------------------------------------------------------------------ rigid alignment
def _kabsch(P: np.ndarray, Q: np.ndarray, reflect: bool, scale: bool):
    mp, mq = P.mean(0), Q.mean(0)
    A, B = P - mp, Q - mq
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(2)
    if not reflect and np.linalg.det(Vt.T @ U.T) < 0:
        D[1, 1] = -1
    R = Vt.T @ D @ U.T
    denom = float((A ** 2).sum())
    c = (S * np.diag(D)).sum() / denom if (scale and denom > 1e-12) else 1.0
    t = mq - c * (R @ mp)
    return R, c, t


def icp_align(src: np.ndarray, dst: np.ndarray, iters: int = 60, scale: bool = True) -> dict:
    """Similarity ICP src->dst (both (N,2) metres). Tries proper + reflected, picks best."""
    tree = cKDTree(dst)
    best = None
    for reflect in (False, True):
        for rot0 in np.deg2rad(np.arange(0, 360, 30)):
            R0 = np.array([[np.cos(rot0), -np.sin(rot0)], [np.sin(rot0), np.cos(rot0)]])
            if reflect:
                R0 = R0 @ np.diag([1, -1])
            X = (src - src.mean(0)) @ R0.T + dst.mean(0)
            Rt, ct, tt = R0, 1.0, dst.mean(0) - R0 @ src.mean(0)
            for _ in range(iters):
                d, j = tree.query(X)
                thr = np.quantile(d, 0.9)
                m = d <= thr
                R, c, t = _kabsch(X[m], dst[j[m]], reflect=False, scale=scale)
                X = c * X @ R.T + t
                Rt, ct, tt = R @ Rt, c * ct, c * (R @ tt) + t
            d, _ = tree.query(X)
            rmse = float(np.sqrt(np.mean(np.minimum(d, 50) ** 2)))
            if best is None or rmse < best["rmse"]:
                best = {"R": Rt, "c": ct, "t": tt, "rmse": rmse, "reflect": reflect,
                        "median_err": float(np.median(d)), "p95_err": float(np.quantile(d, 0.95))}
    return best


def apply_sim(T: dict, xy: np.ndarray) -> np.ndarray:
    return T["c"] * xy @ T["R"].T + T["t"]


def tumftm_path(df: pd.DataFrame):
    """TUMFTM centre line -> dense closed polyline (1 m) with widths and tangents."""
    p = df[["x_m", "y_m"]].to_numpy()
    p = np.vstack([p, p[:1]])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    L = seg[-1]
    s = np.arange(0, L, 1.0)
    xy = np.c_[np.interp(s, seg, p[:, 0]), np.interp(s, seg, p[:, 1])]
    wr = np.interp(s, seg, np.r_[df["w_right"].to_numpy(), df["w_right"].iloc[0]])
    wl = np.interp(s, seg, np.r_[df["w_left"].to_numpy(), df["w_left"].iloc[0]])
    tg = np.gradient(xy, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    return {"xy": xy, "s": s, "L": L, "w_right": wr, "w_left": wl, "tangent": tg, "tree": cKDTree(xy)}


def lateral_to_tumftm(tp: dict, xy: np.ndarray):
    """Signed lateral offset (+left) of points w.r.t. the TUMFTM centre line + edges."""
    d, j = tp["tree"].query(xy)
    tg = tp["tangent"][j]
    rel = xy - tp["xy"][j]
    e = tg[:, 0] * rel[:, 1] - tg[:, 1] * rel[:, 0]
    return e, tp["w_left"][j], tp["w_right"][j], tp["s"][j]
