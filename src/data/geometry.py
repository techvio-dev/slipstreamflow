"""Track geometry: qualifying reference path, causal arc-length projection, and TUMFTM alignment.

Conventions:
  * Raw F1 telemetry ``X / Y / Z`` coordinates arrive in decimetres; all arrays
    here are converted to metres.
  * The circuit reference path is built from the fastest qualifying lap of the
    same race weekend (resampled at 1 m arc-length spacing, closed loop, with
    ``s = 0`` at the timing line). Because qualifying precedes the race, the
    reference geometry carries zero race leakage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Raw vs interpolated telemetry row masks
# ---------------------------------------------------------------------------

def is_int(values: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """True where values are finite and within ``tol`` of an integer."""
    return np.isfinite(values) & (np.abs(values - np.round(values)) < tol)


def raw_pos_mask(df: pd.DataFrame) -> np.ndarray:
    """Mask rows containing genuine raw position fixes (integer decimetres)."""
    return is_int(df["X"].to_numpy()) & is_int(df["Y"].to_numpy()) & is_int(df["Z"].to_numpy())


def position_rows(df: pd.DataFrame, min_frac: float = 0.10) -> tuple[np.ndarray, bool]:
    """Return ``(usable_position_mask, is_interpolated)``.

    2023+ TracingInsights files retain raw integer position samples. Older
    seasons (e.g. 2018) store positions already interpolated onto car-data
    timestamps; in that case all finite X/Y rows are used and ``progress.py``
    applies a 0.30 s causal guard band.
    """
    raw_mask = raw_pos_mask(df)
    if raw_mask.mean() >= min_frac:
        return raw_mask, False

    finite_xy = np.isfinite(df["X"].to_numpy()) & np.isfinite(df["Y"].to_numpy())
    return finite_xy, True


def raw_car_mask(df: pd.DataFrame) -> np.ndarray:
    """Mask rows containing genuine raw car-data samples (integer Speed & RPM)."""
    return is_int(df["Speed"].to_numpy()) & is_int(df["RPM"].to_numpy())


# ---------------------------------------------------------------------------
# Closed 1-metre qualifying reference path
# ---------------------------------------------------------------------------

@dataclass
class RefPath:
    """Closed circuit polyline resampled at 1 m arc length with curvature and speed reference."""

    xy: np.ndarray          # (N, 2) metres, closed loop at 1 m spacing
    s: np.ndarray           # (N,)   arc length in metres
    length: float           # total lap length in metres
    tangent: np.ndarray     # (N, 2) unit tangent vectors
    curvature: np.ndarray   # (N,)   signed curvature (1/m), smoothed
    v_ref: np.ndarray       # (N,)   qualifying reference speed profile (m/s)
    brake_ref: np.ndarray   # (N,)   boolean reference braking zones
    tree: cKDTree           # spatial lookup index over xy
    dist_scale: float = 1.0 # arc length / FastF1 integrated distance ratio

    def _refine(self, xy: np.ndarray, best_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project each 2-D point onto the closer of the two segments adjacent to ``best_idx``."""
        n_verts = len(self.s)
        candidates = []

        for idx_a, idx_b in (((best_idx - 1) % n_verts, best_idx), (best_idx, (best_idx + 1) % n_verts)):
            pt_a, pt_b = self.xy[idx_a], self.xy[idx_b]
            seg = pt_b - pt_a
            seg_len2 = np.maximum((seg**2).sum(axis=1), 1e-9)
            proj_t = np.clip(((xy - pt_a) * seg).sum(axis=1) / seg_len2, 0.0, 1.0)

            foot = pt_a + proj_t[:, None] * seg
            dist = np.linalg.norm(xy - foot, axis=1)
            arc_s = (self.s[idx_a] + proj_t * np.sqrt(seg_len2)) % self.length

            # 2-D cross product gives signed lateral offset (+left of travel direction).
            cross = seg[:, 0] * (xy - pt_a)[:, 1] - seg[:, 1] * (xy - pt_a)[:, 0]
            candidates.append((dist, arc_s, np.sign(cross) * dist))

        use_first = candidates[0][0] <= candidates[1][0]
        arc_length = np.where(use_first, candidates[0][1], candidates[1][1])
        lateral_offset = np.where(use_first, candidates[0][2], candidates[1][2])
        return arc_length, lateral_offset

    def project_sequential(
        self,
        xy: np.ndarray,
        times: np.ndarray,
        speeds: np.ndarray,
        s_first: float | None = None,
        k: int = 24,
        tol: float = 60.0,
        reset_gap_s: float = 5.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal arc-length projection preventing track-branch jumps.

        At each sample, picks among the ``k`` nearest vertices the closest vertex
        that lies within ``tol`` metres (circularly) of the causal prediction
        ``s_prev + speed * dt`` from the previous sample.
        """
        dists, nbr_idx = self.tree.query(xy, k=k)
        nbr_s = self.s[nbr_idx]
        lap_len = self.length

        best = np.empty(len(xy), dtype=np.int64)
        prev_s = s_first

        for i in range(len(xy)):
            if prev_s is None or (i > 0 and times[i] - times[i - 1] > reset_gap_s):
                choice = 0
            else:
                dt_step = (times[i] - times[i - 1]) if i > 0 else 0.0
                pred_s = (prev_s + speeds[i] * dt_step) % lap_len
                circ_diff = np.abs(((nbr_s[i] - pred_s) + lap_len / 2.0) % lap_len - lap_len / 2.0)

                # Use the prediction to choose the right track branch, then take nearest vertex on it.
                masked_dist = np.where((circ_diff < tol) & (dists[i] < 40.0), dists[i], np.inf)
                choice = int(np.argmin(masked_dist)) if np.isfinite(masked_dist).any() else 0

            best[i] = nbr_idx[i, choice]
            prev_s = self.s[best[i]]

        return self._refine(xy, best)

    def project(
        self,
        xy: np.ndarray,
        s_prior: np.ndarray | None = None,
        k: int = 24,
        prior_tol: float = 120.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised projection to ``(arc_length_m, signed_lateral_m)`` using optional prior ``s``."""
        dists, nbr_idx = self.tree.query(xy, k=k)

        if s_prior is None:
            best = nbr_idx[:, 0]
        else:
            lap_len = self.length
            circ_diff = np.abs(
                ((self.s[nbr_idx] - s_prior[:, None]) + lap_len / 2.0) % lap_len - lap_len / 2.0
            )
            masked_dist = np.where((circ_diff < prior_tol) & (dists < 60.0), dists, np.inf)
            best_col = np.argmin(masked_dist, axis=1)
            rows = np.arange(len(best_col))
            best = np.where(np.isfinite(masked_dist[rows, best_col]), nbr_idx[rows, best_col], nbr_idx[:, 0])

        return self._refine(xy, best)


def build_refpath(ref_tel: pd.DataFrame, smooth_m: float = 3.0) -> RefPath:
    """Build a 1 m closed ``RefPath`` from the fastest qualifying lap telemetry."""
    fastest_lap = ref_tel.sort_values("LapTime").iloc[0]
    lap_df = ref_tel[
        (ref_tel["Driver"] == fastest_lap["Driver"]) & (ref_tel["LapNumber"] == fastest_lap["LapNumber"])
    ]
    lap_df = lap_df.sort_values("SessionTime").drop_duplicates("SessionTime")

    pos_mask, _ = position_rows(lap_df)
    raw_xy = lap_df.loc[pos_mask, ["X", "Y"]].to_numpy() / 10.0

    # Remove near-duplicate consecutive points and close the loop.
    cum_dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw_xy, axis=0), axis=1))]
    keep = np.r_[True, np.diff(cum_dist) > 0.05]
    raw_xy, cum_dist = raw_xy[keep], cum_dist[keep]

    closing_gap = np.linalg.norm(raw_xy[-1] - raw_xy[0])
    closed_xy = np.vstack([raw_xy, raw_xy[:1]])
    closed_dist = np.r_[cum_dist, cum_dist[-1] + closing_gap]

    # Resample at 1 m spacing and apply wrap-around Gaussian smoothing.
    s_grid = np.arange(0.0, closed_dist[-1], 1.0)
    x_smooth = gaussian_filter1d(np.interp(s_grid, closed_dist, closed_xy[:, 0]), smooth_m, mode="wrap")
    y_smooth = gaussian_filter1d(np.interp(s_grid, closed_dist, closed_xy[:, 1]), smooth_m, mode="wrap")
    xy_smooth = np.c_[x_smooth, y_smooth]

    # Re-parameterise strictly by post-smoothing arc length.
    closed_smooth = np.vstack([xy_smooth, xy_smooth[:1]])
    cum_s2 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed_smooth, axis=0), axis=1))]
    lap_len = float(cum_s2[-1])
    s_final = np.arange(0.0, lap_len, 1.0)
    xy = np.c_[
        np.interp(s_final, cum_s2, np.r_[xy_smooth[:, 0], xy_smooth[0, 0]]),
        np.interp(s_final, cum_s2, np.r_[xy_smooth[:, 1], xy_smooth[0, 1]]),
    ]

    # Unit tangents and smoothed signed curvature (rad / m).
    tangents = np.gradient(xy, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    headings = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
    curvature = gaussian_filter1d(np.gradient(headings), 8.0, mode="wrap")

    # Map the qualifying lap's speed and braking profile onto the 1 m grid.
    tree = cKDTree(xy)
    tmp_path = RefPath(xy, s_final, lap_len, tangents, curvature, np.zeros(len(s_final)), np.zeros(len(s_final), bool), tree)
    all_xy = lap_df[["X", "Y"]].to_numpy() / 10.0
    max_dist = max(float(lap_df["Distance"].max()), 1.0)
    dist_scale = lap_len / max_dist

    proj_s, _ = tmp_path.project(all_xy, s_prior=lap_df["Distance"].to_numpy() * dist_scale)
    order = np.argsort(proj_s)
    v_ref_raw = np.interp(s_final, proj_s[order], lap_df["Speed"].to_numpy()[order] / 3.6, period=lap_len)
    brake_ref = np.interp(s_final, proj_s[order], lap_df["Brake"].to_numpy()[order].astype(float), period=lap_len) > 0.5

    return RefPath(
        xy=xy,
        s=s_final,
        length=lap_len,
        tangent=tangents,
        curvature=curvature,
        v_ref=gaussian_filter1d(v_ref_raw, 3.0, mode="wrap"),
        brake_ref=brake_ref,
        tree=tree,
        dist_scale=dist_scale,
    )


# ---------------------------------------------------------------------------
# Rigid / similarity alignment (ICP) to TUMFTM circuit centre lines
# ---------------------------------------------------------------------------

def _kabsch(points_p: np.ndarray, points_q: np.ndarray, reflect: bool, scale: bool):
    """Closed-form 2-D Kabsch / Umeyama alignment solving ``c * R @ p + t ~= q``."""
    mean_p, mean_q = points_p.mean(axis=0), points_q.mean(axis=0)
    centered_p, centered_q = points_p - mean_p, points_q - mean_q

    cov = centered_p.T @ centered_q
    u_mat, singular_vals, vt_mat = np.linalg.svd(cov)

    diag = np.eye(2)
    if not reflect and np.linalg.det(vt_mat.T @ u_mat.T) < 0:
        diag[1, 1] = -1.0

    rot = vt_mat.T @ diag @ u_mat.T
    denom = float((centered_p**2).sum())
    scale_c = (singular_vals * np.diag(diag)).sum() / denom if (scale and denom > 1e-12) else 1.0
    trans = mean_q - scale_c * (rot @ mean_p)
    return rot, scale_c, trans


def icp_align(src: np.ndarray, dst: np.ndarray, iters: int = 60, scale: bool = True) -> dict:
    """Multi-start 2-D similarity ICP aligning ``src`` onto ``dst`` (trying reflections too)."""
    tree = cKDTree(dst)
    best: dict | None = None

    for reflect in (False, True):
        for angle_rad in np.deg2rad(np.arange(0, 360, 30)):
            rot_init = np.array([[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]])
            if reflect:
                rot_init = rot_init @ np.diag([1.0, -1.0])

            cur_xy = (src - src.mean(axis=0)) @ rot_init.T + dst.mean(axis=0)
            rot_tot = rot_init
            scale_tot = 1.0
            trans_tot = dst.mean(axis=0) - rot_init @ src.mean(axis=0)

            for _ in range(iters):
                dists, nbrs = tree.query(cur_xy)
                inliers = dists <= np.quantile(dists, 0.9)
                rot_step, scale_step, trans_step = _kabsch(cur_xy[inliers], dst[nbrs[inliers]], reflect=False, scale=scale)
                cur_xy = scale_step * cur_xy @ rot_step.T + trans_step
                rot_tot = rot_step @ rot_tot
                scale_tot = scale_step * scale_tot
                trans_tot = scale_step * (rot_step @ trans_tot) + trans_step

            final_dists, _ = tree.query(cur_xy)
            rmse = float(np.sqrt(np.mean(np.minimum(final_dists, 50.0) ** 2)))
            if best is None or rmse < best["rmse"]:
                best = {
                    "R": rot_tot,
                    "c": scale_tot,
                    "t": trans_tot,
                    "rmse": rmse,
                    "reflect": reflect,
                    "median_err": float(np.median(final_dists)),
                    "p95_err": float(np.quantile(final_dists, 0.95)),
                }

    return best


def apply_sim(transform: dict, xy: np.ndarray) -> np.ndarray:
    """Apply a similarity transform dictionary from ``icp_align`` to 2-D points."""
    return transform["c"] * xy @ transform["R"].T + transform["t"]


def tumftm_path(df: pd.DataFrame) -> dict:
    """Resample a TUMFTM track table onto a 1 m closed polyline with edges and tangents."""
    pts = df[["x_m", "y_m"]].to_numpy()
    pts = np.vstack([pts, pts[:1]])
    cum_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    lap_len = float(cum_s[-1])
    s_grid = np.arange(0.0, lap_len, 1.0)

    xy = np.c_[np.interp(s_grid, cum_s, pts[:, 0]), np.interp(s_grid, cum_s, pts[:, 1])]
    w_right = np.interp(s_grid, cum_s, np.r_[df["w_right"].to_numpy(), df["w_right"].iloc[0]])
    w_left = np.interp(s_grid, cum_s, np.r_[df["w_left"].to_numpy(), df["w_left"].iloc[0]])

    tangents = np.gradient(xy, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    return {
        "xy": xy,
        "s": s_grid,
        "L": lap_len,
        "w_right": w_right,
        "w_left": w_left,
        "tangent": tangents,
        "tree": cKDTree(xy),
    }


def lateral_to_tumftm(track_poly: dict, xy: np.ndarray):
    """Return ``(signed_lateral_m, w_left, w_right, arc_s)`` relative to TUMFTM centre line."""
    _, nearest = track_poly["tree"].query(xy)
    tangents = track_poly["tangent"][nearest]
    rel = xy - track_poly["xy"][nearest]
    signed_lat = tangents[:, 0] * rel[:, 1] - tangents[:, 1] * rel[:, 0]
    return signed_lat, track_poly["w_left"][nearest], track_poly["w_right"][nearest], track_poly["s"][nearest]
