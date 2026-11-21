"""Prefix-only encounter extraction, battle grouping, packs and outcome labels.

Leakage rules (enforced here):
* selection uses ONLY causal channels (suffix ``_c``) and observations at times <= t0;
* future quantities (labels, censoring flags) use the smoothed grid and never feed back
  into selection;
* battle ids use the whole timeline but only for grouping/splitting, never selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BATTLE_BRIDGE, DT, FUTURE_STEPS, PREFIX_STEPS, TAU_MAX, TAU_PACK, WINDOW_STRIDE
from src.data.progress import inverse_time

CLASSES = ("NO_CHANGE", "OVERTAKE_COMPLETED", "GAP_CLOSED_HOLD", "DROPPED_BACK")
DELTA_TAU = 0.10   # s, change in time gap that counts as closing / dropping back
SUSTAIN = 4        # steps (~1.07 s) the reversed order must hold at the end of the window


def _rolling_all(m: np.ndarray, w: int) -> np.ndarray:
    """r[..., k] = all(m[..., k-w+1 : k+1])  (False for k < w-1)."""
    c = np.cumsum(np.concatenate([np.zeros(m.shape[:-1] + (1,)), (~m).astype(np.int32)], -1), -1)
    out = np.zeros_like(m)
    out[..., w - 1:] = (c[..., w:] - c[..., :-w]) == 0
    return out


def _ahead_and_tau(S: np.ndarray, t: np.ndarray, ok: np.ndarray):
    """Car immediately ahead (by progress) and time gap to it, per driver and step."""
    n, T = S.shape
    Sx = np.where(ok & np.isfinite(S), S, -np.inf)
    order = np.argsort(-Sx, axis=0)
    rank = np.empty_like(order)
    rank[order, np.arange(T)[None, :]] = np.arange(n)[:, None]
    ahead = np.full((n, T), -1, np.int64)
    prev = order[:-1]
    nxt = order[1:]
    valid_pair = np.isfinite(Sx[prev, np.arange(T)]) & np.isfinite(Sx[nxt, np.arange(T)])
    ahead[nxt[valid_pair], np.nonzero(valid_pair)[1]] = prev[valid_pair]
    tau = np.full((n, T), np.nan)
    for a in range(n):
        ii, kk = np.nonzero(ahead == a)
        if len(ii):
            tau[ii, kk] = t[kk] - inverse_time(np.where(ok[a], S[a], np.nan), t, S[ii, kk])
    return ahead, tau, rank


def pair_tau(Sa, Sb, t):
    """Signed time gap between a and b over the race (+ when a is ahead)."""
    tb = t - inverse_time(Sa, t, Sb)   # b behind a: time since a was at b's position
    ta = t - inverse_time(Sb, t, Sa)
    return np.where(Sa >= Sb, tb, -ta)


def extract(G: dict) -> pd.DataFrame:
    t = G["t"]
    n, T = G["S"].shape
    green = (G["status"] == "1")
    elig_c = G["valid_c"] & ~G["in_pit"] & green[None, :] & (G["lap"] >= 2)
    elig_f = G["valid"] & ~G["in_pit"] & green[None, :] & (G["lap"] >= 2)
    pre_ok = _rolling_all(elig_c, PREFIX_STEPS)
    ahead, tau, rank = _ahead_and_tau(G["S_c"], t, elig_c)
    L = G["ref"]["L"]
    anchors = np.arange(PREFIX_STEPS - 1, T - 1, WINDOW_STRIDE)
    rows = []
    for k0 in anchors:
        for f in range(n):
            l = ahead[f, k0]
            if l < 0 or not (pre_ok[f, k0] and pre_ok[l, k0]):
                continue
            tau0 = tau[f, k0]
            if not (0 < tau0 <= TAU_MAX):
                continue
            rows.append((k0, l, f, tau0))
    if not rows:
        return pd.DataFrame()
    W = pd.DataFrame(rows, columns=["k0", "leader", "follower", "tau0"])
    k0, l, f = W["k0"].to_numpy(), W["leader"].to_numpy(), W["follower"].to_numpy()
    Sc, vc = G["S_c"], G["v_c"]
    W["t0"] = t[k0]
    W["ds0"] = Sc[l, k0] - Sc[f, k0]
    W["v_f0"] = vc[f, k0]
    W["closing0"] = vc[f, k0] - vc[l, k0]          # >0 follower faster
    W["lap"] = G["lap"][f, k0]
    W["s_phase"] = (Sc[f, k0] % L) / L
    W["race_pos_f"] = rank[f, k0] + 1
    # ---------------- future (smoothed grid), labels and censoring --------------
    kend = k0 + FUTURE_STEPS
    in_range = kend < T
    fut_ok = np.zeros(len(W), bool)
    lab = np.full(len(W), -1)
    tau_end = np.full(len(W), np.nan)
    S = G["S"]
    for i in np.flatnonzero(in_range):
        a, b, k = l[i], f[i], k0[i]
        seg = slice(k + 1, k + FUTURE_STEPS + 1)
        ok = elig_f[a, seg].all() and elig_f[b, seg].all()
        fut_ok[i] = ok
        ds = S[a, k: k + FUTURE_STEPS + 1] - S[b, k: k + FUTURE_STEPS + 1]
        if not np.isfinite(ds).all():
            fut_ok[i] = False
            continue
        if (ds[-SUSTAIN:] < 0).all():
            lab[i] = 1
            continue
        if ds[-1] <= 0:
            lab[i] = 2
            continue
        te = t[kend[i]] - inverse_time(S[a], t, np.array([S[b, kend[i]]]))[0]
        tau_end[i] = te
        t0s = t[k] - inverse_time(S[a], t, np.array([S[b, k]]))[0]   # same estimator as te
        if te <= t0s - DELTA_TAU:
            lab[i] = 2
        elif te >= t0s + DELTA_TAU:
            lab[i] = 3
        else:
            lab[i] = 0
    W["future_ok"] = fut_ok & in_range
    W["label"] = np.where(W["future_ok"], lab, -1)
    W["tau_end"] = tau_end
    # ---------------- battles: unordered pair episodes (grouping only) ----------
    W["pair"] = [f"{min(G['drivers'][a], G['drivers'][b])}-{max(G['drivers'][a], G['drivers'][b])}"
                 for a, b in zip(l, f)]
    W["battle_id"] = ""
    di = {d: i for i, d in enumerate(G["drivers"])}
    for pair, idx in W.groupby("pair").groups.items():
        a, b = (di[x] for x in pair.split("-"))
        pt = np.abs(pair_tau(np.where(G["valid"][a], S[a], np.nan), np.where(G["valid"][b], S[b], np.nan), t))
        close = np.isfinite(pt) & (pt <= 2.0)
        # bridge short interruptions
        ep = np.cumsum(np.r_[1, np.diff(close.astype(int)) == 1]) * close
        kk = np.flatnonzero(close)
        if len(kk):
            brk = np.r_[True, np.diff(kk) * DT > BATTLE_BRIDGE]
            epi = np.cumsum(brk)
            lut = np.zeros(T, int)
            lut[kk] = epi
            # anchors falling in a gap get the previous episode
            lut = np.maximum.accumulate(lut)
            W.loc[idx, "battle_id"] = [f"{G['race_id']}|{pair}|{lut[k]}" for k in W.loc[idx, "k0"]]
        del ep
    # ---------------- packs at anchor (causal chain of tau <= TAU_PACK) ---------
    pack_size = np.ones(len(W), int)
    pack_key = [""] * len(W)
    for i, (k, b) in enumerate(zip(k0, f)):
        # walk ahead and behind from follower
        mem = [b]
        x = b
        while ahead[x, k] >= 0 and 0 < tau[x, k] <= TAU_PACK and len(mem) < 8:
            x = ahead[x, k]
            mem.append(x)
        # cars behind the follower
        behind = np.flatnonzero(ahead[:, k] == b)
        y = b
        while len(behind) and 0 < tau[behind[0], k] <= TAU_PACK and len(mem) < 8:
            y = behind[0]
            mem.append(y)
            behind = np.flatnonzero(ahead[:, k] == y)
        pack_size[i] = len(mem)
        pack_key[i] = "+".join(sorted(G["drivers"][m] for m in mem))
    W["pack_size"] = pack_size
    W["pack_key"] = pack_key
    # ---------------- ghost car: same-lap car 4-15 s ahead of the leader ---------
    gh = np.full(len(W), -1)
    for i, (k, a) in enumerate(zip(k0, l)):
        x, acc = a, 0.0
        for _ in range(8):
            y = ahead[x, k]
            if y < 0 or not np.isfinite(tau[x, k]):
                break
            acc += tau[x, k]
            x = y
            if 4.0 <= acc <= 15.0 and pre_ok[x, k]:
                gh[i] = x
                break
            if acc > 15.0:
                break
    W["ghost"] = gh
    W["leader_id"] = [G["drivers"][a] for a in l]
    W["follower_id"] = [G["drivers"][b] for b in f]
    W["race_id"] = G["race_id"]
    W["split"] = G["split"]
    return W


def label_name(x: int) -> str:
    return CLASSES[x] if x >= 0 else "CENSORED"
