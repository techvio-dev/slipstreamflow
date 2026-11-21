"""Quick Step-0 gap audit for any race id (data-quality check across seasons)."""
import sys, json
from src.config import Event
from src.data.race_grid import build_race_grid
from src.data.sources import read_session
from src.audit.measurement import gap_audit, resolvability
from src.data.encounters import extract
year, gp = int(sys.argv[1]), sys.argv[2]
ev = Event(year, gp, "", None, "train")
G = build_race_grid(ev, "fused", force=True)
laps = read_session(ev, "R")["laps"]
Gc = dict(G); Gc.update({"S": G["S_c"], "v": G["v_c"], "valid": G["valid_c"]})
out = {"race": ev.race_id, "pos_interpolated": G["pos_interpolated"], "ref_source": G["ref_source"]}
for nm, g in (("fused", G), ("causal", Gc)):
    _, s = gap_audit(laps, g)
    out[nm] = {k: round(s["resid_s"].get(k, float("nan")), 4) for k in ("n", "mad_sigma", "median")}
P, rs = resolvability(laps, G, 2 * out["fused"]["mad_sigma"] * 70)
out["passes"], out["clean"] = rs.get("passes"), round(rs.get("clean_frac", float("nan")), 2)
W = extract(G)
out["windows"], out["battles"] = int(W["future_ok"].sum()), int(W["battle_id"].nunique())
print(json.dumps(out))
