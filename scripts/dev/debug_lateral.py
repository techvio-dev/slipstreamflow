import traceback, sys
from src.config import PILOT_EVENTS
from src.data.race_grid import build_race_grid
from src.audit.lateral import lateral_audit
ev = PILOT_EVENTS[int(sys.argv[1])]
G = build_race_grid(ev, "fused")
try:
    print(lateral_audit(ev, G)[0])
except Exception:
    traceback.print_exc()
