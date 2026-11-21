import sys, json
from src.config import PILOT_EVENTS
from src.data import sources as S
from scripts.ingest_pilot import quali_reference
ev = PILOT_EVENTS[int(sys.argv[1])]
print(json.dumps(S.load_tif1_session(ev, "R", telemetry=True), default=str)[:300])
print(quali_reference(ev))
