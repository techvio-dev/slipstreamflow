import json

from src import config


def test_transfer_events_keeps_completed_rounds_and_leaves_full_schedule_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE", tmp_path)
    rec = {"cutoff": "2026-06-01",
           "rounds": [{"year": 2026, "gp": "Australian Grand Prix", "round": 1, "date": "2026-03-08"},
                      {"year": 2026, "gp": "Abu Dhabi Grand Prix", "round": 23, "date": "2026-12-06"}]}
    (tmp_path / "transfer_schedule_2026.json").write_text(json.dumps(rec))
    (tmp_path / "full_schedule.json").write_text(json.dumps(
        [{"year": 2023, "gp": "Bahrain Grand Prix", "round": 1}, {"year": 2025, "gp": "Bahrain Grand Prix", "round": 4}]))
    evs = config.events("transfer2026")
    assert [(e.race_id, e.split) for e in evs] == [("2026_Australian", "transfer2026")]
    assert [(e.year, e.split) for e in config.events("full")] == [(2023, "train"), (2025, "test")]
