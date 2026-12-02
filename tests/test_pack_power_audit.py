import numpy as np
import pandas as pd
import pytest

from scripts.audit_pack_power import clustered_se, pack_episodes, two_hop_flags


def test_two_hop_flags_follow_the_chain_at_the_same_anchor():
    # chain at k0=10: A leads B leads C; at k0=14 only A leads B
    meta = pd.DataFrame({"race_id": ["r"] * 3, "k0": [10, 10, 14],
                         "leader_id": ["A", "B", "A"], "follower_id": ["B", "C", "B"]})
    behind, ahead = two_hop_flags(meta)
    assert behind.tolist() == [True, False, False]     # C is behind the follower of pair A-B
    assert ahead.tolist() == [False, True, False]      # A is ahead of the leader of pair B-C


def test_pack_episodes_split_after_five_seconds_and_clustered_se_exceeds_iid():
    meta = pd.DataFrame({"race_id": ["r"] * 4, "pack_key": ["A+B+C"] * 4, "t0": [0.0, 1.0, 8.0, 9.0]})
    assert pack_episodes(meta) == 2
    rng = np.random.default_rng(0)
    races = np.repeat(np.arange(10), 200)
    d = rng.standard_normal(2000) + np.repeat(rng.standard_normal(10), 200)   # shared race effect
    assert clustered_se(d, races) > 3 * d.std(ddof=1) / np.sqrt(len(d))


def test_the_locked_split_is_refused(monkeypatch):
    import scripts.audit_pack_power as A
    monkeypatch.setattr("sys.argv", ["x", "--split", "test=/nonexistent", "--out", "/nonexistent/o.json"])
    with pytest.raises(SystemExit):
        A.main()
