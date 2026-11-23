import numpy as np
import pandas as pd

from scripts.run_stage4_smoke_train import labels_from_joint, labels_from_windows
from src.config import DT


def test_joint_outcomes_match_both_directions_and_batch_shapes():
    time = np.arange(1, 31) * DT
    leader = np.tile(50 * time, (4, 1))
    follower = np.array([50, 55, 51, 49])[:, None] * time
    pre = np.zeros((4, 2, 15, 2))
    pre[:, 0, :, 0] = 15 + 50 * np.arange(-14, 1) * DT
    pre[:, 1, -1, 1] = 50
    data = {"pre": pre, "pre_riv": np.zeros_like(pre), "meta": pd.DataFrame({"tau0": [0.3] * 4})}
    for ego, rival, direction in [(leader, follower, "F2L"), (follower, leader, "L2F")]:
        true = labels_from_windows(ego, rival, data, np.arange(4), direction)
        sampled = labels_from_windows(np.stack([ego, ego], axis=1), np.stack([rival, rival], axis=1),
                                      data, np.arange(4), direction)
        np.testing.assert_array_equal(true, [0, 1, 2, 3])
        np.testing.assert_array_equal(sampled, np.repeat(true[:, None], 2, axis=1))


def test_legacy_joint_outcomes_keep_one_label_per_window():
    trajectory = np.array([[4.0, 8.0, 12.0, 16.0], [4.0, 8.0, 12.0, 16.0]])
    labels = labels_from_joint(trajectory, trajectory, [5.0, 7.0], [15.0, 15.0])
    np.testing.assert_array_equal(labels, [0, 0])
