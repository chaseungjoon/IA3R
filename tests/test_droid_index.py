"""Scenario-A selection rule and LeRobot → DROID Raw resolution."""

import numpy as np

from ia3r import droid_index as di


def test_scenario_a_rule_keeps_tool_holders_and_excludes_dish_racks():
    assert di.is_scenario_a(0, "Remove the wooden spatula from the holder and place it inside the pot")
    assert di.is_scenario_a(0, "Take one fork out of the cutlery holder and put it on the counter.")
    assert di.is_scenario_a(0, "Remove the longest red wrench from the holder and place it on the table")
    assert not di.is_scenario_a(0, "Remove the spoon from the dish rack and put it on the table")
    assert not di.is_scenario_a(0, "Put the spatula in the utensil holder")
    assert di.is_scenario_a(22659, "Unhang the spanner from the tool holder and put it on the table")


def test_resolve_uses_length_and_leaves_contested_or_missing_episodes_unresolved():
    root = di.RAW_ROOT
    raw = di.raw_episode_index([f"{root}IRIS/success/d/a/metadata_A.json", f"{root}IRIS/success/d/b/metadata_B.json",
                                f"{root}IRIS/success/d/c/metadata_C.json"])
    tasks = {0: "Remove a fork from the cutlery holder.", 1: "Take the fork from the rack", 2: "Take the spoon"}
    by_text = di.annotation_index({"A": {"t1": "remove a fork from the cutlery holder"},
                                   "B": {"t1": "Remove a fork from the cutlery holder", "t2": ""},
                                   "C": {"t1": "take the fork from the rack"},
                                   "X": {"t1": "take the fork from the rack"},
                                   "Y": {"t1": "take the spoon"}})
    lengths = {"A": 150, "B": 200, "C": 216}
    episodes = [dict(episode_index=1, length=199, task_index=0), dict(episode_index=2, length=215, task_index=1),
                dict(episode_index=3, length=215, task_index=1), dict(episode_index=4, length=10, task_index=2)]
    rows = {r["episode_index"]: r for r in di.resolve(episodes, tasks, by_text, raw, lengths)}
    assert rows[1]["status"] == "resolved" and rows[1]["raw_path"] == "IRIS/success/d/b"
    # Two equal-length episodes of the same task compete for the one released candidate.
    assert rows[2]["status"] == rows[3]["status"] == "ambiguous" and rows[2]["length_matches"] == ["C"]
    assert rows[4]["status"] == "not_in_raw_release" and rows[4]["candidates"] == {"Y": None}


def test_same_trajectory_compares_leading_raw_states():
    raw = np.random.default_rng(0).normal(size=(11, 7))
    lerobot = np.column_stack((raw[:10, :6], np.zeros(10), raw[:10, 6]))
    assert di.same_trajectory(lerobot, raw)
    assert not di.same_trajectory(lerobot, raw[1:])
    assert di.lerobot_files(7018)[0] == "data/chunk-007/episode_007018.parquet"
