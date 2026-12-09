# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Report completed event measurements without changing legacy occurrence displays."""

import copy
import json

from isaaclab_arena.evaluation.report_data import EpisodeIdentity, EpisodeSummary
from isaaclab_arena.visualization.report import build_report
from isaaclab_arena.visualization.report_render import _render_tracked_event_occurrences


def test_event_measurements_render_inside_occurrences_and_escape_values(tmp_path):
    run = tmp_path / "observations"
    run.mkdir()
    record = {
        "env_id": 0,
        "episode_in_env": 0,
        "success": False,
        "progress": {
            "tracked_event_names": ["arrival<script>", "never_seen"],
            "tracked_events": [
                {
                    "name": "arrival<script>",
                    "step": 4,
                    "details": {"height_m": 0.3, "note<img>": "<script>alert(1)</script>"},
                },
                {"name": "arrival<script>", "step": 9, "details": {"height_m": 0.7}},
            ],
        },
    }
    (run / "episode_results_rebuild0.jsonl").write_text(json.dumps(record) + "\n")
    build_report(tmp_path)
    pages = list((tmp_path / "report").glob("job_*.html"))
    assert len(pages) == 1
    text = pages[0].read_text()
    section = text.split("<summary>Tracked occurrences</summary>", 1)[1].split("</details>", 1)[0]
    assert "Event measurements" in section
    assert "arrival&lt;script&gt; (2)" in section
    assert "never_seen (0)" in section
    assert "<td>4</td><td>height_m</td><td>0.3</td>" in section
    assert "<td>9</td><td>height_m</td><td>0.7</td>" in section
    assert "note&lt;img&gt;" in section
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in section
    assert "arrival<script>" not in text
    assert "<script>alert(1)</script>" not in text


def test_event_measurements_stay_separate_from_completion_sequences(tmp_path):
    run = tmp_path / "observations_pi0"
    run.mkdir()
    transitions = [
        ("left", 0, "lift", 4),
        ("right", 0, "grasp", 4),
        ("left", 1, "place", 7),
    ]
    record = {
        "env_id": 0,
        "episode_in_env": 0,
        "success": False,
        "progress": {
            "criteria_by_name": {
                "reach": {
                    "score": 0.75,
                    "is_complete": False,
                    "total_sequences": 2,
                    "active_predicates": {"left": None, "right": "release"},
                },
            },
            "events": [
                {
                    "criteria_name": "reach",
                    "sequence_name": sequence,
                    "predicate_index": index,
                    "predicate_name": predicate,
                    "step": step,
                }
                for sequence, index, predicate, step in transitions
            ],
            "tracked_event_names": ["lift_sample"],
            "tracked_events": [{"name": "lift_sample", "step": 4, "details": {"height_m": 0.375}}],
        },
    }
    (run / "episode_results_rebuild0.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    build_report(tmp_path, policy_suffixes=("pi0",))

    task_page = (tmp_path / "report" / "task_observations.html").read_text(encoding="utf-8")
    left_progress = task_page.split("<h3>reach/left</h3>", 1)[1].split('<p class="note">', 1)[0]
    right_progress = task_page.split("<h3>reach/right</h3>", 1)[1].split('<p class="note">', 1)[0]
    assert '<span class="name">lift</span><span class="value">1 &middot; 100%</span>' in left_progress
    assert '<span class="name">place</span><span class="value">1 &middot; 100%</span>' in left_progress
    assert '<span class="name">grasp</span><span class="value">1 &middot; 100%</span>' in right_progress
    assert "grasp" not in left_progress
    assert "lift" not in right_progress and "place" not in right_progress

    run_page = (tmp_path / "report" / "job_observations_pi0.html").read_text(encoding="utf-8")
    before, tracked_section = run_page.split("<summary>Tracked occurrences</summary>", 1)
    occurrences, after = tracked_section.split("</details>", 1)
    measurement_row = "<tr><td>lift_sample</td><td>4</td><td>height_m</td><td>0.375</td></tr>"
    assert occurrences.count(measurement_row) == 1
    assert "height_m" not in task_page + before + after


def test_empty_or_missing_details_preserve_legacy_occurrence_html():
    episode = EpisodeSummary(
        identity=EpisodeIdentity("episode_results_rebuild0.jsonl", 0, 0, 0),
        episode_index=0,
        video_by_camera={"wrist_cam": "episode.mp4"},
        record={
            "episode_length": 20,
            "progress": {
                "tracked_event_names": ["arrival", "never_seen"],
                "tracked_events": [{"name": "arrival", "step": 4}],
                "control_step_dt": 0.02,
            },
        },
    )
    baseline = _render_tracked_event_occurrences(episode)
    assert "Event measurements" not in baseline
    assert 'data-seek-time="0.06"' in baseline
    assert "step 4 (0.080 s)" in baseline
    assert "never_seen (0)" in baseline
    for details in ({}, None, [], "invalid"):
        changed = copy.deepcopy(episode)
        changed.record["progress"]["tracked_events"][0]["details"] = details
        assert _render_tracked_event_occurrences(changed) == baseline


def test_measurements_use_stable_json_and_the_timeline_step_parser():
    episode = EpisodeSummary(
        identity=EpisodeIdentity("episode_results_rebuild0.jsonl", 0, 0, 0),
        episode_index=0,
        video_by_camera={},
        record={
            "progress": {
                "tracked_events": [
                    {"name": "arrival", "step": "4", "details": {"z": {"b": 2, "a": 1}, "a": [True, None]}}
                ]
            }
        },
    )
    baseline = _render_tracked_event_occurrences(episode)
    assert "<td>4</td><td>a</td><td>[true, null]</td>" in baseline
    assert "{&quot;a&quot;: 1, &quot;b&quot;: 2}" in baseline
    changed = copy.deepcopy(episode)
    changed.record["progress"]["tracked_events"][0]["details"] = {"a": [True, None], "z": {"a": 1, "b": 2}}
    assert _render_tracked_event_occurrences(changed) == baseline
