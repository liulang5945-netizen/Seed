from __future__ import annotations

from scripts.training import eval_taiji_interaction_groups as groups
from scripts.training.eval_taiji_interaction_groups import (
    PROJECT_ROOT,
    _run_workbench_episode,
    build_workbench_corpus,
    evaluate_workbench,
)
from taiji.perception import LearnedPerception


def test_workbench_corpus_uses_native_evidence_and_replays_exactly() -> None:
    corpus, records = build_workbench_corpus()

    assert len(corpus.train) == 8
    assert len(corpus.holdout) == 8
    assert all(record["replay_equal"] for record in records)
    assert all(record["native_checkpoint_format"] == "taiji-native-v1" for record in records)
    assert all(record["native_world_event_count"] > 0 for record in records)
    assert all(
        action["selected_candidate_id"]
        for record in records
        for action in record["workbench_outcome"]["raw_actions"]
    )
    assert any(
        record["workbench_outcome"]["recovery"]
        and record["workbench_outcome"]["recovery"]["success"]
        for record in records
    )


def test_workbench_gate_requires_world_selection_recovery_and_replay() -> None:
    report = evaluate_workbench()

    assert report["input"]["workbench_contract"] == "seed-workbench-contract-v1"
    assert report["input"]["semantic_role_labels"] == 0
    assert report["metrics"]["workbench_checkpoint_replay"] is True
    assert report["metrics"]["workbench_world_evidence"] is True
    assert report["metrics"]["workbench_executive_selection"] is True
    assert report["metrics"]["workbench_recovery_trace"] is True
    assert report["metrics"]["gate_passed"] is True


def test_workbench_action_cost_is_stated_not_perceived(monkeypatch) -> None:
    """One executed action costs one unit, whatever its percept span.

    The native tick span is the length of the current assembly, and an assembly
    closes on a sensation that hashes the tool's whole result, so the span moves
    with the checkout's contents and with the platform. Evidence costs are stated
    instead, which keeps every downstream budget comparison off that knife edge.
    """
    spans: list[int] = []
    signal = LearnedPerception._predictive_signal
    project = groups.project_native_adapter_episode

    def never_closes(self, *args, **kwargs):
        prediction_error, surprise, change, boundary_score, _ = signal(self, *args, **kwargs)
        return prediction_error, surprise, change, boundary_score, False

    def record_spans(adapter, **kwargs):
        state = adapter.cognitive_snapshot()
        spans.extend(int(event.end_tick) - int(event.start_tick) + 1 for event in state.events)
        return project(adapter, **kwargs)

    monkeypatch.setattr(LearnedPerception, "_predictive_signal", never_closes)
    monkeypatch.setattr(groups, "project_native_adapter_episode", record_spans)
    episode, record = _run_workbench_episode(
        workspace=PROJECT_ROOT,
        split="train",
        context_label="stated-cost",
        cell_label="pair",
        actions=(
            ("workspace.list", {"path": "."}),
            ("workspace.search", {"query": "taiji", "path": "."}),
        ),
        reward=1.0,
    )

    # The probe must stay live: with no boundary the native events really stretch.
    assert max(spans) >= 2
    assert [event.resource_cost for event in episode.events] == [1.0, 1.0]
    assert record["replay_equal"] is True
