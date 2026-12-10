"""``ensure_action_readout_ready`` closes an inherited non-action episode only.

Regression for the 2026-12-10 QA finding: the shipped base checkpoint persisted a
mid-episode predictive (generation) readout; the first action-readout call then
raised "readout changed inside an active dynamics episode", which the hosting API
surfaced as a 503. The hosting runtime now calls this before serving and before
workbench execution.
"""

from __future__ import annotations

from taiji import Taiji, TaijiConfig


def _model() -> Taiji:
    return Taiji(
        TaijiConfig(
            region_sizes=(64, 48),
            synapse_fan_in=16,
            motor_fan_in=48,
            seed=11,
        )
    )


def test_idle_action_model_needs_no_reset() -> None:
    model = _model()

    assert model._state.readout_kind == "action"
    assert model.ensure_action_readout_ready() is False


def test_open_predictive_episode_is_closed_for_action_entry() -> None:
    model = _model()
    model.observe(model.config.boundary_symbol, learn=False, readout="predictive")
    model.observe(int(b"a"[0]), learn=False, readout="predictive")
    assert model._state.readout_kind == "predictive"
    assert model._state.last_symbol is not None

    assert model.ensure_action_readout_ready() is True
    assert model._state.readout_kind == "action"
    assert model._state.last_symbol is None

    # Idempotent: a second call has nothing left to normalise.
    assert model.ensure_action_readout_ready() is False


def test_a_closed_predictive_episode_without_live_symbol_is_left_alone() -> None:
    model = _model()
    state = model._state.clone()
    state.readout_kind = "predictive"
    state.last_symbol = None
    state.pending_experience = None
    model.restore_dynamics(state)

    assert model._state.readout_kind == "predictive"
    assert model.ensure_action_readout_ready() is False
    assert model._state.readout_kind == "predictive"
