"""Seed product/runtime compatibility boundary hosting Taiji."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from taiji import (
    InputFrame,
    TaijiConsolidation,
    TaijiDecision,
    TaijiOutcome,
    TaijiState,
    TaijiStep,
    TSKV8Adapter,
    WorkbenchBoundaryAuthorization,
    WorkbenchTaskBoundary,
)
from taiji.native_runtime import TaijiNativeRuntime

# `taiji.v8` imports numpy at module scope (analytic_seed) and numpy ships in the
# `legacy` extra, so importing it here would break the no-legacy startup contract
# (`import api.app` must work without numpy). These names are only used inside
# `open_v8_session` / `open_v8_living_controller`; annotations stay lazy via
# `from __future__ import annotations`.
if TYPE_CHECKING:
    from taiji.v8 import V8LivingController, V8LivingControllerConfig, V8SubjectSession

from .config import SeedConfig


class Seed:
    """Product-facing runtime wrapper for the current Taiji kernel.

    The public class name and ``substrate`` attribute remain compatible with
    ``seed-native-v1`` checkpoints while Taiji Native Architecture v1 is
    introduced. Seed owns product lifecycle and serialization wrapping; Taiji
    owns perception, cognition, learning and action. No second cognitive
    algorithm may be hidden in this runtime boundary.
    """

    CHECKPOINT_FORMAT = "seed-native-v1"

    def __init__(
        self,
        config: SeedConfig | None = None,
        *,
        device: torch.device | str = "cpu",
        episode_id: str = "episode-0",
    ) -> None:
        self.config = config or SeedConfig()
        # ``substrate`` is a compatibility attribute.  The actual hosted
        # architecture is the Taiji v1 contract surface exposed by this
        # TSK-v8 adapter; old callers continue to see a Taiji instance.
        self.substrate = TSKV8Adapter(
            self.config.taiji,
            device=device,
            episode_id=episode_id,
        )

    @property
    def architecture(self) -> TSKV8Adapter:
        """The Taiji architecture hosted by Seed (legacy alias: substrate)."""

        return self.substrate

    @property
    def device(self) -> torch.device:
        return self.substrate.device

    @property
    def tick(self) -> int:
        return self.substrate.tick

    def snapshot(self) -> TaijiState:
        return self.substrate.snapshot()

    def reset_dynamics(self, *, episode_id: str | None = None) -> None:
        self.substrate.reset_dynamics(episode_id=episode_id)

    def observe(
        self,
        symbol: int,
        *,
        learn: bool = True,
        learn_motor: bool | None = None,
        readout: str = "action",
        use_memory: bool = True,
        use_identity: bool | None = None,
        _adaptive_residual_shadow: Any = None,
        _learn_adaptive_residual_shadow: bool = False,
        _adaptive_residual_shadow_freeze_parent: bool = True,
    ) -> TaijiStep:
        #: 影子参数只在给了影子时才转发：缺省时下面的调用与本格改动前逐字相同。
        #: 类型/组合校验不在这一层重做，仍由 ``Taiji.observe`` 自己响亮拒绝。
        shadow_kwargs: dict[str, Any] = {}
        if _adaptive_residual_shadow is not None:
            shadow_kwargs["_adaptive_residual_shadow"] = _adaptive_residual_shadow
            if _learn_adaptive_residual_shadow:
                shadow_kwargs["_learn_adaptive_residual_shadow"] = True
            if not _adaptive_residual_shadow_freeze_parent:
                shadow_kwargs["_adaptive_residual_shadow_freeze_parent"] = False
        return self.substrate.observe(
            symbol,
            learn=learn,
            learn_motor=learn_motor,
            readout=readout,
            use_memory=use_memory,
            use_identity=use_identity,
            **shadow_kwargs,
        )

    def act(
        self,
        available_actions: Sequence[int],
        *,
        sample: bool = True,
    ) -> TaijiDecision:
        return self.substrate.act(available_actions, sample=sample)

    def settle_action(
        self,
        reward: float,
        *,
        learn: bool = True,
        learn_memory: bool = True,
        provenance: str = "experienced",
    ) -> TaijiOutcome:
        return self.substrate.settle_action(
            reward,
            learn=learn,
            learn_memory=learn_memory,
            provenance=provenance,
        )

    def consolidate(
        self,
        *,
        cycles: int = 1,
        learn: bool = True,
    ) -> TaijiConsolidation:
        return self.substrate.consolidate(cycles=cycles, learn=learn)

    def learn_bytes(
        self,
        data: bytes,
        *,
        epochs: int = 1,
        include_boundary: bool = True,
        include_start_boundary: bool | None = None,
        include_end_boundary: bool | None = None,
        reset: bool = True,
        use_memory: bool = False,
    ) -> dict[str, float]:
        return self.substrate.learn_bytes(
            data,
            epochs=epochs,
            include_boundary=include_boundary,
            include_start_boundary=include_start_boundary,
            include_end_boundary=include_end_boundary,
            reset=reset,
            use_memory=use_memory,
        )

    def score_bytes(
        self,
        data: bytes,
        *,
        include_boundary: bool = True,
        use_memory: bool = False,
        boundary: WorkbenchTaskBoundary | Mapping[str, Any] | None = None,
        authorization: WorkbenchBoundaryAuthorization | None = None,
    ) -> dict[str, Any]:
        return self.substrate.score_bytes(
            data,
            include_boundary=include_boundary,
            use_memory=use_memory,
            boundary=boundary,
            authorization=authorization,
        )

    def generate(
        self,
        prompt: bytes,
        length: int,
        *,
        stop_at_boundary: bool = False,
        sample: bool = False,
        reset: bool = True,
        use_memory: bool = False,
    ) -> bytes:
        return self.substrate.generate(
            prompt,
            length,
            stop_at_boundary=stop_at_boundary,
            sample=sample,
            reset=reset,
            use_memory=use_memory,
        )

    def generate_input(
        self,
        frame: InputFrame,
        length: int,
        *,
        stop_at_boundary: bool = False,
        sample: bool = False,
        reset: bool = True,
        utf8_strict: bool = False,
        repetition_penalty: float = 0.0,
        repetition_window: int = 8,
    ) -> bytes:
        """Generate through the versioned Taiji client-input boundary."""

        return self.substrate.generate_input(
            frame,
            length,
            stop_at_boundary=stop_at_boundary,
            sample=sample,
            reset=reset,
            utf8_strict=utf8_strict,
            repetition_penalty=repetition_penalty,
            repetition_window=repetition_window,
        )

    def parameter_count(self, *, active_only: bool = True) -> int:
        return self.substrate.parameter_count(active_only=active_only)

    def dense_equivalent_parameter_count(self) -> int:
        return self.substrate.dense_equivalent_parameter_count()

    def checkpoint(self) -> dict[str, Any]:
        kernel_checkpoint = self.substrate._kernel_checkpoint_payload()
        return {
            "format": self.CHECKPOINT_FORMAT,
            "config": self.config.to_dict(),
            # Canonical v1 cognitive envelope.  ``substrate`` remains a
            # readable compatibility payload for seed-native-v1 consumers.
            "taiji": self.substrate.native_checkpoint(_kernel_checkpoint=kernel_checkpoint),
            "substrate": self.substrate.checkpoint(_kernel_checkpoint=kernel_checkpoint),
        }

    def restore(self, checkpoint: Mapping[str, Any]) -> None:
        if checkpoint.get("format") != self.CHECKPOINT_FORMAT:
            raise ValueError("unsupported Seed checkpoint format")
        actual = SeedConfig.from_dict(checkpoint["config"])
        if actual != self.config:
            raise ValueError("checkpoint configuration does not match Seed")
        if "taiji" in checkpoint:
            self.substrate.restore_native(checkpoint["taiji"])
        else:
            # Read old seed-native-v1 checkpoints produced before P1.
            self.substrate.restore(checkpoint["substrate"])

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Mapping[str, Any],
        *,
        device: torch.device | str = "cpu",
    ) -> Seed:
        if checkpoint.get("format") != cls.CHECKPOINT_FORMAT:
            raise ValueError("unsupported Seed checkpoint format")
        config = SeedConfig.from_dict(checkpoint["config"])
        model = cls(config, device=device)
        model.restore(checkpoint)
        return model

    @classmethod
    def open_native_runtime(
        cls,
        ckpt_path: str | Path,
        *,
        state_dir: str | Path | None = None,
        growth_policy_path: str | Path | None = None,
        device: torch.device | str = "cpu",
        subject_id: str = "taiji-subject-0",
    ) -> TaijiNativeRuntime:
        """Host a `TaijiNativeRuntime` over a grown `v4` checkpoint without cognitive logic in Seed."""
        return TaijiNativeRuntime.from_backbone_checkpoint(
            ckpt_path,
            state_dir=state_dir,
            growth_policy_path=growth_policy_path,
            device=device,
            subject_id=subject_id,
        )

    @classmethod
    def open_v8_session(
        cls,
        ckpt_path: str | Path,
        *,
        device: torch.device | str = "cpu",
        subject_id: str = "taiji-v8-subject",
    ) -> V8SubjectSession:
        """Open a `V8SubjectSession` from a V8 capsule checkpoint or saved session."""
        from taiji.v8 import TaijiEventGraphV8, V8SubjectSession

        path = Path(ckpt_path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, Mapping) and payload.get("schema") == "taiji-v8-session-v1":
            return V8SubjectSession.load_session(path, device=device)
        if isinstance(payload, Mapping) and "capsule" in payload:
            model = TaijiEventGraphV8.from_capsule(payload["capsule"], device=device)
            return V8SubjectSession(model, subject_id=subject_id)
        raise ValueError("unsupported Taiji V8 checkpoint payload")

    @classmethod
    def open_v8_living_controller(
        cls,
        ckpt_path: str | Path,
        *,
        device: torch.device | str = "cpu",
        subject_id: str = "taiji-v8-subject",
        config: V8LivingControllerConfig | None = None,
    ) -> V8LivingController:
        """Host a `V8LivingController` over a V8 capsule or session without cognitive logic in Seed."""
        from taiji.v8 import V8LivingController

        session = cls.open_v8_session(ckpt_path, device=device, subject_id=subject_id)
        return V8LivingController(session, config=config)
