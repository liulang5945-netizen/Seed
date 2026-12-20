"""Synthetic mechanical states only; never trained evidence or experiment inputs.

Also holds the terminal-gate assertion the relation contracts share.
"""

import torch

from scripts.training import _taiji_n1_contextual_question_transfer as contextual
from scripts.training import _taiji_n1_relation_paired_transfer as relation
from taiji.native_evidence_candidate import Observation

#: 终局门的两半（owner 2026-12-20 裁定方案甲，D-20261220-706）。前 ``embedding`` 列是
#: 同一行的展开，必须逐位相等；末两列（confidence／expected）来自矩阵乘，只要求在与
#: dtype 相关的舍入噪声内相等。读数（run 50510308566／50511609360）：Linux x86 上行间
#: 偏差恒为 1 个 float32 ULP，落在 18 行块的尾部两行；本机、Windows x64、ARM64 为 0。
DERIVED_COLUMNS = 2
DERIVED_ULP_TOLERANCE = 4


def _payload(source, model, steps):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for name, parameter in model.named_parameters():
        optimizer.state[parameter] = {
            "step": torch.tensor(float(steps(name))),
            "exp_avg": torch.full_like(parameter, 1e-5),
            "exp_avg_sq": torch.full_like(parameter, 1e-4),
        }
    model.observe("zero-probe", Observation("text", "alpha uses quartz.", 1, "fixture"))
    return dict(protocol=source.PROTOCOL, completed_updates=6144, candidate=model.bundle(optimizer))


def local_parent():
    """Explicit synthetic local parent with the real migration step layout."""
    with torch.random.fork_rng():
        torch.manual_seed(11)
        source = contextual.source
        model = source.LocalQuestionEvidenceCandidate()
        return _payload(
            source, model, lambda name: 6144 if name in source.transfer.NEW_PARAMETERS else 12288
        )


def contextual_parent():
    """Synthetic contextual parent; nonzero gate exercises the learned branch."""
    with torch.random.fork_rng():
        torch.manual_seed(11)
        source = relation.source
        model = source.ContextualQuestionEvidenceCandidate()
        with torch.no_grad():
            model.context_gate.fill_(0.1)
        return _payload(
            source,
            model,
            lambda name: {"reader": 18432, "local": 12288, "context": 6144}[
                source.parameter_group(name)
            ],
        )


def paired_sources():
    """Expected pairing is derived from deterministic real migration, without IO."""
    payload = contextual_parent()
    fingerprints = {}
    with torch.random.fork_rng():
        for seed in (11, 12, 13):
            model, optimizer = relation.migrate(payload, seed)
            fingerprints[str(seed)] = [
                relation.source.paired.fingerprint(model.bundle(optimizer))
            ] * 3
    return {"initial_fingerprints": fingerprints}, payload


def relation_zero():
    with torch.random.fork_rng():
        model, optimizer = relation.migrate(contextual_parent(), 13)
        return model.bundle(optimizer)


def _deviation_payload(rows):
    deviation = (rows - rows[:1]).abs()
    index = int(deviation.reshape(-1).argmax())
    coordinate = index % rows.shape[1]
    return {
        "spread": float(deviation.max()),
        "magnitude": float(rows.abs().max()),
        "dtype": str(rows.dtype),
        "flat_index": index,
        "coordinate": coordinate,
        "row_values_at_max_deviation": rows[:, coordinate].tolist(),
    }


def assert_terminal_gate(block, embedding_columns):
    """终局门：各行是同一终局观察的展开。失败载荷沿用 D-20261111-08 的取证字段。"""
    rows = block.detach().reshape(block.shape[0], -1)
    embedded = rows[:, :embedding_columns]
    assert torch.equal(embedded, embedded[:1].expand_as(embedded)), {
        "part": "embedded",
        **_deviation_payload(embedded),
    }
    derived = rows[:, embedding_columns:]
    assert derived.shape[1] == DERIVED_COLUMNS, derived.shape
    deviation = (derived - derived[:1]).abs()
    tolerance = (
        DERIVED_ULP_TOLERANCE
        * torch.finfo(derived.dtype).eps
        * max(1.0, float(derived.abs().max()))
    )
    assert bool((deviation <= tolerance).all()), {
        "part": "derived",
        "tolerance": tolerance,
        **_deviation_payload(derived),
    }
