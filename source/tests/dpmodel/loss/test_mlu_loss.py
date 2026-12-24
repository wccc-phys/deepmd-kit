# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests of the dpmodel MLU (Hubbard U) loss.

The loss is exercised as a plain numpy function: frame mode compares the
per-frame prediction against the ``(N, 1)`` label, the atomic mode masks the
atoms whose label is 0 and normalizes by the given output statistics.
"""

import numpy as np
import pytest

from deepmd.dpmodel.loss.mlu import (
    MLULoss,
)

FRAME_PRED = np.array([[1.0], [2.0]])
FRAME_LABEL = np.array([[1.2], [1.6]])
# atomic mode: an atom whose label is 0 carries no U and is left out
ATOMIC_PRED = np.array([[[3.2], [9.0], [5.4]], [[7.0], [3.1], [4.9]]])
ATOMIC_LABEL = np.array([[[3.0], [0.0], [5.0]], [[0.0], [3.5], [4.5]]])
# the normalized differences of the kept atoms (bias 3, std 0.5)
KEPT_RAW_DIFF = np.array([0.2, 0.4, 0.4, 0.4])
KEPT_LABEL = np.array([3.0, 5.0, 3.5, 4.5])


def _kept_normalized_diff() -> np.ndarray:
    return (ATOMIC_LABEL - ATOMIC_PRED).reshape(-1)[
        (ATOMIC_LABEL.reshape(-1) != 0)
    ] / 0.5


def test_frame_mode_mae() -> None:
    """The frame-mode loss sums the normalized differences over frames."""
    loss = MLULoss(intensive=True, loss_func="mae", metric=["mae"])
    total, more = loss.call(0.0, 4, {"uparam": FRAME_PRED}, {"uparam": FRAME_LABEL})
    ref = np.abs(FRAME_LABEL - FRAME_PRED)
    assert float(total) == pytest.approx(float(ref.sum()))
    # the reported metric stays in eV and is averaged
    assert float(more["mae"]) == pytest.approx(float(ref.mean()))


def test_atomic_mode_masks_unlabelled_atoms() -> None:
    """The loss runs on the atoms with a U only, in their output statistics."""
    loss = MLULoss(
        intensive=False,
        loss_func="mae",
        metric=["mae"],
        out_bias=[3.0],
        out_std=[0.5],
    )
    total, more = loss.call(
        0.0, 3, {"atom_uparam": ATOMIC_PRED}, {"atom_uparam": ATOMIC_LABEL}
    )
    assert float(total) == pytest.approx(float(np.abs(_kept_normalized_diff()).sum()))
    assert float(more["mae"]) == pytest.approx(float(KEPT_RAW_DIFF.mean()))


def test_atomic_mode_empty_batch() -> None:
    """No atom of the batch carries a U: nothing to train on or report."""
    loss = MLULoss(intensive=False, loss_func="mae", metric=["mae"])
    total, more = loss.call(
        0.0,
        3,
        {"atom_uparam": ATOMIC_PRED},
        {"atom_uparam": np.zeros_like(ATOMIC_LABEL)},
    )
    assert float(total) == 0.0
    assert float(more["mae"]) == 0.0


@pytest.mark.parametrize(
    "loss_func",
    ["mae", "mse", "rmse", "smooth_mae", "mape"],
)
def test_loss_function_variants(loss_func: str) -> None:
    """Every loss function agrees with its numpy reference on the kept atoms."""
    loss = MLULoss(
        intensive=False,
        loss_func=loss_func,
        metric=["mae"],
        out_bias=[3.0],
        out_std=[0.5],
        beta=1.0,
    )
    total, _ = loss.call(
        0.0, 3, {"atom_uparam": ATOMIC_PRED}, {"atom_uparam": ATOMIC_LABEL}
    )
    diff = _kept_normalized_diff()
    if loss_func == "mae":
        ref = np.abs(diff).sum()
    elif loss_func == "mse":
        ref = np.square(diff).sum()
    elif loss_func == "rmse":
        ref = np.sqrt(np.square(diff).mean())
    elif loss_func == "smooth_mae":
        # every kept difference is below beta: 0.5 * diff^2 / beta
        ref = (0.5 * np.square(diff)).sum()
    else:
        raw = (ATOMIC_LABEL - ATOMIC_PRED).reshape(-1)[(ATOMIC_LABEL.reshape(-1) != 0)]
        ref = np.mean(np.abs(raw) / (np.abs(KEPT_LABEL) + 1e-3))
    assert float(total) == pytest.approx(float(ref))


def test_unknown_loss_function_raises() -> None:
    """An unknown loss function name is rejected loudly."""
    loss = MLULoss(intensive=True, loss_func="bogus")
    with pytest.raises(RuntimeError, match="Unknown loss function : bogus"):
        loss.call(0.0, 2, {"uparam": FRAME_PRED}, {"uparam": FRAME_LABEL})


def test_label_requirement_frame_mode() -> None:
    """Frame mode requires the frame-level ``uparam`` label."""
    (item,) = MLULoss(intensive=True).label_requirement
    assert item.key == "uparam"
    assert item.atomic is False
    assert item.ndof == 1
    assert item.must is True
    assert item.high_prec is True


def test_label_requirement_atomic_mode() -> None:
    """Atomic mode requires the per-atom ``atom_uparam`` label."""
    (item,) = MLULoss(intensive=False).label_requirement
    assert item.key == "atom_uparam"
    assert item.atomic is True
    assert item.ndof == 1


def test_serialize_deserialize_roundtrip() -> None:
    """The serialized loss restores every option."""
    loss = MLULoss(
        intensive=False,
        loss_func="rmse",
        metric=["rmse"],
        beta=0.5,
        out_bias=[1.0],
        out_std=[2.0],
    )
    data = loss.serialize()
    assert data["@class"] == "MLULoss"
    assert data["@version"] == 1
    restored = MLULoss.deserialize(data)
    assert restored.intensive is False
    assert restored.loss_func == "rmse"
    assert restored.beta == 0.5
    assert restored.out_bias == [1.0]
    assert restored.out_std == [2.0]
    assert restored.metric == ["rmse"]
    assert restored.task_dim == 1
