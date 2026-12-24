# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests of the pt MLU and MLUV loss internals (no network training).

The losses run against a fake model that answers the prediction and carries
the output statistics, so the normalization, the loss-function variants, the
error paths and the serialization are pinned without training a network.
"""

from types import (
    SimpleNamespace,
)

import pytest
import torch

from deepmd.pt.loss.mlu import (
    MLULoss,
)
from deepmd.pt.loss.mluv import (
    MLUVLoss,
)
from deepmd.pt.utils import (
    env,
)

DEVICE = env.DEVICE

FRAME_PRED = [[1.0], [2.0]]
FRAME_LABEL = [[1.2], [1.6]]


def _tensor(data) -> torch.Tensor:
    return torch.tensor(data, device=DEVICE, dtype=env.GLOBAL_PT_FLOAT_PRECISION)


class _FrameModel:
    """Answers the frame prediction and carries the output statistics."""

    def __init__(self, pred) -> None:
        self.pred = pred
        self.atomic_model = SimpleNamespace(
            out_std=_tensor([[[1.0]]]), out_bias=_tensor([[[0.0]]])
        )

    def __call__(self, **kwargs) -> dict:
        return {"uparam": self.pred}


def test_loss_function_variants() -> None:
    """The frame-mode loss agrees with the reference of each variant."""
    pred = _tensor(FRAME_PRED)
    label = {"uparam": _tensor(FRAME_LABEL)}
    diff = torch.tensor([0.2, 0.4], device=DEVICE)
    cases = {
        "mae": diff.abs().sum(),
        "mse": diff.square().sum(),
        # beta = 1 and both differences below it: 0.5 * diff^2 / beta
        "smooth_mae": (0.5 * diff.square()).sum(),
        "rmse": diff.square().mean().sqrt(),
    }
    for loss_func, expected in cases.items():
        model = _FrameModel(pred)
        loss_fn = MLULoss(intensive=True, loss_func=loss_func, beta=1.0)
        _, loss, _ = loss_fn({}, model, label, natoms=2)
        torch.testing.assert_close(loss, expected.to(loss.dtype), rtol=1e-5, atol=1e-6)


def test_mape_matches_raw_reference() -> None:
    """The mape variant works on the raw values, not the normalized ones."""
    pred = _tensor(FRAME_PRED)
    model = _FrameModel(pred)
    label = {"uparam": _tensor(FRAME_LABEL)}
    loss_fn = MLULoss(intensive=True, loss_func="mape")
    _, loss, _ = loss_fn({}, model, label, natoms=2)
    ref = torch.mean(
        torch.abs(_tensor(FRAME_LABEL) - pred) / (_tensor(FRAME_LABEL) + 1e-3)
    )
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)


def test_metrics_are_raw_and_detached() -> None:
    """The reported metrics stay in eV whatever the normalization is."""
    pred = _tensor(FRAME_PRED)
    model = _FrameModel(pred)
    label = {"uparam": _tensor(FRAME_LABEL)}
    loss_fn = MLULoss(
        intensive=True,
        loss_func="mae",
        metric=["mae", "mse", "rmse", "smooth_mae"],
        out_bias=[1.0],
        out_std=[2.0],
    )
    _, loss, more = loss_fn({}, model, label, natoms=2)
    # the loss is normalized: |(1.2-1)/2| + |(1.6-1)/2 - (2-1)/2|
    torch.testing.assert_close(loss, _tensor(0.3).to(loss.dtype))
    raw = torch.abs(_tensor(FRAME_LABEL) - pred)
    torch.testing.assert_close(more["mae"], raw.mean().detach())
    torch.testing.assert_close(more["mse"], raw.square().mean().detach())
    torch.testing.assert_close(more["rmse"], raw.square().mean().sqrt().detach())


def test_given_out_bias_and_std_override_model_stats() -> None:
    """Statistics given to the loss replace the ones of the model."""
    pred = _tensor(FRAME_PRED)
    model = _FrameModel(pred)
    label = {"uparam": _tensor(FRAME_LABEL)}
    loss_fn = MLULoss(intensive=True, loss_func="mae", out_bias=[1.0], out_std=[2.0])
    _, loss, _ = loss_fn({}, model, label, natoms=2)
    torch.testing.assert_close(loss, _tensor(0.3).to(loss.dtype), rtol=1e-5, atol=1e-6)


def test_frame_mode_shape_mismatch_message() -> None:
    """A label of another shape than the prediction fails with a clear
    assertion.
    """
    model = _FrameModel(_tensor([[1.0]]))
    label = {"uparam": _tensor(FRAME_LABEL)}
    with pytest.raises(AssertionError, match="MLU frame mode shape mismatch"):
        MLULoss(intensive=True)({}, model, label, natoms=2)


class _AtomicModel(_FrameModel):
    """Answers under the per-atom key of the atomic mode."""

    def __call__(self, **kwargs) -> dict:
        return {"atom_uparam": self.pred}


def test_atomic_mode_shape_mismatch_message() -> None:
    """The atomic mode asserts the per-atom shapes the same way."""
    model = _AtomicModel(_tensor([[1.0], [2.0]]))
    with pytest.raises(AssertionError, match="MLU atomic mode shape mismatch"):
        MLULoss(intensive=False)({}, model, {"atom_uparam": _tensor([[1.0]])}, natoms=2)


def test_unknown_loss_function_raises() -> None:
    """An unknown loss function name is rejected loudly (after the shapes
    have been checked).
    """
    loss_fn = MLULoss(intensive=True, loss_func="bogus")
    with pytest.raises(RuntimeError, match="Unknown loss function : bogus"):
        loss_fn(
            {},
            _FrameModel(_tensor(FRAME_PRED)),
            {"uparam": _tensor(FRAME_LABEL)},
            natoms=2,
        )


def test_mlu_serialize_roundtrip() -> None:
    """The serialized MLU loss restores every option."""
    loss_fn = MLULoss(
        intensive=False,
        loss_func="rmse",
        metric=["rmse"],
        beta=0.5,
        out_bias=[1.0],
        out_std=[2.0],
    )
    data = loss_fn.serialize()
    assert data["@class"] == "MLULoss"
    restored = MLULoss.deserialize(data)
    assert restored.intensive is False
    assert restored.loss_func == "rmse"
    assert restored.beta == 0.5
    assert restored.out_bias == [1.0]
    assert restored.out_std == [2.0]


def test_mluv_label_requirement_needs_nmax() -> None:
    """The term-list layout requires nmax, detected from the training data."""
    with pytest.raises(RuntimeError, match="needs nmax"):
        _ = MLUVLoss().label_requirement
    (item,) = MLUVLoss(nmax=3).label_requirement
    assert item.key == "uparam"
    assert item.atomic is False
    assert item.ndof == 6 * 3
    assert item.must is True


def test_mluv_serialize_roundtrip() -> None:
    """The serialized MLUV loss restores nmax and the options."""
    loss_fn = MLUVLoss(nmax=3, loss_func="mae", metric=["mae", "v_mae"])
    data = loss_fn.serialize()
    assert data["@class"] == "MLUVLoss"
    assert data["nmax"] == 3
    restored = MLUVLoss.deserialize(data)
    assert restored.nmax == 3
    assert restored.loss_func == "mae"
