# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests of the documented ``uparam`` input shorthand of ``DeepEval``.

``_standardize_uparam`` normalizes the input before automatic batching: in
``frame`` mode it expands like ``fparam``, in ``atomic`` mode like
``aparam``.  The tests pin the accepted shapes, the error message and the
``copy_shared`` behaviour.
"""

import numpy as np
import pytest

from deepmd.infer.deep_eval import (
    _standardize_uparam,
)

NF = 3
NAT = 5
DIM = 2


def test_frame_mode_keeps_full_input() -> None:
    """(nframes, dim_uparam) passes through unchanged."""
    uparam = np.arange(NF * DIM, dtype=np.float64).reshape(NF, DIM)
    out = _standardize_uparam(uparam, NF, NAT, DIM, "frame")
    assert out.shape == (NF, DIM)
    np.testing.assert_array_equal(out, uparam)


def test_frame_mode_broadcasts_single_row() -> None:
    """(dim_uparam,) expands to every frame."""
    out = _standardize_uparam(np.array([4.0, 5.0]), NF, NAT, DIM, "frame")
    assert out.shape == (NF, DIM)
    np.testing.assert_array_equal(out, np.tile([4.0, 5.0], (NF, 1)))


def test_atomic_mode_keeps_full_input() -> None:
    """(nframes, natoms, dim_uparam) passes through unchanged."""
    uparam = np.arange(NF * NAT * DIM, dtype=np.float64).reshape(NF, NAT, DIM)
    out = _standardize_uparam(uparam, NF, NAT, DIM, "atomic")
    assert out.shape == (NF, NAT, DIM)
    np.testing.assert_array_equal(out, uparam)


def test_atomic_mode_broadcasts_shared_per_atom() -> None:
    """(natoms, dim_uparam) expands to every frame."""
    uparam = np.arange(NAT * DIM, dtype=np.float64).reshape(NAT, DIM)
    out = _standardize_uparam(uparam, NF, NAT, DIM, "atomic")
    assert out.shape == (NF, NAT, DIM)
    for ff in range(NF):
        np.testing.assert_array_equal(out[ff], uparam)


def test_atomic_mode_broadcasts_shared_for_all() -> None:
    """(dim_uparam,) expands to every frame and atom."""
    out = _standardize_uparam(np.array([4.0, 5.0]), NF, NAT, DIM, "atomic")
    assert out.shape == (NF, NAT, DIM)
    np.testing.assert_array_equal(out, np.tile([4.0, 5.0], (NF, NAT, 1)))


@pytest.mark.parametrize("uparam_mode", ["frame", "atomic"])
def test_wrong_size_rejected(uparam_mode: str) -> None:
    """A size matching no documented shorthand fails with the accepted
    options.
    """
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        _standardize_uparam(np.zeros((2, 3, 7)), NF, NAT, DIM, uparam_mode)


def test_none_passes_through() -> None:
    """No uparam input stays no uparam input."""
    assert _standardize_uparam(None, NF, NAT, DIM, "atomic") is None


def test_list_input_is_accepted() -> None:
    """Lists follow the same shorthand as arrays."""
    out = _standardize_uparam([4.0, 5.0], NF, NAT, DIM, "atomic")
    assert isinstance(out, np.ndarray)
    assert out.shape == (NF, NAT, DIM)


def test_copy_shared_materializes_broadcast_views() -> None:
    """copy_shared decides between a writable copy and a read-only view."""
    uparam = np.array([4.0, 5.0])
    copied = _standardize_uparam(uparam, NF, NAT, DIM, "atomic", copy_shared=True)
    view = _standardize_uparam(uparam, NF, NAT, DIM, "atomic", copy_shared=False)
    assert copied.flags.writeable
    assert not view.flags.writeable
    np.testing.assert_array_equal(copied, view)
