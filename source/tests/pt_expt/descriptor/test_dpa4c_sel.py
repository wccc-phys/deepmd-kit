# SPDX-License-Identifier: LGPL-3.0-or-later
"""The optional neighbor capacity (`sel`) of the DPA4C descriptor."""

import pytest

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.utils.argcheck import (
    Argument,
    descrpt_dpa4c_args,
)


def _make(**kw) -> DescrptDPA4C:
    return DescrptDPA4C(rcut=6.0, ntypes=1, channels=8, lmax=2, n_radial=4, **kw)


def test_default_capacity_is_unbounded():
    """Without `sel` every neighbor within the cutoff is kept (upstream behavior)."""
    assert _make().get_sel() == [999999]


def _args(**data) -> dict:
    """Normalized descriptor configuration."""
    return Argument("base", dict, descrpt_dpa4c_args()).normalize_value(data)


@pytest.mark.parametrize("sel, expected", [(80, 80), ([72], [72]), ("auto", "auto")])
def test_capacity_argument(sel, expected):
    """`sel` is an optional input key; a number, a list or `auto` are accepted."""
    assert _args(sel=sel)["sel"] == expected


def test_default_capacity_argument():
    """The input default is no capacity."""
    # the default is not injected into normalized output: absence == None
    assert _args().get("sel") is None


@pytest.mark.parametrize("sel, expected", [(80, [80]), ([72], [72])])
def test_fixed_capacity(sel, expected):
    """A number or a one-element list bounds the dense neighbor list."""
    assert _make(sel=sel).get_sel() == expected


@pytest.mark.parametrize("sel", [0, [-1], [1, 2]])
def test_invalid_capacity(sel):
    """Only one positive capacity is accepted."""
    with pytest.raises(ValueError, match="sel"):
        _make(sel=sel)


def test_capacity_serialized_only_when_set():
    """Records without a capacity keep their key set; old records still load."""
    assert "sel" not in _make().serialize()
    data = _make(sel=80).serialize()
    assert data["sel"] == [80]
    assert DescrptDPA4C.deserialize(data).get_sel() == [80]
    data.pop("sel")
    assert DescrptDPA4C.deserialize(data).get_sel() == [999999]
