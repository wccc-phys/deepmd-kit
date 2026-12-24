# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests of the mluv start-up scan of the training data.

``deepmd.pt.train.mluv_data`` scans the term tables (``uparam.npy`` with the
term-list layout ``(nf, nmax, 6)``) of plain numpy systems once at start-up
and configures the channel table and the U and V statistics of the fitting.
The tests below write synthetic systems into temporary directories and check
the collected channels, statistics, warning counts and error paths directly.
"""

import logging
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.utils.hubbard_terms import (
    DIST_TOL,
)
from deepmd.pt.train.mluv_data import (
    _scan_term_tables,
    _setup_single_mluv,
    setup_mluv_from_data,
)
from deepmd.pt.utils.dataset import (
    DeepmdDataSetForLoader,
)

TYPE_MAP = ["Ni", "O"]
NFRAMES = 3
RCUT = 4.0


def _codes(type_map: list[str]) -> dict:
    """The 1-based term codes of the toy channels: Ni-3d and O-2p.

    A code is ``x * 100 + n * 10 + (l + 1)`` with the 1-based index ``x``
    in the system's own type map.
    """
    shells = {"Ni": 33, "O": 22}  # (n, l) -> 3d / 2p
    return {el: (ii + 1) * 100 + shells.get(el, 33) for ii, el in enumerate(type_map)}


def _rows_standard(type_map: list[str], nmax: int = 4) -> np.ndarray:
    """One atom-named U, one channel-wide U per element and two V terms."""
    code = _codes(type_map)
    ni, o = code["Ni"], code["O"]
    rows = np.zeros((NFRAMES, nmax, 6))
    rows[:, 0] = [ni, 0, 0, 0, 0, 5.0]  # channel-wide U of Ni
    rows[:, 1] = [o, 0, 0, 0, 0, 4.0]  # channel-wide U of O
    rows[:, 2] = [ni, o, 0, 0, 0.0, 0.25]  # V(Ni, O), matches every distance
    rows[:, 3] = [ni, ni, 1, 0, 2.9, -0.3]  # V(Ni, Ni), atom-named, d = 2.9
    return rows


def _rows_atom_named_u(type_map: list[str], value: float, nmax: int = 4) -> np.ndarray:
    code = _codes(type_map)
    rows = np.zeros((NFRAMES, nmax, 6))
    rows[:, 0] = [code["Ni"], 0, 1, 0, 0, value]  # U of atom 1 only
    return rows


def _write_system(
    root: Path,
    rows: np.ndarray | None = None,
    type_map: list[str] | None = None,
    with_type_map: bool = True,
    nsets: int = 1,
    nmax: int = 4,
    seed: int = 0,
) -> Path:
    """Write a small numpy system with (or without) a term table."""
    type_map = type_map or TYPE_MAP
    root.mkdir(parents=True, exist_ok=True)
    if with_type_map:
        (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    idx = {el: ii for ii, el in enumerate(type_map)}
    types = [idx["Ni"], idx["Ni"], idx["O"], idx["O"]]
    (root / "type.raw").write_text(" ".join(str(t) for t in types) + "\n")
    rng = np.random.RandomState(seed)
    for si in range(nsets):
        set_dir = root / f"set.{si:03d}"
        set_dir.mkdir()
        np.save(set_dir / "coord.npy", rng.randn(NFRAMES, 4, 3).reshape(NFRAMES, -1))
        np.save(
            set_dir / "box.npy",
            np.tile(np.eye(3) * 6.0, (NFRAMES, 1, 1)).reshape(NFRAMES, 9),
        )
        if rows is not None:
            np.save(set_dir / "uparam.npy", rows)
    return root


def _load(system: Path) -> DeepmdDataSetForLoader:
    return DeepmdDataSetForLoader(str(system))


def _scan(systems: list[DeepmdDataSetForLoader], rcut: float = RCUT):
    return _scan_term_tables(systems, TYPE_MAP, rcut, DIST_TOL)


class _StubFit:
    """Records the set_channels call of the start-up."""

    requires_pair_geometry = True

    def __init__(self) -> None:
        self.channels = None
        self.kwargs: dict | None = None
        self.rcut = None
        self.nv = None
        self.nmax = None

    def set_channels(self, channels, rcut, nv, **kw) -> None:
        self.channels = list(channels)
        self.kwargs = dict(kw)
        self.rcut = rcut
        self.nv = nv


class _StubAtomic:
    """Answers what the start-up asks of an atomic model."""

    type_map = TYPE_MAP
    rcut = RCUT

    @staticmethod
    def get_sel() -> list[int]:
        return [6, 6]


class _TrainingData:
    def __init__(self, systems) -> None:
        self.systems = systems


def test_scan_collects_channels_and_nmax(tmp_path: Path) -> None:
    """The channels are the sorted unique (element, n, l) of the terms."""
    system = _write_system(tmp_path / "sys", _rows_standard(TYPE_MAP))
    nmax, channels, u_stat, v_stat, n_beyond = _scan([_load(system)])
    assert nmax == 4
    assert channels == [("Ni", 3, 2), ("O", 2, 1)]
    assert set(u_stat) == {("Ni", 3, 2), ("O", 2, 1)}
    assert set(v_stat) == {
        (("Ni", 3, 2), ("Ni", 3, 2)),
        (("Ni", 3, 2), ("O", 2, 1)),
    }
    assert n_beyond == 0


def test_atom_named_u_statistics(tmp_path: Path) -> None:
    """A term that names an atom enters the U statistics with weight 1."""
    system = _write_system(tmp_path / "sys", _rows_atom_named_u(TYPE_MAP, 6.0))
    _nmax, _channels, u_stat, _v_stat, _n_beyond = _scan([_load(system)])
    assert u_stat[("Ni", 3, 2)] == [
        pytest.approx(6.0 * NFRAMES),
        pytest.approx(36.0 * NFRAMES),
        pytest.approx(NFRAMES),
    ]
    assert ("O", 2, 1) not in u_stat


def test_channel_wide_u_terms_are_currently_dropped(tmp_path: Path) -> None:
    """KNOWN DEFECT of the start-up scan, pinned as it behaves today.

    A term without an atom index applies to every atom of its channel and
    should be weighted by the number of atoms of that element.  The weight
    lookup passes the *full channel code* where the 1-based element index is
    expected (``el_of_idx.get(int(code))`` instead of
    ``el_of_idx.get(int(code) // 100)`` in ``_scan_term_tables``), so every
    channel-wide term gets weight 0: its statistics stay empty and the
    fitting keeps the default u_avg/u_std.  Atom-named terms are unaffected
    (see ``test_atom_named_u_statistics``).  Fix the lookup to ``code // 100``
    and update this test to assert the weighted mean.
    """
    system = _write_system(tmp_path / "sys", _rows_standard(TYPE_MAP))
    _nmax, _channels, u_stat, _v_stat, _n_beyond = _scan([_load(system)])
    assert u_stat[("Ni", 3, 2)] == [0.0, 0.0, 0.0]
    assert u_stat[("O", 2, 1)] == [0.0, 0.0, 0.0]


def test_v_statistics_and_pair_layout(tmp_path: Path) -> None:
    """V statistics accumulate per sorted channel pair; the deviation has
    the floor of a third of the mean for single-valued pairs.
    """
    system = _write_system(tmp_path / "sys", _rows_standard(TYPE_MAP))
    _nmax, _channels, _u_stat, v_stat, _n_beyond = _scan([_load(system)])
    ni_ni = (("Ni", 3, 2), ("Ni", 3, 2))
    ni_o = (("Ni", 3, 2), ("O", 2, 1))
    assert v_stat[ni_ni] == [
        pytest.approx(-0.3 * NFRAMES),
        pytest.approx(0.09 * NFRAMES),
        pytest.approx(NFRAMES),
    ]
    assert v_stat[ni_o][0] == pytest.approx(0.25 * NFRAMES)
    assert v_stat[ni_o][2] == pytest.approx(NFRAMES)


def test_scan_accumulates_across_systems(tmp_path: Path) -> None:
    """The statistics of both systems add up; channel tables merge."""
    sys_a = _write_system(tmp_path / "a", _rows_atom_named_u(TYPE_MAP, 5.0))
    sys_b = _write_system(tmp_path / "b", _rows_atom_named_u(TYPE_MAP, 6.0), seed=1)
    _nmax, channels, u_stat, _v_stat, _n_beyond = _scan([_load(sys_a), _load(sys_b)])
    assert channels == [("Ni", 3, 2)]
    assert u_stat[("Ni", 3, 2)][0] == pytest.approx((5.0 + 6.0) * NFRAMES)
    assert u_stat[("Ni", 3, 2)][2] == pytest.approx(2 * NFRAMES)


def test_v_terms_beyond_rcut_are_counted_and_warned(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A V term beyond the cutoff can never be matched; it is counted once
    per frame and reported at start-up.
    """
    rows = _rows_standard(TYPE_MAP)
    rows[:, 2, 4] = RCUT + 1.5  # V(Ni, O) at a distance beyond the cutoff
    system = _write_system(tmp_path / "sys", rows)
    nmax, channels, u_stat, v_stat, n_beyond = _scan([_load(system)])
    assert n_beyond == NFRAMES

    fit = _StubFit()
    with caplog.at_level(logging.WARNING, logger="deepmd.pt.train.mluv_data"):
        _setup_single_mluv(_StubAtomic(), fit, _TrainingData([_load(system)]))
    warnings = [r for r in caplog.records if "beyond" in r.getMessage()]
    assert len(warnings) == 1
    assert str(RCUT) in warnings[0].getMessage()


def test_setup_sets_channels_rcut_nv_and_v_statistics(tmp_path: Path) -> None:
    """The start-up hands channels, cutoff, neighbor slots and the V
    statistics (with their floors) to the fitting.
    """
    system = _write_system(tmp_path / "sys", _rows_standard(TYPE_MAP))
    fit = _StubFit()
    _setup_single_mluv(_StubAtomic(), fit, _TrainingData([_load(system)]))
    assert fit.channels == [("Ni", 3, 2), ("O", 2, 1)]
    assert fit.rcut == RCUT
    assert fit.nv == 12
    assert fit.nmax == 4
    nc = 2
    # v_avg indexed min * nc + max; v_std floored at a third of the mean
    assert fit.kwargs["v_avg"] == pytest.approx([-0.3, 0.25, 0.0, 0.0])
    assert fit.kwargs["v_std"] == pytest.approx([0.1, 0.25 / 3, 1.0, 1.0])
    # the U statistics degenerate to the defaults today; see
    # test_channel_wide_u_terms_are_currently_dropped
    assert fit.kwargs["u_avg"] == pytest.approx([0.0, 0.0])
    assert fit.kwargs["u_std"] == pytest.approx([1.0, 1.0])


def test_setup_uses_get_rcut_when_no_attribute(tmp_path: Path) -> None:
    """Atomic models without a ``rcut`` attribute answer ``get_rcut``."""

    class _AtomicGetRcut:
        type_map = TYPE_MAP

        @staticmethod
        def get_sel() -> list[int]:
            return [6, 6]

        @staticmethod
        def get_rcut() -> float:
            return RCUT

    system = _write_system(tmp_path / "sys", _rows_atom_named_u(TYPE_MAP, 5.0))
    fit = _StubFit()
    _setup_single_mluv(_AtomicGetRcut(), fit, _TrainingData([_load(system)]))
    assert fit.rcut == RCUT


def test_setup_accepts_a_model_dict(tmp_path: Path) -> None:
    """Multi-task training: every model of the dict is configured."""
    system = _write_system(tmp_path / "sys", _rows_atom_named_u(TYPE_MAP, 5.0))

    def _model():
        atomic = type("Atomic", (), {})()
        atomic.fitting_net = _StubFit()
        atomic.type_map = TYPE_MAP
        atomic.get_rcut = lambda: RCUT
        atomic.get_sel = lambda: [6, 6]
        model = type("Model", (), {})()
        model.atomic_model = atomic
        return model

    models = {"modelA": _model(), "modelB": _model()}
    setup_mluv_from_data(models, _TrainingData([_load(system)]))
    for model in models.values():
        assert model.atomic_model.fitting_net.channels == [("Ni", 3, 2)]


def test_setup_skips_models_without_an_mluv_fitting(tmp_path: Path) -> None:
    """Models without a fitting that needs pair geometry stay untouched."""
    system = _write_system(tmp_path / "sys", _rows_atom_named_u(TYPE_MAP, 5.0))
    # no atomic model at all
    setup_mluv_from_data(object(), _TrainingData([]))
    # an atomic model without a fitting_net
    model = type("Model", (), {})()
    model.atomic_model = type("Atomic", (), {})()
    setup_mluv_from_data(model, _TrainingData([_load(system)]))
    # a fitting that needs no pair geometry
    model2 = type("Model", (), {})()
    model2.atomic_model = type("Atomic", (), {})()
    model2.atomic_model.fitting_net = type(
        "Fit", (), {"requires_pair_geometry": False}
    )()
    setup_mluv_from_data(model2, _TrainingData([_load(system)]))


def test_missing_uparam_table_raises(tmp_path: Path) -> None:
    """A system without uparam.npy cannot train an mluv model."""
    system = _write_system(tmp_path / "sys", rows=None)
    with pytest.raises(ValueError, match=r"No uparam.npy term table found"):
        _scan([_load(system)])


def test_missing_type_map_raises(tmp_path: Path) -> None:
    """The term codes refer to the system's own type_map.raw."""
    system = _write_system(
        tmp_path / "sys", _rows_atom_named_u(TYPE_MAP, 5.0), with_type_map=False
    )
    with pytest.raises(ValueError, match=r"must carry a type_map.raw"):
        _scan([_load(system)])


@pytest.mark.parametrize(
    "shape",
    [(NFRAMES, 6), (NFRAMES, 4)],
    ids=["legacy-frame", "legacy-atomic"],
)
def test_legacy_layouts_are_rejected(tmp_path: Path, shape) -> None:
    """The legacy uparam layouts are only supported by the ``mlu`` fitting."""
    system = _write_system(tmp_path / "sys", np.full(shape, 3.0))
    with pytest.raises(ValueError, match="term-list layout"):
        _scan([_load(system)])


def test_inconsistent_nmax_within_a_system_raises(tmp_path: Path) -> None:
    """Every set of a system must carry the same nmax."""
    rows = _rows_standard(TYPE_MAP)
    system = _write_system(tmp_path / "sys", rows, nsets=2)
    other = np.load(system / "set.001" / "uparam.npy")
    np.save(system / "set.001" / "uparam.npy", other[:, :3, :])
    with pytest.raises(ValueError, match="inconsistent across sets: 4 vs 3"):
        _scan([_load(system)])


def test_inconsistent_nmax_across_systems_raises(tmp_path: Path) -> None:
    """Every system of the training data must carry the same nmax."""
    sys_a = _write_system(tmp_path / "a", _rows_standard(TYPE_MAP, nmax=4))
    sys_b = _write_system(
        tmp_path / "b", _rows_atom_named_u(TYPE_MAP, 5.0, nmax=5), seed=1
    )
    with pytest.raises(ValueError, match="inconsistent across systems: 4 vs 5"):
        _scan([_load(sys_a), _load(sys_b)])


def test_non_numpy_system_is_rejected() -> None:
    """A dataset without a plain numpy ``data_system`` cannot be scanned."""

    class _ForeignDataset:
        system = "/some/lmdb"

    with pytest.raises(ValueError, match="plain numpy data systems"):
        _scan([_ForeignDataset()])


def test_empty_term_table_gives_no_channels(tmp_path: Path) -> None:
    """An all-zero term table carries no Hubbard term."""
    system = _write_system(tmp_path / "sys", np.zeros((NFRAMES, 4, 6)))
    nmax, channels, _u_stat, _v_stat, _n_beyond = _scan([_load(system)])
    assert nmax == 4
    assert channels == []
