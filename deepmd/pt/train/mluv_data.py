# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the Hubbard channels, ``nmax`` and statistics of an ``mluv`` model
from the term tables of the training data.

Nothing about the channels or the pairs is configurable: the term tables
(``uparam.npy`` with the term-list layout ``(nf, nmax, 6)``) of every
training system are scanned once at start-up.  The scan collects

- the ordered channel table (every ``(element, n, l)`` seen in any term),
  set on the fitting together with ``rcut`` and ``nv``;
- ``nmax`` (the number of term rows per frame, common to all systems);
- the U mean and deviation per channel from the U term values (a term that
  applies to every atom of its channel is weighted by the number of atoms
  of that element; missing labels are simply absent);
- the V mean and deviation per channel pair, from the V term values.  They
  are computed over the term values only; the zeros of the pairs without a
  term are not included.

Term codes refer to the 1-based index in the *system's* ``type_map``; their
conversion to the model's type domain happens per frame in the data loader
(:class:`deepmd.pt.utils.dataset.DeepmdDataSetForLoader`).  This scan only
needs element *names*, which are type-map independent.
"""

import logging
import os
from collections import (
    defaultdict,
)

import numpy as np

log = logging.getLogger(__name__)

#: Floor of the computed deviations (as for the data statistics).
_STD_PROTECTION = 1e-2
#: A pair without a term is trained towards 0, a distance of at most this
#: many deviations from the mean V of its channel pair: the deviation of a
#: pair is not smaller than a third of its mean
_ZERO_REACH = 3.0


def setup_mluv_from_data(_model: object, _training_data: object) -> None:
    """Set channels, ``nmax`` and statistics on every mluv fitting of the
    model from the training data.  Non-mluv models are left untouched.
    """
    models = _model.values() if isinstance(_model, dict) else [_model]
    for mm in models:
        atomic = getattr(mm, "atomic_model", None)
        fitting = getattr(atomic, "fitting_net", None)
        if fitting is None or not getattr(fitting, "requires_pair_geometry", False):
            continue
        _setup_single_mluv(atomic, fitting, _training_data)


def _read_type_map_raw(sys_path: str) -> list[str] | None:
    """Read the element names of the system's own ``type_map.raw``."""
    path = os.path.join(str(sys_path), "type_map.raw")
    if not os.path.isfile(path):
        return None
    with open(path) as fp:
        return fp.read().split()


def _scan_term_tables(
    systems: list,
    model_type_map: list[str],
    rcut: float,
    dist_tol: float,
) -> tuple[int, list[tuple[str, int, int]], dict, dict, int]:
    """Scan the term tables of every system.

    Returns ``(nmax, channels, u_stat, v_stat, n_beyond_rcut)``.
    ``u_stat`` maps ``(element, n, l)`` to ``[sum, sum of squares, weight]``
    and ``v_stat`` the sorted pair of two channel tuples to the same triple.
    """
    from deepmd.dpmodel.utils.hubbard_terms import (
        collect_channels,
    )

    nmax = None
    channels: list[tuple[str, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    u_stat: dict[tuple[str, int, int], list] = defaultdict(lambda: [0.0, 0.0, 0.0])
    v_stat: dict[tuple, list] = defaultdict(lambda: [0.0, 0.0, 0.0])
    n_beyond = 0

    def decode(code: int, el_of_idx: dict[int, str]) -> tuple[str, int, int] | None:
        # code = x*100 + n*10 + (l + 1), l 0-based, as in hubbard_terms
        x, n, l = code // 100, (code // 10) % 10, code % 10 - 1
        if x <= 0:
            return None
        el = el_of_idx.get(x)
        if el is None:
            return None
        return (el, n, l)

    for dataset in systems:
        data_system = getattr(dataset, "data_system", None)
        if data_system is None:
            raise ValueError(
                "The mluv fitting requires plain numpy data systems; "
                f"got {type(dataset).__name__}."
            )
        sys_path = str(dataset.system)
        sys_tmap = _read_type_map_raw(sys_path)
        if sys_tmap is None:
            raise ValueError(
                f"The data system {sys_path} must carry a type_map.raw for "
                "the mluv fitting (the term codes refer to it)."
            )
        el_of_idx = {ii + 1: el for ii, el in enumerate(sys_tmap)}
        # atoms per element name; atom_type holds the model type indices
        natoms_el: dict[str, int] = defaultdict(int)
        type_map = list(model_type_map)
        for tt in data_system.atom_type:
            el = type_map[tt] if 0 <= tt < len(type_map) else ""
            natoms_el[el] += 1
        sys_nmax = None
        found = False
        for set_dir in data_system.dirs:
            path = set_dir / "uparam.npy"
            if not path.is_file():
                continue
            arr = path.load_numpy()
            found = True
            if arr.ndim != 3 or arr.shape[-1] != 6:
                raise ValueError(
                    f"The uparam.npy of {sys_path} has shape {arr.shape}; "
                    "the mluv fitting requires the term-list layout "
                    "(nf, nmax, 6). Legacy layouts are only supported by "
                    'fitting type "mlu".'
                )
            if sys_nmax is None:
                sys_nmax = int(arr.shape[1])
            elif sys_nmax != int(arr.shape[1]):
                raise ValueError(
                    f"nmax of the term tables of {sys_path} is inconsistent "
                    f"across sets: {sys_nmax} vs {arr.shape[1]}."
                )
            rows = arr.reshape(-1, 6)
            # collect_channels takes the (nf, nmax, 6) table and returns the
            # sorted unique (element, n, l) channels with a 0-based l
            for ch in collect_channels(arr, sys_tmap):
                ch = (str(ch[0]), int(ch[1]), int(ch[2]))
                if ch not in seen:
                    seen.add(ch)
                    channels.append(ch)
            ca = rows[:, 0].astype(np.int64)
            cb = rows[:, 1].astype(np.int64)
            ai = rows[:, 2].astype(np.int64)
            tdist = rows[:, 4]
            tval = rows[:, 5]
            # --- U terms: a term that names an atom has weight 1; a term
            # that applies to every atom of its channel weighs by the number
            # of atoms of that element in the system
            u_rows = rows[(cb == 0) & (ca > 0)]
            if u_rows.size:
                u_codes = u_rows[:, 0].astype(np.int64)
                u_ai = u_rows[:, 2].astype(np.int64)
                u_vals = u_rows[:, 5]
                weights = np.where(
                    u_ai >= 1,
                    1.0,
                    np.array(
                        [
                            # a channel-wide term applies to every atom of
                            # its channel: weight it by the number of atoms
                            # of the element the code names (code // 100 is
                            # the 1-based element index of the channel code)
                            float(natoms_el[el_of_idx.get(int(code) // 100, "")])
                            for code in u_codes
                        ]
                    ),
                )
                ucodes, inv = np.unique(u_codes, return_inverse=True)
                for code in ucodes:
                    ch = decode(int(code), el_of_idx)
                    if ch is None:
                        continue
                    sel = u_codes == code
                    ww = weights[sel]
                    vv = u_vals[sel]
                    st = u_stat[ch]
                    st[0] += float(np.sum(vv * ww))
                    st[1] += float(np.sum(vv * vv * ww))
                    st[2] += float(np.sum(ww))
            # --- V terms
            v_rows = rows[cb != 0]
            if v_rows.size:
                pairs, inv = np.unique(
                    np.stack([v_rows[:, 0], v_rows[:, 1]], axis=1),
                    axis=0,
                    return_inverse=True,
                )
                values = v_rows[:, 5]
                for kk, (code_a, code_b) in enumerate(pairs):
                    cha = decode(int(code_a), el_of_idx)
                    chb = decode(int(code_b), el_of_idx)
                    if cha is None or chb is None:
                        continue
                    key = tuple(sorted([cha, chb]))
                    sel = inv == kk
                    vv = values[sel]
                    st = v_stat[key]
                    st[0] += float(vv.sum())
                    st[1] += float((vv**2).sum())
                    st[2] += float(vv.size)
                n_beyond += int(
                    ((v_rows[:, 4] > 0) & (v_rows[:, 4] > rcut + dist_tol)).sum()
                )
        if not found:
            raise ValueError(
                f"No uparam.npy term table found in the data system "
                f"{sys_path}; the mluv fitting requires the term-list "
                "layout (nf, nmax, 6)."
            )
        if nmax is None:
            nmax = sys_nmax
        elif nmax != sys_nmax:
            raise ValueError(
                "nmax of the term tables is inconsistent across systems: "
                f"{nmax} vs {sys_nmax} ({sys_path})."
            )
    if not nmax:
        raise ValueError("The term tables of the training data are empty.")
    return int(nmax), channels, u_stat, v_stat, n_beyond


def _setup_single_mluv(
    atomic_model: object, fitting: object, training_data: object
) -> None:
    """Scan the data and configure one mluv fitting."""
    from deepmd.dpmodel.utils.hubbard_terms import (
        DIST_TOL,
    )

    model_type_map = list(getattr(atomic_model, "type_map", None) or [])
    # the atomic models of the pt backend keep the cutoff in an attribute,
    # those of the dpmodel and pt_expt backends answer get_rcut()
    rcut = float(getattr(atomic_model, "rcut", None) or atomic_model.get_rcut())
    nv = int(sum(atomic_model.get_sel()))
    nmax, channels, u_stat, v_stat, n_beyond = _scan_term_tables(
        list(training_data.systems), model_type_map, rcut, DIST_TOL
    )
    nc = len(channels)
    ch_index = {ch: ii for ii, ch in enumerate(channels)}
    u_avg = np.zeros(nc, dtype=np.float64)
    u_std = np.ones(nc, dtype=np.float64)
    for ch, (s, ss, w) in u_stat.items():
        idx = ch_index.get(ch)
        if idx is None or w <= 0:
            continue
        mean = s / w
        var = max(ss / w - mean**2, 0.0)
        u_avg[idx] = mean
        u_std[idx] = max(float(np.sqrt(var)), _STD_PROTECTION)
    v_avg = np.zeros(nc * nc, dtype=np.float64)
    v_std = np.ones(nc * nc, dtype=np.float64)
    for pair, (s, ss, c) in v_stat.items():
        ia, ib = ch_index[pair[0]], ch_index[pair[1]]
        lo, hi = min(ia, ib), max(ia, ib)
        mean = s / c
        v_avg[lo * nc + hi] = mean
        # the deviation of the channel pair: an error of every pair counts
        # in units of its own V, as the U of every channel does.  The network
        # output reaches V = 0 through this deviation, so it is not taken
        # smaller than a third of the mean
        v_std[lo * nc + hi] = max(
            float(np.sqrt(max(ss / c - mean**2, 0.0))),
            abs(mean) / _ZERO_REACH,
            _STD_PROTECTION,
        )
    fitting.nmax = nmax
    fitting.set_channels(
        channels, rcut, nv, u_avg=u_avg, u_std=u_std, v_avg=v_avg, v_std=v_std
    )
    log.info(
        "mluv: %d channel(s) %s, nmax=%d, nv=%d, rcut=%.2f",
        nc,
        channels,
        nmax,
        nv,
        rcut,
    )
    if n_beyond:
        log.warning(
            "%d Hubbard V term(s) of the training data lie beyond the "
            "descriptor cutoff %.3f A and can never be matched; their pairs "
            "are trained towards 0.",
            n_beyond,
            rcut,
        )
