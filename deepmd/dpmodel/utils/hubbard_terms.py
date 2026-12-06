# SPDX-License-Identifier: LGPL-3.0-or-later
"""Hubbard term tables: the term-list layout of ``uparam`` (DFT+U and +V).

In the term-list layout every frame of ``uparam.npy`` is a float array of shape
``(nmax, 6)`` whose rows are Hubbard terms

    [ code_a, code_b, atom_i, atom_j, distance, value ]

A channel is (element, n, l) encoded as ``x * 100 + n * 10 + (l + 1)`` with
``x`` the 1-based index of the element in the system's ``type_map``.  A U term
has ``code_b`` 0 and gives the U of one channel, optionally of a single atom.
A V term carries two channel codes and matches the pairs of the two channels,
optionally within a distance window or between two named atoms.  Every pair
that no term matches has V 0 and an all-zero row is padding.  See
``doc/deeppuv-design.md`` for the format and its human-readable form.
"""

import dataclasses
import re

import numpy as np

TERM_WIDTH = 6
# columns of one term row
DIST_TOL = 0.01
# window in A when a V term matches a pair distance
SHELL_TOL = 0.25
# a pair without a term this close to a listed distance of its channel
# pair lies in a shell that hp.x listed in part (it reports the nearest
# image of every pair of atoms only); the mluv fitting gives it no label
_ORBITALS = "spdfg"
_MAX_IMAGES = 8
# largest number of periodic images per direction expand_terms may allocate
_PAIR_TINY = 1e-6
# a pair closer than this is the trivial self pair and is never matched


@dataclasses.dataclass
class TermsExpanded:
    """Hubbard terms of one frame evaluated on a structure.

    Attributes
    ----------
    u_label : numpy.ndarray
        (natoms,) U value of every atom, NaN where the atom has no U term.
    u_mask : numpy.ndarray
        (natoms,) True where the atom carries a U label.
    pair_i : numpy.ndarray
        (m,) 0-based index of the first atom of every matched V pair.
    pair_j : numpy.ndarray
        (m,) 0-based index of the second atom of every matched V pair.
    pair_shift : numpy.ndarray
        (m, 3) integer lattice shift applied to atom j of every matched pair.
    pair_value : numpy.ndarray
        (m,) V value of every matched pair; pairs matched by no term are
        absent, and of several matching V terms the one whose distance is
        nearest to the pair distance wins.
    """

    u_label: np.ndarray
    u_mask: np.ndarray
    pair_i: np.ndarray
    pair_j: np.ndarray
    pair_shift: np.ndarray
    pair_value: np.ndarray


def channel_code(x: int, n: int, l: int) -> int:
    """Encode a channel as ``x * 100 + n * 10 + (l + 1)``.

    Args
    ----
    x : int
        1-based index of the element in the system's type map.
    n : int
        Principal quantum number (3 for 3d, 2 for 2p).
    l : int
        0-based orbital index: s=0 p=1 d=2 f=3 g=4.

    Returns
    -------
    int
        The channel code.

    Raises
    ------
    ValueError
        If the parts do not fit the single-digit encoding.
    """
    x, n, l = int(x), int(n), int(l)
    if x < 1 or not 1 <= n <= 9 or not 0 <= l <= 8:
        raise ValueError(
            f"invalid channel (x={x}, n={n}, l={l}): "
            "expected x >= 1, 1 <= n <= 9 and 0 <= l <= 8"
        )
    return x * 100 + n * 10 + (l + 1)


def decode_channel(code: int) -> tuple[int, int, int]:
    """Decode a channel code into (x, n, l) with a 0-based l.

    Raises
    ------
    ValueError
        If the code cannot come from :func:`channel_code`.
    """
    code = int(code)
    if code < 100:
        raise ValueError(
            f"invalid channel code {code}: "
            "expected x * 100 + n * 10 + (l + 1) with x, n >= 1"
        )
    x = code // 100
    n = (code // 10) % 10
    z = code % 10
    if n < 1 or z < 1:
        raise ValueError(
            f"invalid channel code {code}: n and l + 1 must be nonzero digits"
        )
    return x, n, z - 1


def format_channel(code: int, type_map: list[str] | None = None) -> str:
    """Channel code in the human-readable form, ``Ni-3d`` or ``1-3-3``.

    Raises
    ------
    ValueError
        If the code is invalid or its element is not in the type map.
    """
    x, n, l = decode_channel(code)
    if type_map is None:
        return f"{x}-{n}-{l + 1}"
    elem = _element_of_code(code, type_map)
    orb = _ORBITALS[l] if l < len(_ORBITALS) else str(l + 1)
    return f"{elem}-{n}{orb}"


def parse_channel(text: str, type_map: list[str] | None = None) -> int:
    """Channel code from its human-readable form, ``Ni-3d`` or ``1-3-3``.

    Raises
    ------
    ValueError
        If the text is not a channel in either form.
    """
    t = text.strip()
    parts = t.split("-")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        x, n, z = (int(p) for p in parts)
        return channel_code(x, n, z - 1)
    bad = (
        f"invalid channel {text!r}: expected '<element>-<n><orbital>' like "
        "'Ni-3d' or the numeric '<x>-<n>-<l + 1>' like '1-3-3'"
    )
    if len(parts) == 2:
        elem, orb = parts
        m = re.fullmatch(r"([1-9])([a-z]+)", orb)
        if m is None or m.group(2) not in _ORBITALS:
            raise ValueError(bad)
        if type_map is None:
            raise ValueError(
                f"invalid channel {text!r}: element names need a type map; "
                "use the numeric '<x>-<n>-<l + 1>' form"
            )
        if elem not in type_map:
            raise ValueError(
                f"invalid channel {text!r}: element {elem!r} is not in the type map"
            )
        return channel_code(
            type_map.index(elem) + 1, int(m.group(1)), _ORBITALS.index(m.group(2))
        )
    raise ValueError(bad)


def parse_term(text: str, type_map: list[str] | None = None) -> list[float]:
    """One term row (6 floats) from its human-readable form.

    The accepted forms are ``channel,U,value``, ``channel,U,atom,value``,
    ``channel_a,channel_b,V,value``, ``channel_a,channel_b,distance,V,value``
    and ``channel_a,channel_b,atom_i,atom_j,distance,V,value``, where a
    channel is ``Ni-3d`` (with a type map) or the numeric ``1-3-3``.

    Raises
    ------
    ValueError
        If the text does not match any form.
    """
    tokens = [t.strip() for t in text.strip().split(",")]
    if not all(tokens):
        raise ValueError(f"cannot parse Hubbard term {text!r}: empty field")
    kw_idx = max((i for i, t in enumerate(tokens) if t in ("U", "V")), default=-1)
    forms = (
        "channel,U,value | channel,U,atom,value | channel_a,channel_b,V,value | "
        "channel_a,channel_b,distance,V,value | "
        "channel_a,channel_b,atom_i,atom_j,distance,V,value"
    )
    if kw_idx < 1 or kw_idx > 5:
        raise ValueError(f"cannot parse Hubbard term {text!r}: expected one of {forms}")
    keyword = tokens[kw_idx]
    head = tokens[:kw_idx]
    body = tokens[kw_idx + 1 :]
    try:
        codes = [parse_channel(t, type_map) for t in head[:2]]
        if len(codes) == 1 and keyword == "U":
            if len(body) == 1:
                row = [
                    float(codes[0]),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    _to_float(body[0], "value"),
                ]
            elif len(body) == 2:
                atom = _to_atom(body[0])
                row = [
                    float(codes[0]),
                    0.0,
                    float(atom),
                    0.0,
                    0.0,
                    _to_float(body[1], "value"),
                ]
            else:
                raise ValueError(
                    "a U term is 'channel,U,value' or 'channel,U,atom,value'"
                )
        elif len(codes) == 2 and keyword == "V" and len(body) == 1:
            value = _to_float(body[0], "value")
            if len(head) == 2:
                row = [float(codes[0]), float(codes[1]), 0.0, 0.0, 0.0, value]
            elif len(head) == 3:
                row = [
                    float(codes[0]),
                    float(codes[1]),
                    0.0,
                    0.0,
                    _to_dist(head[2]),
                    value,
                ]
            elif len(head) == 5:
                atom_i = _to_atom(head[2])
                atom_j = _to_atom(head[3])
                row = [
                    float(codes[0]),
                    float(codes[1]),
                    float(atom_i),
                    float(atom_j),
                    _to_dist(head[4]),
                    value,
                ]
            else:
                raise ValueError(
                    "a V term is 'channel_a,channel_b[,atom_i,atom_j][,distance],V,value'"
                )
        else:
            raise ValueError(
                "a U term takes one channel and the keyword U; "
                "a V term takes two channels and the keyword V"
            )
    except ValueError as exc:
        raise ValueError(f"cannot parse Hubbard term {text!r}: {exc}") from exc
    return row


def format_term(row: np.ndarray, type_map: list[str] | None = None) -> str:
    """One term row in the human-readable form; the inverse of parse_term.

    Raises
    ------
    ValueError
        If the row does not have six columns or encodes no valid term.
    """
    a = np.asarray(row, dtype=np.float64).reshape(-1)
    if a.size != TERM_WIDTH:
        raise ValueError(f"expected one term row of {TERM_WIDTH} columns, got {a.size}")
    code_a, code_b, atom_i, atom_j, dist, value = a
    if code_a == 0:
        raise ValueError("cannot format an empty term row")
    if code_b == 0:
        chan = format_channel(int(code_a), type_map)
        if atom_i == 0:
            return f"{chan},U,{_fmt_float(value)}"
        return f"{chan},U,{round(atom_i)},{_fmt_float(value)}"
    chans = f"{format_channel(int(code_a), type_map)},{format_channel(int(code_b), type_map)}"
    if atom_i > 0 or atom_j > 0:
        return (
            f"{chans},{round(atom_i)},{round(atom_j)},"
            f"{_fmt_float(dist)},V,{_fmt_float(value)}"
        )
    if dist > 0:
        return f"{chans},{_fmt_float(dist)},V,{_fmt_float(value)}"
    return f"{chans},V,{_fmt_float(value)}"


def is_term_table(arr: np.ndarray) -> bool:
    """Whether the array has the term-list layout, a shape of (nf, nmax, 6)."""
    a = np.asarray(arr)
    return bool(a.ndim == 3 and a.shape[2] == TERM_WIDTH)


def term_rows(frame_table: np.ndarray) -> np.ndarray:
    """The non-zero rows of one frame of a term table, as a (m, 6) array.

    Raises
    ------
    ValueError
        If the frame is not a (nmax, 6) array.
    """
    a = _check_rows(frame_table)
    return a[np.any(a != 0.0, axis=1)]


def collect_channels(
    table: np.ndarray, type_map: list[str]
) -> list[tuple[str, int, int]]:
    """Sorted unique (element, n, l) channels over all frames of a term table.

    Raises
    ------
    ValueError
        If the table has not the term-list layout or a code refers to an
        element outside the type map.
    """
    a = np.asarray(table, dtype=np.float64)
    if a.ndim != 3 or a.shape[2] != TERM_WIDTH:
        raise ValueError(
            f"expected a term table of shape (nf, nmax, {TERM_WIDTH}), got {a.shape}"
        )
    out: set[tuple[str, int, int]] = set()
    for f in range(a.shape[0]):
        for row in term_rows(a[f]):
            for code in (int(row[0]), int(row[1])):
                if code == 0:
                    continue
                x, n, l = decode_channel(code)
                out.add((_element_of_code(code, type_map), n, l))
    return sorted(out)


def remap_term_types(
    rows: np.ndarray, sys_type_map: list[str], model_type_map: list[str]
) -> np.ndarray:
    """Copy of term rows with the element index converted to another type map.

    Term codes use the index in the system's own ``type_map``, while batches
    carry atom types in the model's type map; ``x`` is converted when the two
    differ.  All-zero padding rows are kept.

    Raises
    ------
    ValueError
        If a code refers to an element outside either type map.
    """
    a = _check_rows(rows)
    out = a.copy()
    lut: dict[int, int] = {}
    for p in range(out.shape[0]):
        for col in (0, 1):
            code = int(out[p, col])
            if code == 0:
                continue
            if code not in lut:
                x, n, l = decode_channel(code)
                elem = _element_of_code(code, sys_type_map)
                if elem not in model_type_map:
                    raise ValueError(
                        f"element {elem!r} of channel code {code} is missing "
                        "from the model type map"
                    )
                lut[code] = channel_code(model_type_map.index(elem) + 1, n, l)
            out[p, col] = lut[code]
    return out


def expand_terms(
    rows: np.ndarray,
    type_map: list[str],
    atype: np.ndarray,
    coord: np.ndarray,
    box: np.ndarray | None = None,
    tol: float = DIST_TOL,
) -> TermsExpanded:
    """Evaluate the Hubbard terms of one frame on a structure.

    A U term applies to every atom of its channel, or to the single 1-based
    atom when the term names one; the value of the last matching U term wins.
    A V term matches the pairs of its two channels (in both directions), all
    of them when its distance is 0 or those within ``tol`` of the distance,
    and only the named pair of atoms when ``atom_i`` and ``atom_j`` are given
    (atom i with any image of atom j and vice versa).  Of the V terms that
    match a pair the one whose distance is nearest to the pair distance wins; a
    term without a distance only when nothing else matches; exact ties are
    averaged, so the result does not depend on the row order.  Pairs matched by
    no term are simply absent from the result, and pairs at distance 0 (an atom
    with itself) are never matched.

    Candidate pairs are enumerated over periodic images up to the largest term
    distance; when no V term carries a distance, the minimum-image range of one
    cell per direction is used.  ``box`` rows are the lattice vectors in A.

    Args
    ----
    rows : numpy.ndarray
        (m, 6) term rows of one frame; all-zero rows are skipped.
    type_map : list of str
        The system's type map; term codes refer to it.
    atype : numpy.ndarray
        (natoms,) 0-based atom types indexing ``type_map``.
    coord : numpy.ndarray
        (natoms, 3) coordinates in A.
    box : numpy.ndarray, optional
        (3, 3) box in A, or None for no periodicity.
    tol : float, optional
        Window in A when a V term matches a pair distance.

    Returns
    -------
    TermsExpanded
        The U labels and the matched V pairs.

    Raises
    ------
    ValueError
        On inconsistent shapes or when the periodic images needed by a term
        distance exceed 8 per box direction.
    """
    rows_a = _check_rows(rows)
    atype_a = np.asarray(atype, dtype=np.int64).reshape(-1)
    natoms = int(atype_a.size)
    coord_a = np.asarray(coord, dtype=np.float64).reshape(natoms, 3)
    if np.any(atype_a < 0) or np.any(atype_a >= len(type_map)):
        raise ValueError(
            f"atom types must index the type map of {len(type_map)} entries"
        )
    elems = np.array([type_map[t] for t in atype_a])
    u_label = np.full(natoms, np.nan, dtype=np.float64)
    u_mask = np.zeros(natoms, dtype=bool)
    v_terms: list[tuple[str, str, int, int, float, float]] = []
    for row in rows_a:
        code_a, code_b, atom_i, atom_j, dist, value = row
        if code_a == 0 and code_b == 0:
            continue
        elem_a = _element_of_code(int(code_a), type_map)
        if code_b == 0:
            sel = elems == elem_a
            if atom_i >= 1:
                sel &= np.arange(natoms) == int(atom_i) - 1
            u_label[sel] = value
            u_mask[sel] = True
        else:
            elem_b = _element_of_code(int(code_b), type_map)
            v_terms.append(
                (elem_a, elem_b, int(atom_i), int(atom_j), float(dist), float(value))
            )
    pair_i, pair_j, pair_shift, pair_value = _match_v_terms(
        v_terms, elems, coord_a, box, tol
    )
    return TermsExpanded(u_label, u_mask, pair_i, pair_j, pair_shift, pair_value)


def _check_rows(rows: np.ndarray) -> np.ndarray:
    """Validate term rows and return them as a float (m, 6) array."""
    a = np.asarray(rows, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != TERM_WIDTH:
        raise ValueError(
            f"expected term rows of shape (m, {TERM_WIDTH}), got {np.asarray(rows).shape}"
        )
    return a


def _element_of_code(code: int, type_map: list[str]) -> str:
    """Element of a channel code in a type map."""
    x, _, _ = decode_channel(code)
    if not 1 <= x <= len(type_map):
        raise ValueError(
            f"channel code {code} refers to element {x}, "
            f"but the type map has {len(type_map)} entries"
        )
    return type_map[x - 1]


def _fmt_float(value: float) -> str:
    """A float in the human-readable term form, without trailing zeros."""
    return f"{float(value):.10g}"


def _to_float(text: str, what: str) -> float:
    """A float field of the human-readable term form."""
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"invalid {what} {text!r}") from None


def _to_atom(text: str) -> int:
    """A 1-based atom index of the human-readable term form."""
    try:
        atom = int(text)
    except ValueError:
        raise ValueError(f"invalid atom index {text!r}") from None
    if atom < 1:
        raise ValueError(f"invalid atom index {text!r}: atoms are numbered from 1")
    return atom


def _to_dist(text: str) -> float:
    """A distance field of the human-readable term form."""
    dist = _to_float(text, "distance")
    if dist < 0.0:
        raise ValueError(f"invalid distance {text!r}: distances are not negative")
    return dist


def _perp_widths(box: np.ndarray) -> np.ndarray:
    """Width of the box along each reciprocal direction, in A."""
    vol = abs(float(np.linalg.det(box)))
    if vol <= _PAIR_TINY:
        raise ValueError("the box is singular")
    return np.array(
        [
            vol / np.linalg.norm(np.cross(box[j], box[l]))
            for (j, l) in ((1, 2), (0, 2), (0, 1))
        ]
    )


def _shift_grid(rng: np.ndarray) -> np.ndarray:
    """All lattice shifts within ``rng`` per direction, as a (k, 3) int array."""
    axes = [np.arange(-r, r + 1, dtype=np.int64) for r in rng]
    return np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T


def _match_v_terms(
    v_terms: list[tuple[str, str, int, int, float, float]],
    elems: np.ndarray,
    coord: np.ndarray,
    box: np.ndarray | None,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate the candidate pairs and assign the V term nearest in distance."""
    rmax = max((d for (_, _, _, _, d, _) in v_terms if d > 0.0), default=0.0)
    if box is None:
        shifts = np.zeros((1, 3), dtype=np.int64)
    elif rmax > 0.0:
        rng = np.ceil(rmax / _perp_widths(np.asarray(box, dtype=np.float64))).astype(
            np.int64
        )
        if np.any(rng > _MAX_IMAGES):
            raise ValueError(
                f"a V term at {rmax:.3f} A needs up to {int(rng.max())} images "
                f"per box direction, more than the {_MAX_IMAGES} that may be allocated"
            )
        shifts = _shift_grid(rng)
    else:
        shifts = _shift_grid(np.ones(3, dtype=np.int64))
    natoms = coord.shape[0]
    ci: list[np.ndarray] = []
    cj: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    cr: list[np.ndarray] = []
    if natoms:
        ii, jj = np.nonzero(np.ones((natoms, natoms), dtype=bool))
        box_a = None if box is None else np.asarray(box, dtype=np.float64)
        frac = None if box_a is None else coord @ np.linalg.inv(box_a)
        for s in shifts:
            if box_a is None:
                dcart = coord[jj] - coord[ii]
            else:
                dcart = (frac[jj] - frac[ii] + s.astype(np.float64)) @ box_a
            r = np.linalg.norm(dcart, axis=1)
            msk = r > _PAIR_TINY
            if rmax > 0.0:
                msk &= r <= rmax + tol
            ci.append(ii[msk])
            cj.append(jj[msk])
            cs.append(np.repeat(s[None, :], int(msk.sum()), axis=0))
            cr.append(r[msk])
    if not ci:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros((0, 3), dtype=np.int64), np.zeros(0)
    ci_a = np.concatenate(ci)
    cj_a = np.concatenate(cj)
    cs_a = np.concatenate(cs).reshape(-1, 3)
    cr_a = np.concatenate(cr)
    elem_i = elems[ci_a]
    elem_j = elems[cj_a]
    value = np.zeros(ci_a.size, dtype=np.float64)
    matched = np.zeros(ci_a.size, dtype=bool)
    # |r - distance| of the winning term, how many terms tie at it
    best_gap = np.full(ci_a.size, np.inf)
    best_cnt = np.zeros(ci_a.size, dtype=np.int64)
    for ea, eb, ai, aj, dist, val in v_terms:
        m = ((elem_i == ea) & (elem_j == eb)) | ((elem_i == eb) & (elem_j == ea))
        # a term without a distance is the fallback: infinite gap
        gap = np.abs(cr_a - dist) if dist > 0.0 else np.full(ci_a.size, np.inf)
        if dist > 0.0:
            m &= gap <= tol
        if ai >= 1 and aj >= 1:
            # atom i with any image of atom j, and atom j with any image of atom i
            m &= ((ci_a == ai - 1) & (cj_a == aj - 1)) | (
                (ci_a == aj - 1) & (cj_a == ai - 1)
            )
        elif ai >= 1:
            m &= (ci_a == ai - 1) | (cj_a == ai - 1)
        elif aj >= 1:
            m &= (cj_a == aj - 1) | (ci_a == aj - 1)
        closer = m & ((gap < best_gap) | (best_cnt == 0))
        tie = m & (gap == best_gap) & (best_cnt > 0)
        value[tie] = (value[tie] * best_cnt[tie] + val) / (best_cnt[tie] + 1)
        best_cnt[tie] += 1
        value[closer] = val
        best_cnt[closer] = 1
        best_gap[closer] = gap[closer]
        matched |= m
    return ci_a[matched], cj_a[matched], cs_a[matched], value[matched]
