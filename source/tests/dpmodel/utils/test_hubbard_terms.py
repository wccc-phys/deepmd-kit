# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests of the Hubbard term codec, layout helpers and label assignment."""

import numpy as np
import pytest

from deepmd.dpmodel.utils.hubbard_terms import (
    DIST_TOL,
    TERM_WIDTH,
    TermsExpanded,
    channel_code,
    collect_channels,
    decode_channel,
    expand_terms,
    format_channel,
    format_term,
    is_term_table,
    parse_channel,
    parse_term,
    remap_term_types,
    term_rows,
)

TM_NIO = ["O", "Ni"]  # Ni-3d is 233 here, as in the design doc
TM_NO = ["Ni", "O"]  # Ni-3d is 133 here
BOX6 = np.eye(3) * 6.0

PARSE_CASES = [
    ("Ni-3d,U,5.3485", TM_NIO, [233.0, 0.0, 0.0, 0.0, 0.0, 5.3485]),
    ("U-5f,U,1,2.18", ["U"], [154.0, 0.0, 1.0, 0.0, 0.0, 2.18]),
    ("Ni-3d,Ni-3d,V,-0.8643", TM_NIO, [233.0, 233.0, 0.0, 0.0, 0.0, -0.8643]),
    ("V-3d,V-3d,3.68,V,-0.2798", ["V", "O"], [133.0, 133.0, 0.0, 0.0, 3.68, -0.2798]),
    (
        "Fe-3d,Fe-3d,1,3,3.5,V,-0.06",
        ["Fe", "O"],
        [133.0, 133.0, 1.0, 3.0, 3.5, -0.06],
    ),
    ("1-3-3,2-2-2,V,-0.5", None, [133.0, 222.0, 0.0, 0.0, 0.0, -0.5]),
]


def _rows(*rows: list[float]) -> np.ndarray:
    """Term rows as an (m, 6) array."""
    if not rows:
        return np.zeros((0, TERM_WIDTH))
    return np.array(rows, dtype=np.float64)


def _expand(
    rows: list[list[float]],
    atype: list[int],
    coord: list[list[float]],
    box: np.ndarray | None = BOX6,
    **kwargs: float,
) -> TermsExpanded:
    """expand_terms on a small cell with the Ni/O type map."""
    return expand_terms(
        _rows(*rows),
        TM_NO,
        np.array(atype),
        np.array(coord, dtype=np.float64),
        box=box,
        **kwargs,
    )


def _pair_set(ex: TermsExpanded) -> set[tuple[int, int, tuple[int, int, int], float]]:
    """The matched pairs as a set of (i, j, shift, value)."""
    return {
        (int(i), int(j), tuple(int(v) for v in s), round(float(v), 10))
        for (i, j, s, v) in zip(
            ex.pair_i, ex.pair_j, ex.pair_shift, ex.pair_value, strict=False
        )
    }


def test_channel_code_round_trip() -> None:
    assert channel_code(2, 3, 2) == 233
    assert channel_code(1, 2, 1) == 122
    for x in range(1, 4):
        for n in range(1, 8):
            for l in range(5):
                assert decode_channel(channel_code(x, n, l)) == (x, n, l)


@pytest.mark.parametrize("code", [0, 5, 99, 100, 105, 110])
def test_decode_channel_errors(code: int) -> None:
    with pytest.raises(ValueError):
        decode_channel(code)


def test_channel_names() -> None:
    assert format_channel(233) == "2-3-3"
    assert format_channel(233, TM_NIO) == "Ni-3d"
    assert format_channel(222, ["Co", "O"]) == "O-2p"
    assert parse_channel("2-3-3") == 233
    assert parse_channel("Ni-3d", TM_NIO) == 233
    assert parse_channel("O-2p", ["Co", "O"]) == 222
    assert parse_channel("1-3-3", TM_NIO) == parse_channel("O-3d", TM_NIO)


@pytest.mark.parametrize(
    "text,tm",
    [
        ("Ni-3d", None),
        ("Xe-3d", TM_NIO),
        ("Ni-9z", TM_NIO),
        ("Ni3d", TM_NIO),
        ("Ni-33", TM_NIO),
        ("1-0-3", None),
        ("1-3", None),
        ("1-3-3-4", None),
    ],
)
def test_parse_channel_errors(text: str, tm: list[str] | None) -> None:
    with pytest.raises(ValueError):
        parse_channel(text, tm)


@pytest.mark.parametrize("text,tm,row", PARSE_CASES)
def test_parse_term(text: str, tm: list[str] | None, row: list[float]) -> None:
    assert parse_term(text, tm) == row


@pytest.mark.parametrize("text,tm,row", PARSE_CASES)
def test_format_term_round_trip(
    text: str, tm: list[str] | None, row: list[float]
) -> None:
    assert format_term(np.array(row), tm) == text
    assert parse_term(format_term(row, tm), tm) == row


def test_numeric_channel_equals_element_orbital() -> None:
    tm = ["Co", "O"]
    assert parse_term("1-3-3,2-2-2,V,-0.5", tm) == parse_term("Co-3d,O-2p,V,-0.5", tm)


@pytest.mark.parametrize(
    "text",
    [
        "Ni-3d,U",
        "Ni-3d",
        "Ni-3d,V,-1.0",
        "Ni-3d,Ni-3d,U,-1.0",
        "Ni-3d,Ni-3d,1,2,V,-0.1",
        "Ni-3d,U,0,5.0",
        "Ni-3d,U,-1,5.0",
        "Ni-3d,U,x,5.0",
        "Ni-3d,Ni-3d,-3.0,V,-0.1",
        "Ni-3d,Ni-3d,-1,2,3.5,V,-0.1",
        "garbage",
        "Ni-3d,U,5.3485,extra",
    ],
)
def test_parse_term_errors(text: str) -> None:
    with pytest.raises(ValueError):
        parse_term(text, TM_NIO)


def test_format_term_errors() -> None:
    with pytest.raises(ValueError):
        format_term(np.zeros(TERM_WIDTH))
    with pytest.raises(ValueError):
        format_term(np.zeros(2))


def test_is_term_table() -> None:
    assert is_term_table(np.zeros((3, 7, TERM_WIDTH)))
    assert is_term_table(np.zeros((1, 1, TERM_WIDTH)))
    assert not is_term_table(np.zeros((3, 7, 5)))
    assert not is_term_table(np.zeros((3, 6)))
    assert not is_term_table(np.zeros(TERM_WIDTH))
    assert not is_term_table(np.zeros((2, 2, TERM_WIDTH, 1)))


def test_term_rows() -> None:
    table = np.zeros((4, TERM_WIDTH))
    table[1] = [133, 0, 0, 0, 0, 5.0]
    table[3] = [133, 133, 0, 0, 2.96, -0.86]
    rows = term_rows(table)
    assert rows.shape == (2, TERM_WIDTH)
    assert rows[0][0] == 133
    assert rows[0][5] == 5.0
    assert rows[1][4] == 2.96
    assert term_rows(np.zeros((2, TERM_WIDTH))).shape == (0, TERM_WIDTH)
    with pytest.raises(ValueError):
        term_rows(np.zeros((2, 5)))


def test_collect_channels() -> None:
    table = np.zeros((2, 3, TERM_WIDTH))
    table[0, 0] = [233, 0, 0, 0, 0, 5.0]
    table[0, 1] = [233, 233, 0, 0, 2.96, -0.86]
    table[1, 0] = [122, 122, 0, 0, 0, -0.3]
    table[1, 1] = [233, 0, 2, 0, 0, 4.0]
    assert collect_channels(table, TM_NIO) == [("Ni", 3, 2), ("O", 2, 1)]
    with pytest.raises(ValueError):
        collect_channels(np.full((1, 1, TERM_WIDTH), 313.0), TM_NIO)
    with pytest.raises(ValueError):
        collect_channels(np.zeros((2, 2)), TM_NIO)


def test_remap_term_types() -> None:
    rows = _rows([233, 0, 1, 0, 0, 5.0], [0] * TERM_WIDTH, [122, 122, 0, 0, 0, -0.3])
    out = remap_term_types(rows, TM_NIO, ["Ni", "O"])
    assert out[0].tolist() == [133, 0, 1, 0, 0, 5.0]
    assert not out[1].any()
    assert out[2].tolist() == [222, 222, 0, 0, 0, -0.3]
    with pytest.raises(ValueError):
        remap_term_types(rows, TM_NIO, ["Ni", "Cl"])


def test_expand_u_all() -> None:
    ex = _expand(
        [[133, 0, 0, 0, 0, 5.3485]], [0, 0, 1], [[0, 0, 0], [2, 0, 0], [1, 1, 1]]
    )
    np.testing.assert_allclose(ex.u_label, [5.3485, 5.3485, np.nan])
    np.testing.assert_array_equal(ex.u_mask, [True, True, False])
    assert ex.pair_i.size == 0
    assert ex.pair_shift.shape == (0, 3)


def test_expand_u_atom() -> None:
    ex = _expand(
        [[133, 0, 2, 0, 0, 2.18035]], [0, 0, 1], [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    )
    np.testing.assert_allclose(ex.u_label, [np.nan, 2.18035, np.nan])
    np.testing.assert_array_equal(ex.u_mask, [False, True, False])
    # an atom index beyond the cell matches nothing
    ex2 = _expand(
        [[133, 0, 4, 0, 0, 2.0]], [0, 0, 1], [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    )
    assert not ex2.u_mask.any()


def test_expand_u_last_wins() -> None:
    ex = _expand([[133, 0, 0, 0, 0, 4.0], [133, 0, 0, 0, 0, 6.0]], [0], [[0, 0, 0]])
    np.testing.assert_allclose(ex.u_label, [6.0])
    assert ex.u_mask[0]


def test_expand_v_all_nonperiodic() -> None:
    ex = _expand(
        [[133, 133, 0, 0, 0, -0.5]],
        [0, 0, 1],
        [[0, 0, 0], [1.5, 0, 0], [0.5, 1, 0]],
        box=None,
    )
    assert _pair_set(ex) == {(0, 1, (0, 0, 0), -0.5), (1, 0, (0, 0, 0), -0.5)}


def test_expand_v_distance() -> None:
    coord = [[0, 0, 0], [2.9, 0, 0]]
    ex = _expand([[133, 133, 0, 0, 2.9, -0.8643]], [0, 0], coord)
    assert _pair_set(ex) == {
        (0, 1, (0, 0, 0), -0.8643),
        (1, 0, (0, 0, 0), -0.8643),
    }
    # outside the window of the pair distance
    assert _expand([[133, 133, 0, 0, 2.7, -0.5]], [0, 0], coord).pair_i.size == 0
    # inside by 1 mA, outside by 11 mA
    assert _expand([[133, 133, 0, 0, 2.899, -0.5]], [0, 0], coord).pair_i.size == 2
    assert _expand([[133, 133, 0, 0, 2.889, -0.5]], [0, 0], coord).pair_i.size == 0
    assert DIST_TOL == 0.01


def test_expand_v_atom_restriction() -> None:
    coord = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    ex = _expand([[133, 133, 1, 3, 2.0, -0.1]], [0, 0, 0], coord)
    assert _pair_set(ex) == {(0, 2, (0, 0, 0), -0.1), (2, 0, (0, 0, 0), -0.1)}


def test_expand_v_nearest_distance_wins() -> None:
    # two shells both inside the window: the nearer term wins, whatever the order
    coord = [[0, 0, 0], [2.95, 0, 0]]
    near, far = [133, 133, 0, 0, 2.9, -0.5], [133, 133, 0, 0, 3.1, -0.6]
    want = {(0, 1, (0, 0, 0), -0.5), (1, 0, (0, 0, 0), -0.5)}
    assert _pair_set(_expand([near, far], [0, 0], coord, box=None, tol=0.2)) == (want)
    assert _pair_set(_expand([far, near], [0, 0], coord, box=None, tol=0.2)) == (want)


def test_expand_v_exact_tie_is_averaged() -> None:
    coord = [[0, 0, 0], [3.0, 0, 0]]
    left = [133, 133, 0, 0, 2.0, -0.5]
    right = [133, 133, 0, 0, 4.0, -0.7]
    want = {(0, 1, (0, 0, 0), -0.6), (1, 0, (0, 0, 0), -0.6)}
    assert _pair_set(_expand([left, right], [0, 0], coord, box=None, tol=2.0)) == want
    assert _pair_set(_expand([right, left], [0, 0], coord, box=None, tol=2.0)) == want


def test_expand_v_distance_beats_catch_all() -> None:
    # candidate pairs are enumerated up to the largest term distance, so the
    # catch-all term only reaches pairs inside that range
    coord = [[0, 0, 0], [2.9, 0, 0], [2.0, 0, 0]]
    catch_all = [133, 133, 0, 0, 0, -9.0]
    shell = [133, 133, 0, 0, 2.9, -0.5]
    got = _pair_set(_expand([catch_all, shell], [0, 0, 0], coord, box=None))
    assert (0, 1, (0, 0, 0), -0.5) in got
    assert (1, 0, (0, 0, 0), -0.5) in got
    assert (0, 2, (0, 0, 0), -9.0) in got
    # the reverse order gives the same assignment
    got_rev = _pair_set(_expand([shell, catch_all], [0, 0, 0], coord, box=None))
    assert got_rev == got
    # the catch-all term alone reaches every pair of the two channels
    alone = _pair_set(_expand([catch_all], [0, 0, 0], coord, box=None))
    assert (0, 1, (0, 0, 0), -9.0) in alone and len(alone) == 6


def test_expand_zero_rule() -> None:
    # a term for O-2p pairs cannot match a cell of two Ni atoms
    ex = _expand([[233, 233, 0, 0, 0, -0.3]], [0, 0], [[0, 0, 0], [2, 0, 0]], box=None)
    assert ex.pair_i.size == 0
    np.testing.assert_array_equal(ex.u_mask, [False, False])
    # and a distance term that matches no distance leaves the pairs absent
    ex2 = _expand([[133, 133, 0, 0, 3.0, -0.3]], [0, 0], [[0, 0, 0], [2, 0, 0]])
    assert ex2.pair_i.size == 0


def test_expand_v_across_boundary() -> None:
    ex = _expand([[133, 133, 0, 0, 1.0, -0.2]], [0, 0], [[0.5, 0, 0], [5.5, 0, 0]])
    assert _pair_set(ex) == {(0, 1, (-1, 0, 0), -0.2), (1, 0, (1, 0, 0), -0.2)}


def test_expand_non_periodic_vs_periodic() -> None:
    coord = [[0, 0, 0], [10, 0, 0]]
    ex = _expand([[133, 133, 0, 0, 10.0, -0.7]], [0, 0], coord, box=None)
    assert _pair_set(ex) == {(0, 1, (0, 0, 0), -0.7), (1, 0, (0, 0, 0), -0.7)}
    # with a box the pair folds to 2 A through the boundary
    ex2 = _expand([[133, 133, 0, 0, 2.0, -0.7]], [0, 0], coord, box=np.eye(3) * 12.0)
    assert ex2.pair_i.size == 2
    assert np.abs(ex2.pair_value).all() > 0
    # and without the box the image pair does not exist
    assert (
        _expand([[133, 133, 0, 0, 2.0, -0.7]], [0, 0], coord, box=None).pair_i.size == 0
    )


def test_expand_image_cap() -> None:
    with pytest.raises(ValueError):
        _expand(
            [[133, 133, 0, 0, 10.0, -0.5]],
            [0, 0],
            [[0, 0, 0], [0.5, 0, 0]],
            box=np.eye(3),
        )


def test_expand_u_and_v_together() -> None:
    """NiO-like cell: U on both Ni, V on the Ni-Ni pairs at 2.96 A only."""
    coord = [[0, 0, 0], [2.96, 0, 0], [1.48, 1.48, 0], [1.48, 4.44, 0]]
    ex = _expand(
        [[133, 0, 0, 0, 0, 5.3485], [133, 133, 0, 0, 2.96, -0.8643]],
        [0, 0, 1, 1],
        coord,
        box=np.eye(3) * 8.0,
    )
    np.testing.assert_allclose(ex.u_label, [5.3485, 5.3485, np.nan, np.nan])
    np.testing.assert_array_equal(ex.u_mask, [True, True, False, False])
    assert _pair_set(ex) == {
        (0, 1, (0, 0, 0), -0.8643),
        (1, 0, (0, 0, 0), -0.8643),
    }
