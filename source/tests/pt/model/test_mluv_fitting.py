# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the MLUV (Hubbard U and V) fitting type."""

import logging
import os
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.utils.hubbard_terms import (
    DIST_TOL,
    expand_terms,
)
from deepmd.pt.loss.mluv import (
    MLUVLoss,
    assign_term_labels,
)
from deepmd.pt.model.task.fitting import (
    Fitting,
)
from deepmd.pt.model.task.mluv import (
    MLUVFitting,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.utils.argcheck import (
    Argument,
    fitting_mluv,
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

DEVICE = env.DEVICE

log = logging.getLogger(__name__)

TYPE_MAP = ["Ni", "O"]
# channel codes in the model type domain: Ni-3d (x=1, n=3, l=2) and O-2p
NI_3D = 133
O_2P = 222


def _make_fitting(ntypes: int = 2, **kw) -> MLUVFitting:
    fit = MLUVFitting(
        ntypes=ntypes,
        dim_descrpt=8,
        neuron=[8, 8],
        v_neuron=[8, 8],
        v_dim_embd=4,
        type_map=TYPE_MAP[:ntypes],
        **kw,
    )
    fit.set_channels([("Ni", 3, 2), ("O", 2, 1)], 4.0, 6)
    return fit.to(DEVICE)


def test_mluv_registered():
    """MLUV fitting type should be registered."""
    assert "mluv" in Fitting.get_plugins()


def test_mluv_forward_shape():
    """The output carries U plus one V per slot, and the geometry helper."""
    fit = _make_fitting()
    nf, nloc, nv = 2, 4, 6
    desc = torch.randn(nf, nloc, 8, device=DEVICE)
    atype = torch.tensor([[0, 0, 1, 1], [1, 0, 1, 0]], device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    nlist[:, :, 0] = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], device=DEVICE)
    ext = torch.randn(nf, nloc + 2, 3, device=DEVICE)
    mapping = torch.arange(nloc + 2, device=DEVICE)[None, :].expand(nf, -1)
    fit.set_pair_geometry(nlist, ext, mapping)
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    assert out["uparam"].shape == (nf, nloc, 1 + nv)
    assert out["pair_geom"].shape == (nf, nloc, nv, 4)
    od = fit.output_def().get_data()
    assert od["uparam"].shape == [1 + nv]
    assert od["pair_geom"].shape == [nv, 4]


def test_mluv_symmetric_pair():
    """V_ik == V_ji on a symmetric toy cell."""
    fit = _make_fitting()
    fit.eval()
    nf, nloc, nv = 1, 2, 6
    desc = torch.randn(nf, nloc, 8, device=DEVICE)
    atype = torch.zeros(nf, nloc, dtype=torch.long, device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    # atom 0 sees atom 1 in slot 0; atom 1 sees atom 0 in slot 0
    nlist[0, 0, 0] = 1
    nlist[0, 1, 0] = 0
    ext = torch.zeros(nf, 2, 3, device=DEVICE)
    ext[0, 1, 0] = 2.0
    mapping = torch.arange(nloc, device=DEVICE)[None, :]
    fit.set_pair_geometry(nlist, ext, mapping)
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    v_ik = out["uparam"][0, 0, 1]
    v_ji = out["uparam"][0, 1, 1]
    assert torch.allclose(v_ik, v_ji, atol=1e-10)
    # the same distance in the slot geometry of both ends
    assert float(out["pair_geom"][0, 0, 0, 0]) == pytest.approx(2.0, abs=1e-6)
    assert float(out["pair_geom"][0, 1, 0, 0]) == pytest.approx(2.0, abs=1e-6)


def test_mluv_zero_padding_and_no_channel():
    """Slots of padding neighbors and of neighbors without a channel are 0."""
    fit = _make_fitting()
    fit.eval()
    nf, nloc, nv = 1, 4, 6
    desc = torch.randn(nf, nloc, 8, device=DEVICE)
    # types 0=Ni (channel), 1=O (channel): all atoms carry a channel here;
    # the fitting type map has no channel for a third type, so build the
    # geometry so that one neighbor maps to a padding slot
    atype = torch.tensor([[0, 1, 0, 1]], device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    ext = torch.randn(nf, nloc, 3, device=DEVICE)
    mapping = torch.arange(nloc, device=DEVICE)[None, :]
    fit.set_pair_geometry(nlist, ext, mapping)
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    assert torch.all(out["uparam"][:, :, 1:] == 0)
    assert torch.all(out["pair_geom"][..., 2] == -1)

    # a slot on a real neighbor of a channel element gives a value
    nlist[0, 0, 0] = 1
    ext[0, 1, 0] = 1.5
    fit.set_pair_geometry(nlist, ext, mapping)
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    assert float(out["uparam"][0, 0, 1]) != 0.0
    assert int(out["pair_geom"][0, 0, 0, 2]) == 1  # O-2p channel id
    # and the U of an atom whose element carries no channel is 0: use a
    # fitting whose channel table covers only Ni
    fit2 = MLUVFitting(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        v_neuron=[8, 8],
        v_dim_embd=4,
        type_map=["Ni", "H"],
    )
    fit2.set_channels([("Ni", 3, 2)], 4.0, 6)
    fit2.eval()
    atype2 = torch.tensor([[0, 1, 1, 1]], device=DEVICE)
    nlist2 = torch.full((nf, nloc, 6), -1, dtype=torch.long, device=DEVICE)
    nlist2[0, 1, 0] = 0
    ext2 = torch.zeros(nf, nloc, 3, device=DEVICE)
    ext2[0, 0, 0] = 1.5
    fit2.set_pair_geometry(nlist2, ext2, torch.arange(nloc, device=DEVICE)[None, :])
    out2 = fit2(
        torch.randn(nf, nloc, 8, device=DEVICE),
        atype2,
        fparam=torch.zeros(nf, 1, device=DEVICE),
    )
    # U of H atoms (no channel) is 0; the Ni atom keeps a value
    assert torch.all(out2["uparam"][0, 1:, 0] == 0)
    assert float(out2["uparam"][0, 0, 0]) != 0.0
    # V on H ends is 0
    assert torch.all(out2["uparam"][:, :, 1:] == 0)


def test_mluv_nlist_permutation_invariance():
    """Permuting the nlist slots permutes the V values, nothing else."""
    fit = _make_fitting()
    fit.eval()
    nf, nloc, nv = 1, 4, 6
    torch.manual_seed(7)
    desc = torch.randn(nf, nloc, 8, device=DEVICE)
    atype = torch.tensor([[0, 1, 0, 1]], device=DEVICE)
    ext = torch.randn(nf, nloc + 3, 3, device=DEVICE)
    mapping = torch.tensor([[0, 1, 2, 3, 1, 2, 0]], device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    slots = [(0, 1), (0, 2), (1, 0), (2, 3), (3, 2)]
    for kk, (ii, jj) in enumerate(slots):
        nlist[0, ii, kk] = jj
    fit.set_pair_geometry(nlist, ext, mapping)
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))

    perm = torch.tensor([2, 0, 1, 5, 3, 4], device=DEVICE)
    nlist_p = nlist[:, :, perm]
    fit.set_pair_geometry(nlist_p, ext, mapping)
    out_p = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))

    def slot_set(o):
        res = set()
        for ii in range(nloc):
            for kk in range(nv):
                if o["pair_geom"][0, ii, kk, 2] >= 0:
                    res.add(
                        (
                            ii,
                            int(o["pair_geom"][0, ii, kk, 3]),
                            round(float(o["uparam"][0, ii, 1 + kk]), 8),
                        )
                    )
        return res

    assert slot_set(out) == slot_set(out_p)
    # U unchanged
    assert torch.allclose(out["uparam"][..., :1], out_p["uparam"][..., :1])


def _toy_terms() -> np.ndarray:
    """Term rows of one toy frame covering every rule (model type domain).

    Toy structure: Ni at 0 and 1.5 A, O at 2.0 A (from Ni 0) and 2.05 A
    (from Ni 1).  The single-atom-pair V term names atoms 1 and 3 (1-based),
    i.e. the local pair (0, 2) at 2.0 A.
    """
    rows = [
        # U all atoms of Ni-3d
        [NI_3D, 0, 0, 0, 0, 5.0],
        # U of the single atom 1 (Ni): last matching term wins
        [NI_3D, 0, 1, 0, 0, 4.0],
        # V Ni-Ni, all pairs
        [NI_3D, NI_3D, 0, 0, 0, -0.5],
        # V Ni-O, every pair (catch-all)
        [NI_3D, O_2P, 0, 0, 0, 0.3],
        # V Ni-O, single atom pair (1, 3) at their distance 2.0: the
        # distance-specific term beats the catch-all for that pair
        [NI_3D, O_2P, 1, 3, 2.0, 0.7],
        # padding
        [0, 0, 0, 0, 0, 0.0],
    ]
    return np.array(rows, dtype=np.float64)


def _toy_structure() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.5, 2.05, 0.0],
        ]
    )
    atype = np.array([0, 0, 1, 1])
    box = np.eye(3) * 6.0
    return coord, atype, box


def test_assign_term_labels_matches_numpy():
    """The torch label assignment agrees with the numpy reference.

    Covers the U rules (all atoms / single atom / last wins), the V rules
    (both directions, distance window, atom pair, zero rule) and the
    nearest-distance priority of the V terms.
    """
    coord, atype, box = _toy_structure()
    rows = _toy_terms()
    natoms = len(atype)

    ref = expand_terms(rows, TYPE_MAP, atype, coord, box)

    # torch side: enumerate all ordered pairs as nlist slots
    pairs = [(i, j) for i in range(natoms) for j in range(natoms) if i != j]
    nf, nloc, nv = 1, natoms, len(pairs)
    terms = torch.tensor(rows[None], dtype=env.GLOBAL_PT_FLOAT_PRECISION, device=DEVICE)
    dist = torch.zeros(nf, nloc, nv, device=DEVICE)
    cid_i = torch.zeros(nf, nloc, dtype=torch.long, device=DEVICE)
    cid_j = torch.zeros(nf, nloc, nv, dtype=torch.long, device=DEVICE)
    j_loc = torch.zeros(nf, nloc, nv, dtype=torch.long, device=DEVICE)
    # channel of every atom first: Ni-3d for the Ni atoms, O-2p for the O
    cid_i[0] = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=DEVICE)
    for kk, (i, j) in enumerate(pairs):
        dist[0, i, kk] = float(np.linalg.norm(coord[j] - coord[i]))
        cid_j[0, i, kk] = cid_i[0, j]
        j_loc[0, i, kk] = j
    channel_of_type = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)

    u_label, u_mask, v_label, v_mask, v_listed = assign_term_labels(
        terms, dist, cid_i, cid_j, j_loc, channel_of_type
    )

    # U: the single-atom term names atom 1 (1-based), i.e. local atom 0, and
    # comes later, so atom 0 gets 4.0; atom 1 keeps the all-atom term (5.0).
    # O atoms carry no U.
    assert u_mask[0].tolist() == [True, True, False, False]
    assert float(u_label[0, 0]) == pytest.approx(4.0)
    assert float(u_label[0, 1]) == pytest.approx(5.0)
    np.testing.assert_allclose(
        ref.u_label[ref.u_mask], u_label[0][u_mask[0]].cpu().numpy(), rtol=1e-10
    )

    # V: every matched pair of the reference appears in the torch slots with
    # the same value.  The numpy reference enumerates pairs only up to the
    # largest specific term distance (2.0 + tol), so the comparison is
    # restricted to that range; the torch slots beyond it carry the
    # catch-all term (0.3), and the pair type with no term (O-O) carries 0.
    assert torch.all(v_mask[0])
    ref_pairs = {}
    for i, j, v in zip(ref.pair_i, ref.pair_j, ref.pair_value, strict=True):
        ref_pairs[frozenset([int(i), int(j)])] = float(v)
    rmax = 2.0 + DIST_TOL
    torch_pairs = {}
    for kk, (i, j) in enumerate(pairs):
        if float(dist[0, i, kk]) <= rmax and float(v_label[0, i, kk]) != 0.0:
            torch_pairs[frozenset([i, j])] = float(v_label[0, i, kk])
    assert torch_pairs.keys() == ref_pairs.keys()
    for key, value in ref_pairs.items():
        assert torch_pairs[key] == pytest.approx(value, abs=1e-10)
    # catch-all pairs beyond the enumerated range
    for i, j in [(0, 3), (1, 2), (1, 3), (2, 1), (3, 0), (3, 1)]:
        assert float(v_label[0, i, pairs.index((i, j))]) == pytest.approx(0.3)

    # the zero rule: a pair type with no term (O-O) labels 0, and is not a
    # value of the table; every Ni-Ni and Ni-O slot is one
    assert float(v_label[0, 2, pairs.index((2, 3))]) == 0.0
    for i, j in pairs:
        listed = bool(v_listed[0, i, pairs.index((i, j))])
        assert listed == (atype[i] == 0 or atype[j] == 0)


def test_assign_term_labels_partly_listed_shell():
    """A pair without a term that lies in a shell the table lists in part
    (hp.x reports the nearest image of every pair of atoms only) gets no
    label; away from every listed distance of its channel pair it keeps 0.

    Toy structure: Ni at 0 and 1.5 A, O at 2.0 A (from Ni 0) and 2.05 A
    (from Ni 1).  The table lists Ni-O at 2.0 A only.
    """
    coord, atype, box = _toy_structure()
    natoms = len(atype)
    pairs = [(i, j) for i in range(natoms) for j in range(natoms) if i != j]
    nf, nloc, nv = 1, natoms, len(pairs)
    dist = torch.zeros(nf, nloc, nv, device=DEVICE)
    cid_i = torch.zeros(nf, nloc, dtype=torch.long, device=DEVICE)
    cid_j = torch.zeros(nf, nloc, nv, dtype=torch.long, device=DEVICE)
    j_loc = torch.zeros(nf, nloc, nv, dtype=torch.long, device=DEVICE)
    cid_i[0] = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=DEVICE)
    for kk, (i, j) in enumerate(pairs):
        dist[0, i, kk] = float(np.linalg.norm(coord[j] - coord[i]))
        cid_j[0, i, kk] = cid_i[0, j]
        j_loc[0, i, kk] = j
    channel_of_type = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)

    def slot(i, j) -> tuple:
        return (0, i, pairs.index((i, j)))

    def run(rows, **kwargs) -> tuple:
        terms = torch.tensor([rows], dtype=env.GLOBAL_PT_FLOAT_PRECISION, device=DEVICE)
        return assign_term_labels(
            terms, dist, cid_i, cid_j, j_loc, channel_of_type, **kwargs
        )[2:]

    # Ni 0 - O 2 at 2.0 A: listed; Ni 1 - O 3 at 2.05 A: in the shell, no
    # label; Ni 0 - O 3 at 2.54 A and Ni 1 - O 2 at 2.5 A: the label 0 stays
    v_label, v_mask, v_listed = run([[NI_3D, O_2P, 0, 0, 2.0, 0.7]])
    assert bool(v_mask[slot(0, 2)]) and bool(v_listed[slot(0, 2)])
    assert float(v_label[slot(0, 2)]) == pytest.approx(0.7)
    assert bool(v_listed[slot(2, 0)])
    assert not bool(v_mask[slot(1, 3)]) and not bool(v_listed[slot(1, 3)])
    assert not bool(v_mask[slot(3, 1)])
    for s in (slot(0, 3), slot(1, 2), slot(3, 0), slot(2, 1)):
        assert bool(v_mask[s]) and not bool(v_listed[s])
        assert float(v_label[s]) == 0.0
    # a channel pair without a term keeps 0 on every pair
    for s in (slot(0, 1), slot(1, 0), slot(2, 3), slot(3, 2)):
        assert bool(v_mask[s]) and float(v_label[s]) == 0.0

    # a window narrower than the gap leaves the pair of the shell to 0
    v_label, v_mask, _ = run([[NI_3D, O_2P, 0, 0, 2.0, 0.7]], shell_tol=0.03)
    assert bool(v_mask[slot(1, 3)]) and float(v_label[slot(1, 3)]) == 0.0

    # the window does not look at the atoms a term names: the pair at
    # 2.05 A is near the listed distance whoever the term names
    v_label, v_mask, v_listed = run([[NI_3D, O_2P, 1, 3, 2.0, 0.7]])
    assert bool(v_listed[slot(0, 2)]) and float(v_label[slot(0, 2)]) == pytest.approx(
        0.7
    )
    assert not bool(v_mask[slot(1, 3)])


def test_assign_term_labels_nearest_distance():
    """Among matching V terms the smallest |r - distance| wins, and exact
    ties take the mean; the row order does not matter.
    """
    coord, atype, box = _toy_structure()
    natoms = len(atype)
    # atom 0 (Ni) - atom 2 (O) at 1.5; atom 0 - atom 3 (O) at ~2.12
    # two shells around the true distance plus the distance-0 catch-all;
    # the r02 + 0.004 shell is the nearer candidate for the pair (0, 2)
    r02 = float(np.linalg.norm(coord[2] - coord[0]))
    ni_o = [
        [NI_3D, O_2P, 0, 0, r02 - 0.008, 10.0],
        [NI_3D, O_2P, 0, 0, r02 + 0.004, 20.0],
        [NI_3D, O_2P, 0, 0, 0.0, 99.0],
    ]

    pairs = [(i, j) for i in range(natoms) for j in range(natoms) if i != j]
    nf, nloc, nv = 1, natoms, len(pairs)

    def run(rows):
        terms = torch.tensor([rows], dtype=env.GLOBAL_PT_FLOAT_PRECISION, device=DEVICE)
        dist = torch.zeros(nf, nloc, nv, device=DEVICE)
        cid_i = torch.zeros(nf, nloc, dtype=torch.long, device=DEVICE)
        cid_j = torch.zeros(nf, nloc, nv, dtype=torch.long, device=DEVICE)
        j_loc = torch.zeros(nf, nloc, nv, dtype=torch.long, device=DEVICE)
        cid_i[0] = torch.where(
            torch.tensor(atype, device=DEVICE) == 0,
            torch.zeros_like(cid_i[0]),
            torch.ones_like(cid_i[0]),
        )
        for kk, (i, j) in enumerate(pairs):
            dist[0, i, kk] = float(np.linalg.norm(coord[j] - coord[i]))
            cid_j[0, i, kk] = cid_i[0, j]
            j_loc[0, i, kk] = j
        channel_of_type = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
        _, _, v_label, _, _ = assign_term_labels(
            terms, dist, cid_i, cid_j, j_loc, channel_of_type
        )
        return v_label

    kk02 = pairs.index((0, 2))
    kk03 = pairs.index((0, 3))
    # nearest-distance rule: the shell nearer to r02 wins
    out = run(ni_o)
    assert float(out[0, 0, kk02]) == pytest.approx(20.0)  # gap 0.004 beats 0.008
    # the catch-all term wins for the pair that matches no shell
    assert float(out[0, 0, kk03]) == pytest.approx(99.0)

    # exact tie: two shells symmetric around the pair distance -> mean;
    # the row order must not matter
    tie = [
        [NI_3D, O_2P, 0, 0, r02 + 0.005, 10.0],
        [NI_3D, O_2P, 0, 0, r02 - 0.005, 20.0],
    ]
    assert float(run(tie)[0, 0, kk02]) == pytest.approx(15.0)
    tie_rev = tie[::-1]
    assert float(run(tie_rev)[0, 0, kk02]) == pytest.approx(15.0)

    # distance-0 terms alone: every pair takes the catch-all value
    zero_only = [[NI_3D, O_2P, 0, 0, 0.0, 7.0]]
    out = run(zero_only)
    assert float(out[0, 0, kk02]) == pytest.approx(7.0)
    assert float(out[0, 0, kk03]) == pytest.approx(7.0)

    # numpy reference agrees under the new nearest-distance semantics
    ref = expand_terms(np.array(ni_o, dtype=np.float64), TYPE_MAP, atype, coord, box)
    ref_pairs = {
        frozenset([int(i), int(j)]): float(v)
        for i, j, v in zip(ref.pair_i, ref.pair_j, ref.pair_value, strict=True)
    }
    out = run(ni_o)
    assert ref_pairs[frozenset([0, 2])] == pytest.approx(
        float(out[0, 0, kk02]), abs=1e-10
    )


def test_mluv_loss_masking():
    """The loss runs on the labeled atoms and channel slots only."""
    from deepmd.pt.model.model import (
        get_standard_model,
    )

    params = {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "se_e2_a",
            "rcut": 4.0,
            "rcut_smth": 0.8,
            "neuron": [4, 4],
            "axis_neuron": 2,
            "sel": [6, 6],
            "seed": 1,
        },
        "fitting_net": {
            "type": "mluv",
            "neuron": [8, 8],
            "v_neuron": [8, 8],
            "v_dim_embd": 4,
            "numb_fparam": 1,
        },
    }
    model = get_standard_model(params).to(DEVICE)
    fit = model.atomic_model.fitting_net
    fit.set_channels([("Ni", 3, 2), ("O", 2, 1)], 4.0, 12)
    model.eval()
    nf, nloc = 1, 4
    coord = torch.randn(nf, nloc, 3, device=DEVICE) * 0.7
    atype = torch.tensor([[0, 0, 1, 1]], device=DEVICE)
    box = torch.eye(3, device=DEVICE).unsqueeze(0) * 6.0
    input_dict = {
        "coord": coord.view(nf, -1),
        "atype": atype,
        "box": box,
        "fparam": torch.zeros(nf, 1, device=DEVICE),
    }
    sample = [{"coord": input_dict["coord"], "atype": atype, "box": box.view(nf, 9)}]
    model.atomic_model.descriptor.compute_input_stats(sample, None)

    nmax = 3
    rows = np.zeros((1, nmax, 6))
    rows[0, 0] = [NI_3D, 0, 0, 0, 0, 5.0]
    rows[0, 1] = [NI_3D, NI_3D, 0, 0, 0, -0.4]
    label = {"uparam": torch.tensor(rows.reshape(1, -1), device=DEVICE)}
    loss_fn = MLUVLoss(nmax=nmax)
    model_pred, loss, more = loss_fn(input_dict, model, label, natoms=nloc)
    assert "atom_uparam" in model_pred
    assert torch.isfinite(loss)
    assert loss.ndim == 0
    assert "l_mae" in more and "v_mae" in more

    # an all-zero term table labels nothing: the U part drops out and every
    # valid V slot trains towards 0
    empty = {"uparam": torch.zeros(1, nmax * 6, device=DEVICE)}
    _, loss_empty, _ = loss_fn(input_dict, model, empty, natoms=nloc)
    assert torch.isfinite(loss_empty)


def test_mluv_serialize_roundtrip():
    """A configured mluv fitting round-trips with identical predictions."""
    fit = _make_fitting()
    fit.u_avg.copy_(torch.tensor([0.3, -0.1], dtype=fit.prec, device=DEVICE))
    fit.u_std.copy_(torch.tensor([0.5, 2.0], dtype=fit.prec, device=DEVICE))
    fit.v_std.copy_(torch.tensor([0.7], dtype=fit.prec, device=DEVICE))
    nf, nloc, nv = 1, 3, 6
    desc = torch.randn(nf, nloc, 8, device=DEVICE)
    atype = torch.tensor([[0, 1, 0]], device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    nlist[0, 0, 0] = 1
    nlist[0, 1, 0] = 0
    ext = torch.randn(nf, nloc + 1, 3, device=DEVICE)
    mapping = torch.arange(nloc + 1, device=DEVICE)[None, :]
    fit.set_pair_geometry(nlist, ext, mapping)
    with torch.no_grad():
        ref = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))

    dd = fit.serialize()
    assert dd["type"] == "mluv"
    assert dd["channels"] == [["Ni", 3, 2], ["O", 2, 1]]
    assert dd["nv"] == 6
    fit2 = MLUVFitting.deserialize(dd).to(DEVICE)
    fit2.set_pair_geometry(nlist, ext, mapping)
    with torch.no_grad():
        out = fit2(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    torch.testing.assert_close(ref["uparam"], out["uparam"])
    torch.testing.assert_close(ref["pair_geom"], out["pair_geom"])


# ----------------------------------------------------------------------
# trainer level tests
# ----------------------------------------------------------------------

NATOMS = 4
NFRAMES = 6


def _write_system(
    root: Path,
    type_map: list[str],
    term_table: bool = True,
    seed: int = 0,
) -> None:
    """Write a small toy data system with a term-list (or atomic) uparam."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    idx = {el: ii for ii, el in enumerate(type_map)}
    types = [idx["Ni"], idx["Ni"], idx["O"], idx["O"]]
    (root / "type.raw").write_text(" ".join(str(t) for t in types) + "\n")
    set_dir = root / "set.000"
    set_dir.mkdir()
    rng = np.random.RandomState(seed)
    coord = rng.randn(NFRAMES, NATOMS, 3) * 0.8
    np.save(set_dir / "coord.npy", coord.reshape(NFRAMES, -1).astype(np.float64))
    np.save(
        set_dir / "box.npy",
        np.tile(np.eye(3) * 6.0, (NFRAMES, 1, 1)).reshape(NFRAMES, 9),
    )
    np.save(set_dir / "fparam.npy", np.full((NFRAMES, 1), 300.0))
    if term_table:
        # codes refer to the 1-based index in the system's own type map
        x_ni = type_map.index("Ni") + 1
        x_o = type_map.index("O") + 1
        ni = x_ni * 100 + 33  # n=3, l=2 (d)
        o = x_o * 100 + 22  # n=2, l=1 (p)
        rows = np.zeros((NFRAMES, 4, 6))
        rows[:, 0] = [ni, 0, 0, 0, 0, 5.0]
        rows[:, 1] = [ni, ni, 0, 0, 2.9, -0.3]
        # every Ni-O pair carries a V (no distance): the pairs of the random
        # frames are listed, as a term with a fixed distance would not list
        # them
        rows[:, 2] = [ni, o, 0, 0, 0.0, 0.25]
        np.save(set_dir / "uparam.npy", rows.astype(np.float64))
    else:
        values = rng.randn(NFRAMES, NATOMS) * 0.5 + 3.0
        np.save(set_dir / "uparam.npy", values.astype(np.float64))


MLUV_CONFIG = {
    "model": {
        "type_map": TYPE_MAP,
        "descriptor": {
            "type": "se_e2_a",
            "rcut": 4.0,
            "rcut_smth": 0.8,
            "neuron": [8, 8],
            "axis_neuron": 4,
            "sel": [12, 12],
            "seed": 1,
        },
        "fitting_net": {
            "type": "mluv",
            "neuron": [16, 16],
            "v_neuron": [16, 16],
            "v_dim_embd": 4,
            "numb_fparam": 1,
            "seed": 1,
        },
    },
    "learning_rate": {
        "type": "exp",
        "decay_steps": 5000,
        "start_lr": 5e-3,
        "stop_lr": 1e-6,
    },
    "loss": {"type": "mluv"},
    "optimizer": {"type": "Adam", "adam_beta1": 0.9, "adam_beta2": 0.999},
    "training": {
        "training_data": {"systems": [], "batch_size": 2},
        "numb_steps": 40,
        "disp_freq": 10,
        "save_freq": 20,
        "seed": 10,
    },
}


def _record_losses(trainer):
    orig = trainer.loss.forward
    losses = []

    def spy(input_dict, model, label, natoms, **kwargs):
        model_pred, loss, more = orig(input_dict, model, label, natoms, **kwargs)
        losses.append(float(loss))
        return model_pred, loss, more

    trainer.loss.forward = spy
    return losses


def _run_trainer(config, workdir: Path, loss_type: str):
    from deepmd.pt.entrypoints.main import (
        get_trainer,
    )

    config = update_deepmd_input(config, warning=True)
    config = normalize(config, multi_task=False)
    os.chdir(workdir)
    trainer = get_trainer(deepcopy(config))
    losses = _record_losses(trainer)
    trainer.run()
    assert losses, "no loss recorded"
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0], (
        f"loss did not decrease: {losses[:3]} ... {losses[-3:]}"
    )
    return trainer, losses


def test_mluv_trainer_term_table(tmp_path, monkeypatch):
    """A tiny CPU training on term-list data through the real trainer."""
    sys_dir = tmp_path / "data"
    _write_system(sys_dir, TYPE_MAP, term_table=True, seed=0)
    config = deepcopy(MLUV_CONFIG)
    config["training"]["training_data"]["systems"] = [str(sys_dir)]
    monkeypatch.chdir(tmp_path)
    trainer, losses = _run_trainer(config, tmp_path, "mluv")

    fit = trainer.model.atomic_model.fitting_net
    assert fit.nmax == 4
    assert fit.get_channels() == [("Ni", 3, 2), ("O", 2, 1)]
    assert fit.nv == sum(trainer.model.atomic_model.get_sel())
    assert fit.requires_pair_geometry
    # per-channel U statistics were computed from the term values
    assert float(fit.u_std[0]) > 0
    # the V statistics are those of every channel pair: the mean of its
    # terms; the deviation of its terms, but at least a third of the mean
    # (the toy terms give one value per pair, so that third is the deviation)
    # and 1 for a pair without a term
    assert float(fit.v_avg[0]) == pytest.approx(-0.3)
    assert float(fit.v_avg[1]) == pytest.approx(0.25)
    assert float(fit.v_std[0]) == pytest.approx(0.1)
    assert float(fit.v_std[1]) == pytest.approx(0.25 / 3)
    assert float(fit.v_std[3]) == 1.0
    # the checkpoint exists for the freeze test
    assert (tmp_path / "model.ckpt.pt").exists()

    # DeepProperty style evaluation of the trained checkpoint.  Skipped with
    # a clear message while the tree-wide TorchScript blocker (the
    # ``cond: "FittingParams | None"`` annotations) breaks the scripting of
    # every standard pt checkpoint; it comes back automatically once fixed.
    from deepmd.infer.deep_eval import (
        DeepEval,
    )
    from deepmd.infer.model_test.mluv import (
        MLUVTester,
    )
    from deepmd.utils.data import (
        DeepmdData,
    )

    try:
        dp = DeepEval(str(tmp_path / "model.ckpt.pt"))
        tester = MLUVTester(dp)
        data = DeepmdData(str(sys_dir), set_prefix="set", type_map=dp.get_type_map())
        errors = tester.run(data, str(sys_dir), float("inf"), None)
    except RuntimeError as exc:
        if "FittingParams | None" in str(exc):
            log.warning(
                "Skipping the mluv checkpoint evaluation: TorchScript is "
                "broken tree-wide by the cond annotations (%s)",
                str(exc).splitlines()[0],
            )
            return
        raise
    assert "mae_u" in errors and errors["mae_u"][1] > 0
    assert "mae_v" in errors and errors["mae_v"][1] > 0


@pytest.mark.parametrize(
    "sel,width",
    [(141, 142), ([12], 13), ([12, 12], 25), ([12, 12, 8], 33)],
)
def test_output_def_of_a_frozen_mluv_model(sel, width) -> None:
    """The width of `uparam` follows the descriptor's sel, a list or one number."""
    from deepmd.pt.infer.deep_eval import (
        _output_def_from_def_script,
    )

    script = {"descriptor": {"sel": sel}, "fitting_net": {"type": "mluv"}}
    defn = _output_def_from_def_script(script)
    assert defn.get_data()["uparam"].shape == [width]
    assert defn.get_data()["uparam"].intensive is False


def test_mluv_tester_compares_labelled_slots(tmp_path, monkeypatch):
    """The tester compares every labelled V with the prediction of the same slot.

    The labels are laid out on the neighbor list of the model (grouped by
    the neighbor type for se_e2_a).  Laid out on an ungrouped list instead,
    every labelled slot met a padding slot and the predictions read as zero.
    """
    sys_dir = tmp_path / "data"
    _write_system(sys_dir, TYPE_MAP, term_table=True, seed=0)
    # the V of every Ni-O pair: pairs of the random frames are labelled
    set_dir = sys_dir / "set.000"
    rows = np.load(set_dir / "uparam.npy")
    rows[:, 2] = [rows[0, 2, 0], rows[0, 2, 1], 0, 0, 0.0, 0.25]
    np.save(set_dir / "uparam.npy", rows)
    config = deepcopy(MLUV_CONFIG)
    config["training"]["training_data"]["systems"] = [str(sys_dir)]
    monkeypatch.chdir(tmp_path)
    _run_trainer(config, tmp_path, "mluv")

    from deepmd.infer.deep_eval import (
        DeepEval,
    )
    from deepmd.infer.model_test.mluv import (
        MLUVTester,
    )
    from deepmd.utils.data import (
        DeepmdData,
    )

    dp = DeepEval(str(tmp_path / "model.ckpt.pt"))
    tester = MLUVTester(dp)
    data = DeepmdData(str(sys_dir), set_prefix="set", type_map=dp.get_type_map())
    # the fourth argument is the base path of the detail files
    errors = tester.run(data, str(sys_dir), float("inf"), str(tmp_path / "frames"))
    files = sorted(tmp_path.glob("frames.v.out.*"))
    assert files, "no V detail file was written"
    lab = np.concatenate([np.loadtxt(f, ndmin=2)[:, 0] for f in files])
    pred = np.concatenate([np.loadtxt(f, ndmin=2)[:, 1] for f in files])
    labelled = lab != 0.0
    assert labelled.sum() > 0
    assert np.all(pred[labelled] != 0.0), (
        "the V predictions on the labelled slots are all zero: the labels "
        "and the predictions do not describe the same slots"
    )
    # the reported error is the error of these pairs
    assert errors["rmse_v"][1] == lab.size
    assert np.isclose(errors["rmse_v"][0], np.sqrt(np.mean((pred - lab) ** 2)))


def test_mluv_trainer_type_map_conversion(tmp_path, monkeypatch):
    """A system whose type_map.raw differs from the model's trains the same.

    The term codes refer to the system's own type map; the loader converts
    them to the model type domain, so both systems collect the same channel
    table and the loss decreases.
    """
    sys_a = tmp_path / "data_a"
    sys_b = tmp_path / "data_b"
    _write_system(sys_a, TYPE_MAP, term_table=True, seed=0)
    _write_system(sys_b, ["O", "Ni"], term_table=True, seed=1)
    config = deepcopy(MLUV_CONFIG)
    config["training"]["training_data"]["systems"] = [str(sys_a), str(sys_b)]
    monkeypatch.chdir(tmp_path)
    trainer, _ = _run_trainer(config, tmp_path, "mluv")
    fit = trainer.model.atomic_model.fitting_net
    assert fit.get_channels() == [("Ni", 3, 2), ("O", 2, 1)]


def test_mluv_freeze_torchscript(tmp_path, monkeypatch):
    """Freeze the trained mluv model through the normal freeze entry point.

    The scripted model exposes ``get_dim_uparam`` returning 1 + nv and its
    ``forward_lower`` matches the eager model.  Skipped while the tree-wide
    TorchScript blocker (the ``cond: "FittingParams | None"`` annotations in
    make_model.py / base_atomic_model.py, which break scripting of every
    standard pt model) is in place.
    """
    sys_dir = tmp_path / "data"
    _write_system(sys_dir, TYPE_MAP, term_table=True, seed=0)
    config = deepcopy(MLUV_CONFIG)
    config["training"]["training_data"]["systems"] = [str(sys_dir)]
    monkeypatch.chdir(tmp_path)
    trainer, _ = _run_trainer(config, tmp_path, "mluv")
    eager = trainer.model
    eager.eval()

    # tree-wide TorchScript blocker probe: a plain energy model must script
    probe_params = {
        "type_map": ["Fe"],
        "descriptor": {
            "type": "se_e2_a",
            "rcut": 4.0,
            "rcut_smth": 0.8,
            "neuron": [4, 4],
            "axis_neuron": 2,
            "sel": [8],
            "seed": 1,
        },
        "fitting_net": {"neuron": [8, 8]},
    }
    from deepmd.pt.model.model import (
        get_standard_model,
    )

    probe = get_standard_model(probe_params)
    probe.eval()
    probe.atomic_model.descriptor.compute_input_stats(
        [
            {
                "coord": torch.randn(1, 3, dtype=torch.float64, device=DEVICE),
                "atype": torch.zeros(1, 1, dtype=torch.long, device=DEVICE),
                "box": torch.eye(3, dtype=torch.float64, device=DEVICE).view(1, 9),
            }
        ],
        None,
    )
    try:
        torch.jit.script(probe)
    except Exception as exc:
        pytest.skip(
            "TorchScript is broken tree-wide by the cond annotations "
            f"({type(exc).__name__}: {str(exc).splitlines()[0][:120]} ...); "
            "fix make_model.py / base_atomic_model.py first"
        )

    from deepmd.pt.entrypoints.main import (
        freeze as freeze_entry,
    )

    ckpt = tmp_path / "model.ckpt.pt"
    frozen = tmp_path / "frozen.pth"
    freeze_entry(str(ckpt), str(frozen))
    scripted = torch.jit.load(str(frozen))
    assert scripted.get_dim_uparam() == 1 + trainer.model.atomic_model.fitting_net.nv

    from deepmd.pt.utils.nlist import (
        extend_input_and_build_neighbor_list,
    )

    nf, nloc = 1, NATOMS
    rng = np.random.RandomState(3)
    coord = rng.randn(nf, nloc, 3).astype(np.float64)
    box = (np.eye(3) * 6.0).reshape(1, 9)
    coord_t = torch.tensor(coord, dtype=torch.float64, device=DEVICE).view(nf, -1)
    atype_t = torch.tensor([[0, 0, 1, 1]], device=DEVICE)
    box_t = torch.tensor(box, dtype=torch.float64, device=DEVICE)
    ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
        coord_t,
        atype_t,
        4.0,
        [12, 12],
        mixed_types=True,
        box=box_t,
    )
    with torch.no_grad():
        ref = eager.forward_lower(
            ext_coord,
            ext_atype,
            nlist,
            mapping,
            fparam=torch.zeros(nf, 1, dtype=torch.float64, device=DEVICE),
        )
        # the LAMMPS MLU backend passes the extended-to-local mapping the
        # pair style builds from the atom map (DeepMLUPT::compute)
        out = scripted.forward_lower(
            ext_coord,
            ext_atype,
            nlist,
            mapping,
            torch.zeros(nf, 1, dtype=torch.float64, device=DEVICE),
            None,
            None,
            False,
            None,
        )
    torch.testing.assert_close(
        out["atom_uparam"], ref["atom_uparam"], rtol=1e-6, atol=1e-6
    )
    assert out["atom_uparam"].shape[-1] == 1 + trainer.model.atomic_model.fitting_net.nv


def test_legacy_mlu_trainer(tmp_path, monkeypatch):
    """The (nf, natoms) layout keeps training mlu exactly as before."""
    sys_dir = tmp_path / "data"
    _write_system(sys_dir, TYPE_MAP, term_table=False, seed=0)
    config = deepcopy(MLUV_CONFIG)
    config["model"]["fitting_net"] = {
        "type": "mlu",
        "neuron": [16, 16],
        "numb_fparam": 1,
        "intensive": False,
        "seed": 1,
    }
    config["loss"] = {"type": "mlu"}
    config["training"]["training_data"]["systems"] = [str(sys_dir)]
    monkeypatch.chdir(tmp_path)
    trainer, losses = _run_trainer(config, tmp_path, "mlu")
    fit = trainer.model.atomic_model.fitting_net
    # legacy layout keeps what it has today
    assert fit.get_dim_uparam() == 0
    assert fit.get_intensive() is False
    from deepmd.pt.loss.mlu import (
        MLULoss,
    )

    items = MLULoss(intensive=False).label_requirement
    assert items[0].key == "atom_uparam"
    assert items[0].atomic is True
    assert losses[-1] < losses[0]


def test_torchscript_property_export(tmp_path, monkeypatch):
    """A property model traced for the LAMMPS pair styles keeps the answers of
    the model on the DeePMD-formatted neighbor list, and names its layout.
    """
    import json
    import torch

    from deepmd.pt.utils.nlist import (
        extend_input_and_build_neighbor_list,
    )

    from deepmd.pt_expt.utils.torchscript import (
        freeze_torchscript_property,
    )

    sys_dir = tmp_path / "data"
    _write_system(sys_dir, TYPE_MAP, term_table=True, seed=0)
    config = deepcopy(MLUV_CONFIG)
    config["training"]["training_data"]["systems"] = [str(sys_dir)]
    monkeypatch.chdir(tmp_path)
    trainer, _ = _run_trainer(config, tmp_path, "mluv")
    model = trainer.model
    model.eval()
    out = tmp_path / "mluv.pth"
    freeze_torchscript_property(model, config["model"], str(out))

    frozen = torch.jit.load(str(out), map_location="cpu")
    model = model.cpu()
    sel = [int(nn) for nn in model.atomic_model.get_sel()]
    assert frozen.get_sel() == sel
    assert frozen.mixed_types() == model.atomic_model.mixed_types()
    assert frozen.get_var_name() == "uparam"
    assert frozen.get_dim_uparam() == 1 + sum(sel)
    assert frozen.get_dim_fparam() == 1
    assert json.loads(frozen.get_model_def_script())["descriptor"]["sel"] == sel
    # the Python evaluator calls `forward`; this file is for the C++ interface
    # a raise inside a scripted method reaches Python as torch.jit.Error
    with pytest.raises(torch.jit.Error, match="takes the checkpoint"):
        frozen(
            torch.zeros(1, 3, device="cpu"),
            torch.zeros(1, 1, dtype=torch.long, device="cpu"),
        )

    # the last frame of the toy system, the list built the DeePMD way
    set_dir = sys_dir / "set.000"
    coord = np.load(set_dir / "coord.npy")[-1].reshape(1, -1)
    box = np.load(set_dir / "box.npy")[-1].reshape(1, 9)
    atype = np.loadtxt(sys_dir / "type.raw").astype(np.int64).reshape(1, -1)
    fparam = np.load(set_dir / "fparam.npy")[-1].reshape(1, 1)
    with torch.device("cpu"):
        ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            torch.tensor(coord, device="cpu"),
            torch.tensor(atype, device="cpu"),
            model.atomic_model.get_rcut(),
            sel,
            mixed_types=model.atomic_model.mixed_types(),
            box=torch.tensor(box, device="cpu"),
        )
        fp = torch.tensor(fparam, device="cpu")
        with torch.no_grad():
            eager = model.forward_lower(ext_coord, ext_atype, nlist, mapping, fp)
            traced = frozen.forward_lower(
                ext_coord, ext_atype, nlist, mapping, fp, None, None, False, None
            )
    assert torch.allclose(traced["atom_uparam"], eager["atom_uparam"], atol=1e-6)
    assert torch.allclose(traced["uparam"], eager["uparam"], atol=1e-6)


def test_mluv_pair_head_projected_and_sparse():
    """The pair network takes the projected descriptors and runs on the
    channel-carrying slots only; its result equals a loop over the slots.
    """
    tmap = ["Ni", "O", "He"]
    fit = MLUVFitting(
        ntypes=3,
        dim_descrpt=8,
        neuron=[8, 8],
        v_neuron=[8, 8],
        v_dim_embd=4,
        v_dim_proj=5,
        type_map=tmap,
    )
    fit.set_channels([("Ni", 3, 2), ("O", 2, 1)], 4.0, 6)
    fit.eval()
    assert fit.v_proj.weight.shape == (5, 8)
    # pair input: two projected descriptors, the radial feature, the
    # symmetric channel features
    first = fit.v_pair_net.layers[0]
    # an MLPLayer keeps (num_in, num_out) in `matrix`
    assert first.matrix.shape[0] == 2 * 5 + fit.radial_width + 2 * 4
    # argument of the input file
    args = Argument("base", dict, fitting_mluv()).normalize_value({})
    assert args["v_dim_proj"] == 64

    nf, nloc, nv = 1, 5, 6
    gen = torch.Generator(device="cpu").manual_seed(7)
    desc = torch.randn(nf, nloc, 8, generator=gen, device="cpu").to(DEVICE, fit.prec)
    # He carries no channel
    atype = torch.tensor([[0, 1, 2, 1, 0]], device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    nlist[0, 0, 0] = 1
    nlist[0, 0, 1] = 2
    nlist[0, 1, 0] = 4
    nlist[0, 1, 3] = 0
    nlist[0, 3, 0] = 1
    nlist[0, 4, 2] = 3
    ext = torch.randn(nf, nloc + 1, 3, generator=gen, device="cpu").to(DEVICE, fit.prec)
    mapping = torch.arange(nloc + 1, device=DEVICE)[None, :].expand(nf, -1)
    mapping[0, nloc] = -1
    fit.set_pair_geometry(nlist, ext, mapping)
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    vv = out["uparam"][..., 1:]

    nc = fit.nc
    with torch.no_grad():
        p = fit.v_proj(desc)[0]
        cid = fit.channel_of_type[atype[0].clamp(min=0)]
        for ii in range(nloc):
            for v in range(nv):
                jj = int(nlist[0, ii, v])
                if jj < 0 or cid[ii] < 0 or cid[jj] < 0:
                    assert float(vv[0, ii, v]) == 0.0
                    continue
                e_i = fit.channel_embedding(cid[ii].clamp(min=0))
                e_j = fit.channel_embedding(cid[jj].clamp(min=0))
                feat = torch.cat([e_i + e_j, (e_i - e_j).abs()]).reshape(1, -1)
                r = float(out["pair_geom"][0, ii, v, 0])
                g = fit.v_radial_net(
                    torch.tensor([[r / fit.rcut]], dtype=fit.prec, device=DEVICE)
                )
                h = torch.cat([p[ii], p[jj], g[0], feat[0]])
                h_rev = torch.cat([p[jj], p[ii], g[0], feat[0]])
                ref = (
                    0.5
                    * (
                        fit.v_pair_net(h.reshape(1, -1))
                        + fit.v_pair_net(h_rev.reshape(1, -1))
                    )[0, 0]
                )
                v_idx = torch.minimum(cid[ii], cid[jj]) * nc + torch.maximum(
                    cid[ii], cid[jj]
                )
                ref = ref * fit.v_std[v_idx] + fit.v_avg[v_idx]
                assert float(vv[0, ii, v]) == pytest.approx(float(ref), abs=1e-10)
    # the V of the slot on He is 0 although it is a real neighbor
    assert float(vv[0, 0, 1]) == 0.0
    # a real neighbor with a channel gives a value
    assert float(vv[0, 0, 0]) != 0.0
    assert float(vv[0, 4, 2]) != 0.0

    # the projection is trained with the rest of the head
    fit.zero_grad()
    out = fit(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    out["uparam"][..., 1:].sum().backward()
    assert fit.v_proj.weight.grad is not None
    assert float(fit.v_proj.weight.grad.abs().sum()) > 0.0

    # serialization keeps the projection
    fit2 = MLUVFitting.deserialize(fit.serialize()).to(DEVICE)
    fit2.eval()
    assert torch.allclose(fit2.v_proj.weight, fit.v_proj.weight)
    assert torch.allclose(fit2.v_proj.bias, fit.v_proj.bias)
    fit2.set_pair_geometry(nlist, ext, mapping)
    out2 = fit2(desc, atype, fparam=torch.zeros(nf, 1, device=DEVICE))
    assert torch.allclose(out2["uparam"], out["uparam"].detach(), atol=1e-10)

    # a frame without any channel pair gives zeros without failing
    atype_he = torch.full_like(atype, 2)
    fit.set_pair_geometry(nlist, ext, mapping)
    out3 = fit(desc, atype_he, fparam=torch.zeros(nf, 1, device=DEVICE))
    assert torch.all(out3["uparam"] == 0)


def test_mluv_v_under_a_symbolic_trace():
    """Under the symbolic trace torch.compile goes through
    (``trace_all_slots``, which the model sets while it runs the trace),
    the V head evaluates every slot and masks; its values equal the gathered
    evaluation of the eager mode, and no branch depends on the number of
    the slots.
    """
    from torch.fx.experimental.proxy_tensor import (
        make_fx,
    )

    tmap = ["Ni", "O", "He"]
    fit = MLUVFitting(
        ntypes=3,
        dim_descrpt=8,
        neuron=[8, 8],
        v_neuron=[8, 8],
        v_dim_embd=4,
        v_dim_proj=5,
        type_map=tmap,
    )
    fit.set_channels([("Ni", 3, 2), ("O", 2, 1)], 4.0, 6)
    fit.eval()
    nf, nloc, nv = 1, 5, 6
    gen = torch.Generator(device="cpu").manual_seed(11)
    desc = torch.randn(nf, nloc, 8, generator=gen, device="cpu").to(DEVICE, fit.prec)
    # He carries no channel
    atype = torch.tensor([[0, 1, 2, 1, 0]], device=DEVICE)
    nlist = torch.full((nf, nloc, nv), -1, dtype=torch.long, device=DEVICE)
    nlist[0, 0, 0] = 1
    nlist[0, 0, 1] = 2
    nlist[0, 1, 0] = 4
    nlist[0, 1, 3] = 0
    nlist[0, 3, 0] = 1
    nlist[0, 4, 2] = 3
    ext = torch.randn(nf, nloc + 1, 3, generator=gen, device="cpu").to(DEVICE, fit.prec)
    mapping = torch.arange(nloc + 1, device=DEVICE)[None, :].expand(nf, -1)
    mapping[0, nloc] = -1
    fparam = torch.zeros(nf, 1, device=DEVICE)
    fit.set_pair_geometry(nlist, ext, mapping)
    with torch.no_grad():
        eager = fit(desc, atype, fparam=fparam)["uparam"]
    assert float(eager[0, 0, 1 + 0]) != 0.0

    seen = {}

    def fn(descriptor, atype_, nlist_, ext_, mapping_, fparam_):
        # as the lower of the model does: the geometry of the traced inputs
        fit.set_pair_geometry(nlist_, ext_, mapping_)
        out = fit(descriptor, atype_, fparam=fparam_)
        seen["traced"] = out["uparam"]
        return out["uparam"]

    fit.trace_all_slots = True
    # a real trace runs the function on real tensors: the values compare
    with torch.no_grad():
        make_fx(fn, tracing_mode="real")(desc, atype, nlist, ext, mapping, fparam)
    torch.testing.assert_close(seen["traced"], eager, rtol=1e-5, atol=1e-6)
    # the symbolic trace goes through: no data-dependent guard
    with torch.no_grad():
        # as the trainer traces: the fitting's own tensors stay real
        traced = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
            desc, atype, nlist, ext, mapping, fparam
        )
    assert any(node.op == "call_function" for node in traced.graph.nodes)


def test_mluv_rebuilt_head_keeps_weights():
    """Calling set_channels again does not reset the V head."""
    fit = _make_fitting()
    before = fit.v_proj.weight.detach().clone()
    pair_before = fit.v_pair_net.layers[0].matrix.detach().clone()
    fit.set_channels([("Ni", 3, 2), ("O", 2, 1)], 4.0, 6)
    assert torch.equal(fit.v_proj.weight, before)
    assert torch.equal(fit.v_pair_net.layers[0].matrix, pair_before)


def test_mluv_dpa4c_traced_for_the_c_interface(tmp_path, monkeypatch):
    """A model with a DPA4C descriptor (the dpa4c-mini preset) is evaluated
    eagerly and frozen as a traced module for the C++ interface.
    """
    from deepmd.infer.deep_eval import (
        DeepEval,
    )
    from deepmd.infer.model_test.mluv import (
        MLUVTester,
    )
    from deepmd.pt.entrypoints.main import (
        freeze as freeze_entry,
    )
    from deepmd.pt.utils.nlist import (
        extend_input_and_build_neighbor_list,
    )
    from deepmd.utils.data import (
        DeepmdData,
    )

    sys_dir = tmp_path / "data"
    _write_system(sys_dir, TYPE_MAP, term_table=True, seed=0)
    config = deepcopy(MLUV_CONFIG)
    config["model"]["descriptor"] = {
        "rcut": 4.0,
        "sel": [12],
        "channels": 8,
        "lmax": 2,
        "seed": 1,
    }
    config["model"]["preset"] = "dpa4c-mini-v20260911"
    config["training"]["training_data"]["systems"] = [str(sys_dir)]
    monkeypatch.chdir(tmp_path)
    trainer, losses = _run_trainer(config, tmp_path, "mluv")
    assert losses[-1] < losses[0]
    model = trainer.model
    model.eval()
    nv = model.atomic_model.fitting_net.nv
    assert nv == 12

    # the evaluator keeps the model eager: the descriptor does not script
    dp = DeepEval(str(tmp_path / "model.ckpt.pt"))
    assert type(dp.deep_eval).__module__ == "deepmd.pt.infer.deep_eval"
    data = DeepmdData(str(sys_dir), set_prefix="set", type_map=dp.get_type_map())
    errors = MLUVTester(dp).run(data, str(sys_dir), float("inf"), None)
    assert "mae_u" in errors and "mae_v" in errors

    # the freeze entry point traces the model
    frozen = tmp_path / "frozen.pth"
    freeze_entry(str(tmp_path / "model.ckpt.pt"), str(frozen))
    scripted = torch.jit.load(str(frozen), map_location="cpu")
    assert scripted.get_dim_uparam() == 1 + nv
    assert list(scripted.get_sel()) == [12]
    assert scripted.mixed_types()

    set_dir = sys_dir / "set.000"
    coord_np = np.load(set_dir / "coord.npy")[-1].reshape(1, -1)
    box_np = np.load(set_dir / "box.npy")[-1].reshape(1, 9)
    atype_np = np.loadtxt(sys_dir / "type.raw").astype(np.int64).reshape(1, -1)
    fparam_np = np.load(set_dir / "fparam.npy")[-1].reshape(1, 1)
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        # the traced module follows the device of its inputs; every tensor
        # is made on the device it names
        with torch.device(device):
            coord = torch.tensor(coord_np)
            box = torch.tensor(box_np)
            atype = torch.tensor(atype_np)
            fparam = torch.tensor(fparam_np)
            ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
                coord, atype, 4.0, [12], mixed_types=True, box=box
            )
            with torch.no_grad():
                eager = model.to(device).forward_lower(
                    ext_coord, ext_atype, nlist, mapping, fparam
                )["atom_uparam"]
                traced = scripted.to(device).forward_lower(
                    ext_coord,
                    ext_atype,
                    nlist,
                    mapping,
                    fparam,
                    None,
                    None,
                    False,
                    None,
                )["atom_uparam"]
        torch.testing.assert_close(traced, eager, rtol=1e-5, atol=1e-6)
