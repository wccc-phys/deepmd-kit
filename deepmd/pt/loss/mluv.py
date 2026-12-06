# SPDX-License-Identifier: LGPL-3.0-or-later
"""Loss for the MLUV fitting type (Hubbard U and V).

The dataset label ``uparam.npy`` has the term-list layout ``(nf, nmax, 6)``
(the loader flattens it to ``(nf, nmax*6)``); each row is one Hubbard term
``[code_a, code_b, atom_i, atom_j, distance, value]``.  The labels of the
atoms and of the neighbor-list slots are recovered from the terms by
:func:`assign_term_labels`:

- **U** of atom ``i``: the value of the U term whose channel matches the
  channel of ``i``, restricted to atom ``i`` when the term names an atom.
  No matching term: no label.  The last matching term wins.
- **V** of slot ``k`` of atom ``i``: the value of the V term whose channel
  pair equals ``{c_i, c_j}`` (unordered), whose distance matches (when
  given, within :data:`deepmd.dpmodel.utils.hubbard_terms.DIST_TOL`) and
  whose atom restriction (when given) covers the pair.  Among the matching
  terms the one with the **smallest** ``|r_ik - distance|`` wins; a term
  with ``distance = 0`` matches every distance and ranks behind every
  distance-specific term, so the result does not depend on the row order.
  Candidates that tie exactly on ``|r_ik - distance|`` contribute the mean
  of their values.  A pair that no term matches has the label 0, unless it
  lies within :data:`deepmd.dpmodel.utils.hubbard_terms.SHELL_TOL` of a
  listed distance of its channel pair: hp.x reports the nearest image of
  every pair of atoms only, so a shell of a distorted structure is listed
  in part, and such a pair has the V of its listed neighbours -- it gets
  no label and is left out of the loss.  Slots where either end carries no
  channel are invalid and not in the loss.

Terms whose distance lies beyond the descriptor cutoff can never be matched;
they are counted once at training start and reported.
"""

import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.nn.functional as F

from deepmd.pt.loss.loss import (
    TaskLoss,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.utils.data import (
    DataRequirementItem,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    import types

#: Number of columns of one term row: [code_a, code_b, atom_i, atom_j,
#: distance, value].  Mirrors ``hubbard_terms.TERM_WIDTH`` (imported lazily
#: so that this module stays importable before that file exists).
TERM_WIDTH = 6


def _hubbard_terms() -> "types.ModuleType":
    """Return the hubbard_terms module (shared, created for DeePUV)."""
    from deepmd.dpmodel.utils import (
        hubbard_terms,
    )

    return hubbard_terms


def assign_term_labels(
    terms: torch.Tensor,
    dist: torch.Tensor,
    cid_i: torch.Tensor,
    cid_j: torch.Tensor,
    j_loc: torch.Tensor,
    channel_of_type: torch.Tensor,
    dist_tol: float | None = None,
    shell_tol: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign U and V labels of the term table to atoms and nlist slots.

    All inputs live on the same device.

    Parameters
    ----------
    terms
        Term rows of one batch, ``(nf, nmax, 6)``, with the element index of
        the codes already expressed in the model type domain.
    dist
        Pair distance of every slot, ``(nf, nloc, nv)``.
    cid_i
        Channel id of every atom, ``(nf, nloc)``, -1 when it carries none.
    cid_j
        Channel id of every neighbor slot, ``(nf, nloc, nv)``, -1 when the
        slot is padding or the neighbor carries no channel.
    j_loc
        Local index of every neighbor, ``(nf, nloc, nv)``.
    channel_of_type
        Channel id of every atom type of the model, ``(ntypes,)``.
    dist_tol
        Tolerance of the distance rule of V terms.
    shell_tol
        Distance within which a pair without a term counts as lying in a
        listed shell of its channel pair.

    Returns
    -------
    tuple
        ``u_label (nf, nloc)``, ``u_mask (nf, nloc)``, ``v_label (nf, nloc,
        nv)``, ``v_mask (nf, nloc, nv)`` and ``v_listed (nf, nloc, nv)``:
        the label of a slot is trained and tested where ``v_mask`` holds,
        and is a value of the table where ``v_listed`` holds.
    """
    nf, nmax, _ = terms.shape
    if dist_tol is None:
        dist_tol = _hubbard_terms().DIST_TOL
    if shell_tol is None:
        shell_tol = _hubbard_terms().SHELL_TOL
    nloc = cid_i.shape[1]
    nv = cid_j.shape[-1]
    device = terms.device
    ca = terms[..., 0].to(torch.long)
    cb = terms[..., 1].to(torch.long)
    ai = terms[..., 2].to(torch.long)
    aj = terms[..., 3].to(torch.long)
    tdist = terms[..., 4]
    tval = terms[..., 5]
    is_u = (cb == 0) & (ca > 0)  # padding rows are all zero
    is_v = cb != 0
    # channel id of a code: x = code // 100 is the 1-based element index in
    # the model type domain; x == 0 marks padding
    ca_x = torch.div(ca, 100, rounding_mode="floor")
    cb_x = torch.div(cb, 100, rounding_mode="floor")
    ca_cid = torch.where(
        ca_x > 0, channel_of_type[(ca_x - 1).clamp(min=0)], torch.full_like(ca, -1)
    )
    cb_cid = torch.where(
        cb_x > 0, channel_of_type[(cb_x - 1).clamp(min=0)], torch.full_like(cb, -1)
    )
    atom_idx = torch.arange(nloc, device=device)
    # ------------------------------------------------------------------
    # U: value of the U term of the channel of the atom, restricted to the
    # named atom when the term gives one
    # ------------------------------------------------------------------
    # (nf, nmax, nloc)
    u_match = (
        is_u[:, :, None]
        & (ca_cid[:, :, None] == cid_i[:, None, :])
        & (ca_cid[:, :, None] >= 0)
        & ((ai == 0)[:, :, None] | ((ai - 1)[:, :, None] == atom_idx[None, None, :]))
    )
    weights = (
        u_match.to(torch.long) * torch.arange(1, nmax + 1, device=device)[None, :, None]
    )
    best = weights.argmax(dim=1)  # (nf, nloc); 0 when no term matches
    u_mask = u_match.any(dim=1)
    u_label = tval.gather(1, best)
    # ------------------------------------------------------------------
    # V: value of the last matching V term, else 0
    # ------------------------------------------------------------------
    # channel pair match, either direction: (nf, nmax, nloc, nv)
    ci = cid_i[:, None, :, None]
    cj = cid_j[:, None, :, :]
    pair_match = is_v[:, :, None, None] & (
        ((ca_cid[:, :, None, None] == ci) & (cb_cid[:, :, None, None] == cj))
        | ((ca_cid[:, :, None, None] == cj) & (cb_cid[:, :, None, None] == ci))
    )
    dist_ok = (tdist[:, :, None, None] == 0) | (
        (tdist[:, :, None, None] - dist[:, None, :, :]).abs() <= dist_tol
    )
    ai4 = ai[:, :, None, None]
    aj4 = aj[:, :, None, None]
    i4 = atom_idx[None, None, :, None]
    j4 = j_loc[:, None, :, :]
    # atom restriction: a named pair restricts to both atoms in either
    # order; a single named atom restricts to either end carrying it
    atom_ok = (
        ((ai4 == 0) & (aj4 == 0))
        | (
            (ai4 >= 1)
            & (aj4 >= 1)
            & (
                ((ai4 - 1 == i4) & (aj4 - 1 == j4))
                | ((ai4 - 1 == j4) & (aj4 - 1 == i4))
            )
        )
        | ((ai4 >= 1) & (aj4 == 0) & ((ai4 - 1 == i4) | (ai4 - 1 == j4)))
        | ((aj4 >= 1) & (ai4 == 0) & ((aj4 - 1 == j4) | (aj4 - 1 == i4)))
    )
    v_match = pair_match & dist_ok & atom_ok
    # among the matching terms the smallest |r - distance| wins; a
    # distance-0 candidate ranks last, so the row order does not matter;
    # exact ties take the mean of the values
    big = torch.finfo(tval.dtype).max
    best_score = torch.full((nf, nloc, nv), big, dtype=tval.dtype, device=device)
    best_sum = torch.zeros(nf, nloc, nv, dtype=tval.dtype, device=device)
    best_cnt = torch.zeros(nf, nloc, nv, dtype=torch.long, device=device)
    # gap between every slot and the nearest listed distance of its channel
    # pair (either direction, whatever atoms the term names)
    near_gap = torch.full((nf, nloc, nv), big, dtype=tval.dtype, device=device)
    # walk the term rows in chunks that bound the intermediate memory
    slots_per_frame = max(nloc * nv, 1)
    chunk = max(1, int(2**24 // max(nf * slots_per_frame, 1)))
    t0 = 0
    while t0 < nmax:
        t1 = min(t0 + chunk, nmax)
        d4 = tdist[:, t0:t1][:, :, None, None]
        diff = (d4 - dist[:, None, :, :]).abs()
        near = torch.where(
            pair_match[:, t0:t1] & (d4 > 0), diff, torch.full_like(diff, big)
        )
        near_gap = torch.minimum(near_gap, near.min(dim=1).values)
        m = v_match[:, t0:t1]
        if m.any():
            # distance-0 candidates match every pair but rank last
            sc = torch.where(d4 > 0, diff, torch.full_like(diff, big))
            sc = torch.where(m, sc, torch.full_like(sc, big))
            smin = sc.min(dim=1).values  # (nf, nloc, nv)
            sel = (sc == smin[:, None, :, :]) & m
            ssum = torch.where(
                sel,
                tval[:, t0:t1][:, :, None, None].expand(-1, -1, nloc, nv),
                torch.zeros(1, dtype=tval.dtype, device=device),
            ).sum(dim=1)
            scnt = sel.sum(dim=1).to(torch.long)
            take = smin < best_score
            add = smin == best_score
            keep = ~(take | add)
            best_score = torch.where(take, smin, best_score)
            best_sum = (
                torch.where(take, ssum, torch.zeros_like(ssum))
                + torch.where(add, best_sum + ssum, torch.zeros_like(ssum))
                + torch.where(keep, best_sum, torch.zeros_like(best_sum))
            )
            best_cnt = (
                torch.where(take, scnt, torch.zeros_like(scnt))
                + torch.where(add, best_cnt + scnt, torch.zeros_like(scnt))
                + torch.where(keep, best_cnt, torch.zeros_like(best_cnt))
            )
        t0 = t1
    has_v = best_cnt > 0
    v_label = torch.where(
        has_v,
        best_sum / best_cnt.clamp(min=1).to(tval.dtype),
        torch.zeros_like(best_sum),
    )
    valid = (cid_i >= 0).unsqueeze(-1) & (cid_j >= 0)
    v_listed = valid & has_v
    # hp.x lists the nearest image of every pair of atoms only: the other
    # pairs of a listed shell have no term and get no label; the zero of
    # the rule would contradict their listed neighbours at the same
    # distance.  A pair away from every listed distance keeps the label 0.
    v_mask = valid & (has_v | (near_gap > shell_tol))
    return u_label, u_mask, v_label, v_mask, v_listed


def count_terms_beyond_rcut(
    terms: torch.Tensor, rcut: float, dist_tol: float | None = None
) -> int:
    """Count the V terms whose distance lies beyond the descriptor cutoff.

    Such terms can never match a pair and their label is silently 0; the
    trainer reports them once at training start.
    """
    if dist_tol is None:
        dist_tol = _hubbard_terms().DIST_TOL
    cb = terms[..., 1].to(torch.long)
    tdist = terms[..., 4]
    is_v = cb != 0
    beyond = is_v & (tdist > 0) & (tdist > rcut + dist_tol)
    return int(beyond.sum().item())


@TaskLoss.register("mluv")
class MLUVLoss(TaskLoss):
    """Loss for the MLUV fitting (predicts Hubbard U and V)."""

    def __init__(
        self,
        task_dim: int = 1,
        nmax: int | None = None,
        loss_func: str = "smooth_mae",
        metric: list[str] | None = None,
        beta: float = 1.00,
        out_bias: list | None = None,
        out_std: list | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Construct the U+V loss.

        Parameters
        ----------
        task_dim : int
            The output dimension of the U head (always 1).
        nmax : int, optional
            Number of term rows per frame of the label; taken from the
            training data when unset (the label shape decides at runtime).
        loss_func : str
            One of "smooth_mae", "mae", "rmse", "mse", "mape".
        metric : list[str]
            Metrics printed to the lcurve file.
        beta : float
            ``beta`` parameter in ``smooth_mae``.
        out_bias, out_std : list | None
            Unused for mluv; the fitting carries the statistics of every
            channel and of every channel pair.
        """
        super().__init__()
        if metric is None:
            metric = ["mae"]
        self.task_dim = task_dim
        self.nmax = nmax
        self.loss_func = loss_func
        self.metric = metric
        self.beta = beta
        self.out_bias = out_bias
        self.out_std = out_std
        self.var_name = "uparam"
        self._warned_beyond_rcut = False

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation.

        The term-list layout loads ``uparam.npy`` as a frame-level label of
        ``ndof = 6 * nmax``; the loader flattens each frame to
        ``(nmax*6,)`` and the batch carries ``(nf, nmax*6)``.
        """
        if self.nmax is None:
            raise RuntimeError(
                "The mluv loss needs nmax (the number of term rows per "
                "frame); it is detected from the training data at start-up "
                "and must be set on the loss."
            )
        return [
            DataRequirementItem(
                self.var_name,
                ndof=TERM_WIDTH * self.nmax,
                atomic=False,
                must=True,
                high_prec=True,
            )
        ]

    def _stat_loss(
        self,
        pred_n: torch.Tensor,
        targ_n: torch.Tensor,
        pred_raw: torch.Tensor,
        targ_raw: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Normalized loss on the masked entries and raw metrics."""
        if mask.any():
            p = pred_n[mask]
            t = targ_n[mask]
            if self.loss_func == "smooth_mae":
                loss = F.smooth_l1_loss(t, p, reduction="sum", beta=self.beta)
            elif self.loss_func == "mae":
                loss = F.l1_loss(t, p, reduction="sum")
            elif self.loss_func == "mse":
                loss = F.mse_loss(t, p, reduction="sum")
            elif self.loss_func == "rmse":
                loss = torch.sqrt(F.mse_loss(t, p, reduction="mean"))
            elif self.loss_func == "mape":
                loss = torch.mean(
                    torch.abs(
                        (targ_raw[mask] - pred_raw[mask]) / (targ_raw[mask] + 1e-3)
                    )
                )
            else:
                raise RuntimeError(f"Unknown loss function : {self.loss_func}")
        else:
            loss = torch.zeros(
                (), dtype=env.GLOBAL_PT_FLOAT_PRECISION, device=env.DEVICE
            )
        more_loss: dict[str, torch.Tensor] = {}
        if mask.any():
            if "smooth_mae" in self.metric:
                more_loss["smooth_mae"] = F.smooth_l1_loss(
                    targ_raw[mask], pred_raw[mask], reduction="mean", beta=self.beta
                ).detach()
            if "mae" in self.metric:
                more_loss["mae"] = (targ_raw[mask] - pred_raw[mask]).abs().mean()
            if "mse" in self.metric:
                more_loss["mse"] = ((targ_raw[mask] - pred_raw[mask]) ** 2).mean()
            if "rmse" in self.metric:
                more_loss["rmse"] = (
                    ((targ_raw[mask] - pred_raw[mask]) ** 2).mean().sqrt()
                )
        return loss, more_loss

    def forward(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module,
        label: dict[str, torch.Tensor],
        natoms: int,
        learning_rate: float = 0.0,
        mae: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        """Return the summed U and V loss on the labeled atoms and slots."""
        model_pred = model(**input_dict)
        return (
            model_pred,
            *self._eval_terms(
                model_pred,
                model.atomic_model.fitting_net,
                float(
                    getattr(model.atomic_model, "rcut", None)
                    or model.atomic_model.get_rcut()
                ),
                label,
            ),
        )

    def _eval_terms(
        self,
        model_pred: dict[str, torch.Tensor],
        fitting: torch.nn.Module,
        rcut: float,
        label: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The loss of a prediction.

        Shared by the trainers of the pt backend, which hands the model to
        the loss, and of the pt_expt backend, which evaluates the model
        itself and hands the prediction over.
        """
        var_name = self.var_name
        terms_flat = label[var_name]
        nf = terms_flat.shape[0]
        nmax = int(terms_flat.shape[-1]) // TERM_WIDTH
        terms = terms_flat.reshape(nf, nmax, TERM_WIDTH)
        geom = model_pred["pair_geom"]
        dist = geom[..., 0]
        # cid_i is the same for every slot of an atom; take it per atom
        cid_i = geom[:, :, 0, 1].to(torch.long)
        cid_j = geom[..., 2].to(torch.long)
        j_loc = geom[..., 3].to(torch.long)
        if not self._warned_beyond_rcut:
            n_beyond = count_terms_beyond_rcut(terms, rcut)
            if n_beyond:
                log.warning(
                    "%d Hubbard V term(s) of the training data lie beyond the "
                    "descriptor cutoff %.3f A and can never be matched; their "
                    "pairs are trained towards 0.",
                    n_beyond,
                    rcut,
                )
            self._warned_beyond_rcut = True

        # the V loss covers the listed pairs and the pairs far from every
        # listed distance (towards 0); the pairs of a partly listed shell
        # carry no label
        u_label, u_mask, v_label, v_mask, _ = assign_term_labels(
            terms, dist, cid_i, cid_j, j_loc, fitting.channel_of_type
        )
        atom_pred = model_pred[f"atom_{var_name}"]  # (nf, nloc, 1 + nv)
        u_pred = atom_pred[..., 0]
        v_pred = atom_pred[..., 1:]

        # per-channel U statistics, per-channel-pair V statistics
        u_idx = cid_i.clamp(min=0)
        u_avg = fitting.u_avg[u_idx]
        u_std = fitting.u_std[u_idx]
        nc = int(fitting.u_avg.shape[0])
        c_lo = torch.minimum(cid_i.clamp(min=0).unsqueeze(-1), cid_j.clamp(min=0))
        c_hi = torch.maximum(cid_i.clamp(min=0).unsqueeze(-1), cid_j.clamp(min=0))
        v_pair = c_lo * nc + c_hi
        v_avg = fitting.v_avg[v_pair]
        v_std = fitting.v_std[v_pair]

        u_pred_n = (u_pred - u_avg) / u_std
        u_targ_n = (u_label - u_avg) / u_std
        v_pred_n = (v_pred - v_avg) / v_std
        v_targ_n = (v_label - v_avg) / v_std

        loss_u, more_u = self._stat_loss(u_pred_n, u_targ_n, u_pred, u_label, u_mask)
        loss_v, more_v = self._stat_loss(v_pred_n, v_targ_n, v_pred, v_label, v_mask)
        loss = (loss_u + loss_v).to(env.GLOBAL_PT_FLOAT_PRECISION)
        more_loss: dict[str, torch.Tensor] = {}
        for kk, vv in more_u.items():
            more_loss[f"l_{kk}"] = vv
        for kk, vv in more_v.items():
            more_loss[f"v_{kk}"] = vv

        return loss, more_loss

    def serialize(self) -> dict:
        return {
            "@class": "MLUVLoss",
            "@version": 1,
            "task_dim": self.task_dim,
            "nmax": self.nmax,
            "loss_func": self.loss_func,
            "metric": self.metric,
            "beta": self.beta,
            "out_bias": self.out_bias,
            "out_std": self.out_std,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "MLUVLoss":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(**data)
