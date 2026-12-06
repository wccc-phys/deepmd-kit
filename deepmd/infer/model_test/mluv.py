# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of an ``mluv`` model: Hubbard U and V errors.

``dp test`` reports the U error on the atoms with a U label and the V error
on the neighbor-list slots that a term of the table matches, with the labels
recovered from the term table by the same assignment the training loss uses
(:func:`deepmd.pt.loss.mluv.assign_term_labels`).  The pairs far from every
listed distance, which the training pulls towards 0, are reported apart.
Detail files carry the prediction and label of the U atoms and of the V
slots: ``.v.out`` the pairs of the table, ``.v0.out`` the others.  The
tester is PyTorch-only, like the ``mluv`` fitting itself.
"""

import logging
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.infer.model_test.base import (
    ChunkContext,
    ModelTester,
    save_txt_file,
)
from deepmd.utils.data import (
    DeepmdData,
)
from deepmd.utils.eval_metrics import (
    mae,
    rmse,
)

log = logging.getLogger(__name__)

__all__ = ["MLUVTester"]

TERM_WIDTH = 6


def _device_of(model: Any) -> Any:
    """Device of the model's parameters; the CPU when no model is reachable.

    Every tensor of the tester is created on it explicitly: a factory that
    follows the ambient default device may ask for a GPU that is hidden.
    """
    import torch

    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError, TypeError):
        return torch.device("cpu")


class MLUVTester(ModelTester):
    """Test a model of the Hubbard U and V parameters."""

    report = (
        ("mae_u", "HUBBARD U  MAE             : {} eV"),
        ("rmse_u", "HUBBARD U  RMSE            : {} eV"),
        ("mae_v", "HUBBARD V  MAE             : {} eV"),
        ("rmse_v", "HUBBARD V  RMSE            : {} eV"),
        ("mae_v0", "HUBBARD V  MAE  (no term) : {} eV"),
        ("rmse_v0", "HUBBARD V  RMSE (no term) : {} eV"),
    )

    def __init__(self, dp: Any, *, atomic: bool = True) -> None:
        super().__init__(dp, atomic=True)
        self.nmax: int | None = None

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def _detect_nmax(self, data: DeepmdData) -> int:
        """The number of term rows per frame, from the first set that
        stores ``uparam.npy``.
        """
        for set_dir in data.dirs:
            path = set_dir / "uparam.npy"
            if not path.is_file():
                continue
            os_path = getattr(path, "path", None)
            if os_path is not None:
                arr = np.load(str(os_path), mmap_mode="r")
            else:  # pragma: no cover - h5 data
                arr = path.load_numpy()
            if arr.ndim != 3 or arr.shape[-1] != TERM_WIDTH:
                raise ValueError(
                    f"The uparam.npy of the test system has shape "
                    f"{tuple(arr.shape)}; an mluv model requires the "
                    "term-list layout (nf, nmax, 6)."
                )
            return int(arr.shape[1])
        raise ValueError(
            "No uparam.npy found in the test system; an mluv model "
            "requires the term-list layout (nf, nmax, 6)."
        )

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare the labels a mluv test consumes."""
        dp = self.dp
        var_name = dp.get_var_name()
        assert isinstance(var_name, str)
        self.nmax = self._detect_nmax(data)
        data.add(
            var_name, TERM_WIDTH * self.nmax, atomic=False, must=True, high_prec=True
        )
        if dp.get_dim_fparam() > 0:
            data.add(
                "fparam", dp.get_dim_fparam(), atomic=False, must=True, high_prec=False
            )
        if dp.get_dim_aparam() > 0:
            data.add(
                "aparam", dp.get_dim_aparam(), atomic=True, must=True, high_prec=False
            )

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def _model_pieces(self) -> Any:
        """The torch model behind the evaluator, or None (frozen model)."""
        model = getattr(self.dp, "get_model", lambda: None)()
        if getattr(model, "atomic_model", None) is None:
            # the evaluator of the pt_expt backend keeps the eager model of
            # a checkpoint to itself and hands out a runner as its module
            model = getattr(getattr(self.dp, "deep_eval", None), "_dpmodel", None)
        fitting = getattr(getattr(model, "atomic_model", None), "fitting_net", None)
        if fitting is None or getattr(fitting, "channels", None) is None:
            return None
        return model

    def _channel_of_type_from_terms(self, terms: Any, atype: np.ndarray) -> Any:
        """Channel-per-type table rebuilt from the terms themselves (frozen
        models without an accessible fitting).
        """
        import torch

        from deepmd.dpmodel.utils.hubbard_terms import (
            decode_channel,
        )

        type_map = list(self.dp.get_type_map())
        seen: dict[tuple[str, int, int], int] = {}
        for code in np.unique(np.asarray(terms[..., :2]).reshape(-1)):
            code = int(code)
            if code == 0:
                continue
            x, n, l = decode_channel(code)
            key = (type_map[x - 1], n, l)
            if key not in seen:
                seen[key] = len(seen)
        cid = [-1] * len(type_map)
        for tt, el in enumerate(type_map):
            for key, kk in seen.items():
                if key[0] == el:
                    cid[tt] = kk
                    break
        return torch.tensor(cid, dtype=torch.long, device=terms.device)

    def _pair_geometry(
        self,
        model: Any,
        coord: np.ndarray,
        atype: np.ndarray,
        box: np.ndarray | None,
    ) -> tuple[Any, Any, Any, Any]:
        """Rebuild the per-slot geometry helper of the mluv fitting.

        Returns ``(dist, cid_i, cid_j, j_loc)`` torch tensors on CPU.
        """
        import torch

        from deepmd.pt.utils import (
            env,
        )
        from deepmd.pt.utils.nlist import (
            extend_input_and_build_neighbor_list,
        )

        fitting = model.atomic_model.fitting_net
        rcut = float(
            getattr(model.atomic_model, "rcut", None) or model.atomic_model.get_rcut()
        )
        sel = model.atomic_model.get_sel()
        nf = coord.shape[0]
        device = _device_of(model)
        coord_t = torch.as_tensor(
            coord, dtype=env.GLOBAL_PT_FLOAT_PRECISION, device=device
        )
        atype_t = torch.as_tensor(np.asarray(atype, dtype=np.int64), device=device)
        box_t = (
            None
            if box is None
            else torch.as_tensor(
                np.asarray(box, dtype=np.float64),
                dtype=env.GLOBAL_PT_FLOAT_PRECISION,
                device=device,
            )
        )
        with torch.device("cpu"):
            extended_coord, _, mapping, nlist = extend_input_and_build_neighbor_list(
                coord_t.view(nf, -1),
                atype_t,
                rcut,
                sel,
                # the slot layout of the model, which the prediction uses
                mixed_types=bool(model.atomic_model.mixed_types()),
                box=box_t,
            )
        nframes, nloc, nv = nlist.shape
        valid_nb = nlist >= 0
        j_ext = nlist.clamp(min=0)
        # the nall axis of the extended sources becomes the gather axis
        # (dim 2) once the slot grid (nloc, nv) is prepended
        j_loc = torch.gather(mapping.unsqueeze(1).expand(-1, nloc, -1), 2, j_ext).clamp(
            min=0
        )
        coord_loc = extended_coord[:, :nloc, :]
        nb_coord = torch.gather(
            extended_coord.unsqueeze(1).expand(-1, nloc, -1, -1),
            2,
            j_ext.unsqueeze(-1).expand(-1, -1, -1, 3),
        )
        dist = torch.norm(nb_coord - coord_loc.unsqueeze(2), dim=-1)
        cid_of_type = fitting.channel_of_type
        cid_i = cid_of_type[atype_t]
        atype_flat = atype_t.reshape(-1)
        atype_j = atype_flat[
            torch.arange(nframes, device=device).view(-1, 1, 1) * nloc + j_loc
        ]
        cid_j = cid_of_type[atype_j]
        cid_j_out = torch.where(valid_nb, cid_j, torch.full_like(cid_j, -1))
        dist_out = torch.where(valid_nb, dist, torch.zeros_like(dist))
        return dist_out, cid_i, cid_j_out, j_loc

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict,
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Evaluate one chunk of a mluv test."""
        import torch

        # Every tensor of the evaluation is created on the model's device: the
        # device context covers the factories that follow the ambient default
        # device, which may be a hidden GPU.
        with torch.device(_device_of(self._model_pieces())):
            return self._evaluate_chunk(data, test_data, context)

    def _evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict,
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Body of :meth:`evaluate_chunk`, run inside the device context."""
        import torch

        from deepmd.pt.loss.mluv import (
            assign_term_labels,
        )

        dp = self.dp
        var_name = dp.get_var_name()
        assert self.nmax is not None
        model = self._model_pieces()
        # The V prediction sits on the neighbor-list slots of the model,
        # and their layout is the model's: a model that does not mix types
        # takes the slots grouped by the neighbor type.  The frames go in
        # with a per-frame type array (and the list is built ungrouped)
        # only when the model mixes types.
        mixed_type = True if model is None else bool(model.atomic_model.mixed_types())
        natoms = len(test_data["type"][0])
        nframes = test_data["box"].shape[0]

        coord = test_data["coord"].reshape([nframes, -1])
        box = test_data["box"] if data.pbc else None
        if mixed_type:
            atype = test_data["type"].reshape([nframes, -1])
            atype_frames = atype
        else:
            # the evaluator takes the types of one frame (a 1-d array) and
            # repeats them over the batch; the system on disk stores them
            # once or per frame.  The label geometry needs them per frame.
            atype = (
                np.asarray(test_data["type"]).reshape(-1)
                if np.ndim(test_data["type"]) == 1
                else np.asarray(test_data["type"][0]).reshape(-1)
            )
            atype_frames = np.tile(atype, (nframes, 1))
        fparam = test_data["fparam"] if dp.get_dim_fparam() > 0 else None
        aparam = test_data["aparam"] if dp.get_dim_aparam() > 0 else None

        ret = dp.eval(
            coord,
            box,
            atype,
            fparam=fparam,
            aparam=aparam,
            atomic=True,
            mixed_type=mixed_type,
        )
        atom_prediction = ret[1].reshape(nframes, natoms, -1)
        terms = test_data[var_name].reshape(nframes, self.nmax, TERM_WIDTH)

        terms_t = torch.as_tensor(
            np.asarray(terms, dtype=np.float64), device=_device_of(model)
        )
        if model is None:
            log.warning(
                "The underlying mluv model is not accessible; the Hubbard V "
                "error is not reported."
            )
            cid_i = self._channel_of_type_from_terms(terms_t, atype)
            device = _device_of(model)
            cid_j = torch.full(
                (nframes, natoms, 1), -1, dtype=torch.long, device=device
            )
            j_loc = torch.zeros(nframes, natoms, 1, dtype=torch.long, device=device)
            dist = torch.zeros(nframes, natoms, 1, device=device)
            v_pred = torch.zeros(nframes, natoms, 1, device=device)
            channel_of_type = cid_i
        else:
            dist, cid_i, cid_j, j_loc = self._pair_geometry(
                model, coord, atype_frames, box
            )
            v_pred = torch.as_tensor(
                np.asarray(atom_prediction[:, :, 1:], dtype=np.float64)
            )
            if tuple(v_pred.shape) != tuple(dist.shape):
                raise RuntimeError(
                    "The V prediction carries "
                    f"{v_pred.shape[-1]} neighbor slots per atom and the label "
                    f"geometry {dist.shape[-1]}: they do not describe the same "
                    "slots, so their difference would be meaningless."
                )
            channel_of_type = model.atomic_model.fitting_net.channel_of_type
        u_pred = torch.as_tensor(np.asarray(atom_prediction[:, :, 0], dtype=np.float64))
        u_label, u_mask, v_label, v_mask, v_listed = assign_term_labels(
            terms_t, dist, cid_i, cid_j, j_loc, channel_of_type
        )

        errors: dict[str, tuple[float, float]] = {}
        u_diff = (u_pred - u_label)[u_mask].cpu().numpy()
        if u_diff.size:
            errors["mae_u"] = (mae(u_diff), u_diff.size)
            errors["rmse_u"] = (rmse(u_diff), u_diff.size)
        if model is not None:
            # the V error is taken on the pairs of the table; the pairs far
            # from every listed distance are trained towards 0 and reported
            # apart
            v_diff = (v_pred - v_label)[v_listed].cpu().numpy()
            if v_diff.size:
                errors["mae_v"] = (mae(v_diff), v_diff.size)
                errors["rmse_v"] = (rmse(v_diff), v_diff.size)
            v_zero = v_mask & ~v_listed
            v_diff0 = (v_pred - v_label)[v_zero].cpu().numpy()
            if v_diff0.size:
                errors["mae_v0"] = (mae(v_diff0), v_diff0.size)
                errors["rmse_v0"] = (rmse(v_diff0), v_diff0.size)

        if context.detail_path is not None:
            for index in range(nframes):
                frame = context.frame_offset + index
                um = u_mask[index]
                save_txt_file(
                    _detail_output_path(context, ".u.out", frame=frame),
                    np.hstack(
                        (
                            u_label[index][um].reshape(-1, 1).cpu().numpy(),
                            u_pred[index][um].reshape(-1, 1).cpu().numpy(),
                        )
                    ),
                    header=f"{context.system} - {frame}: data_u pred_u",
                    append=False,
                )
                if model is not None:
                    for suffix, sel, name in (
                        (".v.out", v_listed[index], "data_v pred_v"),
                        (".v0.out", v_zero[index], "zero_v pred_v"),
                    ):
                        if not bool(sel.any()):
                            continue
                        save_txt_file(
                            _detail_output_path(context, suffix, frame=frame),
                            np.hstack(
                                (
                                    v_label[index][sel].reshape(-1, 1).cpu().numpy(),
                                    v_pred[index][sel].reshape(-1, 1).cpu().numpy(),
                                )
                            ),
                            header=f"{context.system} - {frame}: {name}",
                            append=False,
                        )
        return errors


def _detail_output_path(
    context: ChunkContext,
    suffix: str,
    *,
    frame: int,
) -> Path:
    """Build a detail path unique to its test group and frame."""
    detail_path = context.detail_path
    assert detail_path is not None
    group = f".{context.detail_group}" if context.detail_group else ""
    return detail_path.with_suffix(f"{suffix}{group}.{frame}")
