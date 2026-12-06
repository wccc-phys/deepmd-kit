# SPDX-License-Identifier: LGPL-3.0-or-later
import types
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
    make_fx,
)

from deepmd.dpmodel.utils.fitting_params import (
    FittingParams,
)
from deepmd.dpmodel.atomic_model import (
    DPPropertyAtomicModel,
)
from deepmd.dpmodel.model.dp_model import (
    DPModelCommon,
)
from deepmd.utils.path import (
    DPPath,
)

from .make_model import (
    _pad_nlist_for_export,
    make_model,
)
from .model import (
    BaseModel,
)

DPPropertyModel_ = make_model(DPPropertyAtomicModel, T_Bases=(BaseModel,))


@BaseModel.register("property")
class PropertyModel(DPModelCommon, DPPropertyModel_):
    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        DPModelCommon.__init__(self)
        DPPropertyModel_.__init__(self, *args, **kwargs)

    def get_var_name(self) -> str:
        """Get the name of the property."""
        return self.get_fitting_net().var_name

    def get_task_dim(self) -> int:
        """Get the output dimension of the property."""
        return self.get_fitting_net().dim_out

    def get_intensive(self) -> bool:
        """Whether the property is intensive."""
        return self.model_output_def()[self.get_var_name()].intensive

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        uparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        neighbor_graph_method: str | None = "ase",
    ) -> dict[str, torch.Tensor]:
        # The eager graph lower is output-agnostic, and sel-free descriptors
        # (DPA4C) have no dense-nlist representation -- so the property model
        # opts EXPLICITLY into the carry-all graph (the "ase" alias forces the
        # graph builder in _resolve_graph_method). The energy-only default-flip
        # gate exists because the COMPILED-training trace is energy-specific;
        # eager training/inference of a property model on the graph is fine.
        model_ret = self.call_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            uparam=uparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            neighbor_graph_method=neighbor_graph_method,
        )
        var_name = self.get_var_name()
        model_predict = {}
        model_predict[f"atom_{var_name}"] = model_ret[var_name]
        model_predict[var_name] = model_ret[f"{var_name}_redu"]
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]
        return model_predict

    def forward_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        uparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        model_ret = self.call_common_lower(
            extended_coord,
            extended_atype,
            nlist,
            mapping,
            fparam=fparam,
            aparam=aparam,
            uparam=uparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
        )
        var_name = self.get_var_name()
        model_predict = {}
        model_predict[f"atom_{var_name}"] = model_ret[var_name]
        model_predict[var_name] = model_ret[f"{var_name}_redu"]
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]
        if "pair_geom" in model_ret:
            # non-trainable helper of the mluv fitting, read by the loss;
            # the compiled training calls this lower, so it passes through here
            model_predict["pair_geom"] = model_ret["pair_geom"]
        return model_predict

    def translated_output_def(self) -> dict[str, Any]:
        out_def_data = self.model_output_def().get_data()
        var_name = self.get_var_name()
        output_def = {
            f"atom_{var_name}": out_def_data[var_name],
            var_name: out_def_data[f"{var_name}_redu"],
        }
        if "mask" in out_def_data:
            output_def["mask"] = out_def_data["mask"]
        return output_def

    def forward_lower_exportable(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        uparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        **make_fx_kwargs: Any,
    ) -> torch.nn.Module:
        model = self

        def fn(
            extended_coord: torch.Tensor,
            extended_atype: torch.Tensor,
            nlist: torch.Tensor,
            mapping: torch.Tensor | None,
            fparam: torch.Tensor | None,
            aparam: torch.Tensor | None,
            uparam: torch.Tensor | None,
            charge_spin: torch.Tensor | None,
        ) -> dict[str, torch.Tensor]:
            extended_coord = extended_coord.detach().requires_grad_(True)
            nlist = _pad_nlist_for_export(nlist)
            return model.forward_lower(
                extended_coord,
                extended_atype,
                nlist,
                mapping,
                fparam=fparam,
                aparam=aparam,
                uparam=uparam,
                charge_spin=charge_spin,
                do_atomic_virial=do_atomic_virial,
            )

        # See make_model.py for the rationale of the pad + monkeypatch.
        _orig_need_sort = model.need_sorted_nlist_for_lower
        model.need_sorted_nlist_for_lower = types.MethodType(lambda self: True, model)
        try:
            traced = make_fx(fn, **make_fx_kwargs)(
                extended_coord,
                extended_atype,
                nlist,
                mapping,
                fparam,
                aparam,
                uparam,
                charge_spin,
            )
        finally:
            model.need_sorted_nlist_for_lower = _orig_need_sort
        return traced


@BaseModel.register("mlu")
class MLUModel(PropertyModel):
    """Hubbard-U predictor: the property model over an ``MLUFitting``
    (``var_name="uparam"``). Registered under its own key so
    ``fitting_net.type: "mlu"`` resolves through the model registry
    (mirrors deepmd/pt/model/model/__init__.py routing MLU to the
    property model).
    """


@BaseModel.register("mluv")
class MLUVModel(MLUModel):
    """Hubbard-U and V predictor: the property model over an ``MLUVFitting``
    (one U followed by the V of its neighbor slots, per atom).
    """

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        uparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        neighbor_graph_method: str | None = "ase",
    ) -> dict[str, torch.Tensor]:
        # The fitting reads the neighbor list and the extended coordinates (the
        # pair geometry).  The dense lower hands them to the model; the graph
        # lower stops at the descriptor and never reaches a fitting with them,
        # so this model takes the dense one whatever its descriptor supports.
        model_ret = self.call_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            uparam=uparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            neighbor_graph_method=None,
        )
        var_name = self.get_var_name()
        model_predict = {}
        model_predict[f"atom_{var_name}"] = model_ret[var_name]
        model_predict[var_name] = model_ret[f"{var_name}_redu"]
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]
        # the pair geometry the fitting built: the loss reads it
        model_predict["pair_geom"] = model_ret["pair_geom"]
        return model_predict

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], Any],
        stat_file_path: DPPath | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Take only the input statistics from the data.

        The output statistics of the mluv fitting -- the per-channel means
        and deviations of U and V -- come from the term tables of the
        training data, which the trainer sets on the fitting at start-up;
        the label of a frame is a term table, not a per-atom property.
        """
        self.atomic_model.compute_or_load_stat(
            sampled_func,
            stat_file_path,
            compute_or_load_out_stat=False,
            preset_observed_type=preset_observed_type,
        )

    def call_common_lower(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        fitting = self.atomic_model.fitting_net
        if getattr(fitting, "requires_pair_geometry", False):
            extended_coord, extended_atype, nlist = args[0], args[1], args[2]
            mapping = args[3] if len(args) > 3 else kwargs.get("mapping")
            fitting.set_pair_geometry(nlist, extended_coord, mapping)
            # The gathered evaluation of the V head has a data-dependent
            # size, which the symbolic trace of torch.compile cannot follow;
            # this is Python at trace time, so the trace is told here and
            # the head evaluates every slot for it.
            fitting.trace_all_slots = get_proxy_mode() is not None
        return super().call_common_lower(*args, **kwargs)
