# SPDX-License-Identifier: LGPL-3.0-or-later
"""TorchScript export of the property models (MLU, MLUV) of the pt_expt
backend.

The LAMMPS pair styles take a Hubbard-parameter model (``mlu_model``) as a
TorchScript module that answers ``forward_lower``; the graph lower that this
backend makes for its energy models (``.pt2``) has no property output.  A
property model is traced on one small example instead and wrapped in a module
that carries the queries the C++ backends make of a frozen model.  The traced
function takes the neighbor list as DeePMD formats it: for a model that mixes
types the neighbors within the cutoff, sorted by distance, in ``sel`` slots;
the MLU backend of the C++ interface formats the LAMMPS list that way.
"""

import io
import json
from collections.abc import (
    Generator,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)

import numpy as np
import torch

__all__ = ["TorchScriptProperty", "freeze_torchscript_property"]

# An unbounded sel (the descriptor works on the graph of the edges and names
# no capacity) is cut to this for the example the model is traced on.
_EXAMPLE_CAPACITY = 1000


@contextmanager
def _traced_as_plain_modules() -> Generator[None, None, None]:
    """Have the tracer treat every module as one without exported methods.

    The tracer scripts a module that carries exported methods (the models
    of the pt backend do), and that scripting fails on the embedding
    networks of such a model (``Can't redefine method: call``).  Traced as
    plain modules, the weights stay parameters of the traced module, which
    is all the C++ interface reads.
    """
    from torch import _jit_internal

    original = _jit_internal.module_has_exports
    _jit_internal.module_has_exports = lambda module: False
    try:
        yield
    finally:
        _jit_internal.module_has_exports = original


def _devices_follow_the_inputs(module: torch.nn.Module) -> None:
    """Let the device-dependent nodes of a traced module take the device
    of an input tensor instead of the device of the example.

    The tracer writes the device an op ran on into the graph as a
    constant, so a module traced on the CPU refuses a GPU: the tensors
    its factories make stay behind on the CPU.  In every graph of the
    module, a constant device argument is replaced by the device of the
    first tensor input.
    """
    for sub in list(module.modules()):
        try:
            graph = getattr(sub, "graph", None)
        except RuntimeError:  # a submodule without a forward graph
            continue
        if graph is None:
            continue
        anchor = next(
            (value for value in graph.inputs() if value.type().kind() == "TensorType"),
            None,
        )
        if anchor is None:
            continue
        for node in list(graph.nodes()):
            for index, value in enumerate(list(node.inputs())):
                if (
                    value.type().kind() == "DeviceObjType"
                    and value.node().kind() == "prim::Constant"
                ):
                    derived = graph.create("prim::device", 0)
                    derived.addInput(anchor)
                    graph.insertNode(derived)
                    derived.moveBefore(node)
                    out = derived.addOutput()
                    out.setType(torch._C.DeviceObjType.get())
                    node.replaceInput(index, out)


class _Lower(torch.nn.Module):
    """The tensors ``forward_lower`` reads as the forward of a module, and a
    tuple at its output (the tracer wants a constant container, not a dict).
    """

    def __init__(self, model: torch.nn.Module, var_name: str) -> None:
        super().__init__()
        self.model = model
        self.var_name = var_name

    def forward(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor,
        fparam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ret = self.model.forward_lower(
            extended_coord,
            extended_atype,
            nlist,
            mapping,
            fparam=fparam,
        )
        return ret["atom_" + self.var_name], ret[self.var_name], ret["mask"]


class TorchScriptProperty(torch.nn.Module):
    """A traced property model behind the interface of a frozen model.

    Parameters
    ----------
    core : torch.nn.Module
        The traced ``_Lower`` (a ScriptModule).
    rcut, ntypes, sel, mixed_types, dim_fparam, var_name, task_dim,
    intensive, type_map : the model's own answers to the same queries.
    dim_uparam : int
        Width of the per-atom row (1, followed by the V slots for MLUV).
    model_def_script : str
        The model section of the training input as JSON; the evaluators read
        the output definition from it.
    """

    def __init__(
        self,
        core: torch.nn.Module,
        rcut: float,
        ntypes: int,
        sel: list[int],
        mixed_types: bool,
        dim_fparam: int,
        dim_uparam: int,
        var_name: str,
        task_dim: int,
        intensive: bool,
        type_map: list[str],
        model_def_script: str,
    ) -> None:
        super().__init__()
        self.core = core
        self.rcut = float(rcut)
        self.ntypes = int(ntypes)
        self.sel = [int(nn) for nn in sel]
        self.is_mixed_types = bool(mixed_types)
        self.dim_fparam = int(dim_fparam)
        self.dim_uparam = int(dim_uparam)
        self.var_name = str(var_name)
        self.task_dim = int(task_dim)
        self.is_intensive = bool(intensive)
        self.type_map = [str(tt) for tt in type_map]
        self.model_def_script = str(model_def_script)

    def _run(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None,
        fparam: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The traced function takes tensors: an absent frame parameter is an
        # empty one, and a model that reads one always gets it.  A model that
        # folds periodic images onto their owners (DPA4C) needs the mapping.
        if mapping is None:
            raise RuntimeError(
                "the mapping of the extended atoms onto the local ones is "
                "missing: this model folds periodic images onto their owners"
            )
        if fparam is not None:
            fp = fparam
        else:
            fp = torch.zeros(
                (1, self.dim_fparam),
                dtype=extended_coord.dtype,
                device=extended_coord.device,
            )
        return self.core(extended_coord, extended_atype, nlist, mapping, fp)

    @torch.jit.export
    def forward_common_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        uparam: torch.Tensor | None,
        do_atomic_virial: bool,
        charge_spin: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        # a property model reads neither aparam nor uparam nor the charge
        # state: the frame parameter is its only input besides the structure
        ret = self._run(extended_coord, extended_atype, nlist, mapping, fparam)
        return {
            self.var_name: ret[0],
            self.var_name + "_redu": ret[1],
            "mask": ret[2],
        }

    @torch.jit.export
    def forward_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        uparam: torch.Tensor | None,
        do_atomic_virial: bool,
        charge_spin: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        ret = self._run(extended_coord, extended_atype, nlist, mapping, fparam)
        return {
            "atom_" + self.var_name: ret[0],
            self.var_name: ret[1],
            "mask": ret[2],
        }

    @torch.jit.export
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
    ) -> dict[str, torch.Tensor]:
        # The Python evaluator calls this with coordinates alone and relies on
        # the model to build its neighbor list, which a traced model cannot.
        raise RuntimeError(
            "This model was traced for forward_lower, the entry of the C++ "
            "interface and of the LAMMPS pair styles; the Python evaluator "
            "takes the checkpoint it was made from."
        )

    @torch.jit.export
    def get_rcut(self) -> float:
        return self.rcut

    @torch.jit.export
    def get_ntypes(self) -> int:
        return self.ntypes

    @torch.jit.export
    def get_type_map(self) -> list[str]:
        return self.type_map

    @torch.jit.export
    def get_sel(self) -> list[int]:
        return self.sel

    @torch.jit.export
    def mixed_types(self) -> bool:
        return self.is_mixed_types

    @torch.jit.export
    def get_dim_fparam(self) -> int:
        return self.dim_fparam

    @torch.jit.export
    def get_dim_aparam(self) -> int:
        return 0

    @torch.jit.export
    def get_dim_uparam(self) -> int:
        return self.dim_uparam

    @torch.jit.export
    def get_uparam_mode(self) -> str:
        return "frame" if self.is_intensive and self.dim_uparam == 1 else "atomic"

    @torch.jit.export
    def get_var_name(self) -> str:
        return self.var_name

    @torch.jit.export
    def get_task_dim(self) -> int:
        return self.task_dim

    @torch.jit.export
    def get_intensive(self) -> bool:
        return self.is_intensive

    @torch.jit.export
    def get_sel_type(self) -> list[int]:
        return list(range(self.ntypes))

    @torch.jit.export
    def model_output_type(self) -> list[str]:
        return [self.var_name]

    @torch.jit.export
    def has_default_fparam(self) -> bool:
        return False

    @torch.jit.export
    def has_default_uparam(self) -> bool:
        return False

    @torch.jit.export
    def has_default_chg_spin(self) -> bool:
        return False

    @torch.jit.export
    def has_chg_spin_ebd(self) -> bool:
        return False

    @torch.jit.export
    def get_model_def_script(self) -> str:
        return self.model_def_script


def _example(model: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    """The inputs of ``forward_lower`` for a small made-up structure: atoms
    of every type on a simple-cubic lattice, in a cell not longer than the
    cutoff, so that every atom has neighbors.  The list is built the DeePMD
    way for the layout of the model.
    """
    from deepmd.pt.utils.nlist import (
        extend_input_and_build_neighbor_list,
    )

    atomic_model = model.atomic_model
    rcut = float(atomic_model.get_rcut())
    ntypes = int(atomic_model.get_ntypes())
    sel = [int(nn) for nn in atomic_model.get_sel()]
    dim_fparam = int(atomic_model.get_dim_fparam())
    grid = max(2, int(np.ceil(ntypes ** (1.0 / 3.0))))
    sites = grid**3
    coords = (
        np.stack(np.meshgrid(*[np.arange(grid)] * 3, indexing="ij"), axis=-1)
        .reshape(-1, 3)
        .astype(np.float64)
        * 2.5
        + 0.3
    )
    atype = np.arange(sites, dtype=np.int64) % max(ntypes, 1)
    box = np.eye(3, dtype=np.float64) * (2.5 * grid)
    # a model without a capacity gets one for the example only
    sel_example = [min(nn, _EXAMPLE_CAPACITY) if nn > 0 else 1 for nn in sel]
    with torch.device("cpu"):
        extended_coord, extended_atype, mapping, nlist = (
            extend_input_and_build_neighbor_list(
                torch.tensor(coords.reshape(1, -1), dtype=torch.float64),
                torch.tensor(atype.reshape(1, -1)),
                rcut,
                sel_example,
                mixed_types=bool(atomic_model.mixed_types()),
                box=torch.tensor(box.reshape(1, 9), dtype=torch.float64),
            )
        )
    fparam = torch.zeros((1, max(dim_fparam, 1)), dtype=torch.float64, device="cpu")
    return extended_coord, extended_atype, nlist, mapping, fparam


def freeze_torchscript_property(
    model: torch.nn.Module, model_params: dict[str, Any], output: str
) -> None:
    """Save a property model (MLU, MLUV) of the pt_expt backend as TorchScript.

    Parameters
    ----------
    model : torch.nn.Module
        The model built from its checkpoint, in evaluation mode.
    model_params : dict
        The model section of the training input (the definition script of
        the output definition comes from it).
    output : str
        Path of the ``.pth`` file.
    """
    atomic_model = model.atomic_model
    var_name = model.get_var_name()
    sel = [int(nn) for nn in atomic_model.get_sel()]
    if atomic_model.mixed_types() and (
        len(sel) != 1 or not 0 < sel[0] <= _EXAMPLE_CAPACITY
    ):
        raise ValueError(
            "A model that mixes types is traced for a neighbor list of sel "
            f"slots; give its descriptor a finite sel of at most {_EXAMPLE_CAPACITY} "
            f"(got {sel})."
        )
    # the example lives on the CPU; the traced module keeps its tensors there
    with torch.no_grad(), _traced_as_plain_modules():
        model = model.cpu()
        example = _example(model)
        core = torch.jit.trace(_Lower(model, var_name), example, check_trace=False)
        _devices_follow_the_inputs(core)
        # the module that is saved carries the edited graphs
        buffer = io.BytesIO()
        torch.jit.save(core, buffer)
        buffer.seek(0)
        core = torch.jit.load(buffer)
        atom_width = int(core(*example)[0].shape[-1])
    def_script = dict(model_params)
    def_script["descriptor"] = dict(def_script.get("descriptor") or {})
    # the capacity the model was fitted with, not the default of the argument
    def_script["descriptor"]["sel"] = sel
    frozen = torch.jit.script(
        TorchScriptProperty(
            core,
            atomic_model.get_rcut(),
            atomic_model.get_ntypes(),
            atomic_model.get_sel(),
            atomic_model.mixed_types(),
            atomic_model.get_dim_fparam(),
            atom_width,
            var_name,
            model.get_task_dim(),
            model.get_intensive(),
            list(atomic_model.get_type_map()),
            json.dumps(def_script),
        )
    )
    torch.jit.save(frozen, output, {"data_modifier.pth": ""})
