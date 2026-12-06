# SPDX-License-Identifier: LGPL-3.0-or-later
"""The MLU and MLUV losses for the trainer of the pt_expt backend."""

import weakref
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.loss.mlu import (
    MLULoss,
)
from deepmd.pt.loss.mluv import (
    MLUVLoss,
)

__all__ = ["MLULossExpt", "MLUVLossExpt"]


def _model_getter(model: Any) -> Callable[[], Any]:
    """A callable that gives the model, or None once it is gone: a weak
    reference where the object admits one, else the object itself (not
    registered as a submodule either way, so it stays out of the parameters
    and of the state dict of the loss).
    """
    if model is None:
        return lambda: None
    try:
        ref = weakref.ref(model)
    except TypeError:
        # not weakly referenceable (a plain namespace of a test)
        return lambda: model
    return ref


class MLULossExpt(MLULoss):
    """The MLU loss behind the loss interface of the pt_expt backend.

    The property loss the trainer took for ``mlu`` asks for one label per
    frame; the per-atom layout of the atomic mode (``uparam.npy`` of shape
    ``(nf, natoms)``, read as ``atom_uparam``) has its own requirement,
    which this loss carries.  In the atomic mode the loss is taken in the
    output statistics of the atoms' types, as the loss of the pt backend
    takes it: the model predicts the mean U of the type plus the deviation
    of the type times the network output, and an error counts in units of
    that deviation whatever the element -- taken in eV, the elements with a
    large deviation (Cu, Ni) would take the step and Au, UO2 or CeO2 would
    keep the mean U of their element.  Frame mode is trained as before.

    Parameters
    ----------
    model : torch.nn.Module or None
        The model whose output statistics normalize the atomic loss.  The
        loss keeps a reference to it, not a submodule.
    """

    def __init__(
        self, *args: Any, model: torch.nn.Module | None = None, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        # object.__setattr__: a module would be registered as a submodule
        object.__setattr__(self, "_model_get", _model_getter(model))

    @property
    def takes_atom_types(self) -> bool:
        """Whether the loss reads the types of the atoms of the batch (the
        trainer hands them over with the prediction).
        """
        return not self.intensive

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Any],
        label_dict: dict[str, Any],
        mae: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        if not self.intensive:
            # one number per atom comes in as (nf, natoms); the prediction
            # has the axis of the task dimension (nf, natoms, 1)
            key = f"atom_{self.var_name}"
            label, pred = label_dict[key], model_dict[key]
            if label.shape != pred.shape:
                label_dict = {**label_dict, key: label.reshape(pred.shape)}
        return super().call(learning_rate, natoms, model_dict, label_dict, mae)

    def _statistics(
        self, pred: Any, has_u: Any, model_dict: dict[str, Any]
    ) -> tuple[Any, Any]:
        model = self._model_get()
        types = model_dict.get("atom_types")
        if self.intensive or model is None or types is None or self.out_std is not None:
            return super()._statistics(pred, has_u, model_dict)
        # the per-type statistics the model applies to its output
        out_std = model.atomic_model.out_std[0]
        out_bias = model.atomic_model.out_bias[0]
        types = types.reshape(-1)[has_u]
        return out_std[types].reshape(-1), out_bias[types].reshape(-1)

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        """The metrics of ``more_loss`` the trainer prints."""
        return tuple(
            name
            for name in ("smooth_mae", "mae", "mse", "rmse", "mape")
            if name in self.metric
        )

    def frame_transform(self, type_map: list[str], stream: str = "default"):  # noqa: ANN201
        """A supervised loss needs no per-frame transform."""
        return None

    def supports_ragged_batches(self) -> bool:
        return False


class MLUVLossExpt(MLUVLoss):
    """The MLUV loss of the pt backend behind the loss interface of the
    dpmodel and pt_expt backends: the trainer evaluates the model itself and
    hands the prediction to the loss.

    Parameters
    ----------
    model : torch.nn.Module or None
        The model whose fitting carries the channel table and the statistics
        that normalize the labels.  The loss keeps a reference to it, not a
        submodule.
    """

    def __init__(
        self, *args: Any, model: torch.nn.Module | None = None, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        # object.__setattr__: a module would be registered as a submodule
        object.__setattr__(self, "_model_get", _model_getter(model))

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        """The metrics of ``more_loss``: those of the U head behind ``l_``,
        those of the V slots behind ``v_``.
        """
        return tuple(f"{head}_{name}" for head in ("l", "v") for name in self.metric)

    def frame_transform(self, type_map: list[str], stream: str = "default"):  # noqa: ANN201
        """A supervised loss needs no per-frame transform."""
        return None

    def supports_ragged_batches(self) -> bool:
        return False

    def forward(
        self,
        cur_lr: float | torch.Tensor | None,
        natoms: int,
        model_pred: dict[str, torch.Tensor],
        label: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The loss of a prediction the trainer has made."""
        model = self._model_get()
        if model is None:
            raise RuntimeError(
                "The mluv loss needs the model whose fitting holds the channel "
                "table and the statistics (model=...)."
            )
        return self._eval_terms(
            model_pred,
            model.atomic_model.fitting_net,
            float(
                getattr(model.atomic_model, "rcut", None)
                or model.atomic_model.get_rcut()
            ),
            label,
        )
