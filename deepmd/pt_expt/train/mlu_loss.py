# SPDX-License-Identifier: LGPL-3.0-or-later
"""The MLU and MLUV losses for the trainer of the pt_expt backend."""

import weakref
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


class MLULossExpt(MLULoss):
    """The MLU loss behind the loss interface of the pt_expt backend.

    The property loss the trainer took for ``mlu`` asks for one label per
    frame; the per-atom layout of the atomic mode (``uparam.npy`` of shape
    ``(nf, natoms)``, read as ``atom_uparam``) has its own requirement,
    which this loss carries.  Frame mode is trained as before.
    """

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
        object.__setattr__(
            self, "_model_ref", weakref.ref(model) if model is not None else None
        )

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
        model = self._model_ref() if self._model_ref is not None else None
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
