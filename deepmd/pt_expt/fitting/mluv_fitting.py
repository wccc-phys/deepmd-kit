# SPDX-License-Identifier: LGPL-3.0-or-later
"""The MLUV fitting (Hubbard U and V) of the pt backend as a fitting of the
pt_expt backend.
"""

from typing import (
    Any,
)

from deepmd.pt.model.task.mluv import (
    MLUVFitting as MLUVFittingPT,
)

from deepmd.dpmodel.atomic_model.property_atomic_model import (
    register_property_fitting,
)

from .base_fitting import (
    BaseFitting,
)

__all__ = ["MLUVFitting"]


@BaseFitting.register("mluv")
class MLUVFitting(MLUVFittingPT):
    """Hubbard U and V predictor for the pt_expt backend.

    The fitting is the one of the pt backend; the trainer of this backend
    sets its channel table and statistics from the term tables of the
    training data at start-up (``setup_mluv_from_data``), and the model hands
    it the neighbor-list geometry of every evaluation
    (``MLUVModel.call_common_lower``).  What follows is the surface that the
    atomic model shared by the dpmodel and pt_expt backends asks of a fitting
    and that the fitting of the pt backend does not have.
    """

    vacuum_ref: bool = False

    def has_experts(self) -> bool:
        return False

    def has_expert_router(self) -> bool:
        return False

    def needs_vacuum_descriptor(self) -> bool:
        return False

    def compute_input_stats(self, *args: Any, **kwargs: Any) -> None:
        """Nothing to compute: the channels and the U and V statistics come
        from the term tables of the training data.
        """
        return None

    def set_case_embd(self, case_idx: int) -> None:
        """The model takes no case embedding."""

    def get_distinguish_types(self) -> bool:
        return False

    def adam_route_patterns(self) -> list[str]:
        return []

    def call_graph(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "the mluv fitting has no graph lower; freeze the model as "
            "TorchScript (dp --pt-expt freeze -o model.pth)"
        )


# the shared property atomic model takes the fittings it knows
register_property_fitting(MLUVFittingPT)
