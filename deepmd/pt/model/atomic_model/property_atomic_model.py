# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.pt.model.task.mlu import (
    MLUFitting,
)
from deepmd.pt.model.task.mluv import (
    MLUVFitting,
)
from deepmd.pt.model.task.property import (
    PropertyFittingNet,
)

from .dp_atomic_model import (
    DPAtomicModel,
)

_ALLOWED_PROPERTY_FITTINGS = (PropertyFittingNet, MLUFitting, MLUVFitting)


class DPPropertyAtomicModel(DPAtomicModel):
    def __init__(
        self, descriptor: Any, fitting: Any, type_map: Any, **kwargs: Any
    ) -> None:
        if not isinstance(fitting, _ALLOWED_PROPERTY_FITTINGS):
            raise TypeError(
                "fitting must be an instance of PropertyFittingNet or "
                "MLUFitting for DPPropertyAtomicModel"
            )
        super().__init__(descriptor, fitting, type_map, **kwargs)

    def get_compute_stats_distinguish_types(self) -> bool:
        """Get whether the fitting net computes stats which are not distinguished between different types of atoms."""
        return self.fitting_net.get_distinguish_types()

    def get_intensive(self) -> bool:
        """Whether the fitting property is intensive."""
        return self.fitting_net.get_intensive()

    def compute_or_load_out_stat(
        self,
        merged: Any,
        stat_file_path: Any = None,
    ) -> None:
        """Compute the output statistics for the fitting net.

        Fittings that normalize their own output per channel (mluv) derive
        their statistics from the Hubbard terms themselves; the per-type
        label statistics do not apply.
        """
        if getattr(self.fitting_net, "own_out_stat", False):
            return
        super().compute_or_load_out_stat(merged, stat_file_path=stat_file_path)

    def apply_out_stat(
        self,
        ret: dict[str, torch.Tensor],
        atype: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply the stat to each atomic output.
        In property fitting, each output will be multiplied by label std and then plus the label average value.

        Parameters
        ----------
        ret
            The returned dict by the forward_atomic method
        atype
            The atom types. nf x nloc. It is useless in property fitting.

        """
        if getattr(self.fitting_net, "own_out_stat", False):
            # mluv applies its per-channel statistics inside the fitting
            return ret
        out_bias, out_std = self._fetch_out_stat(self.bias_keys)
        if self.get_compute_stats_distinguish_types():
            for kk in self.bias_keys:
                ret[kk] = ret[kk] * out_std[kk][atype] + out_bias[kk][atype]
        else:
            for kk in self.bias_keys:
                ret[kk] = ret[kk] * out_std[kk][0] + out_bias[kk][0]
        return ret
