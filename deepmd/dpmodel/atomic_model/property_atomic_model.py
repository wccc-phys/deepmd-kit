# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.fitting.mlu_fitting import (
    MLUFitting,
)
from deepmd.dpmodel.fitting.property_fitting import (
    PropertyFittingNet,
)

from .dp_atomic_model import (
    DPAtomicModel,
)

_ALLOWED_PROPERTY_FITTINGS: list[type] = [PropertyFittingNet, MLUFitting]


def register_property_fitting(cls: type) -> None:
    """Allow another fitting class that predicts a per-atom property for
    :class:`DPPropertyAtomicModel`.  A backend calls this for a fitting of
    its own (the mluv fitting of the pt backend, which the pt_expt backend
    uses for MLUV).
    """
    if cls not in _ALLOWED_PROPERTY_FITTINGS:
        _ALLOWED_PROPERTY_FITTINGS.append(cls)


class DPPropertyAtomicModel(DPAtomicModel):
    r"""Generic atomic property map :math:`p_i=F_\theta(\mathcal D_i)`.

    Extensive frame properties use :math:`p=\sum_i p_i`.
    """

    def __init__(
        self, descriptor: Any, fitting: Any, type_map: list[str], **kwargs: Any
    ) -> None:
        if not isinstance(fitting, tuple(_ALLOWED_PROPERTY_FITTINGS)):
            raise TypeError(
                "fitting must be a property fitting of this backend or one "
                "registered with register_property_fitting for "
                "DPPropertyAtomicModel, got "
                f"{type(fitting).__name__}"
            )
        super().__init__(descriptor, fitting, type_map, **kwargs)

    def get_compute_stats_distinguish_types(self) -> bool:
        """Get whether the fitting net computes stats which are not distinguished between different types of atoms."""
        return self.fitting_net.get_distinguish_types()

    def get_intensive(self) -> bool:
        """Whether the fitting property is intensive."""
        return self.fitting_net.intensive

    def apply_out_stat(
        self,
        ret: dict[str, Array],
        atype: Array,
    ) -> dict[str, Array]:
        """Apply the stat to each atomic output.

        In property fitting, each output will be multiplied by label std and then plus the label average value.

        Parameters
        ----------
        ret
            The returned dict by the forward_atomic method
        atype
            The atom types. nf x nloc. It is useless in property fitting.

        """
        out_bias, out_std = self._fetch_out_stat(self.bias_keys)
        if self.get_compute_stats_distinguish_types():
            for kk in self.bias_keys:
                ret[kk] = ret[kk] * out_std[kk][atype] + out_bias[kk][atype]
        else:
            for kk in self.bias_keys:
                ret[kk] = ret[kk] * out_std[kk][0] + out_bias[kk][0]
        return ret
