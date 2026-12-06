# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C in the pt backend.

The descriptor is implemented once, on the dpmodel backend, and made a
PyTorch module by the pt_expt backend.  The pt backend registers that module
under the descriptor's name, so that a model of this backend can be built
around it (MLUV, which only the pt backend fits, with a DPA4C descriptor).
"""

from deepmd.pt_expt.descriptor.dpa4c import (
    DescrptDPA4C,
)

from .base_descriptor import (
    BaseDescriptor,
)

BaseDescriptor.register("dpa4c")(DescrptDPA4C)

__all__ = ["DescrptDPA4C"]
