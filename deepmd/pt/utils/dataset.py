# SPDX-License-Identifier: LGPL-3.0-or-later

import glob
import logging
import os
from typing import (
    Any,
)

import numpy as np
from torch.utils.data import (
    Dataset,
)

from deepmd.pt.modifier import (
    BaseModifier,
)
from deepmd.pt.utils.env import (
    NUM_WORKERS,
)

log = logging.getLogger(__name__)

#: Number of columns of one Hubbard term row (term-list uparam layout).
TERM_WIDTH = 6
from deepmd.utils.data import (
    DataRequirementItem,
    DeepmdData,
)


class DeepmdDataSetForLoader(Dataset):
    def __init__(
        self,
        system: str,
        type_map: list[str] | None = None,
        modifier: BaseModifier | None = None,
    ) -> None:
        """Construct DeePMD-style dataset containing frames cross different systems.

        Args:
        - systems: Paths to systems.
        - type_map: Atom types.
        - modifier: Data modifier.
        """
        self.system = system
        self._type_map = type_map
        self.modifier = modifier
        self._data_system = DeepmdData(
            sys_path=system, type_map=self._type_map, modifier=self.modifier
        )
        self.mixed_type = self._data_system.mixed_type
        self._ntypes = self._data_system.get_ntypes()
        self._natoms = self._data_system.get_natoms()
        self._natoms_vec = self._data_system.get_natoms_vec(self._ntypes)
        # Hubbard term tables (term-list uparam.npy): the term codes use the
        # 1-based index in the system's own type_map, while the batches carry
        # atom types in the model's type_map. When the two differ, the codes
        # are converted when the frame is loaded.
        self._uparam_is_term_table = self._detect_term_table()
        self._uparam_sys_tmap = (
            self._read_system_type_map() if self._uparam_is_term_table else None
        )

    def __len__(self) -> int:
        return self._data_system.nframes

    @property
    def data_system(self) -> DeepmdData:
        """Expose the underlying DeePMD data system."""
        return self._data_system

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Get a frame from the selected system."""
        b_data = self._data_system.get_item_torch(index, max(1, NUM_WORKERS))
        self._remap_uparam_codes(b_data)
        b_data["natoms"] = self._natoms_vec
        return b_data

    def _detect_term_table(self) -> bool:
        """Whether this system stores uparam.npy in the term-list layout
        (nf, nmax, 6).
        """
        for set_dir in sorted(glob.glob(os.path.join(self.system, "set.*"))):
            path = os.path.join(set_dir, "uparam.npy")
            if os.path.isfile(path):
                arr = np.load(path, mmap_mode="r")
                return arr.ndim == 3 and arr.shape[-1] == TERM_WIDTH
        return False

    def _read_system_type_map(self) -> list[str] | None:
        """The element names of the system's own type_map.raw."""
        path = os.path.join(self.system, "type_map.raw")
        if not os.path.isfile(path):
            return None
        with open(path) as fp:
            return fp.read().split()

    def _remap_uparam_codes(self, b_data: dict[str, Any]) -> None:
        """Convert the term codes to the model's type domain, in place.

        A no-op unless the frame carries a term table and the system's
        type_map differs from the model's.
        """
        if not (
            self._uparam_is_term_table
            and self._uparam_sys_tmap
            and "uparam" in b_data
            and self._type_map
            and list(self._uparam_sys_tmap) != list(self._type_map)
        ):
            return
        from deepmd.dpmodel.utils.hubbard_terms import (
            remap_term_types,
        )

        arr = b_data["uparam"]
        rows = np.asarray(arr).reshape(-1, TERM_WIDTH)
        b_data["uparam"] = np.asarray(
            remap_term_types(rows, self._uparam_sys_tmap, list(self._type_map))
        ).reshape(np.asarray(arr).shape)

    def add_data_requirement(self, data_requirement: list[DataRequirementItem]) -> None:
        """Add data requirement for this data system."""
        for data_item in data_requirement:
            self._data_system.add(
                data_item["key"],
                data_item["ndof"],
                atomic=data_item["atomic"],
                must=data_item["must"],
                high_prec=data_item["high_prec"],
                type_sel=data_item["type_sel"],
                repeat=data_item["repeat"],
                default=data_item["default"],
                dtype=data_item["dtype"],
                output_natoms_for_type_sel=data_item["output_natoms_for_type_sel"],
                special_shape=getattr(data_item, "special_shape", None),
            )

    def preload_and_modify_all_data_torch(self) -> None:
        self._data_system.preload_and_modify_all_data_torch(max(1, NUM_WORKERS))
