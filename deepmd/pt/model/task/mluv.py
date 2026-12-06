# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting of the Hubbard U and V parameters (``fitting_net.type = "mluv"``).

The fitting predicts, for every local atom ``i``, the on-site Hubbard U and
the intersite Hubbard V towards every neighbor-list slot ``k``:

``uparam[i] = [U_i, V_i1 ... V_i,nv]``

- **U head**: exactly the ``mlu`` network on the descriptor and ``fparam``
  (temperature).  Atoms whose element carries no U channel output 0.
- **V head**: the symmetric pair network of the DeePUV design, section 3.2:

  ``V_ik = 1/2 [ h(D_i, D_j, g(r_ik), p(c_i, c_j))
              + h(D_j, D_i, g(r_ik), p(c_j, c_i)) ]``

  with ``g`` a small radial network on the pair distance, and ``p`` built
  from channel embeddings ``e``: ``e(c_i) + e(c_j)`` and ``|e(c_i) - e(c_j)|``,
  so that swapping the two ends leaves the value unchanged.  The output of a
  slot is 0 when the neighbor slot is padding or when either end carries no
  channel.

The V head needs the neighbor list, the extended coordinates and the
extended-to-local mapping, which ordinary fittings never receive.
``requires_pair_geometry`` declares the capability;
:class:`~deepmd.pt.model.atomic_model.dp_atomic_model.DPAtomicModel`
forwards ``pair_geometry=(nlist, extended_coord, mapping)`` to fittings that
declare it.  All other fittings see no change.

Channels, ``nv``, ``rcut`` and the U/V statistics are not configurable: they
are read from the training data by the trainer
(:func:`deepmd.pt.train.training.setup_mluv_from_data`) and set through
:meth:`set_channels`.  They are serialized with the model.
"""

import logging
from typing import (
    Any,
    Optional,
)

import numpy as np
import torch

from deepmd.dpmodel import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
from deepmd.dpmodel.utils.seed import (
    child_seed,
)
from deepmd.pt.model.network.mlp import (
    FittingNet,
)
from deepmd.pt.model.task.fitting import (
    Fitting,
)
from deepmd.pt.model.task.mlu import (
    MLUFitting,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.env import (
    DEFAULT_PRECISION,
)
from deepmd.pt.utils.utils import (
    to_numpy_array,
    to_torch_tensor,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

dtype = env.GLOBAL_PT_FLOAT_PRECISION
device = env.DEVICE

log = logging.getLogger(__name__)

#: Hidden layers of the small radial network ``g``.
RADIAL_NEURON = [8, 8]
#: Width of the radial feature fed to the pair network.
RADIAL_WIDTH = 8
#: Number of columns of one term row: [code_a, code_b, atom_i, atom_j,
#: distance, value].
TERM_WIDTH = 6


@Fitting.register("mluv")
class MLUVFitting(MLUFitting):
    """Fitting the Hubbard U and V values (uparam) of the system.

    Predicts ``uparam`` of width ``1 + nv``: the on-site Hubbard U (the
    ``mlu`` head) followed by one intersite Hubbard V per neighbor-list slot.
    Atomic mode only; ``intensive`` is forced to ``False``.  ``numb_uparam``
    is 0 because ``uparam`` is the output, as for ``mlu``.

    The channels, ``nv = sum(descriptor.get_sel())``, ``rcut`` and the
    statistics are set after construction by :meth:`set_channels`, which the
    trainer calls after reading the term tables of the training data.

    Parameters
    ----------
    ntypes : int
        Element count.
    dim_descrpt : int
        Embedding width per atom.
    neuron : list[int]
        Number of neurons in each hidden layer of the U head.
    v_neuron : list[int]
        Number of neurons in each hidden layer of the V pair network.
    v_activation : str
        Activation function of the V head.
    v_dim_embd : int
        Dimension of the channel embedding ``e``.
    v_dim_proj : int
        Width of the projected descriptor feature of the V pair network.
    bias_atom_p : torch.Tensor, optional
        Average property per atom for each element (U head).
    intensive : bool, optional
        Must not be ``True``; MLUV is atomic only.
    resnet_dt : bool
        Using time-step in the ResNet construction.
    numb_fparam : int
        Number of frame parameters (typically 1 for temperature).
    numb_aparam : int
        Number of atomic parameters.
    dim_case_embd : int
        Dimension of case specific embedding.
    activation_function : str
        Activation function of the U head.
    precision : str
        Numerical precision.
    mixed_types : bool
        If true, use a uniform fitting net for all atom types.
    trainable : bool or list[bool]
        Trainability of the network parameters.
    seed : int, optional
        Random seed.
    default_fparam : list, optional
        Default frame parameter.
    distinguish_types : bool
        Whether to distinguish atom types when computing output stats.
    """

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        neuron: list[int] = [128, 128, 128],
        bias_atom_p: torch.Tensor | None = None,
        intensive: bool | None = None,
        resnet_dt: bool = True,
        numb_fparam: int = 1,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        mixed_types: bool = True,
        trainable: bool | list[bool] = True,
        seed: int | None = None,
        default_fparam: list | None = None,
        distinguish_types: bool = True,
        v_neuron: list[int] = [64, 64],
        v_activation: str = "tanh",
        v_dim_embd: int = 8,
        v_dim_proj: int = 64,
        **kwargs: Any,
    ) -> None:
        self.v_neuron = list(v_neuron)
        self.v_activation = v_activation
        self.v_dim_embd = int(v_dim_embd)
        self.v_dim_proj = int(v_dim_proj)
        # Set by set_channels; until then the V head is undefined.  The
        # fields must exist for TorchScript, which captures them at script
        # time; set_channels keeps their types.
        self.channels: list[tuple[str, int, int]] | None = None
        self.nc = 0
        self.nv = 0
        self.rcut = 0.0
        # width of the radial feature (TorchScript reads it as a field)
        self.radial_width: int = RADIAL_WIDTH
        if intensive:
            log.warning("fitting type mluv is atomic only; ignoring intensive=True.")
        super().__init__(
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            neuron=neuron,
            bias_atom_p=bias_atom_p,
            # atomic mode only
            intensive=False,
            resnet_dt=resnet_dt,
            # fparam (temperature) is the input; uparam is the OUTPUT.
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            activation_function=activation_function,
            precision=precision,
            mixed_types=mixed_types,
            trainable=trainable,
            seed=seed,
            default_fparam=default_fparam,
            distinguish_types=distinguish_types,
            **kwargs,
        )
        # Capability flags: DPAtomicModel.forward_atomic forwards the pair
        # geometry to fittings with requires_pair_geometry; the property
        # atomic model leaves the output statistics to the fitting when
        # own_out_stat is set (U and V are normalized per channel here).
        # Assigned after super().__init__ because Fitting.__init__ sets the
        # default of requires_pair_geometry.
        self.requires_pair_geometry = True
        self.own_out_stat = True
        # Whether the next forward runs under the symbolic trace that
        # torch.compile goes through (the model that runs the trace sets
        # it): the V head then evaluates every slot, see ``_forward_v``.  A
        # plain flag, not a buffer: it is not part of the model.
        self.trace_all_slots = False
        # Pair geometry of the current forward, stored by set_pair_geometry.
        # Kept in buffers so that TorchScript always sees tensors: an
        # attribute that is None at scripting time is typed NoneType and
        # cannot take a tensor later.
        self.register_buffer(
            "pair_nlist",
            torch.empty(0, dtype=torch.long, device="cpu"),
            persistent=False,
        )
        self.register_buffer(
            "pair_extended_coord", torch.empty(0, device="cpu"), persistent=False
        )
        self.register_buffer(
            "pair_mapping",
            torch.empty(0, dtype=torch.long, device="cpu"),
            persistent=False,
        )
        # number of columns of uparam is 1 + nv; kept as a persistent buffer
        # so the frozen (TorchScript) model carries it for the C++ lower
        self.register_buffer(
            "nv_buffer", torch.zeros(1, dtype=self.prec, device=device)
        )
        # [rcut, nv] of the trained head, so that a model rebuilt from its
        # training configuration can restore its channel table before it is
        # scripted (see rebuild_from_state_dict)
        self.register_buffer("head_meta", torch.zeros(2, dtype=self.prec, device="cpu"))

    # ------------------------------------------------------------------
    # channel table and V head
    # ------------------------------------------------------------------
    def _set_buffer(self, name: str, value: torch.Tensor) -> None:
        """Register or update a buffer of the fixed name."""
        if name in getattr(self, "_buffers", {}):
            setattr(self, name, value.to(device))
        else:
            self.register_buffer(name, value.to(device))

    def set_channels(
        self,
        channels: list[tuple[str, int, int]],
        rcut: float,
        nv: int,
        u_avg: np.ndarray | None = None,
        u_std: np.ndarray | None = None,
        v_avg: np.ndarray | None = None,
        v_std: np.ndarray | float | None = None,
    ) -> None:
        """Set the channel table and build the V head.

        Parameters
        ----------
        channels
            Ordered channel table, each channel an ``(element, n, l)`` tuple,
            collected from the term tables of the training data.
        rcut
            Descriptor cutoff; the neighbor slots never exceed it.
        nv
            Number of neighbor-list slots, ``sum(descriptor.get_sel())``.
        u_avg, u_std
            Per-channel U mean and deviation from the U labels; defaults to
            0 and 1.
        v_avg
            Per-channel-pair V mean (indexed ``min*nc + max``); defaults to 0.
        v_std
            Per-channel-pair V deviation, indexed like ``v_avg``; a single
            number or None gives that deviation for every pair (1 by
            default).
        """
        channels = [(str(el), int(n), int(l)) for el, n, l in channels]
        if self.channels is not None and self.channels != channels:
            raise ValueError(
                "MLUVFitting channels are already set and cannot be changed "
                f"({self.channels} != {channels})."
            )
        self.channels = channels
        nc = len(self.channels)
        if nc == 0:
            raise ValueError(
                "The channel table of an mluv model is empty; the training "
                "data carry no Hubbard term."
            )
        self.rcut = float(rcut)
        self.nv = int(nv)
        self.nc = nc
        self._set_buffer(
            "nv_buffer", torch.tensor([float(nv)], dtype=self.prec, device=device)
        )
        # channel id per atom type: first channel of the element, or -1
        type_map = list(self.type_map or [])
        cid_of_type = []
        for tt in range(self.ntypes):
            el = type_map[tt] if tt < len(type_map) else None
            cid = -1
            for kk, (ce, _nn, _ll) in enumerate(self.channels):
                if ce == el:
                    cid = kk
                    break
            cid_of_type.append(cid)
        self._set_buffer(
            "channel_of_type",
            torch.tensor(cid_of_type, dtype=torch.long, device=device),
        )
        # the channel table: [1-based type index, n, l] per channel
        self._set_buffer(
            "channel_table",
            torch.tensor(
                [
                    [type_map.index(ce) + 1 if ce in type_map else 0, nn, ll]
                    for ce, nn, ll in self.channels
                ],
                dtype=torch.long,
                device=device,
            ),
        )
        self._set_buffer(
            "head_meta",
            torch.tensor([self.rcut, self.nv], dtype=self.prec, device=device),
        )
        u_avg = (
            np.zeros(nc, dtype=np.float64)
            if u_avg is None
            else np.asarray(u_avg, dtype=np.float64)
        )
        u_std = (
            np.ones(nc, dtype=np.float64)
            if u_std is None
            else np.asarray(u_std, dtype=np.float64)
        )
        v_avg = (
            np.zeros(nc * nc, dtype=np.float64)
            if v_avg is None
            else np.asarray(v_avg, dtype=np.float64)
        )
        v_std = (
            np.ones(nc * nc, dtype=np.float64)
            if v_std is None
            else np.broadcast_to(
                np.asarray(v_std, dtype=np.float64).reshape(-1), (nc * nc,)
            ).copy()
        )
        self._set_buffer("u_avg", torch.tensor(u_avg, dtype=self.prec, device=device))
        self._set_buffer("u_std", torch.tensor(u_std, dtype=self.prec, device=device))
        self._set_buffer("v_avg", torch.tensor(v_avg, dtype=self.prec, device=device))
        self._set_buffer("v_std", torch.tensor(v_std, dtype=self.prec, device=device))
        self._build_v_nets()

    def _build_v_nets(self) -> None:
        """Build the channel embedding, the radial network g and the pair
        network h.
        """
        nc = len(self.channels)

        def keep_weights(new: torch.nn.Module, old: torch.nn.Module) -> torch.nn.Module:
            # a rebuilt head keeps its weights as long as the shapes agree
            try:
                new.load_state_dict(old.state_dict())
            except RuntimeError:
                pass
            return new

        emb = torch.nn.Embedding(nc, self.v_dim_embd, dtype=self.prec, device=device)
        if hasattr(self, "channel_embedding"):
            emb = keep_weights(emb, self.channel_embedding)
        self.channel_embedding = emb
        # The descriptors of the two ends are projected to a low-dimensional
        # feature first: the input of the pair network must not scale with
        # the embedding width (there is one input per neighbor slot).
        h_in = 2 * self.v_dim_proj + RADIAL_WIDTH + 2 * self.v_dim_embd
        proj = torch.nn.Linear(
            self.dim_descrpt, self.v_dim_proj, dtype=self.prec, device=device
        )
        if hasattr(self, "v_proj"):
            proj = keep_weights(proj, self.v_proj)
        self.v_proj = proj
        radial = FittingNet(
            1,
            RADIAL_WIDTH,
            RADIAL_NEURON,
            self.v_activation,
            resnet_dt=False,
            precision=self.precision,
            bias_out=True,
            seed=child_seed(self.seed, 9901),
            trainable=self.trainable,
        )
        if hasattr(self, "v_radial_net"):
            radial = keep_weights(radial, self.v_radial_net)
        self.v_radial_net = radial
        pair = FittingNet(
            h_in,
            1,
            self.v_neuron,
            self.v_activation,
            resnet_dt=False,
            precision=self.precision,
            bias_out=True,
            seed=child_seed(self.seed, 9902),
            trainable=self.trainable,
        )
        if hasattr(self, "v_pair_net"):
            pair = keep_weights(pair, self.v_pair_net)
        self.v_pair_net = pair

    def get_channels(self) -> list[tuple[str, int, int]]:
        """Get the ordered channel table."""
        return self.channels or []

    def rebuild_from_state_dict(self, state_dict: dict) -> bool:
        """Restore the channel table and the V head from a state dict.

        A model rebuilt from its training configuration has no channel table
        yet: the trainer reads it from the data.  The table, ``rcut`` and
        ``nv`` travel in the state dict as buffers, so the V head can be
        rebuilt before the weights are loaded and before the model is
        scripted.  Weights are not loaded here.  ``state_dict`` is the one of
        the whole model; keys are matched by their suffix, so any prefix
        works.

        Returns
        -------
        bool
            Whether the head was built.
        """
        if self.channels is not None:
            return False
        table_key = next((k for k in state_dict if k.endswith("channel_table")), None)
        meta_key = next((k for k in state_dict if k.endswith("head_meta")), None)
        if table_key is None or meta_key is None:
            return False
        # tensor methods only: a factory function would follow the ambient
        # default device and may ask for a GPU
        table = state_dict[table_key].detach().cpu().to(torch.long).reshape(-1, 3)
        meta = state_dict[meta_key].detach().cpu().to(torch.float64).reshape(-1)
        type_map = list(self.type_map or [])
        channels = []
        for x, n, l in table.tolist():
            if not 1 <= int(x) <= len(type_map):
                raise RuntimeError(
                    f"the channel table of the checkpoint names type {x}, "
                    f"outside the type map of {len(type_map)} elements"
                )
            channels.append((type_map[int(x) - 1], int(n), int(l)))
        self.set_channels(channels, rcut=float(meta[0]), nv=round(float(meta[1])))
        return True

    def _load_from_state_dict(
        self,
        state_dict: dict,
        prefix: str,
        local_metadata: dict,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Build the V head from the incoming state dict when it is missing."""
        if self.channels is None:
            self.rebuild_from_state_dict(state_dict)
        key = f"{prefix}v_std"
        if (
            key in state_dict
            and state_dict[key].numel() == 1
            and self.v_std.numel() > 1
        ):
            # a checkpoint of the time of one shared deviation: that number
            # is the deviation of every pair, so the model stays the same
            state_dict[key] = state_dict[key].reshape(1).expand(self.v_std.shape)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # ------------------------------------------------------------------
    # output definitions
    # ------------------------------------------------------------------
    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    self.var_name,
                    [1 + self.nv],
                    reducible=True,
                    r_differentiable=False,
                    c_differentiable=False,
                    # atomic mode only
                    intensive=False,
                ),
                # non-trainable helper consumed by the loss and the test:
                # per slot [pair distance, channel id of atom i, channel id
                # of the neighbor, local index of the neighbor].  Not an OUT
                # variable, so it never enters the output statistics or the
                # model output type; it is forwarded by the property model.
                OutputVariableDef(
                    "pair_geom",
                    # the slot axis is part of the variable shape so the
                    # output stays (nf, nloc, *shape) as the fitting check
                    # expects
                    [self.nv, 4],
                    reducible=False,
                    r_differentiable=False,
                    c_differentiable=False,
                    atomic=True,
                    category=OutputVariableCategory.REDU.value,
                ),
            ]
        )

    # ------------------------------------------------------------------
    # pair geometry (capability interface, TorchScript-safe)
    # ------------------------------------------------------------------
    def set_pair_geometry(
        self,
        nlist: torch.Tensor,
        extended_coord: torch.Tensor,
        mapping: Optional[torch.Tensor] = None,  # noqa: UP045 (TorchScript)
    ) -> None:
        """Store the pair geometry the model built for this forward.

        Called by ``DPAtomicModel.forward_atomic`` for fittings that declare
        ``requires_pair_geometry``; the geometry is consumed in ``forward``.
        The mapping from the extended to the local atoms is required (the
        descriptor holds the local atoms only); an absent mapping is stored
        as an empty tensor and reported by ``forward``.
        """
        self.pair_nlist = nlist
        self.pair_extended_coord = extended_coord
        if mapping is not None:
            self.pair_mapping = mapping
        else:
            self.pair_mapping = torch.empty(0, dtype=torch.long, device=nlist.device)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        gr: torch.Tensor | None = None,
        g2: torch.Tensor | None = None,
        h2: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        uparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        vacuum_descriptor: torch.Tensor | None = None,
        return_atomic_feature: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Predict the per-atom ``[U_i, V_i1 ... V_i,nv]`` vector.

        Parameters
        ----------
        descriptor
            Local descriptor, ``(nf, nloc, dim_descrpt)``.
        atype
            Local atom types, ``(nf, nloc)``.
        fparam
            Frame parameter (temperature), ``(nf, numb_fparam)``.

        Returns
        -------
        dict
            ``uparam`` of shape ``(nf, nloc, 1 + nv)`` and the ``pair_geom``
            helper ``(nf, nloc, nv, 4)``.
        """
        if return_atomic_feature:
            raise NotImplementedError(
                "MLUVFitting does not support the atomic_feature path."
            )
        if self.pair_nlist.numel() == 0 or self.pair_extended_coord.numel() == 0:
            raise RuntimeError(
                "The mluv fitting requires the pair geometry; "
                "DPAtomicModel.forward_atomic forwards it to fittings with "
                "requires_pair_geometry=True."
            )
        if self.nc == 0:
            raise RuntimeError(
                "The mluv fitting has no channel table; call set_channels "
                "(done by the trainer from the training data) first."
            )
        nlist = self.pair_nlist
        extended_coord = self.pair_extended_coord
        mapping = self.pair_mapping
        uu = self._forward_common(
            descriptor,
            atype,
            gr,
            g2,
            h2,
            fparam,
            uparam,
            aparam,
            vacuum_descriptor=vacuum_descriptor,
        )[self.var_name]
        uu = self._normalize_u(uu, atype)
        vv, geom = self._forward_v(descriptor, atype, nlist, extended_coord, mapping)
        out = torch.cat([uu, vv], dim=-1).to(env.GLOBAL_PT_FLOAT_PRECISION)
        return {
            self.var_name: out,
            "pair_geom": geom.to(env.GLOBAL_PT_FLOAT_PRECISION),
        }

    def _normalize_u(self, uu: torch.Tensor, atype: torch.Tensor) -> torch.Tensor:
        """Apply the per-channel U statistics; atoms without a channel give 0."""
        cid = self.channel_of_type[atype].unsqueeze(-1)  # (nf, nloc, 1)
        has_u = cid >= 0
        idx = cid.clamp(min=0)
        uu = uu * self.u_std[idx] + self.u_avg[idx]
        return torch.where(has_u, uu, torch.zeros_like(uu))

    def _forward_v(
        self,
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        nlist: torch.Tensor,
        extended_coord: torch.Tensor,
        mapping: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the symmetric pair network of design section 3.2.

        The network runs on the slots whose both ends carry a channel only,
        on the projected descriptors; the V of every other slot is 0.

        Returns
        -------
        tuple
            ``vv`` of shape ``(nf, nloc, nv)`` and the geometry helper
            ``(nf, nloc, nv, 4)`` with
            ``[distance, cid_i, cid_j, local index of j]``.
        """
        prec = self.prec
        nf, nloc, nv = nlist.shape
        nc = self.nc
        valid_nb = nlist >= 0
        if self.nv <= 0:
            raise RuntimeError(
                "The mluv fitting has no neighbor slot (nv == 0); the "
                "descriptor reports an empty selection."
            )
        j_ext = nlist.clamp(min=0)
        # the nall axis of the extended sources becomes the gather axis
        # (dim 2) once the slot grid (nloc, nv) is prepended
        # The descriptor holds the LOCAL atoms only, so the neighbor is
        # reached through its local index: the extended-to-local mapping is
        # required (the trainer and the eager evaluation pass it).
        if mapping.numel() == 0:
            raise RuntimeError(
                "The mluv fitting needs the extended-to-local mapping: the "
                "descriptor carries the local atoms only and a neighbor is "
                "reached through its local index."
            )
        j_loc = torch.gather(
            mapping.unsqueeze(1).expand(-1, nloc, -1), 2, j_ext
        )  # (nf, nloc, nv)
        j_loc = j_loc.clamp(min=0)
        # pair distance from the extended coordinates
        coord_loc = extended_coord[:, :nloc, :]
        nb_coord = torch.gather(
            extended_coord.unsqueeze(1).expand(-1, nloc, -1, -1),
            2,
            j_ext.unsqueeze(-1).expand(-1, -1, -1, 3),
        )
        dist = torch.norm(nb_coord.to(prec) - coord_loc.to(prec).unsqueeze(2), dim=-1)
        # channel ids of both ends; -1 where the end carries no channel
        cid_i = self.channel_of_type[atype.clamp(min=0)]  # (nf, nloc)
        # the channel of the neighbor end comes from its local atom
        atype_flat = atype.reshape(-1)
        flat_idx = torch.arange(nf, device=j_loc.device).view(-1, 1, 1) * nloc + j_loc
        atype_j = atype_flat[flat_idx]  # (nf, nloc, nv)
        cid_j = self.channel_of_type[atype_j.clamp(min=0)]  # (nf, nloc, nv)
        valid = valid_nb & (cid_i.unsqueeze(-1) >= 0) & (cid_j >= 0)
        # geometry helper for the loss and the test
        cid_j_out = torch.where(valid_nb, cid_j, torch.full_like(cid_j, -1))
        dist_out = torch.where(valid_nb, dist, torch.zeros_like(dist))
        geom = torch.stack(
            [
                dist_out,
                cid_i.to(prec).unsqueeze(-1).expand(-1, -1, nv),
                cid_j_out.to(prec),
                j_loc.to(prec),
            ],
            dim=-1,
        )
        # The number of the slots whose both ends carry a channel is
        # data-dependent.  Eager evaluation and the traced export gather
        # these slots; under the symbolic trace of torch.compile
        # (``trace_all_slots``, set by the model that runs the trace) the
        # pair network runs on every slot instead: the trace cannot guard
        # on that number, neither in the forward nor in the backward.
        if self.trace_all_slots:
            return (
                self._eval_v_all_slots(descriptor, dist, cid_i, cid_j, j_loc, valid),
                geom,
            )
        # slots whose both ends carry a channel; the others stay 0.  An empty
        # selection runs through the gathers and the index_copy unchanged
        # and leaves every slot at 0.
        sel = torch.nonzero(valid.reshape(-1)).reshape(-1)
        stride = nloc * nv
        f_idx = torch.div(sel, stride, rounding_mode="floor")
        i_idx = torch.div(sel - f_idx * stride, nv, rounding_mode="floor")
        row_i = f_idx * nloc + i_idx
        row_j = f_idx * nloc + j_loc.reshape(-1).index_select(0, sel)
        # projected descriptors of both ends (the neighbor through its local
        # atom)
        pp = self.v_proj(descriptor.to(prec)).reshape(nf * nloc, -1)
        p_i = pp.index_select(0, row_i)
        p_j = pp.index_select(0, row_j)
        # channel embedding features, symmetric under the swap of the ends
        ci = cid_i.reshape(-1).index_select(0, row_i)
        cj = cid_j.reshape(-1).index_select(0, sel)
        e_i = self.channel_embedding(ci)
        e_j = self.channel_embedding(cj)
        p_feat = torch.cat([e_i + e_j, (e_i - e_j).abs()], dim=-1)
        # small radial network on the pair distance
        g_in = (dist.reshape(-1).index_select(0, sel) / max(self.rcut, 1e-8)).unsqueeze(
            -1
        )
        g_out = self.v_radial_net(g_in)
        h_in = torch.cat([p_i, p_j, g_out, p_feat], dim=-1)
        h_in_rev = torch.cat([p_j, p_i, g_out, p_feat], dim=-1)
        v_pair = 0.5 * (self.v_pair_net(h_in) + self.v_pair_net(h_in_rev))
        # the mean and the deviation of the channel pair
        c_lo = torch.minimum(ci, cj)
        c_hi = torch.maximum(ci, cj)
        v_idx = c_lo * nc + c_hi
        v_pair = v_pair * self.v_std[v_idx].unsqueeze(-1) + self.v_avg[v_idx].unsqueeze(
            -1
        )
        vv = (
            torch.zeros((nf * nloc * nv, 1), dtype=prec, device=dist.device)
            .index_copy(0, sel, v_pair)
            .reshape(nf, nloc, nv)
        )
        return vv, geom

    def _eval_v_all_slots(
        self,
        descriptor: torch.Tensor,
        dist: torch.Tensor,
        cid_i: torch.Tensor,
        cid_j: torch.Tensor,
        j_loc: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """The pair network of :meth:`_forward_v` on every slot, masked.

        The same values as the gathered evaluation, on shapes that depend
        on the neighbor list only: for the symbolic trace of torch.compile.

        Parameters
        ----------
        descriptor
            Local descriptor, ``(nf, nloc, dim_descrpt)``.
        dist
            Pair distance of every slot, ``(nf, nloc, nv)``.
        cid_i, cid_j
            Channel id of the first end, ``(nf, nloc)``, and of the second
            end of every slot, ``(nf, nloc, nv)``; -1 where there is none.
        j_loc
            Local index of the neighbor of every slot, ``(nf, nloc, nv)``.
        valid
            The slots whose both ends carry a channel, ``(nf, nloc, nv)``.

        Returns
        -------
        torch.Tensor
            ``V`` of every slot, 0 where ``valid`` does not hold.
        """
        prec = self.prec
        nf, nloc, nv = j_loc.shape
        nc = self.nc
        # projected descriptors of both ends (the neighbor through its local
        # atom); an end without a channel reads row 0 and is masked below
        pp = self.v_proj(descriptor.to(prec)).reshape(nf, nloc, -1)
        width = pp.shape[-1]
        p_i = pp.unsqueeze(2).expand(-1, -1, nv, -1)
        p_j = torch.gather(
            pp.unsqueeze(1).expand(-1, nloc, -1, -1),
            2,
            j_loc.unsqueeze(-1).expand(-1, -1, -1, width),
        )
        # channel embedding features, symmetric under the swap of the ends
        e_i = (
            self.channel_embedding(cid_i.clamp(min=0))
            .unsqueeze(2)
            .expand(-1, -1, nv, -1)
        )
        e_j = self.channel_embedding(cid_j.clamp(min=0))
        p_feat = torch.cat([e_i + e_j, (e_i - e_j).abs()], dim=-1)
        # small radial network on the pair distance
        g_out = self.v_radial_net((dist / max(self.rcut, 1e-8)).to(prec).unsqueeze(-1))
        h_in = torch.cat([p_i, p_j, g_out, p_feat], dim=-1)
        h_in_rev = torch.cat([p_j, p_i, g_out, p_feat], dim=-1)
        v_pair = 0.5 * (self.v_pair_net(h_in) + self.v_pair_net(h_in_rev))[..., 0]
        # the mean and the deviation of the channel pair
        c_lo = torch.minimum(cid_i.unsqueeze(-1), cid_j).clamp(min=0)
        c_hi = torch.maximum(cid_i.unsqueeze(-1), cid_j).clamp(min=0)
        v_idx = c_lo * nc + c_hi
        v_pair = v_pair * self.v_std[v_idx] + self.v_avg[v_idx]
        return torch.where(valid, v_pair, torch.zeros_like(v_pair))

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        dd = {
            **MLUFitting.serialize(self),
            "type": "mluv",
            "v_neuron": self.v_neuron,
            "v_activation": self.v_activation,
            "v_dim_embd": self.v_dim_embd,
            "v_dim_proj": self.v_dim_proj,
        }
        if self.channels is not None:
            dd.update(
                {
                    "channels": [[el, n, l] for el, n, l in self.channels],
                    "nv": self.nv,
                    "rcut": self.rcut,
                    "nets_v": {
                        "proj": {
                            "weight": to_numpy_array(self.v_proj.weight),
                            "bias": to_numpy_array(self.v_proj.bias),
                        },
                        "pair": self.v_pair_net.serialize(),
                        "radial": self.v_radial_net.serialize(),
                        "channel_embedding": to_numpy_array(
                            self.channel_embedding.weight
                        ),
                    },
                    "@variables_uv": {
                        "u_avg": to_numpy_array(self.u_avg),
                        "u_std": to_numpy_array(self.u_std),
                        "v_avg": to_numpy_array(self.v_avg),
                        "v_std": to_numpy_array(self.v_std),
                    },
                }
            )
        dd["@version"] = 1
        return dd

    @classmethod
    def deserialize(cls, data: dict) -> "MLUVFitting":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 1, 1)
        nets_v = data.pop("nets_v", None)
        variables_uv = data.pop("@variables_uv", None)
        channels = data.pop("channels", None)
        nv = data.pop("nv", 0)
        rcut = data.pop("rcut", 0.0)
        obj = super().deserialize(data)
        assert isinstance(obj, MLUVFitting)
        if channels is not None:
            obj.set_channels(
                channels,
                rcut,
                nv,
                u_avg=variables_uv["u_avg"] if variables_uv else None,
                u_std=variables_uv["u_std"] if variables_uv else None,
                v_avg=variables_uv["v_avg"] if variables_uv else None,
                v_std=variables_uv["v_std"] if variables_uv else None,
            )
            obj.v_pair_net = FittingNet.deserialize(nets_v["pair"])
            obj.v_radial_net = FittingNet.deserialize(nets_v["radial"])
            with torch.no_grad():
                obj.channel_embedding.weight.copy_(
                    to_torch_tensor(nets_v["channel_embedding"])
                )
                obj.v_proj.weight.copy_(to_torch_tensor(nets_v["proj"]["weight"]))
                obj.v_proj.bias.copy_(to_torch_tensor(nets_v["proj"]["bias"]))
        return obj

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Optional["MLUFitting"] = None,
    ) -> None:
        """Change the type related params to new ones.

        The channel-per-type table is rebuilt for the new type map.
        """
        super().change_type_map(
            type_map=type_map, model_with_new_type_stat=model_with_new_type_stat
        )
        if self.channels is not None:
            cid_of_type = []
            for tt in range(self.ntypes):
                el = type_map[tt] if tt < len(type_map) else None
                cid = -1
                for kk, (ce, _nn, _ll) in enumerate(self.channels):
                    if ce == el:
                        cid = kk
                        break
                cid_of_type.append(cid)
            self._set_buffer(
                "channel_of_type",
                torch.tensor(cid_of_type, dtype=torch.long, device=device),
            )

    # make jit happy with torch 2.0.0
    exclude_types: list[int]
