# SPDX-License-Identifier: LGPL-3.0-or-later
"""The MLUV model (Hubbard U and V) on the pt_expt backend: training on the
term-list layout, the checkpoint it leaves, and the TorchScript module the
LAMMPS pair styles take.
"""

from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.pt.utils.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
    load_checkpoint_model,
)
from deepmd.pt_expt.utils.torchscript import (
    freeze_torchscript_property,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

from ..compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)

TYPE_MAP = ["Ni", "O"]
NATOMS = 4
NFRAMES = 6
# channel codes in the 1-based index of the type map: Ni-3d (n=3, l=2), O-2p
NI_3D = 133
O_2P = 222


def _write_system(root, layout: str = "terms") -> None:
    """A toy system in one of the three label layouts.

    ``terms``: a term list with the U of one atom, a Ni-Ni V term and a
    Ni-O one in every frame.  ``frame``: one U per frame.  ``atoms``: one
    U per atom.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "type_map.raw").write_text("\n".join(TYPE_MAP) + "\n")
    (root / "type.raw").write_text("0 0 1 1\n")
    set_dir = root / "set.000"
    set_dir.mkdir()
    rng = np.random.RandomState(0)
    coord = rng.randn(NFRAMES, NATOMS, 3) * 0.8
    np.save(set_dir / "coord.npy", coord.reshape(NFRAMES, -1).astype(np.float64))
    np.save(
        set_dir / "box.npy",
        np.tile(np.eye(3) * 6.0, (NFRAMES, 1, 1)).reshape(NFRAMES, 9),
    )
    np.save(set_dir / "fparam.npy", np.full((NFRAMES, 1), 300.0))
    rows = np.zeros((NFRAMES, 4, 6))
    rows[:, 0] = [NI_3D, 0, 0, 0, 0, 5.0]
    rows[:, 1] = [NI_3D, NI_3D, 0, 0, 2.9, -0.3]
    # every Ni-O pair carries a V (no distance): the pairs of the random
    # frames are listed
    rows[:, 2] = [NI_3D, O_2P, 0, 0, 0.0, 0.25]
    if layout == "terms":
        np.save(set_dir / "uparam.npy", rows.astype(np.float64))
    elif layout == "frame":
        np.save(set_dir / "uparam.npy", rng.randn(NFRAMES, 1) * 0.5 + 3.0)
    elif layout == "atoms":
        np.save(set_dir / "uparam.npy", rng.randn(NFRAMES, NATOMS) * 0.5 + 3.0)
    else:
        raise ValueError(layout)


def _config(system: str, steps: int = 40) -> dict:
    """The dpa4c-mini preset with a few channels, the mluv fitting."""
    return {
        "model": {
            "type_map": TYPE_MAP,
            "preset": "dpa4c-mini-v20260911",
            "descriptor": {
                "rcut": 4.0,
                "sel": [12],
                "channels": 8,
                "lmax": 2,
                "seed": 1,
            },
            "fitting_net": {
                "type": "mluv",
                "neuron": [16, 16],
                "v_neuron": [16, 16],
                "v_dim_embd": 4,
                "numb_fparam": 1,
                "seed": 1,
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 5000,
            "start_lr": 5e-3,
            "stop_lr": 1e-6,
        },
        "loss": {"type": "mluv"},
        "optimizer": {"type": "Adam", "adam_beta1": 0.9, "adam_beta2": 0.999},
        "training": {
            "training_data": {"systems": [system], "batch_size": 2},
            "numb_steps": steps,
            "disp_freq": 10,
            "save_freq": 20,
            "seed": 10,
        },
    }


def _frame(system, index: int):
    set_dir = system / "set.000"
    coord = np.load(set_dir / "coord.npy")[index].reshape(1, -1)
    box = np.load(set_dir / "box.npy")[index].reshape(1, 9)
    atype = np.loadtxt(system / "type.raw").astype(np.int64).reshape(1, -1)
    fparam = np.load(set_dir / "fparam.npy")[index].reshape(1, 1)

    def to_t(array) -> torch.Tensor:
        return torch.tensor(array, device="cpu")

    return to_t(coord), to_t(atype), to_t(box), to_t(fparam)


def test_mluv_trains_and_exports(tmp_path, monkeypatch):
    """The trainer takes the term lists as labels, and the module it leaves
    answers what the model of the checkpoint answers.
    """
    system = tmp_path / "data"
    _write_system(system)
    monkeypatch.chdir(tmp_path)
    config = normalize(update_deepmd_input(_config(str(system)), warning=True))
    trainer = get_trainer(config)
    # the fitting took the channel table and the number of terms from the data
    fitting = trainer.model.atomic_model.fitting_net
    assert fitting.nmax == 4
    assert fitting.get_channels() == [("Ni", 3, 2), ("O", 2, 1)]
    nv = sum(trainer.model.atomic_model.get_sel())
    assert fitting.nv == nv
    assert float(fitting.u_std[0]) > 0

    losses = []
    evaluate = trainer.loss.forward

    def spy(cur_lr, natoms, model_pred, label):
        # the trainer of this backend hands the prediction the model made
        assert model_pred["atom_uparam"].shape[-1] == 1 + nv
        geom = model_pred["pair_geom"]
        assert geom.shape == (model_pred["atom_uparam"].shape[0], NATOMS, nv, 4)
        loss, more_loss = evaluate(cur_lr, natoms, model_pred, label)
        losses.append(float(loss.detach()))
        return loss, more_loss

    trainer.loss.forward = spy
    trainer.run()
    assert losses, "no loss recorded"
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0], (
        f"loss did not decrease: {losses[:3]} ... {losses[-3:]}"
    )
    ckpt = tmp_path / "model.ckpt.pt"
    assert ckpt.exists()

    # the checkpoint builds the model with its V head and its statistics
    state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
    model, model_params = load_checkpoint_model(state_dict["model"])
    model.eval()
    assert model.atomic_model.fitting_net.nv == nv

    # the module the LAMMPS pair styles take
    out = tmp_path / "mluv.pth"
    freeze_torchscript_property(model, model_params, str(out))
    frozen = torch.jit.load(str(out), map_location="cpu")
    sel = [int(nn) for nn in model.atomic_model.get_sel()]
    assert frozen.get_sel() == sel
    assert frozen.mixed_types()
    assert frozen.get_var_name() == "uparam"
    assert frozen.get_dim_uparam() == 1 + nv
    assert frozen.get_dim_fparam() == 1
    assert frozen.get_uparam_mode() == "atomic"
    # the Python evaluator calls `forward`; this file is for the C++ interface
    # a raise inside a scripted method reaches Python as torch.jit.Error
    with pytest.raises(torch.jit.Error, match="takes the checkpoint"):
        frozen(torch.zeros(1, 3, device="cpu"), torch.zeros(1, 1, dtype=torch.long))

    # per-atom U and V: the traced module on a DeePMD-built list, the model
    with torch.device("cpu"):
        for index in range(NFRAMES):
            coord, atype, box, fparam = _frame(system, index)
            extended_coord, extended_atype, mapping, nlist = (
                extend_input_and_build_neighbor_list(
                    coord,
                    atype,
                    model.atomic_model.get_rcut(),
                    sel,
                    mixed_types=model.atomic_model.mixed_types(),
                    box=box,
                )
            )
            with torch.no_grad():
                eager = model(coord, atype, box, fparam=fparam)["atom_uparam"]
                traced = frozen.forward_lower(
                    extended_coord,
                    extended_atype,
                    nlist,
                    mapping,
                    fparam,
                    None,
                    None,
                    False,
                    None,
                )["atom_uparam"]
            assert traced.shape == (1, NATOMS, 1 + nv)
            torch.testing.assert_close(traced, eager, rtol=1e-6, atol=1e-8)


@REQUIRES_SUPPORTED_COMPILE
def test_mluv_trains_with_torch_compile(tmp_path, monkeypatch):
    """``training.enable_compile`` trains the mluv model: the symbolic
    trace of the trainer runs the V head on every slot, and the loss still
    receives the pair geometry from the compiled lower.
    """
    system = tmp_path / "data"
    _write_system(system)
    monkeypatch.chdir(tmp_path)
    config = _config(str(system), steps=6)
    config["training"]["enable_compile"] = True
    config["training"]["disp_freq"] = 3
    config["training"]["save_freq"] = 6
    config = normalize(update_deepmd_input(config, warning=True))
    trainer = get_trainer(config)
    assert trainer.enable_compile
    nv = sum(trainer.model.atomic_model.get_sel())
    seen = []
    evaluate = trainer.loss.forward

    def spy(cur_lr, natoms, model_pred, label):
        assert model_pred["atom_uparam"].shape[-1] == 1 + nv
        assert model_pred["pair_geom"].shape == (
            model_pred["atom_uparam"].shape[0],
            NATOMS,
            nv,
            4,
        )
        seen.append(float(model_pred["atom_uparam"].abs().sum()))
        return evaluate(cur_lr, natoms, model_pred, label)

    trainer.loss.forward = spy
    trainer.run()
    assert len(seen) >= 6, "no training step went through the loss"
    assert np.isfinite(seen).all()
    assert (tmp_path / "model.ckpt.pt").exists()


def test_mluv_registered():
    """The fitting key ``mluv`` resolves to the model registered for it."""
    from deepmd.pt_expt.model import (
        get_model,
    )

    config = normalize(update_deepmd_input(_config("/nowhere"), warning=False))
    model = get_model(deepcopy(config["model"]))
    assert model.get_var_name() == "uparam"
    assert model.atomic_model.get_sel() == [12]
    assert model.atomic_model.mixed_types()


def test_traced_module_follows_the_device(tmp_path):
    """A module traced on the CPU (the example of the export lives there)
    runs on a GPU: its tensor factories take the device of the inputs.
    """
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from deepmd.pt_expt.model import (
        get_model,
    )

    system = tmp_path / "data"
    _write_system(system)
    config = normalize(update_deepmd_input(_config("/nowhere"), warning=False))
    model = get_model(deepcopy(config["model"])).eval()
    # the channels a training sets from its data
    model.atomic_model.fitting_net.set_channels([("Ni", 3, 2), ("O", 2, 1)], 4.0, 12)
    model.atomic_model.init_out_stat()
    out = tmp_path / "mluv.pth"
    freeze_torchscript_property(model, config["model"], str(out))
    frozen = torch.jit.load(str(out), map_location="cpu")

    gpu = torch.device("cuda", 0)
    coord, atype, box, fparam = (tensor.to(gpu) for tensor in _frame(system, 0))
    with torch.device(gpu):
        extended_coord, extended_atype, mapping, nlist = (
            extend_input_and_build_neighbor_list(
                coord,
                atype,
                model.atomic_model.get_rcut(),
                [12],
                mixed_types=model.atomic_model.mixed_types(),
                box=box,
            )
        )
        with torch.no_grad():
            eager = model.to(gpu)(coord, atype, box, fparam=fparam)["atom_uparam"]
            traced = frozen.to(gpu).forward_lower(
                extended_coord,
                extended_atype,
                nlist,
                mapping,
                fparam,
                None,
                None,
                False,
                None,
            )["atom_uparam"]
    assert traced.shape == (1, NATOMS, 13)
    torch.testing.assert_close(traced, eager, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("intensive", [False, True])
def test_mlu_legacy_layouts(tmp_path, monkeypatch, intensive):
    """The mlu fitting in its two label layouts (one U per atom in the atomic
    mode, one per frame otherwise) trains on the pt_expt backend; the
    evaluation goes through the property tester.
    """
    from deepmd.infer.deep_eval import (
        DeepEval,
    )
    from deepmd.infer.model_test import (
        PropertyTester,
    )
    from deepmd.utils.data import (
        DeepmdData,
    )

    system = tmp_path / "data"
    _write_system(system, "atoms" if not intensive else "frame")
    config = _config(str(system))
    config["model"]["fitting_net"] = {
        "type": "mlu",
        "neuron": [16, 16],
        "numb_fparam": 1,
        "intensive": intensive,
        "seed": 1,
    }
    config["loss"] = {
        "type": "mlu",
        "loss_func": "smooth_mae",
        "metric": ["mae", "rmse"],
    }
    monkeypatch.chdir(tmp_path)
    trainer = get_trainer(normalize(update_deepmd_input(config, warning=True)))
    # the loss asks for the label in the layout of the fitting
    assert [(item.key, item.atomic) for item in trainer.loss.label_requirement] == [
        ("uparam" if intensive else "atom_uparam", not intensive)
    ]
    losses = []
    evaluate = trainer.loss.call
    # the atomic loss is taken in the output statistics of the atoms' types
    from deepmd.pt_expt.train.mlu_loss import (
        MLULossExpt,
    )

    statistics = []
    take_statistics = MLULossExpt._statistics

    def spy_statistics(self, pred, has_u, model_dict):
        out_std, out_bias = take_statistics(self, pred, has_u, model_dict)
        statistics.append(
            (tuple(out_std.shape), float(out_std.min()), float(out_std.max()))
        )
        return out_std, out_bias

    monkeypatch.setattr(MLULossExpt, "_statistics", spy_statistics)

    def spy(cur_lr, natoms, model_pred, label):
        loss, more_loss = evaluate(cur_lr, natoms, model_pred, label)
        losses.append(float(loss.detach()))
        return loss, more_loss

    trainer.loss.call = spy
    trainer.run()
    assert losses, "no loss recorded"
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0], (
        f"loss did not decrease: {losses[:3]} ... {losses[-3:]}"
    )
    assert statistics
    if intensive:
        # frame mode: no bias and the unit deviation, as before
        assert all(shape == (1,) and lo == hi == 1.0 for shape, lo, hi in statistics)
    else:
        # one deviation per atom that carries a U: that of the atom's type
        # (Ni and O differ in this toy)
        assert all(len(shape) == 1 and shape[0] > 1 for shape, lo, hi in statistics)
        assert any(lo < hi for shape, lo, hi in statistics)

    dp = DeepEval(str(tmp_path / "model.ckpt.pt"))
    assert type(dp.deep_eval).__module__ == "deepmd.pt_expt.infer.deep_eval"
    data = DeepmdData(str(system), set_prefix="set", type_map=dp.get_type_map())
    detail = tmp_path / "detail"
    errors = PropertyTester(dp, atomic=not intensive).run(
        data, str(system), float("inf"), str(detail)
    )
    # the tester reports the error per frame; in the atomic mode its
    # detail files carry the prediction of every atom
    assert errors["mae_property"][1] == NFRAMES
    if not intensive:
        files = sorted(detail.parent.glob("detail.aproperty.out.*"))
        assert len(files) == NFRAMES
        for path in files:
            rows = np.loadtxt(path, skiprows=1, ndmin=2)
            assert rows.shape == (NATOMS, 2)
            assert np.isfinite(rows).all()


def test_fitting_setup_leaves_other_models_untouched():
    """The start-up of the trainer sets an mluv fitting up from the data.  A
    model without such a fitting is left untouched: a bridged linear
    composition has no ``fitting_net`` on its atomic model, and asking it
    for one stopped every bridged training on this backend.
    """
    from types import (
        SimpleNamespace,
    )

    from deepmd.pt_expt.train.training import (
        setup_fitting_from_data,
    )

    for atomic_model in (
        SimpleNamespace(),
        SimpleNamespace(fitting_net=SimpleNamespace(requires_pair_geometry=False)),
        SimpleNamespace(fitting_net=object()),
    ):
        model = SimpleNamespace(atomic_model=atomic_model)
        # nothing is asked of the model: no AttributeError
        setup_fitting_from_data(
            model, {"training_data": {"systems": []}}, {"type_map": ["Fe"]}
        )


def test_mlu_loss_atomic_takes_types_and_leaves_out_zero_labels():
    """In the atomic mode the loss of this backend is taken in the output
    statistics of each atom's type, and an atom that carries no U (the label
    0) is left out; the frame mode takes neither.
    """
    from types import (
        SimpleNamespace,
    )

    from deepmd.pt_expt.train.mlu_loss import (
        MLULossExpt,
    )

    atype = torch.tensor([[0, 1, 2, 1], [2, 0, 1, 0]])
    # the label comes in as (nf, natoms)
    label = torch.tensor([[3.0, 0.0, 5.0, 4.0], [0.0, 3.5, 4.5, 3.2]])
    pred = torch.tensor([[[3.2], [9.0], [5.4], [3.6]], [[7.0], [3.1], [4.9], [3.4]]])
    model = SimpleNamespace(
        atomic_model=SimpleNamespace(
            out_std=torch.tensor([[[0.5], [2.0], [1.0]]]),
            out_bias=torch.tensor([[[3.0], [4.0], [5.0]]]),
        )
    )
    loss_fn = MLULossExpt(intensive=False, model=model, loss_func="mae", metric=["mae"])
    assert loss_fn.takes_atom_types
    loss, more_loss = loss_fn.call(
        0.0, 4, {"atom_uparam": pred, "atom_types": atype}, {"atom_uparam": label}
    )
    # |label - pred| / std of the atom's type, summed over the atoms with a U
    expected = sum([0.2 / 0.5, 0.4 / 1.0, 0.4 / 2.0, 0.4 / 0.5, 0.4 / 2.0, 0.2 / 0.5])
    torch.testing.assert_close(loss, torch.tensor(expected))
    # the metric stays in eV
    torch.testing.assert_close(more_loss["mae"], torch.tensor(2.0 / 6))

    # the frame mode: in eV, and it does not ask for the types
    frame = MLULossExpt(intensive=True, model=model, loss_func="mae", metric=["mae"])
    assert not frame.takes_atom_types
    loss, more_loss = frame.call(
        0.0,
        4,
        {"uparam": torch.tensor([[3.0], [5.0]])},
        {"uparam": torch.tensor([[3.2], [4.6]])},
    )
    torch.testing.assert_close(loss, torch.tensor(0.6))
