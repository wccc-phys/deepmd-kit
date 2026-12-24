# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests of the DFT+U ``uparam`` input path of the pt fitting nets.

The uparam input is configured implicitly: ``numb_uparam`` is 1 when
``default_uparam`` is given, and ``uparam_mode`` selects between the
frame-level (tiled to every atom) and the per-atomic input.  The tests
exercise the validation, the forward of a small fitting net and — with one
tiny training — the public inference path through ``DeepPot``.
"""

import os
from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.pt.model.task.ener import (
    InvarFitting,
)
from deepmd.pt.utils import (
    env,
)

DEVICE = env.DEVICE
NTYPES = 2
DIM_DESCRPT = 8
NFRAMES = 2
NLOCAL = 4


def _fitting(**kw) -> InvarFitting:
    return InvarFitting(
        "ener",
        ntypes=NTYPES,
        dim_descrpt=DIM_DESCRPT,
        dim_out=1,
        neuron=[8, 8],
        type_map=["Ni", "O"],
        **kw,
    ).to(DEVICE)


@pytest.fixture()
def batch():
    torch.manual_seed(0)
    desc = torch.randn(NFRAMES, NLOCAL, DIM_DESCRPT, device=DEVICE)
    atype = torch.tensor([[0, 0, 1, 1], [1, 0, 1, 0]], device=DEVICE, dtype=torch.long)
    return desc, atype


def test_uparam_mode_validation() -> None:
    """Only frame and atomic exist; orbital is reserved and rejected."""
    with pytest.raises(ValueError, match="Unsupported uparam_mode 'bogus'"):
        _fitting(uparam_mode="bogus")
    with pytest.raises(
        NotImplementedError, match="Orbital uparam mode is not yet implemented"
    ):
        _fitting(uparam_mode="orbital")


def test_uparam_dimension_is_implicit() -> None:
    """``numb_uparam`` follows ``default_uparam``; a plain fitting takes no
    uparam input.
    """
    fit = _fitting(default_uparam=5.0)
    assert fit.numb_uparam == 1
    assert fit.get_dim_uparam() == 1
    assert fit.get_uparam_mode() == "frame"
    assert fit.has_default_uparam() is True
    assert fit.get_default_uparam().item() == 5.0

    plain = _fitting()
    assert plain.numb_uparam == 0
    assert plain.get_dim_uparam() == 0
    assert plain.get_uparam_mode() == "frame"
    assert plain.has_default_uparam() is False
    assert plain.get_default_uparam() is None


def test_frame_uparam_forward_shape(batch) -> None:
    """A per-frame uparam of shape (nf, 1) is consumed."""
    fit = _fitting(default_uparam=5.0)
    fit.eval()
    desc, atype = batch
    with torch.no_grad():
        out = fit(desc, atype, uparam=torch.full((NFRAMES, 1), 4.0, device=DEVICE))
    assert out["ener"].shape == (NFRAMES, NLOCAL, 1)


def test_output_depends_on_uparam(batch) -> None:
    """The prediction follows the uparam input, and omitting it falls back
    to the default value.
    """
    fit = _fitting(default_uparam=5.0)
    fit.eval()
    desc, atype = batch
    with torch.no_grad():
        at_default = fit(desc, atype)["ener"]
        at_5 = fit(desc, atype, uparam=torch.full((NFRAMES, 1), 5.0, device=DEVICE))[
            "ener"
        ]
        at_4 = fit(desc, atype, uparam=torch.full((NFRAMES, 1), 4.0, device=DEVICE))[
            "ener"
        ]
        at_9 = fit(desc, atype, uparam=torch.full((NFRAMES, 1), 9.0, device=DEVICE))[
            "ener"
        ]
    torch.testing.assert_close(at_default, at_5)
    assert float((at_4 - at_9).abs().max()) > 1e-4


def test_atomic_uparam_forward(batch) -> None:
    """An atomic-mode fitting consumes (nf, nloc) and (nf, nloc, 1) inputs
    and falls back to the default; wrong sizes are rejected with a clear
    error.
    """
    fit = _fitting(default_uparam=5.0, uparam_mode="atomic")
    assert fit.get_uparam_mode() == "atomic"
    fit.eval()
    desc, atype = batch
    with torch.no_grad():
        ref = fit(desc, atype, uparam=torch.rand(NFRAMES, NLOCAL, device=DEVICE))[
            "ener"
        ]
        tiled = fit(desc, atype, uparam=torch.rand(NFRAMES, NLOCAL, 1, device=DEVICE))[
            "ener"
        ]
        at_default = fit(desc, atype)["ener"]
    assert ref.shape == (NFRAMES, NLOCAL, 1)
    assert tiled.shape == (NFRAMES, NLOCAL, 1)
    with pytest.raises(ValueError, match="input uparam \\(atomic mode\\)"):
        fit(desc, atype, uparam=torch.rand(NFRAMES, 3, device=DEVICE))
    assert at_default.shape == ref.shape


def test_frame_uparam_wrong_size_rejected(batch) -> None:
    """A frame uparam that matches no documented shorthand raises."""
    fit = _fitting(default_uparam=5.0)
    desc, atype = batch
    with pytest.raises(RuntimeError):
        # (nf, 3) matches neither nf * dim_uparam nor the single-row shorthand
        fit(desc, atype, uparam=torch.full((NFRAMES, 3), 4.0, device=DEVICE))


@pytest.mark.xfail(
    reason="the node-flattened repeat branch of the frame mode currently "
    "raises for nloc > 1 (it repeats to (nf, nloc, dim_uparam) and then "
    "fails its own nf * numb_uparam check); revisit when fixed",
    strict=False,
)
def test_divisor_repeat_frame_uparam(batch) -> None:
    """A single-row frame uparam repeats over the frames, as the code
    comment of the node-flattened path documents.
    """
    fit = _fitting(default_uparam=5.0)
    fit.eval()
    desc, atype = batch
    with torch.no_grad():
        tiled = fit(desc, atype, uparam=torch.full((NFRAMES, 1), 4.0, device=DEVICE))[
            "ener"
        ]
        single = fit(desc, atype, uparam=torch.full((1, 1), 4.0, device=DEVICE))["ener"]
    torch.testing.assert_close(tiled, single)


def test_zero_uparam_model_ignores_uparam(batch) -> None:
    """A fitting without uparam input ignores a passed uparam entirely."""
    fit = _fitting()
    fit.eval()
    desc, atype = batch
    with torch.no_grad():
        without = fit(desc, atype)["ener"]
        with_uparam = fit(desc, atype, uparam=torch.ones(NFRAMES, 1, device=DEVICE))[
            "ener"
        ]
    torch.testing.assert_close(without, with_uparam)


def test_serialize_roundtrip_keeps_uparam_options() -> None:
    """uparam_mode and default_uparam survive the serialization."""
    fit = _fitting(default_uparam=5.0)
    data = fit.serialize()
    assert data["uparam_mode"] == "frame"
    assert data["default_uparam"] == 5.0
    restored = InvarFitting.deserialize(data)
    assert restored.get_uparam_mode() == "frame"
    assert restored.has_default_uparam() is True
    assert restored.get_default_uparam().item() == 5.0
    assert restored.numb_uparam == 1

    atomic = _fitting(default_uparam=5.0, uparam_mode="atomic")
    restored_atomic = InvarFitting.deserialize(atomic.serialize())
    assert restored_atomic.get_uparam_mode() == "atomic"


@pytest.fixture(scope="module")
def atomic_eval_workdir(tmp_path_factory: pytest.TempPathFactory) -> "os.PathLike":
    """Train a tiny atomic-mode uparam model for the inference test."""
    from deepmd.pt.entrypoints.main import (
        get_trainer,
    )
    from deepmd.utils.argcheck import (
        normalize,
    )
    from deepmd.utils.compat import (
        update_deepmd_input,
    )

    workdir = tmp_path_factory.mktemp("uparam_eval")
    sys_dir = workdir / "data"
    sys_dir.mkdir()
    (sys_dir / "type_map.raw").write_text("Ni O\n")
    (sys_dir / "type.raw").write_text("0 0 1 1\n")
    set_dir = sys_dir / "set.000"
    set_dir.mkdir()
    rng = np.random.RandomState(0)
    np.save(set_dir / "coord.npy", rng.randn(4, 4, 3).reshape(4, -1) * 0.5)
    np.save(
        set_dir / "box.npy",
        np.tile(np.eye(3) * 6.0, (4, 1, 1)).reshape(4, 9),
    )
    np.save(set_dir / "energy.npy", rng.randn(4, 1))
    np.save(set_dir / "force.npy", rng.randn(4, 4, 3).reshape(4, -1))
    np.save(set_dir / "virial.npy", rng.randn(4, 9))
    np.save(set_dir / "uparam.npy", np.full((4, 4), 4.0))
    config = {
        "model": {
            "type_map": ["Ni", "O"],
            "descriptor": {
                "type": "se_e2_a",
                "rcut": 4.0,
                "rcut_smth": 0.8,
                "neuron": [4, 4],
                "axis_neuron": 2,
                "sel": [6, 6],
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [8, 8],
                "seed": 1,
                "default_uparam": 4.0,
                "uparam_mode": "atomic",
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 5000,
            "start_lr": 1e-2,
            "stop_lr": 1e-4,
        },
        "loss": {"type": "ener"},
        "optimizer": {"type": "Adam"},
        "training": {
            "training_data": {"systems": [str(sys_dir)], "batch_size": 2},
            "numb_steps": 20,
            "disp_freq": 10,
            "save_freq": 20,
            "seed": 10,
        },
    }
    old_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        config = update_deepmd_input(deepcopy(config), warning=True)
        config = normalize(config, multi_task=False)
        trainer = get_trainer(deepcopy(config))
        trainer.run()
    finally:
        os.chdir(old_cwd)
    assert (workdir / "model.ckpt.pt").exists()
    return workdir


def test_atomic_uparam_end_to_end_eval(atomic_eval_workdir) -> None:
    """The public inference path accepts the documented atomic uparam
    shorthands and falls back to the model default.
    """
    from deepmd.infer.deep_eval import (
        DeepEval,
    )

    dp = DeepEval(str(os.path.join(atomic_eval_workdir, "model.ckpt.pt")))
    assert dp.get_dim_uparam() == 1
    assert dp.get_uparam_mode() == "atomic"
    assert dp.has_default_uparam() is True

    rng = np.random.RandomState(1)
    coord = rng.randn(NFRAMES, NLOCAL, 3) * 0.5
    box = np.tile(np.eye(3) * 6.0, (NFRAMES, 1, 1))
    atype = np.array([0, 0, 1, 1], dtype=np.int32)
    flat, force, _ = dp.eval(coord, box, atype, uparam=np.full((NFRAMES, NLOCAL), 4.0))
    expanded, force_exp, _ = dp.eval(
        coord, box, atype, uparam=np.full((NFRAMES, NLOCAL, 1), 4.0)
    )
    shared, _force_sh, _ = dp.eval(coord, box, atype, uparam=np.array([4.0]))
    at_default, _force_def, _ = dp.eval(coord, box, atype)
    np.testing.assert_allclose(flat, expanded, rtol=1e-10)
    np.testing.assert_allclose(flat, shared, rtol=1e-10)
    np.testing.assert_allclose(flat, at_default, rtol=1e-10)
    np.testing.assert_allclose(force, force_exp, rtol=1e-10)
    # a frame-level input matches no atomic shorthand
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        dp.eval(coord, box, atype, uparam=np.full((NFRAMES, 1), 4.0))
