# SPDX-License-Identifier: LGPL-3.0-or-later
"""Direct-backend tests for dpmodel DeepEval DFT+U ``uparam`` inputs.

The uparam shorthand follows the fparam/aparam pattern: a frame-level input
in ``frame`` mode, a node-level input in ``atomic`` mode.  The tests
evaluate serialized dpmodel models through the public ``DeepPot``/``DeepEval``
interface and pin the accepted shapes, the default fallback and the
per-frame batching of the input.
"""

from copy import (
    deepcopy,
)

import numpy as np
import pytest

from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.utils.serialization import (
    save_dp_model,
)
from deepmd.infer import (
    DeepEval,
)

MODEL_CONFIG = {
    "type_map": ["Ni", "O"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [6, 6],
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [3, 6],
        "resnet_dt": False,
        "axis_neuron": 2,
        "precision": "float64",
        "seed": 1,
    },
    "fitting_net": {
        "type": "ener",
        "neuron": [5, 5],
        "precision": "float64",
        "seed": 1,
        "default_uparam": 4.0,
    },
}
ATOM_TYPES = np.array([0, 1, 1, 0], dtype=np.int32)
COORD = np.array(
    [
        12.83,
        2.56,
        2.18,
        12.09,
        2.87,
        2.74,
        0.25,
        3.32,
        1.68,
        3.36,
        3.00,
        1.81,
    ],
    dtype=np.float64,
).reshape(len(ATOM_TYPES), 3)
BOX = np.diag([13.0, 13.0, 13.0])
NFRAMES = 2
COORDS = np.stack((COORD, COORD + 0.125))
BOXES = np.tile(BOX, (NFRAMES, 1, 1))
BOXES[1, 0, 0] += 0.25


def _save(config: dict, path) -> str:
    save_dp_model(
        str(path),
        {
            "model": get_model(deepcopy(config)).serialize(),
            "model_def_script": config,
            "backend": "dpmodel",
        },
    )
    return str(path)


@pytest.fixture(scope="module")
def frame_model_file(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A DP+U model that takes a frame-level uparam."""
    return _save(MODEL_CONFIG, tmp_path_factory.mktemp("dpmodel_uparam") / "frame.dp")


@pytest.fixture(scope="module")
def atomic_model_file(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A DP+U model whose uparam_mode is atomic."""
    config = deepcopy(MODEL_CONFIG)
    config["fitting_net"]["uparam_mode"] = "atomic"
    return _save(config, tmp_path_factory.mktemp("dpmodel_uparam_atomic") / "atomic.dp")


def test_frame_mode_uparam_matches_default(frame_model_file: str) -> None:
    """An explicit uparam equal to the default reproduces the fallback eval,
    and the (dim_uparam,) shorthand expands to every frame.
    """
    dp = DeepEval(frame_model_file, auto_batch_size=False)
    assert dp.get_dim_uparam() == 1
    assert dp.get_uparam_mode() == "frame"
    assert dp.has_default_uparam() is True
    full, _, _ = dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.full((1, 1), 4.0))
    shorthand, _, _ = dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.array([4.0]))
    at_default, _, _ = dp.eval(COORD, BOX, ATOM_TYPES)
    np.testing.assert_allclose(full, shorthand, rtol=1e-10)
    np.testing.assert_allclose(full, at_default, rtol=1e-10)


def test_output_depends_on_uparam(frame_model_file: str) -> None:
    """A different U shifts the prediction."""
    dp = DeepEval(frame_model_file, auto_batch_size=False)
    at_4, _, _ = dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.full((1, 1), 4.0))
    at_7, _, _ = dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.full((1, 1), 7.0))
    assert abs(float(at_7[0]) - float(at_4[0])) > 1e-6


def test_frame_mode_wrong_size_rejected(frame_model_file: str) -> None:
    """A size matching no documented frame shorthand fails with the accepted
    options.
    """
    dp = DeepEval(frame_model_file, auto_batch_size=False)
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.full((1, len(ATOM_TYPES)), 4.0))


def test_atomic_mode_shorthands_agree(atomic_model_file: str) -> None:
    """The (nf, natoms, dim), (natoms, dim) and (dim,) forms all equal the
    default eval.
    """
    dp = DeepEval(atomic_model_file, auto_batch_size=False)
    assert dp.get_uparam_mode() == "atomic"
    assert dp.has_default_uparam() is True
    flat, _, _ = dp.eval(
        COORD, BOX, ATOM_TYPES, uparam=np.full((1, len(ATOM_TYPES)), 4.0)
    )
    expanded, _, _ = dp.eval(
        COORD, BOX, ATOM_TYPES, uparam=np.full((1, len(ATOM_TYPES), 1), 4.0)
    )
    shared, _, _ = dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.array([4.0]))
    at_default, _, _ = dp.eval(COORD, BOX, ATOM_TYPES)
    np.testing.assert_allclose(flat, expanded, rtol=1e-10)
    np.testing.assert_allclose(flat, shared, rtol=1e-10)
    np.testing.assert_allclose(flat, at_default, rtol=1e-10)


def test_atomic_mode_wrong_size_rejected(atomic_model_file: str) -> None:
    """A size matching no atomic shorthand fails with the accepted options.

    A single row of dim_uparam entries is the shared form and is accepted;
    the rejected input below is frame-shaped but of the wrong size.
    """
    dp = DeepEval(atomic_model_file, auto_batch_size=False)
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        dp.eval(COORD, BOX, ATOM_TYPES, uparam=np.full((2, 1), 4.0))


def test_batching_slices_per_frame_uparam(frame_model_file: str) -> None:
    """With automatic batching on, every frame keeps its own uparam: the
    batched eval equals the per-frame evals.
    """
    dp_batched = DeepEval(frame_model_file, auto_batch_size=1)
    dp_single = DeepEval(frame_model_file, auto_batch_size=False)
    uparam = np.array([[4.0], [7.0]])
    batched, _, _ = dp_batched.eval(COORDS, BOXES, ATOM_TYPES, uparam=uparam)
    single_4, _, _ = dp_single.eval(COORDS[0], BOXES[0], ATOM_TYPES, uparam=uparam[0])
    single_7, _, _ = dp_single.eval(COORDS[1], BOXES[1], ATOM_TYPES, uparam=uparam[1])
    # the batched and single-frame evals agree per frame; a batched global
    # energy arrives raveled, a single-frame one keeps the (1, 1) shape
    np.testing.assert_allclose(np.ravel(batched[0]), np.ravel(single_4), rtol=1e-10)
    np.testing.assert_allclose(np.ravel(batched[1]), np.ravel(single_7), rtol=1e-10)
    assert abs(float(single_7[0]) - float(single_4[0])) > 1e-6
