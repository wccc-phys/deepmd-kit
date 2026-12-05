# SPDX-License-Identifier: LGPL-3.0-or-later
"""The JAX backend must reject DFT+U ``uparam`` loudly and early.

The project decision is that ``uparam`` (DFT+U) is not available on the JAX
backend.  These tests pin the three rejection points:

- model construction (``deepmd.jax.model.model.get_model``),
- the train entrypoint validation (``JAXTrainEntrypoint.validate_options``),
- inference (``DeepEval.eval``, reached directly and through ``DeepPot``).

Ordinary (``uparam``-free) models must remain unaffected.
"""

import re
from pathlib import (
    Path,
)

import numpy as np
import pytest

pytest.importorskip("jax", reason="JAX is not installed")

from deepmd.dpmodel.train import (
    TrainEntrypointOptions,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.jax.entrypoints.train import (
    JAXTrainEntrypoint,
)
from deepmd.jax.model.model import (
    get_model,
)
from deepmd.jax.utils.serialization import (
    deserialize_to_file,
)

MSG = "uparam (DFT+U) is not supported by the JAX backend."


def _base_config() -> dict:
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [3, 3],
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [3, 3],
            "axis_neuron": 2,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [3, 3], "precision": "float64", "seed": 1},
    }


def _uparam_config(fitting_overrides: dict) -> dict:
    data = _base_config()
    data["fitting_net"].update(fitting_overrides)
    return data


@pytest.mark.parametrize(
    "overrides",
    [
        {"default_uparam": 1.0},
        {"numb_uparam": 2},
        {"type": "mlu"},
        {"type": "mluv"},
    ],
    ids=["default_uparam", "numb_uparam", "mlu", "mluv"],
)
def test_get_model_rejects_uparam_fitting(overrides: dict) -> None:
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        get_model(_uparam_config(overrides))


def test_get_model_rejects_uparam_in_multitask_config() -> None:
    data = _base_config()
    data["model_dict"] = {
        "clean": _base_config(),
        "dirty": _uparam_config({"default_uparam": 0.5}),
    }
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        get_model(data)


def test_train_entrypoint_rejects_uparam() -> None:
    config = {
        "model": _uparam_config({"default_uparam": 1.0}),
        "training": {"training_data": {"systems": []}},
    }
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        JAXTrainEntrypoint().validate_options(
            config,
            TrainEntrypointOptions(input_file="input.json"),
        )


@pytest.fixture(scope="module")
def frozen_potential(tmp_path_factory: pytest.TempPathFactory) -> DeepPot:
    """Export a tiny ordinary (uparam-free) model to a .hlo artifact."""
    data = _base_config()
    model = get_model(data)
    output = tmp_path_factory.mktemp("uparam_rejected") / "model.hlo"
    deserialize_to_file(
        str(output),
        {
            "model": model.serialize(),
            "model_def_script": data,
            "min_nbor_dist": 0.7,
        },
    )
    return DeepPot(str(output), auto_batch_size=False)


def test_ordinary_model_still_evaluates(frozen_potential: DeepPot) -> None:
    coord = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
    atype = np.array([0, 1], dtype=np.int32)
    results = frozen_potential.eval(coord, None, atype)
    energy = np.asarray(results[0]).ravel()
    assert energy.shape == (1,)
    assert energy[0] != 0.0
    assert np.asarray(results[1]).shape[1:] == (2, 3)


def test_deepeval_rejects_uparam(frozen_potential: DeepPot) -> None:
    coord = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
    atype = np.array([0, 1], dtype=np.int32)
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        frozen_potential.deep_eval.eval(
            coord,
            None,
            atype,
            uparam=np.full((1, 3), 0.5),
        )


def test_deeppot_rejects_uparam(frozen_potential: DeepPot) -> None:
    coord = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
    atype = np.array([0, 1], dtype=np.int32)
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        frozen_potential.eval(coord, None, atype, uparam=np.zeros((1, 0)))


def test_hlo_artifact_with_uparam_metadata_rejected(tmp_path: Path) -> None:
    """An artifact whose metadata carries a non-zero dim_uparam cannot load."""
    data = _base_config()
    model = get_model(data)
    output = tmp_path / "mlu.hlo"
    deserialize_to_file(
        str(output),
        {
            "model": model.serialize(),
            "model_def_script": data,
            "min_nbor_dist": 0.7,
        },
    )
    # Inject the metadata an MLU export would have carried.
    from deepmd.dpmodel.utils.serialization import (
        load_dp_model,
        save_dp_model,
    )

    model_data = load_dp_model(str(output))
    model_data["constants"]["dim_uparam"] = 2
    save_dp_model(filename=str(output), model_dict=model_data)
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        DeepPot(str(output), auto_batch_size=False)
