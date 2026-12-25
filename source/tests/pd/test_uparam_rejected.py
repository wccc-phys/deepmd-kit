# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Paddle backend must reject DFT+U ``uparam`` loudly and early.

The project decision is that ``uparam`` (DFT+U) is not available on the
Paddle backend.  These tests pin the three rejection points:

- model construction (``deepmd.pd.model.model.get_model``),
- model construction through the train path
  (``deepmd.pd.train.training.get_single_model``),
- inference (``DeepEval.eval``).

Ordinary (``uparam``-free) model configs must remain accepted.
"""

import re

import numpy as np
import pytest

pytest.importorskip("paddle", reason="Paddle is not installed")

from deepmd.pd.infer.deep_eval import (
    DeepEval,
)
from deepmd.pd.model.model import (
    get_model,
    reject_uparam,
)
from deepmd.pd.train.training import (
    get_single_model,
)

MSG = "uparam (DFT+U) is not supported by the Paddle backend."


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


def test_reject_uparam_multitask() -> None:
    data = _base_config()
    data["model_dict"] = {
        "clean": _base_config(),
        "dirty": _uparam_config({"default_uparam": 0.5}),
    }
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        reject_uparam(data)


def test_get_single_model_rejects_uparam() -> None:
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        get_single_model(_uparam_config({"default_uparam": 1.0}))


def test_get_model_accepts_ordinary_config() -> None:
    model = get_model(_base_config())
    assert model.get_dim_uparam() == 0


def test_deepeval_rejects_uparam() -> None:
    # The guard fires before any model access, so a bare instance suffices.
    deep_eval = DeepEval.__new__(DeepEval, "unused.pb")
    deep_eval.auto_batch_size = None
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        deep_eval.eval(
            np.zeros((2, 3)),
            None,
            np.array([0, 1], dtype=np.int32),
            uparam=np.full((1, 3), 0.5),
        )
