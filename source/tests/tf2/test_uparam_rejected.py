# SPDX-License-Identifier: LGPL-3.0-or-later
"""The TensorFlow 2 backend must reject DFT+U ``uparam`` loudly and early.

The project decision is that ``uparam`` (DFT+U) is not available on the
TensorFlow 2 backend (mirroring the JAX and Paddle rejection tests).  The
single rejection point is the train entrypoint preprocessing; ordinary
(``uparam``-free) configs must pass through unchanged.
"""

import os
import re

import pytest

if os.environ.get("DP_TEST_TF2_ONLY") != "1":
    pytest.skip(
        "TF2 tests require DP_TEST_TF2_ONLY=1",
        allow_module_level=True,
    )

from deepmd.dpmodel.train import (
    TrainEntrypointOptions,
)
from deepmd.tf2.entrypoints.train import (
    TF2TrainEntrypoint,
)

MSG = "uparam (DFT+U) is not supported by the TensorFlow 2 backend."


def _fitting_config(overrides: dict | None = None) -> dict:
    return {
        "type_map": ["O", "H"],
        "fitting_net": {"neuron": [3, 3], **(overrides or {})},
    }


def test_single_task_config_with_uparam_rejected() -> None:
    """``default_uparam`` in a single-task model is rejected."""
    config = {
        "model": _fitting_config({"default_uparam": 1.0}),
        "training": {},
    }
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        TF2TrainEntrypoint().preprocess_config(
            config, TrainEntrypointOptions(input_file="input.json")
        )


def test_multitask_config_with_uparam_rejected() -> None:
    """Every model of a multitask config is checked."""
    config = {
        "model": {
            "model_dict": {
                "clean": _fitting_config(),
                "dirty": _fitting_config({"default_uparam": 0.5}),
            }
        },
        "training": {},
    }
    with pytest.raises(NotImplementedError, match=re.escape(MSG)):
        TF2TrainEntrypoint().preprocess_config(
            config, TrainEntrypointOptions(input_file="input.json")
        )


def test_clean_config_passes_preprocessing() -> None:
    """An ordinary config is not affected by the guard."""
    config = {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {"type": "se_e2_a", "neuron": [3, 3]},
            "fitting_net": {"neuron": [3, 3]},
        },
        "training": {},
    }
    entrypoint = TF2TrainEntrypoint()
    entrypoint.preprocess_config(
        config, TrainEntrypointOptions(input_file="input.json")
    )
    assert entrypoint.finetune_links is None
