# SPDX-License-Identifier: Apache-2.0
"""The planner of a causal model configuration, re-exported for the Python door (lane LM3, 2026-12-07).

The body moved into core, whole (`git mv`): transformer/hf_config_plan.mojo, which the C library's
`models.plan_for` also runs (ONE BODY). This file keeps the import path the Python doors use
(bindings/causal_model_config_door.mojo, bindings/causal_lm_construct_door.mojo), so no door is edited before the
Python pass; that pass imports from core and deletes this file.
"""
from transformer.hf_config_plan import (
    CausalConfigValue, CausalConfigRequest, CausalConfigPlan, CausalConfigTables, CausalFixedField, CausalLayerEntry,
    causal_config_plan, causal_layer_weights, causal_checkpoint_names, config_equal_int, config_equal,
    CONFIG_ABSENT, CONFIG_NULL, CONFIG_BOOL, CONFIG_INT, CONFIG_FLOAT, CONFIG_STR, CONFIG_OTHER,
    CONFIG_TABLE_LLAMA, CONFIG_TABLE_QKV_BIAS, CONFIG_TABLE_QK_NORM, CONFIG_TABLE_MAMBA1, CONFIG_TABLE_MAMBA2,
    CONFIG_TABLE_BYTE,
)
