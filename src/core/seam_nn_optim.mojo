# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S CALLS INTO NN_OPTIM AND NN_SCHEDULE (lane split-build round 2, 2026-12-08; the schedule call added by
lane core10, 2026-12-09, the one rule-a layering edge core9 left): core/member_host_door.mojo keeps a construction's
explicit device word in the optimizer's slot, and a schedule made by `from_config(cfg)` takes cfg['device'] into its
record. In the single library the direct calls, inlined (the same code as before). A split build stages
capi/split/front/core/seam_nn_optim.mojo over it: the calls through the neural session unit's entry
(core/split_unit.mojo SEAM_OPTIM_DEVICE_SET, SEAM_SCHEDULE_CONFIG_DEVICE). Once per NN_OPTIM construction / per
from_config.
Its own module (not core/seam_neural.mojo): the host door must not import modules whose members import the door."""
from training.optim_member import optim_member_device_set
from training.schedule_schema import schedule_config_device_put
from core.member_schema_types import SchemaValue


@always_inline
def seam_optim_device_set(state: Int, word: String, schedule_handle: Int) raises:
    """training/optim_member.mojo `optim_member_device_set` (once per NN_OPTIM construction)."""
    optim_member_device_set(state, word, schedule_handle)


@always_inline
def seam_schedule_config_device_put(given_keys: List[String], given_values: List[SchemaValue], mut keys: List[String],
                                    mut values: List[SchemaValue]) raises:
    """training/schedule_schema.mojo `schedule_config_device_put` (once per schedule `from_config`)."""
    schedule_config_device_put(given_keys, given_values, keys, values)
