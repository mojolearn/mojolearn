# SPDX-License-Identifier: Apache-2.0
"""THE HOST DOOR'S ONE CALL INTO NN_OPTIM (lane split-build round 2, 2026-12-08): core/member_host_door.mojo keeps a
construction's explicit device word in the optimizer's slot. In the single library the direct call, inlined (the
same code as before). A split build stages capi/split/front/core/seam_nn_optim.mojo over it: the call through the
neural unit's entry (core/split_unit.mojo SEAM_OPTIM_DEVICE_SET). Once per NN_OPTIM construction.
Its own module (not core/seam_neural.mojo): the host door must not import modules whose members import the door."""
from training.optim_member import optim_member_device_set


@always_inline
def seam_optim_device_set(state: Int, word: String, schedule_handle: Int) raises:
    """training/optim_member.mojo `optim_member_device_set` (once per NN_OPTIM construction)."""
    optim_member_device_set(state, word, schedule_handle)
