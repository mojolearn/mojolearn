# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A DISTRIBUTION'S PLAN ON THE DEVICE, WITH THE NUMBERS THAT STAND AFTER IT (lane w1279, 2026-12-31): the one body of the two device
runs that read one (core/special_tails_device.mojo, core/stats_dist_device.mojo). The numbers are a fourth shape parameter's, or
poisson_binom's probabilities (core/tails_plan.mojo TP_BEYOND). Given in host memory they went into the plan's own array at admission
and go up with it; where they lie on the device they are put behind the plan there, and no kernel knows the difference.

CARE: once per compute call; one bit test for a plan without them. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view
from core.lent_operand import LENT_BEYOND, words_up
from core.tails_plan import TAILS_PLAN_WORDS, TP_BEYOND
from core.words_up import TailsP, _bytes_up


def plan_up(ctx: DeviceContext, address: Int, lent: Int, mut held: List[DeviceBuffer[DType.uint64]]) raises -> DeviceBuffer[DType.uint8]:
    """The plan at host `address`, a buffer of the run's own that the caller holds to its wait. Where the lent word has the slot
    LENT_BEYOND, the host's word after the plan is the numbers' device address (core/special_tails_entry.mojo `put_words_beyond`);
    `held` gets what their copy reads, which the caller names past its wait too (empty for any other plan)."""
    var plan = TailsP(unsafe_from_address=address)
    var beyond = Int(plan[unsafe_offset=TP_BEYOND])
    if (lent >> LENT_BEYOND) & 1 == 0:
        return _bytes_up(ctx, address, (TAILS_PLAN_WORDS + beyond) * 8)
    var made = ctx.enqueue_create_buffer[DType.uint8]((TAILS_PLAN_WORDS + beyond) * 8)
    var own = made.create_sub_buffer[DType.uint8](0, TAILS_PLAN_WORDS * 8)
    ctx.enqueue_copy(dst_buf=own, src_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=address))
    if beyond > 0:
        # (the numbers as they lie, or a float32's widened by one launch)
        var numbers = words_up[DType.uint64](ctx, Int(plan[unsafe_offset=TAILS_PLAN_WORDS]), beyond, lent, LENT_BEYOND)
        var source = device_view[DType.uint8](ctx, Int(numbers.unsafe_ptr()), beyond * 8)
        var rest = made.create_sub_buffer[DType.uint8](TAILS_PLAN_WORDS * 8, beyond * 8)
        ctx.enqueue_copy(dst_buf=rest, src_buf=source)
        _ = source^  # (views)
        _ = rest^
        held.append(numbers^)
    _ = own^
    return made^
