# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FUNCTIONS' ARRAYS LENT ON THE DEVICE (lane w923, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): what causal/fn_entry.mojo does with an array the generic call lent where it lies (core/device_write.mojo `on_device`),
before the one request of the call. The address word of such an array in the request is the hand-off word of a slot
(core/device_lent.mojo `LentSlots`):

  a vector (treatment, propensity, y_true, uplift; float32 lent, float64 words read)
                 the slot is its n float64 words, made by one launch from the float32 ones (core/lent_operand.mojo
                 `words_up`, the exact widening the host's cast is): causal/device.mojo `up64` reads them there
  a matrix (X, X_pred; float32)
                 the slot is the lent words: causal/device.mojo `up32` and the LogisticRegression member's fit read it as
                 every hand-off X

What the host's scans ask of a vector (causal/common.mojo `any_not_binary`, `count_treated`, `any_outside_open_unit`) is
asked of such a slot by core/device_lent.mojo `lent_slot_marks` with UNIT. Reached by a lent array only. No state."""
from max.gpu.host import DeviceBuffer
from core.device_lent import LentSlots
from core.lent_operand import LENT_RECAST, words_up
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx


struct CausalLent(Movable):
    """What one call holds for its lent arrays until its last run has waited: the widened vectors and the slots over them
    and over the matrices. A call of host arrays holds two empty lists."""
    var wide: List[DeviceBuffer[DType.uint64]]
    var slots: LentSlots

    def __init__(out self):
        self.wide = List[DeviceBuffer[DType.uint64]]()
        self.slots = LentSlots()

    def vector(mut self, address: Int, n: Int) raises -> Int:
        """The address word of a vector of n float32 words lent at device `address`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var words = words_up[DType.uint64](sequence_ctx(), address, n, 1 | (1 << LENT_RECAST), 0)
            var at = Int(words.unsafe_ptr())
            self.wide.append(words^)
            return self.slots.word(at, 2 * n, True)

    def matrix(mut self, address: Int, words: Int) raises -> Int:
        """The address word of a matrix of `words` float32 words lent at device `address`."""
        return self.slots.word(address, words, True)

    def keep(self):
        """Named after the last run that reads a lent array."""
        pass
