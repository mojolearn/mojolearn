# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX WHOSE VALUES ARE LENT ON THE DEVICE, FOR AN ADMISSION THAT READS THEM ON THE HOST (lane w923,
2026-12-25; the one body of lane w891's `_grouped` in x_prep/utils_fn_entry.mojo, moved here; lane w928: and of the copies
x_prep/prep_fn_entry.mojo and spectral/fn_entry.mojo had, deleted). A session lends each part of a
sparse matrix by itself (autograd/ops_api.mojo `_function_lend_form`): the float32 values may lie on the device while the
index parts are the host's. A step that orders the entries, sums the repeated ones or lays the matrix out dense on the host
(core/member_csr_input.mojo, core/sparse_admit.mojo) reads the values through this. Reached by a lent matrix only: a host
one pays `sparse_values_lent`'s two tests, once per call. No state."""
from core.device_lent import lent_home
from core.device_write import on_device
from core.fn_entry_kit import FN_F32, fn_lent
from core.sparse_counts import SPARSE_COUNTED


def sparse_values_lent(address: Int) -> Bool:
    """Whether the sparse descriptor at `address` (0: none) lends its values on the device."""
    return address != 0 and on_device(Int(fn_lent[DType.int64](address, 6)[5]))


struct HomeSparse(Movable):
    """A copy of a sparse descriptor whose values were lent on the device, naming the values brought to the host."""
    var words: List[Int64]
    var values: List[Float32]

    def __init__(out self):
        """Holds nothing: a matrix whose values are the host's."""
        self.words = List[Int64]()
        self.values = List[Float32]()

    def __init__(out self, address: Int) raises:
        var given = fn_lent[DType.int64](address, 12)
        var count = 15 if (Int(given[10]) & SPARSE_COUNTED) != 0 else 12  # (the parts' three counts follow a counted form)
        var whole = fn_lent[DType.int64](address, count)
        self.words = List[Int64](capacity=count)
        for k in range(count):  # small-loop(the descriptor's words)
            self.words.append(whole[k])
        self.values = lent_home(Int(given[4]), Int(given[3]))
        self.words[4] = Int64(Int(self.values.unsafe_ptr()))
        self.words[5] = Int64(FN_F32)

    def address(self) -> Int:
        """The copy's address: read while this value is alive."""
        return Int(self.words.unsafe_ptr())
