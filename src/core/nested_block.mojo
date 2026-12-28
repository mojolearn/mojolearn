# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FIT HOLDS OF THE ESTIMATORS IT FITS INSIDE ITSELF (core/nested_start.mojo): a fitted copy, let go with its holder,
and a block of rows or answers, in a hand-off slot or in host memory, freed with its holder. Moved out of gbdt/gbdt_start.mojo
(lane w1072), statement for statement, when the causal learners' models became the second user (follow-up w1073b).

Once per nested fit or answer; nothing per row here. SECOND BINARY: the units of its two users; no state."""
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_word
from core.member_abi import MemberMatrix
from core.member_device_io import MemberHandoff, member_handoff_free, member_handoff_new, member_word_view
from core.nested_start import nested_start_drop


struct NestedHeld(Movable):
    """The one hold a fit has on the estimator it fitted: let go with this value (a refused fit), unless `take` handed it
    to the state."""
    var fitted: Int

    def __init__(out self, fitted: Int):
        self.fitted = fitted

    def take(mut self) -> Int:
        var fitted = self.fitted
        self.fitted = 0
        return fitted

    def __deinit__(deinit self):
        nested_start_drop(self.fitted)


struct NestedBlock(Movable):
    """One block of float32 words of `rows` x `cols`: a hand-off slot or host words, freed with this value. `word` is what
    an entry or a member call takes for its address: 0 for no block. The holder names it again after the call that
    reads it (a value is freed at its last use)."""
    var word: Int
    var rows: Int
    var cols: Int
    var host: List[Float32]
    var slot: MemberHandoff

    def __init__(out self):
        self.word = 0
        self.rows = 0
        self.cols = 0
        self.host = List[Float32]()
        self.slot = MemberHandoff()

    def __init__(out self, route: DeviceRoute, rows: Int, cols: Int, device: Bool) raises:
        self.rows = rows
        self.cols = cols
        self.host = List[Float32]()
        self.slot = MemberHandoff()
        if device:
            self.slot = member_handoff_new(route, rows, cols)
            self.word = fold_x_word(self.slot.slot)
        else:
            self.host = List[Float32](length=rows * cols, fill=Float32(0.0))
            self.word = Int(self.host.unsafe_ptr())

    def __init__(out self, var slot: MemberHandoff):
        """A slot made elsewhere, this value's from here."""
        self.rows = slot.rows
        self.cols = slot.cols
        self.host = List[Float32]()
        self.word = fold_x_word(slot.slot)
        self.slot = slot^

    def __init__(out self, var words: List[Float32], rows: Int, cols: Int):
        """Host words made elsewhere, this value's from here."""
        self.rows = rows
        self.cols = cols
        self.host = words^
        self.word = Int(self.host.unsafe_ptr())
        self.slot = MemberHandoff()

    def __init__(out self, word: Int, rows: Int, cols: Int):
        """The caller's own block, which outlives this value: nothing is freed."""
        self.word = word
        self.rows = rows
        self.cols = cols
        self.host = List[Float32]()
        self.slot = MemberHandoff()

    def view(self) -> MemberMatrix:
        return member_word_view(self.word, self.rows, self.cols)

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)
        except:
            pass
