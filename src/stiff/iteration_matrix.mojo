# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FACTORS OF THE MATRICES OF IMPLICIT STEPS (lane S11; cut out of stiff/factor.mojo by lane w1461, for the participants of a coupled integration
that are solved with a matrix: coupling/implicit.mojo). A factorization is the linear algebra unit's (decomposition/iteration_factor_run.mojo,
through its seam), its structure given once. Imports the places (stiff/structure.mojo), the column and its cells, and no operator.

Each factorization fills its float64 words by one launch and is one call; each solve is one. State: none; a handle is closed by the end of
the value that holds it."""
from core.entry_table import EntryRef, entry_ref_call
from decomposition.iteration_factor_words import ITER_BESIDE, ITER_CLOSE, ITER_FACTOR, ITER_OPEN, ITER_SOLVE, ITER_SOLVE_MANY, ITER_SOLVE_WIDE
from decomposition.seam_iteration_factor import seam_iteration_factor
from stiff.cells import MatrixNumber
from stiff.column import StiffArgsOf, StiffColumn, StiffWords
from stiff.structure import StiffLayout


struct StiffFactor[DEVICE: Bool](Movable):
    """One iteration matrix' structure and its last factorization."""

    var entry: EntryRef
    var handle: Int
    var entries: Int
    var source: Int  # addresses on the column
    var kind: Int
    var values: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], layout: StiffLayout, incomplete: Bool) raises:
        self.entry = EntryRef(seam_iteration_factor(), 0)
        self.entries = Int(layout.ptr[layout.order])
        self.source = col.put_ints(layout.source)
        self.kind = col.put_ints(layout.kind)
        self.values = col.rent_wide(self.entries)
        var at: Array[Int, 2] = [Int(layout.ptr.unsafe_ptr()), Int(layout.idx.unsafe_ptr())]
        var words: Array[Int, 3] = [layout.order, self.entries, 1 if incomplete else 0]
        var none: Array[Float64, 0] = []
        self.handle = entry_ref_call(self.entry, ITER_OPEN, at, words, none)
        _ = len(layout.ptr)  # read through their addresses above
        _ = len(layout.idx)

    def __init__(out self, *, like: Self) raises:
        """One more factorization of `like`'s structure, which has factored: its analysis and its places are not made again. The words on the column
        are the run's, and both have them: a factorization has taken its numbers when it returns, so the next one's stand in their place."""
        self.entry = like.entry
        self.entries = like.entries
        self.source = like.source
        self.kind = like.kind
        self.values = like.values
        var at: Array[Int, 0] = []
        var words: Array[Int, 1] = [like.handle]
        var none: Array[Float64, 0] = []
        self.handle = entry_ref_call(self.entry, ITER_BESIDE, at, words, none)

    def factor[W: DType, //](self, mut col: StiffColumn[Self.DEVICE], jacobian: Int, mass: Int, own: Int, a: Scalar[W], b: Scalar[W], c: Scalar[W],
                             start: Bool) raises -> Bool:
        """a M - b J, with c M beside it in a complex system: False where it is singular. `own`: a state's entries; `start`: J in the algebraic
        variables' columns alone. W: the run's word, J's and M's."""
        col.word_cells[MatrixNumber[W]](self.entries, 4, StiffArgsOf[W](n=own, i0=1 if start else 0, s0=a, s1=b, s2=c),
                                        StiffWords(b=jacobian, c=mass, p=self.source, q=self.kind, w=self.values))
        var at: Array[Int, 1] = [self.values]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        return entry_ref_call(self.entry, ITER_FACTOR, at, words, none) == 0

    def solve[W: DType](self, src: Int, dst: Int) raises:
        var at: Array[Int, 2] = [src, dst]
        var words: Array[Int, 1] = [self.handle]
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, ITER_SOLVE_WIDE if W == DType.uint64 else ITER_SOLVE, at, words, none)

    def solve_many(self, src: Int, dst: Int, k: Int) raises:
        """`solve` of k float32 vectors, one after another, on the one factorization."""
        var at: Array[Int, 2] = [src, dst]
        var words: Array[Int, 2] = [self.handle, k]
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, ITER_SOLVE_MANY, at, words, none)

    def __deinit__(deinit self):
        try:
            _ = entry_ref_call(self.entry, ITER_CLOSE, List[Int](), [self.handle], List[Float64]())
        except:
            pass
