# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A COUPLED CALL ASKS (coupling/words.mojo the request): the two participants with their sizes settled, the transfers, the windows, the
iteration. Host, once a call; no state.

THE SIZES. The states stand together in y0, the first's n_first numbers before the second's. A program that answers more than its state's numbers writes the
rest, else its state. A participant reads a transfer's rows, or without one as many numbers as the other writes, or nothing: which is read off the count of its
program's inputs, which are the state, the reads and then args' numbers, all or none."""
from checks.numerics import _nd_inf
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_marks
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_lent, f5_rank_shape, f5_shape_text, f5_singles
from core.host_finite_scan import host_all_finite_f32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.sparse_admit import SPARSE_CSR, SPARSE_LAYOUT_BIT, sparse_admit_csr32, sparse_desc_read
from core.sparse_coo_csr_impl import sparse_csc_to_csr
from mol.record import MolGiven
from optimize.fn_shared import opt_objective_record
from stiff.structure import StiffCsr, stiff_identity, stiff_in_order
from usermodel.lower import um_record_asked
from coupling.record import Exchange, Participant, form_numbers, participant_numbers
from coupling.words import (
    ACCEL_AITKEN, ACCEL_CONSTANT, A_ARGS, A_MATRICES, A_READ0, A_T, A_TO_FIRST, A_TO_SECOND, A_Y0, F_ATOL, F_FILTER, F_RELAXATION, F_RTOL, I_ACCELERATION,
    I_FIRST, I_FIRST_KIND, I_FIRST_SUBSTEPS, I_HISTORY, I_JOINED_ARGS, I_JOINED_GDIM, I_JOINED_KIND, I_JOINED_PART, I_JOINED_SECOND, I_MATRICES,
    I_MATRIX_GRADIENTS, I_METHOD, I_MOST, I_SCHEME, I_SECOND, I_SECOND_KIND, I_SECOND_SUBSTEPS, I_SPLIT, I_SPLIT_GIVEN, I_TO_FIRST, I_TO_SECOND,
    I_TRANSFER_GRADIENTS, I_WAVEFORM, JOINED_FORM, KIND_FORM, KIND_IMPLICIT, MOST_HISTORY, PART_WHOLE, WAVE_LINEAR, scheme_iterates, scheme_parallel,
    scheme_splits,
)

#: the least relative residual that float32 reads tell from 0: a few of its roundings
comptime _RTOL_LEAST = 1.0e-6


def coupling_refused(where: String, words: String) -> Error:
    return Error("ValueError: " + where + ": " + words)


struct Transfer(Copyable, Movable):
    """A transfer matrix by its rows, host words; `given` False: what is written is read as it is."""

    var given: Bool
    var rows: Int
    var cols: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var ordered: Bool  # the entries stand in the caller's own order

    def __init__(out self):
        self.given = False
        self.rows = 0
        self.cols = 0
        self.ptr = List[Int32]()
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.ordered = True

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, address: Int, numbers: Int, name: String, where: String) raises:
        self = Self()
        var at = a[unsafe_offset=address]
        if at == 0:
            return
        var rows = q[unsafe_offset=numbers]
        var cols = q[unsafe_offset=numbers + 1]
        var dtype = q[unsafe_offset=numbers + 2]
        var is_sparse = (dtype & SPARSE_LAYOUT_BIT) != 0
        if (not is_sparse and q[unsafe_offset=numbers + 3] != 2) or rows < 1 or cols < 1:
            raise coupling_refused(where, name + " is a matrix, a row a number read and a column a number written")
        self.given = True
        self.rows = rows
        self.cols = cols
        if is_sparse:
            var d = sparse_desc_read(at, rows, cols, where)
            if d.nnz > 0 and d.data == 0:
                raise coupling_refused(where, name + " needs its stored values")
            self.ordered = d.layout == SPARSE_CSR
            var held = sparse_admit_csr32(d, where, True, False, False)
            self.ptr = f5_lent[DType.int32](held.block[0], rows + 1)
            self.idx = f5_lent[DType.int32](held.block[1], held.nnz)
            self.val = f5_lent[DType.float32](held.block[2], held.nnz)
            _ = held^  # read through its addresses above
        else:
            self.ordered = False
            var numbers_at = f5_singles(at)
            self.ptr.append(Int32(0))
            for r in range(rows):  # admission: a dense transfer's rows, a few numbers
                for c in range(cols):  # admission: as above
                    var x = numbers_at[unsafe_offset=r * cols + c]
                    if x != Float32(0):
                        self.idx.append(Int32(c))
                        self.val.append(x)
                self.ptr.append(Int32(len(self.idx)))
        if not host_all_finite_f32(f5_singles(Int(self.val.unsafe_ptr())), len(self.val)):
            raise coupling_refused(where, name + " must be finite")
        _ = len(self.val)  # read through its address above

    def turned(self, where: String) raises -> Transfer:
        """The transpose."""
        var made = Transfer()
        made.given = True
        made.rows = self.cols
        made.cols = self.rows
        made.ptr = List[Int32](length=self.cols + 1, fill=Int32(0))
        var entries = len(self.val)
        if entries == 0:
            return made^
        made.idx = List[Int32](length=entries, fill=Int32(0))
        made.val = List[Float32](length=entries, fill=Float32(0))
        if sparse_csc_to_csr[False](self.cols, self.rows, entries, Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), Int(self.val.unsafe_ptr()),
                                    Int(made.ptr.unsafe_ptr()), Int(made.idx.unsafe_ptr()), Int(made.val.unsafe_ptr()), 0) != 0:
            raise coupling_refused(where, "a transfer has an index outside its shape")
        _ = len(self.ptr)  # read and written through their addresses above
        _ = len(self.idx)
        _ = len(self.val)
        _ = len(made.ptr)
        _ = len(made.idx)
        _ = len(made.val)
        return made^

    def entry_rows(self) -> List[Int32]:
        """Each entry's row."""
        var made = List[Int32](capacity=len(self.val))
        for r in range(self.rows):  # admission: the matrix' rows, once a call
            for _ in range(Int(self.ptr[r]), Int(self.ptr[r + 1])):  # admission: a row's entries
                made.append(Int32(r))
        return made^

    def dense(self, where: String) raises -> Exchange:
        """All its numbers, for a program, whose language has dense matrices alone."""
        if not self.given:
            return Exchange(0, 0, List[Float32]())
        if self.rows * self.cols > (1 << 26):
            raise coupling_refused(where, "a transfer of " + String(self.rows) + " by " + String(self.cols) + " numbers is too large to stand in a program; "
                                   + "solve_coupled takes it as a sparse matrix")
        var values = List[Float32](length=self.rows * self.cols, fill=Float32(0))
        for r in range(self.rows):  # admission: the matrix' entries, once a call
            for k in range(Int(self.ptr[r]), Int(self.ptr[r + 1])):  # admission: a row's entries
                values[r * self.cols + Int(self.idx[k])] += self.val[k]
        return Exchange(self.rows, self.cols, values^)


struct Matrix(Copyable, Movable):
    """A participant's linear or mass, n by n, as the places and float32 numbers of its rows; `given` False: none. Its argument is kept beside it, whose
    stored numbers a gradient is asked in."""

    var given: Bool
    var rows: StiffCsr
    var address: Int
    var dtype: Int

    def __init__(out self, n: Int):
        self.given = False
        self.rows = StiffCsr(n)
        self.address = 0
        self.dtype = 0

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, which: Int, n: Int, name: String, where: String) raises:
        """Matrix `which` of the request."""
        self = Self(n)
        var numbers = I_MATRICES + 4 * which
        self.address = a[unsafe_offset=A_MATRICES + which]
        if self.address == 0:
            return
        self.dtype = q[unsafe_offset=numbers + 2]
        if (((self.dtype & SPARSE_LAYOUT_BIT) == 0 and q[unsafe_offset=numbers + 3] != 2) or q[unsafe_offset=numbers] != n
                or q[unsafe_offset=numbers + 1] != n):
            raise coupling_refused(where, name + " is a matrix with a row and a column for each of its participant's " + String(n) + " numbers")
        var taken = Transfer(a, q, A_MATRICES + which, numbers, name, where)
        var made = StiffCsr(n)
        made.ptr = taken.ptr.copy()
        made.idx = taken.idx.copy()
        made.val = taken.val.copy()
        self.given = True
        self.rows = stiff_in_order(made^)


struct Lent(ImplicitlyCopyable, Movable):
    """A float32 array of the call: where it is, whether on the device, and whether each member has its own."""

    var address: Int
    var there: Bool
    var each: Bool

    def __init__(out self):
        self.address = 0
        self.there = False
        self.each = False


struct CoupledAsk(Movable):
    var where: String
    var people: List[Participant]  # the two
    var n: Int  # the numbers of a member's state, both participants'
    var reads: Int  # and of its reads, the first's before the second's
    var args_count: Int
    var members: Int
    var is_batch: Bool
    var y0: Lent
    var args: Lent
    var read0: Lent
    var times: List[Float64]
    var to_first: Transfer
    var to_second: Transfer
    var method: Int
    var scheme: Int
    var waveform: Int
    var acceleration: Int
    var history: Int
    var most: Int
    var substeps: List[Int]
    var relaxation: Float32
    var rtol: Float32
    var atol: Float32
    var filter_limit: Float32
    var transfer_gradients: Bool
    var linears: List[Matrix]  # the participants' matrices, the first's and the second's (no list of coupled_program)
    var masses: List[Matrix]
    var matrix_gradients: Bool
    var gdim: Int  # coupled_program of two forms: the coordinates of a point; else 0

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, var where: String, joined: Bool) raises:
        """`joined`: coupled_program's call, which has no start, no time and no iteration."""
        self.where = where^
        self.people = List[Participant]()
        self.n = 0
        self.reads = 0
        self.args_count = 0
        self.members = 1
        self.is_batch = False
        self.y0 = Lent()
        self.args = Lent()
        self.read0 = Lent()
        self.times = List[Float64]()
        self.to_first = Transfer(a, q, A_TO_FIRST, I_TO_FIRST, "to_first", self.where)
        self.to_second = Transfer(a, q, A_TO_SECOND, I_TO_SECOND, "to_second", self.where)
        self.method = q[unsafe_offset=I_METHOD]
        self.scheme = q[unsafe_offset=I_SCHEME]
        self.waveform = q[unsafe_offset=I_WAVEFORM]
        self.acceleration = q[unsafe_offset=I_ACCELERATION]
        self.history = 0
        self.most = 1
        self.substeps = [q[unsafe_offset=I_FIRST_SUBSTEPS], q[unsafe_offset=I_SECOND_SUBSTEPS]]
        self.relaxation = Float32(f[unsafe_offset=F_RELAXATION])
        self.rtol = Float32(f[unsafe_offset=F_RTOL])
        self.atol = Float32(f[unsafe_offset=F_ATOL])
        self.filter_limit = Float32(f[unsafe_offset=F_FILTER])
        self.transfer_gradients = q[unsafe_offset=I_TRANSFER_GRADIENTS] != 0
        self.linears = List[Matrix]()
        self.masses = List[Matrix]()
        self.matrix_gradients = q[unsafe_offset=I_MATRIX_GRADIENTS] != 0
        self.gdim = 0
        var names: List[String] = [String("first"), String("second")]
        var handles: List[Int] = [q[unsafe_offset=I_FIRST], q[unsafe_offset=I_SECOND]]
        var kinds: List[Int] = [q[unsafe_offset=I_FIRST_KIND], q[unsafe_offset=I_SECOND_KIND]]
        for k in range(2):  # small-loop(the two participants)
            if handles[k] == 0:
                raise Error("TypeError: " + self.where + ": give " + names[k] + ", a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
            var record = opt_objective_record(handles[k], self.where, names[k] + " must be a mojolearn.optimize.UserObjective")
            if um_record_asked(record.ints, record.what).asks:
                raise Error("NotImplementedError: " + self.where + ": " + names[k] + " calls a function of the library, which the steps of a coupling can not "
                            + "be written around: write it from the operations of mojolearn.ops, or couple library calls one after another in a Session")
            self.people.append(Participant(MolGiven(record), names[k].copy(), self.where.copy(), kinds[k]))
        if joined:
            self.args_count = q[unsafe_offset=I_JOINED_ARGS]
            if self.args_count < 0:
                raise coupling_refused(self.where, "n_args must not be negative")
            if q[unsafe_offset=I_JOINED_KIND] == JOINED_FORM:
                self._form_sizes(q)
                return
            if q[unsafe_offset=I_JOINED_GDIM] != 0 or q[unsafe_offset=I_JOINED_PART] != PART_WHOLE:
                raise coupling_refused(self.where, "gdim and part are of kind='form'; two rates have no coordinates and one joined program")
            self._sizes(q, -1)
            return
        self._arrays(a, q)
        self._sizes(q, self.n)
        self._matrices(a, q)
        self._read0(a, q)
        self._settings(a, q)

    def _arrays(mut self, a: F5IntPtr, q: F5IntPtr) raises:
        """y0 and args."""
        if a[unsafe_offset=A_Y0] == 0 or a[unsafe_offset=A_T] == 0:
            raise Error("TypeError: " + self.where + ": y0 and t are required")
        var shape = f5_rank_shape(q, 10 * A_Y0 + 1, 10 * A_Y0 + 2)
        if (len(shape) != 1 and len(shape) != 2) or f5_count(shape) < 1:
            raise coupling_refused(self.where, "y0 holds the two states one behind the other, (n,), or a row for each member of a batch, got shape "
                                   + f5_shape_text(shape))
        self.n = shape[len(shape) - 1]
        self.y0 = self._lent(a, q, A_Y0, len(shape) == 2, shape[0], "y0")
        if a[unsafe_offset=A_ARGS] != 0:
            var given = f5_rank_shape(q, 10 * A_ARGS + 1, 10 * A_ARGS + 2)
            if (len(given) != 1 and len(given) != 2) or f5_count(given) < 1:
                raise coupling_refused(self.where, "args holds the numbers of the programs' last inputs, (k,), or a row for each member of a batch, got shape "
                                       + f5_shape_text(given))
            self.args_count = given[len(given) - 1]
            self.args = self._lent(a, q, A_ARGS, len(given) == 2, given[0], "args")

    def _lent(mut self, a: F5IntPtr, q: F5IntPtr, k: Int, each: Bool, rows: Int, name: String) raises -> Lent:
        """Array k, whose shape is read; its rows are the batch where it has `each`."""
        var found = Lent()
        found.address = a[unsafe_offset=k]
        found.there = on_device(q[unsafe_offset=10 * k])
        found.each = each
        if each:
            if self.is_batch and rows != self.members:
                raise coupling_refused(self.where, name + " has " + String(rows) + " rows, and the batch has " + String(self.members))
            self.is_batch = True
            self.members = rows
        var count = f5_count(f5_rank_shape(q, 10 * k + 1, 10 * k + 2))
        if not coupling_finite(found.address, count, found.there):
            raise coupling_refused(self.where, name + " must be finite")
        return found

    def _sizes(mut self, q: F5IntPtr, n: Int) raises:
        """The participants' states, writes, reads and args (module note). `n`: y0's numbers, -1 where there is no y0."""
        var splits = n >= 0 and scheme_splits(self.scheme)
        var given = q[unsafe_offset=I_SPLIT_GIVEN] != 0
        var n_first = q[unsafe_offset=I_SPLIT]
        if splits:
            if given:
                raise coupling_refused(self.where, "with scheme 'lie' or 'strang' both programs advance the one state y0, so there is no n_first")
            if self.to_first.given or self.to_second.given:
                raise coupling_refused(self.where, "with scheme 'lie' or 'strang' both programs advance one state and read nothing of each other: no transfer")
        elif n >= 0 and (not given or n_first < 1 or n_first >= n):
            raise coupling_refused(self.where, "n_first is the count of the first participant's numbers in y0, from 1 to " + String(n - 1))
        var taken = List[Int]()
        for k in range(2):  # small-loop(the two participants)
            var answered = 0
            taken.append(participant_numbers(self.people[k], answered))
            var own = n if splits else (n_first if k == 0 else n - n_first)
            if n < 0:  # (coupled_program: n_first and n_second)
                own = q[unsafe_offset=I_SPLIT] if k == 0 else q[unsafe_offset=I_JOINED_SECOND]
                if own < 1:
                    raise coupling_refused(self.where, "n_first and n_second are the counts of the two states' numbers, at least 1")
            if answered < own or (splits and answered != own):
                raise coupling_refused(self.where, self.people[k].name + " answers " + String(answered) + " numbers, and its state has " + String(own)
                                       + (": with 'lie' and 'strang' it answers the state's alone" if splits else ""))
            self.people[k].n = own
            self.people[k].writes = answered - own
        for k in range(2):  # small-loop(as above)
            var has_transfer = self.to_first.given if k == 0 else self.to_second.given
            var rows = self.to_first.rows if k == 0 else self.to_second.rows
            var cols = self.to_first.cols if k == 0 else self.to_second.cols
            var partner = self.people[1 - k].written()
            var whose = self.people[1 - k].name.copy()
            var name = self.people[k].name.copy()
            if has_transfer and cols != partner:
                raise coupling_refused(self.where, "to_" + name + " has " + String(cols) + " columns, and " + whose + " writes " + String(partner) + " numbers")
            var could = rows if has_transfer else (0 if splits else partner)
            if not self._split(k, taken[k] - self.people[k].n, could, not has_transfer, "writes"):
                raise coupling_refused(self.where, name + " takes " + String(taken[k]) + " numbers behind its time; its state has " + String(self.people[k].n)
                                       + ", it can read " + String(could) + " and args hold " + String(self.args_count))
        self.reads = self.people[0].reads + self.people[1].reads

    def _split(mut self, k: Int, rest: Int, could: Int, may_not_read: Bool, has: String) raises -> Bool:
        """Participant k's reads and args out of the `rest` numbers it takes behind its state: all `could` of the reads, or none where it `may_not_read`, and all
        of args' or none. False: neither fits. `has`: what the other does with the numbers that can be read."""
        var found = 0
        if rest == could or rest == could + self.args_count:
            self.people[k].reads = could
            self.people[k].args = rest - could
            found += 1
        if could > 0 and may_not_read and (rest == 0 or rest == self.args_count):
            self.people[k].reads = 0
            self.people[k].args = rest
            found += 1
        if found > 1:
            raise coupling_refused(self.where, self.people[k].name + "'s " + String(rest) + " numbers behind its state are as many as " + self.people[1 - k].name + " "
                                   + has + " and as args holds: let it take both")
        return found == 1

    def _matrices(mut self, a: F5IntPtr, q: F5IntPtr) raises:
        """linear and mass of the participants that are solved with them (coupling/implicit.mojo)."""
        for k in range(2):  # small-loop(the two participants)
            var name = self.people[k].name.copy()
            var n = self.people[k].n
            var linear = Matrix(a, q, 2 * k, n, name + "_linear", self.where)
            var mass = Matrix(a, q, 2 * k + 1, n, name + "_mass", self.where)
            var has = linear.given or mass.given
            var solved = self.people[k].kind == KIND_IMPLICIT
            if has and not solved:
                raise coupling_refused(self.where, name + "_linear and " + name + "_mass are of " + name + "_kind='linearly-implicit'")
            if solved and not has:
                raise coupling_refused(self.where, name + "_kind='linearly-implicit' solves with " + name + "_linear, " + name + "_mass or both: give one")
            if not mass.given:
                mass.rows = stiff_identity(n)
            self.linears.append(linear^)
            self.masses.append(mass^)

    def _form_sizes(mut self, q: F5IntPtr) raises:
        """The sizes of two weak forms of one mesh (coupling/record.mojo THE JOINED FORM)."""
        if self.to_first.given or self.to_second.given:
            raise coupling_refused(self.where, "two forms of one mesh read each other at the same point: there is no transfer with kind='form'")
        self.gdim = q[unsafe_offset=I_JOINED_GDIM]
        if self.gdim < 1 or self.gdim > 3:
            raise coupling_refused(self.where, "kind='form' needs gdim, the count of a point's coordinates, 1, 2 or 3")
        var taken = List[Int]()
        for k in range(2):  # small-loop(the two participants)
            var own = q[unsafe_offset=I_SPLIT] if k == 0 else q[unsafe_offset=I_JOINED_SECOND]
            if own < 1:
                raise coupling_refused(self.where, "n_first and n_second are the components of the two fields, at least 1")
            var answered = 0
            taken.append(form_numbers(self.people[k], answered))
            if answered != own and answered != own * (1 + self.gdim):
                raise coupling_refused(self.where, self.people[k].name + " answers " + String(answered) + " numbers; a form of " + String(own) + " components answers "
                                       + String(own) + ", the coefficients of the test function, or " + String(own * (1 + self.gdim))
                                       + ", a row a component: that and the " + String(self.gdim) + " of its gradient")
            self.people[k].kind = KIND_FORM
            self.people[k].n = own
            self.people[k].writes = answered
        for k in range(2):  # small-loop(as above)
            var wide = self.gdim + self.people[k].n * (1 + self.gdim)
            var could = self.people[1 - k].n * (1 + self.gdim)
            if not self._split(k, taken[k] - wide, could, True, "has values and slopes"):
                raise coupling_refused(self.where, self.people[k].name + " takes " + String(taken[k]) + " numbers at a point; the point, its own field and its gradient are "
                                       + String(wide) + ", the other field and its gradient " + String(could) + " and args hold " + String(self.args_count))

    def _read0(mut self, a: F5IntPtr, q: F5IntPtr) raises:
        if a[unsafe_offset=A_READ0] == 0:
            return
        var shape = f5_rank_shape(q, 10 * A_READ0 + 1, 10 * A_READ0 + 2)
        if (len(shape) != 1 and len(shape) != 2) or self.reads < 1 or shape[len(shape) - 1] != self.reads:
            raise coupling_refused(self.where, "read0 holds what the two participants read at the first time, " + String(self.people[0].reads) + " and then "
                                   + String(self.people[1].reads) + " numbers, got shape " + f5_shape_text(shape))
        self.read0 = self._lent(a, q, A_READ0, len(shape) == 2, shape[0], "read0")

    def _settings(mut self, a: F5IntPtr, q: F5IntPtr) raises:
        var shape = f5_rank_shape(q, 10 * A_T + 1, 10 * A_T + 2)
        if len(shape) != 1 or shape[0] < 2:
            raise coupling_refused(self.where, "t holds the times at which the participants exchange, the first that of y0: at least two, got shape "
                                   + f5_shape_text(shape))
        var source = f5_floats(a[unsafe_offset=A_T])
        for k in range(shape[0]):  # admission: the windows' ends
            var t = source[unsafe_offset=k]
            if not (abs(Float32(t)) < _nd_inf()) or (k > 0 and not (Float32(t - self.times[k - 1]) > Float32(0))):
                raise coupling_refused(self.where, "the times of t must be finite and increase strictly")
            self.times.append(t)
        for k in range(2):  # small-loop(the two participants)
            if self.substeps[k] < 1:
                raise coupling_refused(self.where, self.people[k].name + "_substeps must be at least 1")
        if not self.iterates():
            return
        self.most = q[unsafe_offset=I_MOST]
        if self.most < 1:
            raise coupling_refused(self.where, "max_iter must be at least 1")
        if not (self.relaxation > Float32(0)) or not (self.relaxation <= Float32(1)):
            raise coupling_refused(self.where, "relaxation is above 0 and at most 1")
        if not (self.rtol >= Float32(0)) or not (self.atol >= Float32(0)) or not (self.rtol < _nd_inf()) or not (self.atol < _nd_inf()):
            raise coupling_refused(self.where, "rtol and atol must be finite and not negative")
        self.rtol = max(self.rtol, Float32(_RTOL_LEAST))
        if self.acceleration == ACCEL_AITKEN:
            self.history = 1
        elif self.acceleration != ACCEL_CONSTANT:
            self.history = q[unsafe_offset=I_HISTORY]
            if self.history < 1 or self.history > MOST_HISTORY:
                raise coupling_refused(self.where, "history is from 1 to " + String(MOST_HISTORY))
            if not (self.filter_limit >= Float32(0)) or not (self.filter_limit < Float32(1)):
                raise coupling_refused(self.where, "filter_limit is at least 0 and under 1")

    def solved(self) -> Bool:
        """Whether a participant is solved with its matrices (coupling/implicit.mojo)."""
        return self.people[0].kind == KIND_IMPLICIT or self.people[1].kind == KIND_IMPLICIT

    def iterates(self) -> Bool:
        """Whether a window is solved by passes until its reads settle: an implicit scheme with something to settle."""
        return scheme_iterates(self.scheme) and self.unknowns() > 0

    def unknowns(self) -> Int:
        """The reads a pass is given: both participants' where they advance side by side, else the first's."""
        if scheme_splits(self.scheme):
            return 0
        return self.reads if scheme_parallel(self.scheme) else self.people[0].reads

    def fields(self) -> Int:
        return 2 if scheme_parallel(self.scheme) else 1

    def linear(self) -> Bool:
        return self.waveform == WAVE_LINEAR


def coupling_finite(address: Int, count: Int, there: Bool) raises -> Bool:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there and count > 0:
            return (lent_marks(sequence_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    return host_all_finite_f32(f5_singles(address), count)
