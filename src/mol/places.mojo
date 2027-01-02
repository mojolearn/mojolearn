# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE JACOBIAN OF THE SEMI-DISCRETE RATE IS NOT 0, known from the stencils: the structure an implicit integrator takes as jac_sparsity
(integrate.solve_ivp, which reads it on the host). A node's rate reads the nodes its stencils reach along each axis, the nodes the ghosts it
reaches are made of, and for a mixed derivative every pair of the two axes' nodes. Every component of a node may read every component there.

Host code, split over the cores by rows, in O(entries) words. State: none."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from mol.statement import TERM_DERIVATIVE, MolStatement
from mol.stencils import MolAxis, mol_half


struct _Reach(Copyable, Movable):
    """By node of an axis, the nodes of it that a term reads, ascending: `ptr` n + 1 offsets into `idx`."""

    var ptr: List[Int]
    var idx: List[Int]

    def __init__(out self, axis: MolAxis, below: Int, above: Int):
        """From `below` places below a node to `above` above it, ghosts by what they are made of."""
        self.ptr = [0]
        self.idx = List[Int]()
        for i in range(axis.n):  # admission: the axis' nodes, once a call
            var found = List[Int]()
            for p in range(i + axis.half - below, i + axis.half + above + 1):  # small-loop(the stencil)
                found.extend(axis.sources(p))
            _ascending(found)
            self.idx.extend(found^)
            self.ptr.append(len(self.idx))

    def most(self) -> Int:
        """The most nodes a node reads."""
        var wide = 0
        for i in range(len(self.ptr) - 1):  # admission: the axis' nodes
            wide = max(wide, self.ptr[i + 1] - self.ptr[i])
        return wide


def _ascending(mut found: List[Int]):
    """Sorted, each once: an insertion into a list of a stencil's length."""
    var kept = 0
    for k in range(len(found)):  # small-loop(a row's entries)
        var v = found[k]
        var at = kept
        while at > 0 and found[at - 1] > v:  # small-loop(as above)
            at -= 1
        if at > 0 and found[at - 1] == v:
            continue
        for e in range(kept, at, -1):  # small-loop(as above)
            found[e] = found[e - 1]
        found[at] = v
        kept += 1
    found.resize(kept, 0)


struct _Mixed(Copyable, Movable):
    """A mixed derivative: by axis the nodes it reads, and whether it is taken along it."""

    var along: List[_Reach]
    var taken: List[Bool]

    def __init__(out self):
        self.along = List[_Reach]()
        self.taken = List[Bool]()


struct MolPlaces(Movable):
    """The structure, a CSR of ones."""

    var indptr: List[Int32]
    var indices: List[Int32]
    var n: Int

    def __init__(out self, s: MolStatement) raises:
        var axes = s.axes()
        var nodes = s.nodes()
        var m = s.components
        self.n = m * nodes
        self.indptr = List[Int32]()
        self.indices = List[Int32]()
        var own = List[_Reach]()
        var wide = 1
        for a in range(axes):  # small-loop(the axes)
            var half = 0
            var ends = 1
            var below = 0
            var above = 0
            s.uses(a, half, ends, below, above)
            own.append(_Reach(s.axis(a, half, ends), below, above))
            wide += own[a].most()
        var mixed = List[_Mixed]()
        for k in range(len(s.terms)):  # small-loop(the terms)
            ref term = s.terms[k]
            if term.kind != TERM_DERIVATIVE:
                continue
            var first = term.first()
            var one = _Mixed()
            var count = 0
            var pairs = 1
            for a in range(axes):  # small-loop(the axes)
                var d = term.orders[a]
                one.taken.append(d > 0)
                if a == first or d == 0:
                    one.along.append(own[a].copy())  # (u's own ends; an axis it is not taken along is not read)
                else:
                    var reach = mol_half(d, s.order)
                    one.along.append(_Reach(s.open_axis(a, d), reach, reach))
                if d > 0:
                    count += 1
                    pairs *= one.along[a].most()
            if count > 1:
                wide += pairs
                mixed.append(one^)
        if Float64(m) * Float64(m) * Float64(nodes) * Float64(wide) > 2147483647.0:
            raise Error("ValueError: " + s.where + ": the structure may have more than 2147483647 entries, more than a sparse matrix holds")
        # the entries of a node's row among the nodes, twice: counted, then written
        var inner = List[Int]()
        var long = List[Int]()
        for a in range(axes):  # small-loop(the axes)
            inner.append(s.inner(a))
            long.append(len(s.x[a]))
        var counts = List[Int32](length=nodes + 1, fill=Int32(0))
        var entries = List[Int32](length=nodes * wide, fill=Int32(0))
        var counts_at = counts.unsafe_ptr()
        var entries_at = entries.unsafe_ptr()
        var tasks = max(host_predict_task_count_work(nodes, nodes * wide * wide), 1)
        var chunk = ceildiv(nodes, tasks)

        def rows(t: Int) {imm own, imm mixed, imm inner, imm long, imm counts_at, imm entries_at, imm nodes, imm wide, imm chunk}:
            var found = List[Int](capacity=wide)
            for v in range(t * chunk, min((t + 1) * chunk, nodes)):  # native data loop (this task's nodes)
                found.clear()
                found.append(v)
                _row(own, mixed, inner, long, v, found)
                _ascending(found)
                counts_at[unsafe_offset=v + 1] = Int32(len(found))
                for e in range(len(found)):  # small-loop(a row's entries)
                    entries_at[unsafe_offset=v * wide + e] = Int32(found[e])

        host_parallelize(rows, tasks)
        for v in range(nodes):  # admission: the rows' offsets, a running sum
            counts[v + 1] += counts[v]
        var each = Int(counts[nodes])
        self.indptr = List[Int32](length=m * nodes + 1, fill=Int32(0))
        self.indices = List[Int32](length=max(m * m * each, 1), fill=Int32(0))
        var ptr_at = self.indptr.unsafe_ptr()
        var idx_at = self.indices.unsafe_ptr()
        tasks = max(host_predict_task_count_work(m * nodes, m * m * each), 1)
        chunk = ceildiv(m * nodes, tasks)

        def write(t: Int) {imm counts_at, imm entries_at, imm ptr_at, imm idx_at, imm nodes, imm wide, imm chunk, imm m, imm each}:
            for r in range(t * chunk, min((t + 1) * chunk, m * nodes)):  # native data loop (this task's rows)
                var v = r % nodes
                var held = Int(counts_at[unsafe_offset=v + 1] - counts_at[unsafe_offset=v])
                var at = m * ((r // nodes) * each + Int(counts_at[unsafe_offset=v]))
                ptr_at[unsafe_offset=r + 1] = Int32(at + m * held)
                for c in range(m):  # small-loop(the components a row reads)
                    for e in range(held):  # small-loop(a row's entries)
                        idx_at[unsafe_offset=at + c * held + e] = entries_at[unsafe_offset=v * wide + e] + Int32(c * nodes)

        host_parallelize(write, tasks)
        _ = len(counts)  # read and written through their pointers above
        _ = len(entries)
        _ = len(self.indptr)
        _ = len(self.indices)

    def nnz(self) -> Int:
        return Int(self.indptr[self.n])


def _row(own: List[_Reach], mixed: List[_Mixed], inner: List[Int], long: List[Int], v: Int, mut found: List[Int]):
    """The nodes that node v's rate reads, behind those found, in no order."""
    for a in range(len(own)):  # small-loop(the axes)
        var i = (v // inner[a]) % long[a]
        for e in range(own[a].ptr[i], own[a].ptr[i + 1]):  # small-loop(the stencil)
            found.append(v + (own[a].idx[e] - i) * inner[a])
    for k in range(len(mixed)):  # small-loop(the mixed derivatives)
        var begin = len(found)
        found.append(v)
        for a in range(len(own)):  # small-loop(the axes)
            if not mixed[k].taken[a]:
                continue
            var i = (v // inner[a]) % long[a]
            var end = len(found)
            for p in range(begin, end):  # small-loop(the nodes of the axes before)
                var base = found[p]
                var first = True
                for e in range(mixed[k].along[a].ptr[i], mixed[k].along[a].ptr[i + 1]):  # small-loop(the stencil)
                    var node = base + (mixed[k].along[a].idx[e] - i) * inner[a]
                    if first:
                        found[p] = node
                        first = False
                    else:
                        found.append(node)
