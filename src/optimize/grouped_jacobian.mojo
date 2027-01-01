# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""jac_sparsity OF solve_ivp AND least_squares (lane w1354): the Jacobian of a program by one forward sweep a GROUP of columns that share no row of a given
structure, where the dense one takes a sweep a column (Curtis, Powell and Reid, On the estimation of sparse Jacobian matrices, 1974). The groups are
differentiate.group_columns' (differentiate/sparse_body.mojo), made once a solve on the host.

A group's tangent at a row is the one column's that the structure allows there: the others add a product with 0. So where the structure holds every entry
that may differ from 0 the words are the dense sweep's. Where it misses one, that entry is 0 in the matrix, or stands in another column of its group: the
structure is the caller's statement, as SciPy's is, and is not tested.

THE WORDS a solve carries: the count of groups, each column's group, the structure by rows (0 or 1), all float32 numbers.

CARE: `grouped_columns` is asked once a Jacobian of a solve that was given a structure; no other solve compiles a test for it beyond the form's own word. No
state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from differentiate.sparse_body import SJ_LEN, SJ_M, SJ_MARKS, SJ_N, SJ_WORDS, gc_cell, gc_packed, sj_line
from optimize.linalg_body import PF, PI
from optimize.simplex_body import VF, VI
from usermodel.eval import um_header, um_tangent
from usermodel.words import UH_NIN, UH_OUT, uh_in_size, uh_in_slot


def structure_words(address: Int, m: Int, n: Int) -> List[Float32]:
    """The words of the module note for the (m, n) float32 numbers at host `address`: the columns settled in their order, each from the ones before it."""
    var given = PF(unsafe_from_address=address)
    var spec = List[Int32](length=SJ_LEN, fill=Int32(0))
    spec[SJ_M] = Int32(m)
    spec[SJ_N] = Int32(n)
    spec[SJ_WORDS] = Int32(sj_line(m))
    spec[SJ_MARKS] = Int32(sj_line(n + 1))
    var words = n * sj_line(m)
    var bits = List[Int32](length=words, fill=Int32(0))
    var groups = List[Int32](length=n, fill=Int32(-1))
    var marks = List[Int32](length=sj_line(n + 1), fill=Int32(0))
    var spec_at = PI(unsafe_from_address=Int(spec.unsafe_ptr()))
    var bits_at = PI(unsafe_from_address=Int(bits.unsafe_ptr()))
    var groups_at = PI(unsafe_from_address=Int(groups.unsafe_ptr()))
    var marks_at = PI(unsafe_from_address=Int(marks.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(words, m * n), 1)
    var chunk = host_predict_chunk(words, tasks)

    def packed(t: Int) {imm spec_at, imm given, imm bits_at, imm words, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, words)):  # native data loop (this task's words)
            gc_packed(u, VI(spec_at), VF(given), VI(bits_at))

    host_parallelize(packed, tasks, m * n)
    var count = 0
    for j in range(n):  # serial by its definition: each column from the ones before it
        _ = gc_cell(j, VI(spec_at), VI(bits_at), VI(groups_at), VI(marks_at))
        count = max(count, Int(groups[j]) + 1)
    var made = List[Float32](capacity=1 + n + m * n)
    made.append(Float32(count))
    for j in range(n):  # admission: the columns
        made.append(Float32(Int(groups[j])))
    for k in range(m * n):  # admission: the structure
        made.append(Float32(1) if given[unsafe_offset=k] != Float32(0) else Float32(0))
    _ = len(spec)  # read through their addresses above
    _ = len(bits)
    _ = len(marks)
    return made^


@always_inline
def group_seeds(plan: PF, tan: PF, groups: PF, first: Int, n: Int, g: Int):
    """The unknowns' tangents of group g: 1 for its columns, which are the program's unknowns from `first` on, 0 for every other."""
    var at = 0
    for k in range(um_header(plan, UH_NIN)):  # the program's inputs
        var size = um_header(plan, uh_in_size(k))
        var slot = um_header(plan, uh_in_slot(k))
        for e in range(size):  # the input's words
            var j = at + e - first
            var own = j >= 0 and j < n
            if own:
                own = Int(groups[unsafe_offset=j]) == g
            tan[unsafe_offset=slot + e] = Float32(1) if own else Float32(0)
        at += size


@always_inline
def grouped_columns(plan: PF, scr: PF, tan: PF, words: PF, first: Int, m: Int, n: Int, dst: PF):
    """The Jacobian in the n unknowns from `first` on, a column behind another (m words each), at the point `scr` was evaluated at. `words`: the module
    note's."""
    var groups = words.unsafe_offset(1)
    var pattern = groups.unsafe_offset(n)
    var o = um_header(plan, UH_OUT)
    for g in range(Int(words[unsafe_offset=0])):  # the groups: one sweep each
        group_seeds(plan, tan, groups, first, n, g)
        um_tangent(plan, scr, tan)
        for j in range(n):  # its columns
            if Int(groups[unsafe_offset=j]) != g:
                continue
            for i in range(m):  # the rows
                var there = o >= 0 and pattern[unsafe_offset=i * n + j] != Float32(0)
                dst[unsafe_offset=j * m + i] = tan[unsafe_offset=o + i] if there else Float32(0)
