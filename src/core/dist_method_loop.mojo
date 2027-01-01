# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A DISTRIBUTION'S METHOD FAMILY OVER AN ARRAY: the host loop, the kernel and its one launch (moved unchanged out of
core/special_tails_host.mojo and core/special_tails_device.mojo by lane w822, 2026-12-24).

A LEAF, COMPILED INTO EVERY LIBRARY UNIT THAT INSTANTIATES IT: the tail table's units (core/special_tails_host.mojo,
core/special_tails_device.mojo), each for the laws of its range, and the unit of the distribution objects
(core/dist_law_host.mojo, core/dist_law_device.mojo) for every law. An object's search runs the tail family 64 times and the
search of its mode the quantile and density families 22 times, a step each: a call through a library boundary there would be a
call on a repeated path, so the objects call these bodies themselves. No state.

THE LAWS (lane w1434). Each body takes the table T its law is read through (core/law_table.mojo) as a compile-time word and this
file imports none: a unit of one range of the laws names the tables of that range, so an edit of a law's file rebuilds the units
whose loops hold its group."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from core.host_parallel import host_parallelize
from core.law_codes import ST_LAWS_LAST
from core.law_table import LawTable
from core.special_tails_eval import dist_method_element
from core.tails_ops import ST_AFFINE, ST_RVS, TF_METHODS, family_method
from core.tails_plan import TP_N
from core.tails_request import request_words
from core.words_up import TailsP

#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime TAILS_HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (a series or fraction of tens of terms)
comptime TAILS_WORK_PER_ELEMENT = 256
#: a launch's threads a block, and the grid's block bound (the kernel strides over the rest)
comptime TAILS_BLOCK = 128
comptime TAILS_MAX_BLOCKS = 65535


def _loop_method(dist: Int, family: Int, k: Int, draws: Bool) -> Int:
    """(compile time) `family_method`; without `draws`, -1 for the quantile family's two methods that only the summaries name
    (ST_AFFINE, ST_RVS)."""
    var m = family_method(dist, family, k)
    return -1 if not draws and (m == ST_AFFINE or m == ST_RVS) else m


def host_dist_family[T: LawTable, DIST: Int, FAMILY: Int, DRAWS: Bool = True](aa: Int, method: Int):
    """Method `method` of family FAMILY of distribution DIST (of the table T) over the plan's n elements, chunked across the host's cores.
    DRAWS False (lane w828; core/seam_dists.mojo OBJECT_LOOPS_DRAW): the loop holds no ST_AFFINE and no ST_RVS."""
    var plan = request_words(aa, 0)
    var o0 = request_words(aa, 1)
    var o1 = request_words(aa, 2)
    var o2 = request_words(aa, 3)
    var o3 = request_words(aa, 4)
    var o4 = request_words(aa, 5)
    var o5 = request_words(aa, 6)
    var dst = request_words(aa, 7)
    var n = Int(plan[unsafe_offset=TP_N])
    if n <= 0:
        return
    # (lane w808) an element of a law whose tail is an integral is hundreds to thousands of the others' terms
    comptime CHUNK = 4 if DIST >= ST_LAWS_LAST else TAILS_HOST_CHUNK
    var chunks = (n + CHUNK - 1) // CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm o5, imm dst, imm n, imm method}:
        var lo = c * CHUNK
        var hi = min(lo + CHUNK, n)
        comptime for k in range(TF_METHODS):
            comptime M = _loop_method(DIST, FAMILY, k, DRAWS)
            comptime if M >= 0:
                if method == M:
                    for i in range(lo, hi):  # one chunk's elements, each independent
                        dist_method_element[T, DIST, M](plan, i, o0, o1, o2, o3, o4, o5, dst)

    host_parallelize(one, chunks, n * TAILS_WORK_PER_ELEMENT * (TAILS_HOST_CHUNK // CHUNK))


def k_dist_family[T: LawTable, DIST: Int, FAMILY: Int, DRAWS: Bool](
    plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP, dst: TailsP, n: Int64, method: Int64):
    """One element per thread, grid-stride: `dist_method_element` of distribution DIST and the family's method `method`, which
    the thread compares once, before its elements. DRAWS: `host_dist_family`'s."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    comptime for k in range(TF_METHODS):
        comptime M = _loop_method(DIST, FAMILY, k, DRAWS)
        comptime if M >= 0:
            if Int(method) == M:
                while i < Int(n):
                    dist_method_element[T, DIST, M](plan, i, o0, o1, o2, o3, o4, o5, dst)
                    i += stride


trait RangeTeam:
    """How a range of the laws launches studentized_range's few elements, a block's threads together (lane w810): a word of the tail
    table's device entry (core/special_tails_device.mojo). The last range's is core/special_tails_range.mojo's."""
    #: the elements up to which it does; 0: the range has no such law
    comptime ELEMENTS: Int

    @staticmethod
    def launch[FAMILY: Int](ctx: DeviceContext, plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                            dst: TailsP, n: Int, method: Int) raises: ...


struct NoTeam(RangeTeam):
    """A range without studentized_range: nothing to launch, and nobody asks."""
    comptime ELEMENTS = 0

    @staticmethod
    def launch[FAMILY: Int](ctx: DeviceContext, plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                            dst: TailsP, n: Int, method: Int) raises:
        raise Error("RuntimeError: mojolearn.special tails (device): this range of the laws has no team's launch")


def launch_dist_family[T: LawTable, DIST: Int, FAMILY: Int, DRAWS: Bool = True](
    ctx: DeviceContext, plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP, dst: TailsP,
    n: Int, method: Int) raises:
    """The one launch of a distribution's family over n elements in device memory: the tail table's calls and the distribution
    objects' steps (core/dist_law_device.mojo). The caller holds the buffers to its wait. DRAWS: `host_dist_family`'s."""
    ctx.enqueue_function[k_dist_family[T, DIST, FAMILY, DRAWS]](
        plan, o0, o1, o2, o3, o4, o5, dst, Int64(n), Int64(method),
        grid_dim=max(1, min(TAILS_MAX_BLOCKS, (n + TAILS_BLOCK - 1) // TAILS_BLOCK)), block_dim=TAILS_BLOCK,
    )
