# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stochastic solvers on the host column: the paths split over the host's workers in contiguous ranges, each path run by
the device's own bodies (sde/solve_body.mojo) in one workspace a task. Which worker runs a path changes no word."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from sde.brownian import bm_query, bm_query_words
from pkpd.width_steps import WPtr
from sde.call import SdeCallOf, sde_ints
from sde.solve_body import sd_pull_path, sd_solve, sd_words
from sde.words import (
    IPtr, IS_FLOOR, IS_REJECTED, IS_STATE, IS_TAKEN, SD_DONE, SD_FAILED, SD_FULL, SD_PULLED, SD_RUNNING, SP_D, SP_K,
    SP_KEEP, SP_M, SP_NT, SP_PATHS, path_ints, tick_ints,
)


@always_inline
def _f[W: DType = DType.float32](address: Int) -> WPtr[W]:
    return WPtr[W](unsafe_from_address=address)


@always_inline
def _i(address: Int) -> IPtr:
    return IPtr(unsafe_from_address=address)


def sde_run_host[W: DType, //, KEEPS: Bool](mut call: SdeCallOf[W], work: Int, pulls: Bool) raises:
    """Every path forward and, `pulls`, its gradient. `work`: one path's scalar operations (sde/sde_entry.mojo). KEEPS: `sd_solve`'s; True
    where `pulls` is."""
    var ints = sde_ints(call.p)
    var paths = call.p[SP_PATHS]
    var d = call.p[SP_D]
    var k = call.p[SP_K]
    var keep = call.p[SP_KEEP]
    var spec = Int(ints.unsafe_ptr())
    var prm = Int(call.c.unsafe_ptr())
    var words = sd_words[W](_i(spec))
    var spare = List[Scalar[W]](unsafe_uninit_length=call.answer_words() if call.ys == 0 else 1)  # (written before it is read)
    var ys = call.ys if call.ys != 0 else Int(spare.unsafe_ptr())
    var tasks = host_predict_task_count_work(paths, paths * max(work, 1))
    var chunk = ceildiv(paths, tasks)
    var y0 = call.y0
    var given = call.given
    var y0_bar = call.y0_bar
    var args_bar = call.args_bar
    var taken = Int(call.taken.unsafe_ptr())
    var rejected = Int(call.rejected.unsafe_ptr())
    var floor = Int(call.floor.unsafe_ptr())
    var failed = Int(call.failed.unsafe_ptr())

    def task(u: Int) {imm spec, imm prm, imm words, imm ys, imm y0, imm given, imm y0_bar, imm args_bar, imm taken, imm rejected,
                      imm floor, imm failed, imm paths, imm d, imm k, imm keep, imm chunk, imm pulls}:
        var ws = List[Scalar[W]](unsafe_uninit_length=words)
        var iw = List[Int32](length=path_ints[W](), fill=Int32(0))
        var kept = List[Int32](unsafe_uninit_length=max(keep * tick_ints[W](), 1))
        var wp = _f[W](Int(ws.unsafe_ptr()))
        var ip = _i(Int(iw.unsafe_ptr()))
        var kp = _i(Int(kept.unsafe_ptr()))
        for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
            sd_solve[False, W, KEEPS](_f[W](y0).unsafe_offset(path * d), _f[W](prm), _i(spec), wp, ip, kp, _f[W](ys), path, True)
            while Int(ip[unsafe_offset=IS_STATE]) == SD_RUNNING:  # driver-loop: over one path's launches
                sd_solve[False, W, KEEPS](_f[W](y0).unsafe_offset(path * d), _f[W](prm), _i(spec), wp, ip, kp, _f[W](ys), path, False)
            var state = Int(ip[unsafe_offset=IS_STATE])
            _i(taken)[unsafe_offset=path] = ip[unsafe_offset=IS_TAKEN]
            _i(rejected)[unsafe_offset=path] = ip[unsafe_offset=IS_REJECTED]
            _i(floor)[unsafe_offset=path] = ip[unsafe_offset=IS_FLOOR]
            _i(failed)[unsafe_offset=path] = Int32(0 if state == SD_DONE else 1)
            if not pulls:
                continue
            var start = True
            while start or Int(ip[unsafe_offset=IS_STATE]) != SD_PULLED:  # driver-loop: over one path's launches
                sd_pull_path[False, W](_f[W](prm), _i(spec), wp, ip, kp, _f[W](given), _f[W](y0_bar).unsafe_offset(path * d),
                                       _f[W](args_bar).unsafe_offset(path * k), path, start)
                start = False
        _ = ws^
        _ = iw^
        _ = kept^

    host_parallelize(task, tasks)
    _ = len(ints)
    _ = len(spare)
    _ = len(call.c)
    _ = len(call.taken)
    _ = len(call.rejected)
    _ = len(call.floor)
    _ = len(call.failed)


def bm_run_host[W: DType, //](call: SdeCallOf[W], w_all: Int, u_all: Int) raises:
    """sde.brownian_interval: a path a turn."""
    var ints = sde_ints(call.p)
    var paths = call.p[SP_PATHS]
    var m = call.p[SP_M]
    var asked = call.p[SP_NT]
    var spec = Int(ints.unsafe_ptr())
    var prm = Int(call.c.unsafe_ptr())
    # (an interval: up to two pieces a level, each split two normals a channel of about 100 operations)
    var tasks = host_predict_task_count_work(paths, paths * asked * m * 4800)
    var chunk = ceildiv(paths, tasks)

    def task(u: Int) {imm spec, imm prm, imm w_all, imm u_all, imm paths, imm m, imm asked, imm chunk}:
        var ws = List[Scalar[W]](unsafe_uninit_length=bm_query_words[W](m))
        var iw = List[Int32](length=path_ints[W](), fill=Int32(0))
        for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
            bm_query[W](_f[W](prm), _i(spec), _f[W](Int(ws.unsafe_ptr())), _i(Int(iw.unsafe_ptr())), _f[W](w_all), _f[W](u_all), path, 0, asked)
        _ = ws^
        _ = iw^

    host_parallelize(task, tasks)
    _ = len(ints)
    _ = len(call.c)
