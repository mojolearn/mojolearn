# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The small dense problems of a Krylov-Schur restart (lane w740; spectral/krylov.mojo `eigs_solve`): linalg.schur's and
linalg.eig's own runs (decomposition/eig_general_run.mojo) on one matrix the solver holds as a list, on the column DEVICE
names. Once a restart. State: none."""
from std.memory import unsafe_memcpy
from core.fn_entry_kit import FnResult, FN_C64, FN_F32, FN_I64
from decomposition.eig_general_run import GeRun, ge_run_device, ge_run_host

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _field_words(fields: FnResult, name: String, count: Int) raises -> List[Float32]:
    """The first `count` float32 words of the field `name`."""
    for i in range(len(fields.fields)):  # small-loop(the run's answers: at most three)
        if fields.fields[i].name == name:
            var words = List[Float32](unsafe_uninit_length=max(count, 1))
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(words.unsafe_ptr())),
                          src=_U8P(unsafe_from_address=Int(fields.fields[i].data.unsafe_ptr())), count=4 * count)
            return words^
    raise Error("RuntimeError: mojolearn.sparse.linalg.eigs: the dense run answered no " + name)


def _run[DEVICE: Bool](run: GeRun, mut fields: FnResult) raises:
    comptime if DEVICE:
        ge_run_device(run, fields)
    else:
        ge_run_host(run, fields)


def krylov_schur[DEVICE: Bool](n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
    """h = z t z^T, t the real Schur form (n x n, row major)."""
    var run = GeRun()
    run.nb = 1
    run.n = n
    run.a = Int(h.unsafe_ptr())
    run.schur = True
    run.wantt = True
    run.wantz = True
    var names: List[String] = [String("T"), String("Z"), String("sdim")]
    var dtypes: List[Int] = [FN_F32, FN_F32, FN_I64]
    var fields = FnResult(names^, dtypes^)
    _run[DEVICE](run, fields)
    _ = len(h)  # read through its address above
    t = _field_words(fields, String("T"), n * n)
    z = _field_words(fields, String("Z"), n * n)


def krylov_eigen[DEVICE: Bool](n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
    """The n eigenvalues of t as (re, im) pairs and its unit right eigenvectors, n x n pairs, a column each."""
    var run = GeRun()
    run.nb = 1
    run.n = n
    run.a = Int(t.unsafe_ptr())
    run.eigen = True
    run.schur = True
    run.right = True
    run.wantt = True
    run.wantz = True
    var names: List[String] = [String("w"), String("vl"), String("vr")]
    var dtypes: List[Int] = [FN_C64, FN_C64, FN_C64]
    var fields = FnResult(names^, dtypes^)
    _run[DEVICE](run, fields)
    _ = len(t)  # read through its address above
    w = _field_words(fields, String("w"), 2 * n)
    if fields.dtypes[2] != FN_F32:
        v = _field_words(fields, String("vr"), 2 * n * n)
        return
    # every eigenvalue is real: the vectors came as real words
    var real = _field_words(fields, String("vr"), n * n)
    v = List[Float32](length=2 * n * n, fill=Float32(0.0))
    for i in range(n * n):  # small-loop(the wanted block's vectors)
        v[2 * i] = real[i]
