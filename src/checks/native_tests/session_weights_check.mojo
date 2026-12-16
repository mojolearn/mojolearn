# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Session.load_weights' records built in core (lane nn1b, 2026-12-07; autograd/session_weights_load.mojo), on the CPU
column, against the operation's definition (a load copies the source's values into the tensor; 'transpose' swaps its
two axes), never against this library's own output.

test_weights_checkpoint: a safetensors file written here (one F32 (2, 3) tensor "w" and one F32 (2,) tensor "b"),
  loaded by `weights_checkpoint_load` into a (2, 3) tensor as is, into a (3, 2) tensor transposed and into a (1, 2)
  tensor (a (n,) source fills a (1, n) tensor): each downloaded tensor holds the file's values exactly.
test_weights_named_arrays: the C form of Python's mapping (`session_weights_named_arrays`: a named array block and the
  names' TEXTS items "<handle>\\x1f<name>[\\x1ftranspose]"): the same values exactly.
test_weights_refusals: the door's words for a missing tensor, a third item that is not 'transpose', source 'numpy'.

Fault injection (tools/identity_lanes/native_faults.checks, lane nn1b's arm): autograd/sabotage/nn1b_weights_offset.patch
starts a checkpoint record one element late, so the loaded tensors FAIL the file's values.
Serial by nature: one small session and one small file.
"""
from std.memory import UnsafePointer
from std.os import remove
from std.testing import TestSuite, assert_true
from core.cast_in import CastIn
from core.member_abi import MEMBER_F32
from sequence.exec import HostExec
from sequence.ops import FP
from autograd.rankn import ShapeN
from autograd.ops_api import OpsSession, ops_session, ops_session_open, ops_session_close, OPS_HOST
from autograd.session_weights_load import weights_checkpoint_load, session_weights_named_arrays

comptime _PATH = "session_weights_check.safetensors"


def _upload(mut s: OpsSession[HostExec], rows: Int, cols: Int) raises -> Int:
    var zeros = List[Float32](length=rows * cols, fill=Float32(0))
    var h = s.upload_nd(CastIn.f32_c(Int(zeros.unsafe_ptr()), rows, cols), ShapeN.matrix(rows, cols), False)
    _ = len(zeros)
    return h


def _get(mut s: OpsSession[HostExec], h: Int, n: Int) raises -> List[Float32]:
    var got = List[Float32](length=n, fill=Float32(0))
    s.download(h, FP(unsafe_from_address=Int(got.unsafe_ptr())))
    return got^


def _write_file(w: List[Float32], b: List[Float32]) raises:
    var header = String('{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},'
                        + '"b":{"dtype":"F32","shape":[2],"data_offsets":[24,32]}}')
    var bytes = List[UInt8]()
    var n = header.byte_length()
    for k in range(8):  # small-loop(the header length's eight bytes)
        bytes.append(UInt8((n >> (8 * k)) & 0xff))
    for c in header.as_bytes():  # small-loop(the header's bytes)
        bytes.append(c)
    var values = w.copy()
    for k in range(len(b)):  # small-loop(two values)
        values.append(b[k])
    var raw = UnsafePointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    for k in range(4 * len(values)):  # small-loop(the data's 32 bytes)
        bytes.append(raw[k])
    _ = len(values)
    with open(_PATH, "w") as fh:
        fh.write_bytes(Span(bytes))


def test_weights_checkpoint() raises:
    var w: List[Float32] = [0.5, -1.0, 0.25, 2.0, -0.75, 0.125]
    var b: List[Float32] = [1.5, -3.0]
    _write_file(w, b)
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var s = ops_session[HostExec, OPS_HOST](sid)
    try:
        var as_is = _upload(s[], 2, 3)
        var flipped = _upload(s[], 3, 2)
        var bias = _upload(s[], 1, 2)
        var handles: List[Int] = [as_is, flipped, bias]
        var names: List[String] = [String("w"), String("w"), String("b")]
        var layouts: List[Int] = [2, 3, 2]
        _ = weights_checkpoint_load[HostExec, OPS_HOST](sid, String(_PATH), handles, names, layouts)
        var got = _get(s[], as_is, 6)
        for k in range(6):  # small-loop(six values)
            assert_true(got[k] == w[k], "w as is [" + String(k) + "]: " + String(got[k]) + " against " + String(w[k]))
        var t = _get(s[], flipped, 6)
        for r in range(3):  # small-loop(three rows)
            for c in range(2):  # small-loop(two columns)
                assert_true(t[r * 2 + c] == w[c * 3 + r], "w transposed [" + String(r) + "][" + String(c) + "]")
        var gb = _get(s[], bias, 2)
        assert_true(gb[0] == b[0] and gb[1] == b[1], "b into (1, 2)")
    except error:
        ops_session_close[HostExec, OPS_HOST](sid)
        remove(_PATH)
        raise error^
    ops_session_close[HostExec, OPS_HOST](sid)
    remove(_PATH)


def test_weights_named_arrays() raises:
    var src: List[Float32] = [0.5, -1.0, 0.25, 2.0, -0.75, 0.125]
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var s = ops_session[HostExec, OPS_HOST](sid)
    try:
        var h = _upload(s[], 2, 3)
        var key = String("fc.weight")
        var key_bytes = List[UInt8]()
        for c in key.as_bytes():  # small-loop(one key's bytes)
            key_bytes.append(c)
        key_bytes.append(0)
        var keys: List[Int] = [Int(key_bytes.unsafe_ptr())]
        var arrays: List[Int] = [Int(src.unsafe_ptr())]
        var ranks: List[Int64] = [2]
        var extents: List[Int64] = [3, 2]
        var shapes: List[Int] = [Int(extents.unsafe_ptr())]
        var dtypes: List[Int64] = [Int64(MEMBER_F32)]
        var items: List[String] = [String(h) + "\x1ffc.weight\x1ftranspose"]
        _ = session_weights_named_arrays[HostExec, OPS_HOST](sid, String(""), items, Int(arrays.unsafe_ptr()), 1,
            Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), Int(keys.unsafe_ptr()))
        # lane native-fix (2026-12-08): the block's lists named after the call reads them by address (their last
        # named use was `Int(...unsafe_ptr())`: the key table was freed: 'a tensor name must be a string' at
        # de88929710)
        _ = len(keys)
        _ = len(arrays)
        _ = len(ranks)
        _ = len(shapes)
        _ = len(dtypes)
        var got = _get(s[], h, 6)
        for r in range(2):  # small-loop(two rows)
            for c in range(3):  # small-loop(three columns)
                assert_true(got[r * 3 + c] == src[c * 2 + r], "named transposed [" + String(r) + "][" + String(c) + "]")
        _ = len(key_bytes)
        _ = len(src)
        _ = len(extents)
    except error:
        ops_session_close[HostExec, OPS_HOST](sid)
        raise error^
    ops_session_close[HostExec, OPS_HOST](sid)


def _refused(words: String, source: String, item: String) raises:
    var src: List[Float32] = [1.0, 2.0]
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var refused = False
    try:
        var key_bytes: List[UInt8] = [97, 0]  # "a"
        var keys: List[Int] = [Int(key_bytes.unsafe_ptr())]
        var arrays: List[Int] = [Int(src.unsafe_ptr())]
        var ranks: List[Int64] = [1]
        var extents: List[Int64] = [2]
        var shapes: List[Int] = [Int(extents.unsafe_ptr())]
        var dtypes: List[Int64] = [Int64(MEMBER_F32)]
        var items: List[String] = [item]
        _ = session_weights_named_arrays[HostExec, OPS_HOST](sid, source, items, Int(arrays.unsafe_ptr()), 1,
            Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), Int(keys.unsafe_ptr()))
        _ = len(keys)  # lane native-fix: the block's lists outlive the call that reads them by address
        _ = len(arrays)
        _ = len(ranks)
        _ = len(shapes)
        _ = len(dtypes)
        _ = len(key_bytes)
        _ = len(extents)
    except error:
        refused = String(error).find(words) >= 0
        assert_true(refused, "refused in other words: " + String(error) + " (wanted: " + words + ")")
    ops_session_close[HostExec, OPS_HOST](sid)
    _ = len(src)
    assert_true(refused, "not refused: " + words)


def test_weights_refusals() raises:
    _refused("ValueError: load_weights source has no tensor 'b'", String(""), String("1\x1fb"))
    _refused("ValueError: the third item of a names entry must be 'transpose'", String(""), String("1\x1fa\x1fflip"))
    _refused("ValueError: source must be 'torch' or 'safetensors'", String("numpy"), String("1\x1fa"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
