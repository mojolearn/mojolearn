# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The safetensors reader in core (lane LM3, 2026-12-07): transformer/safetensors_core.mojo, the C library's
models.SafetensorsFile / models.Checkpoint / models.safetensors.TensorInfo, on a light file the check writes itself
(four tensors, 24 data bytes; the bytes below are the safetensors layout: an 8-byte little-endian header length, the
JSON header, the data section):

  a  F32  [2]    1.0, -2.0                read as stored
  b  F16  [2]    0x3C00, 0xC000           widened exactly: 1.0, -2.0
  c  BF16 [1, 2] 0x3F80, 0x3F00           widened: 1.0, 0.5; with bf16="bits" its uint16 bits (dtype BF16)
  d  I64  [1]    7                        read as stored

Cases: 0 the records in header order (`__metadata__` popped, kept); 1 a; 2 b; 3 c widened; 4 c as bits; 5 d;
6 an unknown name (the door's KeyError words); 7 a Checkpoint over the directory holding model.safetensors (the
door's single-file branch), its names and a read; 8 a sharded directory (model.safetensors.index.json naming two
shards); 9 an index entry naming a shard that does not hold it (the door's words). The cases are independent (each
writes its own files) and run across the host cores.
"""
from std.os import getenv
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from tokenizer.lm_corpus_files_run import corpus_run_write_bytes, corpus_run_mkdirs
from tokenizer.encoding import string_bytes
from transformer.safetensors_core import (
    StFile, StTensor, StCheckpoint, ST_F32, ST_I64, ST_BF16, st_file_open, st_file_read, st_checkpoint_open,
    st_checkpoint_index, st_checkpoint_read,
)


comptime SAFETENSORS_CASES = 10

comptime _HEADER = ('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
                    '"b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},'
                    '"c":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]},'
                    '"d":{"dtype":"I64","shape":[1],"data_offsets":[16,24]},'
                    '"__metadata__":{"format":"pt"}}')


def _file_bytes(header: String, data: List[UInt8]) -> List[UInt8]:
    var h = string_bytes(header)
    var out = List[UInt8]()
    var n = len(h)
    for i in range(8):  # small-loop(the 8-byte little-endian header length)
        out.append(UInt8((n >> (8 * i)) & 255))
    out.extend(h^)
    for i in range(len(data)):  # small-loop(the data section's bytes)
        out.append(data[i])
    return out^


def _data() -> List[UInt8]:
    var d: List[UInt8] = [0, 0, 128, 63, 0, 0, 0, 192,  # a: 1.0f, -2.0f
                          0, 60, 0, 192,                 # b: f16 1.0, -2.0
                          128, 63, 0, 63,                # c: bf16 1.0, 0.5
                          7, 0, 0, 0, 0, 0, 0, 0]        # d: 7
    return d^


def _dir(unit: Int) raises -> String:
    var base = getenv("TMPDIR", "/tmp")
    var path = base + "/mojolearn-safetensors-core-" + String(unit)
    corpus_run_mkdirs(path)
    return path^


def _f32(t: StTensor, i: Int) -> Float32:
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(t.data.unsafe_ptr()))
    return p[i]


def run_case(index: Int) raises:
    var label = "safetensors case " + String(index)
    var dir = _dir(index)
    var single = dir + "/model.safetensors"
    corpus_run_write_bytes(single, _file_bytes(_HEADER, _data()))
    if index == 0:
        var f = st_file_open(single)
        require(len(f.infos) == 4, label + ": " + String(len(f.infos)) + " records, want 4")
        require(f.infos[0].name == "a" and f.infos[3].name == "d", label + ": records out of header order")
        require(f.metadata.byte_length() > 0, label + ": __metadata__ not kept")
        require(f.infos[2].count == 2 and f.infos[2].nbytes() == 4, label + ": c's count / nbytes")
        return
    if index <= 5:
        var f = st_file_open(single)
        if index == 1:
            var t = st_file_read(f, "a", "widen")
            require(t.dtype == ST_F32 and _f32(t, 0) == 1.0 and _f32(t, 1) == -2.0, label + ": a")
        elif index == 2:
            var t = st_file_read(f, "b", "widen")
            require(t.dtype == ST_F32 and _f32(t, 0) == 1.0 and _f32(t, 1) == -2.0, label + ": b widened")
        elif index == 3:
            var t = st_file_read(f, "c", "widen")
            require(t.dtype == ST_F32 and _f32(t, 0) == 1.0 and _f32(t, 1) == 0.5, label + ": c widened")
            require(len(t.shape) == 2 and t.shape[0] == 1 and t.shape[1] == 2, label + ": c's shape")
        elif index == 4:
            var t = st_file_read(f, "c", "bits")
            require(t.dtype == ST_BF16 and len(t.data) == 4 and t.data[0] == 128 and t.data[1] == 63, label + ": c bits")
        else:
            var t = st_file_read(f, "d", "widen")
            var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(t.data.unsafe_ptr()))
            require(t.dtype == ST_I64 and p[0] == 7, label + ": d")
            # lane native-fix (2026-12-08): the tensor named after the read through `p` (freed at its last named use,
            # `t.dtype`, before p[0] was read: cases 5 and 8 at de88929710)
            _ = len(t.data)
        return
    if index == 6:
        var f = st_file_open(single)
        var got = String("<no refusal>")
        try:
            _ = st_file_read(f, "e", "widen")
        except error:
            got = String(error)
        require(got == "KeyError: safetensors holds no tensor e", label + ": '" + got + "'")
        return
    if index == 7:
        var ck = st_checkpoint_open(dir)
        st_checkpoint_index(ck)
        require(len(ck.names) == 4, label + ": " + String(len(ck.names)) + " names")
        var t = st_checkpoint_read(ck, "b", "widen")
        require(_f32(t, 1) == -2.0, label + ": b through the checkpoint")
        return
    # 8, 9: a sharded checkpoint (the single file removed from view by a second directory)
    var sharded = dir + "/sharded"
    corpus_run_mkdirs(sharded)
    var one: List[UInt8] = [0, 0, 128, 63, 0, 0, 0, 192]
    var two: List[UInt8] = [7, 0, 0, 0, 0, 0, 0, 0]
    corpus_run_write_bytes(sharded + "/model-00001-of-00002.safetensors",
                           _file_bytes('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}', one))
    corpus_run_write_bytes(sharded + "/model-00002-of-00002.safetensors",
                           _file_bytes('{"d":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}', two))
    var wrong = index == 9
    var index_text = String('{"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors", "d": "')
    index_text += "model-00001-of-00002.safetensors" if wrong else "model-00002-of-00002.safetensors"
    index_text += '"}}'
    corpus_run_write_bytes(sharded + "/model.safetensors.index.json", string_bytes(index_text))
    var ck = st_checkpoint_open(sharded)
    if wrong:
        var got = String("<no refusal>")
        try:
            st_checkpoint_index(ck)
        except error:
            got = String(error)
        require(got == "safetensors: index maps d to a shard that does not hold it", label + ": '" + got + "'")
        return
    var t = st_checkpoint_read(ck, "d", "widen")
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(t.data.unsafe_ptr()))
    require(p[0] == 7 and len(ck.paths) == 2, label + ": d through the shards")
    _ = len(t.data)  # lane native-fix: named after the read through `p`


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_safetensors_core() raises:
    check_cases("safetensors_core", SAFETENSORS_CASES, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
