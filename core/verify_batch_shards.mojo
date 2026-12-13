# SPDX-License-Identifier: Apache-2.0
"""THE LIGHT BATCH-SHARD FIXTURE of the core verify (lane nn1b, 2026-12-07; AGENTS.md "Verification has light
fixtures"). A BatchSource reads a directory of batch shards on disk (autograd/batch_source.mojo FORMAT
`mojolearn-batch-shards v1`: index.txt and plain NumPy .npy files), which no conformance fixture holds; its verify
lane (core/verify_types.mojo VerifyLane.shards) gets one written here, once per lane run, into a directory of its own
under the temporary directory:

    index.txt          `mojolearn-batch-shards v1`, then `shard s0`
    s0.steps.npy       float32 (9, 2): the records' steps back to back, element k = (k % 7 - 3) / 8
    s0.offsets.npy     int64 (5,): four records of 2, 3, 1 and 3 steps (a tamper run: the first record 3 steps, the
                       second 2: the same total, other lengths, so the batch plan and the fingerprint move)
    s0.targets.npy     float32 (4, 1): record r's target r / 4

Four records, two features: a batch of two buckets two records of different lengths, which is what a BatchSource
plans. Written with integer arithmetic only (the same bytes on every column). The directory is the process id and
the lane's name, so two verify processes never share one; a later run of the same process rewrites it whole.
Serial by nature: four tiny files, once per lane run.
"""
from std.os import getenv, mkdir
from std.os.path import isdir
from std.ffi import c_int, external_call
from std.memory import UnsafePointer
from core.native_archive_npy_header import npy_header_v1

comptime _F32P = UnsafePointer[Float32, MutUntrackedOrigin]
comptime _I64P = UnsafePointer[Int64, MutUntrackedOrigin]


def _write(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _npy_f32(shape: List[Int], values: List[Float32]) raises -> List[UInt8]:
    var out = npy_header_v1(String("<f4"), False, shape)
    var at = len(out)
    out.resize(at + 4 * len(values), UInt8(0))
    var words = _F32P(unsafe_from_address=Int(out.unsafe_ptr()) + at)
    for k in range(len(values)):  # small-loop(a light fixture's values: tens)
        words[k] = values[k]
    return out^


def _npy_i64(shape: List[Int], values: List[Int64]) raises -> List[UInt8]:
    var out = npy_header_v1(String("<i8"), False, shape)
    var at = len(out)
    out.resize(at + 8 * len(values), UInt8(0))
    var words = _I64P(unsafe_from_address=Int(out.unsafe_ptr()) + at)
    for k in range(len(values)):  # small-loop(a light fixture's values: a handful)
        words[k] = values[k]
    return out^


def _safe(name: String) -> String:
    """The lane's name as a directory word (letters, digits, '_'; anything else '_')."""
    var out = String("")
    for b in name.as_bytes():  # small-loop(one lane name's bytes)
        var c = Int(b)
        if (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122):
            out += chr(c)
        else:
            out += "_"
    return out^


def _directory(lane: String, kind: String) raises -> String:
    """The lane's own fixture directory under the temporary directory (the process id, `kind`, the lane's name),
    made when absent."""
    var raw = getenv("TMPDIR", "/tmp")
    var end = raw.byte_length()
    var raw_bytes = raw.as_bytes()
    while end > 1 and raw_bytes[end - 1] == UInt8(ord("/")):  # small-loop(trailing slashes of one path)
        end -= 1
    var base = String(raw[byte=0:end])
    var pid = Int(external_call["getpid", c_int]())
    var directory = base + "/mojolearn-verify-" + kind + "-" + String(pid) + "-" + _safe(lane)
    if not isdir(directory):
        mkdir(directory, 0o700)
    return directory^


def _index(directory: String) raises:
    var index = String("mojolearn-batch-shards v1\nshard s0\n")
    var index_bytes = List[UInt8]()
    for b in index.as_bytes():  # small-loop(the index's bytes)
        index_bytes.append(b)
    _write(directory + "/index.txt", index_bytes)


def batch_source_rows_write(lane: String, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> String:
    """lane core-asks (VerifyLane.source_batch; genfix6's open row distributed.sequential_source): the lane fixture's
    FEATURE ROWS as a batch-shard directory: `rows` records of ONE step each (s0.steps.npy float32 (rows, cols) = X
    row-major, as given: a tamper run passes X with its first normal word bumped), s0.offsets.npy int64 0 .. rows,
    s0.targets.npy float32 (rows, 1) = y. A BatchSource on it with inputs ('steps',) gives a dense model the fixture's
    X and y in record order (a record of one step is a plain row: sequence/sequential_member.mojo `_fit_source` reads
    max_length 1 as (n, d)). Its directory. Serial by nature: three tiny files, once per lane run."""
    var directory = _directory(lane, String("rows"))
    var offsets = List[Int64](capacity=rows + 1)
    for r in range(rows + 1):  # small-loop(the fixture's rows: a dozen)
        offsets.append(Int64(r))
    var targets = List[Float32](capacity=rows)
    for r in range(rows):  # small-loop(the fixture's rows: a dozen)
        targets.append(y[r])
    var steps = List[Float32](capacity=rows * cols)
    for k in range(rows * cols):  # small-loop(the fixture's words: tens)
        steps.append(x[k])
    var steps_shape: List[Int] = [rows, cols]
    var offsets_shape: List[Int] = [rows + 1]
    var targets_shape: List[Int] = [rows, 1]
    _write(directory + "/s0.steps.npy", _npy_f32(steps_shape, steps))
    _write(directory + "/s0.offsets.npy", _npy_i64(offsets_shape, offsets))
    _write(directory + "/s0.targets.npy", _npy_f32(targets_shape, targets))
    _index(directory)
    return directory^


def batch_source_light_write(lane: String, tamper: Bool) raises -> String:
    """Write the light shard fixture (module note) for lane `lane`; its directory."""
    var directory = _directory(lane, String("shards"))
    var lengths: List[Int] = [2, 3, 1, 3]
    if tamper:
        lengths[0] = 3
        lengths[1] = 2
    var total = 0
    var offsets = List[Int64]()
    offsets.append(0)
    for r in range(len(lengths)):  # small-loop(the fixture's four records)
        total += lengths[r]
        offsets.append(Int64(total))
    var steps = List[Float32](capacity=total * 2)
    for k in range(total * 2):  # small-loop(the fixture's eighteen step values)
        steps.append(Float32((k % 7) - 3) / Float32(8.0))
    var targets = List[Float32]()
    for r in range(len(lengths)):  # small-loop(the fixture's four records)
        targets.append(Float32(r) / Float32(4.0))
    var steps_shape: List[Int] = [total, 2]
    var offsets_shape: List[Int] = [len(offsets)]
    var targets_shape: List[Int] = [len(lengths), 1]
    _write(directory + "/s0.steps.npy", _npy_f32(steps_shape, steps))
    _write(directory + "/s0.offsets.npy", _npy_i64(offsets_shape, offsets))
    _write(directory + "/s0.targets.npy", _npy_f32(targets_shape, targets))
    _index(directory)
    return directory^
