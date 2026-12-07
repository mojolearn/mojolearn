# SPDX-License-Identifier: Apache-2.0
"""The Mojo runner's file helpers (lane xlang-identity): read the cases' little-endian inputs, write an output's
row-major words exactly as the core answered them (refused when their type is not the case's dtype), write a case's
status. Imported by run_cases.mojo and cases_generated.mojo (built with -I . -I tests/xlang_identity/mojo). A test tool, not product code: small loops over a few thousand values."""
from std.memory import bitcast


def read_bytes(path: String) raises -> List[UInt8]:
    var raw = List[UInt8]()
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        for k in range(len(body)):  # small-loop(file bytes)
            raw.append(body[k])
    return raw^


def _word32(b: List[UInt8], k: Int) -> UInt32:
    return (
        b[k].cast[DType.uint32]()
        | (b[k + 1].cast[DType.uint32]() << 8)
        | (b[k + 2].cast[DType.uint32]() << 16)
        | (b[k + 3].cast[DType.uint32]() << 24)
    )


def read_f32(path: String) raises -> List[Float32]:
    var b = read_bytes(path)
    var values = List[Float32](capacity=len(b) // 4)
    for i in range(len(b) // 4):  # small-loop(input values)
        values.append(bitcast[DType.float32](_word32(b, 4 * i)))
    return values^


def read_i32(path: String) raises -> List[Int32]:
    var b = read_bytes(path)
    var values = List[Int32](capacity=len(b) // 4)
    for i in range(len(b) // 4):  # small-loop(input values)
        values.append(bitcast[DType.int32](_word32(b, 4 * i)))
    return values^


def _append32(mut b: List[UInt8], u: UInt32):
    for k in range(4):  # small-loop(bytes of a word)
        b.append(((u >> UInt32(8 * k)) & 0xFF).cast[DType.uint8]())


def _append64(mut b: List[UInt8], u: UInt64):
    for k in range(8):  # small-loop(bytes of a word)
        b.append(((u >> UInt64(8 * k)) & 0xFF).cast[DType.uint8]())


def _write(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))
    _ = bytes


def _same_dtype(cid: String, name: String, returned: String, dtype: String) raises:
    """The element type the generated method returns must BE the case's dtype: the words are written as the core
    answered them, never through another type (a float32 widened and narrowed back, a float read as an integer)."""
    if returned != dtype:
        raise Error(
            "xlang mojo: " + cid + "." + name + ": the Mojo method returns " + returned + ", cases.json says " + dtype
        )


# put: an output's own words, little-endian, in the order the core wrote them (row-major), one overload per element
# type the generated Mojo methods return.
def put(outdir: String, cid: String, name: String, values: List[Float32], dtype: String) raises:
    _same_dtype(cid, name, "F32", dtype)
    var b = List[UInt8](capacity=len(values) * 4)
    for i in range(len(values)):  # small-loop(output values)
        _append32(b, bitcast[DType.uint32](values[i]))
    _write(outdir + "/" + cid + "." + name + ".bin", b)


def put(outdir: String, cid: String, name: String, values: List[Float64], dtype: String) raises:
    _same_dtype(cid, name, "F64", dtype)
    var b = List[UInt8](capacity=len(values) * 8)
    for i in range(len(values)):  # small-loop(output values)
        _append64(b, bitcast[DType.uint64](values[i]))
    _write(outdir + "/" + cid + "." + name + ".bin", b)


def put(outdir: String, cid: String, name: String, values: List[Int32], dtype: String) raises:
    _same_dtype(cid, name, "I32", dtype)
    var b = List[UInt8](capacity=len(values) * 4)
    for i in range(len(values)):  # small-loop(output values)
        _append32(b, bitcast[DType.uint32](values[i]))
    _write(outdir + "/" + cid + "." + name + ".bin", b)


def put(outdir: String, cid: String, name: String, values: List[Int64], dtype: String) raises:
    _same_dtype(cid, name, "I64", dtype)
    var b = List[UInt8](capacity=len(values) * 8)
    for i in range(len(values)):  # small-loop(output values)
        _append64(b, bitcast[DType.uint64](values[i]))
    _write(outdir + "/" + cid + "." + name + ".bin", b)


def write_status(outdir: String, cid: String, text: String) raises:
    with open(outdir + "/" + cid + ".status", "w") as fh:
        fh.write(text)
