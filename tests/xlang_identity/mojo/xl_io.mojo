# SPDX-License-Identifier: Apache-2.0
"""The Mojo runner's file helpers (lane xlang-identity): read the cases' little-endian inputs, write an output's
row-major bytes in the case's dtype, write a case's status. Imported by run_cases.mojo and cases_generated.mojo (built
with -I . -I tests/xlang_identity/mojo). A test tool, not product code: small loops over a few thousand values."""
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


def _encode(values: List[Float64], dtype: String) raises -> List[UInt8]:
    """The values (the core's, widened to Float64: exact for every element type the cases use) as dtype's bytes."""
    var b = List[UInt8](capacity=len(values) * 8)
    for i in range(len(values)):  # small-loop(output values)
        var v = values[i]
        if dtype == "F32":
            _append32(b, bitcast[DType.uint32](v.cast[DType.float32]()))
        elif dtype == "F64":
            _append64(b, bitcast[DType.uint64](v))
        elif dtype == "I32":
            _append32(b, bitcast[DType.uint32](v.cast[DType.int32]()))
        elif dtype == "I64":
            _append64(b, bitcast[DType.uint64](v.cast[DType.int64]()))
        else:
            raise Error("xlang mojo: no dtype " + dtype)
    return b^


def _write(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))
    _ = bytes


def put(outdir: String, cid: String, name: String, values: List[Float32], dtype: String) raises:
    var wide = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(output values)
        wide.append(values[i].cast[DType.float64]())
    _write(outdir + "/" + cid + "." + name + ".bin", _encode(wide, dtype))


def put(outdir: String, cid: String, name: String, values: List[Float64], dtype: String) raises:
    _write(outdir + "/" + cid + "." + name + ".bin", _encode(values, dtype))


def put(outdir: String, cid: String, name: String, values: List[Int32], dtype: String) raises:
    var wide = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(output values)
        wide.append(values[i].cast[DType.float64]())
    _write(outdir + "/" + cid + "." + name + ".bin", _encode(wide, dtype))


def write_status(outdir: String, cid: String, text: String) raises:
    with open(outdir + "/" + cid + ".status", "w") as fh:
        fh.write(text)
