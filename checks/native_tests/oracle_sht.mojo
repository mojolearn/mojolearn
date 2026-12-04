# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The spherical harmonic transforms against their pinned torch-harmonics fixtures (lane oracle-G3b, 2026-12-04).

`fft.RealSHT`, `fft.InverseRealSHT`, `fft.RealVectorSHT` and `fft.InverseRealVectorSHT` each have one file under
checks/oracle_fixtures/sht/ (written once, offline, by tools/oracle/gen_sht.py from torch-harmonics; the file names
the reference and its version). A case gives the object's resolved words (nlat, nlon, lmax, mmax, grid, norm,
csphase) and the call's input; this check builds the table the constructor builds (x_fft/sht_plan.mojo `sht_table`
/ `vsht_table`, bindings/x_fft_door.mojo `x_fft_sht_make`), the program words the call builds (the forward scale
2 pi / nlon formed in float64 and rounded once, as the door forms it), runs them on the host column
(x_fft/host/fft_host.mojo `fft_run_host`, the RUN of device="cpu") and compares. Complex values are interleaved
(re, im) float32 words, the door's `pairs=True` layout. The files are independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_sht.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_fft.fft_plan import FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_OP_VSHT_FORWARD, FFT_OP_VSHT_INVERSE, fft_program_read
from x_fft.host.fft_host import fft_run_host
from x_fft.sht_plan import sht_table, vsht_table

comptime SHT_ORACLE_FILES = 4


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var nlat = c.word("NLAT", 0)
    var nlon = c.word("NLON", 0)
    var lmax = c.word("LMAX", 0)
    var mmax = c.word("MMAX", 0)
    var grid = c.word("GRID", 0)
    var norm = c.word("NORM", 0)
    var csphase = c.word("CSPHASE", 1) != 0
    var batch = c.word("BATCH", 1)
    var op: Int
    var vector = c.op == "VSHT_FORWARD" or c.op == "VSHT_INVERSE"
    var inverse = c.op == "SHT_INVERSE" or c.op == "VSHT_INVERSE"
    if c.op == "SHT_FORWARD":
        op = FFT_OP_SHT_FORWARD
    elif c.op == "SHT_INVERSE":
        op = FFT_OP_SHT_INVERSE
    elif c.op == "VSHT_FORWARD":
        op = FFT_OP_VSHT_FORWARD
    elif c.op == "VSHT_INVERSE":
        op = FFT_OP_VSHT_INVERSE
    else:
        raise Error("unknown sht operation " + c.op)
    var table: List[Float32]
    if vector:
        table = vsht_table(nlat, lmax, mmax, grid, norm, csphase, inverse)
    else:
        table = sht_table(nlat, lmax, mmax, grid, norm, csphase, inverse)
    var planes = 2 if vector else 1
    var out_count = batch * planes * (nlat * nlon if inverse else 2 * lmax * mmax)
    var scale = Float32(1)
    if not inverse:
        scale = Float32(Float64(6.283185307179586) / Float64(nlon))
    var x = c.ins[0].words.copy()
    var out = List[Float32](length=out_count, fill=Float32(-7))
    var words: List[Int64] = [Int64(op), Int64(Int(x.unsafe_ptr())), Int64(Int(out.unsafe_ptr())),
                              Int64(Int(table.unsafe_ptr())), Int64(batch), Int64(nlat), Int64(nlon), Int64(lmax),
                              Int64(mmax), Int64(Int(bitcast[DType.uint32](scale))), 0]
    fft_run_host(fft_program_read(Int(words.unsafe_ptr()), len(words)))
    _ = len(words)
    _ = len(x)
    _ = len(table)
    var results = List[List[Float64]]()
    results.append(widen(out))
    return results^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _sht_file(unit: Int) raises:
    var paths = oracle_index("sht")
    var fx = oracle_read(paths[unit], "sht")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_sht_oracle() raises:
    var n = len(oracle_index("sht"))
    require(n == SHT_ORACLE_FILES, "checks/oracle_fixtures/sht/INDEX lists " + String(n) + " files, expected "
            + String(SHT_ORACLE_FILES))
    check_cases("sht oracle", n, _sht_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
