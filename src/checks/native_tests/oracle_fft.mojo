# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The FFT family against its pinned numpy.fft fixtures (lane oracle-G3, 2026-12-04).

`fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft`, `fftn`, `ifftn`, `rfftn`, `irfftn`, `fft2`, `ifft2`, `rfft2`, `irfft2`,
`fftfreq`, `rfftfreq`, `fftshift` and `ifftshift` each have one file under checks/oracle_fixtures/fft/ (written
once, offline, by tools/oracle/gen_fft.py from numpy.fft; the file names the reference and its version). A case
gives the input's float32 words and logical shape and the call's arguments as the door's words (gen_fft.py's
docstring); this check makes the door's decisions through the same typed functions the door calls
(x_fft/fft_door_plan.mojo `fft_plan_one_axis`, `fft_plan_many_axes`, `fft_freq_words`, `fft_shift_words`), runs
the program on the host column (x_fft/host/fft_host.mojo `fft_run_host`, the RUN of device="cpu"; the device
column runs the same bodies, x_fft/fft_body.mojo) and compares with the case's tolerance and reason. A refusal case
must raise the stated text. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_fft.mojo
"""
# oracle-invariant: mojolearn.fft
# (the module row of the snapshot stands for `fft.fft` itself, whose fixture is fft.oracle)
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_fft.fft_plan import fft_program_read
from x_fft.host.fft_host import fft_run_host
from x_fft.fft_door_plan import (
    FFT_DOOR_FFT, FFT_DOOR_IFFT, FFT_DOOR_RFFT, FFT_DOOR_IRFFT, FFT_DOOR_HFFT, FFT_DOOR_IHFFT, FFT_DOOR_FFTN,
    FFT_DOOR_IFFTN, FFT_DOOR_RFFTN, FFT_DOOR_IRFFTN, FFT_DOOR_FFT2, FFT_DOOR_IFFT2, FFT_DOOR_RFFT2, FFT_DOOR_IRFFT2,
    FFT_DOOR_FFTFREQ, FFT_DOOR_RFFTFREQ, FFT_DOOR_FFTSHIFT, FFT_DOOR_IFFTSHIFT, FftPlanWords, fft_plan_one_axis,
    fft_plan_many_axes, fft_freq_words, fft_shift_words,
)

#: One file per public function of the family that has a numpy.fft reference. The four spherical transforms are
#: checked against torch-harmonics in checks/native_tests/oracle_sht.mojo (lane oracle-G3b); x_fft_check.mojo
#: holds their closed forms and round trips.
comptime FFT_ORACLE_FILES = 18


def _op(name: String) raises -> Int:
    if name == "FFT_DOOR_FFT":
        return FFT_DOOR_FFT
    if name == "FFT_DOOR_IFFT":
        return FFT_DOOR_IFFT
    if name == "FFT_DOOR_RFFT":
        return FFT_DOOR_RFFT
    if name == "FFT_DOOR_IRFFT":
        return FFT_DOOR_IRFFT
    if name == "FFT_DOOR_HFFT":
        return FFT_DOOR_HFFT
    if name == "FFT_DOOR_IHFFT":
        return FFT_DOOR_IHFFT
    if name == "FFT_DOOR_FFTN":
        return FFT_DOOR_FFTN
    if name == "FFT_DOOR_IFFTN":
        return FFT_DOOR_IFFTN
    if name == "FFT_DOOR_RFFTN":
        return FFT_DOOR_RFFTN
    if name == "FFT_DOOR_IRFFTN":
        return FFT_DOOR_IRFFTN
    if name == "FFT_DOOR_FFT2":
        return FFT_DOOR_FFT2
    if name == "FFT_DOOR_IFFT2":
        return FFT_DOOR_IFFT2
    if name == "FFT_DOOR_RFFT2":
        return FFT_DOOR_RFFT2
    if name == "FFT_DOOR_IRFFT2":
        return FFT_DOOR_IRFFT2
    if name == "FFT_DOOR_FFTFREQ":
        return FFT_DOOR_FFTFREQ
    if name == "FFT_DOOR_RFFTFREQ":
        return FFT_DOOR_RFFTFREQ
    if name == "FFT_DOOR_FFTSHIFT":
        return FFT_DOOR_FFTSHIFT
    if name == "FFT_DOOR_IFFTSHIFT":
        return FFT_DOOR_IFFTSHIFT
    raise Error("unknown fft operation " + name)


def _dims(c: OracleCase) -> List[Int]:
    var dims = List[Int]()
    for i in range(c.word("RANK", 0)):  # small-loop(the input's axes)
        dims.append(c.word("DIM" + String(i), 0))
    return dims^


def _listed(c: OracleCase, count: String, prefix: String) -> List[Int]:
    var out = List[Int]()
    for i in range(c.word(count, 0)):  # small-loop(the call's s or axes)
        out.append(c.word(prefix + String(i), 0))
    return out^


def _product(dims: List[Int]) -> Int:
    var n = 1
    for i in range(len(dims)):  # small-loop(the result's axes)
        n *= dims[i]
    return n


def _run_words(mut words: List[Int64], input: List[Float32], count: Int) raises -> List[Float32]:
    """RUN of the program: the input and a fresh output of `count` float32 words at words 1 and 2."""
    var result = List[Float32](length=max(count, 1), fill=Float32(-7))
    words[1] = Int64(Int(input.unsafe_ptr()))
    words[2] = Int64(Int(result.unsafe_ptr()))
    fft_run_host(fft_program_read(Int(words.unsafe_ptr()), len(words)))
    _ = len(input)
    _ = len(words)
    return result^


def _run(c: OracleCase) raises -> List[Float32]:
    var op = _op(c.op)
    var input = c.ins[0].words.copy()
    if op == FFT_DOOR_FFTFREQ or op == FFT_DOOR_RFFTFREQ:
        var words = fft_freq_words(op, c.word("N", 0), c.real("D", 1.0))
        var count = Int(words[4])
        return _run_words(words, input, count)
    var real = c.word("REAL", 0) != 0
    var dims = _dims(c)
    if op == FFT_DOOR_FFTSHIFT or op == FFT_DOOR_IFFTSHIFT:
        # lane w649 (item 3): the words per element (1 a real float32, 2 a complex64 pair)
        var item_words = 1 if real else 2
        var words = fft_shift_words(op, item_words, dims, c.word("HAS_AXES", 0) != 0, _listed(c, "AXES_COUNT", "AX"))
        var count = len(input)
        return _run_words(words, input, count)
    var plan: FftPlanWords
    if op <= FFT_DOOR_IHFFT:
        plan = fft_plan_one_axis(op, real, dims, c.word("AXIS", -1), c.word("HAS_N", 0) != 0, c.word("N", 0),
                                 c.word("NORM", 0))
    else:
        plan = fft_plan_many_axes(op, real, dims, c.word("HAS_S", 0) != 0, _listed(c, "S_COUNT", "S"),
                                  c.word("HAS_AXES", 0) != 0, _listed(c, "AXES_COUNT", "AX"), c.word("NORM", 0))
    var out_real = plan.words[4] != 0
    var count = _product(plan.dims) * (1 if out_real else 2)
    var words = List[Int64]()
    swap(words, plan.words)
    return _run_words(words, input, count)


def _run_case(c: OracleCase) raises:
    var result = List[Float32]()
    try:
        result = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(result) != c.outs[0].count:
        raise Error(c.label() + ": the call gives " + String(len(result)) + " words, numpy "
                    + String(c.outs[0].count) + " (the result's shape differs)")
    oracle_check_out(c, 0, widen(result))


def _fft_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("fft")
    var fx = oracle_read(paths[unit], "fft")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a transform over its lines)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_fft_oracle() raises:
    var n = len(oracle_index("fft"))
    require(n == FFT_ORACLE_FILES, "src/checks/oracle_fixtures/fft/INDEX lists " + String(n) + " files, expected "
            + String(FFT_ORACLE_FILES) + " (one per public function)")
    check_cases("fft oracle", n, _fft_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
