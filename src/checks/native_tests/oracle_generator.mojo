# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.training.Generator` against its pinned reference fixture (lane oracle-G2b, 2026-12-04).

checks/oracle_fixtures/generator/Generator.oracle (written once, offline, by tools/oracle/gen_generator.py: Random123
Philox4x32-10 under the documented layout, Box-Muller in float64, torch's initializer formulas). A draw case calls
what the door's RUN (`generator_draw_run`: `generator_index_check`, then the entry) calls on the host image
(`neural_rng_host_into`, the host binding's primitive operation 6 over
`neural_rng_host`); a scale case the RUN's float64 initializer functions (core/generator_draw_run.mojo); a stream
case `generator_stream_next`. The cases are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_generator.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from training.mojolearn_training_host_impl import neural_rng_host_into
from training.generator_draw_run import (
    generator_kaiming_uniform_bound, generator_xavier_scale, generator_kaiming_normal_std, generator_stream_next,
    generator_index_check, generator_gain, generator_sqrt, GENERATOR_NL_LEAKY_RELU, GENERATOR_NL_RELU,
)

comptime GENERATOR_ORACLE_FILES = 1


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var res = List[List[Float64]]()
    if c.op == "GEN_DRAW":
        var n = c.word("N", 1)
        var x = c.ins[0].words.copy()
        var dst = List[Float32](length=n, fill=Float32(0))
        generator_index_check(c.word("OFFSET", 0), n)  # generator_draw_run's refusal, then its entry call
        _ = neural_rng_host_into(Int(dst.unsafe_ptr()), Int(x.unsafe_ptr()), n, c.word("OFFSET", 0),
                                 c.word("SEED_LO", 0), c.word("SEED_HI", 0), c.word("STREAM", 0), c.word("KIND", 0),
                                 Float32(c.real("A", 0.0)), Float32(c.real("B", 1.0)))
        _ = len(x)
        res.append(widen(dst))
        return res^
    if c.op == "GEN_SCALE":
        var which = c.word("WHICH", 0)
        var has = c.word("HAS", 0) != 0
        var param = c.real("PARAM", 1.0)
        var fan_in = c.real("FAN_IN", 1.0)
        var v: Float64
        # lane w682: the scale functions take the gain (mojolearn.nn.init computes it with `generator_gain`, as
        # torch.nn.init.calculate_gain); the fixture's HAS 0 cases are torch's kaiming_uniform_(a=sqrt(5)) (the slope
        # of nn.Linear's reset_parameters) and kaiming_normal_'s default gain sqrt(2) (calculate_gain('relu'))
        if which == 0:
            var slope = param if has else generator_sqrt(5.0)
            v = generator_kaiming_uniform_bound(generator_gain(GENERATOR_NL_LEAKY_RELU, True, slope), fan_in)
        elif which == 1:
            v = generator_xavier_scale(True, param, fan_in + c.real("FAN_OUT", 0.0))
        elif which == 2:
            var gain = param if has else generator_gain(GENERATOR_NL_RELU, False, 0.0)
            v = generator_kaiming_normal_std(gain, fan_in)
        else:
            v = generator_xavier_scale(False, param, fan_in + c.real("FAN_OUT", 0.0))
        var one: List[Float64] = [v]
        res.append(one^)
        return res^
    if c.op == "GEN_NEXT":
        var one: List[Float64] = [Float64(generator_stream_next(c.word("COUNTER", 0)))]
        res.append(one^)
        return res^
    raise Error("unknown generator operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _generator_case(unit: Int) raises:
    var paths = oracle_index("generator")
    var fx = oracle_read(paths[0], "generator")
    try:
        _run_case(fx.cases[unit])
    except e:
        raise Error(fx.endpoint + " (" + fx.reference + "): " + String(e))


def test_generator_oracle() raises:
    var paths = oracle_index("generator")
    require(len(paths) == GENERATOR_ORACLE_FILES, "src/checks/oracle_fixtures/generator/INDEX lists " + String(len(paths))
            + " files, expected " + String(GENERATOR_ORACLE_FILES))
    var fx = oracle_read(paths[0], "generator")
    check_cases("generator oracle", len(fx.cases), _generator_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
