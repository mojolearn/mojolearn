# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.sensitivity behind the C interface: the table "mojolearn.sensitivity.functions.v1", one `NativeDescriptorCall` a column
(`sensitivity_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU; sensitivity/function_rows_sensitivity.mojo names the
instance). core/schema/functions/sensitivity.json, sensitivity_sample.json and sensitivity_analyze.json describe the functions: SALib's.

THE REQUEST (addresses, ints, floats; read by sensitivity/admit.mojo):
  addresses  0 X, params or bounds; 1 Y, or hdmr_emulate's Em; 2 problem (all float64); 3 the gradient given (float64); 4 names, 5 dists, 6 groups (texts)
  ints       array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9, k = 0 .. 3
             40 N, or R (0: None); 41 the seed, 42 a seed is given; 43 the second order, or maxorder; 44 scramble, or morris' scaled;
             45 skip_values; 46 num_levels, M, S or hdmr's m; 47 optimal_trajectories (-1: None); 48 local_optimization; 49 num_resamples, or
             K; 50 keep_resamples; 51 func's handle; 52 gradient, or hdmr_backward's points; 53 method; 54 num_vars (-1: None); 55 the caller keeps the answers on the
             device; 56, 57 the count and the bytes of names, 58, 59 of dists, 60, 61 of groups
  floats     0 conf_level, or hdmr's alpha; 1 delta, or lambdax
THE RESULT: a RESULT this entry mints.

ON THE DEVICE X, Y and a gradient are read where a session has them (float32 and int32 ones widened there: core/lent_wide.mojo), and the answers of a call that was lent its arrays stay there, as
do a sample's where the caller keeps them. A problem is a small host table. No state; every function here once per call."""
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.lent_wide import LentWide
from sensitivity.admit import SA_GRAD, SA_X, SA_Y, sens_problem
from sensitivity.analyses import analyze_dgsm, analyze_fast, analyze_ff, analyze_morris, analyze_sobol, sens_mint
from sensitivity.analyses_hdmr import analyze_hdmr, hdmr_backward, hdmr_emulate, hdmr_emulate_backward
from sensitivity.analyses_order import analyze_delta, analyze_pawn, analyze_rbd_fast, delta_backward, rbd_fast_backward
from sensitivity.evaluate import evaluate
from sensitivity.samples import sample_fast, sample_ff, sample_finite_diff, sample_latin, sample_morris, sample_sobol, scale_samples

comptime SENS_FN_ABI = "mojolearn.sensitivity.functions.v1"
comptime SENS_FN_OPERATION_COUNT = 23
comptime SENS_FN_OPERATIONS = "0 problem -;1 scale_samples -;2 evaluate -;3 sample.sobol -;4 sample.morris -;5 sample.fast_sampler -;6 sample.latin -;7 sample.finite_diff -;8 sample.ff -;9 analyze.sobol -;10 analyze.morris -;11 analyze.fast -;12 analyze.rbd_fast -;13 analyze.rbd_fast_backward -;14 analyze.delta -;15 analyze.dgsm -;16 analyze.ff -;17 analyze.pawn -;18 analyze.hdmr -;19 analyze.hdmr_backward -;20 analyze.delta_backward -;21 analyze.hdmr_emulate -;22 analyze.hdmr_emulate_backward -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SENS_FN_ADDRESSES = 7
comptime SENS_FN_INTS = 62
comptime SENS_FN_FLOATS = 2

comptime SENS_FN_PROBLEM = 0
comptime SENS_FN_SCALE_SAMPLES = 1
comptime SENS_FN_EVALUATE = 2
comptime SENS_FN_SAMPLE_SOBOL = 3
comptime SENS_FN_SAMPLE_MORRIS = 4
comptime SENS_FN_SAMPLE_FAST = 5
comptime SENS_FN_SAMPLE_LATIN = 6
comptime SENS_FN_SAMPLE_FINITE_DIFF = 7
comptime SENS_FN_SAMPLE_FF = 8
comptime SENS_FN_SOBOL = 9
comptime SENS_FN_MORRIS = 10
comptime SENS_FN_FAST = 11
comptime SENS_FN_RBD_FAST = 12
comptime SENS_FN_RBD_FAST_BACKWARD = 13
comptime SENS_FN_DELTA = 14
comptime SENS_FN_DGSM = 15
comptime SENS_FN_FF = 16
comptime SENS_FN_PAWN = 17
comptime SENS_FN_HDMR = 18
comptime SENS_FN_HDMR_BACKWARD = 19
comptime SENS_FN_DELTA_BACKWARD = 20
comptime SENS_FN_HDMR_EMULATE = 21
comptime SENS_FN_HDMR_EMULATE_BACKWARD = 22


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    if operation == SENS_FN_PROBLEM:
        var fields = sens_problem(a, q)
        sens_mint(fields, result)
    elif operation == SENS_FN_SCALE_SAMPLES:
        scale_samples[DEVICE](a, q, result)
    elif operation == SENS_FN_EVALUATE:
        evaluate[DEVICE](a, q, result)
    elif operation == SENS_FN_SAMPLE_SOBOL:
        sample_sobol[DEVICE](a, q, result)
    elif operation == SENS_FN_SAMPLE_MORRIS:
        sample_morris[DEVICE](a, q, result)
    elif operation == SENS_FN_SAMPLE_FAST:
        sample_fast[DEVICE](a, q, result)
    elif operation == SENS_FN_SAMPLE_LATIN:
        sample_latin[DEVICE](a, q, result)
    elif operation == SENS_FN_SAMPLE_FINITE_DIFF:
        sample_finite_diff[DEVICE](a, q, f, result)
    elif operation == SENS_FN_SAMPLE_FF:
        sample_ff[DEVICE](a, q, result)
    elif operation == SENS_FN_SOBOL:
        analyze_sobol[DEVICE](a, q, f, result)
    elif operation == SENS_FN_MORRIS:
        analyze_morris[DEVICE](a, q, f, result)
    elif operation == SENS_FN_FAST:
        analyze_fast[DEVICE](a, q, f, result)
    elif operation == SENS_FN_RBD_FAST:
        analyze_rbd_fast[DEVICE](a, q, f, result)
    elif operation == SENS_FN_RBD_FAST_BACKWARD:
        rbd_fast_backward[DEVICE](a, q, result)
    elif operation == SENS_FN_DELTA:
        analyze_delta[DEVICE](a, q, f, result)
    elif operation == SENS_FN_DGSM:
        analyze_dgsm[DEVICE](a, q, f, result)
    elif operation == SENS_FN_FF:
        analyze_ff[DEVICE](a, q, result)
    elif operation == SENS_FN_PAWN:
        analyze_pawn[DEVICE](a, q, result)
    elif operation == SENS_FN_HDMR:
        analyze_hdmr[DEVICE](a, q, f, result)
    elif operation == SENS_FN_HDMR_BACKWARD:
        hdmr_backward[DEVICE](a, q, f, result)
    elif operation == SENS_FN_DELTA_BACKWARD:
        delta_backward[DEVICE](a, q, result)
    elif operation == SENS_FN_HDMR_EMULATE:
        hdmr_emulate[DEVICE](a, q, result)
    elif operation == SENS_FN_HDMR_EMULATE_BACKWARD:
        hdmr_emulate_backward[DEVICE](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn.sensitivity entry: unknown operation " + String(operation))


def sensitivity_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sensitivity.functions.v1" on the column DEVICE names (module note)."""
    try:
        if na != SENS_FN_ADDRESSES or np != SENS_FN_INTS or nf != SENS_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.sensitivity entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        wide.ranked(SA_X, 10 * SA_X + 9, 10 * SA_X)
        wide.ranked(SA_Y, 10 * SA_Y + 9, 10 * SA_Y)
        wide.ranked(SA_GRAD, 10 * SA_GRAD + 9, 10 * SA_GRAD)
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp), FnF64Ptr(unsafe_from_address=ff),
                     result)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
