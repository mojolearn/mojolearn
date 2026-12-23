# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NMF native wire/state contracts and analytic regularization values.

The test-only entry validates distinct request slots and implements no NMF
solver. Independent fixtures run in parallel, with heap-owned ABI outputs.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.native_string import unsafe_string_from_utf8_cstr
from std.memory import bitcast
from core.native_call_output import NativeCallOutput
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_error
from x_decomp.nmf import (
    NMF_ERR_FRO, NMF_ERR_IS, NMF_ERR_KL, NmfArgs, nmf_beta_check, nmf_err_kind, nmf_floors, nmf_gamma,
)
from x_decomp.nmf_native_api import (
    NMF_NATIVE_COUNT, NMF_MODE, NMF_VENDOR, NMF_CAPABILITIES, NMF_FIT, NMF_INVERSE, NMF_BATCH,
    NMFNativeKernels, NMFNativeDriver, NMFFitRequest, NMFFitResult, NMFInverseRequest,
    NMFBatchRequest, NMFBatchResult, nmf_native_dispatch, nmf_regularization,
)
from x_decomp.nmf_batch_words import NmfBatchArgs, NmfBatchTrack, nmf_batch_moved_f32, nmf_batch_track_f32
from x_decomp.nmf_owner import NMF_INIT_RANDOM, NMF_INIT_NNDSVD, NMF_INIT_NNDSVDA
from x_decomp.nmf_native_run import (
    nmf_components, nmf_fit_init, nmf_check_custom, nmf_check_features, nmf_fit_request, NMF_INIT_WORD_DEFAULT,
    nmf_batch_rho,
)

comptime NMF_CONTRACT_FIXTURES = 31


struct NMFWireOracle(NMFNativeKernels):
    @staticmethod
    def mode() -> Int:
        return 1

    @staticmethod
    def vendor() -> Int:
        return 3

    @staticmethod
    def capabilities() -> Int:
        return 3

    @staticmethod
    def fit(r: NMFFitRequest) raises -> NMFFitResult:
        require(r.source == 11 and r.w_initial == 13 and r.h_initial == 17
                and r.w_output == 19 and r.h_output == 23, "NMF fit address slots")
        require(r.rows == 29 and r.features == 31 and r.components == 37
                and r.initialization == 41 and r.solver == 43, "NMF fit dimension/route slots")
        require(r.args.beta == 1.5 and r.args.max_iter == 47 and r.args.tol == 0.0625
                and r.args.l1w == 0.125 and r.args.l1h == 0.25 and r.args.l2w == 0.5
                and r.args.l2h == 0.75 and r.args.seed == 53, "NMF native options and Float64 slots")
        # address 7 (lane w530-t11b): store_history's FitHistory address crosses the wire unchanged
        require(r.args.history == 97, "NMF fit history address slot")
        return NMFFitResult(59, -0.0, Int(r.args.update_h) + 2 * Int(r.args.shuffle) + 4 * Int(r.test_finite), 61)

    @staticmethod
    def inverse(r: NMFInverseRequest) raises:
        require(r.source == 61 and r.components == 67 and r.dst == 71
                and r.rows == 73 and r.features == 79 and r.count == 83,
                "NMF inverse address/dimension slots")

    @staticmethod
    def batch(r: NMFBatchRequest) raises -> NMFBatchResult:
        require(r.source == 11 and r.w_initial == 13 and r.h_initial == 17 and r.w_output == 19 and r.h_output == 23
                and r.numerator == 29 and r.denominator == 31, "NMF mini-batch address slots")
        require(r.rows == 37 and r.features == 41 and r.components == 43 and r.initialization == 47 and r.what == 53
                and r.seed == 59, "NMF mini-batch dimension/route slots")
        require(r.args.beta == 1.5 and r.args.tol == 0.0625 and r.args.alpha_w == 0.125 and r.args.alpha_h == 0.25
                and r.args.l1_ratio == 0.5 and r.args.rho == 0.75, "NMF mini-batch Float64 slots")
        require(r.args.max_iter == 61 and r.args.batch == 67 and r.args.max_no_improvement == 71
                and r.args.fresh_iter == 73 and r.args.solve_iter == 79, "NMF mini-batch option slots")
        return NMFBatchResult(83, -0.0, Int(r.args.fresh) + 2 * Int(r.test_finite))


def nmf_wire_entry(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return nmf_native_dispatch[NMFWireOracle](operation, aa, na, pp, np, ff, nf, result, context, sink)


def fit_request(variant: Int) -> NMFFitRequest:
    var args = NmfArgs(1.5, (variant & 1) != 0, 47, 0.0625,
        0.125, 0.25, 0.5, 0.75, (variant & 2) != 0, 53, 97)
    return NMFFitRequest(11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
        args^, (variant & 4) != 0)


def regularization_fixture(unit: Int) raises:
    var rows = 7
    var features = 11
    var alpha_w = Float64(0.5)
    var alpha_h = Float64(0.25)
    var ratio = Float64(0.25)
    var expected: List[Float64] = [1.375, 0.4375, 4.125, 1.3125]
    if unit == 12:
        ratio = 0
        expected = [0, 0, 5.5, 1.75]
    elif unit == 13:
        ratio = 1
        expected = [5.5, 1.75, 0, 0]
    elif unit == 15:
        alpha_w = 0
        expected = [0, 0.4375, 0, 1.3125]
    elif unit == 16:
        rows = 1
        features = 1
        ratio = 0.5
        expected = [0.25, 0.125, 0.25, 0.125]
    elif unit == 17:
        rows = 28
        features = 44
        expected = [5.5, 1.75, 16.5, 5.25]
    var actual = nmf_regularization(rows, features, alpha_w, alpha_h, ratio)
    require(actual.l1w == expected[0] and actual.l1h == expected[1]
            and actual.l2w == expected[2] and actual.l2h == expected[3],
            "NMF analytic row/feature-scaled L1/L2 regularization")


def missing_result(mut output: NativeCallOutput) raises:
    var status = nmf_wire_entry(NMF_MODE, 0, 0, 0, 0, 0, 0, 0,
        Int(MutPointer(to=output.error)), native_descriptor_error)
    output.error.append(0)
    require(status != 0 and unsafe_string_from_utf8_cstr(output.error.unsafe_ptr())
            == "NMF native ABI: missing result span", "NMF missing-result refusal")
    _ = output


def fixture(unit: Int) raises:
    comptime assert NMF_NATIVE_COUNT == 6 and NMF_MODE == 0 and NMF_VENDOR == 1
    comptime assert NMF_CAPABILITIES == 2 and NMF_FIT == 3 and NMF_INVERSE == 4 and NMF_BATCH == 5
    var driver = NMFNativeDriver(nmf_wire_entry)
    if unit == 0:
        require(driver.metadata(NMF_MODE) == 1 and driver.metadata(NMF_VENDOR) == 3
                and driver.metadata(NMF_CAPABILITIES) == 3, "NMF metadata operation results")
    elif unit < 9:
        var variant = unit - 1
        var answer = driver.fit(fit_request(variant))
        require(answer.iterations == 59 and answer.finite == variant, "NMF fit integer result slots")
        require(answer.loop_ns == 61, "NMF fit loop nanoseconds slot")
        require(bitcast[DType.uint64](answer.error) == UInt64(0x8000000000000000),
                "NMF independent Float64 result preserves signed zero")
    elif unit == 9:
        driver.inverse(NMFInverseRequest(61, 67, 71, 73, 79, 83))
    elif unit == 10:
        var original = fit_request(7)
        var copied = original.copy()
        copied.args.tol = 0.5
        copied.args.update_h = False
        copied.w_output = 101
        require(original.args.tol == 0.0625 and original.args.update_h and original.w_output == 19,
                "NMF native request copy does not alias nested options")
    elif unit == 11:
        var original = NMFInverseRequest(61, 67, 71, 73, 79, 83)
        var copied = original.copy()
        copied.components = 107
        copied.count = 109
        require(original.components == 67 and original.count == 83, "NMF inverse request copy independence")
    elif unit < 18:
        regularization_fixture(unit)
    elif unit == 18:
        var original = nmf_regularization(7, 11, 0.5, 0.25, 0.25)
        var copied = original.copy()
        copied.l1w = 99
        require(original.l1w == 1.375 and copied.l1w == 99 and copied.l2h == 1.3125,
                "NMF regularization record copy owns typed values")
    elif unit == 27:
        var owners = List[NativeCallOutput]()
        owners.append(NativeCallOutput())
        try:
            missing_result(owners[0])
        finally:
            _ = owners^
    elif unit == 28:
        for variant in range(4):
            var answer = driver.batch(NMFBatchRequest(11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
                (variant & 2) != 0, NmfBatchArgs(1.5, 0.0625, 0.125, 0.25, 0.5, 0.75, 61, 67, 71, (variant & 1) != 0,
                73, 79)))
            require(answer.steps == 83 and answer.finite == variant, "NMF mini-batch integer result slots")
            require(bitcast[DType.uint64](answer.error) == UInt64(0x8000000000000000),
                    "NMF mini-batch Float64 result preserves signed zero")
    else:
        var operation = NMF_NATIVE_COUNT
        var addresses = List[Int]()
        var integers = List[Int]()
        var scalars = List[Float64]()
        var words = List[Int](length=2, fill=-1)
        var error_value = List[Float64](length=1, fill=-1)
        var expected = String("NMF native ABI: unknown operation")
        if unit == 20:
            operation = NMF_FIT
            expected = "NMF native ABI: fit requires 8 addresses, 10 integers and 6 floats"
        elif unit == 21:
            operation = NMF_INVERSE
            expected = "NMF native ABI: inverse requires 3 addresses and 3 integers"
        elif unit == 22:
            operation = NMF_MODE
            addresses.append(1)
            expected = "NMF native ABI: metadata takes no arguments"
        elif unit >= 23 and unit <= 25:
            operation = NMF_FIT
            addresses = List[Int](length=8, fill=0)
            integers = List[Int](length=10, fill=0)
            scalars = List[Float64](length=5 if unit == 25 else 6, fill=0)
            addresses[5] = 0 if unit == 23 else Int(words.unsafe_ptr())
            addresses[6] = 0 if unit == 24 else Int(error_value.unsafe_ptr())
            expected = "NMF native ABI: fit requires 8 addresses, 10 integers and 6 floats" if unit == 25 else "NMF native ABI: missing fit output spans"
        elif unit == 26:
            operation = NMF_INVERSE
            addresses = List[Int](length=3, fill=0)
            integers = List[Int](length=3, fill=0)
            scalars.append(0.0)
            expected = "NMF native ABI: inverse requires 3 addresses and 3 integers"
        elif unit == 29:
            operation = NMF_BATCH
            expected = "NMF native ABI: a mini-batch request requires 9 addresses, 13 integers and 6 floats"
        elif unit == 30:
            operation = NMF_BATCH
            addresses = List[Int](length=9, fill=0)
            integers = List[Int](length=13, fill=0)
            scalars = List[Float64](length=6, fill=0)
            addresses[7] = Int(words.unsafe_ptr())
            expected = "NMF native ABI: missing mini-batch output spans"
        var refused = False
        try:
            _ = native_descriptor_call(nmf_wire_entry, operation, addresses, integers, scalars)
        except error:
            refused = String(error) == expected
        finally:
            # Both output spans stay owned even on the malformed/refusal path.
            _ = words^
            _ = error_value^
            _ = addresses^
            _ = integers^
            _ = scalars^
        require(refused, "NMF malformed wire refusal")


def test_fixtures() raises:
    check_cases("fixture", NMF_CONTRACT_FIXTURES, fixture)


def test_run_decisions() raises:
    """The RUN decisions the member calls (x_decomp/nmf_native_run.mojo, lane typed-core-L4) and the update's exponent
    (x_decomp/nmf.mojo `nmf_gamma`, `nmf_floors`: audit w736a)."""
    require(nmf_gamma(2.0) == 1.0 and nmf_gamma(1.0) == 1.0 and nmf_gamma(1.5) == 1.0 and nmf_gamma(0.0) == 0.5
            and nmf_gamma(-2.0) == 0.25 and nmf_gamma(3.0) == 0.5 and nmf_gamma(5.0) == 0.25,
            "the exponent is 1 / (2 - beta) below 1, 1 / (beta - 1) above 2, else 1")
    require(nmf_floors(0.5) and nmf_floors(-1.0) and not nmf_floors(0.0) and not nmf_floors(1.0)
            and not nmf_floors(1.5) and not nmf_floors(2.0), "NMF's small-word floor: a beta below 1 without a name")
    require(nmf_err_kind(2.0) == NMF_ERR_FRO and nmf_err_kind(0.0) == NMF_ERR_IS and nmf_err_kind(1.0) == NMF_ERR_KL
            and nmf_err_kind(0.5) == NMF_ERR_KL, "a beta without a name hands the cell one combined word")
    var refused = False
    try:
        nmf_beta_check(Float64(1.0e308) * 10.0)
    except error:
        refused = String(error).startswith("ValueError: beta_loss must be a finite number")
    require(refused, "NMF refuses an infinite beta")
    nmf_beta_check(-1.5)
    require(nmf_components(True, 7, 4) == 4 and nmf_components(False, 3, 4) == 3, "NMF component count")
    require(nmf_fit_init(NMF_INIT_WORD_DEFAULT, 2, 5, 3) == NMF_INIT_NNDSVDA
            and nmf_fit_init(NMF_INIT_WORD_DEFAULT, 4, 5, 3) == NMF_INIT_RANDOM
            and nmf_fit_init(NMF_INIT_RANDOM, 4, 5, 3) == NMF_INIT_RANDOM, "NMF default initialization route")
    refused = False
    try:
        _ = nmf_fit_init(NMF_INIT_NNDSVD, 4, 5, 3)
    except error:
        refused = String(error).startswith("ValueError: init = 'nndsvd' can only be used")
    require(refused, "NMF nndsvd above min(n, d) is refused")
    require(nmf_check_custom(5, 3, 5, 2, 2, 3) == 2, "NMF custom factors give n_components")
    refused = False
    try:
        _ = nmf_check_custom(5, 3, 5, 2, 2, 4)
    except error:
        refused = String(error).startswith("ValueError: NMF: W must be")
    require(refused, "NMF custom factor shapes are checked")
    nmf_check_features(3, 3)
    refused = False
    try:
        nmf_check_features(2, 3)
    except error:
        refused = String(error) == "X has 2 features, but NMF is expecting 3"
    require(refused, "NMF transform width is checked")
    var given = nmf_fit_request(1, 2, 3, 4, 5, 6, 7, 8, 0, 1, NmfArgs(2.0, True, 3, 1e-4, 0, 0, 0, 0, False, 7), True)
    var held = nmf_fit_request(1, -1, -1, 4, 5, 6, 7, 8, 0, 1, NmfArgs(2.0, True, 3, 1e-4, 0, 0, 0, 0, False, 7), True)
    require(given.w_initial == 2 and given.h_initial == 3 and held.w_initial == 5 and held.h_initial == 5,
            "NMF fit request reads the H output for a factor not given")


def test_batch_stopping_rule() raises:
    """MiniBatchNMF's stopping rule (x_decomp/nmf_batch_words.mojo, lane w736), worked by hand. The mean costs 4, 2, 4, 6
    at share 1/2 give the smoothed 4, 3, 3.5, 4.75; the lowest is 3 from the second on, so max_no_improvement 2 stops
    at the fourth and None (0) never. H moved by sqrt(1 / 4) = 1/2 of itself."""
    var costs: List[Float32] = [4.0, 2.0, 4.0, 6.0]
    var smoothed: List[Float32] = [4.0, 3.0, 3.5, 4.75]
    var lowest: List[Float32] = [4.0, 3.0, 3.0, 3.0]
    var t = NmfBatchTrack(Float32(0), Float32(0), Float32(0), Float32(0), Float32(0))
    var u = t
    for i in range(4):
        t = nmf_batch_track_f32(t, costs[i], Float32(1), Float32(4), Float32(0.5), Float32(0), Int32(2))
        u = nmf_batch_track_f32(u, costs[i], Float32(1), Float32(4), Float32(0.5), Float32(0), Int32(0))
        require(t.mean_cost == smoothed[i] and t.lowest == lowest[i], "the smoothed cost and its lowest")
        require((t.stop != Float32(0)) == (i == 3) and u.stop == Float32(0), "max_no_improvement stops at its count")
    require(nmf_batch_moved_f32(Float32(1), Float32(4), Float32(0.5))
            and not nmf_batch_moved_f32(Float32(1), Float32(4), Float32(0.25))
            and not nmf_batch_moved_f32(Float32(0), Float32(4), Float32(0))
            and not nmf_batch_moved_f32(Float32(0), Float32(0), Float32(0.5)),
            "the small-change test holds at tol, is off at tol 0 and never holds for a zero factor")
    require(nmf_batch_rho(0.7, 4, 4) == 0.7 and nmf_batch_rho(1.0, 1, 3) == 1.0 and nmf_batch_rho(0.0, 1, 3) == 0.0,
            "forget_factor ** (batch_size / n_samples) at its fixed points")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
