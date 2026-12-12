# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_nmtran_suite.mojo and its wrapper
# parity_b_nmtran_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""NM-TRAN AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_nmtran_boundary.py rows with no successor
check (ids 163-165, 167-169 of checks-b-work/missing.tsv), driven by the named constructor
"NonlinearMixedEffects.from_nmtran" (core/schema/nlme.json: control_stream, the stream's text or its file's path) and
the method to_nmtran. The parser's cases are checks/native_tests/nmtran_check.mojo. The old control stream STREAM:

  $PROBLEM boundary / $INPUT ID TIME AMT EVID DV WT / $DATA data.csv IGNORE=@ / $SUBROUTINES ADVAN1 TRANS2 /
  $PK TVCL = THETA(1)*(WT/70)**THETA(3), CL = TVCL*EXP(ETA(1)), V = THETA(2)*EXP(ETA(2)), S1 = V /
  $ERROR Y = F*(1+EPS(1)) / $THETA (0, 2) (0, 20) 0.75 / $OMEGA 0.09 0.04 / $SIGMA 0.01 /
  $ESTIMATION METHOD=1 INTERACTION MAXEVAL=3 / $COVARIANCE

  check_from_nmtran_values     [164] from_nmtran(STREAM, device='cpu'): method 'focei', max_iter 3, device 'cpu',
                               seed 23456, covariance_matrix 'sandwich'; theta given is refused "set by the control
                               stream"; an unknown keyword n_components is refused
  check_fixed_keyword_refused  [163] from_nmtran(STREAM, theta_fixed=[1, 0]) refused "set by the control stream"
  check_read_from_a_file       [165] the stream written to a file and given by its path constructs the same values;
                               a missing file refused "cannot read" (the PathLike TypeError is Python's: no Mojo form)
  check_lag_time_refused       [167] ALAG2 = THETA(4) under $PK refused naming NM-TRAN, "lag time" and the line
  check_same_fit_as_by_hand    [168] the stream's fit equals the hand-written estimator's (theta_ bytes, ofv_) on five
                               simulated subjects with weights 60 + 5 s; nm_theta_ (THETA(1), THETA(2), the
                               covariate's exponent); nm_omega_ 2 x 2; nm_sigma_ 1 x 1; nm_parameter_names_ start
                               THETA(1) THETA(2) THETA(3) and hold SIGMA(1,1); nm_bounds_message_ read; the hand
                               model has no nm_theta_; to_nmtran's text holds "$THETA" and "$PROBLEM boundary"; the
                               hand model's to_nmtran refused naming from_nmtran
  check_to_nmtran_before_fit   [169] to_nmtran before fit refused "not fitted"

Moved to the function conformance owner (item 2 of the RESULT): [166] read_nmtran's returned dict (a function).

Light: 25 records, three iterations; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new_refusal, pb_free, pb_fit_kw, pb_call, pb_call_kw, pb_attr, pb_attr_texts,
    pb_attr_refusal, pb_param, f64s, fl, same_values, has_words, shown_texts,
)
from native.parity_b_common import ResultArray


def _stream() -> String:
    return String(
        "$PROBLEM boundary\n$INPUT ID TIME AMT EVID DV WT\n$DATA data.csv IGNORE=@\n$SUBROUTINES ADVAN1 TRANS2\n"
        + "$PK\n  TVCL = THETA(1)*(WT/70)**THETA(3)\n  CL = TVCL*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n"
        + "  S1 = V\n$ERROR\n  Y = F*(1+EPS(1))\n$THETA (0, 2) (0, 20) 0.75\n$OMEGA 0.09 0.04\n$SIGMA 0.01\n"
        + "$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3\n$COVARIANCE\n"
    )


def _from(text: String) -> Kw:
    var kw = Kw()
    kw.put_text(String("control_stream"), text)
    return kw^


comptime _FROM = "NonlinearMixedEffects.from_nmtran"


def check_from_nmtran_values() raises:
    var kw = _from(_stream())
    kw.put_text(String("device"), String("cpu"))
    var h = pb_new(String(_FROM), kw)
    try:
        require(pb_param(h, String("method")).text == "focei", "method is not 'focei'")
        require(pb_param(h, String("max_iter")).number == 3.0, "max_iter is not MAXEVAL=3")
        require(pb_param(h, String("device")).text == "cpu", "device is not 'cpu'")
        require(pb_param(h, String("seed")).number == 23456.0, "seed is not 23456")
        require(pb_param(h, String("covariance_matrix")).text == "sandwich", "covariance_matrix is not 'sandwich'")
    finally:
        pb_free(h)
    var theta = _from(_stream())
    theta.put_numbers(String("theta"), fl(1.0, 1.0))
    var said = pb_new_refusal(String(_FROM), theta)
    require(has_words(said, "set by the control stream"), "theta given: '" + said + "'")
    var unknown = _from(_stream())
    unknown.put_int(String("n_components"), 3)
    var said2 = pb_new_refusal(String(_FROM), unknown)
    require(has_words(said2, "n_components"), "an unknown keyword: '" + said2 + "'")


def check_fixed_keyword_refused() raises:
    var kw = _from(_stream())
    kw.put_numbers(String("theta_fixed"), fl(1.0, 0.0))
    var said = pb_new_refusal(String(_FROM), kw)
    require(has_words(said, "set by the control stream"), "theta_fixed given: '" + said + "'")


def check_read_from_a_file() raises:
    var path = String("parity_b_nmtran_run1.ctl")
    with open(path, "w") as fh:
        fh.write(_stream())
    var h = pb_new(String(_FROM), _from(path))
    try:
        require(pb_param(h, String("max_iter")).number == 3.0, "the file's MAXEVAL=3 not read")
    finally:
        pb_free(h)
    var said = pb_new_refusal(String(_FROM), _from(String("parity_b_nmtran_missing.ctl")))
    require(has_words(said, "cannot read"), "a missing file: '" + said + "'")


def check_lag_time_refused() raises:
    var text = _stream().replace("  S1 = V\n", "  S1 = V\n  ALAG2 = THETA(4)\n")
    var said = pb_new_refusal(String(_FROM), _from(text))
    require(has_words(said, "NM-TRAN") and has_words(said, "lag time") and has_words(said, "line"),
            "ALAG2: '" + said + "'")


def _x() -> List[Float32]:
    var times: List[Float32] = [0.0, 1.0, 2.0, 4.0, 8.0]
    var x = List[Float32](capacity=50)
    for s in range(5):  # small-loop(five subjects)
        for k in range(5):  # small-loop(five records)
            x.append(Float32(s + 1))
            x.append(times[k])
    return x^


def _records() -> Kw:
    var amt = List[Float64](capacity=25)
    var wt = List[Float64](capacity=25)
    for s in range(5):  # small-loop(five subjects)
        for k in range(5):  # small-loop(five records)
            amt.append(100.0 if k == 0 else 0.0)
            wt.append(60.0 + 5.0 * Float64(s))
    var kw = Kw()
    kw.put_array(String("AMT"), amt^, 0)
    kw.put_array(String("COV"), wt^, 1)
    return kw^


def _text(r: ResultArray) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(r.data)))


def _hand() raises -> Int:
    var kw = Kw()
    kw.put_text(String("model"), String("one_compartment"))
    kw.put_text(String("method"), String("focei"))
    kw.put_numbers(String("theta"), fl(2.0, 20.0))
    kw.put_numbers(String("omega"), fl(0.09, 0.04))
    kw.put_numbers(String("sigma"), fl(0.01))
    var eta: List[String] = ["CL", "V"]
    kw.put_texts(String("eta"), eta)
    var eta_model: List[String] = ["exponential", "exponential"]
    kw.put_texts(String("eta_model"), eta_model)
    kw.put_text(String("error"), String("proportional"))
    kw.put_text(String("covariates"), String("CL") + chr(31) + "0" + chr(31) + "power" + chr(31) + "70.0" + chr(31)
                + "0.75")
    kw.put_int(String("max_iter"), 3)
    return pb_new(String("NonlinearMixedEffects"), kw)


def check_same_fit_as_by_hand() raises:
    var a = pb_new(String(_FROM), _from(_stream()))
    var b = _hand()
    try:
        var sim = _records()
        sim.put_int(String("seed"), 3)
        var got = f64s(pb_call_kw(b, String("simulate"), _x(), 25, 2, sim)[0])
        var dv = List[Float32](capacity=25)
        for i in range(25):  # small-loop(25 records)
            dv.append(Float32(got[i]))
        pb_fit_kw(a, _x(), 25, 2, dv, _records())
        pb_fit_kw(b, _x(), 25, 2, dv, _records())
        var ta = pb_attr(a, String("theta_"))
        require(same_values(ta, pb_attr(b, String("theta_"))), "the stream's theta_ is not the hand model's")
        require(pb_attr(a, String("ofv_"))[0] == pb_attr(b, String("ofv_"))[0], "the stream's ofv_ differs")
        var nm = pb_attr(a, String("nm_theta_"))
        require(len(nm) == 3 and nm[0] == ta[0] and nm[1] == ta[1], "nm_theta_ is not THETA(1), THETA(2), ...")
        require(nm[2] == pb_attr(a, String("covariate_theta_"))[0], "nm_theta_[2] is not the covariate's exponent")
        require(len(pb_attr(a, String("nm_omega_"))) == 4, "nm_omega_ is not 2 x 2")
        require(len(pb_attr(a, String("nm_sigma_"))) == 1, "nm_sigma_ is not 1 x 1")
        var names = pb_attr_texts(a, String("nm_parameter_names_"))
        require(len(names) >= 3 and names[0] == "THETA(1)" and names[1] == "THETA(2)" and names[2] == "THETA(3)",
                "nm_parameter_names_ " + shown_texts(names))
        var sigma_named = False
        for i in range(len(names)):  # small-loop(a few names)
            if names[i] == "SIGMA(1,1)":
                sigma_named = True
        require(sigma_named, "nm_parameter_names_ lacks SIGMA(1,1)")
        _ = pb_attr_texts(a, String("nm_bounds_message_"))
        var hand_nm = pb_attr_refusal(b, String("nm_theta_"))
        if hand_nm.byte_length() == 0:
            require(len(pb_attr(b, String("nm_theta_"))) == 0, "the hand model has nm_theta_")
        var text = _text(pb_call(a, String("to_nmtran"), List[Float32](), 0, 0)[0])
        require(has_words(text, "$THETA") and has_words(text, "$PROBLEM boundary"), "to_nmtran's text: " + text)
        var said = String("")
        try:
            _ = pb_call(b, String("to_nmtran"), List[Float32](), 0, 0)
        except error:
            said = String(error)
        require(has_words(said, "from_nmtran"), "the hand model's to_nmtran: '" + said + "'")
    finally:
        pb_free(a)
        pb_free(b)


def check_to_nmtran_before_fit() raises:
    var h = pb_new(String(_FROM), _from(_stream()))
    try:
        var said = String("")
        try:
            _ = pb_call(h, String("to_nmtran"), List[Float32](), 0, 0)
        except error:
            said = String(error)
        require(has_words(said, "not fitted"), "to_nmtran before fit: '" + said + "'")
    finally:
        pb_free(h)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 6
    try:
        check_from_nmtran_values()
    except error:
        failures.note(String("from_nmtran_values"), error)
    try:
        check_fixed_keyword_refused()
    except error:
        failures.note(String("fixed_keyword_refused"), error)
    try:
        check_read_from_a_file()
    except error:
        failures.note(String("read_from_a_file"), error)
    try:
        check_lag_time_refused()
    except error:
        failures.note(String("lag_time_refused"), error)
    try:
        check_same_fit_as_by_hand()
    except error:
        failures.note(String("same_fit_as_by_hand"), error)
    try:
        check_to_nmtran_before_fit()
    except error:
        failures.note(String("to_nmtran_before_fit"), error)
    failures.raise_if_any(String("parity_b nmtran"))


def test_from_nmtran_values() raises:
    check_from_nmtran_values()


def test_fixed_keyword_refused() raises:
    check_fixed_keyword_refused()


def test_read_from_a_file() raises:
    check_read_from_a_file()


def test_lag_time_refused() raises:
    check_lag_time_refused()


def test_same_fit_as_by_hand() raises:
    check_same_fit_as_by_hand()


def test_to_nmtran_before_fit() raises:
    check_to_nmtran_before_fit()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
