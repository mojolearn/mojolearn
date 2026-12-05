# SPDX-License-Identifier: Apache-2.0
"""The public boundary of the NM-TRAN reader (lane nmtran-1, 2026-11-29): `mojolearn.pharmacometrics.read_nmtran`,
`NonlinearMixedEffects.from_nmtran` and `to_nmtran`. One native call per function, the returned objects and their
types, refusals by name with the line, the constructor values the control stream sets, the parameters it does not,
a fit's NONMEM-order outputs and the written-back control stream. The parsing cases (every record form, the
published control streams, the NONMEM-order report) live in checks/native_tests/nmtran_check.mojo. NOT RUN by the
lane (lanes do not run tests)."""
import numpy as np
import pytest

from mojolearn import pharmacometrics as pmx

STREAM = """$PROBLEM boundary
$INPUT ID TIME AMT EVID DV WT
$DATA data.csv IGNORE=@
$SUBROUTINES ADVAN1 TRANS2
$PK
  TVCL = THETA(1)*(WT/70)**THETA(3)
  CL = TVCL*EXP(ETA(1))
  V = THETA(2)*EXP(ETA(2))
  S1 = V
$ERROR
  Y = F*(1+EPS(1))
$THETA (0, 2) (0, 20) 0.75
$OMEGA 0.09 0.04
$SIGMA 0.01
$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3
$COVARIANCE
"""


def _design(n_sub=5):
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    wt = np.repeat(60.0 + 5.0 * np.arange(n_sub), 5).astype(np.float32).reshape(-1, 1)
    return ids, t, amt, wt


def test_one_native_call_per_function():
    import inspect
    for fn in (pmx.read_nmtran, pmx.NonlinearMixedEffects.from_nmtran, pmx.NonlinearMixedEffects.to_nmtran):
        body = [ln for ln in inspect.getsource(fn).splitlines() if ln.strip().startswith("return ")]
        assert len(body) == 1 and "_NLME(" in body[0], fn.__name__
    assert "read_nmtran" in pmx.__all__


def test_read_returns_the_spec():
    spec = pmx.read_nmtran(STREAM)
    assert isinstance(spec, dict)
    est = spec["estimator"]
    assert est["model"] == "one_compartment" and est["method"] == "focei" and est["error"] == "proportional"
    assert est["theta"] == [2.0, 20.0] and est["omega"] == [0.09, 0.04] and est["sigma"] == [0.01]
    assert est["eta"] == ["CL", "V"] and est["covariates"] == [("CL", 0, "power", 70.0, 0.75)]
    assert est["max_iter"] == 3 and est["covariance"] is True
    assert spec["columns"]["DV"] == 4 and spec["cov_columns"] == [("WT", "WT", None)]
    assert spec["data"]["file"] == "data.csv" and spec["data"]["ignore"] == "@"
    assert spec["theta_lower"][0] == 0.0 and spec["theta_upper"][0] == float("inf")
    assert isinstance(spec["notes"], list)


def test_read_from_a_file(tmp_path):
    path = tmp_path / "run1.ctl"
    path.write_text(STREAM)
    spec = pmx.read_nmtran(str(path))
    assert spec["data"]["path"] == str(tmp_path / "data.csv")
    with pytest.raises(TypeError, match="str"):
        pmx.read_nmtran(path)
    with pytest.raises(ValueError, match="cannot read"):
        pmx.read_nmtran(str(tmp_path / "missing.ctl"))


@pytest.mark.parametrize("old, new, words", [
    ("$SUBROUTINES ADVAN1 TRANS2", "$SUBROUTINES ADVAN13 TOL=9", "ADVAN13"),
    ("  Y = F*(1+EPS(1))", "  Y = LOG(F) + EPS(1)", "log-transformed"),
    ("  S1 = V", "  S1 = V/1000", "scale"),
    ("  S1 = V", "  S1 = V\n  ALAG2 = THETA(4)", "lag time"),  # lane pmx-gaps-2: ALAG1 maps; other compartments not
    ("$PK", "$PRED", "PRED"),
    ("$COVARIANCE", "$NONSENSE", "NONSENSE"),
])
def test_refusals_name_the_record_and_line(old, new, words):
    with pytest.raises(ValueError, match="NM-TRAN") as info:
        pmx.read_nmtran(STREAM.replace(old, new))
    assert words in str(info.value) and "line" in str(info.value)


def test_bounds_and_fix_become_estimator_values():
    # lane pmx-gaps-2: $THETA bounds and FIX, a numeric covariate exponent, $OMEGA / $SIGMA FIX
    est = pmx.read_nmtran(STREAM)["estimator"]
    assert est["theta_bounds"] is None and est["theta_fixed"] is None and est["covariate_fixed"] is None
    fixed = pmx.read_nmtran(STREAM.replace("$THETA (0, 2) (0, 20) 0.75", "$THETA (0, 2) (1, 20, 50) 0.75 FIX"))
    est = fixed["estimator"]
    assert est["covariate_fixed"] == [True] and est["theta_bounds"] == [None, (1.0, 50.0)]
    numeric = pmx.read_nmtran(STREAM.replace("(WT/70)**THETA(3)", "(WT/70)**0.75")
                              .replace("$THETA (0, 2) (0, 20) 0.75", "$THETA (0, 2) (0, 20)"))["estimator"]
    assert numeric["covariates"] == [("CL", 0, "power", 70.0, 0.75)] and numeric["covariate_fixed"] == [True]
    om = pmx.read_nmtran(STREAM.replace("$OMEGA 0.09 0.04", "$OMEGA 0.09 0.04 FIX")
                         .replace("$SIGMA 0.01", "$SIGMA 0.01 FIX"))["estimator"]
    assert om["omega_fixed"] == [False, True] and om["sigma_fixed"] == [True]
    m = pmx.NonlinearMixedEffects.from_nmtran(STREAM.replace("$THETA (0, 2) (0, 20) 0.75",
                                                             "$THETA (0, 2) (0, 20) 0.75 FIX"))
    assert m.covariate_fixed == [True]
    with pytest.raises(TypeError, match="set by the control stream"):
        pmx.NonlinearMixedEffects.from_nmtran(STREAM, theta_fixed=[True, False])


def test_lag_bioavailability_and_sd_sum_error():
    # lane pmx-gaps-2: ALAG1 / F1 as parameters, W = THETA(a) + THETA(b)*F with $SIGMA 1 FIX
    text = (STREAM.replace("  S1 = V", "  S1 = V\n  ALAG1 = THETA(4)*EXP(ETA(3))\n  F1 = THETA(5)")
            .replace("$THETA (0, 2) (0, 20) 0.75", "$THETA (0, 2) (0, 20) 0.75 (0, 0.5) (0, 0.8, 1)")
            .replace("$OMEGA 0.09 0.04", "$OMEGA 0.09 0.04 0.1")
            .replace("  Y = F*(1+EPS(1))", "  W = THETA(6) + THETA(7)*F\n  Y = F + W*EPS(1)")
            .replace("$SIGMA 0.01", "$THETA 0.2 0.1\n$SIGMA 1 FIX"))
    est = pmx.read_nmtran(text)["estimator"]
    assert est["dose_parameters"] == ["ALAG1", "F1"] and est["theta"][2:] == [0.5, 0.8]
    assert est["eta"] == ["CL", "V", "ALAG1"] and est["theta_bounds"] == [None, None, None, (None, 1.0)]
    assert est["error"] == "combined1" and est["sigma"] == pytest.approx([0.04, 0.01], rel=1e-12)


def test_from_nmtran_sets_the_constructor_values():
    m = pmx.NonlinearMixedEffects.from_nmtran(STREAM, device="cpu")
    assert isinstance(m, pmx.NonlinearMixedEffects)
    assert m.model == "one_compartment" and m.method == "focei" and m.max_iter == 3
    assert m.device == "cpu" and m.seed == 23456 and m.covariance_matrix == "sandwich"
    assert m.nmtran_spec_["estimator"]["theta"] == [2.0, 20.0]
    with pytest.raises(TypeError, match="set by the control stream"):
        pmx.NonlinearMixedEffects.from_nmtran(STREAM, theta=[1.0, 1.0])
    with pytest.raises(TypeError, match="unexpected keyword"):
        pmx.NonlinearMixedEffects.from_nmtran(STREAM, n_components=3)


def test_same_fit_as_the_hand_written_spec():
    ids, t, amt, wt = _design()
    a = pmx.NonlinearMixedEffects.from_nmtran(STREAM)
    b = pmx.NonlinearMixedEffects(model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04],
                                  sigma=[0.01], eta=["CL", "V"], eta_model=["exponential", "exponential"],
                                  error="proportional", covariates=[("CL", 0, "power", 70.0, 0.75)], max_iter=3)
    dv = b.simulate(ids, t, AMT=amt, COV=wt, seed=3)
    a.fit(ids, t, dv, AMT=amt, COV=wt)
    b.fit(ids, t, dv, AMT=amt, COV=wt)
    assert np.array_equal(np.asarray(a.theta_), np.asarray(b.theta_)) and a.ofv_ == b.ofv_
    # NONMEM order: THETA(1) CL, THETA(2) V, THETA(3) the WT exponent
    nm = np.asarray(a.nm_theta_)
    assert nm.shape == (3,) and nm[0] == a.theta_[0] and nm[1] == a.theta_[1] and nm[2] == a.covariate_theta_[0]
    assert np.asarray(a.nm_omega_).shape == (2, 2) and np.asarray(a.nm_sigma_).shape == (1, 1)
    assert a.nm_parameter_names_[:3] == ["THETA(1)", "THETA(2)", "THETA(3)"] and "SIGMA(1,1)" in a.nm_parameter_names_
    assert isinstance(a.nm_bounds_message_, str)
    assert not hasattr(b, "nm_theta_")
    text = a.to_nmtran()
    assert isinstance(text, str) and "$THETA" in text and "$PROBLEM boundary" in text
    with pytest.raises(ValueError, match="from_nmtran"):
        b.to_nmtran()


def test_to_nmtran_before_fit():
    m = pmx.NonlinearMixedEffects.from_nmtran(STREAM)
    with pytest.raises(Exception, match="not fitted"):
        m.to_nmtran()
