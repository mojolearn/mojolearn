# SPDX-License-Identifier: Apache-2.0
"""The NM-TRAN reader at the Python boundary (`pharmacometrics.read_nmtran`, `NonlinearMixedEffects.from_nmtran` and
`to_nmtran`): what the old package's bindings/mojolearn/tests/test_nmtran_boundary.py (last at e8b04101e1^) checked
there and no current file did (audit parity-tests E, chunk 5): the returned specification (a dict and its keys), a
control stream read from a file, the refusal of a lag time other than ALAG1 naming its line, from_nmtran's constructor
values and its refusal of a value the control stream sets, the same fit as the hand-written estimator, the NONMEM-order
outputs, the written-back control stream and to_nmtran before fit or on an estimator not made by from_nmtran. The
parsing cases (every record form, the refusals by name and line, bounds and FIX, the NONMEM-order report) are the
native check src/checks/native_tests/nmtran_check.mojo. No reference answer is computed: NumPy lays out inputs only.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`); the file test writes only in its own tmp_path."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

pmx = ml.pharmacometrics
US = "\x1f"
IDENTICAL = ml.column()["numeric_mode"] != "fast"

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


def test_read_nmtran_is_public():
    assert "read_nmtran" in pmx.__all__ and "NonlinearMixedEffects" in pmx.__all__
    assert pmx.NonlinearMixedEffects is ml.NonlinearMixedEffects


def test_read_returns_the_spec():
    spec = pmx.read_nmtran(STREAM)
    assert isinstance(spec, dict)
    est = spec["estimator"]
    assert est["model"] == "one_compartment" and est["method"] == "focei" and est["error"] == "proportional"
    assert list(est["theta"]) == [2.0, 20.0] and list(est["omega"]) == [0.09, 0.04] and list(est["sigma"]) == [0.01]
    assert list(est["eta"]) == ["CL", "V"]
    assert [list(e) for e in est["covariates"]] == [["CL", 0, "power", 70.0, 0.75]]
    assert est["max_iter"] == 3 and est["covariance"] is True
    assert spec["columns"]["DV"] == 4 and [list(c) for c in spec["cov_columns"]] == [["WT", "WT", None]]
    assert spec["data"]["file"] == "data.csv" and spec["data"]["ignore"] == "@"
    assert spec["theta_lower"][0] == 0.0 and spec["theta_upper"][0] == float("inf")
    assert isinstance(spec["notes"], list)


def test_read_from_a_file(tmp_path):
    path = tmp_path / "run1.ctl"
    path.write_text(STREAM)
    spec = pmx.read_nmtran(str(path))
    assert spec["data"]["path"] == str(tmp_path / "data.csv")
    with pytest.raises(ValueError, match="cannot read"):
        pmx.read_nmtran(str(tmp_path / "missing.ctl"))


def test_a_lag_time_other_than_alag1_is_refused_with_its_line():
    with pytest.raises(ValueError, match="NM-TRAN") as info:
        pmx.read_nmtran(STREAM.replace("  S1 = V", "  S1 = V\n  ALAG2 = THETA(4)"))
    assert "lag time" in str(info.value) and "line" in str(info.value)


def test_from_nmtran_sets_the_constructor_values():
    m = pmx.NonlinearMixedEffects.from_nmtran(STREAM)
    assert isinstance(m, pmx.NonlinearMixedEffects)
    assert m.model == "one_compartment" and m.method == "focei" and m.max_iter == 3
    assert m.seed == 23456 and m.covariance_matrix == "sandwich"
    assert list(m.nmtran_spec_["estimator"]["theta"]) == [2.0, 20.0]
    # a value the control stream sets is refused as a keyword (the schema's doc of from_nmtran's parameters)
    with pytest.raises(TypeError):
        pmx.NonlinearMixedEffects.from_nmtran(STREAM, theta=[1.0, 1.0])
    with pytest.raises(TypeError):
        pmx.NonlinearMixedEffects.from_nmtran(STREAM, theta_fixed=[True, False])
    with pytest.raises(TypeError, match="unexpected keyword"):
        pmx.NonlinearMixedEffects.from_nmtran(STREAM, n_components=3)


@pytest.mark.skipif(not IDENTICAL, reason="the same fit to the bit is the identical mode's promise")
def test_same_fit_as_the_hand_written_spec():
    ids, t, amt, wt = _design()
    a = pmx.NonlinearMixedEffects.from_nmtran(STREAM)
    b = pmx.NonlinearMixedEffects(model="one_compartment", method="focei", theta=[2.0, 20.0], omega=[0.09, 0.04],
                                  sigma=[0.01], eta=US.join(("CL", "V")), eta_model="exponential",
                                  error="proportional", covariates=US.join(("CL", "0", "power", "70.0", "0.75")),
                                  max_iter=3)
    dv = b.simulate(ids, t, AMT=amt, COV=wt, seed=3)
    a.fit(ids, t, dv, AMT=amt, COV=wt)
    b.fit(ids, t, dv, AMT=amt, COV=wt)
    assert np.asarray(a.theta_).tobytes() == np.asarray(b.theta_).tobytes() and a.ofv_ == b.ofv_
    # NONMEM order: THETA(1) CL, THETA(2) V, THETA(3) the WT exponent
    nm = np.asarray(a.nm_theta_)
    th = np.asarray(a.theta_)
    assert nm.shape == (3,) and nm[0] == th[0] and nm[1] == th[1] and nm[2] == np.asarray(a.covariate_theta_)[0]
    assert np.asarray(a.nm_omega_).shape == (2, 2) and np.asarray(a.nm_sigma_).shape == (1, 1)
    names = [str(n) for n in a.nm_parameter_names_]
    assert names[:3] == ["THETA(1)", "THETA(2)", "THETA(3)"] and "SIGMA(1,1)" in names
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
