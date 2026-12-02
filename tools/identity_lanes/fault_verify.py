# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ENDPOINTS NO LANE RAN (lane fault-verify, 2026-12-02; RECORD OWED: the release's one verification records them).
#
# Andrew, 2026-12-02: every exposed API endpoint is verified on its CPU, GPU and digest paths, each with a fault
# injection arm that verify catches. tools/verification_endpoints.py --write refused 61 public endpoints that no lane
# called: the `check`, `digest_` and `training_digest_` of the survx and causal classes and `LanguageModelInference.loss`
# (the layers' `digest_` / `training_digest_` are generic-digest-sequence's, declared in coverage_endpoints_declared.tsv;
# `gpu_arch` and `OverlapResult.check` answer nothing numerical, verification_endpoints.py NON_NUMERICAL_ENDPOINTS).
# The census and the gap table: docs/plans/FAULT_VERIFY_GAPS_2026-12-02.tsv.
#
# One lane per family, so a change to one family records only its own lanes (bindings/lane_tests/fault_verify.json):
#   fn-survx-digest          digest_ and training_digest_ of the seven survx classes, each read twice (stable)
#   fn-survx-check           `check` of the survx classes: this side's answer digest, the verdict enforced
#   fn-causal-check          `check` of the causal classes, and OverlapResult's digest_ and training_digest_
#   fn-seqmc-digest          digest_ and training_digest_ of CategoricalHMM, GaussianHMM and ParticleFilter
#   fn-lowbit-unpack         lowbit.unpack of a packed weight dict, bf16 and int8 (lane_accounting: no lane at all)
#   byte-lm-host-infer-loss  LanguageModelInference.loss beside loss_bits (CPU only, as the class is)
# Their arms are rows of tools/identity_lanes/coverage_sabotage.tsv (block "lane fault-verify"), among them the digest
# mechanism's own fault, coverage-core-fitted_digest_stale (a digest that no longer covers the last fitted field).
#
# `check` runs both devices in this process (python/mojolearn/_check_both.py): a fault in one device's code moves the
# other side's twin too and the verdict refuses on both sides, so only cpu+gpu arms (one body, both columns) name the
# check lanes. A one-sided fault is caught by the family's own lanes and by fn-survx-digest.
#
# Fixtures are the families' own generators (survx.py `_survx_fixture`, causal.py `_causal_fixture`), called at run
# time when every fragment is loaded; light, seeded, IEEE adds, multiplies, divides and rounding only.
#
# tools/identity_break.py executes this file in its own namespace (`_load_lane_fragments`): every lane name is
# literal, nothing existing is rebound, every helper is prefixed `_fault_verify_`.
#
# Each lane is one independent unit (its own fixture and models, nothing mutable shared); the classes inside a lane are
# a few bounded fits and run in order, the cell being the unit the recorder spreads over the cores.

_FAULT_VERIFY_BATCH_NA = ("n/a:verification-endpoint (the lane reads a fitted model's digest or its two-device check; "
                          "a row subset is another fit, so there is no row-wise batch proposition)")
#: the four accelerated failure time classes, one fit each
_FAULT_VERIFY_AFT = ("WeibullAFTFitter", "ExponentialAFTFitter", "LogNormalAFTFitter", "LogLogisticAFTFitter")


def _fault_verify_hex(text):
    """A hex digest string as its UTF-8 bytes (one part)."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)


def _fault_verify_digests(label, model, answer=None):
    """digest_ and training_digest_ of `model`: digest_ is read twice and must agree, and after `answer()` (a
    read-only call of the fitted model) once more and must still agree."""
    first = model.digest_
    if model.digest_ != first:
        raise AssertionError(f"{label}: digest_ read twice gives two values")
    training = model.training_digest_
    if answer is not None:
        answer()
        if model.digest_ != first:
            raise AssertionError(f"{label}: digest_ moves across a read-only call")
    return _h(_fault_verify_hex(first), _fault_verify_hex(training))


def _fault_verify_side(result, side, label, failed):
    """This side's output digest from one `check` result, or None with the reason appended to `failed`: a
    MISMATCH, a NOT RUN with a reason, or (on an installation without a GPU) the CPU side's digest."""
    from mojolearn import _check_both as cb
    sides = result.get("sides") or {}
    if result.get("ran"):
        if not result["verdict"]["match"]:
            failed.append(f"{label}: {cb.verdict_line(result['verdict'])}")
            return None
    elif not (side == "cpu" and result.get("gpu_side") == cb.NOT_APPLICABLE and "cpu" in sides):
        failed.append(f"{label}: NOT RUN: {result.get('reason')}"[:400])
        return None
    return _h(np.frombuffer(bytes.fromhex(sides[side]["digest"]), dtype=np.uint8))


def _fault_verify_check(parts, failed, side, label, model, given, method):
    """`model.check(given, method=method)`, its report kept out of the record; this side's digest is the part."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = model.check(given, method=method)
    except Exception as exc:  # noqa: BLE001 -- a failure of check, collected and raised by the lane
        failed.append(f"{label}.check raised {type(exc).__name__}: {' '.join(str(exc).split())[:240]}")
        return
    part = _fault_verify_side(result, side, label, failed)
    if part is not None:
        parts[label] = part


def _fault_verify_refusal(label, call):
    """The part of an endpoint that refuses by its signature on every side: the exception type and its words (the
    same on both sides, so a one-sided or different refusal is a digest difference); a call that does NOT refuse
    fails the cell (the refusal it recorded is gone and the endpoint needs its real part)."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            call()
    except TypeError as exc:
        return f"n/a:refused:{type(exc).__name__}:{' '.join(str(exc).split())[:200]}"
    raise AssertionError(f"{label}: the recorded refusal is gone; give the endpoint its answer part")


@lane("fn-survx-digest")
def _(ml, X, yc, yr, Xh=None):
    """digest_ and training_digest_ of every survx class (lane fault-verify, 2026-12-02; RECORD OWED): 200 subjects
    of `_survx_fixture`; AalenJohansenFitter (cause 1), FineGrayFitter (cause 1), CauseSpecificCoxFitter and the four
    accelerated failure time models (an event is code 1 or 2). Each digest_ is read twice, then once more after a
    read-only answer, and must not move; the part is digest_ and training_digest_. Both sides. Arms:
    coverage-core-fitted_digest_stale, fv-survx-digest-aj-increment, -cox-gradient, -aft-start-mean (cpu+gpu) and
    fv-survx-digest-aft-rows-gpu (gpu)."""
    Xs, dur, codes, _ent, _w = _survx_fixture(200, "fn-survx-digest")
    ev = (codes > 0.0).astype(np.float64)
    at = np.array([0.5, 2.5, 8.0])
    X16 = Xs[:16]
    parts = {}
    aj = ml.AalenJohansenFitter().fit(dur, codes, event_of_interest=1)
    parts["AalenJohansenFitter"] = _fault_verify_digests("AalenJohansenFitter", aj,
                                                         lambda: aj.cumulative_density_at_times(at))
    fg = ml.FineGrayFitter().fit(Xs, dur, codes, event_of_interest=1)
    parts["FineGrayFitter"] = _fault_verify_digests("FineGrayFitter", fg,
                                                    lambda: fg.predict_cumulative_incidence(X16, times=at))
    cs = ml.CauseSpecificCoxFitter().fit(Xs, dur, codes)
    parts["CauseSpecificCoxFitter"] = _fault_verify_digests(
        "CauseSpecificCoxFitter", cs, lambda: cs.predict_cumulative_incidence(X16, times=at, event_of_interest=1))
    for name in _FAULT_VERIFY_AFT:  # driver-loop: over the four AFT classes, one bounded fit each
        m = getattr(ml, name)().fit(Xs, dur, ev)
        parts[name] = _fault_verify_digests(name, m, lambda: m.predict_median(X16))
    return _fit(parts)


@lane("fn-survx-check")
def _(ml, X, yc, yr, Xh=None):
    """`check` of the survx classes (lane fault-verify, 2026-12-02; RECORD OWED): 200 subjects of `_survx_fixture`;
    each class fitted on this side, then `model.check(...)` answers on the GPU and on the CPU twin from the same fitted
    state and compares; the part is this side's answer digest and a MISMATCH or a NOT RUN fails the cell.
    AalenJohansenFitter: cumulative_density_at_times at five times; FineGrayFitter: predict_cumulative_incidence of 16
    subjects; the AFT models: predict_median of 16 subjects. CauseSpecificCoxFitter's only answer,
    predict_cumulative_incidence, requires `event_of_interest`, which `check` does not pass: its part is that refusal
    (the same on both sides). Both sides. Arms (cpu+gpu: a one-sided fault moves both sides of check):
    fv-survx-check-aj-read, -fg-predict, -aft-percentile."""
    side = _lane_side()
    Xs, dur, codes, _ent, _w = _survx_fixture(200, "fn-survx-check")
    ev = (codes > 0.0).astype(np.float64)
    at = np.array([0.0, 0.5, 2.5, 5.0, 8.0])
    X16 = np.ascontiguousarray(Xs[:16])
    parts, failed = {}, []
    _fault_verify_check(parts, failed, side, "AalenJohansenFitter",
                        ml.AalenJohansenFitter().fit(dur, codes, event_of_interest=1), at,
                        "cumulative_density_at_times")
    _fault_verify_check(parts, failed, side, "FineGrayFitter",
                        ml.FineGrayFitter().fit(Xs, dur, codes, event_of_interest=1), X16,
                        "predict_cumulative_incidence")
    cs = ml.CauseSpecificCoxFitter().fit(Xs, dur, codes)
    parts["CauseSpecificCoxFitter"] = _fault_verify_refusal(
        "CauseSpecificCoxFitter.check", lambda: cs.check(X16, method="predict_cumulative_incidence"))
    for name in _FAULT_VERIFY_AFT:  # driver-loop: over the four AFT classes, one bounded fit and check each
        _fault_verify_check(parts, failed, side, name, getattr(ml, name)().fit(Xs, dur, ev), X16, "predict_median")
    if failed:
        raise AssertionError(f"fn-survx-check ({side} side): " + "; ".join(failed))
    return _fit(parts)


@lane("fn-causal-check")
def _(ml, X, yc, yr, Xh=None):
    """`check` of the causal classes and OverlapResult's digests (lane fault-verify, 2026-12-02; RECORD OWED): 240
    rows of 3 covariates of `_causal_fixture`; each class fitted on this side, then `model.check(...)` answers on the
    GPU and on the CPU twin from the same fitted state and compares; the part is this side's answer digest and a
    MISMATCH or a NOT RUN fails the cell. LogisticRegressionPropensityModel, SLearner, TLearner, XLearner: predict of
    40 rows; DRLearner: effect of 40 rows; IPWEstimator: conf_int at level 0.9; NearestNeighborMatch (after
    estimate_att on a score in thousandths): att_interval at level 0.9. OverlapResult (overlap_diagnostics of the
    fitted scores): digest_ (read twice) and training_digest_. Both sides. Arms (cpu+gpu): fv-causal-check-propensity,
    -dr-pseudo, -ipw-hajek, -match-tie, -x-impute, and coverage-core-fitted_digest_stale (OverlapResult)."""
    side = _lane_side()
    Xc, t, y = _causal_fixture(240, 3, "fn-causal-check")
    Xq = np.ascontiguousarray(Xc[:40])
    parts, failed = {}, []
    _fault_verify_check(parts, failed, side, "LogisticRegressionPropensityModel",
                        ml.LogisticRegressionPropensityModel(C=10.0).fit(Xc, t), Xq, "predict")
    _fault_verify_check(parts, failed, side, "IPWEstimator", ml.IPWEstimator().fit(Xc, t, y), 0.1, "conf_int")
    _fault_verify_check(parts, failed, side, "DRLearner", ml.DRLearner(random_state=3).fit(y, t, X=Xc), Xq, "effect")
    score = np.round(0.5 + 0.3 * Xc[:, 0].astype(np.float64) / (1.0 + np.abs(Xc[:, 0].astype(np.float64))), 3)
    match = ml.NearestNeighborMatch(caliper=0.05, random_state=9)
    match.estimate_att(y, score, t)
    _fault_verify_check(parts, failed, side, "NearestNeighborMatch", match, 0.1, "att_interval")
    _fault_verify_check(parts, failed, side, "SLearner", ml.SLearner().fit(y, t, X=Xc), Xq, "predict")
    _fault_verify_check(parts, failed, side, "TLearner", ml.TLearner().fit(y, t, X=Xc), Xq, "predict")
    _fault_verify_check(parts, failed, side, "XLearner",
                        ml.XLearner(propensity_model=ml.LogisticRegressionPropensityModel(C=10.0)).fit(y, t, X=Xc),
                        Xq, "predict")
    p, _model = ml.compute_propensity_score(Xc, t)
    overlap = ml.overlap_diagnostics(Xc, t, p)
    parts["OverlapResult"] = _fault_verify_digests("OverlapResult", overlap)
    if failed:
        raise AssertionError(f"fn-causal-check ({side} side): " + "; ".join(failed))
    return _fit(parts)


@lane("fn-seqmc-digest")
def _(ml, X, yc, yr, Xh=None):
    """digest_ and training_digest_ of the sequential-models classes (lane fault-verify, 2026-12-02; RECORD OWED):
    CategoricalHMM (100 symbols of 4 in three sequences, 3 states, five iterations), GaussianHMM (100 rows of 2
    features in two sequences, 2 states, five iterations) and a bootstrap ParticleFilter (LinearGauss, 64 particles,
    30 steps). Each digest_ is read twice, then once more after a read-only answer, and must not move; the part is
    digest_ and training_digest_ (the HMMs' iteration records, the filter's nothing). Both sides. Arms:
    coverage-core-fitted_digest_stale, fv-seqmc-digest-hmm-mstep, -pf-move (cpu+gpu), -hmm-mstep-gpu (gpu),
    -hmm-cpu (cpu)."""
    sym = _seqmc_symbols(100, 4, "fn-seqmc-digest:s")
    s_len = np.array([40, 25, 35])
    xg = _seqmc_regimes(100, 2, "fn-seqmc-digest:x")
    g_len = np.array([60, 40])
    y30 = _hw((30,), "fn-seqmc-digest:y", -2.0, 2.0)
    cat = ml.CategoricalHMM(n_components=3, n_iter=5, tol=0.0, random_state=7).fit(sym, s_len)
    gau = ml.GaussianHMM(n_components=2, n_iter=5, tol=0.0).fit(xg, g_len)
    pf = ml.ParticleFilter(ml.LinearGauss(), N=64, random_state=3)
    pf.filter(y30)
    return _fit(dict(
        CategoricalHMM=_fault_verify_digests("CategoricalHMM", cat, lambda: cat.score(sym, s_len)),
        GaussianHMM=_fault_verify_digests("GaussianHMM", gau, lambda: gau.score(xg, g_len)),
        ParticleFilter=_fault_verify_digests("ParticleFilter", pf)))


@lane("fn-lowbit-unpack")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.lowbit.unpack (`materialize`), the dict form no lane called (lane fault-verify, 2026-12-02; RECORD
    OWED): two 16 x 8 float32 projection weights and a 1-D bias from the hashed stream, packed to bf16 and to int8
    (`lowbit.pack`), then unpacked; the part is each float32 tensor in name order and the stored format, and the bias
    must come back unchanged (a non-packed tensor passes through). Both sides. Arms: fv-lowbit-unpack-from-bf16-cpu
    (cpu), fv-lowbit-unpack-gemm-lowbit (gpu)."""
    w = {"a.weight": _hw((16, 8), "fn-lowbit-unpack:a", -0.5, 0.5),
         "b.weight": _hw((16, 8), "fn-lowbit-unpack:b", -2.0, 2.0),
         "a.bias": _hw((16,), "fn-lowbit-unpack:c", -1.0, 1.0)}
    parts = {}
    for fmt in ("bf16", "int8"):  # driver-loop: over the two storage formats
        out, stored = ml.lowbit.unpack(ml.lowbit.pack(w, fmt))
        if not np.array_equal(np.asarray(out["a.bias"]), w["a.bias"]):
            raise AssertionError(f"fn-lowbit-unpack: the unpacked bias moved ({fmt})")
        parts[fmt] = _h(*[np.ascontiguousarray(np.asarray(out[k], dtype=np.float32)) for k in sorted(out)],
                        np.frombuffer(str(stored).encode("utf-8"), dtype=np.uint8))
    return _fit(parts)


@lane("byte-lm-host-infer-loss")
def _(ml, X, yc, yr, Xh=None):
    """LanguageModelInference.loss (lane fault-verify, 2026-12-02; RECORD OWED): the reference (unthreaded) arm of
    byte-lm-host-infer, the same starting weights; the mean next-token loss as a float, beside loss_bits. CPU only: LanguageModelInference is a CPU inference class on every
    installation. Arm: fv-byte-lm-loss-ce-divisor (cpu)."""
    shape = ml.ByteLanguageModelConfig()
    _, flat = _byte_lm_params(shape)
    m = _built(ml.LanguageModelInference(flat, shape=shape, threaded=False),
               parameters=flat, threaded=False, threads=None)
    ids = _ids(X, shape.batch, shape.length + 1)
    loss = np.asarray([m.loss(ids)], dtype=np.float64)
    return _fit(dict(loss=_h(loss), loss_bits=_h(np.uint32(m.loss_bits(ids)))))


_one_sided("byte-lm-host-infer-loss", missing="gpu",
           reason="LanguageModelInference is a CPU inference class on every installation")
_batch_decl(_FAULT_VERIFY_BATCH_NA, "fn-survx-digest", "fn-survx-check", "fn-causal-check", "fn-seqmc-digest",
            "fn-lowbit-unpack", "byte-lm-host-infer-loss")
