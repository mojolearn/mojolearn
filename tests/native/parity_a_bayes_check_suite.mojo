# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""MCMC samplers and UserModel at the public boundary (lane checks-a run 4, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests: python_capi/tests/test_parity_bayes.py on
origin/archive/python-tests-disaster-20261209 (from test_bayes_digest.py, test_bayes_mcmc.py, test_bayes_usermodel.py).
Every state is made by name (core/schema/bayes.json: a model, a sampler holding it, MCMC holding the sampler, each an
ESTIMATOR value as the C library passes a handle, capi/tests/smoke_p3mixbayes.h `p3mb_mcmc`); MCMC.run is the fit
without X with its keywords (rng_key, extra_fields, init_params); the queries are the typed MCMC wrapper's. No expected
value is computed: shapes, names, equalities of two runs and the refusals' words, as the old tests held them.

    0  oR20 test_mcmc_digest: digest of an unrun MCMC is refused; after run(3) it is 64 hex characters, unchanged by
       get_samples / get_extra_fields / summary, equal for a second run(3), different for run(4) (device='cpu': served
       on every column)
    1  oR21 test_extra_fields: run(1, extra_fields=(accept_prob, num_steps, tree_depth, potential_energy)):
       grouped fields in the order accept_prob, potential_energy, diverging, num_steps, tree_depth; accept_prob 2 x 20
       in [0, 1]; num_steps int64; tree_depth in [1, 10]; extra_fields=('energy_error',) refused "extra field"
    2  oR22 test_same_seed_same_draws_and_chains_are_independent_streams: the same seed gives the same draws; the
       first two chains of a 4-chain run are the 2-chain run; another seed differs
    3  oR23 test_hmc_and_rwm_and_thinning: HMC(num_steps=5) reports num_steps 5 for every draw;
       RandomWalkMetropolis(scale=0.5) with 21 samples and thinning 2 keeps 10 draws of x
    4  oR24 test_models_and_site_names: LinearRegressionModel sites coef, intercept, sigma (coef 10 x 2, sigma 10
       positive); LogisticRegressionModel(fit_intercept=False) site coef; HierarchicalNormalModel sites mu, tau, theta,
       eta (theta 10 x 8, tau positive)
    5  oR25 test_init_params: one (2,) or a (chains, 2) init runs; (3, 2) refused naming init_params; NaN refused
       naming finite
    6  oR26 test_refusals: a list for dense_mass, a postprocess_fn, rng_key 1.5, max_tree_depth=40, thinning above
       num_samples, a non-positive-definite covariance, labels outside 0 / 1, a negative sigma, get_samples before run:
       each refused in its words (the Python callable model and the extra positional argument are Python forms: C)
    7  oR27 test_saved_program_path: a program captured from an ops Session (-1/2 sum((x - m)^2)) and saved to a file
       is UserModel(path); its draws of theta are 20 x 2
    8  oR28 test_init_params_shape_is_the_unknowns: HMC over UserModel(record) runs with an init of its two unknowns,
       an init of three is refused naming init_params
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    has, expect_words, one_key, one_value, made, same_f64, same_bytes, field_shape, shape_is, ints2, ints3, kv_add,
)
from native.parity_a_files import scratch_dir, drop_dir
from mojo_api.member import (
    Member, Value, NamedOutputs, TreeValue, named_text, named_int, named_float, named_bool, named_none, named_array,
    named_texts,
)
from mojo_api.estimators_generated import MCMC, Session, Program
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I64

comptime PARITY_BAYES_CASES = 9


def _loc() -> List[Float64]:
    var v: List[Float64] = [1.0, -1.0]
    return v^


def _cov() -> List[Float64]:
    var v: List[Float64] = [1.0, 0.5, 0.5, 2.0]
    return v^


def _x6() -> List[Float64]:
    var v: List[Float64] = [0.1, 1.0, 0.5, -0.2, -0.3, 0.4, 0.9, 0.1, -0.6, -0.8, 0.2, 0.3]
    return v^


def _mvn(cov: List[Float64]) raises -> Member:
    var keys: List[String] = ["loc", "covariance_matrix"]
    var values = List[SchemaValue]()
    values.append(named_array(_loc(), 0))
    values.append(named_array(cov, 2))
    return made(String("MultivariateNormalModel"), keys, values)


def _sampler(kind: String, model: Member, keys: List[String], values: List[SchemaValue]) raises -> Member:
    """A sampler specification (NUTS, HMC, RandomWalkMetropolis) holding `model`, with its other settings."""
    var k = keys.copy()
    var v = values.copy()
    k.insert(0, String("model"))
    var all_values = List[SchemaValue]()
    all_values.append(model.estimator_value())
    for i in range(len(v)):  # small-loop(a sampler's settings)
        all_values.append(v[i].copy())
    return made(kind, k, all_values)


def _mcmc(sampler: Member, warmup: Int, samples: Int, chains: Int, keys: List[String],
          values: List[SchemaValue]) raises -> MCMC:
    var k: List[String] = ["sampler", "num_warmup", "num_samples", "num_chains"]
    var v = List[SchemaValue]()
    v.append(sampler.estimator_value())
    v.append(named_int(warmup))
    v.append(named_int(samples))
    v.append(named_int(chains))
    for i in range(len(keys)):  # small-loop(MCMC's other settings)
        k.append(keys[i])
        v.append(values[i].copy())
    return MCMC(wrapped=made(String("MCMC"), k, v))


def _run(mut m: MCMC, seed: Int, keys: List[String], values: List[SchemaValue]) raises:
    """MCMC.run(seed, **keywords): the fit without X (core/schema/bayes.json MCMC "fit", python_name run)."""
    var k = keys.copy()
    var v = values.copy()
    k.insert(0, String("rng_key"))
    var all_values = List[SchemaValue]()
    all_values.append(named_int(seed))
    for i in range(len(v)):  # small-loop(run's keywords)
        all_values.append(v[i].copy())
    m.member.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, k, all_values)


def _run_refusal(mut m: MCMC, seed_value: SchemaValue, keys: List[String], values: List[SchemaValue]) -> String:
    var k = keys.copy()
    k.insert(0, String("rng_key"))
    var v = List[SchemaValue]()
    v.append(seed_value.copy())
    for i in range(len(values)):  # small-loop(run's keywords)
        v.append(values[i].copy())
    try:
        m.member.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, k, v)
    except problem:
        return String(problem)
    return String("")


def _none_k() -> List[String]:
    return List[String]()


def _none_v() -> List[SchemaValue]:
    return List[SchemaValue]()


def _names(r: NamedOutputs) raises -> List[String]:
    return r.names()


def _names_are(r: NamedOutputs, want: List[String]) raises -> Bool:
    var got = _names(r)
    if len(got) != len(want):
        return False
    for i in range(len(want)):  # small-loop(names)
        if got[i] != want[i]:
            return False
    return True


def _nuts_mcmc(warmup: Int, samples: Int, chains: Int, keys: List[String], values: List[SchemaValue]) raises -> MCMC:
    var model = _mvn(_cov())
    var nuts = _sampler(String("NUTS"), model, _none_k(), _none_v())
    return _mcmc(nuts, warmup, samples, chains, keys, values)


# ---- 0 digest_


def _digest_run(seed: Int) raises -> MCMC:
    var m = _nuts_mcmc(20, 8, 2, one_key("device"), one_value(named_text("cpu")))
    _run(m, seed, _none_k(), _none_v())
    return m^


def _digest() raises:
    var unrun = _nuts_mcmc(20, 8, 1, _none_k(), _none_v())
    var problem = String("")
    try:
        _ = unrun.digest()
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "an MCMC that has not run answered a digest")
    var a = _digest_run(3)
    var first = a.digest()
    require(first.byte_length() == 64, "digest_ is not 64 hex characters: " + first)
    _ = a.get_samples()
    _ = a.get_extra_fields(group_by_chain=Optional[Bool](True))
    _ = a.summary()
    require(a.digest() == first, "a query changed digest_")
    require(_digest_run(3).digest() == first, "a second run(3) gives another digest_")
    require(_digest_run(4).digest() != first, "run(4) gives run(3)'s digest_")


# ---- 1 extra fields


def _extra_fields() raises:
    var m = _nuts_mcmc(30, 20, 2, _none_k(), _none_v())
    var wanted: List[String] = ["accept_prob", "num_steps", "tree_depth", "potential_energy"]
    _run(m, 1, one_key("extra_fields"), one_value(named_texts(wanted)))
    var e = m.get_extra_fields(group_by_chain=Optional[Bool](True))
    var order: List[String] = ["accept_prob", "potential_energy", "diverging", "num_steps", "tree_depth"]
    require(_names_are(e, order), "the extra fields are not accept_prob, potential_energy, diverging, num_steps, "
            + "tree_depth in that order")
    var acc = e.f64(String("accept_prob"))
    require(len(acc) == 40 and shape_is(field_shape(e, String("accept_prob")), ints2(2, 20)), "accept_prob is not 2 x 20")
    for i in range(40):  # small-loop(draws)
        require(acc[i] >= 0.0 and acc[i] <= 1.0, "accept_prob " + String(acc[i]) + " is outside [0, 1]")
    require(e.dtype_of(String("num_steps")) == MEMBER_I64, "num_steps is not int64")
    var depth = e.f64(String("tree_depth"))
    for i in range(len(depth)):  # small-loop(draws)
        require(depth[i] >= 1.0 and depth[i] <= 10.0, "tree_depth " + String(depth[i]) + " is outside [1, 10]")
    var bad: List[String] = ["energy_error"]
    expect_words(_run_refusal(m, named_int(1), one_key("extra_fields"), one_value(named_texts(bad))), "extra field",
                 "extra_fields=('energy_error',)")


# ---- 2 seeds and chain streams


def _draws(chains: Int, seed: Int) raises -> List[Float64]:
    var m = _nuts_mcmc(40, 30, chains, _none_k(), _none_v())
    _run(m, seed, _none_k(), _none_v())
    return m.get_samples(group_by_chain=Optional[Bool](True)).f64(String("x"))


def _streams() raises:
    var a = _draws(2, 5)
    require(len(a) == 2 * 30 * 2, "2 chains x 30 draws x 2 are not 120 values")
    require(same_f64(a, _draws(2, 5)), "the same seed gave other draws")
    var four = _draws(4, 5)
    var head = List[Float64](capacity=len(a))
    for i in range(len(a)):  # small-loop(the first two chains' values, chain-major)
        head.append(four[i])
    require(same_f64(head, a), "chains 0 and 1 of a 4-chain run are not the 2-chain run")
    require(not same_f64(a, _draws(2, 6)), "another seed gave the same draws")


# ---- 3 HMC num_steps, RWM thinning


def _hmc_rwm() raises:
    var model = _mvn(_cov())
    var hmc = _sampler(String("HMC"), model, one_key("num_steps"), one_value(named_int(5)))
    var m = _mcmc(hmc, 30, 20, 2, _none_k(), _none_v())
    var steps: List[String] = ["num_steps"]
    _run(m, 0, one_key("extra_fields"), one_value(named_texts(steps)))
    var n = m.get_extra_fields().f64(String("num_steps"))
    require(len(n) == 40, "num_steps of 2 x 20 draws")
    for i in range(40):  # small-loop(draws)
        require(n[i] == 5.0, "HMC(num_steps=5) reports " + String(n[i]) + " steps")
    var rwm = _sampler(String("RandomWalkMetropolis"), model, one_key("scale"), one_value(named_float(0.5)))
    var r = _mcmc(rwm, 10, 21, 1, one_key("thinning"), one_value(named_int(2)))
    _run(r, 0, _none_k(), _none_v())
    require(len(r.get_samples().f64(String("x"))) == 20, "21 samples thinned by 2 do not keep 10 draws of x")


# ---- 4 models and site names


def _models() raises:
    var y: List[Float64] = [1.2, 0.4, -0.1, 1.5, -1.0, 0.6]
    var lk: List[String] = ["X", "y"]
    var lv = List[SchemaValue]()
    lv.append(named_array(_x6(), 2))
    lv.append(named_array(y, 0))
    var lin_model = made(String("LinearRegressionModel"), lk, lv)
    var lin = _mcmc(_sampler(String("NUTS"), lin_model, _none_k(), _none_v()), 30, 10, 1, _none_k(), _none_v())
    _run(lin, 0, _none_k(), _none_v())
    var s = lin.get_samples()
    var lin_names: List[String] = ["coef", "intercept", "sigma"]
    require(_names_are(s, lin_names), "LinearRegressionModel's sites are not coef, intercept, sigma")
    require(len(s.f64(String("coef"))) == 20, "coef is not 10 x 2")
    var sigma = s.f64(String("sigma"))
    require(len(sigma) == 10, "sigma is not 10 draws")
    for i in range(10):  # small-loop(draws)
        require(sigma[i] > 0.0, "a sigma draw is not positive")
    var yb: List[Float64] = [1, 0, 0, 1, 0, 1]
    var gk: List[String] = ["X", "y", "fit_intercept"]
    var gv = List[SchemaValue]()
    gv.append(named_array(_x6(), 2))
    gv.append(named_array(yb, 0))
    gv.append(named_bool(False))
    var logit_model = made(String("LogisticRegressionModel"), gk, gv)
    var lo = _mcmc(_sampler(String("NUTS"), logit_model, _none_k(), _none_v()), 30, 10, 1, _none_k(), _none_v())
    _run(lo, 0, _none_k(), _none_v())
    var only: List[String] = ["coef"]
    require(_names_are(lo.get_samples(), only), "LogisticRegressionModel(fit_intercept=False)'s site is not coef")
    var y8: List[Float64] = [28, 8, -3, 7, -1, 1, 18, 12]
    var s8: List[Float64] = [15, 10, 16, 11, 9, 11, 10, 18]
    var hk: List[String] = ["y", "sigma"]
    var hv = List[SchemaValue]()
    hv.append(named_array(y8, 0))
    hv.append(named_array(s8, 0))
    var h_model = made(String("HierarchicalNormalModel"), hk, hv)
    var h = _mcmc(_sampler(String("NUTS"), h_model, _none_k(), _none_v()), 30, 10, 1, _none_k(), _none_v())
    _run(h, 0, _none_k(), _none_v())
    var hs = h.get_samples()
    var h_names: List[String] = ["mu", "tau", "theta", "eta"]
    require(_names_are(hs, h_names), "HierarchicalNormalModel's sites are not mu, tau, theta, eta")
    require(len(hs.f64(String("theta"))) == 80, "theta is not 10 x 8")
    var tau = hs.f64(String("tau"))
    for i in range(len(tau)):  # small-loop(draws)
        require(tau[i] > 0.0, "a tau draw is not positive")


# ---- 5 init_params


def _init_params() raises:
    var m = _nuts_mcmc(5, 5, 2, _none_k(), _none_v())
    var one: List[Float64] = [0.5, 0.5]
    _run(m, 0, one_key("init_params"), one_value(named_array(one, 0)))
    var per_chain = List[Float64](length=4, fill=0.0)
    _run(m, 0, one_key("init_params"), one_value(named_array(per_chain, 2)))
    var three = List[Float64](length=6, fill=0.0)
    expect_words(_run_refusal(m, named_int(0), one_key("init_params"), one_value(named_array(three, 2))), "init_params",
                 "init_params of 3 x 2 for 2 chains")
    var nan: List[Float64] = [Float64(0.0) / Float64(0.0), 0.0]
    expect_words(_run_refusal(m, named_int(0), one_key("init_params"), one_value(named_array(nan, 0))), "finite",
                 "a NaN init_params")


# ---- 6 refusals


def _construct_or_run(sampler_keys: List[String], sampler_values: List[SchemaValue], model: Member,
                      mcmc_keys: List[String], mcmc_values: List[SchemaValue], samples: Int) -> String:
    """The refusal of NUTS(model, **sampler) inside MCMC(num_warmup=5, num_samples=samples, **mcmc).run(0), at
    construction or at the run (the schema's stage decides which)."""
    try:
        var nuts = _sampler(String("NUTS"), model, sampler_keys, sampler_values)
        var m = _mcmc(nuts, 5, samples, 1, mcmc_keys, mcmc_values)
        _run(m, 0, _none_k(), _none_v())
    except problem:
        return String(problem)
    return String("")


def _refusals() raises:
    var mvn = _mvn(_cov())
    expect_words(_construct_or_run(one_key("dense_mass"), one_value(named_array(_loc(), 0)), mvn, _none_k(), _none_v(),
                                   5), "dense_mass", "NUTS(dense_mass=[...])")
    expect_words(_construct_or_run(_none_k(), _none_v(), mvn, one_key("postprocess_fn"),
                                   one_value(named_text("identity")), 5), "postprocess_fn", "MCMC(postprocess_fn=...)")
    var plain = _nuts_mcmc(5, 5, 1, _none_k(), _none_v())
    expect_words(_run_refusal(plain, named_float(1.5), _none_k(), _none_v()), "rng_key", "run(1.5)")
    expect_words(_construct_or_run(one_key("max_tree_depth"), one_value(named_int(40)), mvn, _none_k(), _none_v(), 5),
                 "max_tree_depth", "NUTS(max_tree_depth=40)")
    expect_words(_construct_or_run(_none_k(), _none_v(), mvn, one_key("thinning"), one_value(named_int(4)), 3),
                 "thinning", "thinning 4 over 3 samples")
    var neg: List[Float64] = [-1.0, -0.5, -0.5, -2.0]
    expect_words(_construct_or_run(_none_k(), _none_v(), _mvn(neg), _none_k(), _none_v(), 5), "positive definite",
                 "a negative covariance")
    var y: List[Float64] = [1.2, 0.4, -0.1, 1.5, -1.0, 0.6]
    var gk: List[String] = ["X", "y"]
    var gv = List[SchemaValue]()
    gv.append(named_array(_x6(), 2))
    gv.append(named_array(y, 0))
    var logit = made(String("LogisticRegressionModel"), gk, gv)
    expect_words(_construct_or_run(_none_k(), _none_v(), logit, _none_k(), _none_v(), 5), "0 and 1",
                 "logistic labels outside 0 / 1")
    var y8: List[Float64] = [28, 8, -3, 7, -1, 1, 18, 12]
    var neg_s8: List[Float64] = [-15, -10, -16, -11, -9, -11, -10, -18]
    var hk: List[String] = ["y", "sigma"]
    var hv = List[SchemaValue]()
    hv.append(named_array(y8, 0))
    hv.append(named_array(neg_s8, 0))
    var h = made(String("HierarchicalNormalModel"), hk, hv)
    expect_words(_construct_or_run(_none_k(), _none_v(), h, _none_k(), _none_v(), 5), "sigma must be positive",
                 "a negative sigma")
    var unrun = _nuts_mcmc(5, 5, 1, _none_k(), _none_v())
    var problem = String("")
    try:
        var r = unrun.get_samples()
        _ = r.result
    except error:
        problem = String(error)
    expect_words(problem, "run", "get_samples before run")


# ---- 7 / 8 UserModel


def _gauss_record() -> SchemaValue:
    """The old GAUSS_INTS record of -1/2 sum((x - m)^2), x (2,), m = (0.5, -1.0) a parameter: the tuple (int_words,
    float_words, parameters) as ONE TREE value (bayes/bayes_schema.mojo `bayes_program_record_plan`)."""
    var ints: List[Int] = [1, 1, 1, 2, 1, 1, 2, 4, 3, 2, 0, -1, 0, 0, 4, 2, 1, 1, 0, 0, 15, 1, 2, 1, -1, 0, 12, 1, 3,
                           0, 1, 1, 4, 2, 1, 1]
    var t = TreeValue()
    t.tuple(3)
    t.list(len(ints))
    for i in range(len(ints)):  # small-loop(the record's words)
        t.integer(ints[i])
    t.list(1)
    t.real(-0.5)
    t.list(2)
    t.real(0.5)
    t.real(-1.0)
    return t.value()


def _saved_program() raises:
    var directory = scratch_dir(String("usermodel"))
    var path = directory + "/gauss.mlp"
    try:
        var s = Session()
        var zeros = List[Float32](length=2, fill=0.0)
        var m = List[Float32]()
        m.append(0.5)
        m.append(-1.0)
        var w = List[Int64]()
        _ = s.tensor(w, MemberMatrix(Int(zeros.unsafe_ptr()), 2, 0, MEMBER_F32))
        var x = Int(w[0])
        _ = s.tensor(w, MemberMatrix(Int(m.unsafe_ptr()), 2, 0, MEMBER_F32))
        var mt = Int(w[0])
        _ = len(zeros) + len(m)
        _ = s.sub(w, input=Optional[Int](x), other=Optional[Int](mt))
        var r = Int(w[0])
        _ = s.mul(w, input=Optional[Int](r), other=Optional[Int](r))
        var sq = Int(w[0])
        _ = s.sum(w, input=Optional[Int](sq))
        var total = Int(w[0])
        _ = s.scale(w, input=Optional[Int](total), factor=Optional[Float64](-0.5))
        var logp = Int(w[0])
        var ins: List[Int64] = [Int64(x)]
        var outs: List[Int64] = [Int64(logp)]
        var program = Program(wrapped=s.capture(inputs=Optional[List[Int64]](ins^), outputs=Optional[List[Int64]](outs^)))
        _ = program.save(path=Optional[String](path))
        var user = made(String("UserModel"), one_key("program"), one_value(named_text(path)))
        var mc = _mcmc(_sampler(String("NUTS"), user, _none_k(), _none_v()), 20, 10, 2, _none_k(), _none_v())
        _run(mc, 3, _none_k(), _none_v())
        var theta = mc.get_samples()
        require(theta.index(String("theta")) >= 0 and len(theta.f64(String("theta"))) == 40,
                "UserModel(path)'s draws of theta are not 20 x 2")
    except error:
        drop_dir(directory)
        raise error^
    drop_dir(directory)


def _user_init() raises:
    var user = made(String("UserModel"), one_key("program"), one_value(_gauss_record()))
    var hmc = _sampler(String("HMC"), user, one_key("num_steps"), one_value(named_int(3)))
    var m = _mcmc(hmc, 0, 5, 1, _none_k(), _none_v())
    var two = List[Float64](length=2, fill=0.0)
    _run(m, 1, one_key("init_params"), one_value(named_array(two, 0)))
    var three = List[Float64](length=3, fill=0.0)
    expect_words(_run_refusal(m, named_int(1), one_key("init_params"), one_value(named_array(three, 0))), "init_params",
                 "an init of three values for two unknowns")


def bayes_case(index: Int) raises:
    if index == 0:
        _digest()
    elif index == 1:
        _extra_fields()
    elif index == 2:
        _streams()
    elif index == 3:
        _hmc_rwm()
    elif index == 4:
        _models()
    elif index == 5:
        _init_params()
    elif index == 6:
        _refusals()
    elif index == 7:
        _saved_program()
    else:
        _user_init()


def run_checks() raises:
    check_cases_serial("parity_a bayes", PARITY_BAYES_CASES, bayes_case)


def test_mcmc_samplers_and_user_models() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
