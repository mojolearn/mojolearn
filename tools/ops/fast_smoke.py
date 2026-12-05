#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FAST SMOKE CASES: what `numeric_mode='fast'` promises, asked of an INSTALLED wheel, one case per process
(tools/ops/wheel_verify_smoke.py `fast`, SMOKE_NUMERIC_MODE=fast; lane fast-tier-fix-1, 2026-11-29).

    fast_smoke.py list                     JSON: every case with what this install must answer, and the coverage
    fast_smoke.py run CASE --json PATH     one case; its record at PATH; exit 0 when it answered what fast promises

Run by the venv's interpreter with `-I` from an empty directory, so it imports only the installed package (and this
file, by path). It is a testing tool, never product execution: NumPy here scores results, it computes no product
value. It compares no bits: `fast` promises speed and quality that does not go down, never the same bits
(AGENTS.md "`fast` needs no identical anything"). What each case asks:

  FIT CASES, one per family the installed fast tier carries kernels for: one small GPU fit and query in `fast` and the
  same in `identical`, in one process (both tiers load side by side), on the identity harness's own light fixture
  (`mojolearn._identity_break.fixture("base")`, 20000 x 16 float32, its held-out rows and the labels of its rule). The
  fast arm passes when its outputs are finite, have the identical arm's shapes, its estimator reads back
  `numeric_mode_used() == 'fast'` and `vendor_used()` the installation's GPU vendor, and its quality number is within
  the case's stated band of the identical arm's on the same data: QUALITY_ABS for accuracy and R^2 (fast >= identical
  - 0.05), QUALITY_REL for unbounded scores (fast >= identical - 0.05 x |identical|), AGREE_REL for a transform with no
  quality number (max |fast - identical| <= 0.01 x max |identical|). A case whose family the installed fast tier does
  NOT carry (its binding absent from the fast tier directory, or a route `_backend.FAST_ROUTE_VENDORS` does not
  connect on this vendor) is asked for the by-name refusal instead ("this build has no fast kernels for <family>").

  REFUSAL CASES, each asserted ONCE: device='cpu' under fast (identical only), a model fitted fast, saved and loaded
  with `host_model` (the host runs identical only), `digest_` of a fast model (identical only), and the families a
  Linux GPU wheel has no fast kernels for (the byte LM, CausalLM, training device arrays: the by-name refusal). The
  verify refusal (exit 3) is the smoke's selftest step and is not repeated here.

Families with fast kernels and no case here are listed by `list` (`uncovered`) and in SUMMARY.txt, never hidden.
"""
import json
import os
import re
import tempfile
import time
import traceback

#: accuracy and R^2: the fast arm may sit at most this far below the identical arm
QUALITY_ABS = 0.05
#: unbounded scores (negative inertia, mean log-likelihood, explained variance): this share of |identical|
QUALITY_REL = 0.05
#: a transform with no quality number: max |fast - identical| over max |identical|
AGREE_REL = 0.01
#: the by-name refusal of a family without fast kernels (bindings/mojolearn/_backend.py `no_fast_kernels`)
NO_FAST = "this build has no fast kernels for "

CASES = {}


def fit_case(name, family, binding, metric, route=None):
    """A fit case. `binding`: the GPU binding whose fast-tier presence decides fit or refusal (None: always fit);
    `route`: a `_backend.FAST_ROUTE_VENDORS` key that must also be connected; `metric`: 'abs', 'rel' or 'agree'.
    The function takes (ml, data) and returns (model, [outputs], quality or None)."""
    def register(fn):
        CASES[name] = dict(kind="fit", family=family, binding=binding, metric=metric, route=route, fn=fn)
        return fn
    return register


def refusal_case(name, family, pattern, error_types):
    """A refusal case: the function takes (ml, data) and must raise one of `error_types` whose text matches
    `pattern` (a regular expression)."""
    def register(fn):
        CASES[name] = dict(kind="refusal", family=family, pattern=pattern, types=error_types, fn=fn)
        return fn
    return register


def data():
    import numpy as np
    from mojolearn import _identity_break as harness
    X, yc, yr = harness.fixture("base")
    Xh = harness.heldout("base")
    # The held-out labels of the SAME rule (labels_for's regression weights come from seed 0 + 1, as at fit).
    yhc, yhr = harness.labels_for(Xh, 0)
    return dict(X=np.ascontiguousarray(X), yc=yc, yr=yr, Xh=np.ascontiguousarray(Xh), yhc=yhc, yhr=yhr)


def _np(value):
    import numpy as np
    return np.asarray(value)


def accuracy(pred, y):
    import numpy as np
    return float(np.mean(_np(pred).reshape(-1) == _np(y).reshape(-1)))


def r2(pred, y):
    import numpy as np
    p = _np(pred).astype(np.float64).reshape(-1)
    t = _np(y).astype(np.float64).reshape(-1)
    return float(1.0 - np.sum((t - p) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-300))


# ------------------------------------------------------------------ fit cases: trees
@fit_case("gbdt", "gradient boosting", "_mojolearn_gbdt", "abs")
def _(ml, d):
    m = ml.GradientBoostingClassifier(n_estimators=32, max_depth=6, random_state=7).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p, m.predict_proba(d["Xh"][:256])], accuracy(p, d["yhc"])


@fit_case("random-forest", "random forests", "_mojolearn_rf", "abs")
def _(ml, d):
    m = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p], accuracy(p, d["yhc"])


@fit_case("extra-trees", "extra trees", "_mojolearn_trees", "abs")
def _(ml, d):
    m = ml.ExtraTreesRegressor(n_estimators=16, max_depth=8, random_state=7).fit(d["X"], d["yr"])
    p = m.predict(d["Xh"])
    return m, [p], r2(p, d["yhr"])


@fit_case("isolation-forest", "isolation forest", "_mojolearn_iforest", "rel")
def _(ml, d):
    import numpy as np
    m = ml.IsolationForest(n_estimators=16, random_state=5).fit(d["X"])
    s = m.score_samples(d["Xh"])
    # mean anomaly score of held-out inliers (higher is more normal)
    return m, [s], float(np.mean(_np(s)))


# ------------------------------------------------------------------ fit cases: classical ML
@fit_case("kmeans", "k-means", "_mojolearn", "rel")
def _(ml, d):
    import numpy as np
    m = ml.KMeans(n_clusters=8, random_state=3).fit(d["X"])
    t = _np(m.transform(d["Xh"]))
    # negative held-out inertia per row
    return m, [m.predict(d["Xh"]), t], -float(np.mean(np.min(t, axis=1) ** 2))


@fit_case("knn", "nearest neighbors", "_mojolearn", "abs")
def _(ml, d):
    m = ml.KNeighborsClassifier(n_neighbors=8).fit(d["X"][:4096], d["yc"][:4096])
    p = m.predict(d["Xh"][:1024])
    return m, [p], accuracy(p, d["yhc"][:1024])


@fit_case("pca", "decomposition (PCA)", "_mojolearn_decomp", "rel")
def _(ml, d):
    import numpy as np
    m = ml.PCA(n_components=4).fit(d["X"])
    return m, [m.transform(d["Xh"][:256]), m.components_], float(np.sum(_np(m.explained_variance_)))


@fit_case("truncated-svd", "decomposition (TruncatedSVD)", "_mojolearn_decomp", "rel")
def _(ml, d):
    import numpy as np
    m = ml.TruncatedSVD(n_components=4).fit(d["X"])
    return m, [m.transform(d["Xh"][:256])], float(np.sum(_np(m.explained_variance_)))


@fit_case("ridge", "linear models (Ridge)", "_mojolearn_estimators", "abs")
def _(ml, d):
    m = ml.Ridge(alpha=1.0).fit(d["X"], d["yr"])
    p = m.predict(d["Xh"])
    return m, [p, m.coef_], r2(p, d["yhr"])


@fit_case("logistic", "linear models (LogisticRegression)", "_mojolearn_estimators", "abs")
def _(ml, d):
    m = ml.LogisticRegression(max_iter=50).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p, m.predict_proba(d["Xh"][:256])], accuracy(p, d["yhc"])


@fit_case("lasso", "linear models (Lasso)", "_mojolearn_solver", "abs")
def _(ml, d):
    m = ml.Lasso(alpha=0.01, max_iter=200).fit(d["X"], d["yr"])
    p = m.predict(d["Xh"])
    return m, [p], r2(p, d["yhr"])


@fit_case("linear-svc", "linear models (LinearSVC)", None, "abs")
def _(ml, d):
    m = ml.LinearSVC(loss="hinge", C=1.0, max_iter=50).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p, m.decision_function(d["Xh"][:256])], accuracy(p, d["yhc"])


@fit_case("svc", "support vector machines", "_mojolearn_svm", "abs")
def _(ml, d):
    m = ml.SVC(C=1.0, kernel="rbf", max_iter=200).fit(d["X"][:2000], d["yc"][:2000])
    p = m.predict(d["Xh"][:512])
    return m, [p, m.decision_function(d["Xh"][:512])], accuracy(p, d["yhc"][:512])


@fit_case("kernel-ridge", "kernel methods", "_mojolearn_kernel_methods", "abs")
def _(ml, d):
    m = ml.KernelRidge(alpha=0.1, kernel="rbf", gamma=0.5).fit(d["X"][:2000, :4], d["yr"][:2000])
    p = m.predict(d["Xh"][:512, :4])
    return m, [p], r2(p, d["yhr"][:512])


@fit_case("gaussian-process", "Gaussian processes", "_mojolearn_gp", "abs")
def _(ml, d):
    k = ml.ConstantKernel(1.0) * ml.RBF(1.0) + ml.WhiteKernel(0.1)
    m = ml.GaussianProcessRegressor(kernel=k).fit(d["X"][:256, :4], d["yr"][:256])
    mean, std = m.predict(d["Xh"][:256, :4], return_std=True)
    return m, [mean, std], r2(mean, d["yhr"][:256])


@fit_case("gaussian-mixture", "mixtures", "_mojolearn_mixture", "rel")
def _(ml, d):
    import numpy as np
    m = ml.GaussianMixture(n_components=4, max_iter=30, random_state=3).fit(d["X"][:6000, :4])
    s = m.score_samples(d["Xh"][:1024, :4])
    return m, [s, m.predict(d["Xh"][:1024, :4])], float(np.mean(_np(s)))


@fit_case("kernel-density", "density estimation", "_mojolearn_density", "rel")
def _(ml, d):
    import numpy as np
    m = ml.KernelDensity(bandwidth=0.7).fit(d["X"][:4096, :4])
    s = m.score_samples(d["Xh"][:256, :4])
    return m, [s], float(np.mean(_np(s)))


@fit_case("standard-scaler", "preprocessing", "_mojolearn_preprocessing", "agree")
def _(ml, d):
    m = ml.StandardScaler().fit(d["X"])
    return m, [m.transform(d["Xh"][:256]), m.mean_, m.scale_], None


# ------------------------------------------------------------------ fit cases: neural
@fit_case("mlp", "neural networks (MLPClassifier)", None, "abs")
def _(ml, d):
    m = ml.MLPClassifier(hidden_layer_sizes=(32,), max_iter=20, random_state=0).fit(d["X"][:4096], d["yc"][:4096])
    p = m.predict(d["Xh"][:1024])
    return m, [p], accuracy(p, d["yhc"][:1024])


@fit_case("causal-lm", "CausalLM", "_mojolearn_transformer", "agree", route="CausalLM")
def _(ml, d):
    import numpy as np
    from mojolearn import _causal_lm_fixtures as fx
    cfg, tensors = fx.family_fixture("llama", False)
    with tempfile.TemporaryDirectory(prefix="fast-smoke-causal-") as root:
        path = fx._write_checkpoint(os.path.join(root, "llama"), cfg, tensors)
        m = ml.models.causal_lm.CausalLM.load(path)
        ids = (np.arange(4 * 12, dtype=np.int32).reshape(4, 12) * 7) % 64
        logits = np.asarray(m.forward(ml.Array.from_buffer(ids)))
    return None, [logits], None


# ------------------------------------------------------------------ refusal cases (each once)
@refusal_case("refuse-cpu-device", "device='cpu' under fast", r"device='cpu' runs in identical mode only",
              ("ValueError",))
def _(ml, d):
    ml.set_numeric_mode("fast")
    ml.KMeans(n_clusters=2, random_state=3, device="cpu").fit(d["X"][:256])


@refusal_case("refuse-host-fast-model", "a fast model on the host",
              r"(?i)identical only on the host|host models? runs? identical|requires? identical numeric mode",
              ("ValueError",))
def _(ml, d):
    ml.set_numeric_mode("fast")
    m = ml.GaussianMixture(n_components=2, max_iter=10, random_state=3).fit(d["X"][:2000, :4])
    with tempfile.TemporaryDirectory(prefix="fast-smoke-host-") as root:
        path = os.path.join(root, "gmm.npz")
        m.save(path)
        ml.host_model(path).predict(d["Xh"][:8, :4])


@refusal_case("refuse-digest", "digest_ of a fast model", r"digest_ exists in identical mode only",
              ("AttributeError",))
def _(ml, d):
    ml.set_numeric_mode("fast")
    m = ml.KMeans(n_clusters=2, random_state=3).fit(d["X"][:2000])
    m.digest_


@refusal_case("no-fast-byte-lm", "the byte language model", re.escape(NO_FAST) + "the byte language model",
              ("ImportError", "ValueError", "RuntimeError"))
def _(ml, d):
    import numpy as np
    from mojolearn import ByteLanguageModelConfig, ParallelByteLanguageModelTrainer, _byte_lm_impl
    ml.set_numeric_mode("fast")
    shape = ByteLanguageModelConfig(batch=1, length=4, d_model=8, n_heads=2, n_kv=1, head_dim=4,
                                    intermediate=16, n_layers=1, vocab_size=16)
    n = shape.n_total
    state = dict(schema="mojolearn.small-byte-lm-state.v1",
                 profile=_byte_lm_impl._runtime_profile(shape, "fast"), numeric_mode="fast",
                 model_shape=shape.to_dict(), parameter_names=list(shape.parameter_names),
                 parameter_shapes=[list(x) for x in shape.parameter_shapes],
                 parameter_offsets=list(shape.offsets), parameters=np.zeros(n, np.float32),
                 m=np.zeros(n, np.float32), v=np.zeros(n, np.float32))
    ParallelByteLanguageModelTrainer(state)


@refusal_case("no-fast-training-device-arrays", "training device arrays",
              re.escape(NO_FAST) + "training device arrays", ("RuntimeError",))
def _(ml, d):
    import numpy as np
    from mojolearn import _training_impl
    _training_impl.train_to_device(np.arange(12, dtype=np.float32).reshape(3, 4), numeric_mode="fast")


# ------------------------------------------------------------------ the plan of this install
def install():
    """(vendor, {binding: True when this install's fast tier carries it}) read from the installed package."""
    import mojolearn
    from mojolearn import _backend, _merged
    vendor = mojolearn.vendor()
    try:
        directory = _backend.tier_dir("fast")
    except (ImportError, AttributeError):
        directory = None
    carried = {}
    for name in _backend._MODULES:  # the fixed binding names
        carried[name] = bool(directory and _backend._offers(name, "fast")
                             and _merged.binding_exists(directory, name))
    return vendor, carried


def expectation(spec, vendor, carried):
    """(answer, refusal pattern) of one case on this install: answer 'fit', 'refusal' or 'n/a:<reason>'; the
    pattern is the refusal's text (None for a fit)."""
    from mojolearn import _backend
    if spec["kind"] == "refusal":
        if spec["family"] == "the byte language model" and carried.get("_mojolearn_byte_lm"):
            return "n/a:the installed fast tier carries the byte LM (Apple); no light fast fit case for it here", None
        return "refusal", spec["pattern"]
    binding = spec["binding"]
    if binding is not None and not carried.get(binding):
        # the family word the product's sentence names for that binding (`_backend.fast_family`)
        return "refusal", re.escape(_backend.no_fast_kernels(_backend.fast_family(binding)))
    if spec["route"] is not None and not _backend.fast_route_connected(spec["route"], vendor):
        return "refusal", re.escape(_backend.no_fast_kernels(spec["route"]))
    return "fit", None


def cmd_list(args):
    vendor, carried = install()
    cases = []
    named = set()
    for name, spec in CASES.items():
        expect, _ = expectation(spec, vendor, carried)
        cases.append(dict(name=name, kind=spec["kind"], family=spec["family"], expect=expect))
        if spec.get("binding"):
            named.add(spec["binding"])
    fast = sorted(n for n, ok in carried.items() if ok)
    print(json.dumps(dict(vendor=vendor, fast_bindings=fast, uncovered=[n for n in fast if n not in named],
                          cases=cases)))
    return 0


# ------------------------------------------------------------------ one case
def _finite(value):
    import numpy as np
    a = np.asarray(value)
    if a.dtype.kind in "fc":
        return bool(np.all(np.isfinite(a)))
    return True


def _arm(ml, spec, d, mode):
    ml.set_numeric_mode(mode)
    started = time.time()
    model, outputs, quality = spec["fn"](ml, d)
    used = vendor_used = None
    if model is not None:
        try:
            used = model.numeric_mode_used()
        except Exception as error:  # a class without the read-back: recorded, judged below
            used = f"unreadable: {type(error).__name__}: {error}"
        try:
            vendor_used = model.vendor_used()
        except Exception as error:
            vendor_used = f"unreadable: {type(error).__name__}: {error}"
    return dict(mode=mode, seconds=round(time.time() - started, 3), outputs=outputs,
                shapes=[list(_np(o).shape) for o in outputs], finite=all(_finite(o) for o in outputs),
                quality=None if quality is None else float(quality), numeric_mode_used=used,
                vendor_used=vendor_used,
                binding=getattr(type(model), "_BINDING", None) if model is not None else None)


def _judge_fit(spec, ident, fast, vendor):
    import numpy as np
    problems = []
    if not fast["finite"]:
        problems.append("fast outputs are not finite")
    if fast["shapes"] != ident["shapes"]:
        problems.append(f"fast shapes {fast['shapes']} differ from identical {ident['shapes']}")
    if fast["numeric_mode_used"] is not None and fast["numeric_mode_used"] != "fast":
        problems.append(f"the fast arm ran numeric_mode_used()={fast['numeric_mode_used']!r}")
    if fast["vendor_used"] is not None and fast["vendor_used"] != vendor:
        problems.append(f"the fast arm ran vendor_used()={fast['vendor_used']!r}, not {vendor!r}")
    metric = spec["metric"]
    if metric == "abs":
        floor = ident["quality"] - QUALITY_ABS
        if not (fast["quality"] >= floor):
            problems.append(f"quality {fast['quality']:.6g} below identical {ident['quality']:.6g} - {QUALITY_ABS}")
    elif metric == "rel":
        floor = ident["quality"] - QUALITY_REL * abs(ident["quality"])
        if not (fast["quality"] >= floor):
            problems.append(f"quality {fast['quality']:.6g} below identical {ident['quality']:.6g} "
                            f"- {QUALITY_REL} x |identical|")
    elif not problems:
        worst = 0.0
        for a, b in zip(fast["outputs"], ident["outputs"]):
            a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
            scale = float(np.max(np.abs(b64))) if b64.size else 0.0
            diff = float(np.max(np.abs(a64 - b64))) if b64.size else 0.0
            worst = max(worst, diff / scale if scale > 0 else diff)
        fast["quality"] = -worst
        if worst > AGREE_REL:
            problems.append(f"fast outputs differ from identical by {worst:.3g} of their scale (band {AGREE_REL})")
    return problems


def cmd_run(args):
    record = dict(case=args.case, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    try:
        import mojolearn as ml
        spec = CASES[args.case]
        vendor, carried = install()
        expect, pattern = expectation(spec, vendor, carried)
        record.update(kind=spec["kind"], family=spec["family"], vendor=vendor, expect=expect,
                      metric=spec.get("metric"), bands=dict(abs=QUALITY_ABS, rel=QUALITY_REL, agree=AGREE_REL))
        if expect.startswith("n/a:"):
            record.update(verdict="n/a", reason=expect[4:], problems=[])
        else:
            d = data()
            problems = []
            if expect == "fit":
                ident = _arm(ml, spec, d, "identical")
                fast = _arm(ml, spec, d, "fast")
                problems = _judge_fit(spec, ident, fast, vendor)
                for arm in (ident, fast):
                    arm.pop("outputs")
                record.update(identical=ident, fast=fast)
            else:
                # a fit case of a family this install has no fast kernels for answers with any of these types
                types = spec.get("types") or ("ImportError", "ValueError", "RuntimeError")
                record.update(pattern=pattern)
                ml.set_numeric_mode("fast")
                try:
                    spec["fn"](ml, d)
                except Exception as error:  # the refusal is the answer this case asks for
                    text = f"{type(error).__name__}: {error}"
                    record.update(error=text[:2000])
                    if type(error).__name__ not in types or not re.search(pattern, str(error)):
                        problems.append(f"expected {'/'.join(types)} matching {pattern!r}, got {text[:400]}")
                else:
                    problems.append(f"expected the refusal {pattern!r}; the call returned")
            record.update(verdict="ok" if not problems else "failed", problems=problems)
    except Exception as error:  # a crash of the case itself: recorded whole, the case fails
        record.update(verdict="failed", problems=[f"{type(error).__name__}: {error}"],
                      traceback=traceback.format_exc()[-6000:])
    with open(args.json, "w") as fh:
        json.dump(record, fh, indent=1, default=str)
    print(f"FAST case={args.case} verdict={record.get('verdict')} "
          + "; ".join(record.get("problems", []))[:600], flush=True)
    return 0 if record.get("verdict") in ("ok", "n/a") else 1


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    p = sub.add_parser("run")
    p.add_argument("case", choices=sorted(CASES))
    p.add_argument("--json", required=True)
    p.set_defaults(func=cmd_run)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
