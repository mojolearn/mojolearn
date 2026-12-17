#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FAST SMOKE CASES over the C library: what `fast` promises, asked of an INSTALLED wheel, one case per process
(tools/ops/wheel_verify_smoke.py `fast`, SMOKE_NUMERIC_MODE=fast; lane leftovers-tools, 2026-12-09: rewritten over the
Python adapter of the core's C library; the old package's cases, which read its private modules, went with it at
20ee2a1349).

    fast_smoke.py list                     JSON: every case with what this install must answer, and the coverage
    fast_smoke.py run CASE --json PATH     one case; its record at PATH; exit 0 when it answered what fast promises
    fast_smoke.py all --out DIR            every case, side by side on every core (standalone use; the wheel smoke
                                           runs `run` per case in its own pool)

Run by the venv's interpreter with `-I` from an empty directory, so it imports only the installed package (and this
file, by path). It is a testing tool, never product execution: NumPy here makes the light fixture and scores results,
it computes no product value. It compares no bits: `fast` promises speed and quality that does not go down, never the
same bits (AGENTS.md "`fast` needs no identical anything").

THE TIERS. A core library is one column and one mode (`mojolearn.column()`), chosen at import by MOJOLEARN_LIB_NAME,
else the installed `identical` library of the device present (adapters/select/mojolearn_select.c). The fast tier of
this install is the `_fast` twin of that identical library (`mojolearn_core_<target>_fast` in the package's
lib/columns.json, its file installed). A case runs its two arms as two processes AT ONCE, one per library
(MOJOLEARN_LIB_NAME set for each): an arm process loads exactly one library, so both tiers never share a process.

  FIT CASES, one per family the old fast tier carried kernels for: one small fit and query in `fast` and the same in
  `identical`, on this file's light fixture (FIXTURE: 20000 x 16 float32, its held-out rows and the labels of its
  rule; seeded, the same bytes on every machine). The fast arm passes when its outputs are finite, have the identical
  arm's shapes, its estimator reads back `numeric_mode_used() == 'fast'` and `vendor_used()` the installation's GPU
  vendor, and its quality number is within the case's stated band of the identical arm's on the same data:
  QUALITY_ABS for accuracy and R^2 (fast >= identical - 0.05), QUALITY_REL for unbounded scores (fast >= identical
  - 0.05 x |identical|), AGREE_REL for a transform with no quality number (max |fast - identical| <= 0.01 x
  max |identical|).

  SERVED CASES, each run ONCE in the fast library (decided item 8: a device request the old package served is
  served; lane dev-cpu-audit): device='cpu' at construction, and a model fitted fast, saved and read through the
  host entry `host_predict` (it loads with device='cpu'): the GPU library forwards both to the CPU column's library
  beside it (core/column_forward.mojo), which answers a fast request with its identical kernels; finite outputs and
  `vendor_used() == 'cpu'` pass.

  REFUSAL CASES, each asserted ONCE in the fast library: `digest_` of a fast model (identical only:
  core/member_digest.mojo), and, in the
  Apple fast set only, the byte LM's chunked head v2 (training/byte_lm_config.mojo; n/a on other vendors, whose
  fast set runs it). The verify refusal (exit 3) is the smoke's selftest step and is not repeated here. (The old
  package's `_training_impl.train_to_device` refusal has no case: training/optimizer_native_api.mojo keeps its text,
  but no C entry reaches it: no adapter function or method trains to device arrays, and a GPU library has the
  device arrays it would refuse without. Audit of lane leftovers-tools, 2026-12-09.)

`list` names the install's fast libraries; `uncovered` lists the installed fast libraries no case reaches on this
host (another target's, for example the PTX sm_80 fast library beside a native sm_89 one), never hidden.

PARALLEL PLAN (AGENTS.md hard rules): the units are the cases; the wheel smoke runs one case per process, one worker
per core, each admitted by its measured memory (wheel_verify_smoke_plan/fast.tsv; a fit case at two arms' memory);
`all` runs them itself on half the allocation's cores, admitted the same way (cmd_all). Inside a fit case the two
arms run at once (two processes), so a case's wall time is its slower arm's.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

#: accuracy and R^2: the fast arm may sit at most this far below the identical arm
QUALITY_ABS = 0.05
#: unbounded scores (negative inertia, mean log-likelihood, explained variance): this share of |identical|
QUALITY_REL = 0.05
#: a transform with no quality number: max |fast - identical| over max |identical|
AGREE_REL = 0.01
#: an arm process's bound (seconds): a light fixture fits in well under a minute; slow is not broken, a hang is
ARM_SECONDS = 900
#: the light fixture: rows, features, held-out rows, seed (FIXTURE)
FIXTURE = dict(rows=20000, features=16, heldout=4096, seed=20261209)

CASES = {}


def fit_case(name, family, metric):
    """A fit case: `metric` 'abs', 'rel' or 'agree'. The function takes (ml, data) and returns
    (model, [outputs], quality or None)."""
    def register(fn):
        CASES[name] = dict(kind="fit", family=family, metric=metric, fn=fn)
        return fn
    return register


def served_case(name, family):
    """A served case (lane dev-cpu-audit, 2026-12-09: decided item 8, a device request the old package served is
    served): the function takes (ml, data) and returns (model or None, [outputs]); run once in the fast library, it
    must return finite outputs, and a model's `vendor_used()` must read back 'cpu' (the GPU library forwarded it to the
    CPU column's library beside it, core/column_forward.mojo, which answers `fast` with its identical kernels)."""
    def register(fn):
        CASES[name] = dict(kind="served", family=family, fn=fn)
        return fn
    return register


def refusal_case(name, family, pattern, error_types, vendors=None):
    """A refusal case: the function takes (ml, data) and must raise one of `error_types` whose text matches
    `pattern` (a regular expression), in the fast library. `vendors`: the column vendors whose fast set refuses it
    (None: every one); elsewhere the case is n/a and says why."""
    def register(fn):
        CASES[name] = dict(kind="refusal", family=family, pattern=pattern, types=error_types, fn=fn, vendors=vendors)
        return fn
    return register


# ------------------------------------------------------------------ the light fixture
def data():
    """X (rows x features float32, standard normal), its held-out rows, a classification rule (the sign of a fixed
    linear form, two classes) and a regression target (another linear form plus 0.1 noise), seeded: the same bytes
    on every machine and in both arms."""
    import numpy as np
    rng = np.random.default_rng(FIXTURE["seed"])
    n, f, h = FIXTURE["rows"], FIXTURE["features"], FIXTURE["heldout"]
    X = rng.standard_normal((n + h, f)).astype(np.float32)
    wc = rng.standard_normal(f)
    wr = rng.standard_normal(f)
    noise = 0.1 * rng.standard_normal(n + h)
    yc = (X.astype(np.float64) @ wc > 0.0).astype(np.int64)
    yr = (X.astype(np.float64) @ wr + noise).astype(np.float32)
    return dict(X=np.ascontiguousarray(X[:n]), yc=yc[:n], yr=yr[:n],
                Xh=np.ascontiguousarray(X[n:]), yhc=yc[n:], yhr=yr[n:])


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
@fit_case("gbdt", "gradient boosting", "abs")
def _(ml, d):
    m = ml.GradientBoostingClassifier(n_estimators=32, max_depth=6, random_state=7).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p, m.predict_proba(d["Xh"][:256])], accuracy(p, d["yhc"])


@fit_case("random-forest", "random forests", "abs")
def _(ml, d):
    m = ml.RandomForestClassifier(n_estimators=16, max_depth=8, random_state=7).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p], accuracy(p, d["yhc"])


@fit_case("extra-trees", "extra trees", "abs")
def _(ml, d):
    m = ml.ExtraTreesRegressor(n_estimators=16, max_depth=8, random_state=7).fit(d["X"], d["yr"])
    p = m.predict(d["Xh"])
    return m, [p], r2(p, d["yhr"])


@fit_case("isolation-forest", "isolation forest", "rel")
def _(ml, d):
    import numpy as np
    m = ml.IsolationForest(n_estimators=16, random_state=5).fit(d["X"])
    s = m.score_samples(d["Xh"])
    # mean anomaly score of held-out inliers (higher is more normal)
    return m, [s], float(np.mean(_np(s)))


# ------------------------------------------------------------------ fit cases: classical ML
@fit_case("kmeans", "k-means", "rel")
def _(ml, d):
    import numpy as np
    m = ml.KMeans(n_clusters=8, random_state=3).fit(d["X"])
    t = _np(m.transform(d["Xh"]))
    # negative held-out inertia per row
    return m, [m.predict(d["Xh"]), t], -float(np.mean(np.min(t, axis=1) ** 2))


@fit_case("knn", "nearest neighbors", "abs")
def _(ml, d):
    m = ml.KNeighborsClassifier(n_neighbors=8).fit(d["X"][:4096], d["yc"][:4096])
    p = m.predict(d["Xh"][:1024])
    return m, [p], accuracy(p, d["yhc"][:1024])


@fit_case("pca", "decomposition (PCA)", "rel")
def _(ml, d):
    import numpy as np
    m = ml.PCA(n_components=4).fit(d["X"])
    return m, [m.transform(d["Xh"][:256]), m.components_], float(np.sum(_np(m.explained_variance_)))


@fit_case("truncated-svd", "decomposition (TruncatedSVD)", "rel")
def _(ml, d):
    import numpy as np
    m = ml.TruncatedSVD(n_components=4).fit(d["X"])
    return m, [m.transform(d["Xh"][:256])], float(np.sum(_np(m.explained_variance_)))


@fit_case("ridge", "linear models (Ridge)", "abs")
def _(ml, d):
    m = ml.Ridge(alpha=1.0).fit(d["X"], d["yr"])
    p = m.predict(d["Xh"])
    return m, [p, m.coef_], r2(p, d["yhr"])


@fit_case("logistic", "linear models (LogisticRegression)", "abs")
def _(ml, d):
    m = ml.LogisticRegression(max_iter=50).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p, m.predict_proba(d["Xh"][:256])], accuracy(p, d["yhc"])


@fit_case("lasso", "linear models (Lasso)", "abs")
def _(ml, d):
    m = ml.Lasso(alpha=0.01, max_iter=200).fit(d["X"], d["yr"])
    p = m.predict(d["Xh"])
    return m, [p], r2(p, d["yhr"])


@fit_case("linear-svc", "linear models (LinearSVC)", "abs")
def _(ml, d):
    m = ml.LinearSVC(loss="hinge", C=1.0, max_iter=50).fit(d["X"], d["yc"])
    p = m.predict(d["Xh"])
    return m, [p, m.decision_function(d["Xh"][:256])], accuracy(p, d["yhc"])


@fit_case("svc", "support vector machines", "abs")
def _(ml, d):
    m = ml.SVC(C=1.0, kernel="rbf", max_iter=200).fit(d["X"][:2000], d["yc"][:2000])
    p = m.predict(d["Xh"][:512])
    return m, [p, m.decision_function(d["Xh"][:512])], accuracy(p, d["yhc"][:512])


@fit_case("kernel-ridge", "kernel methods", "abs")
def _(ml, d):
    m = ml.KernelRidge(alpha=0.1, kernel="rbf", gamma=0.5).fit(d["X"][:2000, :4], d["yr"][:2000])
    p = m.predict(d["Xh"][:512, :4])
    return m, [p], r2(p, d["yhr"][:512])


@fit_case("gaussian-process", "Gaussian processes", "abs")
def _(ml, d):
    # the default kernel (ConstantKernel * RBF): the adapter's kernel objects take no operator composition
    m = ml.GaussianProcessRegressor(alpha=0.1).fit(d["X"][:256, :4], d["yr"][:256])
    mean, std = m.predict(d["Xh"][:256, :4], return_std=True)
    return m, [mean, std], r2(mean, d["yhr"][:256])


@fit_case("gaussian-mixture", "mixtures", "rel")
def _(ml, d):
    import numpy as np
    m = ml.GaussianMixture(n_components=4, max_iter=30, random_state=3).fit(d["X"][:6000, :4])
    s = m.score_samples(d["Xh"][:1024, :4])
    return m, [s, m.predict(d["Xh"][:1024, :4])], float(np.mean(_np(s)))


@fit_case("kernel-density", "density estimation", "rel")
def _(ml, d):
    import numpy as np
    m = ml.KernelDensity(bandwidth=0.7).fit(d["X"][:4096, :4])
    s = m.score_samples(d["Xh"][:256, :4])
    return m, [s], float(np.mean(_np(s)))


@fit_case("standard-scaler", "preprocessing", "agree")
def _(ml, d):
    m = ml.StandardScaler().fit(d["X"])
    return m, [m.transform(d["Xh"][:256]), m.mean_, m.scale_], None


# ------------------------------------------------------------------ fit cases: neural
@fit_case("mlp", "neural networks (MLPClassifier)", "abs")
def _(ml, d):
    m = ml.MLPClassifier(hidden_layer_sizes=(32,), max_iter=20, random_state=0).fit(d["X"][:4096], d["yc"][:4096])
    p = m.predict(d["Xh"][:1024])
    return m, [p], accuracy(p, d["yhc"][:1024])


#: the light causal LM: a one-layer llama config (the old package's llama fixture sizes)
LLAMA = dict(model_type="llama", architectures=["LlamaForCausalLM"], hidden_size=16, intermediate_size=32,
             num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_hidden_layers=1, vocab_size=64,
             rms_norm_eps=1e-5, max_position_embeddings=64, tie_word_embeddings=False, hidden_act="silu")


def _llama_weights(plan, names):
    """Seeded float32 weights for every checkpoint name of the plan, shaped by the Hugging Face llama layout; a name
    of another layout fails the case by name (never a guessed shape)."""
    import numpy as np
    rng = np.random.default_rng(FIXTURE["seed"] + 1)
    d, v = int(plan.d_model), int(plan.vocab_size)
    hq, hkv, hd, inter = int(plan.n_heads), int(plan.n_kv_heads), int(plan.head_dim), int(plan.intermediate)
    shapes = (("embed_tokens.weight", (v, d)), ("lm_head.weight", (v, d)), ("q_proj.weight", (hq * hd, d)),
              ("k_proj.weight", (hkv * hd, d)), ("v_proj.weight", (hkv * hd, d)), ("o_proj.weight", (d, hq * hd)),
              ("gate_proj.weight", (inter, d)), ("up_proj.weight", (inter, d)), ("down_proj.weight", (d, inter)),
              ("norm.weight", (d,)), ("layernorm.weight", (d,)))
    out = {}
    for name in names:
        shape = next((s for suffix, s in shapes if name.endswith(suffix)), None)
        if shape is None:
            raise ValueError("fast_smoke: no llama shape for the checkpoint name %r" % name)
        out[name] = (np.ones(shape, np.float32) if len(shape) == 1
                     else (0.05 * rng.standard_normal(shape)).astype(np.float32))
    return out


@fit_case("causal-lm", "CausalLM", "agree")
def _(ml, d):
    import numpy as np
    plan = ml.models.plan_for(json.dumps(LLAMA))
    names = list(plan.checkpoint_names())
    m = ml.CausalLM(plan, _llama_weights(plan, names))
    ids = ((np.arange(4 * 12, dtype=np.int32).reshape(4, 12) * 7) % LLAMA["vocab_size"]).astype(np.int32)
    logits = np.asarray(m.forward(ids))
    return m, [logits], None


# ------------------------------------------------------------------ served cases (each once, in the fast library)
# Lane dev-cpu-audit (2026-12-09; decided item 8, AGENTS.md "No release without CPU and GPU working"): device='cpu' in
# a GPU library was refused (MEMBER_ROUTE_CPU_ELSEWHERE_TEXT, deleted by lane dev-cpu) and is SERVED now: the GPU
# library forwards the C call to the CPU column's library beside it (core/column_forward.mojo), which answers `fast`
# with its identical kernels. These two cases were the refusal cases `refuse-cpu-device` and `refuse-host-fast-model`.


@served_case("serve-cpu-device", "device='cpu' in the fast GPU library")
def _(ml, d):
    m = ml.KMeans(n_clusters=2, random_state=3, device="cpu").fit(d["X"][:256])
    return m, [m.predict(d["Xh"][:64])]


@served_case("serve-host-fast-model", "a fast model through the host entry (host_predict) in the fast GPU library")
def _(ml, d):
    # host_predict loads the file with device='cpu' (core/host_fn_entry.mojo, core/archive_member_common.mojo
    # archive_load_state): the GPU library forwards the host function to the CPU column's library (capi root
    # `_function_host_only`), which answers a fast file with its identical kernels (core/member_route_rule.mojo
    # member_route_mode_refusal). (host_model returns a bare state handle, never an estimator: host_predict is the
    # call, so no model reads back its vendor here.)
    m = ml.GaussianMixture(n_components=2, max_iter=10, random_state=3).fit(d["X"][:2000, :4])
    with tempfile.TemporaryDirectory(prefix="fast-smoke-host-") as root:
        path = os.path.join(root, "gmm.model")
        m.save(path)
        return None, [ml.host_predict(path, d["Xh"][:8, :4])]


# ------------------------------------------------------------------ refusal cases (each once, in the fast library)


@refusal_case("refuse-byte-lm-chunked-head-apple", "the byte LM's chunked head v2 in the Apple fast set",
              r"chunked head v2 is not in the Apple fast kernel set", ("MojolearnError", "RuntimeError"),
              vendors=("metal",))
def _(ml, d):
    # training/byte_lm_config.mojo ByteConfig.validate under BYTE_LM_FAST_APPLE (an Apple fast build only; off Apple
    # the fast set runs chunked head v2). The text has no class word: the adapter raises MojolearnError. The light
    # shape of capi/tests/smoke_p3lm2.h (the trainer of the member cases py_parallel_byte_* in
    # capi/tests/member_cases_old_python.json).
    import numpy as np
    shape = ml.ByteLanguageModelConfig(batch=1, length=4, d_model=4, n_heads=2, n_kv=1, head_dim=2, intermediate=4,
                                       n_layers=1, vocab_size=8, chunked_lm_head_v2=True)
    cycle = np.array([0.125, -0.0625, 0.03125, -0.25, 0.1875, -0.125, 0.0625, -0.03125], np.float32)
    state = ml.SmallByteLanguageModelTrainer(np.resize(cycle, 168), data_schedule='{"corpus": "mojolearn-smoke"}',
                                             shape=shape)
    owner = ml.ParallelByteLanguageModelTrainer(state, devices=[0], logical_shards=2, pool_optimizer=False)
    try:
        owner.train_step(np.array([[[0, 1, 2, 3, 4]], [[4, 3, 2, 1, 0]]], np.int32))
    finally:
        owner.close()


@refusal_case("refuse-digest", "digest_ of a fast model", r"digest_ exists in identical mode only",
              ("AttributeError",))
def _(ml, d):
    m = ml.KMeans(n_clusters=2, random_state=3).fit(d["X"][:2000])
    m.digest_


# ------------------------------------------------------------------ the plan of this install
def lib_dir():
    """The installed package's library directory (MOJOLEARN_LIB_DIR wins, as in the adapter), found without
    importing the package."""
    import importlib.util
    given = os.environ.get("MOJOLEARN_LIB_DIR")
    if given:
        return given
    spec = importlib.util.find_spec("mojolearn")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("fast_smoke: no installed `mojolearn` package")
    return os.path.join(list(spec.submodule_search_locations)[0], "lib")


def installed_columns(directory):
    """The rows of lib/columns.json whose library file is installed (a vendor wheel's rows are listed there too), or,
    for a packed set (tools/ops/packed_sets.py), whose archive is: the package unpacks it at its first use, as the
    library choice counts it (adapters/select/mojolearn_select.c)."""
    try:
        with open(os.path.join(directory, "columns.json")) as fh:
            rows = json.load(fh).get("columns") or []
    except (OSError, ValueError):
        return []
    return [r for r in rows if os.path.isfile(os.path.join(directory, r.get("file", "")))
            or (r.get("packed") and os.path.isfile(os.path.join(directory, r["packed"])))]


def _child_env(library):
    env = {k: v for k, v in os.environ.items() if k not in ("MOJOLEARN_LIB_NAME", "MOJOLEARN_NUMERIC_MODE")}
    if library:
        env["MOJOLEARN_LIB_NAME"] = library
    return env


def default_column():
    """mojolearn.column() of a process that names no library: the installed identical library of the device present
    (adapters/select/mojolearn_select.c), else the CPU column. One short child process."""
    p = subprocess.run([sys.executable, "-I", "-c", "import json, mojolearn; print(json.dumps(mojolearn.column()))"],
                       capture_output=True, text=True, env=_child_env(None), timeout=ARM_SECONDS)
    if p.returncode != 0:
        raise RuntimeError("fast_smoke: `import mojolearn` failed (rc %d): %s"
                           % (p.returncode, (p.stderr or p.stdout).strip()[-600:]))
    return json.loads(p.stdout.strip().splitlines()[-1])


def install():
    """(vendor, identical library, fast library or None, every installed fast library) of this install."""
    col = default_column()
    rows = installed_columns(lib_dir())
    fast = sorted(r["library"] for r in rows if r.get("numeric_mode") == "fast")
    ident = col.get("library") or ""
    twin = ident[:-len("_identical")] + "_fast" if ident.endswith("_identical") else None
    return col.get("vendor"), ident, (twin if twin in fast else None), fast


def expectation(spec, fast_library, vendor=None):
    """What one case must answer on this install: 'fit', 'served', 'refusal', or 'n/a:<reason>'."""
    if fast_library is None:
        return "n/a:this install has no fast library for the device present"
    if spec.get("vendors") and vendor not in spec["vendors"]:
        return "n/a:refused only in the fast set of %s, this column is %s" % ("/".join(spec["vendors"]), vendor)
    return spec["kind"] if spec["kind"] in ("fit", "served") else "refusal"


def cmd_list(args):
    vendor, ident, fast_library, fast = install()
    cases = [dict(name=name, kind=spec["kind"], family=spec["family"],
                  expect=expectation(spec, fast_library, vendor))
             for name, spec in CASES.items()]
    print(json.dumps(dict(vendor=vendor, identical_library=ident, fast_library=fast_library, fast_bindings=fast,
                          uncovered=[n for n in fast if n != fast_library], cases=cases)))
    return 0


# ------------------------------------------------------------------ one arm (a child process, one library)
def _finite(value):
    import numpy as np
    a = np.asarray(value)
    if a.dtype.kind in "fc":
        return bool(np.all(np.isfinite(a)))
    return True


def cmd_arm(args):
    """One arm of one case in THIS process's library (MOJOLEARN_LIB_NAME, set by the parent): its record to
    --json, its outputs to --npz (fit cases)."""
    import numpy as np
    import mojolearn as ml
    spec = CASES[args.case]
    record = dict(case=args.case, column=ml.column())
    started = time.time()
    try:
        if spec["kind"] == "fit":
            model, outputs, quality = spec["fn"](ml, data())
            used = vendor_used = None
            if model is not None:
                try:
                    used = model.numeric_mode_used()
                except Exception as error:  # a class without the read-back: recorded, judged by the parent
                    used = "unreadable: %s: %s" % (type(error).__name__, error)
                try:
                    vendor_used = model.vendor_used()
                except Exception as error:
                    vendor_used = "unreadable: %s: %s" % (type(error).__name__, error)
            arrays = [np.asarray(o) for o in outputs]
            np.savez(args.npz, *arrays)
            record.update(ok=True, shapes=[list(a.shape) for a in arrays], finite=all(_finite(a) for a in arrays),
                          quality=None if quality is None else float(quality), numeric_mode_used=used,
                          vendor_used=vendor_used)
        elif spec["kind"] == "served":
            model, outputs = spec["fn"](ml, data())
            vendor_used = None
            if model is not None:
                try:
                    vendor_used = model.vendor_used()
                except Exception as error:  # a class without the read-back: recorded, judged by the parent
                    vendor_used = "unreadable: %s: %s" % (type(error).__name__, error)
            arrays = [np.asarray(o) for o in outputs]
            record.update(ok=True, shapes=[list(a.shape) for a in arrays], finite=all(_finite(a) for a in arrays),
                          vendor_used=vendor_used)
        else:
            try:
                spec["fn"](ml, data())
            except Exception as error:  # the refusal is the answer this case asks for
                record.update(ok=True, raised=True, error_type=type(error).__name__, error=str(error)[:2000])
            else:
                record.update(ok=True, raised=False)
    except Exception as error:  # a crash of the arm itself: recorded whole
        record.update(ok=False, error="%s: %s" % (type(error).__name__, error), traceback=traceback.format_exc()[-6000:])
    record["seconds"] = round(time.time() - started, 3)
    with open(args.json, "w") as fh:
        json.dump(record, fh, indent=1, default=str)
    return 0 if record.get("ok") else 1


def _arm_cmd(case, mode, base):
    return ([sys.executable, "-I", os.path.abspath(__file__), "arm", case, "--json", base + "." + mode + ".json",
             "--npz", base + "." + mode + ".npz"])


def _run_arms(case, libraries, base):
    """The arms of one case AT ONCE, one process per library ({mode: library}); {mode: its record}."""
    procs = {mode: subprocess.Popen(_arm_cmd(case, mode, base), env=_child_env(lib), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
             for mode, lib in libraries.items()}
    out = {}
    for mode, p in procs.items():
        try:
            text, _ = p.communicate(timeout=ARM_SECONDS)
        except subprocess.TimeoutExpired:
            p.kill()
            text, _ = p.communicate()
            out[mode] = dict(ok=False, error="the %s arm ran past %d s" % (mode, ARM_SECONDS), tail=text[-2000:])
            continue
        try:
            with open(base + "." + mode + ".json") as fh:
                out[mode] = json.load(fh)
        except (OSError, ValueError) as exc:
            out[mode] = dict(ok=False, error="no arm record (rc %d): %s" % (p.returncode, exc), tail=text[-2000:])
    return out


def _judge_fit(spec, ident, fast, vendor, base):
    import numpy as np
    problems = []
    if not fast["finite"]:
        problems.append("fast outputs are not finite")
    if fast["shapes"] != ident["shapes"]:
        problems.append("fast shapes %s differ from identical %s" % (fast["shapes"], ident["shapes"]))
    if fast["numeric_mode_used"] is not None and fast["numeric_mode_used"] != "fast":
        problems.append("the fast arm ran numeric_mode_used()=%r" % (fast["numeric_mode_used"],))
    if fast["vendor_used"] is not None and fast["vendor_used"] != vendor:
        problems.append("the fast arm ran vendor_used()=%r, not %r" % (fast["vendor_used"], vendor))
    metric = spec["metric"]
    if metric == "abs":
        floor = ident["quality"] - QUALITY_ABS
        if not (fast["quality"] >= floor):
            problems.append("quality %.6g below identical %.6g - %s" % (fast["quality"], ident["quality"], QUALITY_ABS))
    elif metric == "rel":
        floor = ident["quality"] - QUALITY_REL * abs(ident["quality"])
        if not (fast["quality"] >= floor):
            problems.append("quality %.6g below identical %.6g - %s x |identical|"
                            % (fast["quality"], ident["quality"], QUALITY_REL))
    elif not problems:
        a_npz, b_npz = np.load(base + ".fast.npz"), np.load(base + ".identical.npz")
        worst = 0.0
        for key in b_npz.files:
            a64, b64 = np.asarray(a_npz[key], dtype=np.float64), np.asarray(b_npz[key], dtype=np.float64)
            scale = float(np.max(np.abs(b64))) if b64.size else 0.0
            diff = float(np.max(np.abs(a64 - b64))) if b64.size else 0.0
            worst = max(worst, diff / scale if scale > 0 else diff)
        fast["quality"] = -worst
        if worst > AGREE_REL:
            problems.append("fast outputs differ from identical by %.3g of their scale (band %s)" % (worst, AGREE_REL))
    return problems


def cmd_run(args):
    record = dict(case=args.case, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    base = os.path.splitext(os.path.abspath(args.json))[0]
    try:
        spec = CASES[args.case]
        vendor, ident_library, fast_library, _ = install()
        expect = expectation(spec, fast_library, vendor)
        record.update(kind=spec["kind"], family=spec["family"], vendor=vendor, expect=expect,
                      identical_library=ident_library, fast_library=fast_library, metric=spec.get("metric"),
                      bands=dict(abs=QUALITY_ABS, rel=QUALITY_REL, agree=AGREE_REL))
        problems = []
        if expect.startswith("n/a:"):
            record.update(verdict="n/a", reason=expect[4:], problems=[])
        elif expect == "fit":
            arms = _run_arms(args.case, {"identical": ident_library, "fast": fast_library}, base)
            for mode, arm in arms.items():
                if not arm.get("ok"):
                    problems.append("the %s arm failed: %s" % (mode, str(arm.get("error"))[:600]))
            if not problems:
                problems = _judge_fit(spec, arms["identical"], arms["fast"], vendor, base)
            record.update(identical=arms["identical"], fast=arms["fast"])
        elif expect == "served":
            arm = _run_arms(args.case, {"fast": fast_library}, base)["fast"]
            record.update(fast=arm)
            if not arm.get("ok"):
                problems.append("the call was not served in the fast library: %s" % str(arm.get("error"))[:600])
            else:
                if not arm.get("finite"):
                    problems.append("the served outputs are not finite")
                if arm.get("vendor_used") is not None and arm["vendor_used"] != "cpu":
                    problems.append("the served call ran vendor_used()=%r, not 'cpu'" % (arm["vendor_used"],))
        else:
            arm = _run_arms(args.case, {"fast": fast_library}, base)["fast"]
            record.update(pattern=spec["pattern"], fast=arm)
            if not arm.get("ok"):
                problems.append("the fast arm failed: %s" % str(arm.get("error"))[:600])
            elif not arm.get("raised"):
                problems.append("expected the refusal %r; the call returned" % spec["pattern"])
            elif arm["error_type"] not in spec["types"] or not re.search(spec["pattern"], arm["error"]):
                problems.append("expected %s matching %r, got %s: %s" % ("/".join(spec["types"]), spec["pattern"],
                                                                      arm["error_type"], arm["error"][:400]))
        if "verdict" not in record:
            record.update(verdict="ok" if not problems else "failed", problems=problems)
    except Exception as error:  # a crash of the case itself: recorded whole, the case fails
        record.update(verdict="failed", problems=["%s: %s" % (type(error).__name__, error)],
                      traceback=traceback.format_exc()[-6000:])
    finally:
        for mode in ("identical", "fast"):   # a run keeps its results, never its arrays (AGENTS.md "What a run keeps")
            try:
                os.remove(base + "." + mode + ".npz")
            except OSError:
                pass
    with open(args.json, "w") as fh:
        json.dump(record, fh, indent=1, default=str)
    print("FAST case=%s verdict=%s %s" % (args.case, record.get("verdict"),
                                          "; ".join(record.get("problems", []))[:600]), flush=True)
    return 0 if record.get("verdict") in ("ok", "n/a") else 1


#: the measured peak RSS of one arm per case (MB): the wheel smoke's committed plan beside this file
PLAN_TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheel_verify_smoke_plan", "fast.tsv")
#: an arm the plan has not measured (wheel_verify_smoke.py MEM_PER_WORKER_MB), and the margin on a measured peak
#: (its MEM_MARGIN)
ARM_MB_DEFAULT = 2048.0
ARM_MB_MARGIN = 1.25


def measured_arm_mb():
    """{case: peak RSS MB of one arm} from PLAN_TSV (unit, rc, status, seconds, peak_rss_mb); {} when absent."""
    out = {}
    try:
        with open(PLAN_TSV) as fh:
            rows = [line.rstrip("\n").split("\t") for line in fh if line.strip()]
    except OSError:
        return out
    col = rows[0].index("peak_rss_mb") if rows and "peak_rss_mb" in rows[0] else None
    for r in rows[1:]:
        try:
            out[r[0]] = float(r[col])
        except (TypeError, ValueError, IndexError):
            pass
    return out


def allocation():
    """(cores, available memory MB or None) of this allocation: tools/ops/allocation.py beside this file (the job's
    MOJOLEARN_ALLOC_CORES, else affinity capped by the cgroup quota; MemAvailable capped by the cgroup limit), loaded
    by path; without it the affinity and /proc/meminfo."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "allocation.py")
    if os.path.isfile(path):
        spec = importlib.util.spec_from_file_location("fast_smoke_allocation", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        avail = mod.mem_available_bytes()
        return mod.cores()[0], (None if avail is None else avail / 2.0 ** 20)
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        with open("/proc/meminfo") as fh:
            avail = next((int(x.split()[1]) / 1024.0 for x in fh if x.startswith("MemAvailable:")), None)
    except OSError:
        avail = None
    return cores, avail


def cmd_all(args):
    """Every case side by side; one line per case and a summary; exit 0 when every case answered ok or n/a.
    PARALLEL PLAN: a fit case runs its two arms at once (two processes, two cores), a refusal case one: workers = the
    allocation's cores / 2 (--workers overrides), and a case starts only while its arms' measured memory (PLAN_TSV x
    ARM_MB_MARGIN, ARM_MB_DEFAULT unmeasured; x2 for a fit case) fits in 90 % of the available memory less the
    running cases' reservations (one case always runs, however large)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(args.out, exist_ok=True)
    cores, avail = allocation()
    workers = max(1, args.workers or cores // 2)
    peaks = measured_arm_mb()
    budget = None if avail is None else 0.9 * avail
    held = [0.0, 0]          # MB reserved, cases running
    cond = threading.Condition()

    def need(case):
        arms = 2 if CASES[case]["kind"] == "fit" else 1
        peak = peaks.get(case)
        return arms * (peak * ARM_MB_MARGIN if peak else ARM_MB_DEFAULT)

    def one(case):
        mb = need(case)
        with cond:
            cond.wait_for(lambda: budget is None or held[1] == 0 or held[0] + mb <= budget)
            held[0] += mb
            held[1] += 1
        try:
            path = os.path.join(args.out, case + ".json")
            p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "run", case, "--json", path],
                               capture_output=True, text=True)
            return case, p.returncode, (p.stdout or p.stderr).strip().splitlines()[-1:] or [""]
        finally:
            with cond:
                held[0] -= mb
                held[1] -= 1
                cond.notify_all()

    bad = 0
    # the largest reservations first, so the small cases fill the room around them
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case, rc, last in pool.map(one, sorted(CASES, key=lambda c: (-need(c), c))):
            bad += rc != 0
            print("%s rc=%d %s" % (case, rc, last[0][:400]), flush=True)
    print("fast smoke: %d cases, %d failed, %d workers of %d cores, memory %s MB (records under %s)"
          % (len(CASES), bad, workers, cores, "unbounded" if budget is None else "%.0f" % budget, args.out))
    return 1 if bad else 0


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    p = sub.add_parser("run")
    p.add_argument("case", choices=sorted(CASES))
    p.add_argument("--json", required=True)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("arm", help="one arm of one case in this process's library (the parent sets MOJOLEARN_LIB_NAME)")
    p.add_argument("case", choices=sorted(CASES))
    p.add_argument("--json", required=True)
    p.add_argument("--npz", required=True)
    p.set_defaults(func=cmd_arm)
    p = sub.add_parser("all")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=0,
                   help="default: the allocation's cores / 2 (each fit case runs two arm processes)")
    p.set_defaults(func=cmd_all)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
