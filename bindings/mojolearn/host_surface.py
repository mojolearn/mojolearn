# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CPU SURFACE OF MOJOLEARN, DECLARED ONCE (the host surface manifest
lane, 2026-09-14).

Before this file the CPU surface had no single statement in code. The
covered training lanes lived in the CPU identity gate's YAML env, the
routing table in `_backend._HOST_MODULES`, the inference lanes in two gate
tools, the recording directories in the workflow, and the README restated
all of it by hand, which is how it came to say k-NN had no CPU path the day
after the k-NN host lane merged. This file is the one source; everything
else READS it:

  `_backend._HOST_MODULES`           is `routed_modules()`, through the
                                     generated table _host_routes.py
                                     (tools/host_routes_table.py --write
                                     after an edit to a route, an inference
                                     route, ADAPTED_MODULES, an expansion GPU
                                     binding or HOST_IMPORT_ALIASES; --check
                                     refuses a stale table). `import mojolearn`
                                     reads that table, never this file
  .github/workflows/cpu-identity-gate.yml
                                     fills COVERED_LANES, HOST_FAMILIES,
                                     HOST_BINDINGS and CLASSICAL_RECORDED
                                     from the command line below, in one step
  tools/identity_break.py            records `host.surface` beside
                                     `host.families` in every CPU column
  tools/docs_facts.py                checks the marked spans of README.md
                                     and SUPPORT_MATRIX.md against it
  bindings/mojolearn/tests/test_host_surface.py
                                     fails when a binding exports a name
                                     this file does not list, when this file
                                     lists a family with no binding source,
                                     when a build shim does not exec
                                     bindings/build_host_family.sh, or when a lane
                                     named here is unknown to the gate that
                                     is supposed to run it

Per host family the manifest declares: the binding basename under
mojolearn/host/, the build shim, the GPU family it routes on a CPU-only
install (None for the three bindings loaded by path, the byte LM's, the
forest's and the tokenizer's, which has no GPU binding at all), the sabotage define its
gate's negative control passes, the identity_break lanes it covers for
TRAINING (the CPU column must read STABLE and IDENTICAL x4 on them), the
lanes and public classes it serves for INFERENCE from a saved model, the
Mojo host modules that ship inside it, the function names it exports, and
whether it ships in a wheel. SINCE 2026-09-16 EVERY FAMILY SHIPS
(lane/ship-cpu-host-families). The "inference only, CPU training internal"
boundary held the sixteen training families back, and the price was the number
that matters: an installed wheel could check 39 of the harness's 211 identity
lanes, because a lane's host binding was not in it. Bitwise reproducibility a
user cannot re-run on their own machine is a claim, not a result. The
objection was size, and size was measured rather than guessed: the sixteen add
7.66 MB uncompressed and 2.19 MB compressed to a wheel whose weight is GPU
bindings (312 MB uncompressed on Linux, 91 files). `ships_in_wheel=False` now
means a deliberate, stated exclusion, and nothing carries one. CPU training became public on 2026-09-20 for estimators
with a supported CPU training binding; nothing enables or forbids it (the
no-op `_cpu_reference` compatibility module was deleted 2026-11-15). Each family declares its compiled CPU capabilities below. The two wheel builders and the packer read
`--wheel-families` and `--wheel-bindings` below instead of naming the byte
LM's binding by hand, and bindings/check_ext_lists.py fails when any of
them carries a host list of its own.

This file imports nothing from the package on purpose. It runs by path
before the package can import (the gate runner has no binding built yet):

    python3 bindings/mojolearn/host_surface.py --covered-lanes
    python3 bindings/mojolearn/host_surface.py --record-covered-lanes
    python3 bindings/mojolearn/host_surface.py --fix-covered-lanes
    python3 bindings/mojolearn/host_surface.py --training-fix-columns
    python3 bindings/mojolearn/host_surface.py --routed-families
    python3 bindings/mojolearn/host_surface.py --bindings --sep ,
    python3 bindings/mojolearn/host_surface.py --classical-recorded
    python3 bindings/mojolearn/host_surface.py --wheel-families
    python3 bindings/mojolearn/host_surface.py --wheel-bindings
    python3 bindings/mojolearn/host_surface.py --wheel-notes
    python3 bindings/mojolearn/host_surface.py --public-reference-lanes
    python3 bindings/mojolearn/host_surface.py --public-reference-candidates
    python3 bindings/mojolearn/host_surface.py --saved-model-inference-owed
    python3 bindings/mojolearn/host_surface.py --markdown
    python3 bindings/mojolearn/host_surface.py --json

Every family carries a `wheel_note` saying why it ships
(lane/expose-inference-surface, 2026-09-16, which introduced the field so that
an exclusion could never be silent). Every note now begins "Ships:", and
bindings/mojolearn/tests/test_host_surface.py fails if one does not: the two
that once read OPEN, `resample` and the `tsa` family's `kpss_test`, were
settled by shipping them, and lane/ship-cpu-host-families then shipped the
rest. A family held back again must say so in its note, which is the only
place the reason belongs.

and `python3 -m mojolearn.host_surface ...` says the same thing on a box
where the package imports.
"""
import argparse as _argparse
import ast as _ast
import json as _json
import os as _os
import sys as _sys

# ------------------------------------------------ the algorithm expansion
#: THE EXPANSION LANES (lane/algos-prep, 2026-09-27; `metrics` joined the same day, lane/metrics).
#: Nine lanes
#: add algorithms in parallel, and this manifest would be the file every one
#: of them edits. So none of them edits it: each lane owns ONE file beside
#: this one, `_surface_<lane>.py`, holding only literal data, and the
#: registries below merge it at import. A lane's fragment may name only its
#: own host family (`x_<lane>`), its own host binding
#: (`_mojolearn_x_<lane>_host`) and its own GPU binding (`_mojolearn_x_<lane>`),
#: and a lane or family name already declared anywhere else is refused by
#: name, so two lanes can never collide here and a fragment can never move an
#: existing family. With every fragment empty the manifest is byte for byte
#: what it was.
EXPANSION_LANES = ("linear", "cluster", "neighbors", "decomp", "prep", "sequence", "trees", "cnn", "ann", "metrics",
                   "tokenizer",
                   # lane fft-1 (2026-11-29): mojolearn.fft, `_surface_fft.py`
                   "fft",
                   # lane image-resample (2026-11-29): mojolearn.image (_surface_image.py)
                   "image",
                   # lane nlme-sim-1 (2026-11-29): mojolearn.pharmacometrics, `_surface_pmx.py`
                   "pmx",
                   # lane survival-2 (2026-11-29): the survival family (bindings/mojolearn/_surface_survival.py)
                   "survival",
                   # lane stats-kit-2 (2026-11-29): the statistics family (bindings/mojolearn/_surface_stats.py)
                   "stats",
                   # the new families (registered by nf-integrate-1, 2026-12-01; mcrisk, geostat, chem and pharmadev
                   # are manifest families, as pkpd, because their bindings are not named _mojolearn_x_<lane>)
                   # lane nf-randstreams (2026-12-01): mojolearn.randstreams, counter-based random streams, Sobol and Halton (_surface_randstreams.py)
                   "randstreams",
                   # lane nf-kalman (2026-12-01): mojolearn.statespace, Kalman filters, smoothers and structural models (_surface_statespace.py)
                   "statespace",
                   # lane nf-particle-hmm (2026-12-01): mojolearn.seqmc, hidden Markov models and particle filters (_surface_seqmc.py)
                   "seqmc",
                   # lane nf-signal (2026-12-01): mojolearn.signal, scipy.signal's filters, designs, resampling and spectra (_surface_signal.py)
                   "signal",
                   # lane nf-orbit (2026-12-01): mojolearn.astro, attitude, frames, geodesy and orbit propagation (_surface_astro.py)
                   "astro",
                   # lane nf-lpqp (2026-12-01): mojolearn.optimize, quadratic and linear programs and the minimizers (_surface_optimize.py)
                   "optimize",
                   # lane nf-survx (2026-12-01): mojolearn.survx, competing risks and parametric survival (_surface_survx.py)
                   "survx",
                   # lane nf-mixed (2026-12-01): mojolearn.mixedmodels, GEE, linear and generalized linear mixed models (_surface_mixedmodels.py)
                   "mixedmodels",
                   # lane nf-causal (2026-12-01): mojolearn.causal, propensity, IPW, doubly robust, matching, meta-learners, uplift (_surface_causal.py)
                   "causal",
                   # lane nf-conformal (2026-12-01): mojolearn.conformal, conformal prediction (_surface_conformal.py)
                   "conformal",
                   # lane nf-mcmc (2026-12-01): mojolearn.bayes, MCMC samplers and diagnostics (_surface_bayes.py)
                   "bayes",
                   # lane nf-pde (2026-12-01): mojolearn.pde, finite-difference, finite-volume and spectral PDE solvers (_surface_pde.py)
                   "pde",
                   # lane nf-medimg (2026-12-01): mojolearn.medimg, medical imaging metrics, regions and registration (_surface_medimg.py)
                   "medimg",
                   # lane nf-neural-ops (2026-12-01): mojolearn.neuralops, graph layers, a molecular MPNN and neural operators (_surface_neuralops.py)
                   "neuralops",
                   # lane nf-portfolio-rsf (2026-12-01): mojolearn.portfolio (_surface_portfolio.py)
                   "portfolio",
                   # lane nf-portfolio-rsf (2026-12-01): the random survival forest (_surface_survx_rsf.py)
                   "survx_rsf")
#: The expansion lanes whose GPU binding builds IDENTICAL ONLY. EMPTY SINCE
#: 2026-09-27 (FAST AND IDENTICAL on every lane, neural included):
#: all nine expansion bindings build FAST and IDENTICAL and join
#: `_backend._CLASSICAL_FAST`, exactly as classical ML does since 2026-09-25.
#: The tuple stays so the tier plumbing (`expansion_gpu_bindings("identical-only")`,
#: every packaging list) keeps one shape; a lane is named here only if its
#: binding cannot build a FAST tier, and then the brief says so. The four
#: EXISTING neural bindings (training, mamba, transformer, embedding) stay
#: identical only in `_backend._IDENTICAL_ONLY` until their FAST tier is
#: built; that is separate work and no expansion lane's concern.
EXPANSION_IDENTICAL_ONLY = ()
#: The only names a fragment may bind, each a literal.
EXPANSION_KEYS = ("GPU_BINDINGS", "FAMILIES", "TRAINING_LANE_NAMES", "PUBLIC_PENDING_LANES")


def expansion_gpu_binding(lane):
    """The one GPU binding `lane` may add."""
    return f"_mojolearn_x_{lane}"


def expansion_host_family(lane):
    """The one host family `lane` may add; its binding is
    `_mojolearn_<family>_host`, built by `bindings/build_<family>_host.sh`."""
    return f"x_{lane}"


def expansion_fragment_path(lane):
    return _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), f"_surface_{lane}.py")


def _read_expansion_fragment(lane):
    """One lane's fragment as a dict of EXPANSION_KEYS, refused unless it is
    literal data binding only its own names."""
    path = expansion_fragment_path(lane)
    if not _os.path.isfile(path):
        raise RuntimeError(f"host_surface: the {lane} lane's fragment {path} is missing; "
                           "every expansion lane ships one, empty until the lane declares something")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    tree = _ast.parse(text, filename=path)
    out = {"GPU_BINDINGS": (), "FAMILIES": (), "TRAINING_LANE_NAMES": {}, "PUBLIC_PENDING_LANES": {}}
    bound = set()
    for k, node in enumerate(tree.body):
        if k == 0 and isinstance(node, _ast.Expr) and isinstance(node.value, _ast.Constant):
            continue  # the docstring
        if not (isinstance(node, _ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], _ast.Name) and node.targets[0].id in EXPANSION_KEYS):
            raise RuntimeError(f"host_surface: {path}:{getattr(node, 'lineno', '?')}: a fragment binds only "
                               f"{', '.join(EXPANSION_KEYS)}, each once, as literal data")
        if node.targets[0].id in bound:
            # R8: a second binding would silently win; each key is bound once
            raise RuntimeError(f"host_surface: {path}:{node.lineno}: {node.targets[0].id} is bound twice; "
                               "a fragment binds each key once")
        bound.add(node.targets[0].id)
        # `dict(key=value, ...)` is the manifest's own spelling of a family;
        # nothing else is callable in a fragment.
        for sub in _ast.walk(node.value):
            if isinstance(sub, _ast.Call) and not (isinstance(sub.func, _ast.Name) and sub.func.id == "dict"):
                raise RuntimeError(f"host_surface: {path}:{sub.lineno}: only dict(...) may be called in a fragment")
            if isinstance(sub, _ast.Name) and sub.id != "dict":
                raise RuntimeError(f"host_surface: {path}:{sub.lineno}: a fragment names nothing but literals "
                                   f"({sub.id!r})")
        out[node.targets[0].id] = eval(compile(_ast.Expression(node.value), path, "eval"),  # noqa: S307
                                       {"__builtins__": {"dict": dict}})
    gpu, family = expansion_gpu_binding(lane), expansion_host_family(lane)
    if not isinstance(out["GPU_BINDINGS"], tuple) or set(out["GPU_BINDINGS"]) - {gpu}:
        raise RuntimeError(f"host_surface: {path}: GPU_BINDINGS may hold only {gpu!r}")
    if not isinstance(out["FAMILIES"], tuple) or len(out["FAMILIES"]) > 1:
        raise RuntimeError(f"host_surface: {path}: FAMILIES is a tuple of at most one family, {family!r}")
    for f in out["FAMILIES"]:
        if not isinstance(f, dict) or f.get("family") != family or f.get("binding") != f"_mojolearn_{family}_host":
            raise RuntimeError(f"host_surface: {path}: the lane's family is family={family!r}, "
                               f"binding='_mojolearn_{family}_host'")
        if f.get("routes") not in (None, gpu):
            raise RuntimeError(f"host_surface: {path}: {family} may route only {gpu!r} (or None)")
    for key in ("TRAINING_LANE_NAMES", "PUBLIC_PENDING_LANES"):
        if not isinstance(out[key], dict) or not all(isinstance(n, str) and isinstance(v, str)
                                                     for n, v in out[key].items()):
            raise RuntimeError(f"host_surface: {path}: {key} is a dict of lane name -> sentence")
    return out


_EXPANSION = {lane: _read_expansion_fragment(lane) for lane in EXPANSION_LANES}


def _merge_expansion(key, base):
    """`base` (a tuple of families or a dict keyed by lane) with every lane's
    fragment `key` added, refusing any name that is already declared."""
    if isinstance(base, tuple):
        seen = {f["family"] for f in base} | {f["binding"] for f in base}
        added = []
        for lane in EXPANSION_LANES:
            for f in _EXPANSION[lane][key]:
                if f["family"] in seen or f["binding"] in seen:
                    raise RuntimeError(f"host_surface: _surface_{lane}.py redeclares {f['family']}")
                seen |= {f["family"], f["binding"]}
                added.append(f)
        return base + tuple(added)
    out = dict(base)
    for lane in EXPANSION_LANES:
        for name, value in _EXPANSION[lane][key].items():
            if name in out:
                raise RuntimeError(f"host_surface: _surface_{lane}.py redeclares {key}[{name!r}]")
            out[name] = value
    return out


def expansion_gpu_bindings(tier="all"):
    """The GPU bindings the expansion lanes declare, in lane order. `tier`:
    'all'; 'classical' (FAST and IDENTICAL, `_backend._CLASSICAL_FAST`);
    'identical-only' (`EXPANSION_IDENTICAL_ONLY`). Every packaging list that
    names GPU bindings appends this, so a lane's binding enters the wheel,
    the builds and the smokes from its fragment alone
    (bindings/check_ext_lists.py holds every reader to it)."""
    if tier not in ("all", "classical", "identical-only"):
        raise ValueError(f"tier must be all, classical or identical-only, not {tier!r}")
    return [b for lane in EXPANSION_LANES for b in _EXPANSION[lane]["GPU_BINDINGS"]
            if tier == "all" or (tier == "identical-only") == (lane in EXPANSION_IDENTICAL_ONLY)]


def expansion_gpu_scripts(tier="all"):
    """The build script of each `expansion_gpu_bindings(tier)` binding:
    `_mojolearn_x_<lane>` builds through `bindings/build_x_<lane>.sh`."""
    return [f"build_{b[len('_mojolearn_'):]}.sh" for b in expansion_gpu_bindings(tier)]


def expansion_lane_of(name):
    """The expansion lane that owns binding or family `name`, or None."""
    for lane in EXPANSION_LANES:
        fam = expansion_host_family(lane)
        if name in (expansion_gpu_binding(lane), fam, f"_mojolearn_{fam}_host"):
            return lane
    return None


#: Where this manifest lives, recorded into every CPU column.
SOURCE = "bindings/mojolearn/host_surface.py"

#: The one builder every family compiles through; bindings/build_<family>_host.sh
#: is a two-line shim that execs it with the family name.
BUILDER = "bindings/build_host_family.sh"

#: The GPU columns the TRAINING gate diffs the CPU column against
#: (cpu-identity-gate.yml, --require-columns 4 on the covered lanes). The
#: record must not lag the surface: the 2026-09-13 three-column record
#: predates the kde and svc model cells and the holtwinters infer cells the
#: CPU column now carries, so the gate at 7bf4f4cc9 failed on all seven
#: runners with "require-columns 4 ... 27 short". The 47-lane
#: record taken at 7bf4f4cc9 (pca-whiten included) was the one this surface
#: was diffed against until 2026-09-14 afternoon; the 136-lane record at
#: 4048e1b51 (the 2712/2713 fix, the sixteen one-device par-* lanes) is the
#: one now; the manifest step of the workflow fails, before any build, when a
#: column named here is not in the checkout. Its AMD column is the MI325X one
#: (DigitalOcean, gfx942): the MI300X column of the same record is incomplete
#: (the 60-minute Hot Aisle cap cut it before iforest, iforest-tuned and five
#: par-* lanes), and iforest is a covered lane, so require-columns 4 could not
#: hold against it. Since 2026-09-14 night the 166-lane record at 1eea14f80
#: (the batch part, fifteen more par-* lanes, every lane complete on all three
#: columns, the AMD column MI325X again) is the one; it carries one DIVERGENT
#: training cell, kmeans-sqrt/wide (the H100 inertia stands alone), on a lane no
#: CPU column covers, and the workflow asserts that count exactly. That cell is
#: fixed since 9fde8f5f7 (DEVIATIONS 2715 and 2716); the kmeans lanes' cells
#: after the fix are verification/records/identity/2026-09-14_kmeans-sqrt-fix,
#: which the workflow asserts IDENTICAL x3 in its own step.
#:
#: release-0845 (2026-10-14): the record is the one taken from pip-installed
#: 0.8.44 with the wheel's own harness (commit b6c49ce41): Apple M4, NVIDIA
#: L40S (sm_89) and AMD MI325X (gfx942), 454 lanes x 9 fixtures, 4086 cells,
#: every one IDENTICAL x3 (its diff.txt beside the columns). The 2026-09-14
#: record named kmeans-cosine, a lane the harness no longer defines, so
#: `python -m mojolearn identity` on a GPU box refused before it ran. The new
#: record does not carry the one-device par-* lanes, so the command does not
#: run them. The wheels ship this record instead
#: (bindings/macos/build_release_wheel.sh, bindings/linux/pack_wheel.py read
#: this tuple). No Mojo code changed between b6c49ce41 and this release's
#: identity lanes' kernels, and the new TSNE and IVFSQIndex options are off by
#: default, so the record stands for 0.8.45.
#: THIS RELEASE'S TRAINING GPU COLUMNS (lane verify-ships, 2026-12-02; one version only): written at identity-admit
#: from the admitted table by tools/identity_ledger.py and repacked into the wheels under
#: mojolearn/identity_columns/training_columns/, replacing the October 0.8.x record (2026-10-14_0844-pypi, deleted).
#: Fixed names, so the repack replaces the three members the build packed.
TRAINING_GPU_COLUMNS = (
    "verification/training_columns/apple.json",
    "verification/training_columns/nvidia.json",
    "verification/training_columns/amd.json",
)

#: Covered lanes whose cells in TRAINING_GPU_COLUMNS predate a fix of the
#: lane (or that the record does not carry), with the columns taken after the
#: fix, which the training gate diffs those lanes against instead. EMPTY
#: since release-0845: the 2026-10-14 record carries kmeans-sqrt, embedding,
#: embedding-sort, ivf and ivf-euclidean after their fixes on all three
#: columns, so the 2026-09-14 kmeans-sqrt-fix, 2026-09-15 embedding-sort and
#: 2026-09-14 ivf-euclidean records are superseded. A lane joins this list
#: again only when a fix lands after the record and before the next one.
TRAINING_FIX_COLUMNS = ()
TRAINING_FIX_LANES = ()

#: The GPU columns the classical INFERENCE gate compares each host identity
#: hash against (tools/classical_host_gate.py check --gpu-column).
CLASSICAL_GPU_COLUMNS = (
    "verification/records/identity/2026-09-14_46-lanes/apple-m4.json",
    "verification/records/identity/2026-09-14_46-lanes/nvidia-h100-sm_90a.json",
    "verification/records/identity/2026-09-14_46-lanes/amd-mi300x-gfx942.json",
)

#: The classical inference recordings (one directory per GPU box and lane
#: set; every fixture under each must be RECORDED or the gate exits 2).
CLASSICAL_RECORDED = (
    "verification/records/classical_host/2026-09-13-apple-m4",
    "verification/records/classical_host/2026-09-14-nvidia-h100",
    "verification/records/classical_host/2026-09-14-amd-mi300x",
    "verification/records/classical_host/2026-09-14-apple-m4-kde-svc",
    "verification/records/classical_host/2026-09-14-apple-m4-knn",
    "verification/records/classical_host/2026-09-14-nvidia-h100-b",
    "verification/records/classical_host/2026-09-14-amd-mi300x-b",
    "verification/records/classical_host/2026-09-14-apple-m4-multiclass",
    "verification/records/classical_host/2026-09-15-apple-m4-neighbors-density",
    # lane/inference-linear-svm (2026-09-15): the 17 saved-model lanes that
    # joined the estimators family's inference lanes, recorded on the M4's
    # Metal set on three fixtures. The NVIDIA and AMD recordings of these
    # lanes are owed to the next release record; their infer cells in the
    # 166-lane record are the cross-vendor comparison until then.
    "verification/records/classical_host/2026-09-15-apple-m4-linear-kernel",
    # lane/inference-forecast-umap-pca (2026-09-15): pca-full-whiten and umap,
    # recorded on the M4's Metal set; both bind families the gate builds.
    # The 2026-09-15 recording predates UMAP.transform becoming row separable
    # (2026-09-16, LANE_REVISIONS "umap"), so its umap expectations are stale
    # and the CPU build rightly differs from them on every fixture. The
    # 2026-09-18 recording is the same nine fixtures of both lanes, recorded on
    # Metal after that fix (aff968968; its README and host-check.json).
    "verification/records/classical_host/2026-09-18-apple-m4-umap-pca",
    # lane/inference-svm (2026-09-15): svc-linear, svc-poly, svr and
    # svr-linear, recorded on the M4's Metal set on all nine fixtures. The
    # NVIDIA and AMD recordings are owed to the next release record.
    "verification/records/classical_host/2026-09-15-apple-m4-svm",
    # lane/saved-model-reference-gaps (2026-09-16): dbscan, agglomerative,
    # spectral and spectral-precomputed, the four predicts that shipped on
    # 2026-09-15 with no recording at all, on all nine fixtures each. Recorded
    # on a RunPod NVIDIA A100 (sm_80), which is the first recording in this
    # list taken anywhere but the M4; `check` on the same box read
    # `gate verdict IDENTICAL (36 fixtures, exit 0)` and the predict-only
    # sabotage host set read `EXPECTED MISMATCH SEEN` with `unmoved` EMPTY
    # under --every-fixture, so every one of the 36 cells was watched to fail
    # before it was believed. The Apple and AMD recordings are owed to the
    # next release record; the identity columns behind these cells are
    # verification/records/identity/2026-09-16_predict-nvidia.
    "verification/records/classical_host/2026-09-16-nvidia-predict",
    # lane/classical-host-recordings (2026-09-16): the six FITTED k-means
    # lanes, the last entry SAVED_MODEL_INFERENCE_OWED had, on all nine
    # fixtures each. Recorded on a RunPod NVIDIA A100-SXM4-80GB (sm_80) and
    # checked on BOTH host architectures: `gate verdict IDENTICAL (54
    # fixtures, exit 0)` on the box's x86-64 bindings AND on the M4's arm64
    # ones, so a model fitted on an A100 answers predict and transform with
    # the A100's bits on a machine with no GPU. Both sabotage host sets, the
    # family define and MOJOLEARN_KMEANS_PREDICT_SABOTAGE, read `EXPECTED
    # MISMATCH SEEN` with `unmoved` EMPTY under --every-fixture on both
    # architectures. The family define had NO arm on this side of the
    # library until that lane added one, and its --every-fixture arm read
    # `SABOTAGE NOT CAUGHT` on all 54 when it was first rehearsed. The Apple
    # and AMD recordings are owed to the next release record; the identity
    # column behind these cells is
    # verification/records/identity/2026-09-16_kmeans-and-spectral-cpu.
    "verification/records/classical_host/2026-09-16-nvidia-kmeans",
    # The AMD column of the same six lanes, same nine fixtures, on a RunPod
    # MI300X (gfx942): `gate verdict IDENTICAL (54 fixtures, exit 0)` and the
    # predict-define sabotage arm caught on all 54 under --every-fixture. The
    # AMD PREDICT recording from the same box is 3 of 36 and is deliberately
    # NOT listed here: its `record` died with hipErrorOutOfMemory in
    # dbscan_fit_core, so it is kept, named partial, at
    # verification/records/classical_host/2026-09-16-amd-predict-partial.
    #
    # WHY IT DIED, ANSWERED BY lane/amd-dbscan-oom THE SAME DAY: not a leak
    # and not the code. A second RunPod MI300X reproduced the same refusal,
    # and its card had 360.4 MiB of 196592.0 MiB FREE before `import
    # mojolearn` ran, with 178.6 GiB held by a kfd process outside the
    # container. A dedicated DigitalOcean MI325X ran the same three DBSCAN
    # lanes at `cells=27 stable=27 moved=0 refused=0` with device memory flat
    # at a 1.5 GiB plateau. The AMD predict column is owed on a card that is
    # ours, and there is nothing to fix first.
    "verification/records/classical_host/2026-09-16-amd-kmeans",
)

#: The saved ARIMA recordings (lane/inference-forecast-umap-pca, 2026-09-15),
#: checked with `tools/classical_host_gate.py check` like CLASSICAL_RECORDED
#: but kept apart from it: they bind `_mojolearn_forecast_host`, a family
#: with no route. The CPU identity gate workflow builds every family the
#: manifest declares and checks this list, with SEARCH_LOOKUP_RECORDED and
#: INFERENCE_ONLY_RECORDED, as `saved_model_recorded()` (production must
#: match, the sabotage host set must differ on every lane).
FORECAST_RECORDED = (
    "verification/records/classical_host/2026-09-15-apple-m4-arima",
    # lane/inference-holtwinters (2026-09-15): holtwinters and
    # holtwinters-multiplicative, recorded on the M4's Metal set.
    "verification/records/classical_host/2026-09-15-apple-m4-holtwinters",
    # lane/arima-exog (2026-09-15): arima-exog and arima-exog-seasonal, the
    # saved mojolearn-arima-2 models (the fit's regressors travel in the
    # file), recorded on the M4's Metal set, nine fixtures each.
    "verification/records/classical_host/2026-09-15-apple-m4-arima-exog",
)

#: The iforest, GMM and HDBSCAN saved-model recordings (the neighbors and
#: density inference lane, 2026-09-15), checked with
#: `tools/classical_host_gate.py check` like CLASSICAL_RECORDED but kept apart
#: from it, as FORECAST_RECORDED is: the GMM and HDBSCAN models bind the
#: unrouted mixture_infer and hdbscan_infer families (the gp recordings bind
#: gp_infer). The CPU identity gate workflow checks it through
#: `saved_model_recorded()`.
INFERENCE_ONLY_RECORDED = (
    "verification/records/classical_host/2026-09-15-apple-m4-iforest-gmm-hdbscan",
    "verification/records/classical_host/2026-09-15-apple-m4-gp-gmm-sample",
)

#: The saved IVF-Flat index and embedding table recordings
#: (lane/inference-embedding-ivf-cholesky, 2026-09-15), checked with
#: `tools/classical_host_gate.py check` like FORECAST_RECORDED and kept apart
#: from CLASSICAL_RECORDED for the same reason: they bind
#: `_mojolearn_ivf_search_host` and `_mojolearn_embedding_infer_host`,
#: families with no route. The CPU identity gate workflow checks it through
#: `saved_model_recorded()`.
SEARCH_LOOKUP_RECORDED = (
    "verification/records/classical_host/2026-09-15-apple-m4-ivf-embedding",
)

def saved_model_recorded():
    """The saved-model recordings that bind the unrouted inference-only
    families (forecast, mixture_infer, gp_infer, hdbscan_infer, ivf_search,
    embedding_infer), checked by the CPU identity gate apart from
    CLASSICAL_RECORDED."""
    return list(FORECAST_RECORDED + INFERENCE_ONLY_RECORDED + SEARCH_LOOKUP_RECORDED)


#: The forest inference recordings: every directory under this root whose
#: expected.json says RECORDED (the workflows sort them at run time).
FOREST_RECORDED_ROOT = "verification/records/forest_host"

#: The identity_break lanes with a CPU TRAINING path, in the gate's order,
#: with the name the docs use for each.
TRAINING_LANE_NAMES = {
    "kernel-ridge-poly": "kernel ridge poly kernel variant",
    "kernel-ridge-sigmoid": "kernel ridge sigmoid kernel variant",
    "kernel-ridge-laplacian": "kernel ridge laplacian kernel variant",
    "nystroem-poly": "nystroem poly kernel variant",
    "nystroem-sigmoid": "nystroem sigmoid kernel variant",
    "nystroem-laplacian": "nystroem laplacian kernel variant",

    # Logical row shards; pending independent reference qualification.
    "select-d": "ordinary differencing order selection",
    "gemm-pinned": "pinned GEMM",
    "kde": "kernel density",
    "holtwinters": "Holt-Winters",
    "lasso": "lasso",
    "elasticnet": "elasticnet",
    "svc": "SVC",
    "svc-gamma-scale": "SVC and SVR with gamma='scale'",
    "agglomerative": "agglomerative clustering",
    "et-clf": "the Extra Trees classifier",
    "et-reg": "the Extra Trees regressor",
    # lanes sk-kernels / sk-final (2026-10-15): sample_weight through the
    # weighted Extra Trees fits, exported by _mojolearn_trees_host.
    "et-clf-weighted": "the Extra Trees classifier with sample_weight",
    "et-reg-weighted": "the Extra Trees regressor with sample_weight",
    "iforest": "the isolation forest",
    # Workstream E (lane/cpu-training-e, 2026-09-14). The k-NN lanes' fit
    # stores the index and their train cell is the host search the knn host
    # inference lane already serves; pca, pca-whiten, tsvd, ols and ridge
    # train through decomposition/host/pca_oracle.mojo and
    # glm/host/glm_oracle.mojo. The seven-runner gate read the four-column
    # diff IDENTICAL on every covered cell at 2b7f991b6.
    "knn": "nearest neighbors",
    "knn-clf": "the k-NN classifier",
    "knn-reg": "the k-NN regressor",
    "pca": "PCA",
    "pca-whiten": "whitened PCA",
    "tsvd": "truncated SVD",
    "ols": "linear regression",
    "ridge": "ridge",
    "dbscan": "DBSCAN",
    # Workstream E batch 2 (lane/cpu-training-e2, 2026-09-14): k-means trains
    # through cluster/host/kmeans_oracle.mojo, exported as kmeans_fit from
    # the core host binding. The seven-runner gate read all nine fixtures
    # IDENTICAL x4.
    "kmeans": "k-means",
    # Workstream E batch 2: the five metrics of the lane (accuracy, ARI,
    # v-measure, r2, silhouette) through metrics/host/metrics_oracle.mojo,
    # the metrics family's own host binding; the lane also fits a KMeans,
    # served by the core family above.
    "metrics": "the metrics",
    # The spectral lane, same batch: the spectral host oracle moved to
    # spectral/host/spectral_oracle.mojo with the k-NN graph, the symmetrize
    # kernel and the k-means recluster restated, reached through the metrics
    # host binding's spectral_native_api_v1.
    "spectral": "spectral clustering",
    # The two scaler lanes, same batch: preprocessing/host/scaler_oracle.mojo
    # through the preprocessing family's own host binding.
    "standard-scaler": "the standard scaler",
    "minmax-scaler": "the min-max scaler",
    "scaler-fit-transform": "the standard and min-max scalers' fit_transform",
    # The logistic lane, same batch: glm/host/qn_oracle.mojo, the L-BFGS
    # arm of the quasi-Newton solver, reached through the estimators host
    # binding's QN table.
    "logistic": "logistic regression",
    # Workstream E batch 3 (2026-09-14): the random forests train through
    # ensemble/host/rf_oracle.mojo, the device trainer restated on the host,
    # exported under the GPU binding's names from the rf family's own host
    # binding. The sabotage arm of these two lanes is DECLARED and has not
    # been observed to fire in any committed column.
    # .github/workflows/cpu-identity-gate.yml builds the sabotage host set and
    # runs them under it on every run, and uploads the result as an artifact
    # that no step commits.
    "rf-clf": "the random forest classifier",
    "rf-reg": "the random forest regressor",
    # CPU training batch 2 declared (lane/cpu-training-batch2-declare,
    # 2026-09-14): lanes the host bindings above already serve that the
    # 47-lane record lacked, so they could not be declared against it; the
    # 136-lane record carries every one, IDENTICAL on its three columns.
    # k-means with the random start (three restarts), an explicit start and
    # sample weights, all through the core family's kmeans_fit and
    # host_fit_main, whose quantized accumulation carries the sabotage unit.
    "kmeans-random": "k-means with a random start",
    "kmeans-array": "k-means from given centroids",
    "kmeans-weighted": "weighted k-means",
    # The scalers without centering, without scaling, and with a
    # non-default range and the clamp, through the preprocessing family's
    # host binding (the shifted slab tree reaches the first two, the
    # min-max offset arm the third).
    "standard-scaler-no-mean": "the standard scaler without centering",
    "standard-scaler-no-std": "the standard scaler without scaling",
    "minmax-scaler-clip": "the clipped min-max scaler",
    # Spectral clustering on a precomputed affinity: spectral_native_api_v1
    # in the metrics host binding over host_spectral_fit_predict_coo_keep, and
    # the dense affinity's COO scan (spectral_preparation_native_api_v1 over
    # nonzero_f64_count / nonzero_f64_fill) in the core host binding.
    "spectral-precomputed": "spectral clustering on a precomputed affinity",
    # lane/expose-spectral-embedding (2026-09-20): SpectralEmbedding and
    # manifold.spectral_embedding, through spectral_native_api_v1 in the
    # metrics host binding over host_spectral_embedding_dataset and
    # host_spectral_embedding_coo (the by-name spectral_embedding_dataset /
    # spectral_embedding_graph exports were deleted 2026-11-23: no caller).
    "spectral-embedding": "spectral embedding (Laplacian eigenmaps)",
    # Workstream E, the gp host lane (2026-09-14): the Gaussian process fit
    # and predict through gaussian_process/host/gpr_oracle.mojo over
    # cholesky/host/chol_oracle.mojo and gemm_oracle, exported under the GPU
    # binding's names from the gp family's own host binding. There is no
    # optimizer on any column (DEVIATION 1761), so the fit is the kernel
    # matrix, the ridge, the factorization, the solve and three scalars.
    # At bafab59ef all nine training and infer cells of each lane read
    # IDENTICAL x4, and the sabotage build moves every one. That move is
    # carried by committed columns under verification/records/identity, so it
    # can be re-checked here rather than in a CI log.
    "gp": "the Gaussian process with an RBF kernel",
    "gp-matern12": "the Gaussian process with a Matern kernel at nu 0.5",
    "gp-matern32": "the Gaussian process with a Matern kernel at nu 1.5",
    "gp-matern52-ard": "the Gaussian process with an ARD Matern kernel at nu 2.5",
    # lane/cpu-training-small-gaps (2026-09-15): normalize_y=True, the folds
    # through the preprocessing host binding's standard_fit and standard_transform.
    "gp-normalize-y": "the Gaussian process with normalized targets",
    "gp-optimize": "Gaussian process hyperparameter optimization",
    "gp-optimize-restarts": "Gaussian process hyperparameter optimization with restarts",
    "gp-lml-theta": "the Gaussian process log marginal likelihood and its gradient at a given theta",
    # Gaussian process classification (lane/gaussian-process-classifier,
    # 2026-09-15): gaussian_process/host/gpc_oracle.mojo over the gp oracle's
    # kernel matrix, the Cholesky oracle and gemm_oracle, the Newton steps in
    # gaussian_process/host/gpc_steps.mojo (the GPU path compiles the same
    # file). No GPU record carries these lanes yet, so their cells are OWED.
    "gpc": "the binary Gaussian process classifier",
    "gpc-multiclass": "the one-vs-rest Gaussian process classifier",
    # lane/unlaned-public-algorithms (2026-09-20): the two
    # `parallel_gaussian_process` entries `tools/verify_surface_index.py`
    # reported with NO identity lane at all. Their shards are CLASSES, cut in
    # the driver's own Python and merged there in class order, and each shard
    # is this family's host `gpc_fit`/`gpc_predict` -- the same arithmetic the
    # two lanes above hash -- so `gpc_class_fit` and `gpc_class_predict`
    # joined `the native shard drivers' CPU route (bindings/parallel_shard_native_door.mojo)` and these two take a CPU column.
    # `PUBLIC_INAPPLICABLE_PREFIXES` keeps every `par-*` lane out of the public
    # reference set, so being covered here does not make them public.
    # lane/cpu-routes-gpu-only-four (2026-09-20): the other FOUR of that
    # census, which the same lane declared had "no cpu route" and could never
    # have one. Three of the four refusals turned out to be about RESIDENCY
    # or about DEVICE ISOLATION, not about arithmetic, and the fourth about a
    # device inventory. Each now has a host arm or a host route, and each
    # takes a CPU column whose oracle is in the cell: the two decode sessions
    # against the per-call step their own docstrings name, `par-causal-lm`
    # against a plain in-process `CausalLM`, `par-cross-val` against the
    # serial `cross_val_score`. That is AGREEMENT, not rightness.
    "mamba1-decode-session": "the resident Mamba-1 decode session",
    "mamba2-decode-session": "the resident Mamba-2 decode session",
    "mamba3-decode-session": "the resident Mamba-3 decode session",
    "transformer-decode-session": "the resident Transformer decode session",
    "transformer-decode-load-state": "the Transformer decode session reloaded from its state",
    # CPU training batch 3 (lane/cpu-training-batch3, 2026-09-14): option
    # variants of families that already had a host path, every one in the
    # 136-lane record and IDENTICAL x4 against its three GPU columns on the
    # M4's CPU column (one core) before the gate ran. Served by the host
    # entries as they stood: the k-NN squared euclidean metric and the
    # distance-weighted vote and mean (core), the transposed GEMM ops
    # (linalg), brute-force L1 DBSCAN, the five kernel and metric pairs and
    # the weighted KDE, OLS without an intercept and with weights, ridge
    # without an intercept, unpenalized logistic regression without an
    # intercept (estimators), elasticnet at the l2 end without an intercept
    # (solver), the multiplicative Holt-Winters (tsa), the linear SVC and the
    # tuned isolation forest (svm).
    "knn-sqeuclidean": "nearest neighbors under squared euclidean distance",
    "knn-clf-distance": "the distance-weighted k-NN classifier",
    "knn-reg-distance": "the distance-weighted k-NN regressor",
    "gemm-transposed": "the transposed GEMM ops",

    # lane/linalg-public (2026-09-19): the three decompositions this tree
    # already computed inside PCA, TruncatedSVD, Nystroem, SpectralClustering
    # and the ARIMA least squares, under their own numpy names.
    "linalg-qr": "the Householder QR's R factor, both slice arms",
    "linalg-eigh": "the symmetric Jacobi eigendecomposition, ascending",
    "linalg-svdvals": "the singular values, descending",
    "safetensors-widen-f16": "float16 checkpoint weights widened to float32",
    "dbscan-brute-l1": "brute-force DBSCAN under manhattan distance",
    "kde-tophat-sqeuclidean": "kernel density with the tophat kernel under squared euclidean distance",
    "kde-epanechnikov-l1": "kernel density with the Epanechnikov kernel under manhattan distance",
    "kde-exponential-chebyshev": "kernel density with the exponential kernel under chebyshev distance",
    "kde-linear-cosine": "kernel density with the linear kernel under cosine distance",
    "kde-cosine-minkowski": "kernel density with the cosine kernel under minkowski distance",
    "kde-weighted": "weighted kernel density",
    "ols-no-intercept": "linear regression without an intercept",
    "ols-weighted": "weighted linear regression",
    "ridge-no-intercept": "ridge without an intercept",
    "logistic-unpenalized-no-intercept": "unpenalized logistic regression without an intercept",
    "elasticnet-l2end-no-intercept": "elasticnet at the l2 end without an intercept",
    "holtwinters-multiplicative": "multiplicative Holt-Winters",
    "svc-linear": "the linear SVC",
    # lane/cpu-training-small-gaps (2026-09-15): SVC(kernel='poly') through the
    # svm host binding's svc_fit and svc_predict (degree and coef0 in params).
    "svc-poly": "the polynomial SVC",
    "iforest-tuned": "the tuned isolation forest",
    # Same batch, each needing a host restatement it did not have: the
    # cosine, manhattan, chebyshev and minkowski k-NN metrics
    # (core/knn_host_predict.mojo over metric_distance_kernel's cores), the
    # ball cover's radius and k-NN queries as an exhaustive scan (the cover
    # prunes exactly), the weighted DBSCAN core test
    # (dbscan/host/dbscan_oracle.mojo), the OWL-QN arm and the softmax loss
    # (glm/host/qn_oracle.mojo), the KPSS test (tsa/checks/kpss_oracle.mojo),
    # and epsilon-SVR (svm/host/smo_oracle.mojo's regression arm).
    "knn-manhattan": "nearest neighbors under manhattan distance",
    "knn-chebyshev": "nearest neighbors under chebyshev distance",
    "knn-cosine": "nearest neighbors under cosine distance",
    "knn-minkowski-p3": "nearest neighbors under minkowski distance at p 3",
    "knn-rbc": "nearest neighbors over the random ball cover",
    "radius": "radius neighbors",
    "radius-manhattan": "radius neighbors under manhattan distance",
    "radius-chebyshev": "radius neighbors under chebyshev distance",
    "radius-minkowski-p3": "radius neighbors under minkowski distance at p 3",
    "dbscan-weighted": "weighted DBSCAN",
    "logistic-l1": "l1-penalized logistic regression",
    "logistic-elasticnet": "elasticnet-penalized logistic regression",
    "logistic-multiclass": "multiclass logistic regression",
    # lane/expose-qn-objectives (2026-09-20): the six one-target
    # quasi-Newton objectives (glm/host/qn_oracle.mojo::host_one_target_lz).
    "linear-svc": "linear SVC on the hinge loss",
    "linear-svc-squared-hinge": "linear SVC on the squared hinge loss",
    "linear-svr": "linear SVR on the epsilon-insensitive loss",
    "linear-svr-squared": "linear SVR on the squared epsilon-insensitive loss",
    "qn-squared": "quasi-Newton regression on the squared loss",
    "qn-absolute": "quasi-Newton regression on the absolute loss",
    "kpss": "the KPSS stationarity test",
    "svr": "SVR",
    "svr-linear": "the linear SVR",
    # The pca-full-whiten lane (lane/cpu-training-pca-whiten, 2026-09-14):
    # PCA with svd_solver='full' trains through
    # decomposition/host/pca_full_oracle.mojo, the tall TSQR Householder QR
    # and the one-sided Jacobi of svd_full.mojo restated on the host,
    # exported as pca_fit_full from the estimators host binding (a wide
    # matrix refuses by name). IDENTICAL x4 on all 27 train, infer and model
    # cells on the M4's CPU column (one core) before the gate ran, and the
    # sabotage build DIVERGENT on all 27.
    "pca-full-whiten": "whitened PCA through the full SVD",
    # lane cpu (2026-09-27): the inverse transforms, which refused on a
    # CPU-only install until the estimators host binding exported
    # `inverse_transform` (core/classical_host_predict.mojo::
    # host_inverse_transform_into); the whitened one was exported and never
    # hashed.
    "pca-inverse": "PCA's inverse transform",
    "pca-whiten-inverse": "whitened PCA's inverse transform",
    "tsvd-inverse": "truncated SVD's inverse transform",
    # The metrics-classification lane (lane/cpu-training-metrics-classification,
    # 2026-09-14): precision, recall and F1 under every average, the
    # zero-division arms, the log loss, the ROC AUC, the confusion matrix, the
    # precision-recall curve, the three regression errors, the Rand index, the
    # KL divergence and trustworthiness through
    # metrics/host/classification_oracle.mojo, exported under the GPU binding's
    # names from the metrics host binding. IDENTICAL x4 on all
    # nine train cells on the M4's CPU column (one core) before the gate ran,
    # and the sabotage build DIVERGENT on all nine.
    "metrics-classification": "the classification, ranking and regression metrics",
    # The metrics-fowlkes-mallows lane (lane/cpu-training-small-gaps,
    # 2026-09-15): scikit-learn's fowlkes_mallows_score over the integer
    # contingency matrix, host_fowlkes_mallows in
    # metrics/host/metrics_oracle.mojo, exported under the GPU binding's name.
    "metrics-fowlkes-mallows": "the Fowlkes-Mallows index",
    "metrics-homogeneity-completeness": "the combined homogeneity, completeness and V-measure scores",
    # The weighted score lanes (lane/cpu-training-small-gaps, 2026-09-15):
    # score(X, y, sample_weight) of the gradient boosting adapters and the
    # random forests through host_weighted_accuracy and host_weighted_r2 in
    # metrics/host/metrics_oracle.mojo, exported from the metrics host binding.
    "gbdt-adapter-score-weighted": "the weighted scores of the gradient boosting classifier and regressor",
    "rf-score-weighted": "the weighted scores of the random forest classifier and regressor",
    # The mlp lane (SmallMLPTrainer) was removed with SmallMLPTrainer and
    # MLPInference on 2026-12-01 (docs/TOMBSTONES.md SMALL_MLP_TRAINER).
    # Workstream E batch 3 (2026-09-14): gradient boosting on its default
    # symmetric tree with the Logloss loss trains through
    # gbdt/host/gbdt_oracle.mojo, the device trainer restated on the host,
    # exported under the GPU binding's names from the gbdt family's own host
    # binding. The other GBDT lanes refused by name until 2026-09-15. The
    # sabotage arm of the four GBDT lanes is DECLARED and has not been
    # observed to fire in any committed column. The CPU identity gate builds
    # the sabotage host set and runs them under it on every run, and uploads
    # the result as an artifact that no step commits.
    "gbdt-symmetric": "gradient boosting on symmetric trees with the Logloss loss",
    # Workstream E batch 3 (2026-09-14): the same tree with the RMSE loss
    # trains through gbdt/host/gbdt_oracle_rmse.mojo (the seeded cursor and
    # the searcher's own leaves, DEVIATION 64) from the same binding. Its
    # sabotage arm is declared and unobserved, as above.
    "gbdt-rmse": "gradient boosting on symmetric trees with the RMSE loss",
    # Same batch: the Depthwise and Lossguide policies with the Logloss loss
    # train through gbdt/host/gbdt_oracle_depthwise.mojo (the non-symmetric
    # driver) and gbdt/host/gbdt_oracle_lossguide.mojo, in the same binding.
    # Their sabotage arms are declared and unobserved, as above.
    "gbdt-depthwise": "gradient boosting on depthwise trees with the Logloss loss",
    "gbdt-lossguide": "gradient boosting on lossguide trees with the Logloss loss",
    # CPU training for more GBDT lanes (lane/cpu-training-gbdt-losses,
    # 2026-09-15), from the same binding. nan_mode Min and Max on an X that
    # carries NaN: the oracle's grid already placed the NaN border and
    # substituted the value, and the binding refused the NaN by name only.
    # The two sklearn-style adapters: the regressor is RMSE at the adapter's
    # defaults and needed no change; the classifier is Logloss plus the
    # adapter's binary probability and class transforms, restated per
    # element in the binding (gbdt/binary_prediction.mojo's kernel). On the
    # M4's CPU column (one core) all 27 train, 36 infer and model and 27
    # batch cells read IDENTICAL x4 against the 166-lane record, and the
    # sabotage build DIVERGENT on every one of them.
    "gbdt-nan-modes": "gradient boosting with the Min and Max NaN modes",
    "gbdt-adapter-clf": "the gradient boosting classifier",
    "gbdt-adapter-reg": "the gradient boosting regressor",
    # Same lane, the rest of it: the ten pointwise losses of
    # gbdt-parametric-losses and the Exact leaves with the Poisson bootstrap
    # of gbdt-exact-mae train through gbdt/host/gbdt_oracle_losses.mojo (the
    # pointwise target kernels, the row bootstraps, the Gradient and Newton
    # walkers and the Exact weighted quantile); gbdt-lossguide-newtoncosine
    # through gbdt/host/gbdt_oracle_depthwise.mojo with the NewtonCosine
    # score, the child-Hessian and split-gain thresholds, the leaf size, the
    # feature sample, the score noise, the Bernoulli bootstrap and Gradient
    # leaves; gbdt-multiclass and gbdt-onevsall through
    # gbdt/host/gbdt_oracle_multiclass.mojo (the multilogit and one-vs-all
    # planes at stat_count 1 + dim, class weights, the blocked Newton step)
    # and the binding's gbdt_predict_multi. On the M4's CPU column (one core)
    # the twelve GBDT lanes read all 108 train, 198 infer and model and 108
    # batch cells IDENTICAL x4 against the 166-lane record, and the sabotage
    # build DIVERGENT on every one of them.
    "gbdt-parametric-losses": "gradient boosting with the Quantile, MAE, LogLinQuantile, MAPE, Poisson, Lq, Expectile, Tweedie, Huber and CrossEntropy losses",
    "gbdt-exact-mae": "gradient boosting with Exact leaves and the Poisson bootstrap",
    "gbdt-lossguide-newtoncosine": "gradient boosting on lossguide trees with the NewtonCosine score and the searcher options",
    "gbdt-multiclass": "multiclass gradient boosting",
    "gbdt-multiclass-defaults": "multiclass gradient boosting with public stochastic defaults",
    "gbdt-class-weights": "binary gradient boosting with class weights off the fixed-point grid",
    "gbdt-multiclass-offgrid": "multiclass gradient boosting with class weights off the fixed-point grid",
    "gbdt-onevsall": "one-vs-all gradient boosting",
    # lane/cpu-training-gbdt-ordered (2026-09-15): OrderedRMSE trains
    # through gbdt/host/gbdt_oracle_ordered.mojo (the pointwise searcher's
    # fold arm, its 8-bit fixed-point and half-byte float histograms, the
    # dynamic cosine scorer and the ordered Newton leaves restated on the
    # host) and ExperimentalTwoLevelFeatureFreq through
    # gbdt/host/gbdt_oracle_feature_freq.mojo (the synchronized two-level
    # tensor search over the symmetric oracle's histograms), exported as
    # gbdt_fit_ordered_rmse and gbdt_fit_two_level_feature_freq from the
    # gbdt host binding; sample_weight refuses by name on both. On the M4's
    # CPU column (one core) both lanes read all 18 train, 36 infer and model
    # and 18 batch cells IDENTICAL x4 against the 166-lane columns before
    # the gate ran, and the sabotage build DIVERGENT on every cell.
    "gbdt-ordered-rmse": "ordered boosting with the RMSE loss (OrderedRMSE)",
    "gbdt-border-types": "gradient boosting with the six non-default feature border types",
    "gbdt-ordered": "ordered boosting (boosting_type='Ordered') with the Logloss and RMSE losses",
    "gbdt-ordered-bayesian-noise": "ordered boosting with the Bayesian bootstrap and score noise",
    # perf/gbdt-host-one-border (2026-09-22): a column with exactly one
    # border (the BinaryFeatures histogram policy) through the Plain and
    # Ordered host restatements in gbdt/host/gbdt_oracle.mojo and
    # gbdt/host/gbdt_oracle_ordered.mojo
    "gbdt-binary-columns": "gradient boosting on columns with exactly one border (binary flags), Plain and Ordered",
    "gbdt-bfa-quantile": "boost from average on the MAE, Quantile and MAPE losses",
    "gbdt-catboost-defaults": "gradient boosting at CatBoost's GPU defaults (auto learning rate, Bayesian bootstrap, score noise)",
    # lane/gbdt-cpu-default-parity (2026-09-20)
    "gbdt-stochastic-arms": "gradient boosting with the bootstraps and the score noise on the RMSE loss and on Depthwise and Lossguide trees",
    # lane pv-verify-gbdt-cat (2026-11-22): the categorical symmetric fits
    # the CPU column trains since pv-gbdt-cpu-cat (gbdt_oracle.mojo::
    # gbdt_host_boost, gbdt_oracle_ctr.mojo, gbdt_oracle_ordered.mojo)
    "gbdt-cat-rmse": "gradient boosting with the RMSE loss on CTR and one-hot categorical columns",
    "gbdt-cat-bootstrap": "gradient boosting with the Bernoulli, Poisson and Bayesian bootstraps on categorical columns",
    "gbdt-cat-noise": "gradient boosting with score noise (random_strength above zero) on categorical columns",
    "gbdt-cat-ordered": "ordered boosting on CTR and one-hot categorical columns",
    # lane verify-gbdt-rank (2026-11-22): the ranking configurations the
    # CPU column trains and no lane fitted (gbdt_oracle_losses.mojo with
    # gbdt_oracle_query/pair/yeti.mojo, gbdt_oracle_pointwise_rank.mojo)
    "gbdt-rank-bootstrap": "gradient boosting ranking losses under the Bernoulli, Poisson and Bayesian bootstraps",
    "gbdt-rank-leaves": "gradient boosting ranking losses with score noise, Gradient leaves and several Newton steps",
    "gbdt-rank-pointwise-arms": "gradient boosting ranking losses on the pointwise searcher with L2 scores and bootstraps",
    "gbdt-rank-pairs": "gradient boosting PairLogit on explicit weighted pairs under bootstrap and the pointwise searcher",
    "gbdt-lambdarank": "LambdaRank on graded queries",
    "gbdt-rank-xendcg": "XE_NDCG on graded queries",
    "gbdt-query-softmax": "weighted QuerySoftMax on grouped documents",
    "gbdt-rank-categorical-eval": "grouped categorical training with separate validation queries",
    "gbdt-rank-grouped-ctr": "target statistics from earlier queries in grouped ranking",
    # lane gbdt-gaps (2026-11-23): sample weights and eval sets the CPU
    # column refused until then (gbdt_oracle_losses.mojo, gbdt_oracle.mojo,
    # gbdt_oracle_depthwise.mojo)
    "gbdt-weighted-symmetric": "gradient boosting with sample weights on RMSE and the pointwise losses",
    "gbdt-weighted-nonsym": "gradient boosting with sample weights on Depthwise and Lossguide trees",
    "gbdt-weighted-rank": "gradient boosting YetiRank and PairLogit with sample weights",
    "gbdt-eval-gaps": "gradient boosting with an eval set on RMSE, Depthwise and Lossguide",
    # lane gbdt-cpu-rest (2026-11-23): the rest of the CPU column's refusals
    "gbdt-weighted-rest": "gradient boosting with sample weights on Exact leaves, the multi-output losses and categorical columns",
    "gbdt-weighted-special": "gradient boosting QueryRMSE and the pointwise searcher's ranking losses, OrderedRMSE and FeatureFreq with sample weights",
    "gbdt-shape-gaps": "gradient boosting on NaN inputs, Lossguide Cosine, pointwise losses on non-symmetric trees and feature_fraction",
    "gbdt-rest-gaps": "gradient boosting eval sets and feature_fraction on the symmetric pointwise and multiclass losses, the pointwise searcher with RMSE, NaN beside categorical columns",
    "gbdt-pointwise-arms": "gradient boosting on the pointwise searcher with Newton and cosine scores, every bootstrap, Gradient leaves, score noise and feature_fraction",
    "gbdt-ordered-weights": "gradient boosting Ordered boosting with sample weights and class weights",
    "gbdt-nonsym-rest": "gradient boosting Depthwise and Lossguide with every score, growth knob, leaf method, bootstrap and boost_from_average",
    # lane gbdt-cpu-rest-4-pwl (2026-11-23)
    "gbdt-pointwise-rest": "gradient boosting on the pointwise searcher with every one-output loss, boost_from_average resolved, border types, IncToDec and categorical columns",
    "gbdt-symmetric-rest": "gradient boosting on symmetric trees with the L2, NewtonL2 and NewtonCosine scores, Gradient leaves, boost_from_average on Logloss and CrossEntropy (Plain and Ordered) and class weights on a pointwise loss",
    "gbdt-cat-rest": "gradient boosting with categorical and one-hot columns on the pointwise losses and the multiclass family",
    # lane gbdt-cpu-rest-4-cat-ns (2026-11-23)
    "gbdt-cat-nonsym": "gradient boosting with Depthwise and Lossguide trees on CTR and one-hot categorical columns",
    # lane gbdt-cpu-rest-4-tail (2026-11-23)
    "gbdt-multi-walk": "gradient boosting with MultiClass, MultiClassOneVsAll and MultiRMSE under Newton leaves past one iteration and Gradient leaves",
    # lane gbdt-cpu-rest-4-simple (2026-11-23)
    "gbdt-simple-leaves": "gradient boosting with the Simple leaf estimator, the SymmetricTree searcher's own leaves",
    "gbdt-pointwise-multiclass": "gradient boosting with the pointwise searcher on MultiClass, MultiClassOneVsAll and MultiRMSE",
    # lane/close-no-cpu-path-gbdt (2026-09-20)
    "gbdt-symmetric-eval": "gradient boosting with an eval set, the overfitting detector and best-model truncation",
    "gbdt-feature-freq": "the two-level FeatureFreq estimator",
    # lane untangle-1 (2026-11-29): the split-constraint lanes (tools/identity_lanes/gbdt_constraints.py)
    "gbdt-monotone": "GradientBoosting monotone_constraints and monotone_penalty, Depthwise and Lossguide",
    "gbdt-interaction": "GradientBoosting interaction_constraints, Depthwise and Lossguide",
    "gbdt-reg-alpha": "GradientBoosting reg_alpha (L1 on the leaf values), Depthwise and Lossguide",
    "gbdt-max-delta-step": "GradientBoosting max_delta_step, Depthwise and Lossguide",
    "gbdt-scale-pos-weight": "GradientBoosting scale_pos_weight, Depthwise and Lossguide",
    # The same lane branch: the pointwise searcher with L2 scores, the
    # Bayesian bootstrap, boost from average on Logloss, row weights and an
    # eval set with the Iter detector and best-model truncation trains
    # through gbdt/host/gbdt_oracle_pointwise.mojo (the ordered oracle's
    # single-task structure search with the plain L2 scorer, the weighted
    # Newton walker, the bootstrap draws and the test arm restated on the
    # host) inside gbdt_fit's use_pointwise_searcher arm, which refuses every
    # other value of those options by name. IDENTICAL x4 on all 9 train, 18
    # infer and model and 9 batch cells on the M4's CPU column (one core)
    # before the gate ran, and the sabotage build DIVERGENT on every cell.
    "gbdt-pointwise-l2-bayesian-eval": "gradient boosting with the pointwise searcher, L2 scores, the Bayesian bootstrap and an eval set",
    # The same lane branch: gradient boosting with categorical and one-hot
    # columns trains through gbdt/host/gbdt_oracle_onehot.mojo (the flags,
    # train's categorical validation, the one-hot grid inside
    # gbdt_oracle.mojo's fit, the cat model records). The lane's categorical
    # column has two categories, so train makes it one-hot and no CTR column
    # is built on any fixture (the model texts carry no ctr record); a
    # categorical column above one_hot_max_size refuses by name. IDENTICAL
    # x4 on all 9 train, 18 infer and model and 9 batch cells on the M4's
    # CPU column (one core) before the gate ran, the sabotage build
    # DIVERGENT on every cell.
    "gbdt-categorical-ctr": "gradient boosting with one-hot categorical columns",
    # lane/gbdt-learning-to-rank stage 2 (2026-09-15): the QueryRMSE ranking
    # loss on query groups trains through gbdt/host/gbdt_oracle_losses.mojo
    # with the querywise target restated in gbdt/host/gbdt_oracle_query.mojo,
    # from the same binding.
    "gbdt-ranking-defaults": "gradient boosting ranking losses with default Bayesian bootstrap and score noise",
    "gbdt-query-rmse": "gradient boosting with the QueryRMSE ranking loss on query groups",
    # Isolated CPU ranking draft: selection declared, compilation and actual
    # CPU runtime/negative-control results pending. PairLogit/YetiRank reuse
    # existing lanes; QueryRMSE pointwise gains its own configuration lane.
    # No reference data is admitted by declaring these routes.
    "gbdt-query-rmse-pointwise": "QueryRMSE with the doc-parallel pointwise tree searcher",
    "gbdt-pair-logit-pointwise": "PairLogit with the doc-parallel pointwise tree searcher",
    "gbdt-yeti-rank-pointwise": "YetiRank with the doc-parallel pointwise tree searcher",
    # lane/gbdt-learning-to-rank stage 3 (2026-09-15): the PairLogit ranking
    # loss on generated and explicit pairs trains through
    # gbdt/host/gbdt_oracle_losses.mojo with the pairwise target restated in
    # gbdt/host/gbdt_oracle_pair.mojo and the pairs of gbdt/data/pairs.mojo,
    # from the same binding.
    "gbdt-pair-logit": "gradient boosting with the PairLogit ranking loss on generated and explicit pairs",
    # lane/gbdt-learning-to-rank stage 4 (2026-09-15): the YetiRank ranking
    # loss trains through gbdt/host/gbdt_oracle_losses.mojo with the sampled
    # permutations restated in gbdt/host/gbdt_oracle_yeti.mojo over the task
    # table of gbdt/data/yeti_rank_tasks.mojo, from the same binding.
    "gbdt-yeti-rank": "gradient boosting with the YetiRank ranking loss on query groups",
    # Workstream E (lane/cpu-training-arima, 2026-09-14): batched ARIMA
    # trains and forecasts through arima/host/arima_oracle.mojo, the device
    # lane restated on the host, exported under the GPU binding's names from
    # the arima family's own host binding. par-arima was not declared until
    # lane/cpu-training-par-classical (2026-09-15, below). At 422a1b9e5 all 27
    # training and 27 infer cells read IDENTICAL x4, and under the sabotage
    # build 26 of 27 of each move (arima-011/wide keeps its hash). That move
    # is carried by committed columns, not by a CI log.
    "arima": "ARIMA",
    "arima-011": "differenced ARIMA",
    "arima-seasonal-c": "seasonal ARIMA",
    # lane/arima-exog (2026-09-15): regression with ARIMA errors, the
    # regressors restated in arima/host/arima_oracle.mojo beside the lane.
    "arima-exog": "ARIMA with exogenous regressors",
    "arima-exog-seasonal": "differenced seasonal ARIMA with exogenous regressors",
    # The umap host lane (lane/cpu-training-umap-b, 2026-09-14): UMAP fits
    # and transforms through umap/host/umap_oracle.mojo, exported under the
    # GPU binding's names from the metrics host binding. The fit's optimizer
    # is the IDENTICAL DEVICE epoch fold (kernel-matrix row
    # umap_device_optimizer_for) restated vertex by vertex, not the serial
    # host loop, which produces different bits. At 5988700d9 (the 136-lane
    # record) all nine train and nine infer cells read IDENTICAL x4, and the
    # sabotage build moves all eighteen; the 166-lane record carries the same
    # umap hashes. That move is carried by committed columns, not by a CI log.
    "umap": "UMAP",
    # lane/cpu-training-misc batch 1 (2026-09-15): the two k-means option
    # lanes the core family's kmeans_fit already serves through
    # cluster/host/kmeans_oracle.mojo (the rooted euclidean metric, fixed
    # with the device in 9fde8f5f7, and the classic sequential k-means++
    # start), the cosine metric's refusal, which the oracle raises in the
    # device's words so the cell is the same refusal sentence on every
    # column, and cross_val_score over the gbdt family's RMSE fit, the core
    # family's fold-row gather (gather_rows_bytes) and the metrics family's
    # r2. On the M4, one core: all 36 cells IDENTICAL x4 (kmeans-sqrt
    # against TRAINING_FIX_COLUMNS), and the sabotage set DIVERGENT on
    # kmeans-sqrt, kmeans-classic-pp and cross-val on every fixture.
    "kmeans-sqrt": "k-means under the rooted euclidean metric",
    "kmeans-classic-pp": "k-means from the classic k-means++ start",
    "cross-val": "cross-validation of gradient boosting",
    # lane/cpu-training-misc batch 2 (2026-09-15): the resampling functions
    # through the resample family's own host binding
    # (resample/host/resample_host.mojo: the bootstrap replicate folds and
    # the sorted order statistics, the permutation ranks and masked folds,
    # the Monte Carlo chunk trees, restated from resample/estimator.mojo's
    # kernels, and the host finish that file already runs). On the M4, one
    # core: all 27 train cells IDENTICAL x4 against the 166-lane record
    # before the gate ran.
    "bootstrap": "the bootstrap",
    "permutation-test": "the permutation test",
    "monte-carlo": "Monte Carlo integration",
    # lane/prep (merged by lane/merged): the resample options through the
    # same host binding: BCa intervals, paired=False, permutation_type=
    # 'samples', and sklearn.utils.resample / resample_indices.
    "resample-bca": "the BCa bootstrap interval",
    "resample-unpaired": "the unpaired two-sample bootstrap",
    "resample-perm-samples": "the permutation test over samples (paired and sign-flip)",
    "resample-utils": "resample and resample_indices (sklearn.utils.resample)",
    # lane/cpu-training-misc batch 3 (2026-09-15): the neural primitives
    # through the training family's host binding. optim-sgd and
    # cross-entropy-arms reach optimizer_step and ce_loss (the mlp lane's
    # entries); optim-adam-clip adds clip_grad_norm over
    # training/checks/optimizer_oracle.mojo and accumulate over
    # training/host/samba_ops_oracle.mojo; training-primitives adds the
    # embedding, RMSNorm and linear operations over the same file (the
    # embedding and GEMM oracles and the RMSNorm kernels' statements with
    # the caller's eps). On the M4, one core: all 36 train, 9 infer and 18
    # batch cells IDENTICAL x4 before the gate ran.
    "native-schedule-series": "native learning-rate arrays and lists",
    "optim-owner-lifecycle": "bare optimizer moment replacement, checkpoint resume and zeroing",
    "optim-io-capability": "native optimizer IO query and unavailable-transfer refusal",
    "optim-sgd": "SGD with momentum, Nesterov and dampening",
    "training-chunked-lm-head": "the chunked language-model head loss and its gradients",
    "training-mlp-sessions": "the multi-session MLP inference",
    "public-residual-dropout": "residual_dropout and residual_dropout_backward",
    "public-numeric-metadata": "vendor_used, catboost_auto_learning_rate and johnson_lindenstrauss_min_dim",
    "public-set-params": "native constructor, parameter reset and refit across estimator families",
    "optim-adam-clip": "Adam and AdamW with the gradient clip and accumulation",
    # lane/neural (2026-09-27): maximize= on SGD, Adam and AdamW
    # (DEVIATION 6200, training/maximize.mojo) through the same host binding;
    # CPU == NVIDIA on all nine fixtures (algos_lane_check, 2026-09-28).
    "optim-maximize": "SGD, Adam and AdamW with maximize=True",
    "cross-entropy-arms": "the cross-entropy loss arms",
    "training-primitives": "the embedding, RMSNorm and linear training primitives",
    "ordered-gradient-sum": "the ordered shard gradient reduction",
    # CPU training for the workstream D estimators
    # (lane/cpu-training-d-estimators, 2026-09-15). The Cholesky door through
    # the gp host binding's cholesky_factor and cholesky_solve (the factor is
    # now chol_host_potrf over chol_host_factor_lower, same bits); KernelRidge,
    # Nystroem and RBFSampler through kernel_methods/host/km_host_oracle.mojo;
    # GaussianMixture through mixture/host/gmm_host_oracle.mojo; HDBSCAN
    # through hdbscan/host/hdbscan_host_oracle.mojo (the Boruvka round count
    # included). On the M4's CPU column (one core, shared machine) every
    # train, infer and batch cell of the eight lanes read IDENTICAL x4
    # against the 166-lane record's three GPU columns before the gate ran,
    # and each family's sabotage build read DIVERGENT on every train cell.
    "cholesky": "the Cholesky factorization and solve",
    "rbf-sampler": "random Fourier features",
    "kernel-ridge": "kernel ridge",
    "nystroem": "the Nystroem kernel approximation",
    "gmm": "the Gaussian mixture",
    "gmm-random-init": "the Gaussian mixture with a random start",
    "hdbscan": "HDBSCAN",
    "hdbscan-leaf": "HDBSCAN with leaf selection",
    # The forest variant lanes (lane/cpu-training-forest-variants,
    # 2026-09-15). rf-clf-entropy-log2-noboot was already served by
    # ensemble/host/rf_oracle.mojo (entropy, log2 features, no bootstrap, the
    # level-order leaf cap); the oracle gained the POISSON, GAMMA and
    # INVERSE_GAUSSIAN gains and the class-weighted bootstrap, the rf binding
    # rf_classifier_fit_weighted, and both forest bindings the resident
    # parallel_groves entries over ensemble/forest_host_groves.mojo; ExtraTrees'
    # best-first growth fits through train_tree_exact_bestfirst. On the M4's
    # CPU column (one core), all 54 train, 108 infer and model and 54 batch
    # cells IDENTICAL x4 against the 166-lane record before the gate ran, and
    # the sabotage build DIVERGENT on every one.
    "rf-clf-entropy-log2-noboot": "the random forest classifier with entropy splits, log2 features and no bootstrap",
    "rf-clf-balanced-parallel": "the class-weighted random forest classifier with the parallel groves engine",
    "rf-reg-poisson": "the random forest regressor with the Poisson criterion",
    "rf-reg-gamma-ig": "the random forest regressor with the gamma and inverse Gaussian criteria",
    "et-clf-entropy-bestfirst": "the best-first Extra Trees classifier with entropy splits",
    "et-reg-bootstrap-parallel": "the bootstrapped Extra Trees regressor with the parallel groves engine",
    # The Mamba block lanes (lane/cpu-training-mamba, 2026-09-15): the three
    # blocks' forward, carried-state prefill and decode step over their host
    # oracles, and the zero-state prefill backward, the device VJP compiled
    # for the host column (core/host_column.mojo; until 2026-12-03 a copy
    # generated by the deleted tools/mamba_host_gen.py) (the
    # Mamba-1 host backward oracle differs from the device in low bits, so
    # it is not the one used). On the M4, one core, shared machine: all 36
    # train (forward, prefill, step and backward parts), 36 infer and 36
    # batch cells IDENTICAL x4 against the 166-lane record before the gate
    # ran, and the MOJOLEARN_HOST_SABOTAGE build DIVERGENT.
    "mamba2": "the Mamba-2 block",
    "mamba2-dtlimit": "the Mamba-2 block with an active dt clamp",
    "mamba1": "the Mamba-1 block",
    "mamba3": "the Mamba-3 block",
    # The Transformer block lanes (lane/cpu-training-transformer,
    # 2026-09-15). TransformerBlock's forward (the stateless prefill, the
    # carried-state prefill and the decode step) and its zero-state prefill
    # backward run through the lane's own host oracles,
    # transformer/checks/transformer_oracle.mojo and
    # transformer_backward_oracle.mojo, composed by
    # transformer/host/transformer_block_host.mojo, which also converts the KV
    # cache between the device's packed (or ring) layout and the oracle's.
    # The sliding window is the same oracles' window argument.
    "transformer": "the Transformer block",
    "transformer-window": "the sliding-window Transformer block",
    # (The Samba stack lanes `samba` and `samba-untied-dropout-accum` were removed with
    # SambaStack, 2026-12-01; their history follows.)
    # The Samba stack lanes (lane/cpu-training-samba, 2026-09-15). SambaStack
    # is Python over the training, mamba and transformer bindings; the one
    # operation it reached with no host entry was the neural RNG (the
    # initializers and dropout), now the training host binding's neural_rng
    # over core/philox_neural.mojo compiled for the host column (a generated
    # copy until 2026-12-03). On
    # the M4, one core, shared machine: all 18 train, 36 infer and model and
    # 18 batch cells IDENTICAL x4 against the 166-lane record before the gate
    # ran, the MOJOLEARN_HOST_SABOTAGE set DIVERGENT on every one, and a
    # throwaway dropout-mask arm DIVERGENT on samba-untied-dropout-accum only.
    # The byte LM host lanes (lane/cpu-training-host-only-lanes, 2026-09-15).
    # Host code on every box, so the 166-lane record's three columns are the
    # host CPUs of the Apple M4, the H100 box and the MI325X box, IDENTICAL x3
    # on every cell; the CPU column is a fourth CPU. This list is the set the
    # full CPU column runs, not only fits: two of these are inference, and
    # LanguageModelTrainer(device="cpu") is the published CPU trainer the
    # inference boundary keeps.
    "byte-lm-host-infer": "the byte LM forward pass on its reference path (inference)",
    "byte-lm-host-infer-threaded": "the byte LM forward pass on its threaded path (inference)",
    # lane fault-verify (2026-12-02): LanguageModelInference.loss, which no lane called
    "byte-lm-host-infer-loss": "the byte LM mean next-token loss on its reference path (inference)",
    "byte-lm-host-train": "the published byte LM host training step",
    # lane/laneless-public-classes (2026-09-19): LanguageModelConfig, the
    # public name of ByteLanguageModelConfig, at two shapes no other lane
    # runs. The forward is LanguageModelInference's, this family's host
    # binding, so the family's route is the lane's route; the profile string
    # it hashes comes back from the same binding through
    # _byte_lm_trainer_host.py's byte_lm_config_profile. Host-only, exactly
    # as byte-lm-host-infer is: tools/lane_applicability.py calls it
    # `cpu-host-route-only`, so a GPU column measures that box's CPU and the
    # DEVICE axis is degenerate there. No record carries it yet, and it is
    # held out of public_reference_lanes() until one does.
    "language-model-config": "the byte LM shape object at two non-default shapes",
    # CPU training for the par-* lanes whose driver shards in Python
    # (lane/cpu-training-par-classical, 2026-09-15). fit_scaler and
    # transform_scaler (four column shards), fit_arima and
    # fit_exponential_smoothing (two series per shard) run each shard as a
    # host fit in its own worker process and merge in shard order through
    # the drivers' unchanged code (the native shard drivers' CPU route (bindings/parallel_shard_native_door.mojo)); the
    # cooperative drivers refuse by name. On the M4's CPU column (one core)
    # every train, infer and batch cell of the three lanes read IDENTICAL x4
    # against the 166-lane record before the gate ran, and the sabotage set
    # DIVERGENT on every train cell.
    # lane/lm-attention-fallback (2026-09-19): the four
    # `parallel_forecasting` drivers, the PREDICTION half of the same series
    # partition. They send one worker operation, `forecast_predict`, whose
    # split is `parallel_forecasting._ranges` in Python and whose merge is
    # the driver's own ordered memcopy; nothing is split inside a binding
    # (the worker runs the bare `state.predict`, and arima/ and holtwinters/
    # name no device count and no multi_gpu module), so
    # `the native shard drivers' CPU route (bindings/parallel_shard_native_door.mojo)` admits it at any device count and the
    # shard's own predict and forecast are this family's and the tsa
    # family's host bindings. Before that all four entries refused by name
    # on every CPU install and had no lane at all.
    #
    # MEASURED 2026-09-19 on the M4's CPU column, one core, at --repeats 2,
    # against arima and tsa host bindings built from this source in the same
    # session: both lanes STABLE on all four columns (train, infer, model,
    # batch); every one of those eight cells MOVED under
    # MOJOLEARN_HOST_SABOTAGE=1 rebuilds of those two families, so the lanes
    # reach the host arithmetic and are not hashing Python; the batch part
    # read BATCH_MOVED on both under MOJOLEARN_IDENTITY_BATCH_SABOTAGE=1; and
    # five deliberate breaks of the DRIVER (a shard handed the series one to
    # its left, the merge pairing reversed, and a shard dropped) made both
    # cells REFUSE -- three of them through the in-cell oracle by byte count
    # ("predict_arima(0, n_obs) and plain ARIMA.predict(0, n_obs) differ:
    # 1836 bytes of 8192"), two through the drivers' own shape guard.
    # Wave 2 (lane/cpu-training-par-wave2, 2026-09-15): the neighbor
    # drivers. ParallelQueries cuts query rows in Python (four shards of 16
    # rows); ReferenceShardedNeighbors cuts the reference into four shards
    # of 1024 rows, merges the shard candidates by composite key in Python
    # and sends one vote request, served on CPU by the core host binding's
    # knn_classify_neighbors and knn_regress_neighbors.
    # Wave 2, the forest driver: fit_forest cuts 16 trees into four global
    # tree ID ranges in Python; each range is the rf or trees host
    # binding's shard fit (rf_classifier_fit_shard; the et shard fits were
    # deleted 2026-11-12, no caller),
    # the GPU bindings' tree_start offset restated on the host, and the
    # trees concatenate in ID order.
    # Wave 2, par-mlp: ParallelNeuralTrainer sends one mlp_gradient request
    # per logical shard (three of 64 rows) and one mlp_update that folds
    # them in shard order in Python and steps the optimizer, on the
    # training host binding. The update pool is cooperative and is admitted
    # on CPU only at one device, where the GPU binding's range split is the
    # plain path; two devices refuse by name.
    # Wave 3 (lane/cpu-verifier-par-samba, 2026-09-16): the same driver over
    # the Samba stack. ParallelNeuralTrainer sends one samba_gradient request
    # per logical shard (two windows of (2, 17)) from the non-cooperative
    # pool, and one samba_update that folds them in shard order with
    # ordered_sum_gradients and steps the optimizer, on the training host
    # binding with the mamba and transformer families' blocks. The clip lane
    # adds the global norm (max_norm=0.5), the arithmetic the covered
    # samba-untied-dropout-accum lane checks. One device only, as par-mlp.
    # The Embedding layer and IVFIndex (lane/cpu-training-embedding-ivf,
    # 2026-09-15). Embedding's gather and fold, both execution plans, the
    # padding row and the microbatch carry, through
    # embedding/host/embedding_host.mojo (the device launch restated, not
    # the contract's oracle) in the embedding family's own host binding.
    # Their GPU cells are not in the 166-lane record; they are diffed against
    # TRAINING_EXTRA_RECORDS below.
    "embedding": "the Embedding layer",
    "embedding-sort": "the Embedding layer on its sorted execution plan",
    # IVFIndex's build and search through ivf/host/ivf_host.mojo (the k-means
    # quantizer through cluster/host/kmeans_oracle.mojo) in the ivf family's
    # own host binding, under both L2 metrics.
    "ivf": "the IVF-Flat index",
    "ivf-euclidean": "the IVF-Flat index under euclidean distance",
    # lane/laneless-public-classes (2026-09-19): DistributedIVFIndex, the
    # disjoint-shard driver over a built index. Its workers call the ivf
    # binding's `ivf_flat_partial_search` and `ivf_finalize_distances`,
    # which the host bindings now register from bindings/ivf_host_search_door.mojo
    # over `host_ivf_search`'s partial_storage arms, and which
    # `the native shard drivers' CPU route (bindings/parallel_shard_native_door.mojo)` admits, so the driver's Python
    # partition, its local-id maps and its global merge run unchanged on a
    # CPU. Being covered means it HAS a CPU route, not that a CPU column
    # runs it: it is a multi-device driver, so tools/lane_applicability.py
    # refuses it on a zero-device column and identity_break's
    # RECORD_EXCLUDED_PREFIXES keeps every par-* lane out of a release
    # record. Its cells come from the CPU identity gate and from the
    # two-device par legs, as the other par-* lanes' do.
    # lane/inference-embedding-ivf-cholesky stage 2 (2026-09-15): the rows
    # added to a built index by IVFIndex.extend. No GPU record carries the
    # lane yet, so every cell is OWED against the record.
    "ivf-extend": "extending a built IVF-Flat index",
    "ivf-short-fill": "IVF-Flat queries with fewer candidates than neighbours asked for",
    # lane verify-gaps (2026-11-23): the one-device shard drivers, held to the plain fits
    "forest-shard": "the random forest classifier fitted in tree ranges and joined on one device",
    "neighbors-reference-shard": "the k-NN classifier's queries over a reference split in blocks on one device",
    "ivf-distributed": "the IVF-Flat index split into stored shards and searched on one device",
    "x-ols-square": "linear regression on as many rows as features (the eigen least squares)",
    "kernel-ridge-wide": "kernel ridge with the poly and sigmoid kernels past 64 features",
    "x-ridge-rank-deficient": "ridge on a duplicated feature (the float-float and eigen fallbacks)",
    "x-lasso-short": "lasso on fewer than four rows per feature (the per-coordinate step)",
    # The GPU byte LM trainer's lanes (same branch): SmallByteLanguageModelTrainer,
    # stateless and on its resident session, whose single-device entries a
    # CPU-only install serves from the byte LM host binding's step, loss and
    # logits (ADAPTED_MODULES below). Both lanes are in the 166-lane record.
    "byte-lm": "the byte LM trainer",
    "byte-lm-resident": "the byte LM trainer on its resident session",
    # lane/cpu-verifier-gaps-7 (2026-09-15): seven one-device lanes whose CPU
    # host functions had merged with their own lanes, and which the gate now
    # runs. GaussianMixture.sample through the mixture host binding's
    # gmm_sample (mixture/checks/sample.mojo) on the gmm lanes' host fits;
    # GaussianProcessRegressor.sample_y through the gp host binding's
    # gpr_sample_y (gaussian_process/checks/sample_y.mojo), the normalized
    # arm over the preprocessing binding's folds. No committed GPU record
    # carries them, so their cells are OWED against the record.
    "gmm-sample": "samples from the Gaussian mixture",
    "gmm-random-init-sample": "samples from the Gaussian mixture with a random start",
    "gp-sample-y": "posterior draws from the Gaussian process",
    "gp-sample-y-normalize": "posterior draws from the Gaussian process with normalized targets",
    # The tokenizer lane: host integers and tables through the tokenizer
    # binding, the synthetic vocabulary at identity_break's
    # LANE_REVISIONS["tokenizer"], so the record's older cells read as
    # absent and every part is OWED. The gate's sabotage set builds this
    # binding with its own define (GATE_SABOTAGE_OWN_DEFINES).
    "tokenizer": "the byte-level BPE tokenizer (inference, host integers)",
    # THE THREE THE TOKENIZER FAMILY ALREADY SERVED AND NEVER DECLARED
    # (2026-09-19, lane/laneless-public-classes). lane/bpe-builder-native
    # (2026-09-18) put `bpe_train`, `bpe_trained_sizes` and
    # `bpe_trained_copy` in the tokenizer binding and named them in this
    # family's `exports` and `host_modules`, and lane/tokenized-corpus added
    # the three lanes that reach them, but the hand-written `training_lanes`
    # tuple stayed at `("tokenizer",)`. Because tools/lane_applicability.py
    # derives `has_cpu_route` from `covered_lanes()`, all three read
    # DEGENERATE and tools/verify_lanes.py REFUSED them on the CPU column
    # while the binding was built, loaded and producing hashes: a lane that
    # cannot be run is indistinguishable in a total from one that passes.
    # Measured on the M4 against the prebuilt host set at the fix:
    # bpe-trainer, bpe-vocabulary and tokenized-corpus each STABLE.
    # No GPU column can carry them -- vocabulary training has no GPU path in
    # any library -- which is why they are also PUBLIC_HOST_ONLY_LANES; being
    # covered is about having a CPU route, not about owing a GPU one.
    "bpe-trainer": "byte-level BPE vocabulary training",
    "bpe-vocabulary": "a trained BPE vocabulary written, loaded back and used",
    "tokenized-corpus": "a corpus tokenized once, cached and read back as batches",
    "cross-vendor-fold": "the ordered float32 fold of replicated training",
    # THE `mojolearn.models` NAMESPACE, which had no lane of any kind
    # (lane/models-namespace-lanes, 2026-09-19). tools/verify_surface_index.py
    # reported fourteen public entries with no lane and every one of them was
    # the Hugging Face loading path; what stood in for a lane was
    # bindings/mojolearn/tests/test_models_loader.py, which says the loader
    # agrees with itself on one box and nothing about two boxes agreeing on a
    # byte. Three lanes, cut where the code paths cut, each declared by the
    # family whose binding computes its CPU cell:
    #   hf-checkpoint  linalg   (widen_bf16 -> from_bf16; see the lane)
    #   hf-tokenizer   tokenizer (the GPT-2 door, BpeTokenizer.from_token_bytes)
    #   hf-causal-lm   neural   (_CpuPrimitives and the *Inference blocks)
    # No GPU record carries them yet, so their cells are OWED against the
    # record until the next one is taken.
    "hf-checkpoint": "the Hugging Face checkpoint reader and the option matrix",
    "hf-tokenizer": "the Hugging Face byte-level BPE tokenizer (three pre-tokenization patterns)",
    "hf-causal-lm": "a Hugging Face causal language model loaded and run",
    "hf-causal-lm-stream": "a causal language model's generation stream",
    # lane verify-gaps-20261022: generate_text / stream_text with a tokenizer
    # loaded three ways, and the reader surface no lane called (HFConfig,
    # ModelPlan, TensorInfo, the shard map and _read_weights)
    "hf-causal-lm-text": "a causal language model's text generation and text stream",
    "hf-model-surface": "the Hugging Face config, plan and checkpoint header surface",
    # The CTR table lanes: the CPU column LOADS the Metal-saved model of each
    # fixture from GBDT_CTR_MODELS_DIR and predicts through the forest host
    # binding's CTR and tensor CTR step (HostGBDT). (Lane gbdt-cpu-rest-4,
    # 2026-11-23: CPU training of CTR tables no longer refuses; NO_CPU_PATH
    # is gone, and these lanes' own fits run on the CPU column too.)
    "gbdt-categorical-ctr-tables": "predictions of Metal-saved gradient boosting models with CTR tables (inference)",
    "gbdt-tensor-ctr-tables": "predictions of Metal-saved gradient boosting models with tensor CTRs (inference)",
    # lane/identical-lowbit-inference (2026-09-17): the two low-bit GEMM
    # profiles, and every neural block with bf16- or int8-stored projection
    # weights materialized exactly and run through the fp32 path.
    "gemm-bf16": "the bf16-storage GEMM profile",
    "gemm-int8": "the int8 GEMM profile with power-of-two scales",
    # lane/lowbit-int15 (2026-09-29): the fifteen-bit GEMM profile,
    # mojolearn.identical.gemm.int15i64.v1 (contract section 6).
    "gemm-int15": "the fifteen-bit GEMM profile with power-of-two scales",
    "transformer-bf16w": "the Transformer block with bf16-stored weights",
    "transformer-int8w": "the Transformer block with int8-stored weights",
    "mamba1-bf16w": "the Mamba-1 block with bf16-stored weights",
    "mamba1-int8w": "the Mamba-1 block with int8-stored weights",
    "mamba2-bf16w": "the Mamba-2 block with bf16-stored weights",
    "mamba2-int8w": "the Mamba-2 block with int8-stored weights",
    "mamba3-bf16w": "the Mamba-3 block with bf16-stored weights",
    "mamba3-int8w": "the Mamba-3 block with int8-stored weights",
    # lane/laneless-public-classes (2026-09-19): three public surfaces that
    # tools/verify_surface_index.py reported with NO identity lane at all.
    # Each is a CPU route already in the tree, so the missing thing was the
    # lane and not the implementation.
    #
    # `saved-model-host-infer` is HostForest, HostGBDT, host_predict and
    # host_predict_proba. tools/forest_host_gate.py already holds
    # host_model's two entries to 24 committed GPU recordings and it passes;
    # what it does not reach is the two one-call entries and the
    # parallel_groves HOST engine, which that gate still refuses by name
    # ("the host engine is sequential") although ensemble/forest_host_groves.mojo
    # landed on lane/forest-groves-cpu-and-speed. It moves under the forest
    # family's OWN define, not the generic one.
    #
    # `lowbit-conversions` is the four conversion seams of contract L-1..L-6.
    # They had NO sabotage arm before this lane: MOJOLEARN_HOST_SABOTAGE
    # reaches gemm_oracle's leaf and stops. GATE_SABOTAGE_OWN_DEFINES now
    # names MOJOLEARN_LOWBIT_CONVERT_SABOTAGE for linalg.
    #
    # `grad-accumulation` is clause 9.2's balanced tree and its alignment
    # predicate, which only the opt-in --batch-grad part had ever reached.
    "saved-model-host-infer": "saved forest and gradient boosting models predicted on the CPU (inference)",
    # lane verify-gaps-20261022: the Extra Trees and default-engine random
    # forest regressor host predictions (forest_host_et_predict,
    # forest_host_rf_predict_reg) no lane reached; and the classical input
    # door's half-precision sequence conversion
    "saved-model-host-infer-trees": "saved Extra Trees and random forest regressors predicted on the CPU (inference)",
    "classical-float64-admission": "fit StandardScaler with float64 and pre-rounded float32 inputs",
    "classical-float16-sequences": "linear models, scalers and PCA fitted on a list of float16 rows",
    "lowbit-conversions": "the bf16 and int8 weight-storage conversions",
    # lane fault-verify (2026-12-02): lowbit.unpack, which no lane called
    "fn-lowbit-unpack": "lowbit.unpack of a packed weight dict (bf16, int8)",
    "grad-accumulation": "gradient accumulation across microbatches",
    # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table (RECORD OWED)
    "agglomerative-fit-predict": "AgglomerativeClustering: fit_predict",
    "check-function": "Ridge: function",
    "cholesky-profile-jitter": "the Cholesky factorization and solve: profile jitter",
    "dbscan-fit-predict": "DBSCAN: fit_predict",
    "elasticnet-score": "elasticnet: score",
    "et-clf-methods": "the Extra Trees classifier: public methods",
    "fn-catboost-auto-learning-rate": "catboost_auto_learning_rate",
    "fn-host-predict": "RandomForestClassifier: predict",
    "fn-kpss-test": "kpss_test on host and device-resident inputs",
    "fn-linalg-dequantize-int15": "linalg.dequantize_int15 on host and device-resident inputs",
    "fn-linalg-dequantize-int8": "linalg.dequantize_int8 on host and device-resident inputs",
    "fn-linalg-eigh": "linalg.eigh on host and device-resident inputs",
    "fn-linalg-from-bf16": "linalg.from_bf16 on host and device-resident inputs",
    "fn-linalg-matmul": "linalg.matmul on host and device-resident inputs",
    "fn-linalg-matmul-bf16": "linalg.matmul_bf16 on host and device-resident inputs",
    "fn-linalg-matmul-int15": "linalg.matmul_int15 on host and device-resident inputs",
    "fn-linalg-matmul-int8": "linalg.matmul_int8 on host and device-resident inputs",
    "fn-linalg-qr": "linalg.qr on host and device-resident inputs",
    "fn-linalg-quantize-int15": "linalg.quantize_int15 on host and device-resident inputs",
    "fn-linalg-quantize-int8": "linalg.quantize_int8 on host and device-resident inputs",
    "fn-linalg-svd": "linalg.svd on host and device-resident inputs",
    "fn-linalg-svdvals": "linalg.svdvals on host and device-resident inputs",
    "fn-linalg-to-bf16": "linalg.to_bf16 on host and device-resident inputs",
    "fn-metrics-accuracy-score": "metrics.accuracy_score on host and device-resident inputs",
    "fn-metrics-adjusted-rand-score": "metrics.adjusted_rand_score on host and device-resident inputs",
    "fn-metrics-completeness-score": "metrics.completeness_score on host and device-resident inputs",
    "fn-metrics-confusion-matrix": "metrics.confusion_matrix on host and device-resident inputs",
    "fn-metrics-entropy": "metrics.entropy on host and device-resident inputs",
    "fn-metrics-f1-score": "metrics.f1_score on host and device-resident inputs",
    "fn-metrics-fowlkes-mallows-score": "metrics.fowlkes_mallows_score on host and device-resident inputs",
    "fn-metrics-homogeneity-completeness-v-measure": "metrics.homogeneity_completeness_v_measure on host and device-resident inputs",
    "fn-metrics-homogeneity-score": "metrics.homogeneity_score on host and device-resident inputs",
    "fn-metrics-kl-divergence": "metrics.kl_divergence on host and device-resident inputs",
    "fn-metrics-log-loss": "metrics.log_loss on host and device-resident inputs",
    "fn-metrics-mean-absolute-error": "metrics.mean_absolute_error on host and device-resident inputs",
    "fn-metrics-mean-squared-error": "metrics.mean_squared_error on host and device-resident inputs",
    "fn-metrics-mutual-info-score": "metrics.mutual_info_score on host and device-resident inputs",
    "fn-metrics-precision-recall-curve": "metrics.precision_recall_curve on host and device-resident inputs",
    "fn-metrics-precision-score": "metrics.precision_score on host and device-resident inputs",
    "fn-metrics-r2-score": "metrics.r2_score on host and device-resident inputs",
    "fn-metrics-rand-score": "metrics.rand_score on host and device-resident inputs",
    "fn-metrics-recall-score": "metrics.recall_score on host and device-resident inputs",
    "fn-metrics-roc-auc-score": "metrics.roc_auc_score on host and device-resident inputs",
    "fn-metrics-root-mean-squared-error": "metrics.root_mean_squared_error on host and device-resident inputs",
    "fn-metrics-silhouette-samples": "metrics.silhouette_samples on host and device-resident inputs",
    "fn-metrics-silhouette-score": "metrics.silhouette_score on host and device-resident inputs",
    "fn-metrics-trustworthiness": "metrics.trustworthiness on host and device-resident inputs",
    "fn-metrics-v-measure-score": "metrics.v_measure_score on host and device-resident inputs",
    "fn-msel-scorers": "model_selection.get_scorer/make_scorer on host and device-resident inputs",
    "fn-resample-bootstrap": "resample.bootstrap on host and device-resident inputs",
    "fn-resample-indices": "resample.resample_indices on host and device-resident inputs",
    "fn-resample-monte-carlo": "resample.monte_carlo_integrate on host and device-resident inputs",
    "fn-resample-permutation-test": "resample.permutation_test on host and device-resident inputs",
    "fn-resample-resample": "resample.resample on host and device-resident inputs",
    "fn-select-d": "select_d on host and device-resident inputs",
    "fn-spectral-embedding": "manifold.spectral_embedding on host and device-resident inputs",
    "fn-training-accumulate-grads": "training.accumulate_grads on host and device-resident inputs",
    "fn-training-chunked-lm-head-loss": "training.chunked_lm_head_loss on host and device-resident inputs",
    "fn-training-clip-grad-norm": "training.clip_grad_norm_ on host and device-resident inputs",
    "fn-training-cross-entropy": "training.cross_entropy on host and device-resident inputs",
    "fn-training-embedding-backward": "training.embedding_backward on host and device-resident inputs",
    "fn-training-embedding-forward": "training.embedding_forward on host and device-resident inputs",
    "fn-training-linear-backward": "training.linear_backward on host and device-resident inputs",
    "fn-training-linear-forward": "training.linear_forward on host and device-resident inputs",
    "fn-training-mlp-inference-sessions": "training.mlp_inference_sessions on host and device-resident inputs",
    "fn-training-residual-dropout": "training.residual_dropout on host and device-resident inputs",
    "fn-training-residual-dropout-backward": "training.residual_dropout_backward on host and device-resident inputs",
    "fn-training-rms-norm-backward": "training.rms_norm_backward on host and device-resident inputs",
    "fn-training-rms-norm-forward": "training.rms_norm_forward on host and device-resident inputs",
    "gmm-fit-predict": "GaussianMixture: fit_predict",
    "gmm-methods": "the Gaussian mixture: public methods",
    "gp-score": "the Gaussian process with an RBF kernel: score",
    "gp-fingerprint": "the Gaussian process with the Tanimoto and MinMax fingerprint kernels",  # lane untangle-1
    "gpc-methods": "the binary Gaussian process classifier: public methods",
    "hdbscan-fit-predict": "HDBSCAN: fit_predict",
    "holtwinters-methods": "Holt-Winters: public methods",
    "iforest-decision-function": "the isolation forest: decision_function",
    "iforest-fit-predict": "IsolationForest: fit_predict",
    "kde-score": "kernel density: score",
    "kernel-ridge-laplacian-fit-transform": "Nystroem: fit_transform",
    "kernel-ridge-score": "kernel ridge: score",
    "knn-clf-score": "the k-NN classifier: score",
    "lasso-score": "lasso: score",
    "linear-svc-score": "linear SVC on the hinge loss: score",
    "linear-svr-score": "linear SVR on the epsilon-insensitive loss: score",
    "m-et-reg-methods": "ExtraTreesRegressor: public methods",
    "m-gbdt-readbacks": "GradientBoosting, OrderedRMSE, ExperimentalTwoLevelFeatureFreq: read-backs",
    "m-kmeans-fit-predict": "KMeans: fit_predict",
    "m-kmeans-score": "KMeans: score",
    "m-knn-reg-score": "KNeighborsRegressor: score",
    "m-linear-ridge-score": "LinearRegression, Ridge: score",
    "m-rf-methods": "RandomForestClassifier, RandomForestRegressor: public methods",
    "m-svr-gamma-scale-score": "SVR: score",
    "nn-ep-embedding": "Embedding: embedding",
    "nn-ep-mamba-blocks": "Mamba1Block, Mamba1State, Mamba2Block: blocks",
    "nn-ep-transformer-block": "TransformerBlock, TransformerState: block",
    "nn-pg-array": "Array: array",
    "nn-pg-bpe-decode": "BpeTokenizer: decode",
    "nn-pg-causal-lm": "CausalLM, GenerationStream, Array: lm",
    # fixed15-parts-verify (2026-11-25): the fixed15_v1 default and the per-part numeric profile
    "numeric-profile-parts": "CausalLM, TransformerBlock: numeric profile parts",
    "nn-tr-byte-lm": "LanguageModelConfig, LanguageModelTrainer, LanguageModelInference: lm",
    "nn-tr-generator": "Generator: generator",
    "nn-tr-optim-state": "SGD, Adam, AdamW: state",
    "psd-arima": "ARIMA: arima",
    "psd-cross-val": "GradientBoostingRegressor: val",
    "psd-forecast-arima": "ARIMA: arima",
    "psd-forecast-holtwinters": "ExponentialSmoothing: holtwinters",
    "psd-gpc": "ConstantKernel, RBF, GaussianProcessClassifier: gpc",
    "psd-holtwinters": "ExponentialSmoothing: holtwinters",
    "psd-queries-kde": "KernelDensity: kde",
    "psd-queries-knn": "KNeighborsClassifier: knn",
    "psd-reference-proba": "KNeighborsClassifier: proba",
    "psd-scaler": "StandardScaler: scaler",
    "psd-scaler-minmax": "MinMaxScaler: minmax",
    "qn-absolute-score": "quasi-Newton regression on the absolute loss: score",
    "rbf-sampler-fit-transform": "RBFSampler: fit_transform",
    "spectral-embedding-fit-transform": "SpectralEmbedding: fit_transform",
    "spectral-diffmap": "DiffusionMap: fit and fit_transform",
    "spectral-dpt": "DiffusionMap.pseudotime and manifold.diffusion_pseudotime",
    "spectral-fit-predict": "SpectralClustering: fit_predict",
    "tsvd-inverse-fit-transform": "TruncatedSVD: fit_transform",
    "umap-fit-transform": "UMAP: fit_transform",
    "umap-neighbors-graph": "neighbors_graph and UMAP.graph_, exact",
    "umap-neighbors-graph-ivf": "neighbors_graph and UMAP.graph_, IVF",
    "umap-supplied-graph": "UMAP from a supplied k-NN distance or connectivities graph",
    # lane nlme-1 (2026-11-29): RECORD OWED, the release's one verification records it
    "nlme": "population nonlinear mixed-effects models (FOCEI, FOCE, FO)",
    # lane pk-ode-1 (2026-11-29): the pharmacometrics numerics (RECORD OWED: the next release record)
    # (lane pkpd-unify-1: the lane ids keep the native family's name; the functions are pharmacometrics.*)
    "fn-pkpd-expm": "pharmacometrics.expm: Pade degrees 3 to 13 with scaling, a stack, the 17 x 17 limit",
    "fn-pkpd-expm-multiply": "pharmacometrics.expm_multiply: a time grid and a time list, with and without an infusion input",
    "fn-pkpd-simulate-analytic": "pharmacometrics.simulate, closed-form three-compartment model: IV and oral, infusions, ADDL, SS, lag, F",
    "fn-pkpd-simulate-expm": "pharmacometrics.simulate, linear model by expm: transit chain, resets, modelled rate and duration, SS",
    "fn-pkpd-simulate-rk45": "pharmacometrics.simulate, RK45: Michaelis-Menten and indirect response, dense output on and off",
    "fn-pkpd-simulate-bdf": "pharmacometrics.simulate, BDF: target-mediated binding (stiff), iterated steady state",
    # lane saem-1 (2026-11-29): RECORD OWED, the release's one verification records it
    # lane cov-audit-all (2026-12-01; registered by lane fault-verify, 2026-12-02)
    "nlme-digest": "NonlinearMixedEffects: digest_ and training_digest_ of the fitted model",
    "nlme-saem": "population nonlinear mixed-effects models by SAEM (importance sampling, SA Fisher information)",
    # lane nmtran-1 (2026-11-29): RECORD OWED, the release's one verification records it
    "nlme-nmtran": "NM-TRAN control streams: read_nmtran, NonlinearMixedEffects.from_nmtran, a two-iteration fit, to_nmtran",

    # the manifest's nf families (lanes nf-pharmadev, nf-montecarlo, nf-kriging, nf-chem; nf-integrate-1, 2026-12-01): RECORD OWED
    "fn-pharmadev-nca": "pharmadev.nca: Cmax/Tmax, AUC and AUMC by the three interval rules, terminal slope selection, half-life, AUCinf, MRT, CL, Vz, Vss",
    "fn-pharmadev-bioequivalence": "pharmadev.bioequivalence: TOST on log metrics, 2x2 crossover, paired and parallel designs (host float64)",
    "fn-pharmadev-drm": "pharmadev.drm: LL.4, LL.5, emax and sigEmax fits by Levenberg-Marquardt with standard errors",
    "fn-pharmadev-pbpk": "pharmadev.pbpk_simulate: the 15-compartment flow-limited whole-body model through the pkpd engine",
    "fn-mcrisk-bs": "black_scholes, black_scholes_merton and the five analytical Greeks: arrays, flags, a broadcast spot, a scalar call",
    "fn-mcrisk-iv": "implied_volatility: the pinned safeguarded Newton root finder, the NaN bounds, non-convergence at a tight maxiter",
    "fn-mcrisk-sde": "simulate_gbm (euler, milstein, exact), simulate_ou (euler, exact), simulate_heston (euler, milstein): counter-based paths",
    "fn-mcrisk-price": "mc_european (plain, antithetic), mc_asian (arithmetic, geometric), mc_barrier (four kinds, rebate): fixed-order payoff mean",
    "fn-mcrisk-american": "mc_american: least-squares Monte Carlo, the pinned regression and strict exercise test, the t_0 rule",
    "fn-mcrisk-var": "var_es, value_at_risk, expected_shortfall (exact radix selection, the tie rule, three portfolios) and stress_test",
    "fn-mcrisk-mcvar": "monte_carlo_var: normal and Student t scenarios (the gamma rejection sampler), the simulated P&L",
    "fn-mcrisk-copula": "Gaussian, Student t, Clayton, Gumbel and Frank copulas: rvs, logpdf / pdf, cdf, fit_corr_param (Kendall's tau-b)",
    "fn-mcrisk-copula-digest": "the five copulas' digest_: stable across rvs and logpdf, equal to mojolearn.digest, moved by a fitted copula's draws",
    "fn-geostat-variogram": "vario_estimate: isotropic and directional pair sums (Matheron, Cressie-Hawkins), bandwidth, standard_bins",
    "fn-geostat-fit": "VariogramModel.fit: spherical, exponential, Gaussian, Matern, nugget; soft_l1 and linear losses, logistic weights",
    "fn-geostat-kriging": "SimpleKriging, OrdinaryKriging (anisotropy), UniversalKriging (regional linear and specified drift), OrdinaryKriging3D: estimate and variance",
    "fn-geostat-local": "OrdinaryKriging and SimpleKriging with n_closest_points: neighbour selection, per-target systems",
    "chem-read": "read_smiles: organic subset, bracket atoms, charges, isotopes, ring closures, aromatic fix-up, implicit hydrogens",
    "chem-morgan": "morgan_fingerprint: bits and counts, radius 0 to 3, redundant environments, graph-record input",
    "chem-paths": "path_fingerprint: linear paths 1 to 7 and 2 to 5 bonds, bits and counts",
    "chem-descriptors": "molecular_descriptors: the twelve columns and a selection",
    "chem-select": "butina_clustering (Tanimoto and MinMax) and maxmin_pick (seeded and first picks)",
}
# The expansion lanes' covered lanes (`_surface_<lane>.py`; see EXPANSION_LANES).
TRAINING_LANE_NAMES = _merge_expansion("TRAINING_LANE_NAMES", TRAINING_LANE_NAMES)

#: The saved models the CTR table lanes load on a CPU column, one
#: `<lane>.<fixture>.npz` per lane and fixture, each written by the Apple M4
#: Metal column (identity_break's GBDT_CTR_MODELS_ENV, repeat 0): base, ties
#: and odd by lane/inference-gbdt-ctr-tables at 1386833b4, the other six
#: fixtures by lane/cpu-verifier-gaps-7 from that lane's same Metal build.
#: The CPU identity gate exports it as MOJOLEARN_IDENTITY_GBDT_CTR_MODELS.
GBDT_CTR_MODELS_DIR = "verification/records/identity/2026-09-15_gbdt-ctr-tables/models"
GBDT_CTR_MODEL_LANES = ("gbdt-categorical-ctr-tables", "gbdt-tensor-ctr-tables")

# Native functions/types connected once by load_host_module, before public API
# modules retain their entries. Aliases never choose an operation in Python.
HOST_IMPORT_ALIASES = {
    # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): one spec per
    # owner binding, connected in this order; the classical owner comes first
    # because it registers the Python types the later owners' entries allocate.
    # ABI 2: a tokenizer host that still registers the moved entries itself is
    # refused with the complete-layout message.
    "_mojolearn_tokenizer_host": (
        {
            "binding": "_mojolearn_runtime_classical_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'classical_native_call',
                'linear_entry_connection_v1',
                'classical_attribute_call',
                'classical_attribute_descriptor',
                'host_archive_finalize_call',
                # lane host-split-1: general entries every classical family calls, out of the prep host
                'standard_scaler_attribute_call',
                'labels_native_call',
            ),
            "types": ("_TreesResident", "_TreesResidentDeath"),
        },
        {
            "binding": "_mojolearn_runtime_trees_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'trees_native_call',
            ),
            "types": (),
        },
        {
            # lane host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 8):
            # the estimators that hold a member of any family and the archive
            # readers that restore any estimator, out of the trees and prep hosts.
            "binding": "_mojolearn_runtime_composition_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'composition_native_call',
                'prep_composition_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_family_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'family_native_call',
                'host_svr_attribute_call',
                'host_svc_attribute_call',
            ),
            "types": (),
        },
        {
            # lane family-host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 9):
            # the family owners of the cluster, metrics and linalg release families, out
            # of the family host, which keeps the kernel family; the parallel drivers
            # went to the parallel host below.
            "binding": "_mojolearn_runtime_cluster_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'family_cluster_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_metrics_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'family_metrics_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_linalg_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'family_linalg_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_prep_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'standard_scaler_fit_native',
                'standard_scaler_native_call',
                'minmax_scaler_native_call',
                'maxabs_scaler_native_call',
                'prep_stateless_native_call',
                'prep_classify_native_call',
                'prep_encode_native_call',
                'str_labels_native_call',
                'robust_scaler_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_decomp_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'pca_native_call',
                'decomp_native_call',
                'linalg_decomp_native_call',
                'als_native_call',
                'mcd_native_call',
                'pls_native_call',
                'dict_learning_native_call',
                'jl_native_call',
                'ipca_native_call',
                'tsvd_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_linear_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'qn_native_call',
                'logistic_native_call',
                'x_linear_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_catalog_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'catalog_public_call',
                'lm_corpus_public_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_xseq_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'xseq_native_call',
                'xcnn_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_byte_trainer_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'byte_lm_host_trainer_call',
                'byte_lm_trainer_call',
                'byte_lm_pooled_finalize_call',
                'parallel_byte_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_parallel_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'parallel_shard_call',
                'neighbor_query_call',
                'neighbor_query_attribute_call',
                'parallel_forecast_call',
                'tsa_native_call',
                'parallel_mlp_call',
                'parallel_causal_call',
                # lane family-host-split-1: the parallel drivers of classical_native_call, out of the family host
                'family_parallel_native_call',
            ),
            "types": (),
        },
        {
            "binding": "_mojolearn_runtime_neural_host",
            "marker": "tokenizer_host_runtime_classical_abi",
            "abi": 2,
            "functions": (
                'transformer_public_call',
                'transformer_decode_native_call',
                'mamba_native_call',
                'neural_block_init',
                'neural_block_set_params',
                'neural_block_getstate',
                'neural_block_setstate',
                'neural_block_allocate',
                'neural_block_forward',
                'neural_block_backward',
                'neural_block_vendor_used',
                'neural_block_numeric_mode_used',
                'neural_block_state_dict',
                'neural_block_parameters',
                'neural_block_named_parameters',
                'neural_block_load_state_dict',
                'neural_block_to',
                'causal_model_init',
                'causal_model_load',
                'causal_model_read_weights',
                'causal_model_twin',
                'causal_model_vendor_used',
                'causal_model_load_state_dict',
                'causal_model_numeric_mode_used',
                'causal_lm_allocate',
                'causal_lm_reset',
                'causal_lm_forward',
                'causal_lm_stream',
                'causal_lm_read',
                'causal_lm_info',
                'causal_lm_generate',
                'causal_lm_text_stream',
                'causal_lm_generate_text',
                'causal_lm_resident',
                'causal_lm_snapshot',
                'causal_lm_resume',
                'causal_lm_parameters',
                'causal_lm_parameter_list',
                'causal_lm_named_parameters',
                'causal_lm_state_dict',
                'causal_lm_digest',
                'causal_lm_blocks',
                'causal_state_init',
                'causal_lm_repr',
                'causal_state_repr',
            ),
            "types": (),
        },
    ),
}

#: WHEN each owner above is connected (lane host-owner-load-1, 2026-11-28):
#: shared host owner -> the owner bindings connected when it loads itself, by
#: `_host_import_aliases.connect`. Every other owner is connected when the
#: glue of its own family is first imported: that module calls
#: `_host_import_aliases.connect_owners("<owner binding>")` at import, before
#: it reads an entry (tools/test_host_owner_loads.py checks every package
#: file; tools/lane_select.py `host_routes` charges a lane with the owners
#: named here and with the owners its own files connect). The classical owner
#: loads with the shared host owner because the package's own class
#: connections read its attribute descriptor at `import mojolearn`, and it
#: registers the Python types the later owners' entries allocate. Until this
#: lane all fifteen were connected here, so `import mojolearn` opened every
#: family's host image.
HOST_IMPORT_ALIASES_AT_LOAD = {
    "_mojolearn_tokenizer_host": ("_mojolearn_runtime_classical_host",),
}

#: Families the CPU identity gate's sabotage host set builds with defines of
#: their own BESIDE -D MOJOLEARN_HOST_SABOTAGE=1 (lane/cpu-verifier-gaps-7,
#: 2026-09-15), because MOJOLEARN_HOST_SABOTAGE reaches nothing in them and a
#: covered lane rests on them. The tokenizer's reverses every encoded
#: document's ids (the tokenizer lane's train, infer and batch parts); the
#: forest's CTR arm rotates every CTR table's counts by one category (the CTR
#: table lanes' train, infer and batch parts), which leaves every other
#: forest and GBDT prediction alone. byte_lm keeps building clean here.
#:
#: A FAMILY MAY NEED MORE THAN ONE, and the tokenizer does since
#: lane/laneless-public-classes (2026-09-19) made `bpe-trainer` a covered
#: lane. That lane trains a vocabulary and hashes the two files it renders;
#: it never encodes, so the ENCODER arm above cannot reach it and under
#: -D MOJOLEARN_TOKENIZER_HOST_SABOTAGE=1 alone its cell read
#: 6ed8b49585df3d85 -- the clean value, every part unmoved (measured on the
#: M4, base fixture, --repeats 2). The trainer's own arm,
#: MOJOLEARN_BPE_TRAINER_SABOTAGE, reverses the merge tie-break and is what
#: moves it, so it is listed here too and the gate's set now carries both.
#: A negative control that leaves a covered lane where it found it is not a
#: negative control for that lane.
#:
#: THE LINALG CONVERSION ARM, the same shape as the tokenizer's trainer arm
#: and for the same reason (lane/laneless-public-classes, 2026-09-19). The
#: linalg family's own define is MOJOLEARN_HOST_SABOTAGE, and through
#: `gemm/host/gemm_oracle.mojo::GEMM_ORACLE_HOST_SABOTAGE` it moves the GEMM
#: leaf and `gemm_int8_oracle`'s dequantized cell. It reaches NOTHING in
#: `widen_bf16`, `narrow_bf16`, `quantize_rows_int8` or
#: `dequantize_rows_int8`, which are the whole of contract clauses L-1
#: through L-6 and every byte the `lowbit-conversions` lane hashes: measured
#: on the M4, that cell read UNMOVED under the family define alone.
#: MOJOLEARN_LOWBIT_CONVERT_SABOTAGE is those four seams' own arm and the
#: gate's set now carries it too.
GATE_SABOTAGE_OWN_DEFINES = {
    "runtime_model_selection": ("MOJOLEARN_RUNTIME_MODEL_SELECTION_SABOTAGE",),
    # lane/catboost-parity (2026-09-19): the non-default border types' own
    # arm (drops `select_borders`' middle border). MOJOLEARN_HOST_SABOTAGE
    # already moves gbdt-border-types through the Newton walker; this one
    # reaches the border branch itself, and moves no GreedyLogSum lane
    # (gbdt-symmetric reads its clean hash under it, measured on the M4).
    # And Ordered boosting's own arm (every fold estimated on its whole fold,
    # the look-ahead Ordered prevents): it moves every column of gbdt-ordered
    # and gbdt-ordered-bayesian-noise on the CPU column AND on Metal, to the
    # same hashes (1053bc113326b3cb and ae3714a675da4713 on base), and leaves
    # gbdt-symmetric and gbdt-ordered-rmse at their clean hashes.
    # And the quantile constant's arm (their delta adjust skipped): it moves
    # gbdt-bfa-quantile only.
    "gbdt": ("MOJOLEARN_BORDER_TYPES_SABOTAGE", "MOJOLEARN_ORDERED_SABOTAGE",
             "MOJOLEARN_SAMPLE_QUANTILE_SABOTAGE",
             # lane/close-no-cpu-path-gbdt (2026-09-20): one ULP onto every
             # value the HELD-OUT cursor takes. The family's own arm moves
             # the leaves, so it reads DIVERGENT on the eval lane whether or
             # not the held-out restatement is right; this one moves the
             # held-out cells and nothing else.
             "MOJOLEARN_GBDT_EVAL_SABOTAGE"),
    "forest": ("MOJOLEARN_GBDT_CTR_HOST_SABOTAGE",),
    "linalg": ("MOJOLEARN_LOWBIT_CONVERT_SABOTAGE",),
    "tokenizer": ("MOJOLEARN_TOKENIZER_HOST_SABOTAGE", "MOJOLEARN_BPE_TRAINER_SABOTAGE"),
}


def sabotage_build_defines(name):
    """The MOJOLEARN_BUILD_EXTRA_DEFINES of family `name` in the CPU identity
    gate's sabotage host set."""
    family(name)
    defines = ["-D MOJOLEARN_HOST_SABOTAGE=1"]
    for own in GATE_SABOTAGE_OWN_DEFINES.get(name, ()):
        defines.append(f"-D {own}=1")
    return " ".join(defines)

#: GPU binding families a CPU-only install serves through a Python adapter
#: over a host binding loaded by path, rather than through a routed host
#: binding exporting the GPU names (lane/cpu-training-embedding-ivf,
#: 2026-09-15). `_backend.binding(name)` returns `<module>.binding()` when
#: the family's host binding is built, and the installed stub refuses by
#: name when it is not. The byte LM trainer's GPU binding carries a resident
#: session ABI and multi-GPU entries a Mojo host binding would have to
#: restate as state; the adapter holds the session's bookkeeping and the
#: CPU byte LM binding's step, loss and logits hold all of the arithmetic.
ADAPTED_MODULES = {
    "_mojolearn_byte_lm": dict(family="byte_lm", module="_byte_lm_trainer_host"),
}

# `NO_CPU_PATH` (the configuration groups the CPU column refused by name) is
# deleted (lane gbdt-cpu-rest-4, 2026-11-23): the gbdt host binding trains
# every configuration the device trains and refuses the rest in the device's
# words, so no group is left. Its clauses and the lanes that closed them are
# in git history (bindings/mojolearn/host_surface.py before this lane).

#: The read-back trio every host binding exports under its own prefix,
#: plus the sabotage flag: `<prefix>_numeric_mode()` must answer 1,
#: `<prefix>_vendor()` "cpu", `<prefix>_column()` "cpu" (the kernel
#: matrix's CPU column, asserted at build time), `<prefix>_sabotage()` False
#: outside the gate.
READBACK = ("numeric_mode", "vendor", "column", "sabotage")

FAMILIES = (
    dict(
        family="byte_lm",
        binding="_mojolearn_byte_lm_host",
        routes=None,
        loaded_by="bindings/mojolearn/_byte_lm_host.py",
        sabotage_define="MOJOLEARN_BYTE_LM_HOST_SABOTAGE",
        # lane/cpu-training-host-only-lanes (2026-09-15). The CPU identity
        # gate loads this binding from MOJOLEARN_HOST_DIR too:
        # identity_break's host_record loads every host binding through
        # _backend.load_host_module under the module name _byte_lm_host.py
        # reuses. Its sabotage set (-D MOJOLEARN_HOST_SABOTAGE=1) reads
        # DIVERGENT on all nine fixtures of each lane (the threaded head
        # through training/byte_lm_host.mojo's reverse flag since this
        # branch); this family's own define moves the two inference lanes
        # and not the training step, which the byte LM CPU gate's
        # wrong-gradient build covers.
        # lane/cpu-training-embedding-ivf (2026-09-15): the GPU trainer's two
        # lanes, through bindings/mojolearn/_byte_lm_trainer_host.py
        # (ADAPTED_MODULES). Loaded through _backend.load_host_module for
        # them, so the CPU identity gate's sabotage set (built with
        # MOJOLEARN_HOST_SABOTAGE, gemm_oracle's descending leaf) reaches
        # them, and byte_lm_host_sabotage reports that arm too.
        training_lanes=("byte-lm-host-infer", "byte-lm-host-infer-threaded", "byte-lm-host-train",
                        "byte-lm", "byte-lm-resident", "language-model-config",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "nn-tr-byte-lm",
                        # lane fault-verify (2026-12-02): LanguageModelInference.loss; RECORD OWED
                        "byte-lm-host-infer-loss",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("LanguageModelInference", "SmallByteLanguageModelTrainer"),
        display="the byte LM forward pass and one training step",
        host_modules=(
            "training/byte_lm_host.mojo",
            "training/byte_lm_host_backward.mojo",
            # TOMBSTONE: MOJOLEARN_BYTE_LM_PROGRAM_STEP (decided B arm, L40S ba08dac006 lm-train-step bytes B 1.36x slower) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
            # Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_PROGRAM_STEP.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
            "autograd/block_step_host.mojo",
            "training/byte_lm_host_kernels.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "byte_lm_host_api_v1", "byte_lm_host_numeric_mode", "byte_lm_host_vendor",
            "byte_lm_host_column", "byte_lm_host_sabotage",
            "byte_lm_host_profile", "byte_lm_host_logits", "byte_lm_host_loss",
            "all_finite_f32", "all_finite_f64",
            "cast_f64_to_f32",
            # Greedy next bytes, the decode entry a9d933e4f added while
            # skipping discarded decode logits. It shipped as an EXPORT
            # without a manifest row, which is the exact drift
            # test_binding_exports_exactly_the_manifest exists to catch:
            # a function a user can call that the surface does not declare.
            "byte_lm_host_next",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "byte_lm_host_arithmetic_suffix",
            "byte_lm_session_create", "byte_lm_session_close", "byte_lm_session_info",
            "byte_lm_numeric_mode", "byte_lm_vendor", "byte_lm_profile", "byte_lm_arithmetic_suffix",
            "byte_lm_config_profile",
            # byte_lm_run: dead native entry deleted 2026-11-18 (lane fx-dead-small, docs/TOMBSTONES.md).
            "byte_lm_run_configured", "byte_lm_logits",
            "byte_lm_trainer_step",
            "byte_lm_session_open", "byte_lm_session_step",
            "byte_lm_session_rollback", "byte_lm_session_export_state",
            "byte_lm_session_logits",
        ),
        gate=".github/workflows/byte-lm-cpu-gate.yml and tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the byte LM's two public CPU surfaces, LanguageModelInference (forward from a "
            "checkpoint) and LanguageModelTrainer(device=\"cpu\"), the one training entry the "
            "inference boundary keeps public."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="forest",
        binding="_mojolearn_forest_host",
        routes=None,
        loaded_by="bindings/mojolearn/_forest_host.py, bindings/mojolearn/_gbdt_host.py",
        sabotage_define="MOJOLEARN_FOREST_HOST_SABOTAGE",
        # The CTR table lanes (lane/cpu-verifier-gaps-7, 2026-09-15): their
        # CPU cells are this binding's predictions from the Metal-saved
        # models under GBDT_CTR_MODELS_DIR (no CPU fit; see
        # TRAINING_LANE_NAMES), moved in the gate by the CTR arm
        # (GATE_SABOTAGE_OWN_DEFINES).
        training_lanes=GBDT_CTR_MODEL_LANES + ("saved-model-host-infer",
                                               # lane verify-gaps-20261022
                                               "saved-model-host-infer-trees",
                                               # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                                               # RECORD OWED: the release's one verification records them
                                               "fn-host-predict",),
        inference_lanes=(),
        forest_kinds=(
            "rf_classifier", "rf_regressor", "et_classifier", "et_regressor",
            "gbdt_symmetric", "gbdt_depthwise", "gbdt_lossguide", "gbdt_rmse",
            # lane/inference-gbdt-modes (2026-09-15): saved OrderedRMSE,
            # ExperimentalTwoLevelFeatureFreq, pointwise Bayesian eval and
            # one-hot categorical models through HostGBDT. Their CPU
            # predictions read IDENTICAL against the 166-lane GPU columns
            # (identity_break MOJOLEARN_IDENTITY_HOST_INFER on the
            # gbdt-ordered-rmse, gbdt-feature-freq,
            # gbdt-pointwise-l2-bayesian-eval and gbdt-categorical-ctr lanes);
            # their forest gate fixtures are OWED to the next release record.
            "gbdt_ordered_rmse", "gbdt_feature_freq", "gbdt_pointwise_bayesian_eval",
            "gbdt_categorical_onehot",
        ),
        classes=(
            "RandomForestClassifier", "RandomForestRegressor",
            "ExtraTreesClassifier", "ExtraTreesRegressor", "GradientBoosting",
            "OrderedRMSE", "ExperimentalTwoLevelFeatureFreq",
        ),
        display="random forests, Extra Trees and eight gradient boosting variants",
        # lane/inference-gbdt-ctr-tables (2026-09-15): the CTR and tensor CTR
        # step of a saved GBDT model, reusing expand_raw_columns and the
        # tensor apply module the GPU predict calls
        host_modules=("ensemble/forest_host_predict.mojo", "ensemble/forest_host_groves.mojo",
                      "gbdt/gbdt_host_predict.mojo",
                      "gbdt/gbdt_host_ctr.mojo", "gbdt/models/tensor_ctr_apply.mojo"),
        exports=(
            "forest_host_numeric_mode", "forest_host_vendor", "forest_host_column",
            "forest_host_sabotage", "forest_host_rf_predict_proba",
            "forest_host_rf_predict_reg", "forest_host_et_predict",
            # lane/forest-groves-cpu-and-speed (2026-09-17): the parallel_groves
            # engine over ensemble/forest_host_groves.mojo, and DEVIATION 2961's
            # association sabotage read-back
            "forest_host_groves_sabotage", "forest_host_groves_prepare",
            "forest_host_groves_predict", "forest_host_groves_release",
            "forest_host_gbdt_predict", "forest_host_gbdt_sigmoid_pair",
            "forest_host_gbdt_expand_ctr", "forest_host_gbdt_ctr_sabotage",
            "all_finite_f32", "all_finite_f64", "cast_f64_to_f32",
            "argmax_rows_f32", "argmax_rows_f64", "gather_i64", "gather_f64",
        ),
        gate="tools/forest_host_gate.py (.github/workflows/forest-host-gate.yml)",
        wheel_note=(
            "Ships: predicts on a CPU from saved random forest, Extra Trees and gradient boosting "
            "models (forest_kinds), and serves the two CTR table lanes, whose CPU cells are "
            "predictions from GPU-saved models."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # The expose-tokenizer lane, 2026-09-14. Not a CPU twin of a GPU
        # entry: `tokenizer/` is host integers and tables with no GPU
        # binding, so this binding IS the family's only door, loaded by path
        # like the byte LM's and the forest's, and the same binary serves a
        # GPU box and a CPU-only install.
        family="tokenizer",
        binding="_mojolearn_tokenizer_host",
        routes=None,
        loaded_by="bindings/mojolearn/tokenizer.py",
        sabotage_define="MOJOLEARN_TOKENIZER_HOST_SABOTAGE",
        # A covered lane since lane/cpu-verifier-gaps-7 (2026-09-15). It was
        # kept out (lane/cpu-training-host-only-lanes) because the gate's
        # sabotage set held no tokenizer binding (the lane read REFUSED
        # there) and MOJOLEARN_HOST_SABOTAGE reaches nothing in it: the
        # binding holds integers and tables with no float fold. The gate now
        # builds every family into that set and this one with its own define
        # (GATE_SABOTAGE_OWN_DEFINES), which reverses the ids of bpe_encode
        # and of every document of bpe_encode_batch, so the train, infer and
        # batch parts move.
        # mojolearn ships no vocabulary (2026-09-15): the lane loads the
        # synthetic one (bindings/mojolearn/_tokenizer_synthetic.py) at
        # identity_break's LANE_REVISIONS["tokenizer"], so the records above
        # hashed older input and its cells are owed to the next record.
        # bpe_encode_batch (lane/inference-tokenizer-neural, 2026-09-15)
        # has its own negative control, -D MOJOLEARN_TOKENIZER_BATCH_SABOTAGE=1,
        # which the lane's batch part reads BATCH_MOVED.
        # bpe-trainer, bpe-vocabulary and tokenized-corpus joined on
        # 2026-09-19 (lane/laneless-public-classes); TRAINING_LANE_NAMES
        # carries why they were missing. It takes BOTH of this family's own
        # defines to move all four: MOJOLEARN_TOKENIZER_HOST_SABOTAGE is the
        # ENCODER's arm and bpe-trainer never encodes, so under it alone that
        # lane read 6ed8b49585df3d85, every part unmoved, on the M4 at the
        # fix. MOJOLEARN_BPE_TRAINER_SABOTAGE is the trainer's, which is why
        # GATE_SABOTAGE_OWN_DEFINES now names both for this family.
        # `hf-tokenizer` joined on 2026-09-19 (lane/models-namespace-lanes).
        # `mojolearn.models.Tokenizer` reads a Hugging Face `tokenizer.json`
        # and makes the pre-tokenization PATTERN a parameter (DEVIATION
        # 2960); for the `gpt2` pattern it encodes through this binding's
        # compiled door (`BpeTokenizer.from_token_bytes`), and for `llama3`
        # and `qwen2` through the Python cut and the Python merge, which have
        # no binding at all. So the ENCODER arm moves the GPT-2 parts, the
        # TRAINER arm moves every id part (it moves the vocabulary the lane
        # trains on the fixture), and the Python patterns' parts move under
        # neither -- what guards those is the recorded hash.
        training_lanes=("tokenizer", "bpe-trainer", "bpe-vocabulary", "tokenized-corpus",
                        "hf-tokenizer",
                        # lane/verify-coverage-audit (2026-10-21): mojolearn.cross_vendor's
                        # ordered fold runs in this binding (cross_vendor_call)
                        "cross-vendor-fold",
                        # lane verify-gaps-20261022: the models reader surface
                        # (HFConfig, ModelPlan, TensorInfo, _map, _file,
                        # _read_weights) runs in this binding
                        "hf-model-surface", "public-set-params",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "nn-pg-array",
                        "nn-pg-bpe-decode",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("BpeTokenizer",),
        display="the byte-level BPE tokenizer (GPT-2 format, user-supplied vocabulary)",
        host_modules=(
            "tokenizer/encoding.mojo", "tokenizer/impl/bpe.mojo",
            "tokenizer/impl/pretokenize.mojo", "tokenizer/impl/ranks.mojo",
            "tokenizer/impl/unicode_class.mojo", "tokenizer/impl/byte_unicode.mojo",
            # lane/bpe-builder-native (2026-09-18): the vocabulary TRAINER is
            # compiled in too (bpe_train, bpe_trained_sizes, bpe_trained_copy),
            # the default backend of BpeVocabularyTrainer. Its own negative
            # control is -D MOJOLEARN_BPE_TRAINER_SABOTAGE=1 (reversed
            # tie-break), which tokenizer_host_sabotage() also reads True for.
            "tokenizer/train/bpe_train.mojo",
            # lane/pyglue-text-io (2026-10-03): the Python doors are glue;
            # vocabulary build/checks, the Llama 3 / Qwen 2 cut, the
            # pretrained-vocabulary tokenizer, rendering, the corpus cut and
            # the batch row gather are compiled in.
            "tokenizer/impl/vocab_build.mojo", "tokenizer/vocab.mojo",
            "tokenizer/train/emit.mojo",
        ),
        exports=(
            # Native C-entry registrations are part of the exported ABI too.
            "array_native_call", "declared_params_native_call", "full_reset_constructor_native_call",
            "full_reset_params_native_call", "linear_constructor_native_call", "mode_metadata_native_call",
            "neighbor_query_attribute_call", "neighbor_query_call", "params_metadata_native_call",
            "params_setter_native_call", "public_attribute_native_call", "public_attribute_generic_native_call",
            "classical_attribute_call", "classical_attribute_descriptor", "classical_native_call",
            "cross_vendor_call", "generator_draw", "generator_state", "user_objects_native_call", "mamba_native_call",
            "native_codec_call", "native_process_call", "native_transport_call",
            "parallel_byte_call", "parallel_causal_call",
            "parallel_mlp_call", "pca_native_call",
            "sequential_native_call", "standard_scaler_fit_native", "standard_scaler_native_call", "minmax_scaler_native_call", "maxabs_scaler_native_call", "robust_scaler_native_call", "arena_rows_native_call", "arena_prog_native_call", "standard_scaler_attribute_call", "prep_stateless_native_call", "qn_native_call", "logistic_native_call", "decomp_native_call", "linalg_decomp_native_call", "als_native_call", "mcd_native_call", "pls_native_call", "dict_learning_native_call", "jl_native_call", "ipca_native_call", "tsvd_native_call", "prep_classify_native_call", "prep_encode_native_call", "x_linear_native_call", "str_labels_native_call", "labels_native_call", "xseq_native_call", "byte_lm_host_trainer_call", "xcnn_native_call", "tsa_native_call",
            "tokenizer_host_numeric_mode", "tokenizer_host_vendor",
            "tokenizer_host_column", "tokenizer_host_sabotage", "tokenizer_host_runtime_classical_abi", "bpe_load",
            "bpe_n_vocab", "bpe_max_token_bytes", "bpe_encode", "bpe_encode_batch",
            "bpe_train", "bpe_trained_sizes", "bpe_trained_copy",
            # vocabulary identity digest (core/sha256.mojo)
            "sha256_hex",
            # registered 2026-10-20 (f872423a4, a4b0106ee, 12fa2ed0f): the
            # optimizer's resident finalization, the vocabulary fingerprint
            # that binds resumable text state to its tokenizer, and the
            # generation coordinator's setup
            "optimizer_finalize_descriptor", "optimizer_native", "optimizer_device_finalize", "vocab_fingerprint",
            "host_archive_finalize_call", "host_svr_attribute_call", "host_svc_attribute_call",
            # lane migrate-neural-2: the Embedding layer's native lifetime,
            # parallel forecasting's owner and the GPU byte-LM trainer step
            "embedding_layer_lifetime", "parallel_forecast_call", "byte_lm_trainer_call",
            # lane native-parallel-driver-20261024: the Python-sharded
            # multi-GPU drivers' owner (bindings/parallel_shard_native_door.mojo)
            "parallel_shard_call",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "backend_public_native_call", "byte_lm_pooled_finalize_call", "catalog_public_call", "lm_corpus_public_call", "numeric_profile_native_call", "operation_lock_connect", "public_attribute_generic_slot_native_call", "sequence_tensor_finalize", "tokenizer_public_call", "transformer_decode_native_call", "transformer_public_call",
            # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): native
            # refusals under the names whose owners are now their own host
            # bindings (HOST_IMPORT_ALIASES replaces them at import); the
            # indexed neural and causal registrations were exports before too,
            # spelled `neural_block_c[i]` / `causal_public_c[i]`.
            "trees_native_call", "family_native_call",
            # lane host-split-1: the composition host's two entries, refused here the same way
            "composition_native_call", "prep_composition_native_call",
            # lane family-host-split-1: the family door split by release family, refused here the same way
            "family_cluster_native_call", "family_metrics_native_call", "family_linalg_native_call",
            "family_parallel_native_call",
            "neural_block_init", "neural_block_set_params", "neural_block_getstate", "neural_block_setstate",
            "neural_block_allocate", "neural_block_forward", "neural_block_backward",
            "neural_block_vendor_used", "neural_block_numeric_mode_used",
            "neural_block_state_dict", "neural_block_parameters", "neural_block_named_parameters", "neural_block_load_state_dict", "neural_block_to",
            "causal_model_init", "causal_model_load", "causal_model_read_weights",
            "causal_model_twin", "causal_model_vendor_used", "causal_model_load_state_dict", "causal_model_numeric_mode_used",
            "causal_lm_allocate", "causal_lm_reset", "causal_lm_forward", "causal_lm_stream", "causal_lm_read",
            "causal_lm_info", "causal_lm_generate", "causal_lm_text_stream", "causal_lm_generate_text",
            "causal_lm_resident", "causal_lm_snapshot", "causal_lm_resume", "causal_lm_parameters",
            "causal_lm_parameter_list", "causal_lm_named_parameters", "causal_lm_state_dict", "causal_lm_digest",
            "causal_lm_blocks", "causal_state_init", "causal_lm_repr", "causal_state_repr",
        ),
        gate="pixi run check-tokenizer and bindings/mojolearn/tests/test_tokenizer_surface.py",
        wheel_note=(
            "Ships: encode and decode are inference over a user-supplied vocabulary, and there is no "
            "GPU binding to route from at all."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/inference-tokenizer-neural, 2026-09-15. The INFERENCE half of
        # the training and transformer families (which stay source reference
        # builds): the Transformer and Mamba
        # blocks' forward, forward only, loaded by path and shipped. No
        # optimizer, loss or backward export, so none of that is compiled
        # in. The transformer and transformer-window lanes' held-out
        # and batch cells run through
        # TransformerBlock(device="cpu") on a CPU column; their training rows
        # stay the training and transformer families' covered lanes.
        # lane/stateful-cpu-decoding (2026-09-16) added the state-carrying
        # entries, so a decode cache IS exported here now: the same host
        # functions the fresh entries call, handed the caller's state, which
        # is what makes a step-by-step decode bitwise the one-shot prefill.
        family="neural",
        binding="_mojolearn_neural_host",
        routes=None,
        loaded_by="bindings/mojolearn/neural_inference.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # THIS FAMILY'S FIRST COVERED LANE (lane/models-namespace-lanes,
        # 2026-09-19). It served the held-out and batch cells of `mlp`,
        # `transformer` and the Mamba lanes, whose TRAINING rows belong to
        # the training, transformer and mamba families, so it declared none
        # of its own. `hf-causal-lm` is different: `models.CausalLM` with the
        # public default `device="auto"` assembles
        # `TransformerBlock`/`Mamba1Block` on its CPU route and
        # `_CpuPrimitives`'s embedding, rms_norm and linear over THIS
        # binding on a CPU column, and nothing else computes that cell. The
        # generic -D MOJOLEARN_HOST_SABOTAGE=1 (gemm_oracle's descending
        # leaf) reaches it, so no own define is needed.
        # lane/cpu-routes-gpu-only-four (2026-09-20) adds `par-causal-lm`,
        # which is `hf-causal-lm` with the layers owned by separate WORKER
        # PROCESSES. Each worker builds `block_classes[kind]` on the CPU route and
        # `_CpuPrimitives` over THIS binding, so the arithmetic in the cell
        # is this family's, and the driver's own Python is the partition and
        # the ordered hand-off. The generic define reaches it for the same
        # reason it reaches `hf-causal-lm`.
        # lane/verify-coverage-audit (2026-10-21): `hf-causal-lm-stream`,
        # CausalLM.stream's GenerationStream against generate.
        training_lanes=("hf-causal-lm", "hf-causal-lm-stream",
                        # lane verify-gaps-20261022: generate_text and stream_text
                        "hf-causal-lm-text",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "nn-ep-mamba-blocks",
                        "nn-pg-causal-lm",
                        # fixed15-parts-verify (2026-11-25): the fixed15_v1 default and per-part profile; RECORD OWED
                        "numeric-profile-parts",),
        inference_lanes=(),
        forest_kinds=(),
        # lane/inference-neural-forward, 2026-09-15: the Mamba-1, Mamba-2
        # and Mamba-3 zero-state forwards and the Samba stack's embedding,
        # final norm and head joined, forward only; the mamba family stays a
        # source reference build.
        # The four `*BlockInference` classes were removed 2026-11-22 (lane
        # neural-consolidate-2): a block on this binding is the block class
        # with device="cpu".
        classes=(),
        display="the Transformer and Mamba blocks' forward and decode step (inference only)",
        host_modules=(
            "training/host/samba_ops_oracle.mojo",
            "transformer/host/transformer_block_host.mojo",
            "transformer/checks/transformer_oracle.mojo",
            "mamba/checks/mamba_oracle.mojo",
            "mamba/checks/mamba2_oracle.mojo",
            "mamba/checks/mamba3_oracle.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "neural_host_numeric_mode", "neural_host_vendor", "neural_host_column",
            "neural_host_sabotage", "transformer_forward_fresh",
            "transformer_forward", "transformer_decode_step", "transformer_decode_steps", "transformer_forward_int15",
            "mamba1_forward", "mamba1_decode_step",
            "mamba2_forward", "mamba2_decode_step",
            "mamba3_forward_fresh",
            "embedding_forward", "rms_norm_forward", "linear_forward",
            # checkpoint integrity digest (core/sha256.mojo)
            "sha256_hex",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "mamba_block_api_v1", "mamba_state_api_v1", "neural_primitives_api_v1", "transformer_block_api_v1",
        ),
        gate="bindings/mojolearn/tests/test_neural_inference.py, tools/step_vs_full_check.py and tools/identity_break.py (transformer, transformer-window, transformer-decode, mamba1, mamba2, mamba3, mamba1-decode, mamba2-decode, mamba3-decode, mamba2-dtlimit)",
        wheel_note=(
            "Ships: forward-only. Carries the Transformer and Mamba-1/2/3 forwards of the "
            "training-only mamba, transformer and training families, their decode steps and caches "
            "(lane/stateful-cpu-decoding), and registers no backward, optimizer or loss symbol."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="core",
        binding="_mojolearn_core_host",
        routes="_mojolearn",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "native-schedule-series",
            "knn", "knn-clf", "knn-reg", "kmeans", "kmeans-random", "kmeans-array",
            "kmeans-weighted", "knn-sqeuclidean", "knn-clf-distance", "knn-reg-distance",
            "knn-manhattan", "knn-chebyshev", "knn-cosine", "knn-minkowski-p3", "knn-rbc",
            "radius", "radius-manhattan", "radius-chebyshev", "radius-minkowski-p3",
            "kmeans-sqrt", "kmeans-classic-pp",
            # lane verify-gaps (2026-11-23): the forest offset rebase and the
            # shard top-k merge of this binding's parallel base table
            "forest-shard", "neighbors-reference-shard",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "knn-clf-score",
                        "m-kmeans-fit-predict",
                        "m-kmeans-score",
                        "m-knn-reg-score",
                        "nn-tr-generator",
                        "psd-queries-knn",
                        "psd-reference-proba",
        ),
        # The neighbors and density inference lane (2026-09-15) adds every
        # k-NN metric, the ball cover, the distance-weighted vote and mean
        # and RadiusNeighbors on its four metrics, all from a saved model.
        # lane/classical-host-recordings (2026-09-16): the six FITTED k-means
        # lanes, from a saved `mojolearn-kmeans-1` file through `HostKMeans`
        # on this binding (`kmeans_predict` and `kmeans_transform`, the
        # arithmetic of cluster/host/kmeans_oracle.mojo). One format carries
        # every metric and every start, and since 2026-09-18
        # (lane/kmeans-cosine-capability) the SIX fitted k-means lanes are
        # the whole set: the seventh, `kmeans-cosine`, was a refusal with no
        # model to save, and the metric behind it was deleted.
        inference_lanes=("knn", "knn-clf", "knn-reg", "knn-sqeuclidean", "knn-manhattan",
                         "knn-chebyshev", "knn-cosine", "knn-minkowski-p3", "knn-rbc",
                         "knn-clf-distance", "knn-reg-distance", "radius", "radius-manhattan",
                         "radius-chebyshev", "radius-minkowski-p3",
                         "kmeans", "kmeans-random", "kmeans-array", "kmeans-weighted",
                         "kmeans-sqrt", "kmeans-classic-pp"),
        forest_kinds=(),
        classes=(
            "NearestNeighbors", "KNeighborsClassifier", "KNeighborsRegressor", "KMeans",
            "RadiusNeighbors",
        ),
        display="nearest neighbors on every metric and the ball cover, k-NN classification and k-NN regression with either weighting, radius neighbors and k-means assignment and distances",
        host_modules=(
            "core/knn_host_predict.mojo", "bindings/host_helpers_pack.mojo",
            "cluster/host/kmeans_oracle.mojo", "bindings/hotpath_helpers_door.mojo",
            "core/dense_coo.mojo", "core/msel_host.mojo",
        ),
        exports=(
            "labels_native_api_v3",
            # Native C-entry registrations are part of the exported ABI too.
            "core_host_numeric_mode", "core_host_vendor", "core_host_column",
            "core_host_sabotage", "mojolearn_vendor", "mojolearn_numeric_mode",
            "mojolearn_mode_policy_mask",
            # lane fx-verify-trace: the activity record's switch and read-back
            # (verification tooling; core/activity_record.mojo)
            "activity_begin", "activity_end",
            "knn_search", "knn_classify", "knn_regress", "kmeans_fit", "kmeans_predict", "kmeans_transform",
            "kmeans_native_api_v1",
            "radius_neighbors_count", "radius_neighbors_fill", "rbc_knn_search",
            "spectral_preparation_native_api_v1", "cast_f64_to_f32", "all_finite_f32",
            "all_finite_f64", "gather_i64", "gather_f64", "gather_rows_bytes", "argmax_rows_f32",
            "argmax_rows_f64",
            # lane/python-hotpath (2026-09-17, DEVIATIONS 3100-3104): the helpers
            # of bindings/hotpath_helpers_door.mojo that stand in for per-row Python
            # (the ORDER RULE's label encoder, DEVIATION 2500, runs inside
            # prepare_targets).
            "cast_elements", "reduce_stat", "equal_elements",
            "gather_i32", "check_indices_i64",
            "fold_ids", "select_fold_i64",
            # lane ne1-b-door (N051): every fold's partition as one split plan
            "select_folds_i64",
            # lane/py-dn-kern (2026-09-28): the spectral routes' float32
            # dense-to-COO scan and precomputed kNN affinity (core/dense_coo.mojo)
            "knn_affinity_f32",
            # lane cpu2-l4-modelsel (2026-10-04): model selection's fold store,
            # fold-row gather, prediction scatter, proba column and forest
            # offset merge (bindings/msel_host_pack.mojo, the host column)
            # (msel_put and msel_take_rows deleted, arena unit E 2026-11-21: no caller)
            # (msel_free deleted, lane fx-leftovers 2026-11-21: the failure order is checked natively)
            "msel_live",
            # lane p3 (2026-11-09): the fold store's free bytes (host column: -1)
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "unique_inverse", "arange_i64", "leave_range_i64",
            # lane migrate-shared-labels: the shared argument-and-label entry
            "prepare_targets",
            "mask_from_indices_u8", "select_mask_u8_i64", "count_mask_u8",
            "ic_running_min_f64", "ic_running_min_f32",
            "threshold_labels_i64",
            "bincount_i64",
            "assign_fold_i64", "count_fold_hits_i64", "mark_split_roles_f32",
            "scatter_rows_bytes", "uniform_init_f32",
            # strat_fold_assign_i32 deleted 2026-11-24 (lane vdf2-native): no caller (the stored-code MH_STRAT_FOLD_ASSIGN_RES)
            "strided_copy_bytes", "check_lengths_i64",
            "ragged_rows_bytes", "row_means_f64",
            "truncnorm_draws", "fsum_f64",
            "class_ratio_f64",
            # fold_pair_f32, msel_rebase_offsets_i32, shard_topk_merge_f32: no
            # Python door since lane calltable-parallel-archive (2026-11-11);
            # the parallel owners read this image's parallel base table.
        ),
        gate="tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: k-NN, radius-neighbor and k-means inference from a saved model, twenty-one "
            "inference lanes."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="linalg",
        binding="_mojolearn_linalg_host",
        routes="_mojolearn_linalg",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # The Cholesky door joined this family on
        # lane/inference-embedding-ivf-cholesky (2026-09-15) so that public
        # CPU Cholesky inference (a saved factor, or a factor of a given
        # matrix, then solve) ships: this family is in the wheel and gp is
        # not. On a CPU-only install `Cholesky` binds `_mojolearn_linalg`,
        # so the cholesky lane reads through this binding.
        # lane/linalg-public (2026-09-19): qr, eigh and svdvals. They take
        # the HOST route on every box, a GPU box included -- there is no
        # one-shot device door for these kernels, they are reached through an
        # estimator that owns a DeviceContext -- so this family IS their
        # route, not their fallback.
        training_lanes=("gemm-pinned", "gemm-transposed", "cholesky", "gemm-bf16", "gemm-int8",
                        # lane/lowbit-int15 (2026-09-29)
                        "gemm-int15",
                        "linalg-qr", "linalg-eigh", "linalg-svdvals",
                        # lane/verify-coverage-audit (2026-10-21): from_f16, the
                        # widening of a float16 checkpoint's weights
                        "safetensors-widen-f16",
                        # lane/laneless-public-classes (2026-09-19): the
                        # conversion seams themselves, under their own arm
                        "lowbit-conversions",
                        # lane fault-verify (2026-12-02): lowbit.unpack; RECORD OWED
                        "fn-lowbit-unpack",
                        # lane/models-namespace-lanes (2026-09-19): the
                        # safetensors reader and the option matrix. The ONE
                        # native call in that lane is `lowbit.widen_bf16`,
                        # which is this binding's `from_bf16`, so this family
                        # is where it belongs and the arm that moves it is
                        # this family's own MOJOLEARN_LOWBIT_CONVERT_SABOTAGE
                        # and not MOJOLEARN_HOST_SABOTAGE, for the reason
                        # GATE_SABOTAGE_OWN_DEFINES states above.
                        "hf-checkpoint",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "cholesky-profile-jitter",
                        "fn-linalg-dequantize-int15",
                        "fn-linalg-dequantize-int8",
                        "fn-linalg-eigh",
                        "fn-linalg-from-bf16",
                        "fn-linalg-matmul",
                        "fn-linalg-matmul-bf16",
                        "fn-linalg-matmul-int15",
                        "fn-linalg-matmul-int8",
                        "fn-linalg-qr",
                        "fn-linalg-quantize-int15",
                        "fn-linalg-quantize-int8",
                        "fn-linalg-svd",
                        "fn-linalg-svdvals",
                        "fn-linalg-to-bf16",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("linalg.gemm", "linalg.gemv", "Cholesky",
                 "linalg.qr", "linalg.eigh", "linalg.svdvals"),
        display="pinned GEMM, the Cholesky factorization and solve, and the QR, symmetric eigen and singular-value decompositions",
        host_modules=("gemm/host/gemm_oracle.mojo", "gemm/host/gemm_lowbit_oracle.mojo",
                      # lane/lowbit-int15 (2026-09-29)
                      "gemm/host/gemm_int15_oracle.mojo", "checks/numerics_int15.mojo",
                      "cholesky/host/chol_oracle.mojo",
                      "decomposition/host/linalg_public.mojo"),
        exports=(
            "linalg_host_numeric_mode", "linalg_host_vendor", "linalg_host_column",
            "linalg_host_sabotage", "linalg_vendor", "linalg_numeric_mode",
            "linalg_profile_version", "gemm",
            # lane typed-core-L8 wave 4f: cholesky_profile_jitter / cholesky_factor / cholesky_solve deleted (the
            # Cholesky door runs LIN_OP_CHOL_* of linalg_native_api_v1).
            # lane/identical-lowbit-inference (2026-09-17): the bf16f32.v1 and
            # int8i32.v1 profiles, gemm/IDENTICAL_LOWBIT_CONTRACT.md.
            "gemm_bf16", "gemm_int8", "quantize_int8",
            "dequantize_int8", "to_bf16", "from_bf16",
            # lane/lowbit-int15 (2026-09-29): the int15i64.v1 profile,
            # gemm/IDENTICAL_LOWBIT_CONTRACT.md section 6.
            "gemm_int15", "quantize_int15", "dequantize_int15",
            # lane/linalg-public (2026-09-19); `qr_r` and `svdvals` are ops 31 / 30 of linalg_native_api_v1
            # since lane typed-core-L8 wave 4e (their by-name entries were deleted)
            # eigh: deleted (lane typed-core-L8 wave 4f; no reader)
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "linalg_numerical_profile", "from_f16",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "linalg_native_api_v1",
            # vdf2-public (2026-11-24): linalg_fast.has_bf16() answers False on the host column
            "fast_bf16_available",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: gemm and gemv, and the saved Cholesky factor's solve. The public reference lanes "
            "gemm-pinned and cholesky need it on an inference wheel."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="estimators",
        binding="_mojolearn_estimators_host",
        routes="_mojolearn_estimators",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # PCA and TruncatedSVD left for the `decomp` family, KernelDensity,
        # DBSCAN and the labeled reference for the `density` family (both
        # below), and the six saved-model copies (scalers, lasso and
        # elasticnet, kernel methods) were deleted: the preprocessing, solver
        # and kernel_methods bindings serve them (lane binding-split-2,
        # 2026-11-28).
        training_lanes=(
            "ols", "ridge", "logistic",
            "x-ols-square", "x-ridge-rank-deficient",
            "ols-no-intercept", "ols-weighted", "ridge-no-intercept",
            "logistic-unpenalized-no-intercept", "logistic-l1",
            "logistic-elasticnet", "logistic-multiclass",
            # lane/expose-qn-objectives (2026-09-20)
            "linear-svc", "linear-svc-squared-hinge", "linear-svr",
            "linear-svr-squared", "qn-squared", "qn-absolute",
            # lane verify-gaps-20261022: the classical input door's float16
            # sequence conversion (core/sequential_inputs_impl.mojo)
            "classical-float16-sequences", "classical-float64-admission",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "check-function",
                        "fn-msel-scorers",
                        "linear-svc-score",
                        "linear-svr-score",
                        "m-linear-ridge-score",
                        "qn-absolute-score",
        ),
        # lane/inference-linear-svm (2026-09-15): the option variants of
        # ols, ridge and logistic load through the same formats.
        inference_lanes=(
            "ols", "ridge", "logistic", "logistic-multiclass",
            "ols-no-intercept", "ols-weighted", "ridge-no-intercept", "logistic-l1",
            "logistic-elasticnet", "logistic-unpenalized-no-intercept",
        ),
        forest_kinds=(),
        classes=(
            "LinearRegression", "Ridge", "LogisticRegression",
            "LinearSVC", "LinearSVR", "QNRegressor",
        ),
        display="linear regression, ridge, logistic regression, linear SVC and SVR and quasi-Newton regression on the squared and absolute losses",
        host_modules=(
            "core/classical_host_predict.mojo", "glm/host/glm_oracle.mojo",
            "glm/host/center_host.mojo", "glm/impl/center_items.mojo",
            "glm/host/qn_oracle.mojo",
            "cholesky/host/chol_oracle.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "linear_svc_native_api_v1", "logistic_native_api_v1",
            # lane untangle-loads-2 (2026-12-02): the linear machines' class-weight programs
            # (core/label_weights_native.mojo), read here instead of from `_mojolearn_x_trees`
            "label_weights_native_api_v1",
            "estimators_host_numeric_mode", "estimators_host_vendor",
            "estimators_host_column", "estimators_host_sabotage",
            "estimators_vendor", "estimators_numeric_mode",
            "ols_fit", "ridge_fit",
            # lane hr-small-passes (2026-10-02): the linear models' centering
            "lm_col_sums", "lm_center", "lm_scale_rows",
            "ols_predict",
            # perf lanes: the linear native tables and the fused QN probability
            # epilogue (one native call per predict_proba). The Python exports
            # ols_predict_wide and lm_ols_prep left with lane pilot-ridge-device
            # (2026-11-20): the linear owner calls the native table.
            "linear_predict_native_api_v1", "linear_fit_native_api_v1", "qn_proba",
            "qn_decision_function", "qn_predict_binary", "qn_sigmoid", "qn_softmax",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "py2mojo_rows", "py2mojo_linear_flags", "lm_means_finish",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the saved-model inference of the linear and logistic classes, ten lanes."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-2 (2026-11-28): PCA and TruncatedSVD on their own
        # host binding, split from the estimators family's
        # (bindings/_mojolearn_decomp_host.mojo); it routes `_mojolearn_decomp`
        # on a CPU-only install.
        family="decomp",
        binding="_mojolearn_decomp_host",
        routes="_mojolearn_decomp",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "pca", "pca-whiten", "tsvd", "pca-full-whiten",
            # lane cpu (2026-09-27)
            "pca-inverse", "pca-whiten-inverse", "tsvd-inverse",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "tsvd-inverse-fit-transform",
        ),
        inference_lanes=("tsvd", "pca", "pca-whiten", "pca-full-whiten"),
        forest_kinds=(),
        classes=("TruncatedSVD", "PCA"),
        display="truncated SVD and PCA with and without whitening (either solver)",
        host_modules=(
            "core/classical_host_predict.mojo",
            "decomposition/host/pca_oracle.mojo",
            "decomposition/host/pca_full_oracle.mojo",
        ),
        exports=(
            "decomp_host_numeric_mode", "decomp_host_vendor",
            "decomp_host_column", "decomp_host_sabotage",
            "decomp_vendor", "decomp_numeric_mode",
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "pca_native_api_v1", "tsvd_native_api_v1",
            "pca_fit", "pca_fit_full", "tsvd_fit",
            "tsvd_explained",
            # lane fg-pca T1 (2026-10-09): tsvd_fit + tsvd_explained in one call
            "tsvd_fit_explained",
            "tsvd_transform", "pca_transform",
            "pca_whiten_transform", "pca_whiten_inverse_transform",
            # lane cpu (2026-09-27): PCA (whiten=False) and TruncatedSVD
            # inverse_transform refused on a CPU-only install; the
            # pca-inverse and tsvd-inverse lanes hash them
            "inverse_transform",
            # lane activate-pca-owner (2026-10-21): PCA.fit / fit_transform in one call
            "pca_fit_owned", "pca_fit_randomized",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the PCA and truncated SVD fits, and the transform and inverse transform of a "
            "saved PCA or TruncatedSVD, four inference lanes."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-2 (2026-11-28): KernelDensity, DBSCAN and the
        # labeled reference on their own host binding, split from the
        # estimators family's (bindings/_mojolearn_density_host.mojo); it
        # routes `_mojolearn_density` on a CPU-only install.
        family="density",
        binding="_mojolearn_density_host",
        routes="_mojolearn_density",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "kde", "dbscan", "dbscan-brute-l1", "kde-tophat-sqeuclidean", "kde-epanechnikov-l1",
            "kde-exponential-chebyshev", "kde-linear-cosine", "kde-cosine-minkowski",
            "kde-weighted", "dbscan-weighted",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "dbscan-fit-predict",
                        "kde-score",
                        "psd-queries-kde",
        ),
        inference_lanes=(
            "kde",
            "kde-tophat-sqeuclidean", "kde-epanechnikov-l1", "kde-exponential-chebyshev",
            "kde-linear-cosine", "kde-cosine-minkowski", "kde-weighted",
            # lane/saved-model-reference-gaps (2026-09-16): DBSCAN.predict and
            # AgglomerativeClustering.predict from a saved model, both through
            # `labeled_reference_predict` on this binding (DEVIATION 2740).
            "dbscan", "agglomerative",
        ),
        forest_kinds=(),
        classes=("KernelDensity", "DBSCAN", "AgglomerativeClustering"),
        display="kernel density on every kernel, metric and weighting",
        # lane/inference-transductive-predict (2026-09-15): `dbscan_fit_core`
        # (the fit's core mask for DBSCAN(prediction_data=True)) and
        # `labeled_reference_predict`, the out-of-sample labels of DBSCAN
        # and AgglomerativeClustering (DEVIATION 2740). The agglomerative FIT
        # is the linkage family's; its predict entry is here.
        host_modules=(
            "kde/host/kde_oracle.mojo",
            "dbscan/host/dbscan_oracle.mojo",
            "dbscan/labeled_reference_host_predict.mojo",
        ),
        exports=(
            "density_host_numeric_mode", "density_host_vendor",
            "density_host_column", "density_host_sabotage",
            "density_vendor", "density_numeric_mode", "kde_score_samples",
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "kde_native_api_v1", "dbscan_native_api_v1",
            "dbscan_fit",
            "dbscan_fit_core", "labeled_reference_predict",
            "dbscan_core_arrays",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the kernel density and DBSCAN fits, and the scores of a saved KernelDensity and "
            "the labels of a saved DBSCAN or AgglomerativeClustering, nine inference lanes."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # Workstream E batch 2 (lane/cpu-training-e2, 2026-09-14): the
        # metrics family's first host binding. It routes `_mojolearn_metrics`
        # on a CPU-only install and carries the five metrics the identity
        # harness's metrics lane computes plus the four label metrics that
        # share their integer kernels; the spectral entries joined in the
        # same batch and the UMAP entries on lane/cpu-training-umap-b
        # (umap_fit_transform, umap_transform, umap_numeric_mode); the
        # remaining metric entries stay absent and refuse by name. The
        # spectral and UMAP entries left for the `spectral` and `umap`
        # families below (lane binding-split-3, 2026-11-28);
        # `umap_numeric_mode` stays here too (the score doors fall back to it).
        family="metrics",
        binding="_mojolearn_metrics_host",
        routes="_mojolearn_metrics",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("metrics", "metrics-classification",
                        "metrics-fowlkes-mallows", "metrics-homogeneity-completeness",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "fn-metrics-accuracy-score",
                        "fn-metrics-adjusted-rand-score",
                        "fn-metrics-completeness-score",
                        "fn-metrics-confusion-matrix",
                        "fn-metrics-entropy",
                        "fn-metrics-f1-score",
                        "fn-metrics-fowlkes-mallows-score",
                        "fn-metrics-homogeneity-completeness-v-measure",
                        "fn-metrics-homogeneity-score",
                        "fn-metrics-kl-divergence",
                        "fn-metrics-log-loss",
                        "fn-metrics-mean-absolute-error",
                        "fn-metrics-mean-squared-error",
                        "fn-metrics-mutual-info-score",
                        "fn-metrics-precision-recall-curve",
                        "fn-metrics-precision-score",
                        "fn-metrics-r2-score",
                        "fn-metrics-rand-score",
                        "fn-metrics-recall-score",
                        "fn-metrics-roc-auc-score",
                        "fn-metrics-root-mean-squared-error",
                        "fn-metrics-silhouette-samples",
                        "fn-metrics-silhouette-score",
                        "fn-metrics-trustworthiness",
                        "fn-metrics-v-measure-score",),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "metrics.accuracy_score", "metrics.adjusted_rand_score",
            "metrics.entropy", "metrics.mutual_info_score",
            "metrics.homogeneity_score", "metrics.completeness_score",
            "metrics.v_measure_score", "metrics.r2_score",
            "metrics.silhouette_score", "metrics.silhouette_samples",
            "metrics.rand_score", "metrics.precision_score", "metrics.recall_score",
            "metrics.f1_score", "metrics.log_loss", "metrics.roc_auc_score",
            "metrics.confusion_matrix", "metrics.precision_recall_curve",
            "metrics.mean_squared_error", "metrics.mean_absolute_error",
            "metrics.root_mean_squared_error", "metrics.kl_divergence",
            "metrics.trustworthiness", "metrics.fowlkes_mallows_score",
        ),
        display="the label, classification, ranking, regression, r2, KL, silhouette and trustworthiness metrics",
        host_modules=(
            "metrics/host/metrics_oracle.mojo",
            "metrics/host/classification_oracle.mojo",
        ),
        exports=(
            "metrics_host_numeric_mode", "metrics_host_vendor",
            "metrics_host_column", "metrics_host_sabotage", "metrics_vendor",
            "metrics_numeric_mode", "accuracy_score", "adjusted_rand_score",
            "mutual_info_score", "homogeneity_score",
            "completeness_score", "v_measure_score", "r2_score",
            # silhouette: deleted (lane R2-FUN, 2026-12-05; no reader: the doors run the cluster table's two-phase form)
            # manifest sync (ne-fix-tests-b, 2026-11-07): registered in the binding source
            "homogeneity_completeness_v_measure",
            "umap_numeric_mode",
            "rand_score",  # roc_auc_score, precision_recall_curve: deleted (lane typed-core-L8 wave 4f)
            # mean_squared_error, mean_absolute_error, root_mean_squared_error: deleted (lane typed-core-L8 wave 4g;
            # the regression default table, core/metrics_entry_table.mojo)
            "log_loss", "confusion_matrix",  # precision_recall_fscore: deleted (lane FW-MS wave 6; the cluster table)
            "fowlkes_mallows_score",  # entropy, kl_divergence, trustworthiness: deleted (lane typed-core-L8 wave 4f; the cluster table)
            "accuracy_score_weighted", "r2_score_weighted",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            # lane host-surface-2 split the UMAP transform and spectral off this family
            "Ships: the metric functions (label, classification, ranking, regression, r2, KL, "
            "silhouette and trustworthiness)."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane metrics-split-1 (2026-11-28): the estimators' score() entries on
        # their own host binding, split from the metrics family's
        # (bindings/_mojolearn_score_host.mojo); it routes `_mojolearn_score`
        # on a CPU-only install and serves a device="cpu" estimator's score
        # beside a GPU set. The same four entries stay registered by the
        # metrics host binding for the metric functions (one body,
        # bindings/score_entries_host_pack.mojo), so the metrics spec above
        # keeps them; this binding also publishes the CPU R^2 table
        # (core/metrics_entry_table.mojo), which the metrics host no longer does.
        # No lane or class of its own: every estimator lane's score runs it.
        family="score",
        binding="_mojolearn_score_host",
        routes="_mojolearn_score",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the estimators' score R^2 and accuracy entries",
        host_modules=(
            "metrics/host/metrics_oracle.mojo",
            "metrics/host/r2_entry_host.mojo",
        ),
        exports=(
            "score_host_numeric_mode", "score_host_vendor",
            "score_host_column", "score_host_sabotage",
            "score_vendor", "score_numeric_mode",
            # lane SCR (wave 6): `accuracy_score(_weighted)` / `r2_score(_weighted)` left this binding (the scores
            # call its R^2 table, published at import with `metrics_r2_key`)
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the R^2 and accuracy entries every estimator's score() runs on the CPU."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-3 (2026-11-28): spectral clustering, spectral
        # embedding and the diffusion map on their own host binding, split
        # from the metrics family's (bindings/_mojolearn_spectral_host.mojo);
        # it routes `_mojolearn_spectral` on a CPU-only install.
        family="spectral",
        binding="_mojolearn_spectral_host",
        routes="_mojolearn_spectral",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("spectral", "spectral-precomputed",
                        "spectral-embedding",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "fn-spectral-embedding",
                        "spectral-embedding-fit-transform",
                        # lane sc-graph-1 (2026-11-28): DiffusionMap; RECORD OWED (the next release record)
                        "spectral-diffmap",
                        # lane sc-dpt-1 (2026-11-28): diffusion pseudotime; RECORD OWED (the next release record)
                        "spectral-dpt",
                        "spectral-fit-predict",),
        # SpectralClustering.predict (lane/saved-model-reference-gaps,
        # 2026-09-16, DEVIATION 2860): the Nystrom extension from a saved
        # `prediction_data=True` fit, through `spectral_predict` on this
        # binding, for both affinities the estimator accepts.
        inference_lanes=("spectral", "spectral-precomputed"),
        forest_kinds=(),
        classes=("SpectralClustering", "SpectralEmbedding", "manifold.spectral_embedding", "manifold.DiffusionMap",
                 "manifold.diffusion_pseudotime"),
        display="spectral clustering",
        host_modules=(
            "spectral/host/spectral_oracle.mojo",
            "spectral/host/spectral_predict_host.mojo",
            "cluster/host/kmeans_oracle.mojo",
            "core/knn_host_predict.mojo",
        ),
        exports=(
            "spectral_host_numeric_mode", "spectral_host_vendor",
            "spectral_host_column", "spectral_host_sabotage",
            "spectral_vendor", "spectral_numeric_mode",
            "spectral_native_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: spectral clustering, spectral embedding and the diffusion map, and the predict "
            "of a saved SpectralClustering."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-3 (2026-11-28): UMAP on its own host binding,
        # split from the metrics family's (bindings/_mojolearn_umap_host.mojo);
        # it routes `_mojolearn_umap` on a CPU-only install.
        family="umap",
        binding="_mojolearn_umap_host",
        routes="_mojolearn_umap",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("umap",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "umap-fit-transform",
                        # lane sc-leftovers-1 (2026-11-28): neighbors_graph and UMAP.graph_; RECORD OWED
                        "umap-neighbors-graph", "umap-neighbors-graph-ivf",
                        # lane sc-umap-graph-1 (2026-11-28): UMAP from a supplied graph; RECORD OWED
                        "umap-supplied-graph",),
        # UMAP.transform from a saved embedding (lane/inference-forecast-
        # umap-pca, 2026-09-15). Its answer depended on the query batch by the
        # transform's contract until lane/umap-batch-fix (2026-09-16) made all
        # four couplings per row, so the claim is now the GPU's bytes for a
        # row whatever else is asked with it; `inference_display` says so in
        # the README sentence.
        inference_lanes=("umap",),
        inference_display="UMAP transform of a saved embedding (the GPU's bytes for a row, whatever else is asked in the same batch)",
        forest_kinds=(),
        classes=("UMAP",),
        display="UMAP",
        host_modules=(
            "umap/host/umap_oracle.mojo",
            "umap/sparse_graph_cells.mojo",
            "umap/graph.mojo",
            "umap/curve.mojo",
            "umap/params.mojo",
            "core/knn_host_predict.mojo",
        ),
        exports=(
            "umap_host_numeric_mode", "umap_host_vendor",
            "umap_host_column", "umap_host_sabotage",
            "umap_vendor", "umap_numeric_mode",
            "umap_fit_transform", "umap_transform",
            "umap_fit_transform_ex",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the transform of a saved UMAP embedding, served on a CPU-only install from the "
            "UMAP host binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # Workstream E batch 2 (lane/cpu-training-e2, 2026-09-14): the
        # preprocessing family's host binding, the whole GPU binding's
        # surface (four entries) restated.
        family="preprocessing",
        binding="_mojolearn_preprocessing_host",
        routes="_mojolearn_preprocessing",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "standard-scaler", "minmax-scaler", "standard-scaler-no-mean",
            "standard-scaler-no-std", "minmax-scaler-clip",
            # lane verify-coverage-20261024: fit_transform's one-upload entries
            "scaler-fit-transform",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "psd-scaler",
                        "psd-scaler-minmax",
        ),
        # The scalers from a saved model (lane binding-split-2, 2026-11-28):
        # `standard_transform` and `minmax_transform` are this binding's; the
        # estimators host's copies are deleted.
        inference_lanes=(
            "standard-scaler", "standard-scaler-no-mean", "standard-scaler-no-std",
            "minmax-scaler", "minmax-scaler-clip",
        ),
        forest_kinds=(),
        classes=("StandardScaler", "MinMaxScaler"),
        display="the standard and min-max scalers",
        host_modules=("preprocessing/host/scaler_oracle.mojo",),
        exports=(
            "scaler_native_api_v1",
            "preprocessing_host_numeric_mode", "preprocessing_host_vendor",
            "preprocessing_host_column", "preprocessing_host_sabotage",
            "preprocessing_numeric_mode", "preprocessing_vendor",
            "standard_fit", "standard_transform", "minmax_fit", "minmax_transform",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the scaler fits, so the six scaler lanes can be checked on an installed CPU, "
            "and the transform of a saved StandardScaler or MinMaxScaler."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="tsa",
        binding="_mojolearn_tsa_host",
        routes="_mojolearn_tsa",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("holtwinters", "holtwinters-multiplicative", "kpss", "select-d",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "fn-kpss-test",
                        "fn-select-d",
                        "holtwinters-methods",
                        "psd-forecast-holtwinters",
                        "psd-holtwinters",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("ExponentialSmoothing", "kpss_test", "select_d"),
        display="Holt-Winters",
        host_modules=("holtwinters/host/hw_oracle.mojo", "tsa/checks/kpss_oracle.mojo",
                      "holtwinters/host/hw_predict.mojo", "holtwinters/holtwinters_host_predict_run.mojo",
                      "tsa/kpss_host_test_impl.mojo"),
        exports=(
            "tsa_host_numeric_mode", "tsa_host_vendor", "tsa_host_column",
            "tsa_host_sabotage",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: holtwinters_fit and the KPSS test (also used by the Python select_d controller), "
            "so the holtwinters, kpss and select-d lanes can be "
            "checked on an installed CPU. A saved ExponentialSmoothing still forecasts through the "
            "shipped forecast binding, which answers kpss_test from the same shared module "
            "(tsa/tsa_ops_host_inference.mojo), so the two binaries cannot drift."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="solver",
        binding="_mojolearn_solver_host",
        routes="_mojolearn_solver",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # The linkage left for its own `linkage` family below (lane
        # binding-split-1, 2026-11-28).
        training_lanes=("lasso", "elasticnet", "elasticnet-l2end-no-intercept", "x-lasso-short",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "elasticnet-score",
                        "lasso-score",),
        # Lasso and ElasticNet from a saved model (lane binding-split-2,
        # 2026-11-28): `cd_predict` is this binding's; the estimators host's
        # copy is deleted.
        inference_lanes=("lasso", "elasticnet", "elasticnet-l2end-no-intercept"),
        forest_kinds=(),
        classes=("Lasso", "ElasticNet"),
        display="lasso and elasticnet",
        host_modules=(
            "solver/host/cd_oracle.mojo", "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "solver_host_numeric_mode", "solver_host_vendor", "solver_host_column",
            "solver_host_sabotage", "solver_vendor", "cd_fit", "cd_predict",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the coordinate descent, so the lasso and elasticnet lanes can be checked on an "
            "installed CPU, and the predict of a saved Lasso or ElasticNet."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-1 (2026-11-28): single linkage's own host
        # binding, split from the solver family's (bindings/_mojolearn_linkage_host.mojo);
        # it routes `_mojolearn_linkage` on a CPU-only install. A saved
        # AgglomerativeClustering predicts through the density family's
        # `labeled_reference_predict`.
        family="linkage",
        binding="_mojolearn_linkage_host",
        routes="_mojolearn_linkage",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("agglomerative",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "agglomerative-fit-predict",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("AgglomerativeClustering",),
        display="agglomerative clustering",
        host_modules=(
            "hierarchy/checks/linkage_oracle.mojo",
        ),
        exports=(
            "linkage_host_numeric_mode", "linkage_host_vendor", "linkage_host_column",
            "linkage_host_sabotage", "linkage_vendor", "linkage_numeric_mode",
            "linkage_fit",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "hierarchy_solver_native_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the linkage, so the agglomerative lanes can be checked on an installed CPU."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="svm",
        binding="_mojolearn_svm_host",
        routes="_mojolearn_svm",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # The isolation forest left for its own `iforest` family below (lane
        # binding-split-1, 2026-11-28).
        training_lanes=("svc", "svc-linear", "svr", "svr-linear", "svc-poly",
                        # lane verify-coverage-20261024: gamma='scale' (scale_gamma_limbs)
                        "svc-gamma-scale",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "m-svr-gamma-scale-score",),
        inference_lanes=("svc", "svc-linear", "svc-poly", "svr", "svr-linear"),
        forest_kinds=(),
        classes=("SVC", "SVR"),
        display="SVC",
        host_modules=(
            "svm/host/smo_oracle.mojo", "svm/host/svc_proba.mojo", "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "svr_native_api_v1",
            "svm_host_numeric_mode", "svm_host_vendor", "svm_host_column",
            "svm_host_sabotage", "svm_vendor", "svm_numeric_mode", "svc_fit",
            "svc_predict", "svr_fit", "svr_predict",
            "svc_pair_epilogue", "svc_platt_train", "svc_splitmix_perm",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "scale_gamma_limbs", "py2mojo_linear_flags", "svc_ovo_layout",
            "svc_dual_gemv",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "svm_binary_api_v1",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: predicts on a CPU from saved SVC and SVR models, five inference lanes."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-1 (2026-11-28): IsolationForest's own host
        # binding, split from the svm family's (bindings/_mojolearn_iforest_host.mojo);
        # it routes `_mojolearn_iforest` on a CPU-only install.
        family="iforest",
        binding="_mojolearn_iforest_host",
        routes="_mojolearn_iforest",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("iforest", "iforest-tuned",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "iforest-decision-function",
                        "iforest-fit-predict",),
        # The neighbors and density inference lane (2026-09-15): a saved
        # IsolationForest scores through the native iforest entry
        # (core/iforest_entry.mojo), the GPU image's contract.
        inference_lanes=("iforest", "iforest-tuned"),
        forest_kinds=(),
        classes=("IsolationForest",),
        display="the isolation forest",
        host_modules=(
            "isolation_forest/checks/if_oracle.mojo",
            "isolation_forest/impl/rng/xorwow.mojo",
        ),
        exports=(
            "iforest_host_numeric_mode", "iforest_host_vendor", "iforest_host_column",
            "iforest_host_sabotage", "iforest_vendor", "iforest_numeric_mode",
            # lane perf-trees-misc (2026-11-05): the resident host forest
            "iforest_resident_release",
            # lane fix-iforest-save-device-forest (2026-11-13): the saved forest out and in;
            # round 4 of lane ma-pub-trees (2026-11-21) moved both onto IF_OP_EXPORT /
            # IF_OP_FOREST_RUN of the native iforest entry (core/iforest_entry.mojo).
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the isolation forest fit, and predicts on a CPU from a saved isolation forest, "
            "two inference lanes."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane binding-split-e-1 (2026-11-28): DARTRegressor and DARTClassifier's own
        # host binding, split from the trees expansion lane's x_trees family
        # (bindings/_mojolearn_dart_host.mojo: the DART entry and the DART member entry);
        # it routes `_mojolearn_dart` on a CPU-only install. The DART lanes, classes and
        # host modules below were the x_trees family's (bindings/mojolearn/_surface_trees.py).
        family="dart",
        binding="_mojolearn_dart_host",
        routes="_mojolearn_dart",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("trees-dart-reg", "trees-dart-clf", "trees-dart-options",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "m-dart-score",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("DARTRegressor", "DARTClassifier"),
        display="the DART boosted trees",
        host_modules=("xtrees/dart_units.mojo", "xtrees/dart_host.mojo"),
        exports=(
            "dart_host_numeric_mode", "dart_host_vendor", "dart_host_column", "dart_host_sabotage",
            "dart_numeric_mode", "dart_vendor",
        ),
        gate="tools/algos_lane_check.sh",
        wheel_note=("Ships: the DART boosting round and predict on a CPU, so the DART lanes can be checked "
                    "on an installed CPU."),
        ships_in_wheel=True,
    ),
    dict(
        family="trees",
        binding="_mojolearn_trees_host",
        routes="_mojolearn_trees",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("et-clf", "et-reg", "et-clf-entropy-bestfirst", "et-reg-bootstrap-parallel",
                        "et-clf-weighted", "et-reg-weighted",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "et-clf-methods",
                        "m-et-reg-methods",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("ExtraTreesClassifier", "ExtraTreesRegressor"),
        display="the Extra Trees classifier and regressor",
        host_modules=(
            "extratrees/estimator.mojo", "extratrees/checks/pcg_rng.mojo",
            "ensemble/forest_host_predict.mojo", "ensemble/forest_host_groves.mojo",
        ),
        exports=(
            "trees_host_numeric_mode", "trees_host_vendor", "trees_host_column",
            "trees_host_sabotage", "trees_vendor", "trees_numeric_mode",
            "et_classifier_fit", "et_classifier_fit_export",
            "et_regressor_fit", "et_regressor_fit_export",
            "forest_export", "forest_export_legacy", "forest_export_release",
            # the weighted fits (sample_weight; lanes sk-kernels / sk-final)
            "forest_prepare_gpu", "forest_predict_resident_reuse_gpu",
            "forest_release_gpu",
            "forest_strict_prepare", "forest_strict_predict", "forest_strict_release",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the Extra Trees fit, including the best-first growth and the shard offsets, so "
            "the five Extra Trees lanes can be checked on an installed CPU. Saved models still "
            "predict through the shipped forest binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # Workstream E batch 3 (2026-09-14): the RandomForest family's host
        # binding. It routes `_mojolearn_rf` on a CPU-only install with the
        # GPU binding's fit, export and predict names; the class-weighted and
        # shard fits and the GPU engines stay absent and refuse by name. Not
        # the forest host binding: that one is loaded by path under its own
        # names, and `_backend` must not route `_mojolearn_rf` to it.
        family="rf",
        binding="_mojolearn_rf_host",
        routes="_mojolearn_rf",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "rf-clf", "rf-reg", "rf-clf-entropy-log2-noboot", "rf-clf-balanced-parallel",
            "rf-reg-poisson", "rf-reg-gamma-ig", "rf-score-weighted",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "m-rf-methods",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("RandomForestClassifier", "RandomForestRegressor"),
        display="the random forest classifier and regressor",
        host_modules=(
            "ensemble/host/rf_oracle.mojo", "ensemble/forest_host_predict.mojo",
            "ensemble/forest_host_groves.mojo",
        ),
        exports=(
            "rf_host_numeric_mode", "rf_host_vendor", "rf_host_column",
            "rf_host_sabotage", "rf_vendor", "rf_numeric_mode",
            "rf_classifier_fit_export",
            "rf_regressor_fit_export",
            "forest_export", "forest_export_legacy", "forest_export_release",
            "rf_predict_proba", "rf_predict_reg",
            "rf_classifier_fit_weighted", "rf_classifier_fit_weighted_export",
            "rf_regressor_fit_weighted_export",
            "rf_classifier_fit_shard",
            "forest_prepare_gpu", "forest_predict_resident_reuse_gpu", "forest_release_gpu",
            "forest_strict_prepare", "forest_strict_predict", "forest_strict_release",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the random forest fit, the four criteria and the class-weighted bootstrap, so "
            "the eight random forest lanes can be checked on an installed CPU. Saved models still "
            "predict through the shipped forest binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # Workstream E, the gp host lane (2026-09-14): the Gaussian process
        # family's host binding. It routes `_mojolearn_gp` on a CPU-only
        # install with the GPU binding's gpr_fit and gpr_predict and the
        # Cholesky door workstream D put on the same binding
        # (cholesky_factor, cholesky_solve, cholesky_profile_jitter). The
        # cholesky lane, which the 136-lane record predated, is covered since
        # lane/cpu-training-d-estimators (2026-09-15) against the 166-lane
        # record. gp_parallel_available stays absent, so the ordered
        # multi-GPU driver refuses by name. Since
        # lane/inference-embedding-ivf-cholesky (2026-09-15) the cholesky
        # lane and the Cholesky class are the linalg family's: a CPU-only
        # install binds Cholesky to `_mojolearn_linalg`, which ships. This
        # binding still exports the three door names for its own GP.
        family="gp",
        binding="_mojolearn_gp_host",
        routes="_mojolearn_gp",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # GaussianProcessClassifier joined on
        # lane/gaussian-process-classifier (2026-09-15): gpc_fit and
        # gpc_predict under the GPU binding's contract.
        training_lanes=("gp", "gp-matern12", "gp-matern32", "gp-matern52-ard", "gp-normalize-y",
                        "gpc", "gpc-multiclass", "gp-sample-y", "gp-sample-y-normalize",
                        "gp-optimize", "gp-optimize-restarts",
                        # lane/verify-coverage-audit (2026-10-21): the likelihood at a caller's theta
                        "gp-lml-theta",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "gp-score",
                        "gpc-methods",
                        "psd-gpc",
                        # lane untangle-1 (2026-11-29): the fingerprint kernels' GP lane of chem-graph-2
                        # (tools/identity_lanes/coverage.py); RECORD OWED
                        "gp-fingerprint",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("GaussianProcessRegressor", "GaussianProcessClassifier"),
        display="the Gaussian process regressor and classifier",
        host_modules=(
            "gaussian_process/host/gpr_oracle.mojo",
            "gaussian_process/host/gpr_grad_oracle.mojo",
            "gaussian_process/host/gp_theta.mojo",
            "gaussian_process/gp_optim_items.mojo",
            "gaussian_process/host/gpc_oracle.mojo",
            "gaussian_process/host/gpc_steps.mojo",
            "cholesky/host/chol_oracle.mojo",
            "gemm/host/gemm_oracle.mojo",
            "gaussian_process/unnorm.mojo",
            "gaussian_process/host/gp_host_entries.mojo",
            "gaussian_process/host/gp_host_fit_entries.mojo",
        ),
        exports=(
            "gp_host_numeric_mode", "gp_host_vendor", "gp_host_column",
            "gp_host_sabotage", "gp_vendor", "gp_numeric_mode", "gp_native_api_v1",
            "gpr_fit", "gpr_predict", "gpr_sample_y", "gpr_lml_grad", "gp_theta_params", "gpr_predict_cov",
            "gpc_fit", "gpc_predict", "gpr_optimize",
            # lane typed-core-L8 wave 4f: cholesky_profile_jitter / cholesky_factor / cholesky_solve deleted (the
            # Cholesky door runs GP_CHOL_* of gp_native_api_v1).
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the Gaussian process fit, the log marginal likelihood gradient and the "
            "posterior draws, so the nine GP lanes can be checked on an installed CPU. Saved "
            "models still predict through the shipped gp_infer binding, which carries no fit."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # CPU training for the workstream D estimators
        # (lane/cpu-training-d-estimators, 2026-09-15): the kernel methods
        # family's host binding. It routes `_mojolearn_kernel_methods` on a
        # CPU-only install with the GPU binding's fit, predict and transform
        # names for KernelRidge, Nystroem and RBFSampler at the linear and
        # rbf kernels and now polynomial, sigmoid and Laplacian;
        # kernel_methods_rows_parallel_available stays absent,
        # so cooperative kernel-method drivers refuse by name. The RBF sampler
        # transform splits whole rows in Python and uses the ordinary host
        # transform per shard; its non-cooperative CPU route is declared here.
        family="kernel_methods",
        binding="_mojolearn_kernel_methods_host",
        routes="_mojolearn_kernel_methods",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("rbf-sampler", "kernel-ridge", "nystroem",
                        "kernel-ridge-poly", "kernel-ridge-sigmoid", "kernel-ridge-laplacian", "nystroem-poly", "nystroem-sigmoid", "nystroem-laplacian",
                        "kernel-ridge-wide",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "kernel-ridge-laplacian-fit-transform",
                        "kernel-ridge-score",
                        "rbf-sampler-fit-transform",),
        # The three kernel methods from a saved model (lane binding-split-2,
        # 2026-11-28): `kernel_ridge_predict`, `nystroem_transform` and
        # `rbf_sampler_transform` are this binding's; the estimators host's
        # copies are deleted.
        inference_lanes=(
            "kernel-ridge", "nystroem", "rbf-sampler",
            "kernel-ridge-poly", "kernel-ridge-sigmoid", "kernel-ridge-laplacian",
            "nystroem-poly", "nystroem-sigmoid", "nystroem-laplacian",
        ),
        forest_kinds=(),
        classes=("KernelRidge", "Nystroem", "RBFSampler"),
        display="kernel ridge, the Nystroem approximation and random Fourier features",
        host_modules=(
            "kernel_methods/host/km_host_oracle.mojo",
            "kernel_methods/checks/random_features.mojo",
            "cholesky/host/chol_oracle.mojo",
            "decomposition/host/pca_oracle.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "kernel_methods_host_numeric_mode", "kernel_methods_host_vendor",
            "kernel_methods_host_column", "kernel_methods_host_sabotage",
            "kernel_methods_vendor", "kernel_methods_numeric_mode",
            "kernel_ridge_fit", "kernel_ridge_predict", "nystroem_fit",
            "nystroem_transform", "rbf_sampler_fit", "rbf_sampler_transform",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "scale_gamma_limbs", "py2mojo_linear_flags",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "kernel_methods_api_v1",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the kernel ridge, Nystroem and random Fourier feature fits, plus the "
            "logical row-sharded Fourier transform, and the predict and transform of the saved "
            "models. Its parallel lane remains pending reference qualification."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # CPU training for the workstream D estimators
        # (lane/cpu-training-d-estimators, 2026-09-15): the Gaussian mixture
        # family's host binding. It routes `_mojolearn_mixture` on a CPU-only
        # install with the GPU binding's fit and scoring names;
        # gmm_parallel_available stays absent, so the multi-GPU driver
        # refuses by name.
        family="mixture",
        binding="_mojolearn_mixture_host",
        routes="_mojolearn_mixture",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("gmm", "gmm-random-init", "gmm-sample", "gmm-random-init-sample",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "gmm-fit-predict",
                        "gmm-methods",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("GaussianMixture",),
        display="the Gaussian mixture",
        host_modules=(
            "mixture/host/gmm_host_oracle.mojo",
            "cluster/host/kmeans_oracle.mojo",
            "cholesky/host/chol_oracle.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "mixture_host_numeric_mode", "mixture_host_vendor",
            "mixture_host_column", "mixture_host_sabotage",
            "mixture_vendor", "mixture_numeric_mode",
            # the typed transport the mixture door calls for fit, scoring and
            # sample (lane thin-unpack-mixture-cluster; the Python gmm_fit and
            # scoring entries were deleted by lane/round2-fixes, gmm_sample by
            # lane typed-core-L4 wave 5b)
            "mixture_native_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the EM fit and its two starts, so the four Gaussian mixture lanes can be "
            "checked on an installed CPU. Saved models still score, predict and sample through the "
            "shipped mixture_infer binding, which shares this family's scoring source and carries "
            "no fit."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # The neighbors and density inference lane (2026-09-15): the
        # INFERENCE-ONLY mixture binding a wheel ships. It registers the typed
        # scoring and sampling transport (mixture/host/gmm_native_infer_host.mojo,
        # the reference binding's scoring and sampling body), and no fit, so
        # gmmh_fit and the starts are not compiled in; the neural family's
        # pattern. `routes` stays None (the reference binding keeps the
        # route); a saved model is served through `mojolearn.host_model`,
        # whose host class binds this file, as lane/inference-linear-svm
        # serves the scalers through the estimators binding.
        family="mixture_infer",
        binding="_mojolearn_mixture_infer_host",
        routes=None,
        loaded_by="bindings/mojolearn/_classical_host.py (mojolearn.host_model)",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=("gmm", "gmm-random-init", "gmm-sample", "gmm-random-init-sample"),
        forest_kinds=(),
        classes=("GaussianMixture",),
        display="the Gaussian mixture's scores, probabilities, labels and samples",
        host_modules=(
            "mixture/host/gmm_native_host_score.mojo",
            "mixture/host/gmm_native_infer_host.mojo",
            "mixture/host/gmm_host_oracle.mojo",
            "mixture/checks/sample.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "mixture_infer_host_numeric_mode", "mixture_infer_host_vendor",
            "mixture_infer_host_column", "mixture_infer_host_sabotage",
            "mixture_vendor", "mixture_numeric_mode",
            # the typed transport the mixture door scores and samples a saved model through
            "mixture_native_api_v1",
        ),
        gate="tools/classical_host_gate.py",
        wheel_note=(
            "Ships: inference-only binding. The mixture family's fit stays a source reference build; "
            "the scoring and sampling bodies are shared through mixture/host/gmm_native_host_score.mojo "
            "and carry no fit symbol."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # CPU training for the workstream D estimators
        # (lane/cpu-training-d-estimators, 2026-09-15): the HDBSCAN family's
        # host binding. It routes `_mojolearn_hdbscan` on a CPU-only install
        # with the GPU binding's fit name; hdbscan_rows_parallel_available
        # stays absent, so the multi-GPU driver refuses by name.
        family="hdbscan",
        binding="_mojolearn_hdbscan_host",
        routes="_mojolearn_hdbscan",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("hdbscan", "hdbscan-leaf",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "hdbscan-fit-predict",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("HDBSCAN",),
        display="HDBSCAN",
        host_modules=(
            "hdbscan/host/hdbscan_host_oracle.mojo",
            "core/knn_host_predict.mojo",
            "hierarchy/checks/linkage_oracle.mojo",
            "hdbscan/impl/detail/condense.mojo",
            "hdbscan/impl/detail/extract.mojo",
            "hdbscan/impl/detail/utils.mojo",
            "hdbscan/impl/condensed_hierarchy.mojo",
        ),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "hdbscan_fit_native_api_v1", "hdbscan_query_native_api_v1",
            "hdbscan_host_numeric_mode", "hdbscan_host_vendor",
            "hdbscan_host_column", "hdbscan_host_sabotage",
            "hdbscan_vendor", "hdbscan_numeric_mode", "hdbscan_fit",
            "hdbscan_membership_vector",
            "hdbscan_all_points_membership_vectors",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the Boruvka rounds, the condensed tree and the extraction, so the two HDBSCAN "
            "lanes can be checked on an installed CPU. Saved models still answer "
            "approximate_predict and the membership vectors through the shipped hdbscan_infer "
            "binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # The neighbors and density inference lane (2026-09-15): the
        # INFERENCE-ONLY gp binding a wheel ships, gpr_predict from a saved
        # model (bindings/gp_host_predict_pack.mojo, the function the reference
        # binding registers) and no fit, log marginal likelihood or Cholesky
        # door. normalize_y's scale-back is host Python. Loaded like
        # mixture_infer.
        family="gp_infer",
        binding="_mojolearn_gp_infer_host",
        routes=None,
        loaded_by="bindings/mojolearn/_classical_host.py (mojolearn.host_model)",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=("gp", "gp-matern12", "gp-matern32", "gp-matern52-ard", "gp-normalize-y",
                         "gpc", "gpc-multiclass"),
        forest_kinds=(),
        classes=("GaussianProcessRegressor", "GaussianProcessClassifier"),
        display="the Gaussian process regressor's predictive mean and std, normalized targets included, and the Gaussian process classifier's labels and probabilities",
        host_modules=(
            "bindings/gp_host_predict_pack.mojo",
            "gaussian_process/host/gp_host_entries.mojo",
            "gaussian_process/host/gpr_oracle.mojo",
            "gaussian_process/host/gpc_oracle.mojo",
            "gaussian_process/host/gpc_steps.mojo",
        ),
        exports=(
            "gp_infer_host_numeric_mode", "gp_infer_host_vendor",
            "gp_infer_host_column", "gp_infer_host_sabotage",
            "gp_vendor", "gp_numeric_mode", "gpr_predict", "gpc_predict", "gp_native_api_v1",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
        ),
        gate="tools/classical_host_gate.py",
        wheel_note=(
            "Ships: inference-only binding for saved GaussianProcessRegressor and "
            "GaussianProcessClassifier models; the gp family's fit and optimizer do not ship."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # The neighbors and density inference lane (2026-09-15): the
        # INFERENCE-ONLY hdbscan binding a wheel ships, approximate_predict,
        # membership_vector and all_points_membership_vectors from a saved
        # model (bindings/hdbscan_host_predict_pack.mojo, the same functions the
        # reference binding registers) and no fit, prediction data
        # generation or tree building. Loaded like mixture_infer.
        family="hdbscan_infer",
        binding="_mojolearn_hdbscan_infer_host",
        routes=None,
        loaded_by="bindings/mojolearn/_classical_host.py (mojolearn.host_model)",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=("hdbscan", "hdbscan-leaf"),
        forest_kinds=(),
        classes=(
            "hdbscan.approximate_predict", "hdbscan.membership_vector",
            "hdbscan.all_points_membership_vectors",
        ),
        display="HDBSCAN's approximate_predict, membership_vector and all_points_membership_vectors",
        host_modules=(
            "bindings/hdbscan_host_predict_pack.mojo",
            "hdbscan/host/hdbscan_host_oracle.mojo",
        ),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "hdbscan_query_native_api_v1",
            "hdbscan_infer_host_numeric_mode", "hdbscan_infer_host_vendor",
            "hdbscan_infer_host_column", "hdbscan_infer_host_sabotage",
            "hdbscan_vendor", "hdbscan_numeric_mode",
            "hdbscan_membership_vector", "hdbscan_all_points_membership_vectors",
        ),
        gate="tools/classical_host_gate.py",
        wheel_note=(
            "Ships: inference-only binding for approximate_predict, membership_vector and "
            "all_points_membership_vectors over a saved model; carries no fit."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # Workstream E batch 3 (2026-09-14): the GradientBoosting family's
        # host binding. It routes `_mojolearn_gbdt` on a CPU-only install
        # with the GPU binding's fit, predict, model-dim and sigmoid names;
        # gbdt_fit refuses by name every value outside the declared GBDT
        # configurations. The classifier adapter's binary probability and
        # class transforms and the multi-dimensional predict are exported
        # since 2026-09-15 (lane/cpu-training-gbdt-losses);
        # gbdt_fit_ordered_rmse and gbdt_fit_two_level_feature_freq train the
        # gbdt-ordered-rmse and gbdt-feature-freq lanes, gbdt_fit's
        # use_pointwise_searcher arm the gbdt-pointwise-l2-bayesian-eval lane
        # and its one-hot categorical columns the gbdt-categorical-ctr lane
        # (lane/cpu-training-gbdt-ordered, 2026-09-15).
        # Not the forest host binding: that one is loaded by path under its
        # own names and takes the model as flat arrays.
        family="gbdt",
        binding="_mojolearn_gbdt_host",
        routes="_mojolearn_gbdt",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "gbdt-symmetric", "gbdt-rmse", "gbdt-depthwise", "gbdt-lossguide", "cross-val",
            "gbdt-nan-modes", "gbdt-adapter-clf", "gbdt-adapter-reg",
            "gbdt-parametric-losses", "gbdt-exact-mae",
            "gbdt-lossguide-newtoncosine", "gbdt-multiclass", "gbdt-onevsall", "gbdt-multiclass-defaults",
            # lane/fix-cpu-column2 (2026-10-03): the CPU column trains the
            # off-grid class weights (WeightsCpu, gbdt_oracle_multiclass.mojo)
            "gbdt-class-weights", "gbdt-multiclass-offgrid",
            "gbdt-ordered-rmse", "gbdt-feature-freq",
            "gbdt-pointwise-l2-bayesian-eval", "gbdt-categorical-ctr",
            "gbdt-adapter-score-weighted",
            "gbdt-query-rmse", "gbdt-pair-logit", "gbdt-yeti-rank", "gbdt-ranking-defaults",
            # Native route declared by the uncompiled ranking draft. The
            # existing HOST_SABOTAGE arm reaches its grouped leaf estimator.
            "gbdt-query-rmse-pointwise", "gbdt-pair-logit-pointwise", "gbdt-yeti-rank-pointwise",
            # lane/catboost-parity (2026-09-19): the non-default border
            # types run the device fit's own host function
            # (`select_borders`) on the CPU column
            "gbdt-border-types",
            # lane/catboost-parity: Ordered boosting through
            # gbdt/host/gbdt_oracle_ordered.mojo::gbdt_ordered_host_fit
            "gbdt-ordered", "gbdt-ordered-bayesian-noise",
            # perf/gbdt-host-one-border (2026-09-22): one-border columns,
            # the binary histograms of both searchers
            "gbdt-binary-columns",
            # lane/catboost-parity: the MAE / Quantile / MAPE starting point
            # (`gbdt/metrics/sample_quantile.mojo`, shared host code)
            "gbdt-bfa-quantile",
            # lane/catboost-parity: the SymmetricTree defaults, the Bayesian
            # bootstrap and score noise through gbdt_oracle.mojo::gbdt_host_fit
            "gbdt-catboost-defaults",
            # lane/close-no-cpu-path-gbdt (2026-09-20): an eval set, the
            # overfitting detector and `use_best_model` on the PLAIN
            # SymmetricTree Logloss fit, through
            # gbdt/host/gbdt_oracle_eval.mojo. GPU COLUMN OWED: this lane is
            # new here and no committed GPU record hashes it yet, so its
            # cells read OWED against the three columns until the next
            # coordinated record takes it.
            "gbdt-symmetric-eval",
            # lane/gbdt-cpu-default-parity (2026-09-20): the bootstraps and
            # the score noise as options of gbdt_oracle_rmse.mojo and
            # gbdt_oracle_depthwise.mojo, and RMSE on the non-symmetric driver
            "gbdt-stochastic-arms",
            # lane pv-verify-gbdt-cat (2026-11-22): RMSE, the bootstraps,
            # the score noise and Ordered on CTR and one-hot columns
            # (gbdt_oracle.mojo::gbdt_host_boost through gbdt_oracle_ctr.mojo
            # and the one-hot arm; gbdt_oracle_ordered.mojo)
            "gbdt-cat-rmse", "gbdt-cat-bootstrap", "gbdt-cat-noise", "gbdt-cat-ordered",
            # lane verify-gbdt-rank (2026-11-22): the ranking losses' bootstraps,
            # noise, leaves, pointwise scores and explicit weighted pairs
            "gbdt-rank-bootstrap", "gbdt-rank-leaves", "gbdt-rank-pointwise-arms", "gbdt-rank-pairs",
            "gbdt-lambdarank", "gbdt-rank-xendcg", "gbdt-query-softmax", "gbdt-rank-categorical-eval", "gbdt-rank-grouped-ctr",
            # lane gbdt-gaps (2026-11-23): sample weights and eval sets
            "gbdt-weighted-symmetric", "gbdt-weighted-nonsym", "gbdt-weighted-rank", "gbdt-eval-gaps",
            # lane gbdt-cpu-rest (2026-11-23): the rest of the CPU gaps
            "gbdt-weighted-rest", "gbdt-weighted-special", "gbdt-shape-gaps",
            "gbdt-rest-gaps",
            # lane gbdt-rest-3 (2026-11-23): the pointwise searcher's arms
            "gbdt-pointwise-arms",
            # lane gbdt-ordered-weights (2026-11-23)
            "gbdt-ordered-weights",
            # lane gbdt-cpu-rest-4-ns (2026-11-23)
            "gbdt-nonsym-rest",
            # lane gbdt-cpu-rest-4-pwl (2026-11-23): the rest of the
            # pointwise searcher (gbdt_oracle_pointwise.mojo)
            "gbdt-pointwise-rest",
            # lane gbdt-cpu-rest-4-sym (2026-11-23): the greedy SymmetricTree
            # scores, leaves and starts and the Ordered boost_from_average
            "gbdt-symmetric-rest",
            # lane gbdt-cpu-rest-4-cat (2026-11-23): categorical columns on
            # the symmetric pointwise losses and the multiclass family
            "gbdt-cat-rest",
            # lane gbdt-cpu-rest-4-cat-ns (2026-11-23): Depthwise and
            # Lossguide over CTR and one-hot columns
            # (gbdt_oracle_depthwise.mojo::gbdt_ctr_host_fit_non_symmetric)
            "gbdt-cat-nonsym",
            # lane gbdt-cpu-rest-4-tail (2026-11-23): the multi-output
            # losses' leaf walk (gbdt_oracle_multiclass.mojo _estimate_multi)
            "gbdt-multi-walk",
            # lane gbdt-cpu-rest-4-simple (2026-11-23): the Simple leaf
            # estimator, the searcher's own leaves (gbdt_oracle.mojo
            # gbdt_host_boost, gbdt_oracle_losses.mojo gbdt_losses_host_fit)
            "gbdt-simple-leaves",
            # lane gbdt-pw-multiclass (2026-11-23): MultiClass and
            # MultiClassOneVsAll on the pointwise searcher
            # (gbdt_oracle_multiclass.mojo gbdt_multi_host_fit
            # use_pointwise_searcher, gbdt_oracle_ordered.mojo
            # _plain_dims_candidates)
            "gbdt-pointwise-multiclass",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "m-gbdt-readbacks",
                        "psd-cross-val",
                        # lane untangle-1 (2026-11-29): the split-constraint lanes of gbdt-constraints-4/-5
                        # (tools/identity_lanes/gbdt_constraints.py; GPU image and CPU column); RECORD OWED
                        "gbdt-monotone", "gbdt-interaction", "gbdt-reg-alpha", "gbdt-max-delta-step",
                        "gbdt-scale-pos-weight",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "GradientBoosting", "GradientBoostingClassifier", "GradientBoostingRegressor",
            "model_selection.cross_val_score", "OrderedRMSE", "ExperimentalTwoLevelFeatureFreq",
        ),
        display="gradient boosting on symmetric trees with the pointwise, multiclass, QueryRMSE, PairLogit and YetiRank losses, either NaN mode and the classifier and regressor adapters, and on depthwise and lossguide trees with the Logloss loss; one-hot categorical columns, the pointwise searcher with L2 scores, the Bayesian bootstrap and an eval set, an eval set with the overfitting detector and use_best_model on the Plain symmetric Logloss fit, OrderedRMSE and the two-level FeatureFreq estimator",
        host_modules=(
            "gbdt/host/gbdt_oracle.mojo", "gbdt/host/gbdt_oracle_rmse.mojo",
            "gbdt/host/gbdt_oracle_depthwise.mojo", "gbdt/host/gbdt_oracle_lossguide.mojo",
            "gbdt/host/gbdt_oracle_losses.mojo", "gbdt/host/gbdt_oracle_multiclass.mojo",
            "gbdt/host/gbdt_oracle_ordered.mojo", "gbdt/host/gbdt_oracle_feature_freq.mojo",
            "gbdt/host/gbdt_oracle_pointwise.mojo", "gbdt/host/gbdt_oracle_onehot.mojo",
            "gbdt/host/gbdt_oracle_pointwise_rank.mojo",
            # lane/close-no-cpu-path-gbdt: the held-out cursor, curve,
            # detector and shrink of the Plain SymmetricTree Logloss fit
            "gbdt/host/gbdt_oracle_eval.mojo",
            "gbdt/overfitting_detector/overfitting_detector.mojo",
            "gbdt/host/gbdt_oracle_query.mojo", "gbdt/host/gbdt_oracle_pair.mojo",
            "gbdt/data/pairs.mojo",
            "gbdt/host/gbdt_oracle_yeti.mojo", "gbdt/data/yeti_rank_tasks.mojo",
            # lane/catboost-parity: the Ordered plan and the quantile
            # constant, host code the device fit calls too
            "gbdt/data/ordered_plan.mojo", "gbdt/metrics/sample_quantile.mojo",
            "gbdt/gbdt_host_predict.mojo",
        ),
        exports=(
            "gbdt_host_numeric_mode", "gbdt_host_vendor", "gbdt_host_column",
            "gbdt_host_sabotage", "gbdt_vendor", "gbdt_numeric_mode",
            "gbdt_mode_policy_mask",
            "gbdt_fit", "gbdt_model_dim",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            # COUNTED, not carried forward: this said "twenty-one" while the
            # family declared 26 training lanes (lane/close-no-cpu-path-gbdt,
            # 2026-09-20). len(family("gbdt")["training_lanes"]) is the number.
            "Ships: the boosting fit, which is twenty-seven declared training lanes, the largest block of "
            "checkable surface any one binding holds. Saved models still predict through the "
            "shipped forest binding. CPU training covers every combination the device trains, and "
            "refuses what the device refuses in the device's words. At about 1.4 MB it is the largest "
            "host binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # The mlp lane (lane/cpu-training-mlp, 2026-09-14): the training
        # family's host binding. It routes `_mojolearn_training` on a
        # CPU-only install with the GPU binding's optimizer_step, ce_loss and
        # the three small MLP operations (SmallMLPTrainer's, removed
        # 2026-12-01), so the optimizers and cross_entropy run unchanged;
        # lane/cpu-training-misc batch 3 (2026-09-15) adds clip_grad_norm,
        # accumulate, accumulation_is_aligned and the embedding, RMSNorm and
        # linear forward and backward; lane/cpu-training-samba (2026-09-15)
        # adds neural_rng (core/philox_neural.mojo's kernel compiled for the
        # host column, core/host_column.mojo), the last
        # operation SambaStack reaches that was missing, so the samba lanes
        # train on the CPU through this family with the mamba and
        # transformer families' blocks. The multi-GPU probes stay absent and
        # refuse by name.
        family="training",
        binding="_mojolearn_training_host",
        routes="_mojolearn_training",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("optim-owner-lifecycle", "optim-io-capability", "optim-sgd", "optim-adam-clip", "optim-maximize", "cross-entropy-arms", "training-primitives", "ordered-gradient-sum",
                        # lane/laneless-public-classes (2026-09-19)
                        "grad-accumulation",
                        # lane verify-coverage-owed (2026-10-21): chunked_lm_head_loss,
                        # mlp_inference_sessions
                        "training-chunked-lm-head", "training-mlp-sessions",
                        # lane verify-coverage-20261024: residual_dropout and its backward,
                        # vendor_used and the numeric helpers the 2026-10-23 audit found
                        # no lane for (tools/identity_lanes/public_gap_methods.py)
                        "public-residual-dropout", "public-numeric-metadata",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "fn-catboost-auto-learning-rate",
                        "fn-training-accumulate-grads",
                        "fn-training-chunked-lm-head-loss",
                        "fn-training-clip-grad-norm",
                        "fn-training-cross-entropy",
                        "fn-training-embedding-backward",
                        "fn-training-embedding-forward",
                        "fn-training-linear-backward",
                        "fn-training-linear-forward",
                        "fn-training-mlp-inference-sessions",
                        "fn-training-residual-dropout",
                        "fn-training-residual-dropout-backward",
                        "fn-training-rms-norm-backward",
                        "fn-training-rms-norm-forward",
                        "nn-tr-optim-state",),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "SGD", "Adam", "AdamW", "cross_entropy", "clip_grad_norm_",
            "accumulate_grads", "embedding_forward", "embedding_backward", "rms_norm_forward",
            "rms_norm_backward", "linear_forward", "linear_backward", "training.Generator",
            "chunked_lm_head_loss",
        ),
        display="the optimizers, the gradient clip, the cross-entropy loss, the training primitives and the neural random stream",
        host_modules=(
            "training/host/mlp_oracle.mojo",
            "training/checks/loss_oracle.mojo",
            "training/checks/optimizer_oracle.mojo",
            "training/host/samba_ops_oracle.mojo",
            # lane/exposure-leftovers (2026-09-23): the chunked LM head v2
            "training/checks/chunked_lm_head_oracle.mojo",
            # lane mamba-one-body (2026-12-03): the device RNG source itself on
            # the CPU context (core/host_column.mojo), no generated copy
            "core/philox_neural.mojo",
            "core/philox.mojo",
            "core/host_column.mojo",
            "embedding/checks/embedding_oracle.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "optimizer_native_api_v1",
            # Native C-entry registrations are part of the exported ABI too.
            "optimizer_resident_open", "optimizer_resident_close",
            "training_host_numeric_mode", "training_host_vendor",
            "training_host_column", "training_host_sabotage",
            "training_numeric_mode", "training_vendor", "optimizer_step",
            "ce_loss",
            "accumulate", "accumulation_is_aligned",
            "embedding_forward", "embedding_backward", "rms_norm_forward",
            "rms_norm_backward", "linear_forward", "linear_backward",
            "neural_rng", "chunked_lm_head_v2_loss", "chunked_lm_head_v2_train",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            # mlp_sessions, mlp_sessions_rows, residual_dropout, residual_dropout_backward: deleted (lane typed-core-L8
            # wave 4f; the doors call optimizer_native_api_v1)
            # checkpoint integrity digest (core/sha256.mojo)
            "sha256_hex",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "neural_primitives_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the optimizers, the losses, the gradient clip, the accumulation and the "
            "backward primitives, so the ten training lanes can be checked on an installed CPU. "
            "The forwards a user infers with remain in the shipped neural family. Shipping the "
            "binding does not make CPU training public: an ordinary fit still refuses outside the "
            "verifier's scope."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/cpu-training-misc batch 2 (2026-09-15): the resampling
        # family's host binding. It routes `_mojolearn_resample` on a
        # CPU-only install with the GPU binding's bootstrap,
        # permutation_test and monte_carlo_integrate over
        # resample/host/resample_host.mojo (resample/estimator.mojo's entry
        # points with every device kernel restated on the host). The
        # option lanes (BCa, paired=False, permutation_type='samples',
        # resample / resample_indices) route through the same entries.
        family="resample",
        binding="_mojolearn_resample_host",
        routes="_mojolearn_resample",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("bootstrap", "permutation-test", "monte-carlo", "resample-bca", "resample-unpaired",
                        "resample-perm-samples", "resample-utils",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "fn-resample-bootstrap",
                        "fn-resample-indices",
                        "fn-resample-monte-carlo",
                        "fn-resample-permutation-test",
                        "fn-resample-resample",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("resample.bootstrap", "resample.permutation_test", "resample.monte_carlo_integrate"),
        display="bootstrap, the permutation test and Monte Carlo integration",
        host_modules=("resample/host/resample_host.mojo",),
        exports=(
            "resample_host_numeric_mode", "resample_host_vendor", "resample_host_column",
            "resample_host_sabotage", "resample_vendor", "resample_numeric_mode",
            # lane dw-decomp (2026-11-21): the six by-name operation entries are one typed table
            "resample_native_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: bootstrap, permutation_test and monte_carlo_integrate compute an answer from a "
            "user's own data and a user's own function. They train no model and there is nothing to "
            "save, so the saved-model inference boundary never had a side for them to fall on and "
            "they used to refuse on a CPU-only install, which is wrong for cheap analysis "
            "functions a user calls on their laptop. Decided 2026-09-16 "
            "(lane/expose-inference-surface): the boundary exists to keep CPU TRAINING OF MODELS "
            "internal, not to exclude analysis. This binding registers the three entries and no "
            "fit, and _backend already routes _mojolearn_resample here, so shipping it is the whole "
            "change."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/cpu-training-mamba (2026-09-15): the Mamba blocks' host
        # binding. It routes `_mojolearn_mamba` on a CPU-only install with
        # the GPU binding's whole surface: the forwards and decode steps
        # over the three block oracles (mamba/checks/mamba{,2,3}_oracle.mojo),
        # and the three zero-state prefill VJPs: the device passes (forward
        # stages included) compiled for the host column, every launch a loop
        # over its launch grid split over host tasks (core/host_column.mojo),
        # the device GEMM through gemm_oracle (gemm/host/column_gemm.mojo).
        # One body since lane mamba-one-body (2026-12-03): no generated copy.
        family="mamba",
        binding="_mojolearn_mamba_host",
        routes="_mojolearn_mamba",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("mamba2", "mamba2-dtlimit", "mamba1", "mamba3",
                        "mamba1-bf16w", "mamba1-int8w", "mamba2-bf16w", "mamba2-int8w", "mamba3-bf16w", "mamba3-int8w",
                        # lane/cpu-routes-gpu-only-four (2026-09-20): the
                        # resident decode session's HOST ARM, whose every step
                        # is this binding's own `mamba1_decode_step` -- the
                        # same entry the `mamba1` lane's step part hashes --
                        # on the session's own copies of the weights and state
                        "mamba1-decode-session",
                        # lane verify-coverage-owed (2026-10-21): the Mamba-2 and
                        # Mamba-3 sessions (bindings/mamba_public_native_door.mojo); on the
                        # host their steps are this binding's `<kind>_decode_step`
                        "mamba2-decode-session", "mamba3-decode-session"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("Mamba1Block", "Mamba2Block", "Mamba3Block"),
        display="the Mamba-1, Mamba-2 and Mamba-3 blocks' forward, decode step and prefill backward",
        host_modules=(
            "mamba/checks/mamba_oracle.mojo",
            "mamba/checks/mamba2_oracle.mojo",
            "mamba/checks/mamba3_oracle.mojo",
            # lane mamba-one-body (2026-12-03): the device source itself, its
            # launches host loops under core/host_column.mojo's HOST_COLUMN
            "core/host_column.mojo",
            "autograd/kernels/mamba1_prefill.mojo",
            "autograd/kernels/mamba2_prefill.mojo",
            "autograd/kernels/mamba3_prefill.mojo",
            "mamba/host/mamba1_prefill_chain.mojo",
            "mamba/host/mamba2_prefill_chain.mojo",
            "mamba/host/mamba3_prefill_chain.mojo",
            "gemm/host/gemm_oracle.mojo",
            # the host column's device GEMM (gemm/host/column_gemm.mojo):
            # neural_gemm's profile door over the host rows, which carry
            # MOJOLEARN_HOST_SABOTAGE since 390e1cbbf
            "gemm/host/column_gemm.mojo",
            "gemm/host/neural_gemm.mojo",
            "gemm/host/gemm_host_rows.mojo",
        ),
        exports=(
            "mamba_host_numeric_mode", "mamba_host_vendor", "mamba_host_column",
            "mamba_host_sabotage", "mamba_vendor", "mamba_numeric_mode",
            "mamba1_forward", "mamba1_backward", "mamba1_decode_step",
            "mamba2_forward", "mamba2_decode_step", "mamba2_backward",
            "mamba3_forward_fresh",
            "mamba3_backward",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source.
            # The owned prefill session is a native registry handle (lane
            # mamba3-prefill-handle, 2026-11-12); the owned-weights entries
            # went with NN40 (2026-11-25).
            "mamba1_profile",
            "mamba3_forward_tape_enabled",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "mamba_block_api_v1", "mamba_state_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        # Training-only reference family: source builds for internal bitwise
        # verification, not shipped.
        wheel_note=(
            "Ships: the three blocks' prefill backward, so the mamba1, mamba2 and mamba3 lanes can "
            "be checked on an installed CPU; the shipped neural family is forward only and cannot "
            "answer their train part. About 1.06 MB, the second largest host binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # Workstream E (lane/cpu-training-arima, 2026-09-14): batched
        # ARIMA's host binding. It routes `_mojolearn_arima` on a CPU-only
        # install with the GPU binding's whole surface (fit, predict,
        # forecast); p, q or P above 1, any Q, d + D of 2 and p + q + k of 0
        # refuse by name (an in-sample prediction runs since 2026-09-15, and
        # the forecast family below ships the prediction half). par-arima is declared
        # since lane/cpu-training-par-classical (2026-09-15): fit_arima's
        # series shards run as host fits in their own workers.
        family="arima",
        binding="_mojolearn_arima_host",
        routes="_mojolearn_arima",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("arima", "arima-011", "arima-seasonal-c", "arima-exog",
                        "arima-exog-seasonal",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "psd-arima",
                        "psd-forecast-arima",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("ARIMA",),
        display="batched ARIMA",
        host_modules=("arima/host/arima_oracle.mojo",),
        exports=(
            "arima_host_numeric_mode", "arima_host_vendor", "arima_host_column",
            "arima_host_sabotage", "arima_vendor", "arima_numeric_mode",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the Kalman filter fit and the L-BFGS, so the six ARIMA lanes can be checked on "
            "an installed CPU. Saved models still predict and forecast through the shipped "
            "forecast binding, which carries no fit."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/cpu-training-embedding-ivf (2026-09-15): the Embedding
        # layer's host binding. It routes `_mojolearn_embedding` on a
        # CPU-only install with the GPU binding's whole surface
        # (embedding_forward, embedding_backward and the two read-backs),
        # the refusals in its words and order.
        family="embedding",
        binding="_mojolearn_embedding_host",
        routes="_mojolearn_embedding",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("embedding", "embedding-sort",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "nn-ep-embedding",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("Embedding",),
        display="the Embedding layer",
        host_modules=(
            "embedding/host/embedding_host.mojo", "embedding/host/embedding_host_words_run.mojo",
            "embedding/checks/embedding_oracle.mojo",
        ),
        exports=(
            "embedding_host_numeric_mode", "embedding_host_vendor",
            "embedding_host_column", "embedding_host_sabotage",
            "embedding_vendor", "embedding_numeric_mode",
            "embedding_forward", "embedding_backward",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the embedding backward fold and both execution plans, so the embedding lanes "
            "can be checked on an installed CPU. Lookup in a saved table is still served by the "
            "shipped embedding_infer binding."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/inference-embedding-ivf-cholesky (2026-09-15): public CPU
        # lookup in a saved embedding table, with no backward in the binary.
        # The reference embedding family above carries the backward fold and
        # stays out of the wheels; this binding registers embedding_forward
        # from the same source (bindings/embedding_host_forward_door.mojo) and
        # ships. It serves `_mojolearn_embedding` on a CPU-only install when
        # the reference binding is not built.
        family="embedding_infer",
        binding="_mojolearn_embedding_infer_host",
        routes=None,
        serves=("_mojolearn_embedding",),
        loaded_by="_backend._HOST_INFERENCE_MODULES and bindings/mojolearn/_classical_host.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=("embedding",),
        forest_kinds=(),
        classes=("Embedding",),
        display="Embedding lookup in a saved table",
        host_modules=(
            "embedding/host/embedding_host.mojo", "bindings/embedding_host_forward_door.mojo",
            "embedding/host/embedding_host_words_run.mojo", "embedding/checks/embedding_oracle.mojo",
        ),
        exports=(
            "embedding_infer_host_numeric_mode", "embedding_infer_host_vendor",
            "embedding_infer_host_column", "embedding_infer_host_sabotage",
            "embedding_vendor", "embedding_numeric_mode", "embedding_forward",
        ),
        gate="tools/classical_host_gate.py and tools/identity_break.py",
        wheel_note=(
            "Ships: inference-only binding serving _mojolearn_embedding, lookup in a saved embedding "
            "table; the embedding family's fit does not ship."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/cpu-training-embedding-ivf (2026-09-15): IVFIndex's host
        # binding. It routes `_mojolearn_ivf` on a CPU-only install with the
        # GPU binding's whole surface (ivf_flat_build, ivf_flat_search and the
        # two read-backs): the build's k-means quantizer through the k-means
        # lane's host restatement, the CSR layout and probe merge the device
        # path already runs on the host, and the pinned distance tile and
        # the identical top-k restated.
        family="ivf",
        binding="_mojolearn_ivf_host",
        routes="_mojolearn_ivf",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane/verify-coverage-audit (2026-10-21): `ivf-short-fill`, queries
        # with fewer candidates than k
        # lane verify-gaps (2026-11-23): `ivf-distributed`, the IVF parallel
        # table's shard plan, merge and finalize
        training_lanes=("ivf", "ivf-euclidean", "ivf-extend", "ivf-filter", "ivf-short-fill", "ivf-distributed"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("IVFIndex",),
        display="the IVF-Flat index",
        host_modules=(
            "ivf/host/ivf_host.mojo",
            "cluster/host/kmeans_oracle.mojo",
            "ivf/checks/list_layout.mojo",
            "ivf/impl/neighbors/ivf_common.mojo",
            "ivf/impl/neighbors/ivf_flat/ivf_flat_index.mojo",
        ),
        exports=(
            "ivf_host_numeric_mode", "ivf_host_vendor", "ivf_host_column",
            "ivf_host_sabotage", "ivf_vendor", "ivf_numeric_mode",
            "ivf_flat_build", "ivf_flat_search",
            "ivf_flat_extend", "ivf_flat_partial_search", "ivf_finalize_distances",
            "ivf_flat_index_prepare", "ivf_flat_index_release",
            # ivf_flat_index_search: no Python door since lane dw-neighbors (2026-11-21); the
            # image answers it as an operation of its IVF-Flat operations table.
            # ivf_merge_shards, ivf_shard_plan: no Python door since lane
            # calltable-parallel-archive (2026-11-11); this image publishes them
            # in its parallel IVF table.
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the IVF-Flat index build with its k-means quantizer, so the IVF lanes can be "
            "checked on an installed CPU. Search over a saved index is still served by the shipped "
            "ivf_search binding, which carries no build."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/inference-embedding-ivf-cholesky (2026-09-15): public CPU
        # search over a saved, GPU-built IVF-Flat index, with no build in the
        # binary. The reference ivf family above carries the k-means
        # quantizer fit and stays out of the wheels; this binding registers
        # ivf_flat_search from the same source (bindings/ivf_host_search_door.mojo)
        # and ships. It serves `_mojolearn_ivf` on a CPU-only install when the
        # reference binding is not built.
        family="ivf_search",
        binding="_mojolearn_ivf_search_host",
        routes=None,
        serves=("_mojolearn_ivf",),
        loaded_by="_backend._HOST_INFERENCE_MODULES and bindings/mojolearn/_classical_host.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=("ivf", "ivf-euclidean", "ivf-extend", "ivf-filter"),
        forest_kinds=(),
        classes=("IVFIndex",),
        display="IVF-Flat search over a saved index and extending it",
        host_modules=(
            "ivf/host/ivf_host.mojo", "bindings/ivf_host_search_door.mojo",
            "bindings/ivf_index_arrays_unpack.mojo", "ivf/index_arrays_impl.mojo",
            "ivf/impl/neighbors/ivf_flat/ivf_flat_index.mojo",
        ),
        exports=(
            "ivf_search_host_numeric_mode", "ivf_search_host_vendor",
            "ivf_search_host_column", "ivf_search_host_sabotage",
            "ivf_vendor", "ivf_numeric_mode", "ivf_flat_search", "ivf_flat_extend",
            "ivf_flat_partial_search", "ivf_finalize_distances",
            "ivf_flat_index_prepare", "ivf_flat_index_release",
            # ivf_flat_index_search: no Python door since lane dw-neighbors (2026-11-21); the
            # image answers it as an operation of its IVF-Flat operations table.
            # ivf_merge_shards: no Python door since lane calltable-parallel-archive
            # (2026-11-11); `_mojolearn_ivf_host` publishes it natively.
        ),
        gate="tools/classical_host_gate.py and tools/identity_break.py",
        wheel_note=(
            "Ships: inference-only binding serving _mojolearn_ivf, search over and extension of a "
            "saved IVF-Flat index; the index build does not ship."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane/inference-forecast-umap-pca (2026-09-15): public CPU inference
        # for saved ARIMA models, with no fit in the binary. The reference
        # arima family above carries the whole fit and stays out of the
        # wheels; this binding registers arima_predict and arima_forecast
        # from the same source (arima/arima_ops_host_inference.mojo) and ships.
        # `routes` is None because `_mojolearn_arima` routes to the reference
        # binding when it is built; `serves` names the route this binding
        # takes when it is not (`_backend._HOST_INFERENCE_MODULES`), which is
        # an installed CPU-only wheel. lane/inference-holtwinters (2026-09-15)
        # adds saved Holt-Winters models the same way: holtwinters_forecast
        # and holtwinters_predict from holtwinters/holtwinters_host_predict_run.mojo,
        # the source the reference tsa binding registers them from, and the
        # `_mojolearn_tsa` route when that binding is not built.
        family="forecast",
        binding="_mojolearn_forecast_host",
        routes=None,
        serves=("_mojolearn_arima", "_mojolearn_tsa"),
        loaded_by="_backend._HOST_INFERENCE_MODULES and bindings/mojolearn/_classical_host.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=("arima", "arima-011", "arima-seasonal-c", "holtwinters", "holtwinters-multiplicative",
                         "arima-exog", "arima-exog-seasonal"),
        forest_kinds=(),
        classes=("ARIMA", "ExponentialSmoothing", "kpss_test"),
        display=("batched ARIMA prediction, in sample and out of sample, and forecasts, with or without"
                 " exogenous regressors, and Holt-Winters"
                 " forecasts and in-sample one-step predictions, additive and multiplicative"),
        host_modules=("arima/host/arima_oracle.mojo", "arima/arima_ops_host_inference.mojo",
                      "holtwinters/host/hw_predict.mojo", "holtwinters/holtwinters_host_predict_run.mojo",
                      "tsa/checks/kpss_oracle.mojo", "tsa/kpss_host_test_impl.mojo"),
        exports=(
            "forecast_host_numeric_mode", "forecast_host_vendor", "forecast_host_column",
            "forecast_host_sabotage", "arima_vendor", "arima_numeric_mode",
        ),
        gate="tools/classical_host_gate.py and tools/identity_break.py",
        wheel_note=(
            "Ships: inference-only binding serving _mojolearn_arima and _mojolearn_tsa, predict and "
            "forecast from saved ARIMA and Holt-Winters models; neither fit ships. Since "
            "lane/expose-inference-surface (2026-09-16) it also carries kpss_test, which trains no "
            "model at all: it computes a statistic from the caller's own series, so it belongs on "
            "the shipped side, and registering it here puts it there without shipping the tsa "
            "family's holtwinters_fit. Both bindings answer it from tsa/tsa_ops_host_inference.mojo, "
            "so they answer through one source."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="transformer",
        binding="_mojolearn_transformer_host",
        routes="_mojolearn_transformer",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("transformer", "transformer-window", "transformer-bf16w", "transformer-int8w",
                        # lane/cpu-routes-gpu-only-four (2026-09-20): the
                        # resident decode session's HOST ARM, whose step and
                        # forward are this binding's own
                        # `transformer_decode_step` and `transformer_forward`
                        # over transformer/host/transformer_block_host.mojo,
                        # the same entries the `transformer` lane hashes
                        "transformer-decode-session",
                        # lane/verify-coverage-audit (2026-10-21): the session's load_state
                        "transformer-decode-load-state",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "nn-ep-transformer-block",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("TransformerBlock",),
        display="the Transformer block forward, decode step and backward",
        host_modules=(
            "transformer/host/transformer_block_host.mojo",
            "transformer/checks/transformer_oracle.mojo",
            "transformer/checks/transformer_backward_oracle.mojo",
            "transformer/checks/transformer_fixture.mojo",
            "gemm/host/gemm_oracle.mojo",
        ),
        exports=(
            "transformer_host_numeric_mode", "transformer_host_vendor",
            "transformer_host_column", "transformer_host_sabotage",
            "transformer_vendor", "transformer_numeric_mode",
            "transformer_forward", "transformer_forward_fresh",
            "transformer_decode_step", "transformer_decode_steps", "transformer_backward",
            # manifest sync (lane rehearsal-suite-green, 2026-10-08): registered in the binding source
            "transformer_arithmetic_profile_changed", "transformer_arithmetic_profile",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "transformer_block_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        # Training-only reference family: source builds for internal bitwise
        # verification, not shipped.
        wheel_note=(
            "Ships: the block's decode step and prefill backward, which the transformer and "
            "transformer-window lanes hash, so they can be checked on an installed CPU; the "
            "shipped neural family carries the forward only."
        ),
        ships_in_wheel=True,
    ),
    dict(
        family="runtime_classical",
        binding="_mojolearn_runtime_classical_host",
        routes=None,
        loaded_by="bindings/mojolearn/_backend.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="native classical orchestration and resident tree ownership",
        host_modules=("bindings/classical_native_pack.mojo", "bindings/trees_lifetime_door.mojo",
                      "core/classical_door_routes.mojo",
                      "bindings/classical_public_attribute_door.mojo",
                      "bindings/labels_native_entry_pack.mojo"),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            'linear_entry_connection_v1',
            'classical_native_call',
            'classical_attribute_call',
            'classical_attribute_descriptor',
            'host_archive_finalize_call',
            # lane host-split-1 (2026-11-28): the generic attribute read and label encoding,
            # which every classical family calls, registered here instead of by the prep host
            'standard_scaler_attribute_call',
            'labels_native_call',
            "runtime_classical_host_numeric_mode", "runtime_classical_host_vendor",
            "runtime_classical_host_column", "runtime_classical_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing classical native entries and their single resident tree owner.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_trees",
        binding="_mojolearn_runtime_trees_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the classical tree, density and saved-model inference operations",
        host_modules=("bindings/classical_trees_door.mojo",
                      "bindings/trees_public_native_door.mojo",
                      "bindings/host_inference_native_unpack.mojo",),
        exports=(
            "trees_native_call",
            "runtime_trees_host_numeric_mode", "runtime_trees_host_vendor", "runtime_trees_host_column", "runtime_trees_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_family",
        binding="_mojolearn_runtime_family_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the kernel families' public operations (kernel methods, SVM, Gaussian processes) and the host SVM attributes",
        host_modules=("bindings/classical_family_door.mojo",
                      "bindings/family_native_door.mojo",
                      "bindings/host_svr_native_door.mojo",
                      "bindings/host_svc_native_door.mojo",),
        exports=(
            "family_native_call",
            "host_svr_attribute_call",
            "host_svc_attribute_call",
            "runtime_family_host_numeric_mode", "runtime_family_host_vendor", "runtime_family_host_column", "runtime_family_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # lane family-host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 9): the
        # family owners of the cluster release family, out of the family host so
        # that each host compiles one family; its own merged group; reached through
        # HOST_IMPORT_ALIASES.
        family="runtime_cluster",
        binding="_mojolearn_runtime_cluster_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the clustering, mixture, density and neighbor families' public operations",
        host_modules=("bindings/classical_cluster_door.mojo",),
        exports=(
            "family_cluster_native_call",
            "runtime_cluster_host_numeric_mode", "runtime_cluster_host_vendor", "runtime_cluster_host_column", "runtime_cluster_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of the family host binding so each compiles its own family.",
        ships_in_wheel=True,
    ),
    dict(
        # lane family-host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 9): the
        # family owners of the metrics release family, out of the family host so
        # that each host compiles one family; its own merged group; reached through
        # HOST_IMPORT_ALIASES.
        family="runtime_metrics",
        binding="_mojolearn_runtime_metrics_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the metric functions' public operations",
        host_modules=("bindings/classical_metrics_door.mojo",),
        exports=(
            "family_metrics_native_call",
            "runtime_metrics_host_numeric_mode", "runtime_metrics_host_vendor", "runtime_metrics_host_column", "runtime_metrics_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of the family host binding so each compiles its own family.",
        ships_in_wheel=True,
    ),
    dict(
        # lane family-host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 9): the
        # family owners of the linalg release family, out of the family host so
        # that each host compiles one family; its own merged group; reached through
        # HOST_IMPORT_ALIASES.
        family="runtime_linalg",
        binding="_mojolearn_runtime_linalg_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="Cholesky, the low-bit weights and the linalg, resampling and parallel-graph functions' public operations",
        host_modules=("bindings/classical_linalg_door.mojo",),
        exports=(
            "family_linalg_native_call",
            "runtime_linalg_host_numeric_mode", "runtime_linalg_host_vendor", "runtime_linalg_host_column", "runtime_linalg_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of the family host binding so each compiles its own family.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_prep",
        binding="_mojolearn_runtime_prep_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="native scalers, preprocessing transforms, encoders and string labels",
        host_modules=("bindings/scaler_lifecycle_native_door.mojo",
                      "bindings/prep_owner_native_door.mojo",
                      "bindings/str_labels_native_door.mojo",),
        exports=(
            "standard_scaler_fit_native",
            "standard_scaler_native_call",
            "minmax_scaler_native_call",
            "maxabs_scaler_native_call",
            "prep_stateless_native_call",
            "prep_classify_native_call",
            "prep_encode_native_call",
            "str_labels_native_call",
            "robust_scaler_native_call",
            "runtime_prep_host_numeric_mode", "runtime_prep_host_vendor", "runtime_prep_host_column", "runtime_prep_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # lane host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 8): the
        # estimators that hold a member of any family (and the archive readers
        # that restore any estimator), out of the trees and prep hosts, so those
        # compile their own family only; its own merged group; reached through
        # HOST_IMPORT_ALIASES.
        family="runtime_composition",
        binding="_mojolearn_runtime_composition_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the estimators that hold a member of any family, and the host archive readers",
        host_modules=("bindings/classical_composition_door.mojo",
                      "bindings/trees_composition_native_door.mojo",
                      "bindings/prep_composition_native_door.mojo",),
        exports=(
            "composition_native_call",
            "prep_composition_native_call",
            "runtime_composition_host_numeric_mode", "runtime_composition_host_vendor", "runtime_composition_host_column", "runtime_composition_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of the trees and prep host bindings so each compiles its own family.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_decomp",
        binding="_mojolearn_runtime_decomp_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="native PCA and the decomposition estimators",
        host_modules=("bindings/pca_native_door.mojo",
                      "bindings/decomp_native_door.mojo",
                      "bindings/tsvd_native_door.mojo",),
        exports=(
            "pca_native_call",
            "decomp_native_call",
            "linalg_decomp_native_call",
            "als_native_call",
            "mcd_native_call",
            "pls_native_call",
            "dict_learning_native_call",
            "jl_native_call",
            "ipca_native_call",
            "tsvd_native_call",
            "runtime_decomp_host_numeric_mode", "runtime_decomp_host_vendor", "runtime_decomp_host_column", "runtime_decomp_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_linear",
        binding="_mojolearn_runtime_linear_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="native quasi-Newton, logistic regression and linear expansion estimators",
        host_modules=("bindings/qn_native_door.mojo",
                      "bindings/logistic_native_door.mojo",
                      "bindings/x_linear_native_door.mojo",),
        exports=(
            "qn_native_call",
            "logistic_native_call",
            "x_linear_native_call",
            "runtime_linear_host_numeric_mode", "runtime_linear_host_vendor", "runtime_linear_host_column", "runtime_linear_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_catalog",
        binding="_mojolearn_runtime_catalog_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the model catalog and language-model corpora",
        host_modules=("bindings/model_catalog_native_door.mojo",
                      "bindings/lm_corpus_public_native_door.mojo",),
        exports=(
            "catalog_public_call",
            "lm_corpus_public_call",
            "runtime_catalog_host_numeric_mode", "runtime_catalog_host_vendor", "runtime_catalog_host_column", "runtime_catalog_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_xseq",
        binding="_mojolearn_runtime_xseq_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the sequence and convolution expansion estimators",
        host_modules=("bindings/xseq_native_pack.mojo",
                      "bindings/xcnn_native_pack.mojo",),
        exports=(
            "xseq_native_call",
            "xcnn_native_call",
            "runtime_xseq_host_numeric_mode", "runtime_xseq_host_vendor", "runtime_xseq_host_column", "runtime_xseq_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_byte_trainer",
        binding="_mojolearn_runtime_byte_trainer_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the byte language model trainers",
        host_modules=("bindings/byte_lm_host_trainer_native_door.mojo",
                      "bindings/byte_lm_trainer_native_door.mojo",
                      "bindings/parallel_byte_native_door.mojo",),
        exports=(
            "byte_lm_host_trainer_call",
            "byte_lm_trainer_call",
            "byte_lm_pooled_finalize_call",
            "parallel_byte_call",
            "runtime_byte_trainer_host_numeric_mode", "runtime_byte_trainer_host_vendor", "runtime_byte_trainer_host_column", "runtime_byte_trainer_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_parallel",
        binding="_mojolearn_runtime_parallel_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the multi-device drivers, neighbor queries and forecasting",
        host_modules=("bindings/parallel_shard_native_door.mojo",
                      "bindings/neighbor_query_native_door.mojo",
                      "bindings/parallel_forecast_native_door.mojo",
                      "bindings/tsa_public_native_door.mojo",
                      "bindings/classical_parallel_door.mojo",),
        exports=(
            "parallel_shard_call",
            "neighbor_query_call",
            "neighbor_query_attribute_call",
            "parallel_forecast_call",
            "tsa_native_call",
            "parallel_mlp_call",
            "parallel_causal_call",
            # lane family-host-split-1: the parallel drivers of classical_native_call
            "family_parallel_native_call",
            "runtime_parallel_host_numeric_mode", "runtime_parallel_host_vendor", "runtime_parallel_host_column", "runtime_parallel_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): its own
        # merged group; reached through HOST_IMPORT_ALIASES.
        family="runtime_neural",
        binding="_mojolearn_runtime_neural_host",
        routes=None,
        loaded_by="bindings/mojolearn/_host_import_aliases.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the public transformer, Mamba, neural block and causal language model entries",
        host_modules=("bindings/transformer_public_native_door.mojo",
                      "bindings/neural_block_public_door.mojo",
                      "bindings/causal_lm_public_door.mojo",
                      "bindings/mamba_public_native_door.mojo",),
        exports=(
            "transformer_public_call",
            "transformer_decode_native_call",
            "mamba_native_call",
            "runtime_neural_host_numeric_mode", "runtime_neural_host_vendor", "runtime_neural_host_column", "runtime_neural_host_sabotage",
        ),
        gate="bindings/mojolearn/tests/test_runtime_classical_partition.py::test_public_classical_fit_predict_and_archive_use_native_entries",
        wheel_note="Ships: existing native entries, split out of one host binding so each group compiles alone.",
        ships_in_wheel=True,
    ),
    dict(
        family="runtime_sequential",
        binding="_mojolearn_runtime_sequential_host",
        routes=None,
        loaded_by="bindings/mojolearn/_native_runtime_sequential_bridge.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=("Sequential",),
        display="native Sequential orchestration",
        host_modules=("bindings/sequential_native_pack.mojo", "bindings/sequential_execution_pack.mojo"),
        exports=("sequential_native_call", "runtime_sequential_host_numeric_mode",
                 "runtime_sequential_host_vendor", "runtime_sequential_host_column",
                 "runtime_sequential_host_sabotage"),
        gate="bindings/mojolearn/tests/test_runtime_sequential_partition.py",
        wheel_note="Ships: native orchestration for the existing Sequential public API.",
        ships_in_wheel=True,
    ),
    dict(
        family="runtime_manifold",
        binding="_mojolearn_runtime_manifold_host",
        routes=None,
        loaded_by="bindings/mojolearn/_native_runtime_manifold_bridge.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("umap", "x-ann-tsne", "x-ann-tsne-pca", "x-decomp-manifold", "x-decomp-umap-options"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("UMAP", "TSNE", "Isomap", "ClassicalMDS", "MDS", "LocallyLinearEmbedding"),
        display="native manifold orchestration",
        host_modules=("bindings/runtime_manifold_entry_pack.mojo", "bindings/manifold_native_pack.mojo"),
        exports=("manifold_native_call", "runtime_manifold_host_numeric_mode",
                 "runtime_manifold_host_vendor", "runtime_manifold_host_column",
                 "runtime_manifold_host_sabotage"),
        gate="bindings/mojolearn/tests/test_runtime_manifold_partition.py",
        wheel_note="Ships: native orchestration for the existing manifold public API.",
        ships_in_wheel=True,
    ),
    dict(
        family="runtime_model_selection",
        binding="_mojolearn_runtime_model_selection_host",
        routes=None,
        loaded_by="bindings/mojolearn/_native_model_selection_bridge.py",
        sabotage_define="MOJOLEARN_RUNTIME_MODEL_SELECTION_SABOTAGE",
        training_lanes=("x-metrics-splitters",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("model_selection.KFold", "model_selection.LeavePOut", "model_selection.GridSearchCV"),
        display="native splitters, cross-validation and model selection",
        host_modules=("bindings/runtime_model_selection_entry_pack.mojo", "bindings/model_selection_native_door.mojo"),
        exports=("model_selection_native_call", "runtime_model_selection_host_numeric_mode",
                 "runtime_model_selection_host_vendor", "runtime_model_selection_host_column",
                 "runtime_model_selection_host_sabotage"),
        gate="bindings/mojolearn/tests/test_runtime_model_selection_partition.py",
        wheel_note="Ships: native orchestration for the existing model-selection public API.",
        ships_in_wheel=True,
    ),
    dict(
        # lane nlme-1 (2026-11-29): NonlinearMixedEffects on the CPU column, its own
        # host binding (bindings/_mojolearn_nlme_host.mojo); it routes `_mojolearn_nlme`
        # on a CPU-only install. Its estimation, covariance step, diagnostics, predict
        # and simulate run one task per subject (nlme/host_backend.mojo).
        family="nlme",
        binding="_mojolearn_nlme_host",
        routes="_mojolearn_nlme",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("nlme", "pmx-nlme-replicates", "nlme-saem", "nlme-nmtran", "nlme-digest"),  # lane nlme-sim-1: simulate(n_replicates=K); lane saem-1: method='saem'; lane nmtran-1: NM-TRAN
        inference_lanes=(),
        forest_kinds=(),
        classes=("NonlinearMixedEffects",),
        display="population nonlinear mixed-effects estimation (FO, FOCE, FOCEI, Laplace, SAEM)",
        host_modules=("nlme/host_backend.mojo", "nlme/subject.mojo", "nlme/diagnostics.mojo", "nlme/saem_host.mojo",
                      "nlme/saem.mojo", "nlme/host_ops.mojo", "nlme/route_host.mojo", "nlme/unit_base_host.mojo"),
        exports=(
            "nlme_host_numeric_mode", "nlme_host_vendor", "nlme_host_column", "nlme_host_sabotage",
            "nlme_vendor", "nlme_numeric_mode", "nlme_native_call",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: the population model fits (FO, FOCE, FOCEI, SAEM), their covariance step, predictions, residuals "
            "and simulation on the CPU column, one training lane."
        ),
        ships_in_wheel=True,
    ),
    # lane nlme-light-1 (2026-11-29): the nlme family's host units (nlme/unit_abi.mojo), each its own compile
    # unit; `_mojolearn_nlme_host` runs them by one native call (no Python entry computes anything; their module
    # init publishes the unit's native entry), and so does the GPU binary's device='cpu' route. Each routes its GPU
    # unit on a CPU-only install. No lane or class of their own: the nlme lanes above run them (the score family's
    # form). Lane laplace-defer-1 (2026-11-30): the two Laplace units (families nlme_three_laplace and
    # nlme_ext_laplace, bindings _mojolearn_nlme_three_laplace_host and _mojolearn_nlme_ext_laplace_host, modules
    # nlme/unit_k3l_host.mojo and nlme/unit_kxl_host.mojo) were deleted 2026-12-01 with the jets (docs/TOMBSTONES.md MOJOLEARN_NLME_JETS);
    # Laplace itself runs in the ordinary nlme units through the directional passes (nlme/laplace_hd.mojo).
    dict(
        family="nlme_ext",
        binding="_mojolearn_nlme_ext_host",
        routes="_mojolearn_nlme_ext",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="the extended-width (ALAG1, F1, combined1) fits, predict and simulate of NonlinearMixedEffects",
        host_modules=("nlme/unit_kx_host.mojo", "nlme/host_ops.mojo", "nlme/host_backend.mojo", "nlme/subject.mojo",
                      "nlme/diagnostics.mojo", "nlme/saem_host.mojo", "nlme/saem.mojo"),
        exports=(
            "nlme_ext_host_numeric_mode", "nlme_ext_host_vendor", "nlme_ext_host_column", "nlme_ext_host_sabotage",
            "nlme_ext_vendor", "nlme_ext_numeric_mode",
        ),
        gate="tools/identity_break.py and tools/classical_host_gate.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the population model fits with ALAG1, F1 or error='combined1' on the CPU column.",
        ships_in_wheel=True,
    ),
    dict(
        # lane pk-ode-1 (2026-11-29): the pharmacometrics numerics' host binding. It routes `_mojolearn_pkpd` on a
        # CPU-only install and serves device="cpu" beside a GPU set: the same table (pkpd_native_api_v1) over the
        # same unit bodies (pkpd/units.mojo) across the host cores.
        family="pkpd",
        binding="_mojolearn_pkpd_host",
        routes="_mojolearn_pkpd",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("fn-pkpd-expm", "fn-pkpd-expm-multiply", "fn-pkpd-simulate-analytic",
                        "fn-pkpd-simulate-expm", "fn-pkpd-simulate-rk45", "fn-pkpd-simulate-bdf"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("pharmacometrics.expm", "pharmacometrics.expm_multiply", "pharmacometrics.simulate"),  # also linalg.expm*
        display="the matrix exponential, compartment models and the ODE solvers",
        host_modules=("pkpd/pkpd_host.mojo", "pkpd/pkpd_host_run.mojo",
                      # the family's entry and door (lane audit-build: they left the linalg door)
                      "bindings/pkpd_family_door.mojo", "bindings/pkpd_native_door.mojo"),
        exports=("pkpd_host_numeric_mode", "pkpd_host_vendor", "pkpd_host_column", "pkpd_host_sabotage",
                 "pkpd_vendor", "pkpd_numeric_mode", "pkpd_native_api_v1", "x_pkpd_call"),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=(
            "Ships: expm, expm_multiply and simulate compute an answer from a user's own matrices and dosing "
            "records; they train no model, so they run on a CPU-only install like the resampling functions."
        ),
        ships_in_wheel=True,
    ),
    dict(
        # lane nf-pharmadev (2026-12-01; pharmadev/REGISTRATION.md): the drug-development family, beside pkpd
        family="pharmadev",
        binding="_mojolearn_pharmadev_host",
        routes="_mojolearn_pharmadev",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("fn-pharmadev-nca", "fn-pharmadev-bioequivalence", "fn-pharmadev-drm", "fn-pharmadev-pbpk"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("pharmadev.nca", "pharmadev.bioequivalence", "pharmadev.drm", "pharmadev.pbpk_simulate"),
        display="non-compartmental analysis, bioequivalence, dose-response fits and PBPK",
        host_modules=("pharmadev/pharmadev_host.mojo", "pharmadev/pharmadev_host_run.mojo",
                      "bindings/pharmadev_family_door.mojo", "bindings/pharmadev_native_door.mojo"),
        exports=("pharmadev_host_numeric_mode", "pharmadev_host_vendor", "pharmadev_host_column",
                 "pharmadev_host_sabotage", "pharmadev_vendor", "pharmadev_numeric_mode", "pharmadev_native_api_v1",
                 "x_pharmadev_call"),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note=("Ships: the drug-development family's CPU route (nca, bioequivalence, drm and pbpk_simulate "
                    "compute from a user's own concentrations, doses and responses; every installation)."),
        ships_in_wheel=True,
    ),
    dict(
        # lane nf-montecarlo (2026-12-01). Registered here by nf-integrate-1: its bindings are _mojolearn_mcrisk(_host), not an expansion lane's _mojolearn_x_<lane>, so the family joins the manifest as pkpd does
        family="mcrisk",
        binding="_mojolearn_mcrisk_host",
        routes="_mojolearn_mcrisk",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-montecarlo (2026-12-01): RECORD OWED (the next release record)
        training_lanes=(
            "fn-mcrisk-bs",
            "fn-mcrisk-iv",
            "fn-mcrisk-sde",
            "fn-mcrisk-price",
            "fn-mcrisk-american",
            "fn-mcrisk-var",
            "fn-mcrisk-mcvar",
            "fn-mcrisk-copula",
            # lane verify-new-api (c1be72b881, 2026-12-02; declared here by lane tfix3-c): the copulas' digest_;
            # RECORD OWED
            "fn-mcrisk-copula-digest",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "mcrisk.black_scholes", "mcrisk.black_scholes_merton", "mcrisk.delta", "mcrisk.gamma", "mcrisk.vega",
            "mcrisk.theta", "mcrisk.rho", "mcrisk.implied_volatility", "mcrisk.simulate_gbm", "mcrisk.simulate_ou",
            "mcrisk.simulate_heston", "mcrisk.mc_european", "mcrisk.mc_asian", "mcrisk.mc_barrier", "mcrisk.mc_american",
            "mcrisk.var_es", "mcrisk.value_at_risk", "mcrisk.expected_shortfall", "mcrisk.monte_carlo_var",
            "mcrisk.stress_test", "mcrisk.GaussianCopula", "mcrisk.StudentTCopula", "mcrisk.ClaytonCopula",
            "mcrisk.GumbelCopula", "mcrisk.FrankCopula",
        ),
        display="option pricing and risk (Black-Scholes, SDE paths, Monte Carlo pricing, VaR and ES, copulas)",
        host_modules=(
            "mcrisk/host.mojo", "mcrisk/host_run.mojo", "mcrisk/units.mojo", "mcrisk/bs.mojo", "mcrisk/reduce.mojo",
            "mcrisk/arith.mojo", "mcrisk/streams.mojo", "mcrisk/dispatch.mojo", "mcrisk/api.mojo", "mcrisk/paths.mojo",
            "mcrisk/pricing.mojo", "mcrisk/requests.mojo", "mcrisk/publish.mojo", "mcrisk/risk.mojo",
            "mcrisk/sampling.mojo", "mcrisk/copula.mojo", "x_prep/stats.mojo", "core/special_scalar.mojo",
            "core/philox.mojo", "core/philox_neural.mojo",
            "bindings/mcrisk_family_door.mojo", "bindings/mcrisk_native_door.mojo", "bindings/mcrisk_opnames.mojo",
        ),
        exports=(
            "mcrisk_host_numeric_mode", "mcrisk_host_vendor", "mcrisk_host_column", "mcrisk_host_sabotage",
            "mcrisk_vendor", "mcrisk_numeric_mode", "mcrisk_native_api_v1", "x_mcrisk_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the option pricing and risk family's CPU route (every mojolearn.mcrisk function on a "
                   "CPU-only installation and on device='cpu' beside a GPU set).",
        ships_in_wheel=True,
    ),
    dict(
        # lane nf-kriging (2026-12-01). Registered here by nf-integrate-1: bindings _mojolearn_geostat(_host), so the manifest, as pkpd
        family="geostat",
        binding="_mojolearn_geostat_host",
        routes="_mojolearn_geostat",
        loaded_by="bindings/mojolearn/_geostat_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-kriging (2026-12-01); RECORD OWED
            "fn-geostat-variogram",
            "fn-geostat-fit",
            "fn-geostat-kriging",
            "fn-geostat-local",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("VariogramModel", "OrdinaryKriging", "UniversalKriging", "SimpleKriging", "OrdinaryKriging3D"),
        display="geostatistics (variograms, variogram fit, simple, ordinary and universal kriging)",
        host_modules=(
            "geostat/items.mojo", "geostat/fit.mojo", "geostat/run.mojo",
            "bindings/geostat_door.mojo", "bindings/_mojolearn_geostat_host.mojo",
            "cholesky/host/chol_oracle.mojo", "x_neighbors/items.mojo",
        ),
        exports=(
            "x_geostat_call",
            "geostat_host_numeric_mode", "geostat_host_vendor", "geostat_host_column",
            "geostat_host_sabotage",
            "geostat_numeric_mode", "geostat_vendor",  # x_geostat_run: deleted (lane typed-core-L8 wave 4g)
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the geostat family (host cores, every installation; the CPU route beside the GPU binding).",
        ships_in_wheel=True,
    ),
    dict(
        # lane nf-chem (2026-12-01). Registered here by nf-integrate-1: bindings _mojolearn_chem(_host), so the manifest, as pkpd
        family="chem",
        binding="_mojolearn_chem_host",
        routes="_mojolearn_chem",
        loaded_by="bindings/mojolearn/_chem_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-chem (2026-12-01); RECORD OWED
            "chem-read", "chem-morgan", "chem-paths", "chem-descriptors", "chem-select",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(),
        display="cheminformatics (SMILES graphs, Morgan and path fingerprints, descriptors, Butina, MaxMin)",
        host_modules=(
            "chem/graph.mojo", "chem/scan.mojo", "chem/smiles.mojo", "chem/morgan.mojo", "chem/paths.mojo",
            "chem/descriptors.mojo", "chem/select.mojo", "chem/chem_host.mojo", "chem/run.mojo",
            "bindings/chem_family_door.mojo", "bindings/chem_door.mojo",
        ),
        exports=(
            "chem_call",
            "chem_host_numeric_mode", "chem_host_vendor", "chem_host_column", "chem_host_sabotage",
            "chem_numeric_mode", "chem_vendor",  # chem_run: deleted (lane typed-core-L8 wave 4g)
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the chem family (host cores, every installation; the CPU route of the fingerprints and "
                   "descriptors beside the GPU binding).",
        ships_in_wheel=True,
    ),
)
# The expansion lanes' host families (`_surface_<lane>.py`; see EXPANSION_LANES).
FAMILIES = _merge_expansion("FAMILIES", FAMILIES)


def families():
    """Every host family name, in build order."""
    return [f["family"] for f in FAMILIES]


def family(name):
    for f in FAMILIES:
        if f["family"] == name:
            return f
    raise KeyError(f"no host family named {name!r}; the manifest lists {families()}")


def bindings():
    """Every host binding basename, in the same order."""
    return [f["binding"] for f in FAMILIES]


def wheel_families():
    """The families whose host binding ships in both wheels, in build
    order: what bindings/linux/build_sets.sh and
    bindings/macos/build_release_wheel.sh build through the shims, and what
    bindings/linux/pack_wheel.py requires under mojolearn/host/."""
    return [f["family"] for f in FAMILIES if f["ships_in_wheel"]]


def wheel_bindings():
    """The basenames of `wheel_families()`, in the same order."""
    return [f["binding"] for f in FAMILIES if f["ships_in_wheel"]]


#: LANES A RELEASE RECORD DOES NOT COVER, so the public set does not either.
#: `tools/identity_break.py` excludes every `par-*` lane from a full-column
#: record (its RECORD_EXCLUDED_PREFIXES, 2026-09-16): in a record they are
#: one-device runs, several cannot be covered honestly at all, and the
#: two-device claim is made by the dedicated legs instead. Their references in
#: the shipped table therefore come from a record whose scope no longer
#: includes them and which nothing will refresh, and unlike a shrunk fixture
#: there is no LANE_REVISIONS entry to catch it going stale. A user's `verify`
#: must not rest on that. They stay covered lanes, and the CPU identity gate
#: still runs all thirteen.
#:
#: ASKED AGAIN 2026-09-19 (lane/lm-attention-fallback), because the columns
#: LOOK finished now: thirteen of the twenty-one covered par-* lanes --
#: `par-arima`, `par-forest`, `par-forest-et`, `par-holtwinters`, `par-mlp`,
#: `par-queries-kde`, `par-queries-knn`, `par-queries-radius`,
#: `par-reference-knn`, `par-reference-knn-reg`, `par-samba`,
#: `par-samba-clip` and `par-scaler` -- each carry amd + apple + cpu +
#: nvidia on every real part of all nine fixtures, which is a stronger table
#: position than any of the eighteen PUBLIC_REFERENCE_CANDIDATES holds.
#: They are still not
#: promoted, and the reason above is not a formality -- it is visible in the
#: provenance of the very cells that look complete. Reading each part's
#: `cols` back through the table's `records` list:
#:
#:   par-forest        apple + nvidia <- 2026-09-14_166-lanes
#:   par-arima         apple + nvidia + amd <- 2026-09-14_166-lanes
#:   par-mlp           apple + nvidia + amd <- 2026-09-14_166-lanes
#:   par-samba         apple + nvidia + amd <- 2026-09-14_166-lanes
#:   par-queries-knn   apple + nvidia + amd <- 2026-09-14_166-lanes
#:   par-holtwinters   apple <- 2026-09-14_166-lanes
#:
#: 2026-09-14_166-lanes is the record RECORD_EXCLUDED_PREFIXES was added to
#: EXCLUDE par-* from two days later. So these witnesses come from a scope
#: that no longer runs them, exactly as this note says, and no release record
#: will ever refresh them: the number looks complete because it was frozen,
#: not because it is current. The remainder (par-holtwinters' nvidia and amd,
#: from 2026-09-15_holtwinters-linesearch-fix) are one-off fix records, which
#: is the same problem in a smaller package.
#:
#: And the deeper one, which no column can fix: on ONE device a par-* driver
#: is DEGENERATE -- `_verify_reference.admit` now says so in its own
#: docstring, and `lane_applicability.degenerate('apple-metal')` holds all
#: thirteen -- so a one-device column passes whatever the code does, while a
#: CPU-only install has exactly one device. Promoting them would put a cell
#: in a user's `verify --all` that cannot fail on their machine. Two devices
#: is what states their claim, and that is what the dedicated legs do.
#: Multi-GPU verification was retired (owner, 2026-10-31): the harness has no
#: par-* lane now, and every par-* declaration in this file was removed with them.
# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch
PUBLIC_INAPPLICABLE_PREFIXES = ("par-",)

#: WHY EACH EXCLUDED PREFIX IS EXCLUDED, in the words a user reads
#: (lane/verifier-full-exposure, 2026-09-20). Until this existed the prefix
#: removed 55 of the harness's 256 lanes from `verify --all` and said nothing:
#: the command printed `186 lanes` and a user had no way to learn that 70
#: lanes were not in that number, let alone why. AN ABSENCE IS NOT A REPORT.
#: A prefix in `PUBLIC_INAPPLICABLE_PREFIXES` with no sentence here is refused by
#: `lane_exposure()` rather than silently dropping its lanes again.
#:
#: The sentence has to carry three things, because the reader is a user on one
#: box who wants to know whether they were shortchanged: what the lane claims,
#: why this machine cannot state it, and the command that can. The answer is
#: never "you are missing a feature"; it is "this claim is about two devices
#: and you have one", which is a fact about the claim, not about the install.
# The prefix stays after the 2026-10-31 retirement so that a par-* lane name
# (a record taken before it, a caller's --lanes) reads NOT APPLICABLE with
# this sentence; without the sentence `inapplicable_prefix_reason` raises for
# every such lane and tools/lane_accounting.py refuses the table.
PUBLIC_INAPPLICABLE_PREFIX_REASONS = {
    # The shipped table carries no par-* cell since lane fx-multigpu-optional
    # (2026-11-20) moved the retired ones to the repo (TOMBSTONE
    # MOJOLEARN_PAR_VERIFY above); this sentence is what a user reads for a
    # par-* name in an older record or a --lanes argument.
    "par-": ("multi-GPU verification is retired: these lanes compared a two-device run with one "
             "device, and `verify` no longer runs them; the reference table carries no cell for them"),
}

#: THE STATUS EVERY HARNESS LANE GETS IN `lane_exposure()`, and the whole
#: vocabulary of it. Only `EXPOSED` may ever contribute to a pass; the other
#: four are the shapes an absence takes, spelled out so a reader cannot mistake
#: one for coverage. `UNDECLARED` exists so that the default for a lane nobody
#: has thought about is a REFUSAL, not a silent omission: it is what the gate
#: `tools/lane_accounting.py` fails on.
LANE_EXPOSED = "EXPOSED"
LANE_NOT_APPLICABLE = "NOT APPLICABLE"
LANE_OWED = "OWED"
LANE_HELD = "HELD"
LANE_UNDECLARED = "UNDECLARED"
LANE_STATUSES = (LANE_EXPOSED, LANE_NOT_APPLICABLE, LANE_OWED, LANE_HELD,
                 LANE_UNDECLARED)

#: NOTHING IS HIDDEN FROM THE SHIPPED VERIFIER (2026-09-20). Every
#: lane the harness defines is PUBLIC. `PUBLIC_PENDING_LANES`,
#: `PUBLIC_INAPPLICABLE_PREFIXES` and `PUBLIC_REFERENCE_CANDIDATES` stopped
#: being removal mechanisms that day and became ANNOTATION: a reason no longer
#: decides whether a user can see a lane, only what status it reports.
#:
#: The argument that settled it: hiding a lane is strictly worse than showing
#: it with an honest status, because an absence is indistinguishable from "we
#: do not have this", and we do have it. Seventy-six lanes were hidden, and
#: every one of them had an honest status available. A lane with no reference
#: reads OWED, which gates and names what is missing; that is more than
#: silence gives anyone.
#:
#: THE RISK THIS OPENS is the 0.8.6 shape -- more reported states means more
#: chance one gets rolled into a pass -- and it is closed by keeping
#: `NOT APPLICABLE` the ONLY non-gating state. There is no second one. A
#: reason that seems to need one is a reason to stop and ask, not to add one.
#:
#: These three tuples are the whole of what a reason still decides. A pending
#: reason NOT named here leaves the lane COMPARABLE: the verifier runs it and
#: reports whatever the run says, with the reason carried alongside as a
#: caveat rather than as a gate of its own. That is the `unwatched`,
#: `one column` and `owed artifact` case, and it is why those lanes now get a
#: real comparison instead of a shrug.
#:
#: The first names the reasons that mean NO COMMITTED RECORD CARRIES A
#: HASH, whose honest run-time status is OWED rather
#: than HELD: the lane could be run, and every part of it would read OWED,
#: which is not a pass. Every other reason is a hold on the COMPARISON, so
#: running the lane would not settle it and the status stays HELD.
PUBLIC_PENDING_OWED_REASONS = ("no reference",)

#: The reasons that mean NO RUN ON THIS KIND OF BOX COULD EVER COMPARE IT, so
#: the lane reports NOT APPLICABLE and is not executed. `no cpu route` is the
#: one entry, and unlike the `par-*` prefix it is CONDITIONAL: the lane's
#: public surface refuses by name on a CPU-only install, so a CPU box can
#: never state it, while a GPU box compares it like any other lane. That is
#: why `lane_exposure()` takes a device class.
PUBLIC_PENDING_CPU_INAPPLICABLE_REASONS = ("no cpu route",)

#: The reasons that mean the reference DESCRIBES DIFFERENT BYTES from the ones
#: this harness makes, so comparing would report DIVERGENT for something that
#: has nothing to do with the user's machine -- the worst failure this tool
#: has, because it looks exactly like the identity claim being false. The
#: lane is not executed and reads NOT RUN, which gates. A fixture change
#: creates it and the next release record clears it.
PUBLIC_PENDING_STALE_REASONS = ("stale reference",)

#: COVERED LANES HELD BACK FROM THE PUBLIC SET, each with the reason, checked
#: by bindings/mojolearn/tests/test_host_surface.py against the harness, the
#: shipped table and the measured run rather than trusted as prose
#: (lane/ship-cpu-host-families, 2026-09-16). A lane leaves this dict the day
#: its reason stops being true, which for `stale reference` is the next
#: release record.
#:
#:   stale reference   the lane's fixture moved past the hash the shipped
#:                     table carries (identity_break LANE_REVISIONS, the
#:                     thirteen lanes lane/identity-fixtures-light shrank).
#:                     `_verify_all` would drop and name them anyway; keeping
#:                     them out means the public set is a set that PASSES,
#:                     not one that reports thirteen lanes it cannot compare.
#:   no reference      no committed record carries a single hash for the lane,
#:                     so every part would read OWED, which is not a pass.
#:   own record        diffed against TRAINING_FIX_COLUMNS, not the release
#:                     record (TRAINING_FIX_LANES). The shipped table is built
#:                     from every committed record, so these do have hashes,
#:                     but `record_covered_lanes()` is what the public set is
#:                     held to and they are not in it.
#:   unwatched         the shipped table DOES carry cells for the lane at the
#:                     current fixture revision, so nothing static holds it
#:                     back any more. What is missing is the one thing the
#:                     promotion rule will not do without: a CPU-only
#:                     `verify --all` watched to read IDENTICAL for it. Added
#:                     2026-09-16 by lane/expose-stepfull, which regenerated
#:                     the table and so cleared `stale reference` for four
#:                     lanes at once without being able to run that column.
#:                     The same regeneration gave SIX `no reference`
#:                     lanes their first cells, so they moved here too.
#:   one column        the shipped table DOES carry cells for the lane at the
#:                     current fixture revision, but every one of them rests
#:                     on a SINGLE device class, so the reference has one
#:                     witness and nothing has ever reproduced it. A user who
#:                     disagreed with such a number could not tell their own
#:                     machine apart from our one column. This is the bar
#:                     `PUBLIC_REFERENCE_CANDIDATES` already holds `svc-poly`
#:                     to, written as a condition the table answers rather
#:                     than as prose: `test_host_surface` counts the classes
#:                     in each cell's `cols` and fails BOTH when a lane here
#:                     has gained a second class and when one held as
#:                     `unwatched` has only one. It leaves the day a second
#:                     column carries the lane, which for the lanes a fixture
#:                     change emptied is the next release record
#:                     (lane/reference-regen, 2026-09-17).
#:   measured          a CPU-only `verify --all` at this commit WATCHED the
#:                     lane and it did not read clean. This reason is the only
#:                     one that comes from a run rather than from a static
#:                     condition, and it carries what the run said.
#:   qualification pending
#:                     RETIRED 2026-09-20 (lane/verifier-full-exposure). It
#:                     said "the expanded property/hardware completion plan is
#:                     not met", which named no artifact, so nobody reading it
#:                     could tell whether the debt was a run, a rental, a file
#:                     or a merge, nor when it was paid. Five lanes carried it.
#:                     They now carry `owed artifact`, which names the thing.
#:   owed artifact <class> ...
#:                     the lane's cells are current and admissible, but one
#:                     DEVICE CLASS is missing from them and the reason names
#:                     which, what file or command would supply it, and what is
#:                     wrong with the nearest thing the tree already has. The
#:                     third word is the device class, and
#:                     `test_public_reference_lanes_are_derived_and_every_pending_reason_is_true`
#:                     fails BOTH when that class is absent from the reason's
#:                     vocabulary and when the shipped table's cells have
#:                     GAINED it on every part, so the hold cannot outlive the
#:                     column that pays it.
#:   no cpu route      A lane with no current CPU implementation cannot be
#:                     declared covered. The four original holds were removed
#:                     in September 2026, but later lanes use this reason too.
#:                     Inspect the fully registered ONE_SIDED lanes: extensions
#:                     in tools/identity_lanes add device-buffer/pool entries
#:                     beyond the GBDT entries in identity_break.py's literal.
#:                     A GPU-resource operation and missing CPU algorithm
#:                     arithmetic are different reasons for a CPU refusal.
#:                     Once a CPU implementation exists, missing execution or
#:                     reference evidence belongs under a different hold.
#:                     This reason is checked against
#:                     `_one_sided(lane, missing="cpu")` (registry ONE_SIDED), which is what
#:                     `tools/identity_break.py` uses to drop the lane from a
#:                     full-column CPU run, so the reason cannot be used as
#:                     an escape hatch for a lane that merely has no CPU
#:                     column yet. `tools/lane_accounting.py`'s invariant is
#:                     satisfied by the entry; `verify_surface_index`'s
#:                     `cpu_vacuous_lanes()` derives the same fact
#:                     independently from `lane_applicability`.
#:
#: THE THIRTEEN `stale reference` LANES WERE RESOLVED ON 2026-09-16 by the
#: regeneration lane/expose-stepfull landed, and the split is the one the
#: rule predicted: NINE lost every cell, because each record that carried
#: them predates the fixture shrink, so what they owe is a RECORD and their
#: reason is now `no reference`; FOUR kept cells at the current revision and
#: owe only the watched run, so their reason is now `unwatched`.
#:
#: AND THE REASON CAME BACK THE SAME DAY, which is the point of keeping it in
#: the vocabulary. `samba-untied-dropout-accum` (lane/shrink-floors) and then
#: four more from lane/dead-arms are `stale reference` again: `mamba2-dtlimit`,
#: whose dt clamp moved, and `mamba3`, `transformer` and `transformer-window`,
#: whose two same-shape norm weights stopped being one tensor. The last three
#: were PUBLIC that morning. A fixture change recreates this reason on the
#: same day it is declared resolved.
PUBLIC_PENDING_LANES = {
    # public-set-params has nine admitted fixtures with agreeing Apple,
    # NVIDIA, AMD, CPU and PTX records; do not retain the old no-reference hold.
    # New owner lanes: no execution/reference admission is implied by registration.
    "native-schedule-series": "unwatched",
    # lane pv-verify-gbdt-cat (2026-11-22): new lanes; the CPU column is
    # recorded first at the release, then the GPU columns are compared to it
    "gbdt-cat-rmse": "no reference",
    "gbdt-cat-bootstrap": "no reference",
    "gbdt-cat-noise": "no reference",
    "gbdt-cat-ordered": "no reference",
    # lane verify-gbdt-rank (2026-11-22): new lanes, recorded CPU first at the release
    "gbdt-rank-bootstrap": "no reference",
    "gbdt-rank-leaves": "no reference",
    "gbdt-rank-pointwise-arms": "no reference",
    "gbdt-rank-pairs": "no reference",
    "gbdt-lambdarank": "no reference",
    "gbdt-rank-xendcg": "no reference",
    "gbdt-query-softmax": "no reference",
    "gbdt-rank-categorical-eval": "no reference",
    "gbdt-rank-grouped-ctr": "no reference",
    # lane gbdt-gaps (2026-11-23): new lanes, recorded CPU first at the release
    "gbdt-weighted-symmetric": "no reference",
    "gbdt-weighted-nonsym": "no reference",
    "gbdt-weighted-rank": "no reference",
    "gbdt-eval-gaps": "no reference",
    # lane gbdt-cpu-rest (2026-11-23): new lanes, recorded CPU first at the release
    "gbdt-weighted-rest": "no reference",
    "gbdt-weighted-special": "no reference",
    "gbdt-shape-gaps": "no reference",
    "gbdt-rest-gaps": "no reference",
    "gbdt-pointwise-arms": "no reference",
    "gbdt-ordered-weights": "no reference",
    "gbdt-nonsym-rest": "no reference",
    "gbdt-pointwise-rest": "no reference",
    "gbdt-symmetric-rest": "no reference",
    # lane gbdt-cpu-rest-4-cat (2026-11-23): new lane, recorded CPU first at the release
    "gbdt-cat-rest": "no reference",
    # lane gbdt-cpu-rest-4-cat-ns (2026-11-23): new lane, recorded CPU first at the release
    "gbdt-cat-nonsym": "no reference",
    # lane gbdt-cpu-rest-4-tail (2026-11-23): new lane, recorded CPU first at the release
    "gbdt-multi-walk": "no reference",
    # lane gbdt-cpu-rest-4-simple (2026-11-23): new lane, recorded CPU first at the release
    "gbdt-simple-leaves": "no reference",
    # lane gbdt-pw-multiclass (2026-11-23): new lane, recorded CPU first at the release
    "gbdt-pointwise-multiclass": "no reference",
    # lane untangle-1 (2026-11-29); RECORD OWED
    "gbdt-monotone": "no reference",
    "gbdt-interaction": "no reference",
    "gbdt-reg-alpha": "no reference",
    "gbdt-max-delta-step": "no reference",
    "gbdt-scale-pos-weight": "no reference",
    "optim-owner-lifecycle": "unwatched",
    "optim-io-capability": "unwatched",
    # GPU only (_one_sided(lane, missing="cpu"), registry ONE_SIDED): the CPU bindings hold no
    # resident buffers, so no CPU column can state these two.
    "optim-resident-io": "no cpu route",
    "sequence-device-release": "no cpu route",
    # THIRTEEN LANES LEFT THIS TABLE ON 2026-09-20, on a watched run and not
    # on an argument (lane/verifier-full-exposure). The promotion rule in
    # `public_reference_lanes()` is "a covered lane, in a release record's
    # scope, with a reference in the shipped table, WATCHED to read clean by a
    # CPU-only run at this commit". All thirteen met the first three
    # conditions for weeks; the fourth needed a CPU box and nothing else.
    #
    # bench/results/runpod_cpu/2026-09-20_144008-verifier-exposure2/ is that
    # run: one RunPod CPU pod, no GPU, 8 vCPU, $0.0992, the host bindings
    # built from source on the box, `verify --all --include-pending
    # --batch-checks` over all nine fixtures and every part the shipped table
    # carries. It read 486 IDENTICAL cell parts, 567 N/A, and ZERO divergent,
    # zero owed and zero refused across all thirteen:
    #
    #   mamba3 72, transformer 72, transformer-window 72, samba 81,
    #   samba-untied-dropout-accum 81, hf-causal-lm 27, hf-tokenizer 18,
    #   lowbit-conversions 18, grad-accumulation 9, hf-checkpoint 9,
    #   linalg-qr 9, linalg-eigh 9, linalg-svdvals 9
    #
    # THE RUN'S OWN VERDICT WAS `CANNOT RUN`, and that is evidence for the
    # change that landed beside it rather than against the promotion: at that
    # commit a pending lane reported HELD however cleanly it ran, so all
    # thirteen read `0 of 13 lanes verified` while every part of every one of
    # them was IDENTICAL. A hold that no result can clear is not a hold, it is
    # a hiding place.
    #
    # WHAT IS STILL OWED, AND IS NOW OWED SOMEWHERE ELSE. `admit()` over all
    # 302 committed columns that name the five neural lanes says none has an
    # admissible NVIDIA column at the current fixture revision. `mamba3` has
    # no near miss at all; the other four have
    # bench/results/attention_replay_vendors_2026-09-18/nvidia_identity/...,
    # which is admissible and current but carries five of nine parts (no
    # `stepfull`, which is a DEFAULT part, and no batchgrad, batchscale or
    # ragged) and sits outside the tree `build_table` walks. That is a debt
    # against the next NVIDIA leg. It
    # is a reason to take an NVIDIA column, not a reason to hide five core
    # neural blocks from the verifier a user runs.
    # lane/laneless-public-classes (2026-09-19). The lane is new, so no
    # committed record and no shipped table cell describes it yet, and a
    # public lane with no reference makes an installed `verify --all` read
    # OWED for something it could have been told not to ask. It joins
    # `public_reference_lanes()` the day a record carries it.
    #
    # THE ONLY ONE OF THE TEN STILL HERE FOR THIS REASON
    # (lane/new-lane-reference-promotion, 2026-09-20). The other nine had
    # admissible committed columns by then and were promoted into the shipped
    # table; this one could not be, and the merge guard is what said so
    # rather than a reading of the record:
    #
    #     merge_reference_lanes -> language-model-config/base: missing parts ['batch']
    #
    # verification/records/identity/2026-09-19_language-model-config/ carries
    # ONE fixture (base) and three parts (train, infer, model) for it, and a
    # scoped admission requires all nine fixtures with train, infer, model
    # and batch. So its debt is unchanged and is a RECORD: one CPU column
    # over all nine fixtures at `--repeats 2` with the batch part run. It is
    # not a GPU debt and not a rental.
    # ADMITTED 2026-09-20: language-model-config carries cells in the shipped table now
    # (verification/records/identity/2026-09-20_language-model-config/, nine fixtures, 4 s).

    # lane/linalg-public (2026-09-19). Adding these three to the linalg
    # family's `training_lanes` made them public reference lanes with no
    # column of any kind behind them --
    # `test_public_reference_lanes_are_derived_and_every_pending_reason_is_true`
    # named `linalg-eigh` and `linalg-qr` and failed from that commit onward.
    #
    # THE REASON MOVED ON 2026-09-20 (lane/new-lane-reference-promotion), and
    # it moved because the columns the comment above was waiting for had
    # landed in the tree and nothing had admitted them into the artifact the
    # wheel ships. A scoped, additive admission from the committed records --
    # no binding, no GPU, no rental -- gave all three cells on all nine
    # fixtures from 2026-09-19_vendor-class-gaps (amd + nvidia, @0845c6de7)
    # and 2026-09-19_apple-column-gaps (@ef8c2b311), 36 parts per class per
    # lane, with 0 conflicts. Intersected over every part of every fixture
    # they carry amd + apple + nvidia, which is all three vendor classes.
    #
    # So `no reference` is no longer true and `one column` never was: what is
    # left is the ONE thing the promotion rule will not do without, a CPU-only
    # `verify --all` WATCHED to read IDENTICAL for them. This box cannot run
    # it -- it has no binding built -- so the reason says exactly that.
    # Note the CPU class is deliberately absent from the intersection: the
    # 2026-09-19_linalg-public CPU column covers the base fixture only (3 of
    # 36 parts), which is why the watched run is still the open item.

    # lane/laneless-public-classes (2026-09-19). Three lanes joined their
    # families' `training_lanes` with no committed column of any kind. Their
    # CPU evidence is in `verification/records/identity/
    # 2026-09-19_laneless-public-classes/`: 27 of 27 cells STABLE over all
    # nine fixtures at `--repeats 2`, both declared batch parts STABLE and
    # seen BATCH_MOVED under the harness switch, and each one watched failing
    # under a build define (`saved-model-host-infer` and `lowbit-conversions`
    # 9/9 under their families' OWN defines and 0/9 under the generic one,
    # `grad-accumulation` 9/9 under the training family's).
    #
    # TWO OF THE THREE SPLIT ON 2026-09-20 (lane/new-lane-reference-promotion)
    # and the split is the one the vocabulary predicts.
    # `lowbit-conversions` and `grad-accumulation` gained amd + apple +
    # nvidia GPU columns on top of that CPU one -- four classes on every part
    # of all nine fixtures, from 2026-09-19_vendor-class-gaps (@0845c6de7)
    # and 2026-09-19_apple-column-gaps (@ef8c2b311) -- so nothing static holds
    # them and their reason is the watched CPU-only run.
    # Fresh source-built CPU and Metal columns now agree on all nine
    # saved-model-host-infer fixtures (2026-09-20_saved-host-refresh).
    # They supersede the old single CPU column's stale GBDT binding values.

    # lane/models-namespace-lanes (2026-09-19). The three `mojolearn.models`
    # lanes joined the linalg, tokenizer and neural families' `training_lanes`
    # with no committed column. Their CPU evidence is in
    # `verification/records/identity/2026-09-19_models-namespace/`: 27 of 27
    # cells STABLE over all nine fixtures at `--repeats 2`, a clean replay
    # IDENTICAL on all 27, `hf-causal-lm`'s batch part STABLE, and each lane
    # watched failing 9/9 under a build define -- `hf-checkpoint` under
    # MOJOLEARN_LOWBIT_CONVERT_SABOTAGE (and 0/9 under the generic one,
    # which is recorded there and is why linalg needs its own arm),
    # `hf-tokenizer` under both of the tokenizer family's own arms, and
    # `hf-causal-lm` under the generic define on the neural family.
    #
    # ALL THREE MOVED TO `unwatched` ON 2026-09-20
    # (lane/new-lane-reference-promotion). The cross-vendor claim the comment
    # above said "has never been taken on any column" HAD been taken, in
    # 2026-09-19_vendor-class-gaps (amd + nvidia, @0845c6de7) and
    # 2026-09-19_apple-column-gaps (@ef8c2b311); the columns were committed
    # and admissible and simply had not been admitted into the shipped table.
    # They now carry amd + apple + cpu + nvidia on every part of all nine
    # fixtures, 0 conflicts. What is left for each is the watched CPU-only
    # `verify --all`, which this box has no binding to run.

    # 2026-09-18: current all-nine, full-property AMD captures now agree
    # with the CPU references for these five neural routes. The independent
    # second column clears their former "one column" reason. All-nine,
    # twice-repeated installed CPU core replay subsequently passed. Extended installed
    # properties and NVIDIA/current Apple completion remain owed, as does
    # the exact expanded 0.8.7 release certificate. Keep the holds explicit.
    #
    # THE APPLE HALF OF THAT DEBT IS ALREADY PAID AND JUST UNADMITTED
    # (measured 2026-09-19, lane/lm-attention-fallback). These five read
    # amd + cpu in the shipped table and nothing else, and the obvious
    # reading -- that a Mac owes them all nine fixtures -- is wrong.
    # verification/records/identity/2026-09-18_installed-apple-properties/
    # carries one Apple M4 column per lane at commit aff968968, two repeats,
    # identical mode, `admit()` clean, and every one of them agrees with the
    # SHIPPED refs on every comparable part with ZERO disagreements:
    # mamba3 72, transformer 72, transformer-window 72, samba 81,
    # samba-untied-dropout-accum 81. That is all nine fixtures each.
    #
    # NVIDIA IS THE REAL DEBT, and it is a rental. Every NVIDIA column in
    # the tree that names these lanes predates the fixture change that made
    # them `stale reference` on 2026-09-17 (their two same-shape norm
    # weights stopped being one tensor), and it shows: the best of them,
    # 2026-09-14_166-lanes, agrees on 36 parts and DISAGREES on 117. An old
    # column of the old bytes proves nothing here, so this one cannot be
    # closed by an admission -- it needs a current NVIDIA box running the
    # five lanes over all nine fixtures. That is the ONE piece of GPU time
    # these five still owe.
    #
    # MEASURED 2026-09-20 (lane/verifier-full-exposure), by calling
    # `_verify_reference.admit()` on all 302 committed columns under
    # bench/results/ that name any of these five and keeping the ones that
    # are admissible AND at the harness's current LANE_REVISIONS entry:
    #
    #   mamba3               7 columns, classes {amd, apple, cpu}. TWENTY
    #                        NVIDIA columns name it and NONE is at the current
    #                        revision.
    #   transformer          13 columns, classes {amd, apple, cpu, nvidia}
    #   transformer-window   13 columns, classes {amd, apple, cpu, nvidia}
    #   samba                14 columns, classes {amd, apple, cpu, nvidia}
    #   samba-untied-...     13 columns, classes {amd, apple, cpu, nvidia}
    #
    # So the phrase `qualification pending` was hiding TWO DIFFERENT DEBTS of
    # different size, and the four that read `nvidia` above are much closer
    # than the one that does not. The nvidia column the four share is
    # bench/results/attention_replay_vendors_2026-09-18/nvidia_identity/remote/
    # attn-replay-extra/identity_break.{before,after}.nvidia-sm_90a.json: nine
    # fixtures, two repeats, mode identical, `admit()` returns None. What it
    # lacks is parts. Five of the nine carry a usable value at every fixture
    # (train, infer, model, batch, rlpair) and four do not: `stepfull`, which
    # is a DEFAULT compared part, and batchgrad, batchscale and ragged. It is
    # also outside verification/records/identity/, the only tree
    # `_verify_reference.build_table` walks, so nothing would find it.
    #
    # THE APPLE COLUMN IS A THIRD, SMALLER DEBT AND IT IS NOT GPU TIME. All
    # five read `apple` above, from
    # verification/records/identity/2026-09-18_installed-apple-properties/,
    # which is committed, `admit()` clean, nine fixtures, two repeats and
    # complete on all nine parts -- and is in NO cell of the shipped table for
    # these lanes, which still read amd + cpu. Admitting it is a scoped
    # `verify --all --batch-checks --emit-reference --reference-table`, a pure
    # function over JSON that needs no GPU and no binding. It is not done here
    # because lane/new-lane-reference-promotion owns the shipped table.
    # Spectral, Fowlkes-Mallows and both ARIMA-exog lanes passed all nine
    # fixtures twice through the public CPU verifier, with native negative
    # controls.
    # CTR saved-model lanes were promoted after all nine fixtures passed twice
    # from an installed CPU development wheel with bundled, digest-checked models.
    # This is CPU
    # inference replay, not CPU CTR training or final release qualification.
    # The other fix-record lanes passed installed reference-table replay;
    # legacy `identity` still restricts itself to its original column scope.
    # All twelve low-bit weight lanes gained strict all-nine CPU references
    # and complete native control pairs in 2026-09-17_cpu-complete-dependencies.
    #
    # lane/unlaned-public-algorithms (2026-09-20): the six public entries
    # tools/verify_surface_index.py reported with NO identity lane at all.
    # None of the six has a shipped-table cell, and `tools/lane_accounting.py`
    # is right to demand that each say so here rather than sit between the two
    # mechanisms. They split by WHY the cell is missing, and the split is not
    # cosmetic: two owe a record, four owe a different box.
    #
    # The class-sharded Gaussian process classifier drivers ARE covered lanes
    # -- they take a CPU column, recorded in
    # verification/records/identity/2026-09-20_unlaned-public-algorithms/ with
    # a sabotage pair that moved every cell -- but no committed record carries
    # a GPU hash for them and the shipped table has no cell, so an installed
    # `verify --all` would read OWED for every part. `PUBLIC_INAPPLICABLE_PREFIXES`
    # already keeps every `par-` lane out of the public set; this says why the
    # table is empty as well.
    # ADMITTED 2026-09-20: par-gpc-fit, CPU and a two-device RTX 4090 column agree on all nine fixtures.
    # ADMITTED 2026-09-20: par-gpc-predict, CPU and a two-device RTX 4090 column agree on all nine fixtures.
    # THE OTHER FOUR, AND THE REASON THAT WAS WRONG
    # (lane/cpu-routes-gpu-only-four, 2026-09-20). The four lines above used
    # to read `no cpu route`, the reason that says "this box is the wrong box,
    # and always will be". Three of the four refusals were not about
    # arithmetic at all and the fourth was not about a fold:
    #
    #   `mamba1_session_create` and `transformer_decode_session_create` do
    #   exist only in the GPU bindings, but a decode session's ARITHMETIC is
    #   not its residency. Every step of both is an entry the HOST bindings
    #   already export -- `mamba1_decode_step`, `transformer_decode_step`,
    #   `transformer_forward` -- under the per-call names the blocks' own
    #   `step`/`forward` take. Each class now carries a host arm that owns its
    #   copies and calls those entries, which is the OWNERSHIP wrapper and no
    #   new arithmetic; it makes no speed claim, because on the host there is
    #   nothing to keep resident.
    #
    #   `ParallelCausalLM` and `cross_val_score` checked the VENDOR before
    #   they built a layer or prepared a fold. On a CPU-only install a device
    #   index is one WORKER PROCESS: the layer partition, the fold partition,
    #   the wave dispatch and both merges are the driver's own Python, and
    #   each shard is the host arithmetic the covered `hf-causal-lm` and
    #   `cross-val` lanes already hash. Metal is still refused by name, since
    #   the native local pool gives an Apple group no visibility mask and one-per-device
    #   would be a sentence with nothing behind it.
    #
    # So all four are covered lanes with a CPU column, recorded in
    # verification/records/identity/2026-09-20_cpu-routes-gpu-only-four/ with a
    # sabotage pair that moved every arithmetic cell. What they owe now is
    # what `par-gpc-fit` and `par-gpc-predict` owe: a committed record that
    # carries a GPU hash, so an installed `verify --all` has a cell to read.
    # For the two `par-*` lanes that record is a TWO-DEVICE CUDA or HIP
    # column; one process per index is the degenerate case of the device axis
    # and nothing here claims otherwise.
    # ADMITTED 2026-09-20: mamba1-decode-session carries cells in the shipped table now.
    # ADMITTED 2026-09-20: transformer-decode-session carries cells in the shipped table now.
    # ADMITTED 2026-09-20: par-causal-lm, CPU and a two-device RTX 4090 column agree on all nine fixtures.
    # ADMITTED 2026-09-20: par-cross-val, CPU and a two-device RTX 4090 column agree on all nine fixtures.
    # ADMITTED 2026-09-22: holtwinters, holtwinters-multiplicative, par-holtwinters and
    # par-forecast-holtwinters at the estimated-initialization default. Apple M4, arm64 CPU,
    # NVIDIA H100, AMD MI325X and x86-64 CPU agree on all nine fixtures
    # (verification/records/identity/2026-09-22_holtwinters-estimated-init/).
    # ADMITTED 2026-09-28: gmm and gmm-sample at classic-kmeanspp-init-1;
    # complete nine-fixture witnesses and current CPU/Metal/HIP base agreement.
    # lane cpu (2026-09-27): new lanes, no release record carries them yet
    # lane/neural (2026-09-28): a covered lane whose CPU and NVIDIA columns
    # agree (algos_lane_check, nine fixtures), with no release record yet, so
    # the shipped table has no cell for it. It leaves at the next record.
    # lane/prep (merged by lane/merged, 2026-09-28): covered resample option
    # lanes; CPU and NVIDIA agree (lane/apple-merged), no release record yet.
    # lanes sk-kernels / sk-final (2026-10-15): the weighted Extra Trees fits
    # have a CPU column (_mojolearn_trees_host) and no release record yet.
    # Weighted Extra Trees already has nine admitted fixtures with Apple,
    # NVIDIA and AMD train/infer/model columns in table.json (records 112,
    # 114, 116, 117). Keep those references comparable; no new admission here.
    # The isolated CPU ranking draft declares a native pointwise route and
    # registers these existing lanes with the gbdt host family. Compilation,
    # CPU execution and caught negative controls are still pending; no hash or
    # release admission is created here. Keep existing GPU references usable.
    "gbdt-pair-logit-pointwise": "unwatched",
    # Its fixture moved to verify-light-20261128-2 (lane verify-strength-1, tools/identity_break.py
    # LANE_REVISIONS) past the shipped reference: stale until it is re-recorded.
    "gbdt-yeti-rank-pointwise": "stale reference",
    # New configuration-specific lane. The existing gbdt-query-rmse lane
    # remains the greedy-searcher reference and is unchanged. Its "no reference"
    # (2026-10-28) is gone: the 2026-11-05 records admitted it on every column
    # (table.json records 358-362), so the verifier compares it like its siblings.
    "gbdt-query-rmse-pointwise": "unwatched",
    # lane/verify-coverage-audit (2026-10-21): lanes for endpoints new or changed
    # since the last release that no lane reached
    # (plan VERIFY_COVERAGE_20261021 (git history)); no release record yet.
    "gp-lml-theta": "unwatched",
    # lane smoke3-lanes-tests (2026-11-30): was "unwatched"; arms-all-api-2 added its `state` part
    # (tools/identity_break.py LANE_REVISIONS "state-hash-20261130-1"), so the shipped cells describe old bytes
    "cross-vendor-fold": "stale reference",
    "transformer-decode-load-state": "unwatched",
    "scaler-fit-transform": "unwatched",
    "safetensors-widen-f16": "unwatched",
    "hf-causal-lm-stream": "unwatched",
    "ivf-short-fill": "unwatched",
    # lane w3f2-main (2026-11-24): "no reference", not "unwatched": the shipped table
    # (verify_reference/table.json) carries no cell for these lanes, so every part reads OWED
    # (gating, never a pass) until the release record admits them (test_host_surface).
    "forest-shard": "no reference",
    "neighbors-reference-shard": "no reference",
    "ivf-distributed": "no reference",
    "x-ols-square": "no reference",
    "kernel-ridge-wide": "no reference",
    "x-ridge-rank-deficient": "no reference",
    "x-lasso-short": "no reference",
    # lane verify-coverage-owed (2026-10-21): the rows the audit left owed to
    # the migration lanes; no release record yet.
    "mamba2-decode-session": "unwatched",
    "mamba3-decode-session": "unwatched",
    "training-chunked-lm-head": "unwatched",
    "training-mlp-sessions": "unwatched",
    # lane verify-coverage-20261024: the public-gap lanes of the training
    # family; no release record yet.
    "public-residual-dropout": "unwatched",
    "public-numeric-metadata": "unwatched",
    "svc-gamma-scale": "unwatched",
    # lane verify-gaps-20261022: lanes for the audit's GAP rows; no release
    # record yet.
    "saved-model-host-infer-trees": "unwatched",
    "hf-causal-lm-text": "unwatched",
    "hf-model-surface": "unwatched",
    # GPU only (_one_sided(lane, missing="cpu") in tools/identity_lanes/coverage.py): the CPU
    # training binding has no device array pool.
    "training-device-cross-entropy": "no cpu route",
    "classical-float16-sequences": "unwatched",
    "classical-float64-admission": "no reference",
    # STALE UNTIL THE NEXT RELEASE RECORD (2026-11-07). The 2026-11-05 fixture
    # shrink (tools/identity_break.py LANE_REVISIONS and NON_SIZE_REVISIONS)
    # moved these lanes' fixtures after the shipped table was admitted, so the
    # table's cells describe the old bytes. Each lane leaves this dict when
    # the release record regenerates the table at the new revision.
    "arima-exog-seasonal": "stale reference",
    "arima-seasonal-c": "stale reference",
    "bootstrap": "stale reference",
    "dbscan-weighted": "stale reference",
    "gbdt-adapter-clf": "stale reference",
    "gbdt-binary-columns": "stale reference",
    "gbdt-catboost-defaults": "stale reference",
    "gbdt-class-weights": "stale reference",
    "gbdt-multiclass": "stale reference",
    "gbdt-multiclass-defaults": "stale reference",
    "gbdt-multiclass-offgrid": "stale reference",
    "gbdt-onevsall": "stale reference",
    "gbdt-ordered": "stale reference",
    "gbdt-ordered-bayesian-noise": "stale reference",
    "gbdt-pointwise-l2-bayesian-eval": "stale reference",
    "gbdt-stochastic-arms": "stale reference",
    "gbdt-symmetric": "stale reference",
    "gbdt-symmetric-eval": "stale reference",
    "gbdt-yeti-rank": "stale reference",
    "kmeans-random": "stale reference",
    "kmeans-sqrt": "stale reference",
    "rf-reg-gamma-ig": "stale reference",
    "saved-model-host-infer": "stale reference",
    "sequence-ets": "stale reference",
    "trees-calibrated": "stale reference",
    "trees-stacking-clf": "stale reference",
    "trees-voting-clf": "stale reference",
    "x-cluster-hdbscan-epsilon": "stale reference",
    "x-decomp-eigh-wide-factor-analysis": "stale reference",
    "x-decomp-eigh-wide-fastica": "stale reference",
    "x-decomp-eigh-wide-linalg": "stale reference",
    "x-decomp-eigh-wide-mincovdet": "stale reference",
    "x-decomp-eigh-wide-rotation": "stale reference",
    "x-decomp-manifold": "stale reference",
    "x-decomp-umap-options": "stale reference",
    # lane sc-prep-1 (2026-11-28): the count-data transformers' new lanes; RECORD OWED (the next release record)
    "x-prep-total-count-normalizer": "no reference",
    "x-prep-log1p-transformer": "no reference",
    "x-prep-arcsinh-transformer": "no reference",  # lane sc-cyto-1 (2026-11-29); RECORD OWED
    "x-prep-clipped-standard-scaler": "no reference",
    "x-prep-highly-variable-genes": "no reference",
    "x-prep-regress-out": "no reference",
    # lane sc-scrublet-1 (2026-11-28): the doublet detector's new lane; RECORD OWED (the next release record)
    "x-prep-scrublet": "no reference",
    "x-prep-da-solvers": "stale reference",
    # lane numfix (2026-12-05): LinearDiscriminantAnalysis(solver="svd") refines its SVDs on the data
    # (tools/identity_break.py LANE_REVISIONS "numfix-lda-svd-refine-1"); RECORD OWED at the release
    "x-prep-lda": "stale reference",
    # lane audit-num (2026-12-05): QuadraticDiscriminantAnalysis(solver="svd") refines its eigenpairs on the rows
    # (tools/identity_break.py LANE_REVISIONS "auditnum-qda-svd-refine-1"); RECORD OWED at the release
    "x-prep-qda": "stale reference",
    "x-prep-user-objects": "stale reference",
    "x-prep-nb-weights": "stale reference",
    "x-prep-priors": "stale reference",
    "x-prep-rfe": "stale reference",
    "x-prep-score-edges": "stale reference",
    # 4bbf1cc343 (mamba3 lane) moved the mamba3 fixture to a two-chunk backward
    # (tools/identity_break.py LANE_REVISIONS "norms-near-one-two-chunk-backward-2");
    # the shipped table's cells are at "norms-near-one-1". Leaves this dict when
    # the release record regenerates the table at the new revision.
    "mamba3": "stale reference",
    # lane diverge-state-1 (2026-12-01) moved byte-lm to "steps-2-diverge-state-20261201-1" (tools/identity_break.py
    # LANE_REVISIONS: a CPU step leaves the momentum flags as they were, so the checkpoint part changes on the CPU
    # column); the shipped table's cells are at "steps-2-1". Leaves this dict when the release record regenerates
    # the table.
    "byte-lm": "stale reference",
    # lane smoke3-lanes-tests (2026-11-30): verify-light-1 and verify-strength-1 (2026-11-28) moved these lanes'
    # fixtures (tools/identity_break.py LANE_REVISIONS "verify-light-20261128-2", "steps-1-verify-light-20261128-2",
    # "verify-strength-20261128-1") after the shipped table was admitted; test_host_surface
    # test_public_reference_lanes_are_derived_and_every_pending_reason_is_true named them (verify smoke of
    # 4ee0bc99c7, L40S and Apple). Each leaves this dict when the release record regenerates the table.
    "byte-lm-resident": "stale reference",
    "cross-val": "stale reference",
    "gbdt-adapter-score-weighted": "stale reference",
    "gbdt-categorical-ctr-tables": "stale reference",
    "gbdt-lossguide-newtoncosine": "stale reference",
    "gbdt-parametric-losses": "stale reference",
    "mamba1-int8w": "stale reference",
    "mamba2-bf16w": "stale reference",
    "mamba2-dtlimit": "stale reference",
    "transformer-bf16w": "stale reference",
    "transformer-window": "stale reference",
    "x-ann-tsne-pca": "stale reference",
    "x-cluster-agglo-connectivity": "stale reference",
    "x-cluster-bgmm-covtypes": "stale reference",
    "x-cluster-gmm-options": "stale reference",
    "x-decomp-dict-learning": "stale reference",
    "x-decomp-factor-analysis": "stale reference",
    "x-decomp-fastica": "stale reference",
    "x-decomp-pca-randomized": "stale reference",
    "x-decomp-pls": "stale reference",
    "x-decomp-robust-cov": "stale reference",
    "x-metrics-search": "stale reference",
    "x-sgd-clf-w": "stale reference",
    "x-sgd-reg-sw": "stale reference",
    # w3-fix-13-s2 (2026-11-25): the lanes added since the shipped table
    # (bindings/mojolearn/verify_reference/table.json) was admitted, which
    # tools/lane_accounting.py found in neither the table nor this dict.
    # RECORD OWED: the release's one verification records them (CPU column
    # first, then the GPU columns against it); each leaves this dict when the
    # regenerated table carries its cells. Covered lanes: the family whose
    # binding computes them declares them (derivation:
    # ~/mojolearn-evidence/briefs-20261122/w3-fix-13-s2-map.tsv).
    "agglomerative-fit-predict": "no reference",
    "check-function": "no reference",
    # lane fault-verify (2026-12-02): new lane; RECORD OWED (the release's one verification records it)
    "byte-lm-host-infer-loss": "no reference",
    "fn-lowbit-unpack": "no reference",
    "check-generic-cluster": "no reference",
    "check-generic-decomp": "no reference",
    "check-generic-linear": "no reference",
    "check-generic-neighbors": "no reference",
    "check-generic-kernel": "no reference",
    "check-generic-series": "no reference",
    "check-generic-survx": "no reference",
    "check-generic-causal": "no reference",
    "check-generic-msel": "no reference",
    "check-generic-prep": "no reference",
    "check-generic-sequence": "no reference",
    "check-generic-trees": "no reference",
    "cholesky-profile-jitter": "no reference",
    "dbscan-fit-predict": "no reference",
    "elasticnet-score": "no reference",
    "et-clf-methods": "no reference",
    "fn-catboost-auto-learning-rate": "no reference",
    "fn-chi2": "no reference",
    # lane sc-stats-1 (2026-11-28): new lanes; RECORD OWED (the next release record)
    "fn-rank-genes-groups": "no reference",
    # lane ref-gaps-1 (2026-11-29): new lane; RECORD OWED (the next release record)
    "fn-rank-genes-logreg": "no reference",
    # the nlme family's new lanes (2026-11-29; FOCEI, SAEM, NM-TRAN): RECORD OWED (the next release record)
    "nlme": "no reference",
    "nlme-saem": "no reference",
    "nlme-digest": "no reference",
    "nlme-nmtran": "no reference",
    # lane scorecard-1 (2026-11-29): new lanes; RECORD OWED (the next release record)
    "fn-woe-binning": "no reference",
    "fn-scorecard-points": "no reference",
    "fn-stability-index": "no reference",
    "fn-ks-2samp": "no reference",
    "fn-logistic-inference": "no reference",
    # lane devices-gaps-a (2026-11-29): the IV selection's one-sided lane; RECORD OWED
    "fn-select-features-by-iv": "no reference",
    "x-cluster-harmony": "no reference",
    "fn-rankdata": "no reference",  # lane flowsom-1 (2026-11-29); RECORD OWED
    # lane flowsom-1 (2026-11-29): new lanes; RECORD OWED (the next release record)
    "x-cluster-som": "no reference",
    "x-cluster-flowsom": "no reference",
    "fn-connected-components": "no reference",
    "fn-f-classif": "no reference",
    "fn-f-regression": "no reference",
    "fn-host-predict": "no reference",
    "fn-jl-min-dim": "no reference",
    "fn-kpss-test": "no reference",
    "fn-layer-norm-backward": "no reference",
    "fn-layer-norm-forward": "no reference",
    "fn-linalg-dequantize-int15": "no reference",
    "fn-linalg-dequantize-int8": "no reference",
    "fn-linalg-eigh": "no reference",
    "fn-linalg-from-bf16": "no reference",
    "fn-linalg-matmul": "no reference",
    "fn-linalg-matmul-bf16": "no reference",
    "fn-linalg-matmul-int15": "no reference",
    "fn-linalg-matmul-int8": "no reference",
    "fn-linalg-qr": "no reference",
    "fn-linalg-quantize-int15": "no reference",
    "fn-linalg-quantize-int8": "no reference",
    "fn-linalg-svd": "no reference",
    "fn-linalg-svdvals": "no reference",
    "fn-linalg-to-bf16": "no reference",
    "fn-lstsq": "no reference",
    "fn-lu-factor": "no reference",
    "fn-lu-solve": "no reference",
    "fn-metrics-accuracy-score": "no reference",
    "fn-metrics-adjusted-mutual-info-score": "no reference",
    "fn-metrics-adjusted-rand-score": "no reference",
    "fn-metrics-auc": "no reference",
    "fn-metrics-average-precision-score": "no reference",
    "fn-metrics-balanced-accuracy-score": "no reference",
    "fn-metrics-brier-score-loss": "no reference",
    "fn-metrics-calinski-harabasz-score": "no reference",
    "fn-metrics-class-likelihood-ratios": "no reference",
    "fn-metrics-classification-report": "no reference",
    "fn-metrics-cohen-kappa-score": "no reference",
    "fn-metrics-completeness-score": "no reference",
    "fn-metrics-confusion-matrix": "no reference",
    "fn-metrics-contingency-matrix": "no reference",
    "fn-metrics-coverage-error": "no reference",
    "fn-metrics-d2-absolute-error-score": "no reference",
    "fn-metrics-d2-brier-score": "no reference",
    "fn-metrics-d2-log-loss-score": "no reference",
    "fn-metrics-d2-pinball-score": "no reference",
    "fn-metrics-d2-tweedie-score": "no reference",
    "fn-metrics-davies-bouldin-score": "no reference",
    "fn-metrics-dcg-score": "no reference",
    "fn-metrics-det-curve": "no reference",
    "fn-metrics-entropy": "no reference",
    "fn-metrics-explained-variance-score": "no reference",
    "fn-metrics-f1-score": "no reference",
    "fn-metrics-fbeta-score": "no reference",
    "fn-metrics-fowlkes-mallows-score": "no reference",
    "fn-metrics-hamming-loss": "no reference",
    "fn-metrics-hinge-loss": "no reference",
    "fn-metrics-homogeneity-completeness-v-measure": "no reference",
    "fn-metrics-homogeneity-score": "no reference",
    "fn-metrics-jaccard-score": "no reference",
    "fn-metrics-kl-divergence": "no reference",
    "fn-metrics-label-ranking-average-precision-score": "no reference",
    "fn-metrics-label-ranking-loss": "no reference",
    "fn-metrics-log-loss": "no reference",
    "fn-metrics-matthews-corrcoef": "no reference",
    "fn-metrics-max-error": "no reference",
    "fn-metrics-mean-absolute-error": "no reference",
    "fn-metrics-mean-absolute-percentage-error": "no reference",
    "fn-metrics-mean-gamma-deviance": "no reference",
    "fn-metrics-mean-pinball-loss": "no reference",
    "fn-metrics-mean-poisson-deviance": "no reference",
    "fn-metrics-mean-squared-error": "no reference",
    "fn-metrics-mean-squared-log-error": "no reference",
    "fn-metrics-mean-tweedie-deviance": "no reference",
    "fn-metrics-median-absolute-error": "no reference",
    "fn-metrics-multilabel-confusion-matrix": "no reference",
    "fn-metrics-mutual-info-score": "no reference",
    "fn-metrics-ndcg-score": "no reference",
    "fn-metrics-normalized-mutual-info-score": "no reference",
    "fn-metrics-pair-confusion-matrix": "no reference",
    "fn-metrics-precision-recall-curve": "no reference",
    "fn-metrics-precision-recall-fscore-support": "no reference",
    "fn-metrics-precision-score": "no reference",
    "fn-metrics-r2-score": "no reference",
    "fn-metrics-rand-score": "no reference",
    "fn-metrics-recall-score": "no reference",
    "fn-metrics-roc-auc-score": "no reference",
    "fn-metrics-roc-curve": "no reference",
    "fn-metrics-root-mean-squared-error": "no reference",
    "fn-metrics-root-mean-squared-log-error": "no reference",
    "fn-metrics-silhouette-samples": "no reference",
    "fn-metrics-silhouette-score": "no reference",
    "fn-metrics-top-k-accuracy-score": "no reference",
    "fn-metrics-trustworthiness": "no reference",
    "fn-metrics-v-measure-score": "no reference",
    "fn-metrics-zero-one-loss": "no reference",
    "fn-msel-check-cv": "no reference",
    "fn-msel-cross-val-predict": "no reference",
    "fn-msel-cross-val-score": "no reference",
    "fn-msel-cross-validate": "no reference",
    "fn-msel-default-folds": "no reference",
    "fn-msel-learning-curve": "no reference",
    "fn-msel-permutation-test-score": "no reference",
    "fn-msel-scorers": "no reference",
    "fn-msel-split-descriptor": "no reference",
    "fn-msel-train-test-split": "no reference",
    "fn-msel-validation-curve": "no reference",
    "fn-mutual-info-classif": "no reference",
    "fn-mutual-info-regression": "no reference",
    "fn-r-regression": "no reference",
    "fn-randomized-svd": "no reference",
    "fn-refine": "no reference",
    "fn-resample-bootstrap": "no reference",
    "fn-resample-indices": "no reference",
    "fn-resample-monte-carlo": "no reference",
    "fn-resample-permutation-test": "no reference",
    "fn-resample-resample": "no reference",
    "fn-select-d": "no reference",
    "fn-solve": "no reference",
    "fn-sparse-encode": "no reference",
    "fn-spectral-embedding": "no reference",
    "fn-training-accumulate-grads": "no reference",
    "fn-training-chunked-lm-head-loss": "no reference",
    "fn-training-clip-grad-norm": "no reference",
    "fn-training-cross-entropy": "no reference",
    "fn-training-embedding-backward": "no reference",
    "fn-training-embedding-forward": "no reference",
    "fn-training-linear-backward": "no reference",
    "fn-training-linear-forward": "no reference",
    "fn-training-mlp-inference-sessions": "no reference",
    "fn-training-residual-dropout": "no reference",
    "fn-training-residual-dropout-backward": "no reference",
    "fn-training-rms-norm-backward": "no reference",
    "fn-training-rms-norm-forward": "no reference",
    "generic-attrs-cluster": "no reference",
    "generic-attrs-decomp": "no reference",
    "generic-attrs-linear": "no reference",
    "generic-attrs-neighbors": "no reference",
    "generic-attrs-other": "no reference",
    "generic-attrs-kernel": "no reference",
    "generic-attrs-series": "no reference",
    "generic-attrs-survival": "no reference",
    "generic-attrs-survx": "no reference",
    "generic-attrs-causal": "no reference",
    "generic-attrs-seqmc": "no reference",
    "generic-attrs-geostat": "no reference",
    "generic-attrs-tokenizer": "no reference",
    "generic-attrs-msel": "no reference",
    "generic-attrs-prep": "no reference",
    "generic-attrs-sequence": "no reference",
    "generic-attrs-trees": "no reference",
    "generic-digest-cluster": "no reference",
    "generic-digest-decomp": "no reference",
    "generic-digest-linear": "no reference",
    "generic-digest-neighbors": "no reference",
    "generic-digest-kernel": "no reference",
    "generic-digest-series": "no reference",
    "generic-digest-survival": "no reference",
    "generic-digest-survx": "no reference",
    "generic-digest-causal": "no reference",
    "generic-digest-seqmc": "no reference",
    "generic-digest-geostat": "no reference",
    "generic-digest-msel": "no reference",
    "generic-digest-prep": "no reference",
    "generic-digest-sequence": "no reference",
    "generic-digest-trees": "no reference",
    "generic-params-cluster": "no reference",
    "generic-params-decomp": "no reference",
    "generic-params-linear": "no reference",
    "generic-params-neighbors": "no reference",
    "generic-params-kernel": "no reference",
    "generic-params-series": "no reference",
    "generic-params-survx": "no reference",
    "generic-params-seqmc": "no reference",
    "generic-params-msel": "no reference",
    "generic-params-prep": "no reference",
    "generic-params-sequence": "no reference",
    "generic-params-trees": "no reference",
    "generic-pickle-cluster": "no reference",
    "generic-pickle-decomp": "no reference",
    "generic-pickle-linear": "no reference",
    "generic-pickle-neighbors": "no reference",
    "generic-pickle-other": "no reference",
    "generic-pickle-kernel": "no reference",
    "generic-pickle-series": "no reference",
    "generic-pickle-survival": "no reference",
    "generic-pickle-survx": "no reference",
    "generic-pickle-causal": "no reference",
    "generic-pickle-seqmc": "no reference",
    "generic-pickle-geostat": "no reference",
    "generic-pickle-tokenizer": "no reference",
    "generic-pickle-msel": "no reference",
    "generic-pickle-prep": "no reference",
    "generic-pickle-sequence": "no reference",
    "generic-pickle-trees": "no reference",
    "gmm-fit-predict": "no reference",
    "gmm-methods": "no reference",
    "gp-score": "no reference",
    "gp-fingerprint": "no reference",  # lane untangle-1; RECORD OWED
    "gpc-methods": "no reference",
    "hdbscan-fit-predict": "no reference",
    "holtwinters-methods": "no reference",
    "iforest-decision-function": "no reference",
    "iforest-fit-predict": "no reference",
    "kde-score": "no reference",
    "kernel-ridge-laplacian-fit-transform": "no reference",
    "kernel-ridge-score": "no reference",
    "knn-clf-score": "no reference",
    "lasso-score": "no reference",
    "linear-svc-score": "no reference",
    "linear-svr-score": "no reference",
    "m-autoarima-predict": "no reference",
    "m-dart-score": "no reference",
    "m-dt-reg-methods": "no reference",
    "m-et-reg-methods": "no reference",
    "m-gbdt-readbacks": "no reference",
    "m-gridsearch-methods": "no reference",
    "m-huber-score": "no reference",
    "m-isomap-reconstruction-error": "no reference",
    "m-kmeans-fit-predict": "no reference",
    "m-kmeans-score": "no reference",
    "m-knn-reg-score": "no reference",
    "m-linear-ridge-score": "no reference",
    "m-multioutput-clf-score": "no reference",
    "m-multioutput-ridge-score": "no reference",
    "m-prophet-add-seasonality": "no reference",
    "m-rf-methods": "no reference",
    "m-robust-cov-methods": "no reference",
    "m-stacking-reg-calls": "no reference",
    "m-svr-gamma-scale-score": "no reference",
    "m-voting-clf-calls": "no reference",
    "nn-ep-cnn-fits": "no reference",
    "nn-ep-cnn-layers": "no reference",
    "nn-ep-embedding": "no reference",
    "nn-ep-layernorm": "no reference",
    "nn-ep-mamba-blocks": "no reference",
    "nn-ep-moe": "no reference",
    "nn-ep-rnn-state": "no reference",
    "nn-ep-sequential-conv": "no reference",
    "nn-ep-sequential-dense": "no reference",
    "nn-ep-sequential-lm": "no reference",
    "nn-ep-transformer-block": "no reference",
    "nn-pg-array": "no reference",
    "nn-pg-bpe-decode": "no reference",
    "nn-pg-causal-lm": "no reference",
    "numeric-profile-parts": "no reference",  # fixed15-parts-verify (2026-11-25): RECORD OWED
    "nn-pg-imported-program": "no reference",
    "nn-pg-program-decode": "no reference",
    "nn-pg-session-blocks": "no reference",
    "ops-scan-cell": "no reference",  # nn-blocks-scan (2026-11-25)
    "nn-tr-byte-lm": "no reference",
    "nn-tr-generator": "no reference",
    "nn-tr-optim-state": "no reference",
    "nn-tr-schedules": "no reference",
    "nn-tr-seqopt-state": "no reference",
    "ops-per-step-weighted-embedding": "no reference",  # lane rnn-parity-B (2026-11-25)
    # lane rnn-parity-c (2026-11-25): the loss fold's 2-vs-20 claim; RECORD OWED at the release's one verification
    "ops-loss-fold-num-den": "no reference",
    "ops-param-groups": "no reference",  # nn-blocks-pg (2026-11-25)
    "ops-param-groups-program-fit": "no reference",  # nn-blocks-pg
    "training-param-groups": "no reference",  # nn-blocks-pg
    # nn-blocks-pgseq begin
    "sequential-param-groups": "no reference",
    "training-param-groups-device": "no cpu route",  # _one_sided(missing="cpu") in nn_pgseq.py (w3-integrate-10)
    # nn-blocks-pgseq end
    "ops-batch-source-resume": "no reference",  # batch-source (2026-11-25)
    "ops-composed-cases": "no reference",  # session-ops-verify (2026-11-25): the composed-model cases
    "psd-arima": "no reference",
    "psd-cross-val": "no reference",
    "psd-forecast-arima": "no reference",
    "psd-forecast-holtwinters": "no reference",
    "psd-gpc": "no reference",
    "psd-holtwinters": "no reference",
    "psd-queries-kde": "no reference",
    "psd-queries-knn": "no reference",
    "psd-reference-proba": "no reference",
    "psd-scaler": "no reference",
    "psd-scaler-minmax": "no reference",
    "public-theta-variants-forecast": "no reference",
    "qn-absolute-score": "no reference",
    "rbf-sampler-fit-transform": "no reference",
    "sequence-croston-forecast": "no reference",
    "sequence-ets-forecast": "no reference",
    "sequence-theta-forecast": "no reference",
    "spectral-embedding-fit-transform": "no reference",
    # lane sc-graph-1 (2026-11-28): RECORD OWED (the next release record)
    "spectral-diffmap": "no reference",
    # lane sc-dpt-1 (2026-11-28): RECORD OWED (the next release record)
    "spectral-dpt": "no reference",
    "spectral-fit-predict": "no reference",
    "trees-adaboost-clf-methods": "no reference",
    "trees-adaboost-reg-score": "no reference",
    "trees-bagging-clf-score": "no reference",
    "trees-bagging-reg-score": "no reference",
    "trees-calibrated-score": "no reference",
    "trees-dt-clf-methods": "no reference",
    "trees-onevsrest-score": "no reference",
    "trees-random-embedding-fit-transform": "no reference",
    "trees-stacking-clf-fit-transform": "no reference",
    "trees-stacking-clf-score": "no reference",
    "trees-voting-reg-fit-transform": "no reference",
    "trees-voting-reg-methods": "no reference",
    "tsvd-inverse-fit-transform": "no reference",
    "umap-fit-transform": "no reference",
    # lane sc-leftovers-1 (2026-11-28): RECORD OWED (the next release record)
    "umap-neighbors-graph": "no reference",
    "umap-neighbors-graph-ivf": "no reference",
    # lane sc-umap-graph-1 (2026-11-28): RECORD OWED (the next release record)
    "umap-supplied-graph": "no reference",
    "x-ard-score": "no reference",
    "x-bayes-ridge-score": "no reference",
    "x-cluster-affinity-propagation-fit-predict": "no reference",
    "x-cluster-bgmm-fit-predict": "no reference",
    "x-cluster-bgmm-score": "no reference",
    "x-cluster-bisecting-kmeans-fit-calls": "no reference",
    "x-cluster-bisecting-kmeans-score": "no reference",
    "x-cluster-meanshift-fit-predict": "no reference",
    "x-cluster-minibatch-kmeans-fit-calls": "no reference",
    "x-cluster-minibatch-kmeans-score": "no reference",
    "x-cluster-optics-fit-predict": "no reference",
    "x-decomp-dict-learning-inverse": "no reference",
    "x-decomp-eigh-wide-kpca-fit": "no reference",
    "x-decomp-factor-analysis-score": "no reference",
    "x-decomp-ipca-fit-calls": "no reference",
    "x-decomp-lda-fit-calls": "no reference",
    "x-decomp-lda-perplexity": "no reference",
    "x-decomp-pls-fit-calls": "no reference",
    "x-decomp-robust-cov-fit-predict": "no reference",
    "x-decomp-sparse-pca-fit-calls": "no reference",
    "x-decomp-srp-fit-calls": "no reference",
    "x-enet-cv-score": "no reference",
    "x-glm-gamma-score": "no reference",
    "x-glm-poisson-score": "no reference",
    "x-glm-tweedie-score": "no reference",
    "x-isotonic-fit-transform": "no reference",
    "x-isotonic-methods": "no reference",
    "x-lars-score": "no reference",
    "x-lasso-cv-score": "no reference",
    "x-lasso-lars-score": "no reference",
    "x-logistic-cv-score": "no reference",
    "x-neighbors-additive-chi2-fit-transform": "no reference",
    "x-neighbors-knn-imputer-fit-transform": "no reference",
    "x-neighbors-label-propagation-score": "no reference",
    "x-neighbors-label-spreading-score": "no reference",
    "x-neighbors-lof-decision-function": "no reference",
    "x-neighbors-louvain-fit-predict": "no reference",
    # lane leiden-umap-1 (2026-11-28): new Leiden lanes; RECORD OWED (the next release record)
    "x-neighbors-leiden": "no reference",
    "x-neighbors-leiden-fit-predict": "no reference",
    # lane sc-graph-1 (2026-11-28): the single-cell graph lanes; RECORD OWED (the next release record)
    "x-neighbors-snn": "no reference",
    "x-neighbors-paga": "no reference",
    # lane chem-graph-1 (2026-11-29): RECORD OWED (the next release record)
    "x-neighbors-fingerprint": "no reference",
    # lane spatial-1 (2026-11-29): spatial_neighbors; RECORD OWED (the next release record)
    "x-neighbors-spatial-neighbors": "no reference",
    # lane spatial-2 (2026-11-29): the spatial statistics; RECORD OWED (the next release record)
    "x-neighbors-spatial-autocorr": "no reference",
    "x-neighbors-spatial-ripley": "no reference",
    "x-neighbors-spatial-nhood": "no reference",
    # lane chem-graph-2 (2026-11-29): RECORD OWED (the next release record)
    "x-neighbors-fingerprint-knn": "no reference",
    # lane sc-cyto-2 (2026-11-29): PhenoGraph; RECORD OWED (the next release record)
    "x-neighbors-phenograph": "no reference",
    "x-neighbors-nearest-centroid-score": "no reference",
    "x-neighbors-ocsvm-fit-predict": "no reference",
    "x-neighbors-ocsvm-score-samples": "no reference",
    "x-neighbors-poly-sketch-fit-transform": "no reference",
    "x-neighbors-skewed-chi2-fit-transform": "no reference",
    "x-neighbors-svc-multiclass-score": "no reference",
    "x-neighbors-svgp-score": "no reference",
    "x-pa-clf-score": "no reference",
    "x-pa-reg-score": "no reference",
    "x-perceptron-score": "no reference",
    "x-prep-bernoulli-nb-methods": "no reference",
    "x-prep-binarizer-fit-transform": "no reference",
    "x-prep-categorical-nb-methods": "no reference",
    "x-prep-complement-nb-methods": "no reference",
    "x-prep-encoder-categories-fit-transform": "no reference",
    "x-prep-gaussian-nb-methods": "no reference",
    "x-prep-inverse-transforms-fit-transform": "no reference",
    "x-prep-iterative-imputer-fit": "no reference",
    "x-prep-label-encoder-inverse": "no reference",
    "x-prep-lda-methods": "no reference",
    "x-prep-maxabs-scaler-fit-transform": "no reference",
    "x-prep-mi-discrete-fit-transform": "no reference",
    "x-prep-multilabel-binarizer-fit-calls": "no reference",
    "x-prep-multinomial-nb-methods": "no reference",
    "x-prep-normalizer-fit-transform": "no reference",
    "x-prep-qda-methods": "no reference",
    "x-prep-robust-scaler-fit-transform": "no reference",
    "x-prep-score-edges-rfe-fit-transform": "no reference",
    "x-prep-score-edges-rfe-methods": "no reference",
    "x-prep-simple-imputer-fit-transform": "no reference",
    "x-prep-spline-options-fit-transform": "no reference",
    "x-prep-variance-threshold-fit-transform": "no reference",
    "x-quantile-score": "no reference",
    "x-ridge-clf-score": "no reference",
    "x-ridge-cv-score": "no reference",
    "x-sgd-clf-score": "no reference",
    "x-sgd-ocsvm-score-samples": "no reference",
    "x-sgd-reg-score": "no reference",
    # w3-fix-13-s2 (2026-11-25): _one_sided(<lane>, missing="cpu") in the harness: the CPU
    # column records them n/a:one-sided by name, so they are not covered.
    "nn-ep-embedding-device": "no cpu route",
    "nn-tr-optim-resident": "no cpu route",
    "psd-boosting": "no cpu route",
    "psd-boosting-reg": "no cpu route",
    "psd-byte-lm": "no cpu route",
    "psd-byte-lm-corpus": "no cpu route",
    "psd-byte-lm-model-pool": "no cpu route",
    "psd-byte-lm-offload": "no cpu route",
    "psd-byte-lm-worker": "no cpu route",
    "psd-causal-lm": "no cpu route",
    "psd-causal-lm-text": "no cpu route",
    "numeric-profile-parallel-default": "no cpu route",  # fixed15-parts-verify (2026-11-25): GPU RECORD OWED
    "psd-cd": "no cpu route",
    "psd-cholesky": "no cpu route",
    "psd-dbscan": "no cpu route",
    "psd-feature-freq": "no cpu route",
    "psd-forest-pool": "no cpu route",
    "psd-gmm": "no cpu route",
    "psd-gp": "no cpu route",
    "psd-gram": "no cpu route",
    "psd-gram-pca": "no cpu route",
    "psd-graph-agglomerative": "no cpu route",
    "psd-graph-umap": "no cpu route",
    "psd-hdbscan": "no cpu route",
    "psd-iforest": "no cpu route",
    "psd-kernel-ridge": "no cpu route",
    "psd-kmeans": "no cpu route",
    "psd-logistic": "no cpu route",
    "psd-nystroem": "no cpu route",
    "psd-ordered-rmse": "no cpu route",
    "psd-rbf-sampler": "no cpu route",
    "psd-resample": "no cpu route",
    "psd-svm": "no cpu route",
    # lane pk-ode-1 (2026-11-29): new lanes; RECORD OWED (the next release record)
    "fn-pkpd-expm": "no reference",
    "fn-pkpd-expm-multiply": "no reference",
    "fn-pkpd-simulate-analytic": "no reference",
    "fn-pkpd-simulate-expm": "no reference",
    "fn-pkpd-simulate-rk45": "no reference",
    "fn-pkpd-simulate-bdf": "no reference",
    # the manifest's nf families (nf-integrate-1, 2026-12-01)
    "fn-pharmadev-nca": "no reference",
    "fn-pharmadev-bioequivalence": "no reference",
    "fn-pharmadev-drm": "no reference",
    "fn-pharmadev-pbpk": "no reference",
    "fn-mcrisk-bs": "no reference",
    "fn-mcrisk-iv": "no reference",
    "fn-mcrisk-sde": "no reference",
    "fn-mcrisk-price": "no reference",
    "fn-mcrisk-american": "no reference",
    "fn-mcrisk-var": "no reference",
    "fn-mcrisk-mcvar": "no reference",
    "fn-mcrisk-copula": "no reference",
    "fn-mcrisk-copula-digest": "no reference",  # lane verify-new-api (declared by lane tfix3-c)
    "fn-geostat-variogram": "no reference",
    "fn-geostat-fit": "no reference",
    "fn-geostat-kriging": "no reference",
    "fn-geostat-local": "no reference",
    "chem-read": "no reference",
    "chem-morgan": "no reference",
    "chem-paths": "no reference",
    "chem-descriptors": "no reference",
    "chem-select": "no reference",
    # lane tfix3-c (2026-12-06): fixtures and products that moved past the shipped table's revision since it was
    # written (LANE_REVISIONS: class-weight cells, r17 lanczos / ivf-coarse, nf-neural-ops' shared graph body,
    # the trees / ANN / spectral revisions); test_host_surface refused them as still public. The next release
    # record clears each (RECORD OWED); a lane leaves this block the day the shipped table carries its revision.
    "gbdt-bfa-quantile": "stale reference",
    "gbdt-border-types": "stale reference",
    "gbdt-depthwise": "stale reference",
    "gbdt-exact-mae": "stale reference",
    "gbdt-ordered-rmse": "stale reference",
    "ivf": "stale reference",
    "ivf-euclidean": "stale reference",
    "ivf-extend": "stale reference",
    "ivf-filter": "stale reference",
    "logistic": "stale reference",
    "spectral": "stale reference",
    "spectral-embedding": "stale reference",
    "spectral-precomputed": "stale reference",
    "trees-adaboost-clf": "stale reference",
    "trees-adaboost-reg": "stale reference",
    "trees-bagging-clf": "stale reference",
    "trees-bagging-reg": "stale reference",
    "trees-oob-cv-link": "stale reference",
    "umap": "stale reference",
    "x-ann-filter": "stale reference",
    "x-ann-ivf-pq": "stale reference",
    "x-ann-ivf-rabitq": "stale reference",
    "x-ann-ivf-sq": "stale reference",
    "x-cluster-spectral-affinities": "stale reference",
    "x-cnn-gcn": "stale reference",
    "x-cnn-gnn-options": "stale reference",
    "x-cnn-sage": "stale reference",
    "x-cnn-trainer": "stale reference",
    "x-decomp-spectral-rbf": "stale reference",
    }
# lane/lowbit-int15 (2026-09-29) held gemm-int15 here until a release record
# carried it. ADMITTED 2026-10-08 (lane rehearsal-suite-green): the shipped
# table carries its cells now, so test_public_reference_lanes_are_derived_and_
# every_pending_reason_is_true refused the hold as untrue.
# gbdt-class-weights and gbdt-multiclass-offgrid have CPU columns (lane/
# fix-cpu-column2) and shipped table cells, so they are covered GBDT lanes
# (the gbdt family's training_lanes), not holds.
# The expansion lanes' pending lanes (`_surface_<lane>.py`; see EXPANSION_LANES).
PUBLIC_PENDING_LANES = _merge_expansion("PUBLIC_PENDING_LANES", PUBLIC_PENDING_LANES)


def public_reference_lanes():
    """THE LANES AN INSTALLED WHEEL CAN CHECK, on a CPU-only install, as
    `python -m mojolearn verify --all` and `python -m mojolearn identity`
    select them.

    Until 2026-09-16 this was eight hand-named probes plus the tokenizer, and
    then thirty-nine after lane/expose-inference-surface measured thirty more.
    Both lists were bounded by the same thing: a lane whose host binding was
    not in the wheel could not be re-run on the machine it was installed on,
    whatever the shipped table said. Every host family ships now (see the
    module docstring), so the limit is no longer what is installed but what
    can be honestly compared: a covered lane, in a release record's scope,
    with a reference in the shipped table, WATCHED to read clean by a CPU-only
    run at this commit.

    It is DERIVED, never hand-listed, so a lane that gains a CPU path joins on
    the day it is declared, and one that cannot be compared is held back in
    `PUBLIC_PENDING_LANES` with the reason written down. The promotion rule
    lane/expose-inference-surface set is kept: a lane is public only because a
    run was watched to read IDENTICAL for it, which is why every lane this
    returns is in a measured run, and why
    `PUBLIC_REFERENCE_CANDIDATES` stays out until its own condition is met.
    """
    lanes = [lane for lane in covered_lanes()
             if not lane.startswith(PUBLIC_INAPPLICABLE_PREFIXES)
             and not pending_blocks_comparison(lane)
             and lane not in PUBLIC_HOST_ONLY_LANES]
    # Host-only execution still needs an admitted reference to compare. A
    # newly declared host probe remains pending until that evidence exists.
    return lanes + [lane for lane in PUBLIC_HOST_ONLY_LANES
                    if not pending_blocks_comparison(lane)]


def pending_blocks_comparison(lane, device_class="cpu"):
    """The `PUBLIC_PENDING_LANES` reason for `lane`, when that reason means the
    verifier cannot COMPARE it here, else None.

    THIS IS THE WHOLE OF WHAT A PENDING REASON STILL DECIDES
    (2026-09-20). It used to decide visibility -- every entry in the dict was
    removed from the public set, whatever its reason said. Now only three
    classes of reason block the comparison, and the rest are caveats carried
    beside a lane the verifier runs and reports honestly:

      no reference     nothing to compare against; every part would read OWED
      no cpu route     this box is the wrong box and always will be
      stale reference  the reference describes different bytes

    `PUBLIC_REFERENCE_CANDIDATES` is deliberately absent. It held lanes that
    pass every static condition and are waiting on a condition of their own;
    waiting is not a reason to refuse a user the comparison.
    """
    why = PUBLIC_PENDING_LANES.get(lane)
    if why is None:
        return None
    if any(why.startswith(r) for r in PUBLIC_PENDING_OWED_REASONS):
        return why
    if any(why.startswith(r) for r in PUBLIC_PENDING_STALE_REASONS):
        return why
    if device_class == "cpu" and any(why.startswith(r)
                                     for r in PUBLIC_PENDING_CPU_INAPPLICABLE_REASONS):
        return why
    return None


def inapplicable_prefix_reason(lane):
    """The sentence for the `PUBLIC_INAPPLICABLE_PREFIXES` prefix `lane` starts
    with, or None. Raises when a prefix carries no sentence, which is the
    whole point: adding a prefix without saying why would put its lanes back
    into silent absence."""
    for prefix in PUBLIC_INAPPLICABLE_PREFIXES:
        if lane.startswith(prefix):
            try:
                return PUBLIC_INAPPLICABLE_PREFIX_REASONS[prefix]
            except KeyError:
                raise RuntimeError(
                    f"host_surface: PUBLIC_INAPPLICABLE_PREFIXES carries {prefix!r} but "
                    f"PUBLIC_INAPPLICABLE_PREFIX_REASONS does not say why. Every lane under "
                    f"that prefix would vanish from `verify --all` with no reason given, "
                    f"which is the defect lane/verifier-full-exposure exists to remove."
                ) from None
    return None


def lane_exposure(lanes, device_class="cpu"):
    """EVERY LANE ACCOUNTED FOR:
    `{lane: {"status", "reason", "exposed", "comparable"}}` over `lanes`,
    which is meant to be the whole harness lane list.

    THE DEFECT THIS REPLACES (lane/verifier-full-exposure, 2026-09-20). The
    identity harness defines 262 lanes; the shipped verifier exposed 186. The
    other 76 -- 59 under `PUBLIC_INAPPLICABLE_PREFIXES` and 17 held in
    `PUBLIC_PENDING_LANES` -- were not reported as anything. They were
    simply not in the set, so `verify --all` printed a lane count that was the
    number it ran and said nothing about the number it did not, and a user
    reading `186 lanes` had no way to find out that a fifth of the harness was
    missing or why. A silently absent lane is indistinguishable from a lane
    that does not exist, and both are indistinguishable from one that passed.

    TWO DIFFERENT QUESTIONS, TWO FLAGS, because conflating them is what let 59
    lanes disappear behind one prefix:

      `exposed`     is this lane part of the public surface -- something the
                    shipped verifier knows about, names, and stands behind?
      `comparable`  does the verifier RUN it and compare it against the
                    shipped table on this box?

    A `par-*` driver is `exposed` and not `comparable`. It is a real lane of a
    real shipped feature, and the honest thing to tell a user on one device is
    what it claims and why this box cannot state it -- not to omit it, which
    reads exactly like a library that is smaller than it is. Statuses:

      EXPOSED         exposed and comparable: the verifier runs and compares it
      NOT APPLICABLE  exposed, not comparable, and NO run on this hardware
                      could make it comparable. The `par-*` drivers, whose
                      claim is about two devices while `verify` is always a
                      one-device run. Nothing is unknown, so it does not gate
      OWED            not exposed: it could be run and every part would read
                      OWED, because no committed record carries a hash for it
      HELD            not exposed: held out on a named condition that running
                      it would not settle
      UNDECLARED      nothing in this manifest says anything about it. This is
                      the failure state, not a category: `tools/
                      lane_accounting.py` refuses it.

    THE PREFIX IS TESTED BEFORE THE PUBLIC SET, deliberately. It used to be
    the other way round, when the prefix meant "not public"; now that a `par-`
    lane can be both public and inapplicable, asking the public set first
    would call it EXPOSED and claim the verifier compares something it does
    not.
    """
    public = set(public_reference_lanes())
    out = {}
    for lane in lanes:
        note = PUBLIC_PENDING_LANES.get(lane)
        prefix_reason = inapplicable_prefix_reason(lane)
        if prefix_reason is not None:
            row = dict(status=LANE_NOT_APPLICABLE, reason=prefix_reason, comparable=False)
        else:
            blocking = pending_blocks_comparison(lane, device_class)
            if blocking is None:
                # `public_reference_lanes()` is derived from `covered_lanes()`,
                # which is the CPU TRAINING surface, so it is the right test on
                # a CPU-only install and the WRONG one anywhere else: a GPU
                # install runs every lane the harness defines
                # (`select_lanes` sets `allowed = all_lanes` there). Measured
                # 2026-09-20 on an Apple M4: `mamba1-decode-session` and
                # `transformer-decode-session` read UNDECLARED, the gate's
                # failure state, purely because they have no CPU route -- on
                # the one class of box where they run fine.
                #
                # UNDECLARED therefore only fires for `device_class == "cpu"`,
                # which is what `tools/lane_accounting.py` checks with, so the
                # state stays reachable exactly where it is meant to catch a
                # manifest gap.
                known = lane in public or device_class != "cpu"
                row = (dict(status=LANE_EXPOSED, reason=None, comparable=True)
                       if known else
                       dict(status=LANE_UNDECLARED, reason=None, comparable=False))
            elif any(blocking.startswith(r) for r in PUBLIC_PENDING_OWED_REASONS):
                row = dict(status=LANE_OWED, comparable=False,
                           reason="no committed record carries a hash for this lane, so every "
                                  "part of it would read OWED; owed: a release record that runs it")
            elif any(blocking.startswith(r) for r in PUBLIC_PENDING_CPU_INAPPLICABLE_REASONS):
                row = dict(status=LANE_NOT_APPLICABLE, comparable=False,
                           reason="no CPU route: this lane's public surface refuses by name on a "
                                  "CPU-only install, so no run on this box could ever compare it. "
                                  "A GPU install compares it like any other lane")
            else:
                row = dict(status=LANE_HELD, reason=blocking, comparable=False)
        # EVERY LANE IS PUBLIC. `exposed` is no longer a decision, it is an
        # invariant, and `tools/lane_accounting.py` fails when it is not True
        # for every lane the harness defines.
        row["exposed"] = True
        row["note"] = note
        out[lane] = row
    return out


def public_lane_scope(lanes):
    """THE PUBLIC SURFACE: every lane in `lanes`, because nothing is hidden.

    It is a function rather than `list(lanes)` so the claim has somewhere to
    be checked. `tools/lane_accounting.py` requires it to equal the harness's
    own lane list, which is what fails the day somebody reintroduces a filter.
    """
    exposure = lane_exposure(lanes)
    return [lane for lane in lanes if exposure[lane]["exposed"]]


def comparable_lanes(lanes, device_class="cpu"):
    """The lanes in `lanes` the verifier RUNS and COMPARES on this class of
    box. The narrow question `public_reference_lanes()` used to answer for a
    CPU install, asked over the harness's real lane list."""
    exposure = lane_exposure(lanes, device_class)
    return [lane for lane in lanes if exposure[lane]["comparable"]]


#: Public reference lanes of a shipped host family with no GPU path to cover,
#: {lane: family} (2026-09-15). The tokenizer lane loads the synthetic
#: vocabulary the harness trains itself, so it needs no vocabulary file on the
#: install. Since lane/cpu-verifier-gaps-7 it is also a covered lane, which
#: the full CPU gate runs; this list is the inference wheel's reference set.
#: It is public though no record carries its hashes yet (the GPT-2 table left
#: the tree and the lane now loads the synthetic vocabulary the harness trains
#: itself), so its parts read OWED until the next record. It was public before
#: lane/ship-cpu-host-families widened the set and narrowing it would be a
#: regression, which is why the derivation adds it back rather than deriving
#: it: it is the one public lane a run selects without comparing.
# BPE vocabulary training and fold construction are pure host operations.
# Vocabulary serialization and corpus preparation also run on the host, but
# use the shipped tokenizer binding to encode and decode. Their replay and
# both negative controls are recorded in 2026-09-18_tokenized-corpus; this is
# CPU-only evidence, not a claim of independent GPU implementation equality.
# Missing reference hashes must still read OWED.
# None means pure Python: no native host binding is required. bpe-trainer
# names the tokenizer family since lane/bpe-builder-native (2026-09-18):
# BpeVocabularyTrainer trains through that binding's bpe_train by default and
# falls back to the pure Python reference only when the binding lacks it.
# cross-val-folds still exercises the Python fold reference, but its
# split_descriptor arm now reaches _native_default_folds: fold_ids and
# select_fold_i64 are host helpers supplied by core, including on GPU installs.
# Calling that lane pure Python would hide its real native dependency.
PUBLIC_HOST_ONLY_LANES = {"tokenizer": "tokenizer", "bpe-trainer": "tokenizer",
                          "cross-val-folds": "core", "bpe-vocabulary": "tokenizer",
                          "tokenized-corpus": "tokenizer", "cross-vendor-fold": "tokenizer"}

#: Lanes that PASS every static condition for `public_reference_lanes()` and
#: are not in it (lane/expose-inference-surface, 2026-09-16). Each one:
#:
#:   * is a lane tools/identity_break.py defines;
#:   * is in `record_covered_lanes()`, so it is diffed against
#:     TRAINING_GPU_COLUMNS rather than a fix record;
#:   * has a real (not `n/a`, not conflicted) train reference in the shipped
#:     table `mojolearn/verify_reference/table.json` on ALL NINE fixtures,
#:     so it can read IDENTICAL rather than OWED;
#:   * already carries a `cpu` column in that table, so some CPU box has
#:     reproduced it once;
#:   * has all nine fixtures on ALL THREE of TRAINING_GPU_COLUMNS, so the
#:     `identity` command's `--require-columns 4` can be met. This condition
#:     was added after the fact: `svc-poly` met every other one and was in
#:     this list until the columns were counted, and its cells turned out to
#:     rest on two columns only (apple and cpu, from
#:     2026-09-15_inference-svm; its NVIDIA and AMD recordings are owed to the
#:     next release record, as CLASSICAL_RECORDED already notes). It rejoins
#:     this list the day a record carries those two columns;
#:   * is reachable from a binding that SHIPS, so promoting it adds no binary
#:     to the wheel. Either the declaring family ships, or a shipped
#:     inference-only binding serves its route: `kpss` is declared by `tsa`,
#:     which holds holtwinters_fit and stays a source build, while the shipped
#:     `forecast` binding serves `_mojolearn_tsa` and registers `kpss_test`.
#:     Requiring the declaring family itself to ship would wrongly reject a
#:     lane a user can call.
#:
#: They are NOT live yet, and the reason is not a policy one: nothing has run
#: them through `verify --all` on a CPU-only install at this commit. Promoting
#: a lane here into `public_reference_lanes()` without that run would ship a
#: claim no one has watched succeed, and would turn a user's `verify` into
#: REFUSED or DIVERGENT if it were wrong. The run is one command per family
#: and needs no GPU. A lane moves from here into `public_reference_lanes()` on the
#: day that run reads IDENTICAL for it and the sabotage host build reads
#: DIVERGENT for it.
#:
#: WHAT ALL EIGHTEEN ARE WAITING ON, RE-MEASURED 2026-09-19
#: (lane/lm-attention-fallback). One thing, and it is the same thing for
#: every entry: the shipped table carries NO `nvidia` column for any of them,
#: on any part of any fixture. Fifteen of the eighteen are otherwise
#: complete -- `amd` + `apple` + `cpu` on every real part of all nine
#: fixtures, at the current revision, unconflicted. The other three
#: (gbdt-query-rmse, gmm-sample, gmm-random-init-sample) hold amd + cpu
#: everywhere and apple on some fixtures only; see their entry below, where
#: that gap turns out to be unadmitted rather than unrecorded too.
#:
#: THE PER-ENTRY COMMENTS BELOW HAD ALL GONE STALE, and that is the reason
#: the condition is now ASSERTED in test_host_surface rather than described
#: here. `gp-optimize` said "only Apple GPU witnesses"; the nine from
#: lane/ship-cpu-host-families said "rests on the APPLE column alone, with no
#: NVIDIA and no AMD"; `svc-poly` said "apple and cpu". The 2026-09-18 AMD
#: columns landed and made all three sentences false, and nothing failed,
#: because a condition kept in prose is a condition nothing checks. Each has
#: been rewritten to the measured state below.
#:
#: AND THE NVIDIA COLUMN THEY NEED IS ALREADY IN THE TREE, COMMITTED AND
#: ADMISSIBLE. It is not a rental:
#:
#:   verification/records/identity/2026-09-19_gpu-class-gaps/
#:     nvidia-nvidia-geforce-rtx-4090-sm_89.classical.json   (commit 14e0c6bbe)
#:       -- 16 of the 18, all nine fixtures, identical mode, repeats 2
#:   verification/records/identity/2026-09-19_single-device-gaps/
#:     nvidia-nvidia-geforce-rtx-4090-sm_89.single-device-gaps.json
#:       -- gp-normalize-y and gp-sample-y-normalize, same terms
#:
#: `_verify_reference.admit()` returns None (admissible) for both: mode
#: identical, par_devices 0, heldout_seed 1, no sabotage flag, no `gpu_slot`
#: held by another run. AND THEY AGREE WITH WHAT IS ALREADY SHIPPED: held
#: against the table's own refs through `_part_value` at two repeats, the two
#: columns match on 612 of 612 comparable parts across the eighteen lanes,
#: with ZERO disagreements, so the admission adds columns and changes no
#: cell.
#:
#: THAT ADMISSION LANDED (2026-09-19, this lane). The scoped, additive
#: `verify --all --emit-reference --reference-table --batch-checks` -- the
#: same operation 91a2a68d5 used to add 63 GBDT cells without touching an
#: existing one -- ran from the committed records with no binding and no
#: rented box, and the result was diffed against the shipped table before it
#: was installed: 0 reference hashes changed, 0 vendor classes lost, 0 cells
#: removed, 0 non-candidate lanes' admission witness touched, the global
#: harness witness unchanged, and exactly 162 cells (18 lanes x 9 fixtures)
#: GAINING a class. The merge guard earned its keep on the first attempt: run
#: without `--batch-checks` it REFUSED rather than drop `gbdt-query-rmse`'s
#: batchgrad/batchscale/ragged cells.
#:
#: So the list is EMPTY, and empty is this mechanism's success state, not a
#: deletion: every lane that was waiting on a column is now a public
#: reference lane, and `public_reference_lanes()` derives them because
#: nothing excludes them any more. The eighteen are kept by name in
#: `PUBLIC_REFERENCE_PROMOTED` so the condition that admitted them stays
#: checkable -- a table edit that took a class back off any part of any
#: fixture fails test_host_surface rather than quietly un-proving a public
#: claim. A NEW candidate belongs here, with the column it waits on named,
#: rather than nowhere.
#:
#: What this did NOT discharge: `SAVED_MODEL_INFERENCE_OWED` keeps all six
#: kernel/nystroem entries. Their debt is an NVIDIA `classical_host` record,
#: a different artifact from an identity-table cell -- the only kernel-variant
#: saved-model recordings in the tree are Apple's
#: (verification/records/classical_host/2026-09-18-apple-kernel-variants) -- so the
#: RTX 4090 identity column could not and did not pay it. Promoting a lane's
#: identity claim and discharging its saved-model replay debt are two
#: different promises; this took the first only.
PUBLIC_REFERENCE_CANDIDATES = ()

#: The eighteen promoted 2026-09-19 by the admission described above, kept by
#: name so the evidence stays load-bearing rather than becoming prose. Each
#: carries amd + apple + cpu + nvidia on EVERY part of ALL NINE fixtures in
#: the shipped table; test_host_surface asserts that of every entry, which is
#: what makes a later regression fail here instead of in a user's install.
#: Intersected over parts, never unioned -- three of them (gbdt-query-rmse,
#: gmm-sample, gmm-random-init-sample) had a UNION that read three classes
#: while single fixtures rested on one, and a union test would have promoted
#: them a day early.
PUBLIC_REFERENCE_PROMOTED = (
    "gbdt-query-rmse",
    "gmm-random-init-sample",
    # "gmm-sample" is out while its reference is stale (0.8.23, DEVIATION
    # 3133, PUBLIC_PENDING_LANES); it returns when the 0.8.23 record
    # regenerates the table.
    "gp-normalize-y",
    "gp-optimize",
    "gp-optimize-restarts",
    "gp-sample-y",
    "gp-sample-y-normalize",
    "gpc",
    "gpc-multiclass",
    "ivf-extend",
    "kernel-ridge-laplacian",
    "kernel-ridge-poly",
    "kernel-ridge-sigmoid",
    "nystroem-laplacian",
    "nystroem-poly",
    "nystroem-sigmoid",
    "svc-poly",
)

#: Implemented saved-model CPU inference with recording or qualification debt.
#: `inference_lanes()` names selectable classical_host_gate.py routes; a route
#: can now be declared and carry Apple recordings while still owing the other
#: vendor columns and installed replay. The debt must remain visible until its
#: named gates pass. Recording itself always requires a GPU, so the CPU binding
#: cannot manufacture its own expected answer.
#:
#: lane/saved-model-reference-gaps (2026-09-16) emptied this list of the four
#: entries it took a GPU box for: `dbscan`, `agglomerative`, `spectral` and
#: `spectral-precomputed` are declared inference lanes now, recorded at
#: verification/records/classical_host/2026-09-16-nvidia-predict. That lane also
#: found WHY none of them had a recording: `classical_host_gate.py record`
#: had been raising AttributeError on main since `--lane-rule-only` was added,
#: ahead of every other refusal, so the tool that makes a recording could not
#: start.
#:
#: lane/classical-host-recordings (2026-09-16) took the last one. `kmeans`,
#: `kmeans-random`, `kmeans-array`, `kmeans-weighted`, `kmeans-sqrt` and
#: `kmeans-classic-pp` are declared inference lanes now, recorded at
#: verification/records/classical_host/2026-09-16-nvidia-kmeans, so THE LIST IS
#: EMPTY. Empty means every saved-model inference the classical host door
#: dispatches is also a declared, gated and recorded inference lane; it does
#: NOT mean nothing is left to implement. A new `save` that ships without a
#: recording belongs here, with the reason, rather than nowhere.
SAVED_MODEL_INFERENCE_OWED = {
    "kernel-ridge-poly": "The serialization format is implemented; Apple and AMD saved-model recordings and CPU replay passed all nine fixtures (2026-09-18 kernel records); NVIDIA records and installed qualification remain owed.",
    "kernel-ridge-sigmoid": "The serialization format is implemented; Apple and AMD saved-model recordings and CPU replay passed all nine fixtures (2026-09-18 kernel records); NVIDIA records and installed qualification remain owed.",
    "kernel-ridge-laplacian": "The serialization format is implemented; Apple and AMD saved-model recordings and CPU replay passed all nine fixtures (2026-09-18 kernel records); NVIDIA records and installed qualification remain owed.",
    "nystroem-poly": "The serialization format is implemented; Apple and AMD saved-model recordings and CPU replay passed all nine fixtures (2026-09-18 kernel records); NVIDIA records and installed qualification remain owed.",
    "nystroem-sigmoid": "The serialization format is implemented; Apple and AMD saved-model recordings and CPU replay passed all nine fixtures (2026-09-18 kernel records); NVIDIA records and installed qualification remain owed.",
    "nystroem-laplacian": "The serialization format is implemented; Apple and AMD saved-model recordings and CPU replay passed all nine fixtures (2026-09-18 kernel records); NVIDIA records and installed qualification remain owed.",
}


def public_reference_candidates():
    """The lanes measured addable to `public_reference_lanes()`, in order."""
    return list(PUBLIC_REFERENCE_CANDIDATES)


def saved_model_inference_owed():
    """{lane: remaining saved-model recording or qualification debt}."""
    return dict(SAVED_MODEL_INFERENCE_OWED)


def wheel_notes():
    """{family: why it does or does not ship in the wheels}."""
    return {f["family"]: f["wheel_note"] for f in FAMILIES}


def training_gpu_column_record():
    """The one record directory the training GPU columns live in, by its
    last path component (`2026-09-14_47-lanes`). The wheels carry the three
    columns under mojolearn/identity_columns/<record>/ so `python -m
    mojolearn identity` can name the record it diffed against; a manifest
    naming columns from two records is refused here, because one diff has
    one record."""
    dirs = sorted({c.rsplit("/", 1)[0] for c in TRAINING_GPU_COLUMNS})
    if len(dirs) != 1:
        raise ValueError(f"TRAINING_GPU_COLUMNS spans {len(dirs)} record directories: {dirs}")
    return dirs[0].rsplit("/", 1)[1]


def binding_source(name):
    """The Mojo source of a family's binding."""
    return f"bindings/_mojolearn_{name}_host.mojo"


def build_shim(name):
    """The two-line shim that execs BUILDER for a family."""
    return f"bindings/build_{name}_host.sh"


def routed_modules():
    """`_MODULES` name -> host binding basename: the table `_backend` routes a
    CPU-only install through. The three bindings loaded by path (byte_lm,
    forest, tokenizer) are deliberately absent."""
    return {f["routes"]: f["binding"] for f in FAMILIES if f["routes"]}


def cpu_training_routes():
    """`_MODULES` name -> host binding basename, for the families whose host
    binding TRAINS on the CPU (it covers at least one training lane). The
    answer behind `device="cpu"`: an estimator whose GPU binding is not a key
    here has no CPU implementation to run (bindings/mojolearn/_device_table.py
    builds the one class table from it; nothing lists classes by hand)."""
    return {f["routes"]: f["binding"] for f in FAMILIES if f["routes"] and f["training_lanes"]}


def routed_families():
    """The families with a route, the phase 1 set the gate builds in a loop."""
    return [f["family"] for f in FAMILIES if f["routes"]]


def routed_bindings():
    return [f["binding"] for f in FAMILIES if f["routes"]]


def covered_lanes():
    """The identity_break lanes with a CPU TRAINING path, in the gate's
    order (TRAINING_LANE_NAMES' order, the order the lanes landed in). Every
    lane a family declares must have a name there, and the reverse."""
    declared = []
    for f in FAMILIES:
        for lane in f["training_lanes"]:
            if lane not in declared:
                declared.append(lane)
    named = list(TRAINING_LANE_NAMES)
    if sorted(named) != sorted(declared):
        raise RuntimeError(
            f"host_surface: TRAINING_LANE_NAMES {named} and the families' training lanes "
            f"{declared} disagree"
        )
    return named


def fix_covered_lanes():
    """The covered lanes the training gate diffs against
    TRAINING_FIX_COLUMNS, in the gate's order. Every one must be covered."""
    covered = covered_lanes()
    unknown = [lane for lane in TRAINING_FIX_LANES if lane not in covered]
    if unknown:
        raise RuntimeError(f"host_surface: TRAINING_FIX_LANES names uncovered lanes {unknown}")
    return [lane for lane in covered if lane in TRAINING_FIX_LANES]


def record_covered_lanes():
    """The covered lanes the training gate diffs against
    TRAINING_GPU_COLUMNS: every covered lane not in TRAINING_FIX_LANES."""
    fixed = fix_covered_lanes()
    return [lane for lane in covered_lanes() if lane not in fixed]


def inference_lanes():
    """The classical gate lanes served from a saved model, in gate order."""
    out = []
    for f in FAMILIES:
        for lane in f["inference_lanes"]:
            if lane not in out:
                out.append(lane)
    return out


def inference_routes():
    """`_MODULES` name -> the inference-only host binding that serves it on
    a CPU-only install when the route's reference binding is not built (the
    `serves` key; lane/inference-forecast-umap-pca, 2026-09-15). A route may
    be served by one such binding, and only a binding that ships."""
    out = {}
    for f in FAMILIES:
        for route in f.get("serves", ()):
            if route in out:
                raise RuntimeError(f"host_surface: {route} is served by {out[route]} and {f['binding']}")
            if not f["ships_in_wheel"]:
                raise RuntimeError(f"host_surface: {f['binding']} serves {route} but does not ship")
            out[route] = f["binding"]
    return out


def forest_kinds():
    return list(family("forest")["forest_kinds"])


def sabotage_define(name):
    return family(name)["sabotage_define"]


def training_sentence():
    """The training list as the README states it."""
    return _join([TRAINING_LANE_NAMES[lane] for lane in covered_lanes()])


def inference_sentence():
    """The inference list as the README states it, one clause per family
    that serves a saved model."""
    parts = [f.get("inference_display", f["display"]) for f in FAMILIES if f["inference_lanes"] or f["forest_kinds"]]
    return "; ".join(parts)


def _join(items):
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def markdown_table():
    """The CPU surface as one table, for the marked spans in
    SUPPORT_MATRIX.md."""
    rows = [
        "| family | binding under `mojolearn/host/` | routes (CPU-only install) | internal CPU reference lanes | predicts on a CPU from a saved model | gate | in a wheel |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in FAMILIES:
        trains = ", ".join(f["training_lanes"]) or "no"
        if f["forest_kinds"]:
            predicts = ", ".join(f["classes"]) + " (" + ", ".join(f["forest_kinds"]) + ")"
        elif f["inference_lanes"]:
            predicts = ", ".join(f["classes"]) + " (" + ", ".join(f["inference_lanes"]) + ")"
        elif f["routes"] is None and f["classes"]:
            # A surface of its own, loaded by path (the byte LM's two
            # classes; the tokenizer's encode and decode, which fit no
            # "saved model" wording but are what the binding serves).
            predicts = ", ".join(f["classes"])
        else:
            predicts = "no"
        if f["routes"]:
            route = "`" + f["routes"] + "`"
        elif f.get("serves"):
            route = ", ".join("`" + r + "`" for r in f["serves"]) + " when its reference binding is not built"
        else:
            route = "loaded by path"
        rows.append(
            f"| {f['family']} | `{f['binding']}.so` | {route} "
            f"| {trains} | {predicts} | {f['gate']} | {'yes' if f['ships_in_wheel'] else 'no, `' + build_shim(f['family']) + '`'} |"
        )
    return "\n".join(rows)


def as_dict():
    return dict(
        source=SOURCE,
        builder=BUILDER,
        families=[dict(f) for f in FAMILIES],
        routed=routed_modules(),
        inference_routes=inference_routes(),
        covered_lanes=covered_lanes(),
        record_covered_lanes=record_covered_lanes(),
        fix_covered_lanes=fix_covered_lanes(),
        inference_lanes=inference_lanes(),
        forest_kinds=forest_kinds(),
        classical_recorded=list(CLASSICAL_RECORDED),
        forecast_recorded=list(FORECAST_RECORDED),
        inference_only_recorded=list(INFERENCE_ONLY_RECORDED),
        search_lookup_recorded=list(SEARCH_LOOKUP_RECORDED),
        classical_gpu_columns=list(CLASSICAL_GPU_COLUMNS),
        training_gpu_columns=list(TRAINING_GPU_COLUMNS),
        training_fix_columns=list(TRAINING_FIX_COLUMNS),
        training_gpu_column_record=training_gpu_column_record(),
        wheel_families=wheel_families(),
        wheel_bindings=wheel_bindings(),
        forest_recorded_root=FOREST_RECORDED_ROOT,
        public_reference_lanes=public_reference_lanes(),
        public_reference_candidates=public_reference_candidates(),
        saved_model_inference_owed=saved_model_inference_owed(),
        wheel_notes=wheel_notes(),
        adapted_modules={k: dict(v) for k, v in ADAPTED_MODULES.items()},
        gbdt_ctr_models_dir=GBDT_CTR_MODELS_DIR,
        sabotage_build_defines={name: sabotage_build_defines(name) for name in families()},
    )


def main(argv=None):
    p = _argparse.ArgumentParser(description="the CPU surface manifest; one flag per list")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--families", action="store_true", help="every host family")
    g.add_argument("--routed-families", action="store_true", help="families routed by _backend._HOST_MODULES")
    g.add_argument("--bindings", action="store_true", help="every host binding basename")
    g.add_argument("--routed-bindings", action="store_true", help="the routed families' basenames")
    g.add_argument("--covered-lanes", action="store_true", help="identity_break lanes with a CPU training path (comma separated)")
    g.add_argument("--record-covered-lanes", action="store_true", help="covered lanes diffed against --training-gpu-columns (comma separated)")
    g.add_argument("--fix-covered-lanes", action="store_true", help="covered lanes diffed against --training-fix-columns (comma separated)")
    g.add_argument("--inference-lanes", action="store_true", help="classical gate lanes served from a saved model (comma separated)")
    g.add_argument("--forest-kinds", action="store_true", help="forest gate kinds (comma separated)")
    g.add_argument("--wheel-families", action="store_true", help="families whose host binding ships in the wheels")
    g.add_argument("--wheel-bindings", action="store_true", help="the wheel families' basenames")
    g.add_argument("--training-gpu-column-record", action="store_true", help="the record directory name of the training GPU columns")
    g.add_argument("--classical-recorded", action="store_true", help="classical gate recording directories")
    g.add_argument("--saved-model-recorded", action="store_true", help="the forecast, inference-only and search/lookup recording directories")
    g.add_argument("--classical-gpu-columns", action="store_true", help="the GPU columns the classical gate compares against")
    g.add_argument("--training-gpu-columns", action="store_true", help="the GPU columns the training gate diffs against")
    g.add_argument("--training-fix-columns", action="store_true", help="the GPU columns the training gate diffs --fix-covered-lanes against")
    g.add_argument("--public-reference-lanes", action="store_true",
                   help="lanes `verify --all` runs on a CPU-only install (comma separated)")
    g.add_argument("--public-reference-candidates", action="store_true",
                   help="lanes measured addable to --public-reference-lanes (comma separated)")
    g.add_argument("--saved-model-inference-owed", action="store_true",
                   help="implemented saved-model inference that is not a declared inference lane")
    g.add_argument("--wheel-notes", action="store_true",
                   help="why each host family does or does not ship in the wheels")
    g.add_argument("--markdown", action="store_true", help="the surface as a Markdown table")
    g.add_argument("--json", action="store_true", help="the whole manifest as JSON")
    g.add_argument("--gbdt-ctr-models", action="store_true", help="the saved-model directory the CTR table lanes load on a CPU column")
    g.add_argument("--sabotage-build-defines", metavar="FAMILY", default=None,
                   help="MOJOLEARN_BUILD_EXTRA_DEFINES of FAMILY in the gate's sabotage host set")
    g.add_argument("--expansion-gpu-bindings", choices=("all", "classical", "identical-only"), default=None,
                   help="the GPU bindings the expansion lanes' fragments declare, for one tier set "
                        "(every packaging list appends these; empty until a lane declares one)")
    g.add_argument("--expansion-gpu-scripts", choices=("all", "classical", "identical-only"), default=None,
                   help="the bindings/ build script of each --expansion-gpu-bindings binding")
    p.add_argument("--sep", default=None, help="separator for list output (default: comma for lanes and kinds, space otherwise)")
    args = p.parse_args(argv)
    if args.sabotage_build_defines is not None:
        print(sabotage_build_defines(args.sabotage_build_defines))
        return 0
    if args.gbdt_ctr_models:
        print(GBDT_CTR_MODELS_DIR)
        return 0
    if args.expansion_gpu_bindings or args.expansion_gpu_scripts:
        items = (expansion_gpu_bindings(args.expansion_gpu_bindings) if args.expansion_gpu_bindings
                 else expansion_gpu_scripts(args.expansion_gpu_scripts))
        print((args.sep if args.sep is not None else " ").join(items))
        return 0
    if args.public_reference_lanes:
        print(",".join(public_reference_lanes()))
        return 0
    if args.public_reference_candidates:
        print(",".join(public_reference_candidates()))
        return 0
    if args.saved_model_inference_owed:
        for lane, why in saved_model_inference_owed().items():
            print(f"{lane}: {why}")
        return 0
    if args.wheel_notes:
        for name, why in wheel_notes().items():
            print(f"{name}: {why}")
        return 0
    if args.json:
        print(_json.dumps(as_dict(), indent=2, sort_keys=True))
        return 0
    if args.markdown:
        print(markdown_table())
        return 0
    comma = (args.covered_lanes or args.record_covered_lanes or args.fix_covered_lanes
             or args.inference_lanes or args.forest_kinds)
    sep = args.sep if args.sep is not None else ("," if comma else " ")
    if args.families:
        items = families()
    elif args.routed_families:
        items = routed_families()
    elif args.bindings:
        items = bindings()
    elif args.routed_bindings:
        items = routed_bindings()
    elif args.wheel_families:
        items = wheel_families()
    elif args.wheel_bindings:
        items = wheel_bindings()
    elif args.training_gpu_column_record:
        items = [training_gpu_column_record()]
    elif args.covered_lanes:
        items = covered_lanes()
    elif args.record_covered_lanes:
        items = record_covered_lanes()
    elif args.fix_covered_lanes:
        items = fix_covered_lanes()
    elif args.training_fix_columns:
        items = list(TRAINING_FIX_COLUMNS)
    elif args.inference_lanes:
        items = inference_lanes()
    elif args.forest_kinds:
        items = forest_kinds()
    elif args.classical_recorded:
        items = list(CLASSICAL_RECORDED)
    elif args.saved_model_recorded:
        items = saved_model_recorded()
    elif args.classical_gpu_columns:
        items = list(CLASSICAL_GPU_COLUMNS)
    else:
        items = list(TRAINING_GPU_COLUMNS)
    print(sep.join(items))
    return 0


if __name__ == "__main__":
    _sys.exit(main())
