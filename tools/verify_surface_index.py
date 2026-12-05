#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC SURFACE AND THE RECORDED COLUMNS, READ FROM THE TREE: A LIBRARY.

Imported by tools/verification_inventory.py, tools/verify_cpu_batch.py, tools/wheel_api_audit.py,
tools/lane_accounting.py, tools/coverage_sabotage.py and tools/ops/wheel_verify_smoke.py. It writes no
document: the generated docs/VERIFICATION_MATRIX.md and its renderer (this file was
tools/verification_matrix.py) were deleted on 2026-12-04 (AGENTS.md, "No maintained documentation of verify
success or failure"); git history keeps them.

The question (2026-09-16): for every algorithm we ship, do we have all four
kinds of bitwise-identity verification? This tool answers it by READING
THE TREE. Nothing here is typed in by hand; every cell names the file it came
from, and re-running it after a merge produces the new answer rather than a
stale one. It is not a CI gate and is not meant to run per commit. It runs
occasionally, to prove we do what we say.

THE FOUR KINDS

  gpu        a recorded GPU column carries a cell for the lane. Columns are
             admitted by `bindings/mojolearn/_verify_reference.admit`, the same
             rule the shipped reference table uses: identical mode, a real
             commit, the default fixture size, one device, and NOT a
             sabotage, partial, probe or smoke run. The value is how many of
             the three device classes (apple, nvidia, amd) carry it.
  cpu        a CPU verifier reproduces the GPU bytes for the lane. Declared
             by `bindings/mojolearn/host_surface.py`, which is the one source
             of the CPU surface: `covered_lanes()` for training and each
             family's `inference_lanes` for prediction from a saved model.
             CORROBORATED when an admitted CPU column also carries the cell.
  sabotage   a negative control that HAS BEEN SEEN to make this lane's bytes
             move. See the next section; this is the cell that is easy to
             fake and the one this tool is most careful about.
  batch      a batch-invariance declaration in `tools/identity_break.py`'s
             BATCH table: either a real part (a function building the calls)
             or an explicit `n/a:<reason>`. An undeclared lane is a gap; the
             harness itself records such a lane as `n/a:UNDECLARED`.

SABOTAGE: "EXISTS" AND "SEEN TO FAIL" ARE DIFFERENT CLAIMS

This tool refuses to report a sabotage as present because a define exists or
because a document says an arm was added. We shipped sabotage that COULD NOT
FAIL more than once (the metrics oracle's old arm, the SVM ties arm, a
Holt-Winters pair whose two flips cancelled, a spectral column that was
trivial), plus a rental guard that matched its own wrapper and a tripwire
written as a rule rather than as code. So the only thing counted as proof
here is a committed pair of columns whose HASHES DIFFER:

  seen(build)    a sabotage-built column (a host binding built with
                 MOJOLEARN_HOST_SABOTAGE or a family's own define, which the
                 column records in `host.families[*].sabotage`, or a build
                 named in the file name) disagrees with a clean column of the
                 same device class, in the same or the parent record
                 directory, on at least one part of this lane's cells.
                 This is the real negative control: the ARITHMETIC moved.
  seen(harness)  the move is only under a harness switch
                 (`batch_sabotage` and its friends, which perturb the
                 harness's own whole-batch evaluation). That proves the batch
                 PROBE can fail. It says nothing about the implementation,
                 so it is reported separately and never counted as a build
                 sabotage.
  declared      the lane's family declares a sabotage define in
                 host_surface.py, but no committed column pair moves this
                 lane. The switch exists. Nobody has watched it fail HERE.
  none          no declared define reaches the lane and no pair moves it.

A sabotage column whose cells REFUSE rather than move is not counted. A
refusal is a build that did not run, not arithmetic that changed.

THE ALGORITHM AXIS, WHICH IS THE POINT

A lane census answers "are our lanes covered". It cannot answer "are our
ALGORITHMS covered", because an algorithm with no lane at all has no row to
be missing from. So the public surface is enumerated independently, from
`__all__` of `bindings/mojolearn/__init__.py` and of every public submodule it
names, and lanes are mapped ONTO it by walking each lane body's AST for
references rooted at the harness's `ml` handle (`ml.RandomForestClassifier`,
`ml.training.SGD`, `T = ml.training; T.SGD`, and
`from mojolearn.<mod> import <name>`). An algorithm no lane references is
reported first, by name.

An algorithm counts as having a kind when AT LEAST ONE of its lanes has it,
which is the claim "we verify this algorithm that way". Per-lane detail is in
the lane table below it, so a partly covered algorithm is still visible.

WHAT THIS TOOL DOES NOT PROVE. That a lane's fixtures reach every branch, that
a recorded column was honest, that a sabotage arm is a GOOD one (an arm that
moves a lane may still leave the interesting path alone), or anything at all
about FAST. It counts evidence that exists in the tree.
"""
import ast
import collections
import glob
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: device classes a GPU column can be
GPU_CLASSES = ("apple", "nvidia", "amd")
#: the cell parts a column carries per lane/fixture
PARTS = ("train", "infer", "model", "batch")
#: harness switches: they perturb the harness's own evaluation, not a build
HARNESS_FLAGS = ("batch_sabotage", "rlpair_sabotage", "batchgrad_sabotage",
                 "batchscale_sabotage", "ragged_sabotage")
#: a file name that says "this column is a sabotage build"
SAB_NAME = re.compile(r"sabotage|(^|[-_.])g?sab([-_.]|$)")

#: public names that are not an algorithm: process metadata, tier switches,
#: result containers and option lists. Listed here BY NAME so the exclusion
#: can be argued with rather than hidden in a heuristic.
NOT_ALGORITHMS = frozenset({
    "__version__", "numeric_mode", "set_numeric_mode", "vendor", "gpu_arch",
    "gpu_arch_how", "runtime_report", "Array",
    # the GPU-versus-CPU check of a user's fitted estimator (2026-11-20): it runs
    # the estimator's own method on each side and compares bytes; no compute of its own
    "check",
    # the recipe of a user's algorithm for `verify --recipe` (2026-11-22): it writes
    # down how a model is made; verify fits it with the product's own calls
    "recipe",
    # the numeric profile SELECTOR (lane/lowbit-flag, 2026-09-29): it names
    # which arithmetic a model's products run and computes nothing itself;
    # the arithmetic it names is covered by the lane gemm-int15
    "numeric_profile", "set_numeric_profile", "numeric_profiles",
    "numeric_profile_measured",
    "linalg.numeric_mode", "linalg.require_identical", "linalg.profile",
    "linalg.PROFILE", "linalg.PROFILE_FAMILY", "linalg.PROFILE_VERSION",
    "linalg.PROFILE_BF16", "linalg.PROFILE_INT8", "linalg.PROFILE_INT15",
    "lowbit.FORMATS",
    "lowbit.BF16Weight", "lowbit.Int8Weight",
    # tokenizer.TrainedBpeVocabulary left this list 2026-09-18
    # (lane/tokenized-corpus): its render_* and write_* produce the two files a
    # user ships beside a model, and tokenizer() builds the encoder, so it is
    # counted, and the bpe-vocabulary lane covers it.
    "training.numeric_mode_used", "training.vendor_used",
    "resample.BootstrapResult", "resample.PermutationTestResult",
    "resample.MonteCarloResult", "resample.STATISTICS", "resample.METHODS",
    "resample.ALTERNATIVES", "resample.INTEGRANDS",
    # Caller-owned state containers (DEVIATION 792), not algorithms. A block
    # RETURNS one from `allocate_state`; nobody computes with it directly. Their
    # buffers are hashed through their block's own lanes and named field by
    # field in the rlpair part's state table in tools/identity_break.py.
    "Mamba1State", "Mamba2State", "Mamba3State", "TransformerState",
    "mamba.Mamba1State", "mamba.Mamba2State", "mamba.Mamba3State",
    "transformer.TransformerState",
    "models.CausalLMState", "models.HFConfig", "models.ModelPlan",
    "models.UnsupportedModel", "models.FAMILIES", "models.PATTERNS",
    "models.causal_lm.CausalLMState", "models.config.HFConfig",
    "models.config.ModelPlan", "models.config.UnsupportedModel",
    "models.config.FAMILIES", "models.config.INTERFACE_DEFAULTS",
    "models.config.FIXED_TODAY", "models.config.POSITION_CEILING",
    "models.tokenizer.PATTERNS", "models.safetensors.TensorInfo",
    "models.safetensors.DTYPES", "models.safetensors.INDEX_NAME",
    "models.safetensors.SINGLE_NAME",
    # Lists, not arithmetic (lane/verify-coverage-audit, 2026-10-21): the
    # operation names a model import accepts, and the pretrained model catalog's
    # pinned source records.
    "importers.supported_ops", "models.catalog",
})


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ columns

def record_root(rel):
    """The record directory a column belongs to: the component directly under
    bench/results/<tree>/. A sabotage ARM lives in a subdirectory of it, and
    its clean partner lives at the root, so the two must be told apart."""
    parts = rel.split(os.sep)
    return os.sep.join(parts[:4]) if len(parts) > 4 else os.path.dirname(rel)


def sabotage_signals(j, rel):
    """(is_sabotage, kind). `kind` is 'build' when a BUILD was sabotaged and
    'harness' when only a harness switch was on."""
    flags = [k for k, v in j.items() if k.endswith("_sabotage") and v]
    host_sab = any((f or {}).get("sabotage")
                   for f in ((j.get("host") or {}).get("families") or {}).values()
                   if isinstance(f, dict))
    base = os.path.basename(rel).lower()
    parent = os.path.basename(os.path.dirname(rel)).lower()
    by_name = bool(SAB_NAME.search(base))
    # an arm subdirectory (".../<record>/batch-sabotage/x.json"), never the
    # record directory itself, whose name may mention the lane that made it
    if not by_name and "sabotage" in parent and os.path.dirname(rel) != record_root(rel):
        by_name = True
    if not (flags or host_sab or by_name):
        return False, None
    # A host binding that READS BACK sabotage is a sabotage BUILD, whatever
    # else is on. Otherwise, flags that are all harness switches mean the
    # harness perturbed its own evaluation and no build was touched. A name
    # that says sabotage with neither is a family-define build (the GP
    # gradient, the ARIMA exogenous arm, the GBDT CTR arm), which no generic
    # read-back reports.
    if host_sab:
        return True, "build"
    if flags and all(f in HARNESS_FLAGS for f in flags):
        return True, "harness"
    return True, "build"


def part_value(cell, part):
    """What the column carries for one part of one cell, or None."""
    if not isinstance(cell, dict):
        return None
    vals = cell.get("hashes") if part == "train" else cell.get(part)
    if not vals:
        return None
    return tuple(vals)


def stable_digest(cell, part):
    """A stable digest; refusal and N/A are not evidence. EVERY CELL IS FITTED
    ONCE (2026-09-19): one fit is a value here, and the second witness is the
    other columns this matrix sets beside it."""
    if not isinstance(cell, dict):
        return None
    verdict = cell.get("verdict" if part == "train" else part + "_verdict")
    values = part_value(cell, part)
    if (verdict != "STABLE" or not values
            or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{16}", v) for v in values)
            or len(set(values)) != 1):
        return None
    return values[0]


def negative_control_moves(cell, clean, part):
    """Require a working clean arm and actual changed bytes or a failed assertion."""
    baseline = stable_digest(clean, part)
    if baseline is None:
        return False
    changed = stable_digest(cell, part)
    if changed is not None:
        return changed != baseline
    values = part_value(cell, part)
    verdict = cell.get("verdict" if part == "train" else part + "_verdict", "") if isinstance(cell, dict) else ""
    if verdict == "RELOAD-MOVED":
        # This assertion compares predictions before/after loading. The
        # serialized model can keep its clean digest when its reader is faulty.
        reloads, infers = cell.get("reload"), cell.get("infer")
        return bool(part == "model" and values and isinstance(reloads, list) and isinstance(infers, list)
                    and len(values) == len(reloads) == len(infers)
                    and all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{16}", v)
                            for group in (values, reloads, infers) for v in group)
                    and reloads != infers)
    if verdict not in ("MOVED", "DIVERGENT", "RELOAD-MOVED", "BATCH_MOVED", "RLPAIR_MOVED"):
        return False
    # An explicit assertion failure is evidence, an exception or N/A is not.
    return bool(values and all(isinstance(v, str) and
        (re.fullmatch(r"[0-9a-f]{16}", v) or v.startswith(("BATCH_MOVED:", "RLPAIR_MOVED:", "RELOAD-MOVED:")))
        for v in values) and any(v != baseline for v in values))


def read_columns(verify_reference):
    """Every identity_break column committed under bench/results/: the files
    the record indexes list (verification/records/identity/INDEX.tsv and
    verification/records/CELLS_INDEX.tsv, tools/record_index.py), never a glob of the
    tree (2026-11-21, lane tree-readers: the glob took every JSON with a
    `cells` dict, so a stray file changed the matrix). A listed file that is
    missing or changed is refused; `tools/record_index.py check` lists the
    column-shaped files no index names."""
    cols = []
    # a listed record may sit in a fixture pack (verification/records/classical_host/<case>.tar): unpack first
    import importlib.util
    spec = importlib.util.spec_from_file_location("_vm_fixture_packs", os.path.join(ROOT, "tools", "fixture_packs.py"))
    packs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packs)
    packs.ensure(ROOT)
    for path in verify_reference.indexed_cells_paths(ROOT):
        try:
            with open(path) as fh:
                j = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(j, dict) or not isinstance(j.get("cells"), dict):
            continue
        rel = os.path.relpath(path, ROOT)
        sab, kind = sabotage_signals(j, rel)
        cols.append(dict(
            rel=rel, dirn=os.path.dirname(rel), root=record_root(rel),
            vendor=j.get("vendor") or "", commit=(j.get("commit") or ""), record=j,
            cls=verify_reference.device_class(j.get("vendor"), path),
            sabotage=sab, sab_kind=kind,
            admit=verify_reference.admit(j, path),
            # A `par-*` driver's claim is only STATEABLE on two devices, and
            # the default rule refuses a two-device column. `par_axis` admits
            # it, and ONLY `par-*` cells may be credited from such a column.
            admit_par=verify_reference.admit(j, path, par_axis=True),
            par_devices=str((j.get("package") or {}).get("par_devices") or "0"),
            cells=j["cells"]))
    return cols


def par_two_device(cols):
    """`par-*` lane -> {device class: record path} from TWO-DEVICE columns.

    The drivers' own axis (2026-09-19). `gpu_coverage` below counts columns
    the DEFAULT rule admits, which refuses `par_devices != "0"` -- correct for
    every ordinary lane and impossible for these, whose claim only exists on
    two devices. Read here through `admit(..., par_axis=True)` instead, and
    only ever for a lane whose name starts `par-`.
    """
    out = collections.defaultdict(dict)
    for c in cols:
        if c["admit_par"] is not None or c["cls"] not in GPU_CLASSES:
            continue
        if c["par_devices"] == "0":
            continue
        for key, cell in c["cells"].items():
            lane = key.split("/", 1)[0]
            if not lane.startswith("par-"):
                continue
            if cell.get("verdict") != "STABLE" or not cell.get("hashes"):
                continue
            out[lane].setdefault(c["cls"], c["rel"])
    return out


def gpu_coverage(cols):
    """lane -> {device class: one record path}, from ADMITTED clean columns."""
    out = collections.defaultdict(dict)
    for c in cols:
        if c["admit"] is not None or c["cls"] not in GPU_CLASSES:
            continue
        for key, cell in c["cells"].items():
            if cell.get("verdict") != "STABLE" or not cell.get("hashes"):
                continue
            out[key.split("/", 1)[0]].setdefault(c["cls"], c["rel"])
    return out


def cpu_recorded(cols):
    """lane -> one admitted CPU column path that carries it."""
    out = {}
    for c in cols:
        if c["admit"] is not None or c["cls"] != "cpu":
            continue
        for key, cell in c["cells"].items():
            if cell.get("verdict") != "STABLE" or not cell.get("hashes"):
                continue
            out.setdefault(key.split("/", 1)[0], c["rel"])
    return out


def sabotage_moves(cols):
    """lane -> {'build': [(part, sabotage path, clean path, same_commit)], ...}

    A sabotage column is paired with a clean column of the SAME DEVICE CLASS,
    preferring the same directory and the same commit, then the parent
    directory, then the record root. A pair whose commits differ is kept but
    marked, because two commits can differ for reasons that are not the
    sabotage."""
    clean = [c for c in cols if not c["sabotage"]]
    moves = collections.defaultdict(lambda: collections.defaultdict(list))
    unpaired = []
    for s in (c for c in cols if c["sabotage"]):
        here = [c for c in clean if c["cls"] == s["cls"] and c["dirn"] == s["dirn"]]
        near = [c for c in clean if c["cls"] == s["cls"]
                and c["dirn"] in (os.path.dirname(s["dirn"]), s["root"])]
        pool = here + near
        same = [c for c in pool if c["commit"] and c["commit"] == s["commit"]]
        partners = same or pool
        if not partners:
            unpaired.append(s["rel"])
            continue
        for key, cell in s["cells"].items():
            lane = key.split("/", 1)[0]
            for part in PARTS:
                for base in partners:
                    other = base["cells"].get(key)
                    if negative_control_moves(cell, other, part):
                        same_commit = bool(s["commit"] and base["commit"] == s["commit"])
                        moves[lane][s["sab_kind"]].append(
                            (part, s["rel"], base["rel"], same_commit))
                        break
    return moves, unpaired


# ------------------------------------------------- the public algorithm surface

def module_all(path):
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError):
        return []
    names = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ("__all__", "_DEPRECATED_ALIASES")
                for t in node.targets):
            try:
                names.extend(ast.literal_eval(node.value))
            except (ValueError, TypeError):
                continue
    return list(dict.fromkeys(names))


def package_index():
    """(kinds, aliases) over the package's top level. `aliases` catches
    `LanguageModelTrainer = SmallByteLanguageModelTrainer` and its two peers:
    without it an alias reads as an algorithm with no lane, when the lanes of
    the class it names cover it exactly."""
    kinds, aliases = {}, {}
    for path in sorted(glob.glob(os.path.join(ROOT, "bindings/mojolearn/*.py"))):
        try:
            tree = ast.parse(Path(path).read_text())
        except (OSError, SyntaxError):
            continue
        rel = os.path.relpath(path, ROOT)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                kinds.setdefault(node.name, ("class", rel))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kinds.setdefault(node.name, ("function", rel))
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name)
                  and isinstance(node.value, ast.Name)):
                aliases.setdefault(node.targets[0].id, node.value.id)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == "_DEPRECATED_ALIASES"):
                # A renamed class kept importable through a module
                # __getattr__ that warns (tokenizer.py: GPT2Tokenizer ->
                # BpeTokenizer, 2026-09-18): the same kind of alias, spelled
                # as a {old: new} literal because a plain assignment could
                # not warn.
                for old, new in ast.literal_eval(node.value).items():
                    aliases.setdefault(old, new)
    return kinds, aliases


# These modules are public import paths even though they are not re-exported
# by mojolearn.__all__. Omitting them hid the pooled/offloaded trainers and
# parallel drivers from the algorithm axis while their lanes were counted.
EXTRA_PUBLIC_MODULES = (
    "parallel_preprocessing", "parallel_classical", "parallel_ensemble",
    "parallel_graph", "parallel_neighbors", "parallel_neighbors_reference",
    "parallel_training",
    "parallel_forecasting",
    "parallel_gaussian_process",
    "parallel_ivf",
    "parallel_model_selection",
)


def package_export(path, export, seen=None):
    """Resolve a nested package export without importing or executing it.

    Resolution stays in its defining module: models.Tokenizer must never be
    assigned the implementation or verification of a same-named root symbol.
    """
    path = Path(path)
    seen = set() if seen is None else seen
    key = (path, export)
    fallback = ("name", os.path.relpath(path, ROOT), export)
    if key in seen or not path.is_file():
        return fallback
    seen.add(key)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == export:
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            return kind, os.path.relpath(path, ROOT), export
        if isinstance(node, ast.ImportFrom) and node.level and node.module:
            for alias in node.names:
                if (alias.asname or alias.name) == export:
                    parent = path.parent
                    for _ in range(node.level - 1):
                        parent = parent.parent
                    target = parent.joinpath(*node.module.split("."))
                    target = target / "__init__.py" if target.is_dir() else target.with_suffix(".py")
                    return package_export(target, alias.name, seen)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == export for t in node.targets):
            if isinstance(node.value, ast.Name):
                return package_export(path, node.value.id, seen)
    return fallback


def public_surface():
    """The shipped surface as {name: (kind, where, target)}, name being a
    top-level export or `<submodule>.<export>`, and `target` the real class
    or function it names (itself, unless it is an alias)."""
    index, aliases = package_index()
    top = module_all(os.path.join(ROOT, "bindings/mojolearn/__init__.py"))
    surface = {}
    modules = []

    def resolve(export, fallback):
        target = aliases.get(export, export)
        kind, where = index.get(target, ("name", fallback))
        return kind, where, target

    for name in top:
        package = Path(ROOT) / "bindings/mojolearn" / name
        if (package / "__init__.py").is_file():
            # Public packages have their own export lists and public child
            # modules. Previously `models` was one unresolved name, hiding
            # every loader, tokenizer and whole-model API beneath it.
            for path in sorted(package.rglob("*.py")):
                relative = path.relative_to(package)
                if any(p.startswith("_") for p in relative.parts[:-1]):
                    continue
                if path.name.startswith("_") and path.name != "__init__.py":
                    continue
                parts = relative.parts[:-1] if path.name == "__init__.py" else (*relative.parts[:-1], path.stem)
                module = ".".join((name, *parts))
                modules.append(module)
                for export in module_all(path):
                    surface[f"{module}.{export}"] = package_export(path, export)
            continue
        sub = os.path.join(ROOT, f"bindings/mojolearn/{name}.py")
        if os.path.exists(sub) and name not in index:
            modules.append(name)
            for export in module_all(sub):
                surface[f"{name}.{export}"] = resolve(export, f"bindings/mojolearn/{name}.py")
            continue
        surface[name] = resolve(name, "bindings/mojolearn/__init__.py")
    # `metrics` is `_metrics_impl` imported under that name (__init__.py)
    impl = os.path.join(ROOT, "bindings/mojolearn/_metrics_impl.py")
    if "metrics" in top and os.path.exists(impl):
        modules.append("metrics")
        surface.pop("metrics", None)
        for node in ast.parse(Path(impl).read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                surface[f"metrics.{node.name}"] = (
                    "function", "bindings/mojolearn/_metrics_impl.py", node.name)
    for module in EXTRA_PUBLIC_MODULES:
        path = os.path.join(ROOT, f"bindings/mojolearn/{module}.py")
        if not Path(path).is_file():
            # Older published wheels legitimately predate these modules.
            # Absence belongs in the comparison, not an invented API entry.
            continue
        tree = ast.parse(Path(path).read_text())
        declared = module_all(path)
        modules.append(module)
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") or (declared and node.name not in declared):
                    continue
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                surface[f"{module}.{node.name}"] = (kind, f"bindings/mojolearn/{module}.py", node.name)
    for m in modules:
        surface.pop(m, None)
    return surface, sorted(set(modules))


def harness_references(harness):
    """Public names `tools/identity_break.py` reaches OUTSIDE any lane body.

    Two paths reach a public name without a lane body naming it, and both are
    real verification:

      the CPU inference routing. `_public_est` swaps the fitted estimator for
      `SambaInference` and the blocks with device="cpu" on a
      CPU column, so those answer the infer, reload and batch cells of the
      lanes in `NEURAL_PUBLIC_PART_LANES`.

      the opt-in parts. The batchgrad part calls
      `training.accumulate_grads` and `training.accumulation_is_aligned`
      through the same `T = ml.training` alias the lanes use.

    Counting either as "no lane at all" would be wrong, and counting either as
    a lane of its own would be wrong too. They get their own bucket."""
    import inspect
    src = (Path(ROOT) / "tools/identity_break.py").read_text()
    lane_lines = set()
    for fn in harness.LANES.values():
        try:
            lines, start = inspect.getsourcelines(fn)
        except (OSError, TypeError):
            continue
        lane_lines.update(range(start, start + len(lines)))
    tree = ast.parse(src)
    alias = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
            v = node.value
            if isinstance(v.value, ast.Name) and v.value.id == "ml":
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        alias[t.id] = v.attr
    refs = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or getattr(node, "lineno", 0) in lane_lines:
            continue
        parts = _ml_chain(node, alias)
        if parts:
            refs |= _chain_refs(parts)
    return refs


def _ml_chain(node, alias):
    """The dotted path of an attribute chain rooted at the harness's `ml`
    (or at a name bound to `ml.<attr>`), or None for a chain rooted
    anywhere else. `ml.models.tokenizer.pattern_name` answers
    `["models", "tokenizer", "pattern_name"]`."""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    if cur.id == "ml":
        root = []
    elif cur.id in alias:
        root = [alias[cur.id]]
    else:
        return None
    parts.reverse()
    return root + parts


def _chain_refs(parts):
    """Every SUFFIX of a dotted path.

    THE HOLE THIS CLOSES (lane/models-namespace-lanes, 2026-09-19). This walk
    used to read two levels: `ml.<a>` answered `<a>` and `ml.<a>.<b>` answered
    `<b>` and `<a>.<b>`, and a third level answered nothing beyond what its
    own prefix answered. The public surface below is enumerated from `__all__`
    of every public submodule INCLUDING a submodule's submodules, so it holds
    eight keys with two dots -- `models.causal_lm.CausalLM`,
    `models.tokenizer.pattern_name` and their six peers -- and no lane body
    could ever have named one of them. All eight were reported "no lane" on
    2026-09-19 while lanes exercised the very objects they name, and no
    spelling of a lane body could have fixed it: `from mojolearn.models...
    import` was the only door that reached a two-dot key, and the harness
    hands lanes an `ml` handle rather than imports. Reporting a gap that
    cannot be closed is the same defect as reporting a pass that cannot fail.

    Suffixes rather than the full path only: the enumeration keys a top-level
    name as `<name>` and a submodule's as `<mod>.<name>`, so a chain must
    answer both. A suffix that matches no enumerated name matches nothing."""
    return {".".join(parts[i:]) for i in range(len(parts))}


def host_family_classes(surface_mod):
    """Public class or function name -> the host families that serve it."""
    out = collections.defaultdict(list)
    for fam in surface_mod.FAMILIES:
        for name in fam.get("classes", ()):
            out[name].append(fam["family"])
    return out


def lane_references(src):
    """Public names one lane body reaches, rooted at the harness's `ml`."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    alias = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
            v = node.value
            if isinstance(v.value, ast.Name) and v.value.id == "ml":
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        alias[t.id] = v.attr
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "mojolearn":
            for item in node.names:
                alias[item.asname or item.name] = item.name
        elif isinstance(node, ast.Import):
            # `import mojolearn.mixedmodels as mm`, then `mm.GEE(...)` (the new families' lanes, 2026-12-01): the
            # chain is rooted at the submodule, so `mm.GEE` answers `mixedmodels.GEE` (lane fault-verify,
            # 2026-12-02: 31 public names of chem, mixedmodels, optimize, ... read "no lane at all" while their
            # lanes called them this way)
            for item in node.names:
                if item.asname and item.name.startswith("mojolearn."):
                    alias[item.asname] = item.name.split(".", 1)[1]
    refs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parts = _ml_chain(node, alias)
            if parts:
                refs |= _chain_refs(parts)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mojolearn"):
            sub = node.module.split(".", 1)[1] if "." in node.module else ""
            for a in node.names:
                refs.add(a.name)
                if sub:
                    refs.add(f"{sub}.{a.name}")
    return refs


# ------------------------------------------------------------------- verdicts

_GPU_VACUOUS = None


def gpu_vacuous_lanes():
    """Lanes DEGENERATE on every GPU column, derived (2026-09-19).

    A lane whose arithmetic is the CPU host route, or which stands on no Mojo
    binding at all, runs that box's CPU when handed a GPU column and says
    nothing whatever about the GPU. Both an NVIDIA and an AMD pod printed
    that refusal verbatim today for `cross-val-folds`, `language-model-config`
    and `saved-model-host-infer`, and asking `lane_applicability` directly
    turns up three more: the `byte-lm-host-*` trio.

    So "No GPU column at all" was advertising SIX gaps that no run on any
    hardware can close -- the same unreachable-count defect already fixed for
    `par-*` on the CPU axis and then on the GPU axis. Held out here, and
    reported under their own heading instead.

    Derived by intersecting `lane_applicability.degenerate()` over every GPU
    column, never a list of names: a lane that gains a device path must stop
    being vacuous by itself.
    """
    global _GPU_VACUOUS
    if _GPU_VACUOUS is None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import lane_applicability as la
        cols = ("apple-metal", "nvidia-1gpu", "amd-1gpu")
        _GPU_VACUOUS = set.intersection(*(set(la.degenerate(c)) for c in cols))
    return _GPU_VACUOUS


_CPU_VACUOUS = None


def cpu_vacuous_lanes():
    """Lanes a CPU column cannot judge at all, derived (2026-09-20).

    THE MIRROR OF `gpu_vacuous_lanes`, and it exists for the same reason that
    one does. `lane_applicability` refuses a lane on `cpu-host` for two
    different reasons, and only one of them is a gap:

      * DEGENERATE (device axis) -- the `par-*` drivers, already held out of
        both CPU-axis counts by the `two_device` flag below;
      * DEGENERATE, no CPU route -- `host_surface` declares no CPU family for
        the lane and it stands on a binding, so the CPU column has no
        arithmetic to run and the cell REFUSES rather than answering.

    The second kind is UNREACHABLE on the CPU axis, in both directions at
    once: no CPU run can ever declare a verifier for a class whose native
    entry exists only in a GPU binding, and no CPU run can ever move a
    sabotage build through a door that is not there.

    THIS SET IS EMPTY AS OF 2026-09-20 (lane/cpu-routes-gpu-only-four), and
    the two lanes it was written for are the reason to keep the derivation
    rather than the list. They were the two resident decode sessions:
    `mamba1_session_create` and `transformer_decode_session_create` are in
    `bindings/_mojolearn_mamba.mojo` and
    `bindings/_mojolearn_transformer.mojo` and in no host binding, and each
    constructor refused BY NAME on the host route. All of that is still true.
    What was wrong was the inference from it: a session's ARITHMETIC is not
    its residency, both host bindings already export the decode entry the
    session runs, and each class now carries a host arm over it. The lanes
    joined their families' `training_lanes` and stopped being vacuous here BY
    THEMSELVES, without a name being removed from anywhere -- which is what
    this function's last paragraph promises and is the whole reason it asks
    `lane_applicability` instead of holding a list.

    A LANE THAT DOES BELONG HERE still belongs here: listing it under "No CPU
    verifier declared" and "Sabotage not seen to move a build" would
    advertise gaps that no run on any hardware can close, the same defect
    already fixed for `par-*` on the CPU axis and then on the GPU axis. The
    bar, learned from those two, is to ask whether the thing that refuses is
    the thing the lane hashes.

    Derived by asking `lane_applicability` and reading the reason it gives,
    never a list of names: a lane whose family gains a host route stops being
    vacuous here by itself.
    """
    global _CPU_VACUOUS
    if _CPU_VACUOUS is None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import lane_applicability as la
        _CPU_VACUOUS = {lane for lane, why in la.degenerate("cpu-host").items()
                        if "declares no CPU route" in why}
    return _CPU_VACUOUS


def lane_rows(harness, surface_mod, cols):
    gpu = gpu_coverage(cols)
    two_dev = par_two_device(cols)
    cpu_seen = cpu_recorded(cols)
    moves, unpaired = sabotage_moves(cols)
    covered = set(surface_mod.covered_lanes())
    # A lane can be CPU-declared through the host-only registry without
    # belonging to a family's training lanes. `cross-val-folds` was pure
    # Python originally; its descriptor now requires core's CPU fold helpers.
    # Reading only training-lane membership would still miss its CPU verifier.
    # It has a CPU recording, an installed CPU-only wheel
    # selects it through `public_reference_lanes()`, and the matrix's own
    # "a GPU column cannot judge" section already says it is checked on the
    # cpu-host column. The count was measuring family membership and calling
    # it verification.
    #
    # MEMBERSHIP ALONE IS NOT THE TEST, and the first version of this made it
    # so. It classified on the registry and carried a comment claiming a
    # host-only lane with no CPU recording would still read as a gap -- which
    # was FALSE: `cpu_recorded` is collected as a field and feeds no count, so
    # nothing would ever have failed. A floor in prose is not a floor. The
    # registry entry now has to be accompanied by an actual committed CPU
    # column, so listing a lane here cannot by itself retire the gap.
    host_only = set(getattr(surface_mod, "PUBLIC_HOST_ONLY_LANES", ()))
    inference = set()
    family_of = {}
    define_of = {}
    for fam in surface_mod.FAMILIES:
        for lane in fam.get("training_lanes", ()):
            family_of.setdefault(lane, fam["family"])
            define_of.setdefault(lane, fam.get("sabotage_define"))
        for lane in fam.get("inference_lanes", ()):
            inference.add(lane)
            family_of.setdefault(lane, fam["family"])
            define_of.setdefault(lane, fam.get("sabotage_define"))

    rows = {}
    for lane in sorted(harness.LANES):
        spec = harness.BATCH.get(lane, "n/a:UNDECLARED")
        if isinstance(spec, str):
            batch = "n/a" if not spec.startswith("n/a:UNDECLARED") else "UNDECLARED"
            batch_why = spec
        else:
            batch = "part"
            batch_why = ""
        m = moves.get(lane, {})
        build = m.get("build", [])
        harness_moves = m.get("harness", [])
        if build:
            sab = "seen(build)"
        elif harness_moves:
            sab = "seen(harness)"
        elif define_of.get(lane):
            sab = "declared"
        else:
            sab = "none"
        cpu_kind = ("training" if lane in covered else
                    "inference" if lane in inference else
                    "host-only" if lane in host_only and cpu_seen.get(lane) else "")
        rows[lane] = dict(
            lane=lane,
            two_device=lane.startswith("par-"),
            gpu_vacuous=lane in gpu_vacuous_lanes(),
            cpu_vacuous=lane in cpu_vacuous_lanes(),
            # The drivers' OWN axis: vendor classes carrying a TWO-DEVICE
            # column for this lane. Empty for every non-`par-*` lane.
            par_two=sorted(two_dev.get(lane, {})),
            par_two_where=two_dev.get(lane, {}),
            gpu=sorted(gpu.get(lane, {})),
            gpu_where=gpu.get(lane, {}),
            cpu=cpu_kind,
            cpu_recorded=cpu_seen.get(lane, ""),
            family=family_of.get(lane, ""),
            sabotage=sab,
            sabotage_define=define_of.get(lane) or "",
            sabotage_parts=sorted({p for p, *_ in build}),
            sabotage_where=build[0][1] if build else (harness_moves[0][1] if harness_moves else ""),
            sabotage_same_commit=bool(build and build[0][3]),
            batch=batch, batch_why=batch_why,
            batch_seen=bool([p for p, *_ in (build + harness_moves) if p == "batch"]),
        )
    return rows, unpaired


def has_four(row):
    return (bool(row["gpu"]) and bool(row["cpu"])
            and row["sabotage"] == "seen(build)" and row["batch"] in ("part", "n/a"))


def algorithm_rows(harness, lanes, surface, harness_refs, family_of):
    refs = {}
    import inspect
    def reachable_references(fn, seen):
        # Follow helpers defined in the same harness, such as _rsn. Looking
        # only at a lane body falsely called ReferenceShardedNeighbors
        # uncovered even though two lanes execute it through that helper.
        if fn in seen:
            return set()
        seen.add(fn)
        try:
            source = inspect.getsource(fn)
            import textwrap
            tree = ast.parse(textwrap.dedent(source))
        except (OSError, TypeError, SyntaxError):
            return set()
        found = lane_references(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            helper = fn.__globals__.get(node.func.id)
            if (inspect.isfunction(helper)
                    and helper.__module__ == fn.__module__):
                found.update(reachable_references(helper, seen))
        return found

    for lane, fn in harness.LANES.items():
        refs[lane] = reachable_references(fn, set())
    algos = {}
    for name, (kind, where, target) in sorted(surface.items()):
        if name in NOT_ALGORITHMS or kind == "module":
            continue
        short = name.split(".")[-1]
        qualified = name.split(".")[0] in EXTRA_PUBLIC_MODULES or name.startswith("models.")
        want = {name} if qualified else {name, short, target}
        mine = sorted(l for l, r in refs.items() if want & r)
        rowset = [lanes[l] for l in mine]
        algos[name] = dict(
            name=name, kind=kind, where=where, lanes=mine,
            alias=target if target != short else "",
            routed=bool(want & harness_refs),
            host_family=",".join(family_of.get(short) or family_of.get(target) or []),
            gpu=sorted({c for r in rowset for c in r["gpu"]}),
            cpu=sorted({r["cpu"] for r in rowset if r["cpu"]}),
            sabotage=("seen(build)" if any(r["sabotage"] == "seen(build)" for r in rowset)
                      else "seen(harness)" if any(r["sabotage"] == "seen(harness)" for r in rowset)
                      else "declared" if any(r["sabotage"] == "declared" for r in rowset)
                      else "none" if rowset else ""),
            batch=("part" if any(r["batch"] == "part" for r in rowset)
                   else "n/a" if any(r["batch"] == "n/a" for r in rowset)
                   else "UNDECLARED" if rowset else ""),
            four=bool(rowset) and any(has_four(r) for r in rowset),
        )
    # COLLAPSE PACKAGE RE-EXPORTS (2026-09-19). A public package's
    # `__init__.py` says `from .causal_lm import CausalLM`, so
    # `models.CausalLM` and `models.causal_lm.CausalLM` ARE THE SAME OBJECT.
    # Verified by identity, not inferred: all six `models.*` pairs answer
    # True to `is`. `package_export` already resolves both to one `target`;
    # what was missing is that the ROW was still keyed by name, so one class
    # counted twice.
    #
    # It inflated the public-surface total and, worse, it inflated the GAP.
    # The 2026-09-19 audit read "35 entries with no identity lane", and SIX
    # of those were a second name for an object whose other name sat in the
    # same list. A number that double-counts is not a measure of what is
    # untested, and this one was about to send an agent to write lanes for
    # classes that already had a name in the queue.
    #
    # The kept name is the SHORTEST, which is the one a caller writes
    # (`models.CausalLM`, not `models.causal_lm.CausalLM`); the others are
    # listed in `reexport_of` so the collapse can be audited rather than
    # taken on trust.
    by_target = {}
    for name, row in algos.items():
        key = (row.get("where"), row.get("alias") or name.split(".")[-1])
        by_target.setdefault(key, []).append(name)
    for (where, _), names in by_target.items():
        if len(names) < 2 or not where:
            continue
        # only collapse names inside ONE package, never across the surface
        if len({n.split(".")[0] for n in names}) != 1:
            continue
        keep = min(names, key=lambda n: (n.count("."), len(n)))
        merged = sorted({l for n in names for l in algos[n]["lanes"]})
        algos[keep]["lanes"] = merged
        algos[keep]["reexport_of"] = sorted(n for n in names if n != keep)
        for n in names:
            if n != keep:
                del algos[n]
    return algos


# ------------------------------------------------------------------ rendering
