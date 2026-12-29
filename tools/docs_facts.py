#!/usr/bin/env python3
"""Facts the docs state that the tree already knows. Check them, or rewrite them.

    python3 tools/docs_facts.py --check     # fail if a doc disagrees with the tree
    python3 tools/docs_facts.py --write     # rewrite the marked spans
    python3 tools/docs_facts.py --print     # dump what the tree says

WHY. `tools/check_docs_reference_reality.py` exists because six statements in
this repository were wrong on 2026-09-03 and every one of them was TRUE WHEN
WRITTEN. That checker takes the two classes it can settle without guessing at
meaning: a `pixi run -e` naming an undefined environment, and a backticked
path that is not on disk. It deliberately stops there.

This file takes a third class, and it is the one that goes stale fastest. A
handful of facts have exactly ONE source of truth in the tree and are then
RESTATED in prose, in an install command, in a badge. The version is the worst
of them. On 2026-09-09 the README said "Version 0.6.0 is published on PyPI"
and pinned `pip install mojolearn==0.6.0` while `_version.py` said 0.7.0 and
the CHANGELOG had 0.7.0 published three days earlier. Nothing was lying; the
release moved and the prose did not. The same day the README described
`identical` as opt-in while `_backend.py` had been defaulting to it.

A restated fact needs either a generator or a gate, or it drifts. Prose is
worth writing by hand, so this does not template the README. It marks the few
spans that are pure restatement and can rewrite exactly those:

    Version **<!--fact:version-->0.7.0<!--/fact-->** is published on PyPI

The markers are HTML comments, invisible in every renderer that matters,
GitHub and PyPI included.

## The facts, and where each one actually lives

    version         python_capi/mojolearn_capi/_generated_constants.py   __version__
    version_date    CHANGELOG.md                   newest "## X (published D)"
    default_mode    python_capi/mojolearn_capi/_runtime.py   the MOJOLEARN_LIB_NAME fallback's mode
    doi             CITATION.cff                   doi:
    cpu_surface_counts, cpu_surface_table
                    capi/mojolearn_api.json        each estimator's and function's "devices"
    library_counts  capi/mojolearn_api.json        its estimators, and its functions less those that only a class's
                                                   method calls (tools/ops/method_bodies.py)
    (host_training_lanes, host_inference_surfaces, host_surface_table: RETIRED 2026-12-08,
    they described the old package's CPU host twins; see RETIRED_FACTS)

## What --check settles

  1. The places that carry the version agree: the adapter's generated
     constants (python_capi/pyproject.toml reads its version from them) and
     the newest published CHANGELOG heading. CITATION.cff carries no version.
  2. Every marked span in a doc matches the fact it names.
  3. Every `mojolearn==<version>` pin in a tracked doc is the current version.
     These are unmarked on purpose, because an install command should be
     copy-pasteable and a marker inside a fenced block is not.
  4. No doc calls a numeric mode "the default" except the mode of the library
     the adapter actually loads when MOJOLEARN_LIB_NAME is unset.

It does not read prose for meaning. A claim about what a measurement showed
still needs a person, and a checker that guesses produces false alarms.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: Docs whose marked spans are rewritten and whose pins are checked.
#: SUPPORT_MATRIX.md carries the CPU surface facts (`cpu_surface_counts`,
#: `cpu_surface_table`, from the C library's manifest) and is held to the same
#: marker check.
DOCS = ("README.md", "CONTRIBUTING.md", "docs/RELEASE_CHECKLIST.md",
        "SUPPORT_MATRIX.md")


#: (2026-12-08, lane old-python-tools) facts that described the old package itself (its CPU host twins, read by
#: executing bindings/mojolearn/host_surface.py). The product is the adapter over the C library now, whose CPU
#: column serves every estimator; nothing runs the old package. A span still marked with one of these names is
#: reported as retired (left as written, not checked) until the doc drops it.
RETIRED_FACTS = ("host_training_lanes", "host_inference_surfaces", "host_surface_table")

#: the adapter's generated constants (its version) and its runtime (the library it loads by default)
ADAPTER_CONSTANTS = "python_capi/mojolearn_capi/_generated_constants.py"
ADAPTER_RUNTIME = "python_capi/mojolearn_capi/_runtime.py"
#: the C library's manifest: the devices each estimator and function runs on (the CPU surface facts)
MANIFEST = "src/capi/mojolearn_api.json"  # repository-relative (the sources are under src/ since 2026-12-09)

MARKER = re.compile(
    r"<!--fact:(?P<name>[a-z_]+)-->(?P<value>.*?)<!--/fact-->", re.DOTALL
)
MODES = ("fast", "identical")


def _read(rel):
    p = ROOT / rel
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _manifest():
    """(the C library's manifest, {the path of a function that only a class's method calls: the class's spelling of it}):
    those are no public functions in any language (tools/ops/method_bodies.py) and are counted nowhere below."""
    import json
    if str(ROOT / "tools" / "ops") not in sys.path:
        sys.path.append(str(ROOT / "tools" / "ops"))
    from method_bodies import method_bodies
    text = _read(MANIFEST)
    if not text:
        raise SystemExit("docs_facts: no " + MANIFEST)
    manifest = json.loads(text)
    return manifest, method_bodies(manifest.get("functions") or [])


def library_counts():
    """(estimators, functions) the library serves by a public name, as text: "602", "4,303". (docs-site/conf.py fills its
    pages' {{estimator_count}} and {{function_count}} with these.)"""
    manifest, bodies = _manifest()
    return (f"{len(manifest.get('estimators') or []):,}",
            f"{sum(f['path'] not in bodies for f in manifest.get('functions') or []):,}")


def _device_facts():
    """The CPU surface, from the C library's manifest (capi/mojolearn_api.json): every estimator and function lists
    the devices it runs on ("cpu", "gpu"). `cpu_surface_counts` is one sentence of counts; `cpu_surface_table` lists
    the entries that do NOT run on both devices (the rest do), sorted by kind and name; a function that only a class's
    method calls is listed as that method."""
    manifest, bodies = _manifest()
    rows, both, total = [], 0, 0
    for kind, key, group in (("estimator", "estimators", "family"), ("function", "functions", "module")):
        for e in manifest.get(key, []):  # driver-loop: over the manifest's entries (a docs tool, one pass)
            devices = sorted(e.get("devices") or [])
            method = bodies.get(e["path"]) if kind == "function" else None
            total += method is None
            if devices == ["cpu", "gpu"]:
                both += method is None
                continue
            where = {("cpu",): "CPU only", ("gpu",): "GPU only"}.get(tuple(devices), ", ".join(devices) or "none")
            module = e.get(group) or ""
            rows.append(("method", method[len(module) + 1:], module, where) if method else (kind, e["name"], module, where))
    rows.sort()
    gpu_only = sum(1 for r in rows if r[3] == "GPU only" and r[0] != "method")
    cpu_only = sum(1 for r in rows if r[3] == "CPU only" and r[0] != "method")
    counts = (f"{both} of the {total} estimators and functions run on both the CPU and the GPU, "
              f"{gpu_only} on the GPU only and {cpu_only} on the CPU only")
    table = ["| name | kind | family or module | runs on |", "|---|---|---|---|"]
    table += [f"| `{name}` | {kind} | {group} | {where} |" for kind, name, group, where in rows]
    return {"cpu_surface_counts": counts, "cpu_surface_table": "\n".join(table)}


def facts():
    """Every fact, read from the one file that owns it."""
    out = {}

    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', _read(ADAPTER_CONSTANTS), re.M)
    if not m:
        raise SystemExit("docs_facts: no __version__ in " + ADAPTER_CONSTANTS)
    out["version"] = m.group(1)

    m = re.search(r"^## (\d+\.\d+\.\d+(?:\.\d+)?) \((?:published|unreleased) (\d{4}-\d{2}-\d{2})\)", _read("CHANGELOG.md"), re.M)
    out["changelog_version"] = m.group(1) if m else ""
    out["version_date"] = m.group(2) if m else ""
    published = re.search(r"^## (\d+\.\d+\.\d+(?:\.\d+)?) \(published (\d{4}-\d{2}-\d{2})\)", _read("CHANGELOG.md"), re.M)
    out["published_version"] = published.group(1) if published else ""
    out["published_date"] = published.group(2) if published else ""

    # the default column is the library the adapter loads when MOJOLEARN_LIB_NAME is unset. An empty fallback ("")
    # hands the choice to the selector (adapters/select/mojolearn_select.c), which picks only `identical` libraries
    # (the present GPU's, else the CPU library `mojolearn_core`); a named fallback carries its mode in its name.
    m = re.search(
        r'os\.environ\.get\(\s*"MOJOLEARN_LIB_NAME"\s*,\s*"([a-z0-9_]*)"',
        _read(ADAPTER_RUNTIME),
    )
    if not m:
        raise SystemExit("docs_facts: cannot find the MOJOLEARN_LIB_NAME fallback in " + ADAPTER_RUNTIME)
    lib = m.group(1)
    out["default_mode"] = "identical" if lib in ("", "mojolearn_core") else lib.rsplit("_", 1)[-1]

    out.update(_device_facts())
    out["library_counts"] = "%s estimators and %s functions" % library_counts()

    m = re.search(r"^doi:\s*(\S+)", _read("CITATION.cff"), re.M)
    out["doi"] = m.group(1) if m else ""
    # Every DOI CITATION.cff declares: the software concept DOI and the
    # preferred-citation (paper) DOI. Docs may cite either, nothing else.
    out["dois"] = re.findall(r"^\s*doi:\s*(\S+)", _read("CITATION.cff"), re.M)

    # python_capi/pyproject.toml takes its version from the generated constants (attr), so it cannot disagree
    return out


def _sources_agree(f):
    """The version is restated in the CHANGELOG. It has to say the same thing."""
    bad = []
    v = f["version"]
    for label, got in (
        ("CHANGELOG.md newest release heading", f["changelog_version"]),
    ):
        if got and got != v:
            bad.append(f"  {label} says {got}; {ADAPTER_CONSTANTS} says {v}")
    return bad


def _mode_claims(text, default_mode):
    """Any doc sentence naming a mode as the default, other than the real one."""
    bad = []
    for mode in MODES:
        if mode == default_mode:
            continue
        pat = re.compile(
            r"`?" + mode + r"`?[^.\n]{0,40}\bis the default\b"
            r"|\bdefaults? (?:to|is) `?" + mode + r"`?",
            re.I,
        )
        for m in pat.finditer(text):
            bad.append(m.group(0).strip())
    return bad


def check():
    f = facts()
    problems = list(_sources_agree(f))

    for rel in DOCS:
        text = _read(rel)
        if not text:
            continue

        for m in MARKER.finditer(text):
            name, got = m.group("name"), m.group("value")
            if name in RETIRED_FACTS:
                print(f"docs_facts: {rel}: <!--fact:{name}--> is retired (an old-package fact); not checked")
                continue
            if name not in f:
                problems.append(f"  {rel}: <!--fact:{name}--> names no known fact")
            elif got != f[name]:
                problems.append(f"  {rel}: {name} marked {got!r}, tree says {f[name]!r}")

        for m in re.finditer(r"mojolearn==(\d+\.\d+\.\d+(?:\.\d+)?)", text):
            if m.group(1) != f["version"]:
                problems.append(
                    f"  {rel}: pins mojolearn=={m.group(1)}, current version is {f['version']}"
                )

        #: The concept DOI is restated in a badge URL, a link URL and its link
        #: text. A marker cannot live inside a URL, so match the bare token.
        want = {w.group(1) for d in f["dois"] for w in [re.search(r"zenodo\.(\d+)", d)] if w}
        if want:
            for m in re.finditer(r"zenodo\.(\d+)", text):
                if m.group(1) not in want:
                    problems.append(
                        f"  {rel}: cites zenodo.{m.group(1)}, CITATION.cff declares {', '.join(f['dois'])}"
                    )

        for claim in _mode_claims(text, f["default_mode"]):
            problems.append(
                f"  {rel}: says {claim!r}, but the adapter's default library is {f['default_mode']!r}"
            )

    if problems:
        print("docs_facts: docs disagree with the tree\n", file=sys.stderr)
        print("\n".join(problems), file=sys.stderr)
        print("\nRun `python3 tools/docs_facts.py --write` for the marked spans;"
              "\nthe pins and the prose claims are edits a person makes.", file=sys.stderr)
        return 1

    marked = sum(len(MARKER.findall(_read(rel))) for rel in DOCS)
    print(f"docs_facts OK: {len(f)} facts, {marked} marked spans, version {f['version']}")
    return 0


def write():
    f = facts()
    changed = 0
    for rel in DOCS:
        p = ROOT / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")

        def sub(m):
            name = m.group("name")
            if name not in f:
                return m.group(0)
            return f"<!--fact:{name}-->{f[name]}<!--/fact-->"

        new = MARKER.sub(sub, text)
        if new != text:
            p.write_text(new, encoding="utf-8")
            print(f"  rewrote {rel}")
            changed += 1
    print(f"docs_facts: {changed} file(s) rewritten")
    return 0


def main(argv):
    mode = argv[1] if len(argv) > 1 else "--check"
    if mode == "--check":
        return check()
    if mode == "--write":
        return write()
    if mode == "--print":
        for k, v in sorted(facts().items()):
            print(f"{k:24} {v}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
