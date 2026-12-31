#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE NAME CHECK OF THE GENERATED ADAPTERS (lane adapter-names, 2026-12-09).

From the manifest alone (capi/mojolearn_api.json and the conformance documents of capi/tests/conformance.cases
that gen_adapters.py reads), every
identifier every language template emits is checked against that language's words (adapter_templates/names.py):
legal (characters, reserved words, the escapes the language has) and collision-free (two core names of one scope that
give one emitted name; case-folded in a "file:" scope, where each name is a file on a case-insensitive file system).
A failure names the language, the scope (the place), the kind, the core name and the emitted text.

Each template answers its identifiers with `identifiers(plans)`: (scope, kind, core name, emitted text) for every
name it writes, from the same naming functions its render uses (names.ident through the template's helpers). The
nine languages are independent units: they are walked side by side, one process per language, as many at once as
the machine has cores (each worker reads the manifest files once; `--workers` lowers the count where memory is
short, the resident size per worker not yet measured).

    python3 tools/ops/check_adapter_names.py               every language; rc 1 on any failure
    python3 tools/ops/check_adapter_names.py --lang julia  one language

tools/ops/gen_adapters.py runs the same check after it writes (and with --check).
"""
import argparse
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adapter_templates import names  # noqa: E402
from adapter_templates import plan  # noqa: E402
import conformance_cases  # noqa: E402

SRC = REPO / "src"  # the Mojo import root (2026-12-09, the move under src/)
MANIFEST = SRC / "capi" / "mojolearn_api.json"
# lane cases-one (2026-12-10): the one case file carries both conformance documents (was conformance.json and
# function_conformance.json)
CASES = conformance_cases.CASES


def template_of(lang):
    return importlib.import_module("adapter_templates.%s_template" % lang)


def check_identifiers(lang, rows):
    """The failures of one language's identifiers (rows of (scope, kind, core, emitted)), in words."""
    failures = []
    seen = {}
    for row in rows:
        try:
            scope, kind, core, emitted = row
        except (TypeError, ValueError):
            failures.append("%s: identifiers() gave %r, not (scope, kind, core, emitted)" % (lang, row))
            continue
        if kind not in names.KINDS:
            failures.append("%s: %s: %r (core %r): no kind %r (names.KINDS)" % (lang, scope, emitted, core, kind))
            continue
        reason = names.legal(lang, emitted, kind)
        if reason:
            failures.append("%s: %s: %s %r (core name %r) is not legal: %s" % (lang, scope, kind, emitted, core,
                                                                             reason))
            continue
        key = (scope, names.fold(scope, emitted, lang))
        other = seen.get(key)
        if other is None:
            seen[key] = (core, kind, emitted)
        elif other[0] != core:
            failures.append("%s: %s: %s %r (core name %r) collides with %s %r (core name %r)" % (
                lang, scope, kind, emitted, core, other[1], other[2], other[0]))
    return failures


def check_plans(lang, plans):
    """The failures of one language over built plans."""
    template = template_of(lang)
    hook = getattr(template, "identifiers", None)
    if hook is None:
        return ["%s: %s_template has no identifiers(plans): its names are not checked" % (lang, lang)]
    try:
        rows = list(hook(plans))
    except Exception as e:  # noqa: BLE001 - a template error is a failure of the check, in words
        return ["%s: identifiers(plans) raised %s: %s" % (lang, type(e).__name__, e)]
    return check_identifiers(lang, rows)


def _load(paths):
    """(manifest, member conformance, function conformance) from (the manifest path, the case file path)."""
    manifest_path, cases_path = paths
    member, function = conformance_cases.documents(conformance_cases.read_cases_file(cases_path))
    return json.loads(Path(manifest_path).read_text()), member, function


def _check_language(args):
    """One worker: one language over the manifest files (read in the worker, so only paths cross processes)."""
    lang, paths = args
    manifest, conformance, function_conformance = _load(paths)
    return lang, check_plans(lang, plan.language_plans(lang, manifest, conformance, function_conformance))


def check_files(langs=None, paths=(MANIFEST, CASES), workers=None):
    """{lang: [failures]} for `langs` (every language when None), the languages side by side across the cores."""
    langs = [l for l in (langs or names.LANGS) if l in names.LANGS]
    if not langs:
        return {}
    workers = workers or max(1, min(len(langs), os.cpu_count() or 1))
    jobs = [(lang, tuple(str(p) for p in paths)) for lang in langs]
    if workers == 1:
        return dict(_check_language(j) for j in jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_check_language, jobs))


def report(found):
    """Print every failure; the count of failures."""
    n = 0
    for lang in sorted(found):
        for line in found[lang]:
            print("ADAPTER NAME %s" % line)
            n += 1
    print("check_adapter_names: %s, %d failures" % (", ".join(sorted(found)), n))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=list(names.LANGS) + ["all"], default="all")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    langs = list(names.LANGS) if args.lang == "all" else [args.lang]
    return 1 if report(check_files(langs, workers=args.workers)) else 0


if __name__ == "__main__":
    sys.exit(main())
