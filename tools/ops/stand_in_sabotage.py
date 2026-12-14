#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE DELIBERATE-MISTAKE CHECK OF THE FORMS TESTS: each mistake made in a GENERATED adapter must turn its forms test red.

    python3 tools/ops/stand_in_sabotage.py [--langs python,go,...] [--out DIR]    (default DIR build/stand_in_sabotage)
    python3 tools/ops/stand_in_sabotage.py --plan                                  list the patches, apply nothing

The mistakes are DATA (tools/ops/stand_in_sabotage.json): generic ones on the expected calls' cases (two value keys
swapped, a key dropped, two array keys swapped, two construction settings swapped) and literal ones. For each language,
each mistake in turn: the file is patched in place, `tools/ops/adapter_forms.sh <language>` runs over the stand-in built
once (ADAPTER_FORMS_STAND_IN), the run must be RED, the file is restored (also on an interrupt), and one line is
written: "SABOTAGE <language> <mistake>: red (caught)" or "...: GREEN (NOT CAUGHT)" or "...: not applicable (<why>)".
Exit status 0 only when every applicable mistake was caught and at least one per language applied.

PARALLEL PLAN: the languages are independent (each mistake touches only that language's files and runs that
language's forms test with its own ADAPTER_FORMS_DIR), so one process per language runs at once; within a language the
mistakes run one after another (they patch the same files). The stand-in is built once before.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tools", "ops", "stand_in_sabotage.json")
EXPECTED = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
LANGS = ("python", "go", "rust", "cpp", "julia", "r", "matlab", "lean", "mojo")
WINDOW = 6000  # the characters after a case's anchor in which its keys are looked for


def _case(expected, kind):
    """(anchor, key a, key b) of the first case a generic mistake fits, or None."""
    if kind in ("swap_value_keys", "drop_value_key"):
        for c in expected["functions"]:
            vs = c["values"]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    if vs[i]["kind"] != vs[j]["kind"] and "estimator" not in (vs[i]["kind"], vs[j]["kind"]):
                        return c["path"], vs[i]["name"], vs[j]["name"]
    if kind == "swap_array_keys":
        for c in expected["functions"]:
            if len(c["arrays"]) >= 2:
                return c["path"], c["arrays"][0]["name"], c["arrays"][1]["name"]
    if kind == "swap_setting_keys":
        for c in expected["estimators"]:
            vs = c["values"]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    if vs[i]["kind"] != vs[j]["kind"]:
                        return c["name"], vs[i]["name"], vs[j]["name"]
    return None


def _quoted(text, key, start, end):
    """The first quoted occurrence of `key` ("key" or 'key') in text[start:end]: (index, literal) or None."""
    best = None
    for q in ('"', "'"):
        at = text.find(q + key + q, start, end)
        if at >= 0 and (best is None or at < best[0]):
            best = (at, q + key + q)
    return best


def generic_patch(files, expected, kind):
    """(file, new text, what) of a generic mistake, or (None, None, why)."""
    found = _case(expected, kind)
    if found is None:
        return None, None, "no case of expected_calls.json fits %s" % kind
    anchor, a, b = found
    for path in files:
        text = open(path, encoding="utf-8").read()
        for q in ('"', "'"):
            at = text.find(q + anchor + q)
            if at < 0:
                continue
            end = min(len(text), at + WINDOW)
            qa, qb = _quoted(text, a, at, end), _quoted(text, b, at, end)
            if kind == "drop_value_key":
                if qa is None:
                    continue
                lit = qa[1]
                return path, text[:qa[0]] + lit[0] + a + "_sabotaged" + lit[0] + text[qa[0] + len(lit):], \
                    "%s: %s renamed %s_sabotaged" % (anchor, a, a)
            if qa is None or qb is None:
                continue
            (i, la), (j, lb) = sorted([qa, qb])
            new = text[:i] + lb + text[i + len(la):j] + la + text[j + len(lb):]
            return path, new, "%s: %s and %s swapped" % (anchor, a, b)
    return None, None, "no generated file holds %r with its keys %r, %r" % (anchor, a, b)


def literal_patch(p):
    path = os.path.join(ROOT, p["file"])
    text = open(path, encoding="utf-8").read()
    if text.count(p["find"]) != 1:
        return None, None, "%s holds the text %d times (once wanted)" % (p["file"], text.count(p["find"]))
    return path, text.replace(p["find"], p["replace"]), p["name"]


def plan(data, expected, lang):
    files = []
    for pattern in data["files"].get(lang, []):
        files += sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True))
    out = []
    for kind in data["generic"].get(lang, []):
        out.append((kind,) + generic_patch(files, expected, kind))
    for p in data["literal"].get(lang, []):
        out.append((p["name"],) + literal_patch(p))
    return out


def run_language(lang, patches, out_dir, stand_in):
    lines, caught, applied = [], 0, 0
    env = dict(os.environ, ADAPTER_FORMS_STAND_IN=stand_in, ADAPTER_FORMS_DIR=os.path.join(out_dir, lang))
    for name, path, new, what in patches:
        if path is None:
            lines.append("SABOTAGE %s %s: not applicable (%s)" % (lang, name, what))
            continue
        old = open(path, encoding="utf-8").read()
        applied += 1
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(new)
            log = os.path.join(out_dir, "%s_%s.log" % (lang, name))
            with open(log, "w") as fh:
                rc = subprocess.call(["bash", os.path.join(ROOT, "tools", "ops", "adapter_forms.sh"), lang],
                                     stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        finally:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(old)
        if rc != 0:
            caught += 1
            lines.append("SABOTAGE %s %s: red (caught): %s (log %s)" % (lang, name, what, log))
        else:
            lines.append("SABOTAGE %s %s: GREEN (NOT CAUGHT): %s (log %s)" % (lang, name, what, log))
    return lines, caught, applied


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "stand_in_sabotage"))
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args(argv)
    data = json.load(open(DATA, encoding="utf-8"))
    expected = json.load(open(EXPECTED, encoding="utf-8"))
    langs = [x for x in a.langs.split(",") if x]
    plans = {lang: plan(data, expected, lang) for lang in langs}
    if a.plan:
        for lang in langs:
            for name, path, _new, what in plans[lang]:
                print("PLAN %s %s: %s%s" % (lang, name, what, "" if path is None else " (%s)" % os.path.relpath(path, ROOT)))
        return 0
    os.makedirs(a.out, exist_ok=True)
    stand_in = os.path.join(a.out, "stand_in")
    if subprocess.call(["bash", os.path.join(ROOT, "tools", "ops", "stand_in_build.sh"), "--out-dir", stand_in],
                       stdout=open(os.path.join(a.out, "stand_in_build.log"), "w"), stderr=subprocess.STDOUT) != 0:
        print("stand_in_sabotage: the stand-in did not build (%s)" % os.path.join(a.out, "stand_in_build.log"))
        return 2
    print("stand_in_sabotage: PARALLEL PLAN: %d languages at once on %d cores" % (len(langs), os.cpu_count() or 1))
    bad = 0
    with ThreadPoolExecutor(max_workers=len(langs)) as pool:
        results = list(pool.map(lambda lang: run_language(lang, plans[lang], a.out, stand_in), langs))
    for lang, (lines, caught, applied) in zip(langs, results):
        for line in lines:
            print(line)
        if applied == 0 or caught < applied:
            bad += 1
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("stand_in_sabotage: the tree is not as it was:\n" + dirty)
        return 2
    print("stand_in_sabotage: %s" % ("every applied mistake caught" if bad == 0 else "%d language(s) not proven" % bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
