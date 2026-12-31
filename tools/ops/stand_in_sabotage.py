#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE DELIBERATE-MISTAKE CHECK OF THE FORMS TESTS: every kind of mistake, made in every language's adapter, must turn
that language's forms test red.

    python3 tools/ops/stand_in_sabotage.py [--langs python,go,...] [--out DIR]    (default DIR build/stand_in_sabotage)
    python3 tools/ops/stand_in_sabotage.py --plan                                  list the patches, apply nothing

The mistakes are DATA (tools/ops/stand_in_sabotage.json): per language and per kind, a key rule on the expected calls'
first fitting case or a literal patch, written as that adapter really writes its text. For each language, each kind in
turn: the file is patched in place, `tools/ops/adapter_forms.sh <language>` runs over the stand-in built once
(ADAPTER_FORMS_STAND_IN), the run must be RED, and the file is restored to its exact bytes (in a `finally`, also on a
crash or an interrupt: SIGTERM is turned into one). One line per kind: "SABOTAGE <language> <kind>: red (caught)",
"...: GREEN (NOT CAUGHT)" or "...: ERROR (not applicable: <why>)". Exit status 0 only when every kind of every
language applied and was caught.

THE TREE AFTER: before anything is patched the check records `git status --porcelain` and the bytes of every file it
will patch; afterwards each patched file is compared byte for byte with its recorded bytes and the status with the
recorded status. A difference is reported (rc 2) naming the file. (So an edit made by someone else in the same
worktree while the check runs also shows as a difference: run it in a worktree no one edits.)

PARALLEL PLAN: the languages are independent (each kind touches only that language's files and runs that language's
forms test with its own ADAPTER_FORMS_DIR), so one process per language runs at once; within a language the kinds run
one after another (they may patch the same files). The stand-in is built once before.
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tools", "ops", "stand_in_sabotage.json")
EXPECTED = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
sys.path.insert(0, os.path.join(ROOT, "tools", "ops"))
import verdict_table as VT  # noqa: E402  (the deliberate-mistake rows: their key, the stored result)
WINDOW = 8000  # the characters after an anchor (or its start marker) in which the keys are looked for


def _case(expected, kind):
    """(fields for the anchor template, key a, key b) of the first case a key kind fits, or None."""
    if kind in ("swap_value_keys", "drop_value_key"):
        for c in expected["functions"]:
            # (a number given for an array is no named value of the call: the case's "numbers")
            vs = [v for v in c["values"] if v["kind"] != "estimator" and v["name"] not in c.get("numbers", ())]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    if vs[i]["kind"] != vs[j]["kind"]:
                        return _path_fields(c["path"]), vs[i]["name"], vs[j]["name"]
    if kind == "swap_array_keys":
        for c in expected["functions"]:
            arrays = [a for a in c["arrays"] if not a.get("inplace")]
            if len(arrays) >= 2:
                return _path_fields(c["path"]), arrays[0]["name"], arrays[1]["name"]
    if kind == "swap_setting_keys":
        for c in expected["estimators"]:
            vs = c["values"]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    if vs[i]["kind"] != vs[j]["kind"]:
                        return {"class": c["name"]}, vs[i]["name"], vs[j]["name"]
    return None


#: the placeholder tokens of a rule's anchor and key (plain text, filled by str.replace: a rule is code, its braces,
#: brackets and dots are its own characters; no rule is a regular expression or a format string)
TOKENS = {"path": "@PATH@", "ident": "@IDENT@", "flat": "@FLAT@", "class": "@CLASS@", "key": "@KEY@"}


def fill(pattern, **fields):
    """`pattern` with each placeholder token of `fields` replaced by its value (str.replace only)."""
    out = pattern
    for name, value in fields.items():
        out = out.replace(TOKENS[name], value)
    return out


def _path_fields(path):
    return {"path": path, "ident": path.split(".")[-1], "flat": path.replace(".", "_")}


def _find_key(text, literal, start, end):
    """The first occurrence of `literal` in text[start:end] not preceded by an identifier character (when the literal
    begins with one), or -1."""
    at = text.find(literal, start, end)
    while at >= 0:
        if not (literal[0].isalnum() or literal[0] == "_") or at == 0 or not (text[at - 1].isalnum()
                                                                              or text[at - 1] == "_"):
            return at
        at = text.find(literal, at + 1, end)
    return -1


def key_patch(files, expected, kind, rule):
    """(file, new text, what) of a key rule, or (None, None, why)."""
    found = _case(expected, kind)
    if found is None:
        return None, None, "no case of expected_calls.json fits %s" % kind
    fields, a, b = found
    anchor = fill(rule["anchor"], **fields)
    why = "no file of %s holds the anchor %r" % (", ".join(os.path.relpath(f, ROOT) for f in files) or "(none)", anchor)
    for path in files:
        text = open(path, encoding="utf-8").read()
        at = text.find(anchor)
        while at >= 0:
            begin = at + len(anchor)
            if rule.get("start"):
                s = text.find(rule["start"], begin, begin + WINDOW)
                if s < 0:
                    why = "%s: the start %r does not follow %r" % (os.path.relpath(path, ROOT), rule["start"], anchor)
                    at = text.find(anchor, at + 1)
                    continue
                begin = s + len(rule["start"])
            end = min(len(text), begin + WINDOW)
            la, lb = fill(rule["key"], key=a), fill(rule["key"], key=b)
            ia, ib = _find_key(text, la, begin, end), _find_key(text, lb, begin, end)
            if kind == "drop_value_key" and ia >= 0:
                lr = fill(rule["key"], key=a + "_sabotaged")
                return path, text[:ia] + lr + text[ia + len(la):], "%s: %s renamed %s_sabotaged" % (anchor, a, a)
            if kind != "drop_value_key" and ia >= 0 and ib >= 0:
                (i, li), (j, lj) = sorted([(ia, la), (ib, lb)])
                new = text[:i] + lj + text[i + len(li):j] + li + text[j + len(lj):]
                return path, new, "%s: %s and %s swapped" % (anchor, a, b)
            why = "%s: after %r no %r and %r" % (os.path.relpath(path, ROOT), anchor, la, lb)
            at = text.find(anchor, at + 1)
    return None, None, why


def literal_patch(rule):
    path = os.path.join(ROOT, rule["file"])
    if not os.path.exists(path):
        return None, None, "%s does not exist" % rule["file"]
    text = open(path, encoding="utf-8").read()
    want = rule.get("count", 1)
    if text.count(rule["find"]) != want:
        return None, None, "%s holds the text %d times (%d wanted)" % (rule["file"], text.count(rule["find"]), want)
    return path, text.replace(rule["find"], rule["replace"]), "%s: %s" % (rule["file"], rule["find"][:60])


def plan(data, expected, lang):
    entry = data["languages"].get(lang) or {}
    files = []
    for pattern in entry.get("files", []):
        files += sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True))
    out = []
    for kind in data["kinds"]:
        rule = entry.get(kind)
        if rule is None:
            out.append((kind, None, None, "no rule for %s in tools/ops/stand_in_sabotage.json" % lang))
        elif "impossible" in rule:
            # a kind no adapter text of this language can make (its stated reason): listed, not applied, no error
            out.append((kind, "IMPOSSIBLE", None, rule["impossible"]))
        elif "find" in rule:
            out.append((kind,) + literal_patch(rule))
        else:
            out.append((kind,) + key_patch(files, expected, kind, rule))
    return out


def split_reuse(repo, langs, blobs):
    """({language: key now}, {language: stored row reused}): a language is reused only when its stored
    deliberate-mistake row passed at the key its files have now (verdict_table, THE DELIBERATE-MISTAKE ROWS)."""
    keys = {lang: VT.sabotage_key(blobs, lang) for lang in langs}
    return keys, VT.sabotage_reusable(repo, keys)


def run_language(lang, patches, out_dir, stand_in):
    lines, ok = [], True
    env = dict(os.environ, ADAPTER_FORMS_STAND_IN=stand_in, ADAPTER_FORMS_DIR=os.path.join(out_dir, lang))
    for kind, path, new, what in patches:
        if path is None:
            ok = False
            lines.append("SABOTAGE %s %s: ERROR (not applicable: %s)" % (lang, kind, what))
            continue
        if path == "IMPOSSIBLE":
            lines.append("SABOTAGE %s %s: removed: impossible in this language (%s)" % (lang, kind, what))
            continue
        with open(path, "rb") as fh:
            old = fh.read()
        log = os.path.join(out_dir, "%s_%s.log" % (lang, kind))
        # (each kind its own forms directory: the language's test log of every mistake is kept, never overwritten)
        env["ADAPTER_FORMS_DIR"] = os.path.join(out_dir, lang, kind)
        rc = None
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(new)
            with open(log, "w") as fh:
                rc = subprocess.call(["bash", os.path.join(ROOT, "tools", "ops", "adapter_forms.sh"), lang],
                                     stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        finally:
            with open(path, "wb") as fh:
                fh.write(old)
        if rc not in (0, None):
            lines.append("SABOTAGE %s %s: red (caught): %s (log %s)" % (lang, kind, what, log))
        else:
            ok = False
            lines.append("SABOTAGE %s %s: GREEN (NOT CAUGHT): %s (log %s)" % (lang, kind, what, log))
    return lines, ok


def _status():
    return subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                          text=True).stdout


def _raise_interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--langs", default="python,go,rust,cpp,julia,r,matlab,lean,mojo")
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "stand_in_sabotage"))
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse a language's stored green result when its key is unchanged (adapter_forms.sh; the "
                         "release freeze runs without it)")
    a = ap.parse_args(argv)
    data = json.load(open(DATA, encoding="utf-8"))
    expected = json.load(open(EXPECTED, encoding="utf-8"))
    langs = [x for x in a.langs.split(",") if x]
    keys, reused = {}, {}
    if not a.plan:
        # the keys over the files as they are BEFORE any mistake is made (the check edits and restores them)
        keys, reused = split_reuse(ROOT, langs, VT.worktree_blobs(VT.Path(ROOT)))
        if not a.reuse:
            reused = {}
        for lang in langs:
            if lang in reused:
                print("stand_in_sabotage: %s reused (key %s, green at %s)" % (lang, keys[lang][:12],
                                                                             reused[lang]["ran_sha"][:10]))
            else:
                print("stand_in_sabotage: %s executed (key %s)" % (lang, keys[lang][:12]))
        langs = [x for x in langs if x not in reused]
        if not langs:
            print("stand_in_sabotage: every kind of every language applied and caught (every language reused)")
            return 0
    plans = {lang: plan(data, expected, lang) for lang in langs}
    missing = [(lang, kind, what) for lang in langs for kind, path, _n, what in plans[lang] if path is None]
    if a.plan:
        for lang in langs:
            for kind, path, _new, what in plans[lang]:
                if path is None:
                    print("PLAN %s %s: ERROR (not applicable: %s)" % (lang, kind, what))
                elif path == "IMPOSSIBLE":
                    print("PLAN %s %s: removed: impossible in this language (%s)" % (lang, kind, what))
                else:
                    print("PLAN %s %s: %s (%s)" % (lang, kind, what, os.path.relpath(path, ROOT)))
        return 1 if missing else 0
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    before = _status()
    targets = sorted({p for lang in langs for _k, p, _n, _w in plans[lang] if p and p != "IMPOSSIBLE"})
    snapshot = {p: open(p, "rb").read() for p in targets}
    stand_in = os.path.join(a.out, "stand_in")
    rc = 0
    done = {}
    try:
        with open(os.path.join(a.out, "stand_in_build.log"), "w") as fh:
            if subprocess.call(["bash", os.path.join(ROOT, "tools", "ops", "stand_in_build.sh"), "--out-dir", stand_in],
                               stdout=fh, stderr=subprocess.STDOUT) != 0:
                print("stand_in_sabotage: the stand-in did not build (%s)" % os.path.join(a.out, "stand_in_build.log"))
                return 2
        print("stand_in_sabotage: PARALLEL PLAN: %d languages at once on %d cores" % (len(langs), os.cpu_count() or 1))
        def timed(lang):
            start = time.time()
            lines, ok = run_language(lang, plans[lang], a.out, stand_in)
            return lines, ok, int(time.time() - start)

        with ThreadPoolExecutor(max_workers=len(langs)) as pool:
            results = list(pool.map(timed, langs))
        for lang, (lines, ok, _s) in zip(langs, results):
            for line in lines:
                print(line)
            if not ok:
                rc = 1
        done = {lang: (ok, keys[lang], secs, os.path.relpath(os.path.join(a.out, lang), ROOT))
                for lang, (_l, ok, secs) in zip(langs, results)}
    finally:
        changed = []
        for p, old in snapshot.items():
            if open(p, "rb").read() != old:
                with open(p, "wb") as fh:
                    fh.write(old)
                changed.append(os.path.relpath(p, ROOT))
        after = _status()
        if changed or after != before:
            print("stand_in_sabotage: the tree differs from its state before the check: restored %s; status before:\n%s"
                  "status after:\n%s" % (", ".join(changed) or "nothing", before, after))
            rc = 2
    if done and rc != 2:
        # each language just run recorded (green or red: a red row is never reused), the others kept
        print("stand_in_sabotage: recorded in %s" % VT.write_sabotage(VT.Path(ROOT), done))
    print("stand_in_sabotage: %s" % ("every kind of every language applied and caught" if rc == 0 else
                                     "NOT PROVEN (rc %d): see the ERROR / GREEN / tree lines above" % rc))
    return rc


if __name__ == "__main__":
    sys.exit(main())
