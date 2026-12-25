#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
"""THE CROSS-LANGUAGE IDENTITY TEST'S VERDICT AND RECORD (lane w620, 2026-12-21): plain rules over what the ten
languages' case runners printed, each rule a function with its test (tools/tests/test_cross_language_once.py), as
src/core/multi_gpu_verdict.mojo holds the joint AMD + NVIDIA test's. It decides nothing about the product's numbers:
every digest it compares is the core's (each runner prints the core's digest of each answer:
tools/ops/adapter_templates/cross_language.py); it only says whether they are all the same, and that every language and
every device the run claims was there.

    cross_language_verdict.py collect --run <install_checks.sh results> --column <cpu|nvidia|amd|apple> --out <column.json>
        one device column: per language its runner's lines (logs/<lang>[-<vendor>].log), its exit word (rc/), its
        toolchain (toolchains.txt: `<lang>\\t<version line>`) and the machine (machine.txt: `<key> <value>` lines)
    cross_language_verdict.py verdict --column <column.json> ... --commit <sha> --columns <cpu,nvidia,amd,apple>
            [--form cross-language|rehearsal] [--tamper] [--date D] --out <verdict.json>
        THE VERDICT over the columns (the rules below), written as the record's JSON; exit 0 PASS, 1 FAIL, 3 INCOMPLETE
    cross_language_verdict.py record --verdict <verdict.json> --commit <sha>
        copies a PASSING verdict of the cross-language form, of that commit, to docs/verification/cross-language-
        identity.json of this checkout (refused otherwise: the repository holds passing evidence only)

THE RULES (`verdict`), every finding named:
  1. every column the run claims is there (--columns), and no other;
  1b. (lane w843) every column's programs were the commit's (the commit its machine wrote), and the Linux columns ran the
     same packages;
  2. every one of the ten languages is there in every column, its runner exited 0 and printed its XLANG_END line with
     the number of cases; a language missing from a column makes the record INCOMPLETE, naming the language, the
     column and why (its runner's error line, or "not run"), never a PASS;
  3. every language of a column ran on that column's library: its runtime_report's vendor is the column's (cpu, cuda,
     hip, metal), and every language and column ran the SAME library release (version and schema hash);
  4. every case of tools/ops/cross_language_cases.txt is there in every language and column, with the same parts, and
     none is REFUSED (a case gen_adapters.py could not make plain, a CROSS_LANGUAGE GAP note, prints nothing: FAIL);
  5. every digest of a (case, part) is the same 64 hex digits in every language and every column;
  5b. every answer (every part but `state`) names the dtype word and the rows x cols of the array the language handed
     to digest, read from that array in the language: the same in every language and column (a language that saw
     another dtype or shape FAILS, named, even where a retype would have hidden it); `held=` (R's doubles, the Mojo
     API's float64 function outputs: an exact retype) is recorded per language, never a pass of its own;
  5c. (lane w691) NOT APPLICABLE: a language may print `XLANG <case> <part> NOT_APPLICABLE <why>` for a case the case
     list DECLARES it omits (`<case> not_applicable <language> - <why>`); the record lists every such line, it is never
     counted as agreement (rule 5 compares digests only), and a language that prints it for a case the list does not
     declare it omits FAILS, named (more languages than declared omitting a case); a case every language omits FAILS;
  5d. (lane w691) SAME AS: a case of kind `dlpack` restates its target case (the same call with its arrays lent as
     DLPack tensors): every agreed digest of its parts equals the target's agreed digest of the same part;
  6. the record names the commit, the date, the case list's sha256, and per language and column its toolchain, what
     ran it (`ran_as`: the MATLAB row under GNU Octave is recorded as Octave, never as MATLAB), the library version,
     the machine and every digest;
  7. (lane w843) THE COMPARISON ROWS (`comparison`): one row per language x column x case group (the case list's kinds)
     with the answers compared with the C program's on the CPU column, equal, different, refused, not applicable and
     unmatched; a language that did not run has its rows too, "not exercised" with why, so none is ever silently
     absent. An exercised row that compared nothing, or holds a different or unmatched answer, FAILS. A case list with
     no case, an answer of no elements and a case whose named answer nobody printed FAIL (rules 4 and 5b): a run that
     compared nothing never passes.
`record` judges the verdict's own columns again and writes nothing unless they give the PASS it states.
--tamper moves the last hex digit of the first digest of the first column before rule 5: the verdict must then FAIL
(the rehearsal proves it can). A rehearsal (--form rehearsal) is one machine's columns; `record` refuses it, and it
refuses a verdict without a date or without the CPU, NVIDIA and AMD columns (the paper's "CPU and GPU vendors").
PASS: no finding and no language missing. INCOMPLETE: no finding, and a language could not run on a column (named
with why): never written as passing. FAIL: any finding.

PARALLEL PLAN: none needed; the verdict is a few thousand string compares over files already on disk."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tools" / "ops" / "cross_language_cases.txt"
RECORD = ROOT / "docs" / "verification" / "cross-language-identity.json"
FORMAT = "mojolearn-cross-language-identity/1"
LANGUAGES = ("c", "cpp", "go", "rust", "julia", "python", "r", "matlab", "lean", "mojo")
#: each device column and the vendor word its library reports (runtime_report's "vendor")
COLUMNS = {"cpu": "cpu", "nvidia": "cuda", "amd": "hip", "apple": "metal"}
#: the suffix install_checks.sh gives a GPU machine's rows (INSTALL_EXPECT_AUTO: <language>-<vendor>); the Apple
#: column is the macOS archive's own choice on a Mac with no name given (its library choice is the Metal library
#: there), so its rows carry no suffix
ROW_SUFFIX = {"cpu": "", "nvidia": "-cuda", "amd": "-hip", "apple": ""}
#: the columns a record must hold (the paper's "GPU and CPU vendors"; Apple's GPU is added on the orchestrator's Mac)
RECORD_COLUMNS = ("cpu", "nvidia", "amd")
HEX64 = re.compile(r"[0-9a-f]{64}")
#: (lane w669) TEXT: a list of str handed to digest as the list it is (the h5ad state case's text element), rows x cols
#: its count x 1
DTYPES = ("F32", "F64", "I32", "I64", "TEXT")
SHAPE = re.compile(r"[0-9]+x[0-9]+")
PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"
#: the case groups, the kinds of the case list that are a case: attribute (lane w646b) is a fitted attribute read by
#: name; state (w651) a state a function returns, then a method on it; dlpack (w691) a function case restated with its
#: arrays lent as DLPack tensors (adapter_templates/cross_language.py)
GROUPS = ("estimator", "function", "attribute", "state", "dlpack")
#: (lane w843) THE REFERENCE of the comparison rows: the C program's answers on this column (else the first column's)
REFERENCE_LANGUAGE, REFERENCE_COLUMN = "c", "cpu"


def case_names(path=CASES):
    """The cases of the list in its order (its GROUPS lines; family and not_applicable lines name no case)."""
    return [p[0] for p in _case_lines(path)]


def _case_lines(path):
    """The five fields of each line of the case list that is a case. A line of another form or kind is refused, never
    passed over: a case it names would be missing from the verdict unseen."""
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 5 or parts[1] not in GROUPS + ("family", "not_applicable"):
            raise ValueError("%s:%d: no case, family or not_applicable line: %r" % (path, n, line[:80]))
        if parts[1] in GROUPS:
            yield parts


def case_groups(path=CASES):
    """(lane w843) {case: its kind}: the case groups of the record's comparison rows."""
    return {p[0]: p[1] for p in _case_lines(path)}


def required_answers(path=CASES):
    """(lane w843) {case: the method or attribute the case list says it answers}: a run in which every language left the
    answer out would agree on `state` alone (rule 4)."""
    return {p[0]: p[3] for p in _case_lines(path) if p[1] in ("estimator", "attribute") and p[3] != "-"}


def declared_omissions(path=CASES):
    """(lane w691) {(language, case): why} of the case list's `<case> not_applicable <language> - <why>` lines: the
    cases a language declares it has no form of (rule 5c)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if not line.startswith("#") and len(parts) == 5 and parts[1] == "not_applicable":
            out[(parts[2], parts[0])] = parts[4]
    return out


def same_as(path=CASES):
    """(lane w691) {case: target} of the case list's `dlpack` lines (rule 5d)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if not line.startswith("#") and len(parts) == 5 and parts[1] == "dlpack":
            out[parts[0]] = parts[2]
    return out


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_of(text):
    """The 64 hex digits of a runner's digest text (the core's answer as the language holds it: bare, or a JSON
    string in quotes), or None when it is anything else."""
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] == '"':
        t = t[1:-1]
    return t if HEX64.fullmatch(t) else None


def parse_runner(text):
    """{"report": the runtime_report JSON text or None, "lines": {(case, part): ("digest", hex) | ("refused", why) |
    ("not_applicable", why) (lane w691: a declared omission, rule 5c) | ("invalid", text)}, "forms": {(case, part): (dtype, "<rows>x<cols>", held or "")} of every digest line that names
    them (an answer's: tools/ops/adapter_templates/cross_language.py), "end": the XLANG_END count or None, "error": the
    first INSTALL_CHECK error line or None, "repeated": [(case, part)] printed twice}."""
    out = {"report": None, "lines": {}, "forms": {}, "end": None, "error": None, "repeated": []}
    for line in text.splitlines():
        if line.startswith("INSTALL_CHECK report ") and out["report"] is None:
            out["report"] = line[len("INSTALL_CHECK report "):]
        elif line.startswith("INSTALL_CHECK error") and out["error"] is None:
            out["error"] = line
        elif line.startswith("XLANG_END\t"):
            try:
                out["end"] = int(line.split("\t", 1)[1].strip())
            except ValueError:
                out["end"] = None
        elif line.startswith("XLANG\t"):
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            key = (parts[1], parts[2])
            if key in out["lines"]:
                out["repeated"].append(key)
            if parts[3] == "REFUSED":
                out["lines"][key] = ("refused", "\t".join(parts[4:]) or "(no text)")
            elif parts[3] == "NOT_APPLICABLE":
                out["lines"][key] = ("not_applicable", "\t".join(parts[4:]) or "(no text)")  # (lane w691, rule 5c)
            else:
                h = digest_of(parts[3])
                out["lines"][key] = ("digest", h) if h else ("invalid", parts[3])
                if h and len(parts) >= 6:
                    held = parts[6][len("held="):] if len(parts) > 6 and parts[6].startswith("held=") else ""
                    out["forms"][key] = (parts[4].strip(), parts[5].strip(), held.strip())
    return out


def ran_as(lang, toolchain):
    """What ran a language's row: for MATLAB, "GNU Octave" or "MATLAB" from its toolchain line (the job's
    `toolchains`: Octave when no `matlab` is on the PATH), so a row Octave ran is never recorded as MATLAB; for every
    other language, the language."""
    if lang != "matlab":
        return lang
    if toolchain.startswith("GNU Octave"):
        return "GNU Octave"
    if toolchain.startswith("MATLAB"):
        return "MATLAB"
    return "unknown (toolchain line %r)" % toolchain[:60]


def report_fields(report):
    """(version, schema hash, vendor) of a runtime_report JSON text (each "" when absent)."""
    try:
        data = json.loads(report) if report else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    return (str(data.get("version", "")), str(data.get("schema_hash", "")), str(data.get("vendor", "")))


def read_pairs(path, sep):
    """{key: value} of a file of `<key><sep><value>` lines ({} when absent)."""
    p = Path(path)
    if not p.is_file():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if sep in line:
            k, v = line.split(sep, 1)
            out[k.strip()] = v.strip()
    return out


def collect(run, column):
    """One device column from an install_checks.sh results directory (INSTALL_PROGRAM=cross_language): per language its
    status ("ran" or "missing" with why), its exit word, its lines, its library report and its toolchain."""
    run = Path(run)
    tool = read_pairs(run / "toolchains.txt", "\t")
    summary = run / "SUMMARY.md"
    red = dict(re.findall(r"^- (\S+): red: (.*)$", summary.read_text(encoding="utf-8", errors="replace"), re.M)) \
        if summary.is_file() else {}
    langs = {}
    for lang in LANGUAGES:
        row = lang + ROW_SUFFIX[column]
        log = run / "logs" / (row + ".log")
        rc_path = run / "rc" / row
        rc = rc_path.read_text().strip() if rc_path.is_file() else "none"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        parsed = parse_runner(text)
        version, schema, vendor = report_fields(parsed["report"])
        entry = {"rc": rc, "toolchain": tool.get(lang, ""), "ran_as": ran_as(lang, tool.get(lang, "")),
                 "library_version": version, "schema_hash": schema,
                 "vendor": vendor, "end": parsed["end"], "repeated": ["%s/%s" % k for k in parsed["repeated"]],
                 "digests": {"%s/%s" % k: v[1] for k, v in sorted(parsed["lines"].items()) if v[0] == "digest"},
                 # what the language saw of each answer: its dtype word and rows x cols, and held (an exact retype)
                 "forms": {"%s/%s" % k: {"dtype": f[0], "shape": f[1], "held": f[2]}
                           for k, f in sorted(parsed["forms"].items())},
                 "refused": {"%s/%s" % k: v[1] for k, v in sorted(parsed["lines"].items()) if v[0] == "refused"},
                 "invalid": {"%s/%s" % k: v[1] for k, v in sorted(parsed["lines"].items()) if v[0] == "invalid"},
                 # (lane w691, rule 5c) the declared omissions it printed: listed, never agreement
                 "not_applicable": {"%s/%s" % k: v[1] for k, v in sorted(parsed["lines"].items())
                                    if v[0] == "not_applicable"}}
        if not log.is_file():
            entry["status"], entry["why"] = "missing", "not run (no %s)" % log.name
        elif rc != "0" or parsed["end"] is None:
            entry["status"] = "missing"
            # (lane w843: install_checks.sh's own words: rc 3 is a program that exited 0 and, say, took another library)
            entry["why"] = parsed["error"] or red.get(row) or ("rc %s%s" % (rc, {"124": " (stopped at its deadline)", "137": " (killed)",
                                                                 "142": " (stopped at its deadline)"}.get(rc, ""))
                                               + (", no XLANG_END line" if parsed["end"] is None else ""))
        else:
            entry["status"], entry["why"] = "ran", ""
        langs[lang] = entry
    def word(name):
        return (run / name).read_text(encoding="utf-8").strip() if (run / name).is_file() else ""

    # (lane w843) which commit's programs ran, and which packages (install_checks.sh writes the three words)
    return {"column": column, "machine": read_pairs(run / "machine.txt", " "), "commit": word("commit"),
            "wheels_sha256": word("artifacts.sha256"), "archives_sha256": word("native.sha256"), "languages": langs}


def rule_commit(columns, commit):
    """Rule 1b (lane w843): every column ran the commit the verdict is of (an earlier run's results are never stamped
    with another commit), and the columns of one platform ran the same packages."""
    out, packages = [], {}
    for c in columns:
        if c.get("commit") != commit:
            out.append("column %s ran commit %s, not %s" % (c["column"], c.get("commit") or "(not stated)", commit))
        system = "macOS" if c["column"] == "apple" else "Linux"
        packages.setdefault(system, set()).add((c.get("wheels_sha256"), c.get("archives_sha256")))
    out += ["the %s columns ran different packages (their SHA256SUMS differ)" % system
            for system, seen in sorted(packages.items()) if len(seen) > 1]
    return out


def rule_columns(columns, claimed):
    """Rule 1: every claimed column there, once, and no other."""
    found = [c["column"] for c in columns]
    out = ["column %s is claimed and missing" % c for c in claimed if c not in found]
    out += ["column %s is there and not claimed" % c for c in found if c not in claimed]
    out += ["column %s is there twice" % c for c in sorted(set(found)) if found.count(c) > 1]
    out += ["column %s is no device column (%s)" % (c, ", ".join(COLUMNS)) for c in found if c not in COLUMNS]
    return out


def rule_languages(columns, cases):
    """Rule 2: every language there in every column, exited 0, ran every case (XLANG_END). (language, column, why) of
    each missing one."""
    missing = []
    for col in columns:
        for lang in LANGUAGES:
            e = col["languages"].get(lang)
            if e is None:
                missing.append((lang, col["column"], "not in the column"))
            elif e["status"] != "ran":
                missing.append((lang, col["column"], e["why"] or "did not run"))
            elif e["end"] != len(cases):
                missing.append((lang, col["column"], "ran %s cases, not %d" % (e["end"], len(cases))))
    return missing


def rule_library(columns):
    """Rule 3: every language of a column on that column's library (its vendor word), and one library release (version
    and schema hash) everywhere."""
    out, seen = [], set()
    for col in columns:
        want = COLUMNS.get(col["column"])
        for lang, e in sorted(col["languages"].items()):
            if e["status"] != "ran":
                continue
            if e["vendor"] != want:
                out.append("%s on %s ran on the %r library, not %r" % (lang, col["column"], e["vendor"], want))
            seen.add((e["library_version"], e["schema_hash"]))
    if len(seen) > 1:
        out.append("more than one library release: %s" % ", ".join("%s (schema %s)" % s for s in sorted(seen)))
    if any(not v or not s for v, s in seen):
        out.append("a language printed no library version or schema hash (runtime_report)")
    return out


def rule_cases(columns, cases, required=None):
    """Rule 4: every case there in every ran language and column, with one set of parts, none REFUSED, none invalid or
    printed twice, and among the parts the answer the case list names (`required`: {case: method or attribute}). A list
    of no case is a finding: nothing would have been compared."""
    out, parts_of = [] if cases else ["the case list holds no case: nothing was compared"], {}
    for col in columns:
        for lang, e in sorted(col["languages"].items()):
            if e["status"] != "ran":
                continue
            where = "%s on %s" % (lang, col["column"])
            for key, why in sorted(e["refused"].items()):
                out.append("%s: %s REFUSED: %s" % (where, key, why))
            for key, text in sorted(e["invalid"].items()):
                out.append("%s: %s printed %r, not 64 hex digits" % (where, key, text[:80]))
            for key in e["repeated"]:
                out.append("%s: %s printed twice" % (where, key))
            got = {}
            # (lane w691: a declared omission's NOT_APPLICABLE lines name the case's parts too, rule 5c judges them)
            printed = list(e["digests"]) + list(e["refused"]) + list(e["invalid"])
            for key in printed + list(e.get("not_applicable") or {}):
                case, part = key.split("/", 1)
                got.setdefault(case, set()).add(part)
            for case in cases:
                if case not in got:
                    out.append("%s: case %s printed nothing" % (where, case))
                    continue
                if case in parts_of and parts_of[case][0] != got[case]:
                    out.append("%s: case %s has parts %s, %s has %s" % (
                        where, case, sorted(got[case]), parts_of[case][1], sorted(parts_of[case][0])))
                parts_of.setdefault(case, (got[case], where))
                want = (required or {}).get(case)
                if want and not any(p == want or p.startswith(want + ".") for p in got[case]):
                    out.append("%s: case %s printed no answer of %s (parts %s)" % (where, case, want, sorted(got[case])))
            for case in sorted(set(got) - set(cases)):
                out.append("%s: case %s is not in the case list" % (where, case))
    return out


def rule_digests(columns):
    """Rule 5: every digest of a (case, part) the same in every language and column. ({key: digest}, [findings]): the
    agreed digest of each key, and one finding per key that differs, naming every (language, column) of each value."""
    values = {}
    for col in columns:
        for lang, e in sorted(col["languages"].items()):
            if e["status"] != "ran":
                continue
            for key, h in e["digests"].items():
                values.setdefault(key, {}).setdefault(h, []).append("%s/%s" % (lang, col["column"]))
    agreed, out = {}, []
    for key in sorted(values):
        if len(values[key]) == 1:
            agreed[key] = next(iter(values[key]))
        else:
            out.append("%s differs: %s" % (key, "; ".join("%s (%s)" % (h[:16], ", ".join(w))
                                                         for h, w in sorted(values[key].items()))))
    return agreed, out


def rule_forms(columns):
    """Rule 5b: every answer's digest (every part but `state`) names the dtype word and rows x cols the language handed
    to digest, and they are the same in every language and column. ({key: {"dtype", "shape"}}, [findings])."""
    seen, out = {}, []
    for col in columns:
        for lang, e in sorted(col["languages"].items()):
            if e["status"] != "ran":
                continue
            forms = e.get("forms") or {}
            for key in sorted(e["digests"]):
                if key.split("/", 1)[1] == "state":
                    continue
                f = forms.get(key)
                where = "%s/%s" % (lang, col["column"])
                if not f or f.get("dtype") not in DTYPES or not SHAPE.fullmatch(str(f.get("shape", ""))):
                    out.append("%s on %s: %s names no dtype word and rows x cols (%r)" % (lang, col["column"], key, f))
                    continue
                if 0 in [int(n) for n in f["shape"].split("x")]:
                    out.append("%s on %s: %s is empty (%s): its digest compares nothing" % (
                        lang, col["column"], key, f["shape"]))
                seen.setdefault(key, {}).setdefault((f["dtype"], f["shape"]), []).append(where)
    agreed = {}
    for key in sorted(seen):
        if len(seen[key]) == 1:
            dtype, shape = next(iter(seen[key]))
            agreed[key] = {"dtype": dtype, "shape": shape}
        else:
            out.append("%s's dtype or shape differs: %s" % (key, "; ".join(
                "%s %s (%s)" % (d, s, ", ".join(w)) for (d, s), w in sorted(seen[key].items()))))
    return agreed, out


def rule_not_applicable(columns, declared):
    """Rule 5c (lane w691): ([{language, column, case, part, why}], [findings]): every NOT_APPLICABLE line a ran
    language printed, listed; a finding for each one of a case the case list does not declare that language omits
    (`declared`: {(language, case): why}), and for a case no ran language answered with a digest (an omission is never
    agreement: someone must answer it)."""
    listed, out, answered, omitted = [], [], set(), set()
    for col in columns:
        for lang, e in sorted(col["languages"].items()):
            if e["status"] != "ran":
                continue
            answered.update(key.split("/", 1)[0] for key in e["digests"])
            for key, why in sorted((e.get("not_applicable") or {}).items()):
                case, part = key.split("/", 1)
                omitted.add(case)
                listed.append({"language": lang, "column": col["column"], "case": case, "part": part, "why": why})
                if (lang, case) not in declared:
                    out.append("%s on %s: %s NOT APPLICABLE (%s), and the case list declares no omission of %s by %s"
                               % (lang, col["column"], key, why, case, lang))
    out += ["case %s is omitted by every language that ran it: no digest answers it" % c
            for c in sorted(omitted - answered)]
    return listed, out


def rule_same_as(agreed, restates):
    """Rule 5d (lane w691): every agreed digest of a case that restates another (`restates`: {case: target}, the case
    list's dlpack lines) equals the target's agreed digest of the same part, and the target has that part."""
    out = []
    for case, target in sorted(restates.items()):
        for key in sorted(k for k in agreed if k.split("/", 1)[0] == case):
            want = agreed.get("%s/%s" % (target, key.split("/", 1)[1]))
            if want is None:
                out.append("%s restates %s, which agreed on no part %s" % (case, target, key.split("/", 1)[1]))
            elif want != agreed[key]:
                out.append("%s differs from %s's (%s, %s): the lent tensors' answer is not the host arrays'" % (
                    key, target, agreed[key][:16], want[:16]))
    return out


def comparison(columns, cases, groups=None):
    """(lane w843) THE COMPARISON ROWS, one per language x column x case group, every language of every column there: what
    of the group's answers was compared with the C interface's (the C program's answers on the CPU column, else on the
    first column) and how it came out. An answer is equal when its digest, dtype word and rows x cols are the C
    program's; `unmatched` counts an answer only one of the two printed. `status`: "reference" (the C program on the
    reference column, never compared with itself), "exercised", or "not exercised" with why."""
    groups = groups or {}
    by_name = {c["column"]: c for c in columns}
    ref_col = REFERENCE_COLUMN if REFERENCE_COLUMN in by_name else (columns[0]["column"] if columns else "")
    ref = by_name[ref_col]["languages"].get(REFERENCE_LANGUAGE) if ref_col else None
    ref = ref if ref and ref["status"] == "ran" else None

    def answer(entry, key):
        f = (entry.get("forms") or {}).get(key) or {}
        return entry["digests"][key], f.get("dtype"), f.get("shape")

    rows = []
    for col in columns:
        for lang in LANGUAGES:
            e = col["languages"].get(lang)
            for group in [g for g in GROUPS + ("case",) if any(groups.get(c, "case") == g for c in cases)]:
                mine = [c for c in cases if groups.get(c, "case") == group]
                row = {"language": lang, "column": col["column"], "group": group, "cases": len(mine), "compared": 0,
                       "equal": 0, "different": 0, "refused": 0, "not_applicable": 0, "unmatched": 0, "why": "",
                       "ran_as": (e or {}).get("ran_as") or lang}
                rows.append(row)
                if e is None or e["status"] != "ran":
                    row["status"] = "not exercised"
                    row["why"] = (e or {}).get("why") or "not in the column"
                    continue
                if lang == REFERENCE_LANGUAGE and col["column"] == ref_col:
                    row["status"], row["why"] = "reference", "the answers every other row is compared with"
                    continue
                row["status"] = "exercised"
                if ref is None:
                    row["why"] = "the C program did not run on the %s column: no reference" % ref_col
                    continue
                omitted = e.get("not_applicable") or {}
                keys = set(ref["digests"]) | set(e["digests"]) | set(e["refused"]) | set(omitted)
                for key in (k for k in keys if k.split("/", 1)[0] in mine):
                    if key in e["refused"]:
                        row["refused"] += 1
                    elif key in omitted:
                        row["not_applicable"] += 1
                    elif key in e["digests"] and key in ref["digests"]:
                        row["compared"] += 1
                        row["equal" if answer(e, key) == answer(ref, key) else "different"] += 1
                    else:
                        row["unmatched"] += 1
    return rows


def rule_compared(rows):
    """Rule 7 (lane w843): every exercised language compared something of every case group with the C interface's answers
    (a group it declares it omits is counted as not applicable), nothing different and nothing left unmatched. Judged
    only where the reference ran: without it the verdict is INCOMPLETE, never a pass."""
    out = []
    for r in rows:
        if r["status"] != "exercised" or r["why"]:
            continue
        where = "%s on %s, %s cases" % (r["language"], r["column"], r["group"])
        if not r["compared"] and not r["not_applicable"]:
            out.append("%s: nothing was compared with the C program's answers" % where)
        if r["different"] or r["unmatched"]:
            out.append("%s: %d answers differ from the C program's and %d have no counterpart" % (
                where, r["different"], r["unmatched"]))
    return out


def tamper(columns):
    """--tamper: the last hex digit of the first digest of the first column's first ran language moved by one."""
    for col in columns:
        for lang in LANGUAGES:
            e = col["languages"].get(lang)
            if e and e["status"] == "ran" and e["digests"]:
                key = sorted(e["digests"])[0]
                h = e["digests"][key]
                e["digests"][key] = h[:-1] + "%x" % ((int(h[-1], 16) + 1) % 16)
                return "%s/%s %s" % (lang, col["column"], key)
    return None


def verdict(columns, claimed, cases, commit, cases_sha256, form="cross-language", tampered=None, date="",
            declared=None, restates=None, groups=None, required=None):
    """THE VERDICT (module note): the record as a dict, its "status" PASS, FAIL or INCOMPLETE. `declared` and
    `restates` (lane w691: the case list's not_applicable and dlpack lines, rules 5c and 5d; None: none); `groups` and
    `required` (lane w843: each case's kind and the answer it names, rules 7 and 4)."""
    findings = rule_columns(columns, claimed)
    if not claimed:
        findings.append("no column is claimed: nothing was compared")
    findings += rule_commit(columns, commit)
    missing = rule_languages(columns, cases)
    findings += rule_library(columns)
    findings += rule_cases(columns, cases, required)
    agreed, differs = rule_digests(columns)
    findings += differs
    answers, other_forms = rule_forms(columns)
    findings += other_forms
    not_applicable, undeclared = rule_not_applicable(columns, declared or {})
    findings += undeclared
    findings += rule_same_as(agreed, restates or {})
    rows = comparison(columns, cases, groups)
    findings += rule_compared(rows)
    if findings:
        status = FAIL
    elif missing:
        status = INCOMPLETE
    else:
        status = PASS
    # what ran each language's row, as the record states it (the MATLAB row under GNU Octave is named Octave)
    ran = {}
    for col in columns:
        for lang, e in sorted(col["languages"].items()):
            if e["status"] == "ran":
                ran.setdefault(lang, set()).add(e.get("ran_as") or lang)
    return {"format": FORMAT, "form": form, "status": status, "commit": commit, "date": date,
            "cases_sha256": cases_sha256, "cases": list(cases), "columns_claimed": list(claimed),
            "columns_not_claimed": [c for c in COLUMNS if c not in claimed],
            "tampered": tampered, "findings": findings, "comparison": rows,
            "missing": [{"language": l, "column": c, "why": w} for l, c, w in missing],
            "ran_as": {lang: sorted(v) for lang, v in sorted(ran.items())},
            "digests": agreed, "answers": answers, "not_applicable": not_applicable, "columns": columns}


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def judge(columns, claimed, commit, form="cross-language", tampered=None, date="", cases_path=CASES):
    """(lane w843) `verdict` with everything the case list at `cases_path` says."""
    return verdict(columns, claimed, case_names(cases_path), commit, sha256_file(cases_path), form, tampered, date,
                   declared_omissions(cases_path), same_as(cases_path), case_groups(cases_path),
                   required_answers(cases_path))


def totals(rows):
    """(lane w843) [one line per language x column] of the comparison rows, its case groups added up."""
    seen = {}
    for r in rows:
        seen.setdefault((r["column"], r["language"]), []).append(r)
    out = []
    for (column, lang), rs in seen.items():
        n = {k: sum(r[k] for r in rs) for k in ("compared", "equal", "different", "refused", "not_applicable", "unmatched")}
        out.append("%s on %s (%s): %s: compared %d equal %d different %d refused %d not applicable %d unmatched %d%s" % (
            lang, column, rs[0]["ran_as"], rs[0]["status"], n["compared"], n["equal"], n["different"], n["refused"],
            n["not_applicable"], n["unmatched"], (": " + rs[0]["why"]) if rs[0]["status"] == "not exercised" else ""))
    return out


def record(verdict_path, commit, target=RECORD, cases_path=CASES):
    """`record`: the verdict copied to the repository's record when it PASSES, is of the cross-language form and of
    `commit`, and its own columns, judged again here, give exactly what it states (a partial or edited document is
    refused); '' when written, else why not."""
    try:
        data = json.loads(Path(verdict_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return "%s is not a verdict: %s" % (verdict_path, e)
    if data.get("format") != FORMAT:
        return "%s is not the cross-language test's verdict" % verdict_path
    if data.get("form") != "cross-language":
        return "%s is a %s, never recorded (only the real run's verdict is)" % (verdict_path, data.get("form"))
    if data.get("commit") != commit:
        return "%s is of commit %s, not %s" % (verdict_path, data.get("commit"), commit)
    if data.get("tampered"):
        return "%s is a tampered verdict" % verdict_path
    if data.get("status") != PASS:
        return "%s says %s: its findings name why; the repository holds passing evidence only" % (
            verdict_path, data.get("status"))
    if data.get("cases_sha256") != sha256_file(cases_path):
        return "%s is of another case list than this checkout's tools/ops/cross_language_cases.txt" % verdict_path
    # (audit w620a) the record states the run whole: its date, and the CPU, NVIDIA and AMD columns at least
    if not str(data.get("date") or "").strip():
        return "%s has no date (verdict --date)" % verdict_path
    lacking = [c for c in RECORD_COLUMNS if c not in (data.get("columns_claimed") or [])]
    if lacking:
        return "%s claims no %s column: the record holds the CPU and GPU vendors' columns" % (
            verdict_path, ", ".join(lacking))
    # (lane w843) a partial run is never recorded, whatever its status word says: the columns are judged again
    try:
        again = judge(data["columns"], data["columns_claimed"], commit, date=data["date"], cases_path=cases_path)
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        return "%s holds no whole columns to judge again (%s: %s)" % (verdict_path, type(e).__name__, e)
    if again["status"] != PASS:
        return "%s says PASS, but its own columns say %s: %s" % (verdict_path, again["status"], "; ".join(
            again["findings"][:3] + ["%(language)s on %(column)s: %(why)s" % m for m in again["missing"][:3]]))
    moved = sorted(k for k in again if json.loads(json.dumps(again[k])) != data.get(k))
    if moved:
        return "%s does not state what its own columns say (%s)" % (verdict_path, ", ".join(moved))
    write_json(target, data)
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True)
    c.add_argument("--column", required=True, choices=sorted(COLUMNS))
    c.add_argument("--out", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--column", action="append", required=True, dest="column_files")
    v.add_argument("--columns", required=True)
    v.add_argument("--commit", required=True)
    v.add_argument("--form", default="cross-language", choices=("cross-language", "rehearsal"))
    v.add_argument("--tamper", action="store_true")
    v.add_argument("--date", default="")
    v.add_argument("--out", required=True)
    r = sub.add_parser("record")
    r.add_argument("--verdict", required=True)
    r.add_argument("--commit", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        write_json(args.out, collect(args.run, args.column))
        return 0
    if args.cmd == "verdict":
        columns = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.column_files]
        tampered = tamper(columns) if args.tamper else None
        data = judge(columns, [c for c in args.columns.split(",") if c], args.commit, args.form, tampered, args.date)
        write_json(args.out, data)
        print("cross-language verdict: %s (%d findings, %d missing)%s" % (
            data["status"], len(data["findings"]), len(data["missing"]), " [tampered %s]" % tampered if tampered else ""))
        for f in data["findings"][:20]:
            print("  " + f)
        for m in data["missing"][:20]:
            print("  missing %(language)s on %(column)s: %(why)s" % m)
        for line in totals(data["comparison"]):
            print("  row " + line)
        return {PASS: 0, FAIL: 1, INCOMPLETE: 3}[data["status"]]
    why = record(args.verdict, args.commit)
    if why:
        print("cross_language_verdict record: " + why, file=sys.stderr)
        return 2
    print("cross_language_verdict: %s written (commit it)" % os.path.relpath(RECORD, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
