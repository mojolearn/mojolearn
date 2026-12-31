#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CATALOG'S LANGUAGES AND ITS PORTABILITY RECORDS, beside tools/ops/gen_catalog.py's files.

    python3 tools/ops/gen_catalog_languages.py --out DIR       writes into the catalog DIR (gen_catalog.py --out DIR first)
    python3 tools/ops/gen_catalog_languages.py --check DIR     rc 1 when a file of DIR differs from what would be written
    python3 tools/ops/gen_catalog_languages.py --pages         writes skills/mojolearn/languages/<language>.md
    python3 tools/ops/gen_catalog_languages.py --check-pages   rc 1 when a page differs

What it writes into DIR:

    languages.tsv                      a line per language (LANGUAGES), after a header line
    languages/<language>/<domain>.jsonl  a line per operation the language has: its view (adapter_templates/views.py)
    languages/<language>/index.tsv     path, offset, length of each view, in the order of DIR/index.tsv (bytes, without the
                                       line's end; no header). The file is the operation's domain in DIR/index.tsv
    portability.tsv                    what can be moved between languages, devices and vendors, after a header line

An operation a language does not bind has no view there. TO ADD A LANGUAGE: a row of LANGUAGES, and in its template the words
`VIEW` and the functions `view_entries(plans)` and `describe_view(entry)` (views.py says what they answer).

PORTABILITY IS READ, never typed: a "yes" is a passing record of docs/verification/ or a verify test that saves and loads, named
in the line; a "no" is a check in the reader of a format, with its own words and the version constant it compares; a test that
has no passing record is "unknown". A transition with no line is unknown (src/catalog/portability.mojo answers it so). A source
that no longer has the check, the constant or the test this file reads stops the run naming it.

PARALLEL: a unit is a part of one language's operations; the units run on every core the process may use (fork_map). Each
process builds the plans itself, once per language, because a template may write into them."""
import argparse
import importlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_sources  # noqa: E402
import conformance_cases  # noqa: E402
import fork_map  # noqa: E402
import gen_import_formats  # noqa: E402  (the reader of the names kept out of the public docs)
from adapter_templates import plan, views  # noqa: E402

MANIFEST = REPO / "src" / "capi" / "mojolearn_api.json"
PAGES = "skills/mojolearn/languages"
_BREW = "brew install mojolearn/tap/mojolearn"
_GIT = "https://github.com/mojolearn/mojolearn"

#: THE LANGUAGES: (name, title, the module that writes its binding, the package's name, the install command with <version>
#: for the library's, a source file's extension)
LANGUAGES = (
    ("python", "Python", "adapter_templates.python_template", "mojolearn", "pip install mojolearn", ".py"),
    ("c", "C", "gen_core_header", "mojolearn", _BREW, ".c"),
    ("cpp", "C++", "adapter_templates.cpp_template", "mojolearn::cpp", _BREW, ".cpp"),
    ("rust", "Rust", "adapter_templates.rust_template", "mojolearn", _BREW + " && cargo add mojolearn", ".rs"),
    ("go", "Go", "adapter_templates.go_template", "github.com/mojolearn/mojolearn/go/mojolearn",
     _BREW + " && go get github.com/mojolearn/mojolearn/go/mojolearn", ".go"),
    ("julia", "Julia", "adapter_templates.julia_template", "Mojolearn",
     'using Pkg; Pkg.add(url = "%s", subdir = "julia/Mojolearn.jl")' % _GIT, ".jl"),
    ("r", "R", "adapter_templates.r_template", "mojolearn",
     'install.packages("mojolearn"); mojolearn::install_mojolearn()', ".R"),
    ("matlab", "MATLAB", "adapter_templates.matlab_template", "mojolearn",
     "matlab.addons.install('mojolearn-<version>.mltbx')", ".m"),
    ("lean", "Lean 4", "adapter_templates.lean_template", "mojolearn",
     _BREW + '; in lakefile.lean: require mojolearn from git "%s" @ "v<version>" / "lean"' % _GIT, ".lean"),
    ("mojo", "Mojo", "adapter_templates.mojo_template", "mojolearn", _BREW, ".mojo"),
)
#: the operations a language's page shows: an estimator and a function
SHOWN = ("cluster.KMeans", "metrics.r2_score")


class CatalogError(Exception):
    """A source is missing or says something this file cannot read."""


def tsv(*columns):
    return "\t".join(re.sub(r"\s+", " ", str(c)).strip() for c in columns) + "\n"


def one_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


# ---- the views


def writer(row):
    """The module that writes a language's binding, refused in words when it has no views."""
    name, module = row[0], row[2]
    made = importlib.import_module(module)
    lacking = [n for n in ("VIEW", "view_entries", "describe_view") if not hasattr(made, n)]
    if lacking:
        raise CatalogError("the language %s has no view renderer: %s.py defines no %s (tools/ops/adapter_templates/views.py says "
                           "what they answer)" % (name, module.replace(".", "/"), ", ".join(lacking)))
    return made


def install(row, version):
    return row[4].replace("<version>", version)


def whole_view(row, made, version):
    """The writer's view with this file's two fields, in the order of views.VIEW_FIELDS; refused when a field is wrong."""
    made = dict(made, language=row[0], install=install(row, version))
    wrong = views.problems(made)
    if wrong:
        raise CatalogError("the %s view of %s: %s" % (row[0], made.get("path"), "; ".join(wrong)))
    return {k: made[k] for k in views.VIEW_FIELDS}


def documents():
    """(the manifest, the two conformance documents), refused when they are of different schemas."""
    try:
        manifest = json.loads(MANIFEST.read_text())
        member, function = conformance_cases.documents(conformance_cases.read_cases_file())
    except (OSError, ValueError) as why:
        raise CatalogError("%s (run python3 tools/ops/gen_member_schema.py and tools/ops/gen_function_schema.py first)" % why)
    if not manifest["schema_hash"] == member.get("schema_hash") == function.get("schema_hash"):
        raise CatalogError("src/capi/mojolearn_api.json and src/capi/tests/conformance.cases are of different schemas: run python3 "
                           "tools/ops/gen_member_schema.py and tools/ops/gen_function_schema.py")
    return manifest, member, function


def language_views(sources, languages=LANGUAGES, workers=None):
    """{a language's name: {path: its view}} of every operation each language has, over all cores."""
    for row in languages:
        writer(row)  # (a language with no renderer is refused before anything is forked)
    held = {}

    def part(unit):
        row, k, parts = unit
        name, made = row[0], writer(row)
        if name not in held:
            held.clear()  # (one language's texts at a time: units of one language are neighbours)
            held[name] = made.view_entries(plan.build_plans(*sources))
        out = []
        for entry in held[name][k::parts]:
            try:
                view = made.describe_view(entry)
            except (views.NoDeclaration, KeyError, IndexError, TypeError, ValueError, AttributeError) as why:
                raise CatalogError("the %s view of %s: %s: %s" % (name, entry["path"], type(why).__name__, why))
            if view is not None:
                out.append(whole_view(row, view, sources[0]["package_version"]))
        return name, out

    workers = check_sources.planner_workers() if workers is None else workers
    parts = max(1, -(-workers // len(languages)))
    units = [(row, k, parts) for row in languages for k in range(parts)]
    out = {row[0]: {} for row in languages}
    for name, made in fork_map.fork_map(part, units, min(workers, len(units))):
        for view in made:
            if view["path"] in out[name]:
                raise CatalogError("%s has two views of %s" % (name, view["path"]))
            out[name][view["path"]] = view
    return out


def read_index(root):
    """[(path, domain)] of the catalog in `root`, in its order."""
    index = root / "index.tsv"
    if not index.is_file():
        raise CatalogError("%s has no index.tsv: run python3 tools/ops/gen_catalog.py --out %s first" % (root, root))
    rows = [line.split("\t") for line in index.read_text(encoding="utf-8").splitlines()]
    return [(r[0], r[2]) for r in rows]


def view_files(made, index, languages=LANGUAGES):
    """({file: bytes} of languages/, [what is worth saying]). A view of a path the index does not have (a name kept out of the
    public docs) is not written."""
    files, notes = {}, []
    listed = {path for path, _domain in index}
    for row in languages:
        name, shards, lines = row[0], {}, []
        for path, domain in index:
            view = made[name].get(path)
            if view is None:
                continue
            shard = shards.setdefault(domain, bytearray())
            line = one_json(view).encode()
            lines.append(tsv(path, len(shard), len(line)))
            shard += line + b"\n"
        files["languages/%s/index.tsv" % name] = "".join(lines).encode()
        files.update(("languages/%s/%s.jsonl" % (name, domain), bytes(data)) for domain, data in shards.items())
        notes.append("%s: %d of %d operations, %d bytes" % (name, len(lines), len(index), sum(map(len, shards.values()))))
        apart = sorted(set(made[name]) - listed)
        if apart:
            notes.append("%s: %d views of names the catalog does not list (the first: %s)" % (name, len(apart), apart[0]))
    return files, notes


def languages_file(version, languages=LANGUAGES):
    return (tsv("name", "title", "package", "install", "extension", "version")
            + "".join(tsv(r[0], r[1], r[3], install(r, version), r[5], version) for r in languages)).encode()


# ---- portability

COLUMNS = ("what", "from_language", "to_language", "from_device", "to_device", "from_vendor", "to_vendor", "version_rule",
           "supported", "evidence")
ANY = "any"
SAME = "the same version of Mojolearn"
#: the vendors' words in a record: the word this file writes, or a library's own (runtime_report's "vendor")
VENDORS = {"cpu": "cpu", "nvidia": "nvidia", "amd": "amd", "apple": "apple", "cuda": "nvidia", "hip": "amd", "metal": "apple"}
_META = "src/core/member_meta_archive.mojo"
_CHECKPOINT = "src/training/checkpoint.mojo"
_SEQUENTIAL = "src/autograd/model_checkpoint.mojo"
_TRAINING = "src/autograd/program_training_checkpoint.mojo"
_BYTE = "src/training/byte_lm_checkpoint_codec.mojo"
_WORDS = "src/core/saved_class_words.mojo"
#: WHAT A READER REFUSES: (what is moved, the reader's file, the check as it is written there, the constants its rule names as
#: (file, name), the rule with a %s for each, and where the refusal's words are when not after the check: (file, the text
#: they follow)). The constants' values and the words are read
REFUSALS = (
    (("model file",), _META, "if version != META_ARCHIVE_VERSION:", ((_META, "META_ARCHIVE_VERSION"),),
     "a mojolearn-meta-1 file of another format version than %s", None),
    (("model file",), _META, "var changed = saved_class_changed(name, word)", (),
     "a file whose class has other parameters or attributes in this version", (_WORDS, "if now == saved:")),
    (("model file",), "src/core/archive_words.mojo", "def archive_pending(tag: String) -> String:", (),
     "a file of a format a later version replaced", None),
    (("saved state",), _META, "if version != STATE_BLOB_VERSION:", ((_META, "STATE_BLOB_VERSION"),),
     "a state of another format version than %s", None),
    (("saved state",), _META, "if saved_abi != abi:", (("src/capi/capi_abi.mojo", "CAPI_ABI_VERSION"),),
     "a state saved with another C interface version than %s", None),
    (("saved state",), _META, "var changed = saved_class_changed(name, saved_word)", (),
     "a state whose class has other parameters or attributes in this version", (_WORDS, "if now == saved:")),
    (("saved program", "Sequential checkpoint", "session checkpoint", "training checkpoint"), _CHECKPOINT,
     "if version != Int(CKPT_FORMAT_VERSION):", ((_CHECKPOINT, "CKPT_FORMAT_VERSION"),),
     "a checkpoint file of another format version than %s", None),
    (("Sequential checkpoint",), _SEQUENTIAL, "if Int(xi[0]) != SEQ_RECORD_VERSION:", ((_SEQUENTIAL, "SEQ_RECORD_VERSION"),),
     "a Sequential record of another version than %s", None),
    (("session checkpoint",), _SEQUENTIAL, "Int(xi[0]) != SESSION_RECORD_VERSION:", ((_SEQUENTIAL, "SESSION_RECORD_VERSION"),),
     "a session record of another version than %s", None),
    (("training checkpoint",), _TRAINING,
     "if version != _PT_VERSION and version != _PT_VERSION_NO_ARRAY and version != _PT_VERSION_SCALER:",
     ((_TRAINING, "_PT_VERSION_NO_ARRAY"), (_TRAINING, "_PT_VERSION"), (_TRAINING, "_PT_VERSION_SCALER")),
     "a training record of another version than %s, %s and %s", None),
    (("byte language model checkpoint",), _BYTE, "json_string(doc, schema) != BYTE_JSON_SCHEMA):", (),
     "a checkpoint of another schema", None),
    (("byte language model checkpoint",), _BYTE, "if state_mode != mode:", (),
     "a checkpoint of the other numeric mode (identical or fast)", None),
)
#: WHAT A VERIFY TEST SAVES AND LOADS: (what, the word in the test's list of src/core/verify_coverage.tsv)
ROUND_TRIPS = (("model file", "roundtrip"), ("saved program", "call:load_program"), ("training checkpoint", "call:load_training"),
               ("session checkpoint", "call:save_state"),  # (Session.save_state alone is named so; its tests load the file)
               ("Sequential checkpoint", "make:Sequential.load"),
               ("byte language model checkpoint", "make:LanguageModelTrainer.load"))
#: THE TESTS RUN ONCE BETWEEN MACHINES OR LANGUAGES, whose record is committed only when it passes: (what, the record under
#: docs/verification/, its procedure there)
RECORDS = (("model file", "model-portability.json", "MODEL_PORTABILITY_ONCE.md"),
           ("answer of a call", "cross-language-identity.json", "CROSS_LANGUAGE_ONCE.md"),
           ("training run", "cross-vendor-training.json", "CROSS_VENDOR_ONCE.md"))


def _source(root, name):
    path = root / name
    if not path.is_file():
        raise CatalogError("portability: %s is not there" % name)
    return path.read_text(encoding="utf-8")


def _constant(root, where, name):
    hit = re.search(r"^comptime %s(?:: \w+)? = (\d+)\b" % re.escape(name), _source(root, where), re.M)
    if not hit:
        raise CatalogError("portability: %s has no version constant %s" % (where, name))
    return hit.group(1)


def refusal_words(text, at, where):
    """The words of the first message raised or answered after `at` in a Mojo source: its string literals, "..." where a value
    stands between them, to a length a line of the table can hold."""
    hit = re.compile(r'\braise Error\(|\breturn \((?=")').search(text, at)
    end = views.closing(text, hit.end()) if hit else -1
    if end < 0 or hit.start() - at > 1500:
        raise CatalogError("portability: no refusal follows the check in %s" % where)
    out, last = "", None
    body = re.sub(r"^\s*#.*$", "", text[hit.end():end], flags=re.M)
    for piece in re.finditer(r'"((?:[^"\\]|\\.)*)"', body):
        between = "" if last is None else body[last:piece.start()]
        out += ("..." if last is not None and between.strip(" \n\t+") else "") + piece.group(1)
        last = piece.end()
    out = " ".join(out.replace('\\"', '"').replace("\\n", " ").replace("**", "").split()).lstrip(": ")
    return out if len(out) <= 200 else out[:200].rsplit(" ", 1)[0] + " ..."


def refused(root):
    out = []
    for whats, where, check, constants, rule, words in REFUSALS:
        text = _source(root, where)
        at = text.find(check)
        if at < 0:
            raise CatalogError("portability: %s has no check `%s`" % (where, check))
        said, after, place = text, at + (0 if words else len(check)), where
        if words:
            place, said = words[0], _source(root, words[0])
            after = said.find(words[1])
            if after < 0:
                raise CatalogError("portability: %s has no `%s`" % words)
        rule = rule % tuple(_constant(root, *c) for c in constants) if constants else rule
        evidence = '%s refuses it: "%s"' % (where, refusal_words(said, after, place))
        out += [(what,) + (ANY,) * 6 + (rule, "no", evidence) for what in whats]
    return out


def _device(vendor):
    return "cpu" if vendor == "cpu" else "gpu"


def _pair(what, languages, source, target, rule, supported, evidence):
    return (what,) + languages + (_device(source), _device(target), source, target, rule, supported, evidence)


def round_trips(root):
    """The verify's tests that save and load in one process: one line per vendor's column, each of which runs every test."""
    tests = {}
    for line in _source(root, "src/core/verify_coverage.tsv").splitlines():
        if not line.startswith("#"):
            for name, arms in re.findall(r"([^\s;\[\]]+)\[([^\]]*)\]", line):
                tests[name] = arms.split(",")
    out = []
    wanted = [(what, [n for n in sorted(tests) if word in tests[n]], word) for what, word in ROUND_TRIPS]
    held = re.search(r'def _blob_roundtrip\(name: String\) -> Bool:.*?return name == "(\w+)"', _source(root, "src/core/verify_run.mojo"),
                     re.S)
    wanted.append(("saved state", [held.group(1)] if held and "roundtrip" in tests.get(held.group(1), ()) else [], "_blob_roundtrip"))
    for what, names, word in wanted:
        if not names:
            raise CatalogError("portability: no verify test of a %s (%s)" % (what, word))
        more = " and %d more" % (len(names) - 1) if len(names) > 1 else ""
        for vendor in ("cpu", "nvidia", "amd", "apple"):
            out.append(_pair(what, ("c", "c"), vendor, vendor, SAME, "yes", "mojolearn verify saves it and loads it on the same "
                             "device: the test %s%s" % (names[0], more)))
    return out


def _named(node, key):
    """Every text under `key` anywhere in a record."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from _named(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from _named(v, key)


def recorded(root, languages=LANGUAGES):
    """The tests of RECORDS: "yes" for what a passing record says, "unknown" while it has none."""
    out = []
    for what, record, procedure in RECORDS:
        path = root / "docs" / "verification" / record
        _source(root, "docs/verification/" + procedure)
        same = ("python", "python") if record.startswith("model") else (ANY, ANY)
        if not path.is_file():
            out.append((what,) + same + (ANY,) * 4 + (SAME, "unknown", "its test has no passing record: docs/verification/"
                                                      + procedure))
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "PASS":
            raise CatalogError("portability: docs/verification/%s says %s: only a passing record is committed" % (
                record, data.get("status")))
        said = "docs/verification/%s of %s" % (record, data.get("date"))
        try:
            if record.startswith("model"):
                pairs = [(VENDORS[data["source"]], VENDORS[data["target"]])]
                said += ": " + ", ".join(m["model"] for m in data["models"])
            elif record.startswith("cross-language"):
                named = [VENDORS[c] for c in data["columns_claimed"]]
                pairs = [(a, b) for a in named for b in named]
                lacking = sorted({r[0] for r in languages} - set(data["ran_as"]))
                if lacking:
                    raise CatalogError("portability: %s has no run of %s" % (said, ", ".join(lacking)))
            else:
                named = sorted({VENDORS[v] for v in _named(data["cases"], "vendor")})
                pairs = [(a, b) for a in named for b in named if a != b]
        except KeyError as why:
            raise CatalogError("portability: %s has no %s this file knows" % (said, why))
        if not pairs:
            raise CatalogError("portability: %s names no two vendors" % said)
        out += [_pair(what, same, a, b, SAME, "yes", said) for a, b in pairs]
    return out


def portability_file(root=REPO):
    rows = round_trips(root) + recorded(root) + refused(root)
    return (tsv(*COLUMNS) + "".join(tsv(*r) for r in sorted(rows, key=lambda r: r[0]))).encode()


# ---- the pages


def fenced(language, text):
    return "```%s\n%s\n```" % (language, text)


def sentence(text):
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


def not_offered(row, made, excluded):
    """The operations another language has and this one does not, in words: by name when few, else counted by domain."""
    every = {p for one in made.values() for p in one}
    gone = sorted(p for p in every - set(made[row[0]]) if p not in excluded and p.rsplit(".", 1)[-1] not in excluded)
    if not gone:
        return ["Every operation another language has is here."]
    if len(gone) <= 60:
        return ["Not here, and in another language:", "", "%s." % ", ".join("`%s`" % p for p in gone)]
    counts = {}
    for p in gone:
        counts[views.domain(p)] = counts.get(views.domain(p), 0) + 1
    return ["%d operations another language has are not here: %s." % (
        len(gone), ", ".join("%d of `%s`" % (n, d) for d, n in sorted(counts.items())))]


def limits(view):
    """The limitations of an example's operation, a line each."""
    if not view["limitations"]:
        return []
    return ["", "Not offered here for `%s`:" % view["path"], ""] + ["- " + t for t in view["limitations"]]


def page(row, made, excluded):
    """skills/mojolearn/languages/<language>.md."""
    name, title = row[0], row[1]
    words, held = writer(row).VIEW, made[name]
    lost = [p for p in SHOWN if p not in held]
    if lost:
        raise CatalogError("the page of %s: the language has no %s" % (name, " and no ".join(lost)))
    model, function = held[SHOWN[0]], held[SHOWN[1]]
    fit = next(m for m in views.FIT_METHODS if m in model["calls"])
    answer = next(m for m in views.ANSWER_METHODS if m in model["calls"])
    out = ["<!-- GENERATED by tools/ops/gen_catalog_languages.py --pages; do not edit. -->", "", "# Mojolearn in %s" % title, "",
           "The package is `%s`; a source file ends in `%s`. For any other operation, ask the catalog for its view in this language:"
           % (row[3], row[5]), "", fenced("sh", "mojolearn describe %s --language %s" % (SHOWN[0], name)), "",
           "## Install", "", fenced("sh" if row[4].startswith(("pip", "brew")) and ";" not in row[4] else "text", row[4]), "",
           "## Conventions", "",
           "- Arrays: %s" % sentence(words["inputs"]),
           "- Errors: %s" % sentence(words["errors"]),
           "- Lifetime of a model: %s" % sentence(words["lifetime"]),
           "- Lifetime of a function's arrays: %s" % sentence(words["function_lifetime"]), "",
           "## An estimator", "",
           "`%s`, for a table `X` you have with a row per sample:" % model["path"], "", fenced(name, model["example"]), "",
           "Its declarations:", "", fenced(name, "\n".join(dict.fromkeys(
               model["signatures"][k] for k in ("construct", fit, answer) if model["signatures"].get(k)))), "",
           "`%s` answers: %s" % (answer, sentence(model["returns"].get(answer) or "see its declaration"))]
    out += limits(model)
    out += ["", "## A function", "", "`%s`, for the true and the predicted values you have:" % function["path"], "",
            fenced(name, function["example"]), "", "Its declaration:", "", fenced(name, function["signatures"]["call"]), "",
            "It answers: %s" % sentence(function["returns"].get("call") or "see its declaration")]
    out += limits(function)
    out += ["", "## Limitations", ""] + not_offered(row, made, excluded)
    partly = sum(1 for p, v in held.items() if v["limitations"] and p not in excluded)
    if partly:
        out += ["", "%d operations are here in part: the `limitations` of each one's view say what is left out and why." % partly]
    return "\n".join(out) + "\n"


def page_files(made, excluded, languages=LANGUAGES):
    return {"%s.md" % row[0]: page(row, made, excluded).encode() for row in languages}


# ---- the files


def on_disk(root):
    """The files under the catalog `root` that are this generator's."""
    found = [root / name for name in ("languages.tsv", "portability.tsv") if (root / name).is_file()]
    if (root / "languages").is_dir():
        found += [p for p in (root / "languages").rglob("*") if p.is_file()]
    return {p.relative_to(root).as_posix(): p for p in found}


def pages_on_disk(root):
    return {p.name: p for p in root.glob("*.md")} if root.is_dir() else {}


def write(files, root, held):
    """Writes `files` into `root`; a file of `held` (this generator's on disk) that is no longer written is removed."""
    for name, path in held.items():
        if name not in files:
            path.unlink()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def differences(files, held):
    """What of the files on disk `held` is not `files`, a line each."""
    out = ["%s is missing" % n for n in sorted(set(files) - set(held))]
    out += ["%s is no longer written" % n for n in sorted(set(held) - set(files))]
    return out + ["%s differs" % n for n in sorted(set(files) & set(held)) if held[n].read_bytes() != files[n]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path, metavar="DIR", help="write the languages and the portability records into the catalog DIR")
    what.add_argument("--check", type=Path, metavar="DIR", help="compare DIR's with what would be written")
    what.add_argument("--pages", action="store_true", help="write %s/<language>.md" % PAGES)
    what.add_argument("--check-pages", action="store_true", help="compare the pages with what would be written")
    args = ap.parse_args(argv)
    paged = args.pages or args.check_pages
    root = REPO / PAGES if paged else args.out or args.check
    again = "python3 tools/ops/gen_catalog_languages.py " + ("--pages" if paged else "--out %s" % root)
    notes = []
    try:
        index = None if paged else read_index(root)
        sources = documents()
        made = language_views(sources)
        if paged:
            files, held = page_files(made, gen_import_formats.excluded_names(REPO)), pages_on_disk(root)
        else:
            version = sources[0]["package_version"]
            files, notes = view_files(made, index)
            files.update({"languages.tsv": languages_file(version), "portability.tsv": portability_file()})
            held = on_disk(root)
    except CatalogError as why:
        print("gen_catalog_languages: %s" % why)
        return 1
    for note in notes:
        print("gen_catalog_languages: %s" % note)
    if args.check or args.check_pages:
        wrong = differences(files, held)
        for line in wrong:
            print("CATALOG %s" % line)
        print("gen_catalog_languages: %d files of %s differ (%s)" % (len(wrong), root, again) if wrong
              else "gen_catalog_languages: %s is current" % root)
        return 1 if wrong else 0
    write(files, root, held)
    print("gen_catalog_languages: %s: %d files, %d bytes" % (root, len(files), sum(map(len, files.values()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
