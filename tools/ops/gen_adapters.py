#!/usr/bin/env python3
"""ADAPTERS FROM DATA (lane ADAPTER-GEN, 2026-12-05).

A language adapter is (a) a small hand-written RUNTIME for the language (load the core library and check its ABI
version and schema hash, values and arrays in and out, the core's error text as the language's error, the
language's finalizer calling the core's free; R's C part, src/mojolearn_glue.c and src/init.c, is generated too, from
adapter_templates/r_glue.c.in: lane w140) and (b) WRAPPERS generated here from the manifest
capi/mojolearn_api.json (tools/ops/gen_member_schema.py writes it from core/schema/*.json) by ONE template module
per language under tools/ops/adapter_templates/. No adapter hand-writes a default, a choice list, a validation, a
word packing or an attribute's storage location; adding a language is one more template module and its runtime;
adding an estimator is one schema file and a rerun of both generators.

    python3 tools/ops/gen_adapters.py                  write every language's files
    python3 tools/ops/gen_adapters.py --lang r         one language (cpp | go | julia | lean | matlab | mojo | python |
                                                       r | rust)
    python3 tools/ops/gen_adapters.py --lang descriptions  package headlines and language introductions
    python3 tools/ops/gen_adapters.py --lang citation  the citation copies, from capi/citation.json
    python3 tools/ops/gen_adapters.py --lang cli       the native command line's table
                                                       (src/cli/commands_generated.mojo)
    python3 tools/ops/gen_adapters.py --check          rc 1 when a file differs from what the manifest gives
                                                       (tools/ops/merge_checks.sh `schema`)

A template module defines `LANG` and `render(manifest, conformance) -> {repo-relative path: text}`; the
conformance cases (the member conformance document: capi/tests/conformance.cases' F, E, S and V records, read
with tools/ops/conformance_cases.py `read_cases` and `documents`; lane cases-one, 2026-12-10: was capi/tests/
conformance.json) let a template write the language's replay data. THE FUNCTION CONFORMANCE (lane P3-W1B): the
function conformance document (the same file's X records, one entry per function with its cases INLINE, arrays as
data; was capi/tests/function_conformance.json) is passed to every template whose render takes the keyword
`function_conformance` (`render(manifest, conformance, function_conformance=None)`); a template written before it
keeps its two-argument render and is called as before, so no template reads the file itself.

Reads the manifest and the case file and writes text files: serial by nature (seconds; the MATLAB template writes
one file per estimator class, estimator schema, function and constant, as MATLAB needs one file per name).

THE NAME CHECK (lane adapter-names, 2026-12-09): after writing (and with --check) every identifier each language
emits is checked legal and collision-free from the manifest (tools/ops/check_adapter_names.py, the words in
adapter_templates/names.py; the languages walked side by side across the cores); a failure names the language, the
place and the name, and the run ends rc 1.
"""
import argparse
import inspect
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"  # the Mojo import root (2026-12-09): the manifest and the conformance cases are under it
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copyright_line import with_copyright  # noqa: E402
from adapter_templates import mojo_template, r_template  # noqa: E402
from adapter_templates import cpp_template, go_template, julia_template, rust_template  # noqa: E402
from adapter_templates import python_template  # noqa: E402
from adapter_templates import matlab_template  # noqa: E402
from adapter_templates import lean_template  # noqa: E402
from adapter_templates import citation_template, descriptions  # noqa: E402
from adapter_templates import cli_template  # noqa: E402
from adapter_templates import names  # noqa: E402
from adapter_templates import forms_expect  # noqa: E402
# THE CROSS-LANGUAGE IDENTITY TEST's cases (one time, ad hoc, never part of CI / CD, verify, a release or a tier:
# Andrew, 2026-12-23; docs/verification/CROSS_LANGUAGE_ONCE.md): the C runner is its own template's, each other
# language's runner is its template's `cross_language_<lang>`; nothing here runs them
from adapter_templates import cross_language  # noqa: E402
import check_adapter_names  # noqa: E402
import conformance_cases  # noqa: E402

TEMPLATES = {r_template.LANG: r_template, mojo_template.LANG: mojo_template}
for _template in (cpp_template, go_template, julia_template, rust_template):
    TEMPLATES[_template.LANG] = _template
TEMPLATES[python_template.LANG] = python_template
TEMPLATES[matlab_template.LANG] = matlab_template
TEMPLATES[lean_template.LANG] = lean_template
# not a language: the paper's citation from capi/citation.json into every package's citation file (its module note)
TEMPLATES[citation_template.LANG] = citation_template
TEMPLATES[descriptions.LANG] = descriptions
# not a language: the command table of the native executable `mojolearn` (src/cli/), the one `python -m mojolearn` has
TEMPLATES[cli_template.LANG] = cli_template
# not a language: the C case runner of the one-time cross-language identity test (adapter_templates/cross_language.py)
TEMPLATES[cross_language.LANG] = cross_language
MANIFEST = SRC / "capi" / "mojolearn_api.json"
# lane cases-one (2026-12-10): the one case file carries both conformance documents (conformance_cases.documents)
CASES = conformance_cases.CASES


def render(template, manifest, conformance, function_conformance):
    """The template's files: `function_conformance` handed over when its render takes that keyword (module note)."""
    if "function_conformance" in inspect.signature(template.render).parameters:
        return template.render(manifest, conformance, function_conformance=function_conformance)
    return template.render(manifest, conformance)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=sorted(TEMPLATES) + ["all"], default="all")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        manifest = json.loads(MANIFEST.read_text())
        conformance, function_conformance = conformance_cases.documents(conformance_cases.read_cases_file(CASES))
    except (OSError, ValueError) as e:
        print("gen_adapters: %s (run python3 tools/ops/gen_member_schema.py and tools/ops/gen_function_schema.py "
              "first)" % e)
        return 1
    if conformance.get("schema_hash") != manifest.get("schema_hash"):
        print("gen_adapters: capi/tests/conformance.cases (its schema_hash) and capi/mojolearn_api.json are of "
              "different schemas: run python3 tools/ops/gen_member_schema.py and tools/ops/gen_function_schema.py")
        return 1
    if function_conformance.get("schema_hash") != manifest.get("schema_hash"):
        print("gen_adapters: capi/tests/conformance.cases (its function_schema_hash) and capi/mojolearn_api.json are "
              "of different schemas: run python3 tools/ops/gen_function_schema.py")
        return 1
    langs = sorted(TEMPLATES) if args.lang == "all" else [args.lang]
    differ = 0
    written = 0
    for lang in langs:
        rendered = render(TEMPLATES[lang], manifest, conformance, function_conformance)
        # every generated source file names its author as the hand-written ones do (tools/ops/copyright_line.py)
        # (never a file under src/: the core's sources and its C header decide what is compiled again, and their
        # hand-written files carry the line already)
        rendered = {rel: text if rel.startswith("src/") else with_copyright(text) for rel, text in rendered.items()}
        # A FILE THIS TEMPLATE WROTE BEFORE AND NO LONGER WRITES (CRAN preparation, 2026-12-15: the man pages of R
        # functions renamed or deleted since, abs.Rd beside abs_model.Rd, cite.Rd beside cite_.Rd, tuple_texts.Rd,
        # stayed on disk and make R CMD check's codoc warn): a template's OWNED
        # directories {repo-relative directory: (first-line prefix of its generated files, suffix)}; a file there with
        # that suffix and first line that the render does not name is deleted (--check: reported as differing). A
        # hand-written file there (no such first line) is never touched.
        # (lane w520-d1, 2026-12-20: MATLAB writes one file per function and class in +mojolearn and its sub-packages,
        # with its GENERATED line after the help block, not first; a removed name's file stayed on disk. An OWNED
        # value with a third member "tree" covers the directory and every directory under it, and a file there is
        # generated when one of its lines IS the head line, whole; a hand-written file never carries that line.)
        for directory, owned in sorted(getattr(TEMPLATES[lang], "OWNED", {}).items()):
            head, suffix = owned[0], owned[1]
            tree = len(owned) > 2 and owned[2] == "tree"
            root = REPO / directory
            for path in sorted(root.rglob("*" + suffix) if tree else root.glob("*" + suffix)):
                rel = str(path.relative_to(REPO))
                if rel in rendered:
                    continue
                with open(path, encoding="utf-8") as fh:
                    if tree:
                        generated = any(line.rstrip("\r\n") == head for line in fh)
                    else:
                        generated = fh.readline().startswith(head)
                if not generated:
                    continue
                if args.check:
                    print("ADAPTER %s is no longer generated from capi/mojolearn_api.json: run python3 "
                          "tools/ops/gen_adapters.py --lang %s (it deletes it)" % (rel, lang))
                    differ += 1
                else:
                    path.unlink()
                    written += 1
                    print("gen_adapters: deleted %s (no longer generated)" % rel)
        for rel, text in sorted(rendered.items()):
            path = REPO / rel
            old = path.read_text() if path.exists() else None
            if old == text:
                continue
            if args.check:
                print("ADAPTER %s differs from capi/mojolearn_api.json: run python3 tools/ops/gen_adapters.py --lang %s"
                      % (rel, lang))
                differ += 1
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                written += 1
                print("gen_adapters: wrote %s" % rel)
    print("gen_adapters: %s, %d files differ, %d written" % (", ".join(langs), differ, written))
    # THE TYPED FORMS CASES A LANGUAGE DID NOT OFFER (adapter_templates/forms_expect.py): every case of the expected
    # calls (src/capi/tests/stand_in/expected_calls.json, the schema's) is every language's; a gap no exclusion names
    # (src/capi/tests/stand_in/forms_exclusions.json, with its reason) fails here, named, never filtered away
    gaps = sorted(set(forms_expect.GAPS))
    for lang, kind, name in gaps:
        print("FORMS GAP %s: the generated adapter offers no %s %s of src/capi/tests/stand_in/expected_calls.json "
              "(offer it, or list it in src/capi/tests/stand_in/forms_exclusions.json with the reason)"
              % (lang, kind, name))
    # THE CROSS-LANGUAGE CASES THAT COULD NOT BE MADE PLAIN (adapter_templates/cross_language.py GAPS): named with why,
    # a NOTE only. (audit w620a) The one-time test is never part of CI: this generator's --check is the merge check's,
    # so a gap of its case list must never fail it; the runners leave the case out and the run's verdict fails on it
    # (tools/ops/cross_language_verdict.py rule 4), so it is never passed over in silence either.
    for case, why in sorted(set(cross_language.GAPS)):
        print("CROSS_LANGUAGE GAP (a note; the one-time test's verdict fails on it) %s: %s" % (case, why))
    # lane adapter-names (2026-12-09): every identifier the languages emit, legal and collision-free (the name check,
    # tools/ops/check_adapter_names.py: the languages side by side, one process each)
    name_langs = [lang for lang in langs if lang in names.LANGS]
    bad_names = check_adapter_names.report(check_adapter_names.check_files(name_langs)) if name_langs else 0
    return 1 if differ or bad_names or gaps else 0


if __name__ == "__main__":
    sys.exit(main())
