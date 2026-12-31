# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
"""The cross-language identity test's command, job, case list, verdict and record (lane w620, 2026-12-21), with no box,
no library and no network: `plan` and the refusals, the shell forms, that nothing automatic runs it, the one-time
notice at the top of every file it adds, every verdict rule over made-up columns (a tampered digest fails), the record
writer's refusals, and the case list's families. The runners themselves run only in the test."""
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import once_tests  # noqa: E402  (the one-time tests' shared checks)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import conformance_cases  # noqa: E402
import cross_language_verdict as xv  # noqa: E402

DRIVER = ROOT / "tools/ops/cross_language_once.sh"
JOB = ROOT / "tools/ops/cross_language_once_job.sh"
CASES = ROOT / "tools/ops/cross_language_cases.txt"
DOC = ROOT / "docs/verification/CROSS_LANGUAGE_ONCE.md"
NOTICE = (
    "THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).",
    "ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.",
    "It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository",
    "(docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.",
    "Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)",
)
#: every file the experiment adds by hand (the runners are generated from the templates: RUNNERS below)
ADDED = (DRIVER, JOB, CASES, ROOT / "tools/ops/cross_language_verdict.py",
         ROOT / "tools/ops/adapter_templates/cross_language.py", Path(__file__).resolve(), DOC,
         ROOT / "tools/tests/once_tests.py")
#: the generated runners (tools/ops/adapter_templates/cross_language.py RUNNERS), present once the generator has run
RUNNERS = ("src/capi/tests/cross_language/cross_language.c", "cpp/cross_language/cross_language.cpp",
           "go/cross_language/main.go", "rust/cross_language/main.rs", "julia/cross_language/cross_language.jl",
           "python_capi/cross_language/cross_language.py", "r/cross_language/cross_language.R",
           "matlab/cross_language/cross_language.m", "lean/cross_language/Main.lean",
           "src/mojo_api/cross_language/cross_language.mojo")


def _run(*args):
    return subprocess.run(["bash", str(DRIVER), *args], capture_output=True, text=True, timeout=60, cwd=ROOT)


def test_plan_names_every_step_and_runs_nothing():
    r = _run("plan")
    assert r.returncode == 0
    for word in ("rehearse [--column cpu|apple]", "prepare <commit> <worktree>", "run <commit> --url",
                 "apple <commit> --dist", "record <commit> --nv-tag T --amd-tag T", "--tamper", "must FAIL",
                 "ONLY when the verdict PASSES"):
        assert word in r.stdout, word


def test_refusals_say_what_is_missing():
    assert "prepare <commit> <worktree>" in _run("prepare").stderr
    assert "run <commit> --url" in _run("run", "HEAD").stderr
    assert "apple <commit> --dist" in _run("apple", "HEAD").stderr
    assert "record <commit> --nv-tag T --amd-tag T" in _run("record", "HEAD").stderr
    assert "--column is cpu or apple" in _run("rehearse", "--column", "nvidia").stderr
    assert "--url is the https download base" in _run("run", "HEAD", "--url", "ftp://x").stderr
    assert "give the commit's packages" in _run("rehearse", "--column", "cpu").stderr
    assert "no commit nosuchcommit here" in _run("run", "nosuchcommit", "--url", "https://x").stderr
    assert "plan | rehearse | prepare" in _run("rent").stderr


def test_the_scripts_use_no_gnu_only_forms():
    """The command runs on the Mac (bash 3.2, BSD tools), the job there too (the rehearsal, the Apple column)."""
    assert once_tests.gnu_only_forms((DRIVER, JOB)) == []


def test_nothing_runs_it_automatically():
    """ONE TIME, AD HOC: no workflow, release step, verify lane or run, box tier or GPU gate names the command, its job,
    its verdict, its case list, its record or the install checks' cross_language program (the one check of both
    one-time tests: tools/tests/once_tests.py)."""
    words = ("cross_language_once", "cross_language_verdict", "cross_language_cases", "cross-language-identity",
             "INSTALL_PROGRAM=cross_language", "INSTALL_PROGRAM: cross_language", "/cross_language/", "XLANG_END")
    found = once_tests.automatic_callers(words)
    assert found == [], "the cross-language test is run by hand only: %s" % found


def test_the_release_runs_the_install_checks_as_before():
    """The install checks' program is the install check unless the one-time test names the other (no cost, no change
    for the release's run)."""
    text = (ROOT / "tools/ops/install_checks.sh").read_text()
    assert 'PROG=${INSTALL_PROGRAM:-install_check}' in text
    # the release's languages unchanged (no C unit), and the C unit refuses to run as a release row
    assert "\nALL=python,go,rust,cpp,julia,r,matlab,lean,mojo,brew\n" in text
    assert '[ "$PROG" != install_check ] || { echo "INSTALL_CHECK error: the c unit has no install check' in text
    for base in once_tests.AUTOMATIC:
        path = ROOT / base
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for f in files:
            assert "INSTALL_PROGRAM" not in f.read_text(errors="replace"), f


def test_every_language_of_a_gpu_column_takes_that_machines_library():
    """(lane w843) What each unit of the install checks does with the cross-language runners so that no language runs the
    CPU library on a GPU column, and the CPU column runs on a GPU machine as if it had none."""
    text = (ROOT / "tools/ops/install_checks.sh").read_text()

    def body(name):
        start = text.index("unit_%s() {" % name)
        return text[start:text.index("\n}\n", start)]
    assert "install_mojolearn(gpu = '$gpu'" in body("r") and "cuda) gpu=nvidia" in body("r")
    assert '-xzf "$NATIVE_VENDOR"' in body("lean")
    assert "env -u MOJOLEARN_LIB_NAME" in body("matlab")
    assert 'MOJOLEARN_LIB_DIR="$LIB" bash -c "$build"' in body("go")
    assert "EXPECT_VENDOR\npids=()" in text   # (exported: the units run in their own shells)
    assert "mojo build -j 1 " in body("mojo")
    job = JOB.read_text()
    assert "words+=(CUDA_VISIBLE_DEVICES=-1)" in job
    for word in ("once_tree_at", "once_headers", "once_url_of_commit", "once_download"):
        assert word in job, word


def test_the_job_reads_the_rust_version_the_units_use():
    line = [ln for ln in (ROOT / "tools/ops/install_checks.sh").read_text().splitlines()
            if ln.startswith("AT_RUST_VERSION=")]
    assert len(line) == 1 and re.fullmatch(r"AT_RUST_VERSION=\$\{INSTALL_RUST_VERSION:-[0-9.]+\}", line[0]), line
    assert "s/^AT_RUST_VERSION=.*INSTALL_RUST_VERSION:-" in JOB.read_text()


def test_it_rents_nothing_and_never_names_an_apple_machine():
    text = DRIVER.read_text() + JOB.read_text()
    for line in text.splitlines():
        if "nvidia_central.sh up" in line or "do_amd_steward.sh up" in line:
            assert line.lstrip().startswith("#") or "die " in line, line
    assert "dev_pod.sh up" not in text and "runpodctl" not in text
    for apple in ("mac1.", "mac2.", "macstadium", "scaleway", "allocate-hosts"):
        assert apple not in text.lower()


def _stripped(text):
    """The file's lines without their comment marks (#, //, %, --, /*, *) and bold marks."""
    out = []
    for line in text.splitlines():
        s = line.strip().replace("**", "")
        for mark in ("//", "#", "%", "--", "/*", "*"):
            if s.startswith(mark):
                s = s[len(mark):].strip()
        out.append(s.strip())
    return out


def test_every_file_it_adds_carries_the_one_time_notice_at_its_top():
    for path in ADDED:
        lines = _stripped(path.read_text())
        head = lines[:40]
        for sentence in NOTICE:
            assert sentence in head, "%s lacks, at its top: %s" % (path.relative_to(ROOT), sentence)
    for rel in RUNNERS:
        path = ROOT / rel
        if path.exists():  # (generated: written by tools/ops/gen_adapters.py from the templates)
            head = _stripped(path.read_text())[:40]
            for sentence in NOTICE:
                assert sentence in head, "%s lacks, at its top: %s" % (rel, sentence)


def test_the_record_folder_is_in_the_release_archive():
    """docs/verification/ is tracked and archived (not git-ignored, not export-ignored), so the release archive and
    Zenodo hold the record."""
    ignored = subprocess.run(["git", "check-ignore", "-q", "docs/verification/cross-language-identity.json"], cwd=ROOT)
    assert ignored.returncode == 1, "docs/verification/cross-language-identity.json is git-ignored"
    attr = subprocess.run(["git", "check-attr", "export-ignore", "docs/verification/cross-language-identity.json"],
                          cwd=ROOT, capture_output=True, text=True).stdout
    assert attr.strip().endswith(": unspecified"), attr


def test_the_case_list_covers_every_family():
    """Every member family of the manifest is the family of a case's class or on a `family` line with its reason, and
    no family line names a family a case covers."""
    manifest = json.loads((ROOT / "src/capi/mojolearn_api.json").read_text())
    family_of = {e["name"]: e.get("family", "") for e in manifest["estimators"]}
    covered, reasons = set(), {}
    for line in CASES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, kind, target, _method, why = line.split("\t")
        if kind == "estimator":
            target = target.partition("@")[0]  # (Class@lane: the class as a named verify lane makes it)
            assert target in family_of, "%s: %s is no estimator of the manifest" % (name, target)
            covered.add(family_of[target])
        elif kind == "family":
            assert why.strip(), target
            reasons[target] = why
    families = set(family_of.values())
    assert sorted(families - covered - set(reasons)) == [], "families with no case and no reason"
    assert sorted(covered & set(reasons)) == [], "families with a case and a reason line"
    assert sorted(set(reasons) - families) == [], "family lines that name no family of the manifest"


def test_the_case_list_reads():
    names = xv.case_names(CASES)
    assert len(names) == len(set(names)) and len(names) >= 40
    # (the paper's "Portable inference": XGBoost JSON, LightGBM text and CatBoost JSON models imported and predicted)
    assert {"mlp", "imported_tree", "imported_lightgbm", "imported_catboost", "lm_linear", "gcn_conv"} <= set(names)


def test_a_verify_lane_case_names_a_plain_lane_of_its_class():
    """`Class@lane`: the lane exists in the case file and makes that class (tools/ops/adapter_templates/cross_language.py
    reads it as an entry's plain form)."""
    cases_file = conformance_cases.read_cases_text()
    for line in CASES.read_text().splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        name, kind, target = line.split("\t")[:3]
        if kind == "estimator" and "@" in target:
            cls, lane = target.split("@", 1)
            hit = [r for r in cases_file.splitlines() if r.startswith("V\t") and ("\tkname\ts%s\t" % lane) in r]
            assert hit, "%s: no verify lane %s in src/capi/tests/conformance.d" % (name, lane)
            assert ("\tkestimator\ts%s\t" % cls) in hit[0], "%s: lane %s makes no %s" % (name, lane, cls)


# ---- the verdict's rules, over made-up columns


D1, D2 = "a" * 64, "b" * 64


def _lang(digests, vendor="cpu", version="0.9.2", schema="1", status="ran", end=None, refused=None, why=""):
    # every answer (a part but state) as the runners print it: its dtype word and rows x cols
    forms = {k: {"dtype": "F32", "shape": "6x1", "held": ""} for k in digests if not k.endswith("/state")}
    return {"status": status, "why": why, "rc": "0" if status == "ran" else "1", "toolchain": "t", "ran_as": "t",
            "library_version": version, "schema_hash": schema, "vendor": vendor,
            "end": end if end is not None else len({k.split("/")[0] for k in digests} | set(refused or {})),
            "repeated": [], "digests": dict(digests), "forms": forms, "refused": dict(refused or {}), "invalid": {}}


def _column(col, digests=None, **kw):
    digests = digests if digests is not None else {"k1/state": D1, "k1/predict": D2, "f1/y": D1}
    return {"column": col, "machine": {"gpu": "none"}, "commit": "c" * 40, "wheels_sha256": "1", "archives_sha256": "2",
            "languages": {lang: _lang(digests, vendor=xv.COLUMNS[col], **kw) for lang in xv.LANGUAGES}}


CASE_NAMES = ["k1", "f1"]


def _verdict(columns, claimed=("cpu", "nvidia"), **kw):
    return xv.verdict(columns, list(claimed), CASE_NAMES, "c" * 40, "s" * 64, **kw)


def test_a_language_that_saw_another_dtype_or_shape_fails_naming_it():
    """Rule 5b: a retype to the declared dtype never hides an adapter that handed back another dtype or shape."""
    cols = [_column("cpu"), _column("nvidia")]
    cols[1]["languages"]["cpp"]["forms"]["k1/predict"]["dtype"] = "F64"
    v = _verdict(cols)
    assert v["status"] == xv.FAIL
    assert any(f.startswith("k1/predict's dtype or shape differs") and "cpp/nvidia" in f for f in v["findings"]), \
        v["findings"]
    cols = [_column("cpu"), _column("nvidia")]
    cols[0]["languages"]["matlab"]["forms"]["f1/y"]["shape"] = "1x6"
    assert any("f1/y's dtype or shape differs" in f for f in _verdict(cols)["findings"])


def test_an_answer_that_names_no_dtype_fails():
    cols = [_column("cpu"), _column("nvidia")]
    del cols[0]["languages"]["go"]["forms"]["k1/predict"]
    v = _verdict(cols)
    assert v["status"] == xv.FAIL and any("go on cpu: k1/predict names no dtype" in f for f in v["findings"])


def test_the_answers_agreed_are_recorded():
    v = _verdict([_column("cpu"), _column("nvidia")])
    assert v["answers"] == {"k1/predict": {"dtype": "F32", "shape": "6x1"}, "f1/y": {"dtype": "F32", "shape": "6x1"}}


def test_octave_is_recorded_as_octave_never_as_matlab():
    assert xv.ran_as("matlab", "GNU Octave (MATLAB is not installed here; ...): GNU Octave, version 8.4.0") == \
        "GNU Octave"
    assert xv.ran_as("matlab", "MATLAB 24.2.0.2712019 (R2024b)") == "MATLAB"
    assert xv.ran_as("matlab", "").startswith("unknown")
    assert xv.ran_as("go", "go version go1.23.4") == "go"
    cols = [_column("cpu")]
    cols[0]["languages"]["matlab"]["ran_as"] = "GNU Octave"
    assert _verdict(cols, claimed=("cpu",))["ran_as"]["matlab"] == ["GNU Octave"]


def test_all_the_same_passes():
    v = _verdict([_column("cpu"), _column("nvidia")])
    assert v["status"] == xv.PASS, v["findings"]
    assert v["digests"] == {"k1/state": D1, "k1/predict": D2, "f1/y": D1}


def test_a_digest_that_differs_fails_naming_it():
    cols = [_column("cpu"), _column("nvidia")]
    cols[1]["languages"]["julia"]["digests"]["k1/predict"] = D1
    v = _verdict(cols)
    assert v["status"] == xv.FAIL
    assert any(f.startswith("k1/predict differs") and "julia/nvidia" in f for f in v["findings"]), v["findings"]


def test_a_tampered_digest_fails():
    cols = [_column("cpu"), _column("nvidia")]
    where = xv.tamper(cols)
    assert where is not None
    assert _verdict(cols, tampered=where)["status"] == xv.FAIL


def test_a_missing_language_is_incomplete_naming_it_and_never_a_pass():
    cols = [_column("cpu"), _column("nvidia")]
    cols[1]["languages"]["matlab"] = _lang({}, vendor="cuda", status="missing", end=None,
                                           why="INSTALL_CHECK error: toolchain missing: matlab")
    v = _verdict(cols)
    assert v["status"] == xv.INCOMPLETE
    assert v["missing"] == [{"language": "matlab", "column": "nvidia",
                             "why": "INSTALL_CHECK error: toolchain missing: matlab"}]


def test_a_language_that_stopped_early_is_missing():
    cols = [_column("cpu")]
    cols[0]["languages"]["go"]["end"] = 1
    v = _verdict(cols, claimed=("cpu",))
    assert v["status"] == xv.INCOMPLETE and v["missing"][0]["language"] == "go"


def test_a_missing_or_extra_column_fails():
    assert any("column nvidia is claimed and missing" in f for f in _verdict([_column("cpu")])["findings"])
    assert any("column amd is there and not claimed" in f
               for f in _verdict([_column("cpu"), _column("nvidia"), _column("amd")])["findings"])


def test_a_language_on_another_library_fails():
    cols = [_column("cpu"), _column("nvidia")]
    cols[1]["languages"]["python"]["vendor"] = "cpu"
    v = _verdict(cols)
    assert v["status"] == xv.FAIL and any("python on nvidia ran on the 'cpu' library" in f for f in v["findings"])


def test_two_library_releases_fail():
    cols = [_column("cpu"), _column("nvidia")]
    cols[0]["languages"]["r"]["library_version"] = "0.9.1"
    assert any("more than one library release" in f for f in _verdict(cols)["findings"])


def test_a_refused_case_fails():
    cols = [_column("cpu"), _column("nvidia")]
    cols[0]["languages"]["lean"]["refused"] = {"f1/y": "TypeError: no"}
    del cols[0]["languages"]["lean"]["digests"]["f1/y"]
    v = _verdict(cols)
    assert v["status"] == xv.FAIL and any("lean on cpu: f1/y REFUSED" in f for f in v["findings"])


def test_a_case_with_other_parts_or_not_printed_fails():
    cols = [_column("cpu"), _column("nvidia")]
    del cols[0]["languages"]["rust"]["digests"]["k1/predict"]
    assert any("case k1 has parts" in f for f in _verdict(cols)["findings"])
    cols = [_column("cpu"), _column("nvidia")]
    for key in ("f1/y",):
        del cols[1]["languages"]["c"]["digests"][key]
    assert any("c on nvidia: case f1 printed nothing" in f for f in _verdict(cols)["findings"])


def test_the_state_cases_are_required_from_every_language():
    """Audit w651a: the verdict's case list holds the state cases (case_names reads the state kind), so a language
    that prints no line of one, or fewer parts of the h5ad round trip, FAILS naming it; all ten printing all PASSES."""
    names = xv.case_names(CASES)
    # (lane w705b: the three packaged ONNX models, BERT-Tiny the Hugging Face checkpoint)
    state = ["state_h5ad_round_trip", "state_import_model", "state_import_mobilenet", "state_import_bert"]
    assert all(n in names for n in state)
    digests = {"state_h5ad_round_trip/X": D1, "state_h5ad_round_trip/obsm.X_pca": D2,
               "state_h5ad_round_trip/layers.counts": D1, "state_import_model/Plus214_Output_0": D2,
               "state_import_mobilenet/addmm_1": D1, "state_import_bert/pooler_output": D2}
    cols = [_column("cpu", digests)]
    assert xv.verdict(cols, ["cpu"], state, "c" * 40, "s" * 64)["status"] == xv.PASS
    del cols[0]["languages"]["mojo"]["digests"]["state_import_model/Plus214_Output_0"]
    v = xv.verdict(cols, ["cpu"], state, "c" * 40, "s" * 64)
    assert v["status"] == xv.FAIL
    assert "mojo on cpu: case state_import_model printed nothing" in v["findings"], v["findings"]
    cols = [_column("cpu", digests)]
    del cols[0]["languages"]["lean"]["digests"]["state_h5ad_round_trip/layers.counts"]
    v = xv.verdict(cols, ["cpu"], state, "c" * 40, "s" * 64)
    assert v["status"] == xv.FAIL and any("case state_h5ad_round_trip has parts" in f for f in v["findings"])


def test_the_runner_lines_parse():
    text = "\n".join(["INSTALL_CHECK report {\"version\": \"0.9.2\", \"vendor\": \"cpu\", \"schema_hash\": 7}",
                      "XLANG\tk1\tstate\t" + D1, "XLANG\tk1\tpredict\t\"%s\"\tI32\t6x1" % D2,
                      "XLANG\tk1\tpredict_proba\t%s\tF32\t6x2\theld=F64" % D1,
                      "XLANG\tf1\ty\tREFUSED\tValueError: bad", "XLANG\tf2\ty\tnot-a-digest", "XLANG_END\t3"])
    p = xv.parse_runner(text)
    assert p["end"] == 3
    assert p["lines"][("k1", "state")] == ("digest", D1)
    assert p["lines"][("k1", "predict")] == ("digest", D2)
    assert p["forms"][("k1", "predict")] == ("I32", "6x1", "")
    assert p["forms"][("k1", "predict_proba")] == ("F32", "6x2", "F64")
    assert ("k1", "state") not in p["forms"]
    assert p["lines"][("f1", "y")] == ("refused", "ValueError: bad")
    assert p["lines"][("f2", "y")][0] == "invalid"
    assert xv.report_fields(p["report"]) == ("0.9.2", "7", "cpu")


def test_collect_reads_an_install_checks_run(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "rc").mkdir()
    (tmp_path / "toolchains.txt").write_text("go\tgo version go1.23.4\n")
    (tmp_path / "machine.txt").write_text("gpu NVIDIA_L40S\ndriver 550\n")
    for lang in xv.LANGUAGES:
        (tmp_path / "rc" / (lang + "-cuda")).write_text("0\n")
        (tmp_path / "logs" / (lang + "-cuda.log")).write_text(
            "INSTALL_CHECK report {\"version\": \"0.9.2\", \"vendor\": \"cuda\", \"schema_hash\": 7}\n"
            "XLANG\tk1\tstate\t%s\nXLANG_END\t1\n" % D1)
    (tmp_path / "rc" / "lean-cuda").write_text("1\n")
    # (rc 3: a program that exited 0 and took another library; install_checks.sh's words say which)
    (tmp_path / "rc" / "r-cuda").write_text("3\n")
    (tmp_path / "SUMMARY.md").write_text("result: red\n\n- r-cuda: red: the program ran on the cpu library (logs/r)\n")
    (tmp_path / "commit").write_text("c" * 40 + "\n")
    (tmp_path / "artifacts.sha256").write_text("1\n")
    col = xv.collect(tmp_path, "nvidia")
    assert col["languages"]["r"]["why"] == "the program ran on the cpu library (logs/r)"
    assert col["languages"]["lean"]["why"] == "rc 1"
    assert col["commit"] == "c" * 40 and col["wheels_sha256"] == "1" and col["archives_sha256"] == ""
    assert col["machine"]["gpu"] == "NVIDIA_L40S"
    assert col["languages"]["go"]["toolchain"] == "go version go1.23.4"
    assert col["languages"]["go"]["status"] == "ran" and col["languages"]["go"]["digests"] == {"k1/state": D1}
    assert col["languages"]["lean"]["status"] == "missing"


# ---- the record


def _write(tmp_path, data):
    p = tmp_path / "verdict.json"
    p.write_text(json.dumps(data))
    return p


#: a small case list of its own: the record judges the verdict's columns again over the list its sha256 names
SMALL_LIST = "# a list\nk1\testimator\tKMeans\tpredict\twhy\nf1\tfunction\tcumsum\t-\twhy\n"


def _tree(tmp_path, columns=("cpu", "nvidia", "amd"), change=None):
    """A results tree as the jobs leave it: <column>/ of tools/ops/install_checks.sh's files, one log per language with
    every case of SMALL_LIST answered; `change(tree)` alters it. Returns the column.json paths `collect` writes."""
    tree = tmp_path / "tree"
    for col in columns:
        run = tree / col
        for sub in ("logs", "rc"):
            (run / sub).mkdir(parents=True)
        (run / "commit").write_text("c" * 40 + "\n")
        (run / "artifacts.sha256").write_text("1\n")
        (run / "native.sha256").write_text("2\n")
        (run / "machine.txt").write_text("gpu g\n")
        (run / "toolchains.txt").write_text("".join("%s\t%s 1.0\n" % (x, x) for x in xv.LANGUAGES))
        for lang in xv.LANGUAGES:
            row = lang + xv.ROW_SUFFIX[col]
            (run / "rc" / row).write_text("0\n")
            (run / "logs" / (row + ".log")).write_text("\n".join([
                'INSTALL_CHECK report {"version": "0.9.2", "vendor": "%s", "schema_hash": 7}' % xv.COLUMNS[col],
                "XLANG\tk1\tstate\t" + D1, "XLANG\tk1\tpredict\t%s\tI32\t6x1" % D2, "XLANG\tf1\ty\t%s\tF32\t4x1" % D1,
                "XLANG_END\t2"]) + "\n")
    if change:
        change(tree)
    out = []
    for col in columns:
        assert xv.main(["collect", "--run", str(tree / col), "--column", col, "--out", str(tree / col / "column.json")]) == 0
        out.append(tree / col / "column.json")
    return out


def _judge_and_record(tmp_path, monkeypatch, change=None, tamper=False):
    """The two command steps over a tree (`verdict`, then `record`): (verdict's exit, the verdict, record's exit, the
    record or None)."""
    listed, target = tmp_path / "cases.txt", tmp_path / "docs" / "record.json"
    listed.write_text(SMALL_LIST)
    monkeypatch.setattr(xv, "record", lambda path, commit, _r=xv.record: _r(path, commit, target, listed))
    monkeypatch.setattr(xv, "judge", lambda *a, _j=xv.judge, **kw: _j(*a, **dict(kw, cases_path=listed)))
    files = _tree(tmp_path, change=change)
    out = tmp_path / "verdict.json"
    args = ["verdict", "--columns", "cpu,nvidia,amd", "--commit", "c" * 40, "--date", "2026-12-24", "--out", str(out)]
    for f in files:
        args += ["--column", str(f)]
    rc = xv.main(args + (["--tamper"] if tamper else []))
    recorded = xv.main(["record", "--verdict", str(out), "--commit", "c" * 40])
    return rc, json.loads(out.read_text()), recorded, json.loads(target.read_text()) if target.exists() else None


def test_a_full_equal_tree_passes_and_writes_the_record_with_a_row_for_every_language(tmp_path, monkeypatch):
    rc, v, recorded, record = _judge_and_record(tmp_path, monkeypatch)
    assert (rc, recorded) == (0, 0), v["findings"]
    assert record == v and record["status"] == xv.PASS and record["columns_not_claimed"] == ["apple"]
    rows = {(r["language"], r["column"], r["group"]): r for r in record["comparison"]}
    assert len(rows) == len(record["comparison"]) == len(xv.LANGUAGES) * 3 * 2
    assert rows[("c", "cpu", "estimator")]["status"] == "reference" and rows[("c", "cpu", "estimator")]["compared"] == 0
    for (lang, col, group), r in rows.items():
        if (lang, col) != ("c", "cpu"):
            assert r["status"] == "exercised" and r["compared"] == r["equal"] == (2 if group == "estimator" else 1), r
            assert r["different"] == r["refused"] == r["unmatched"] == 0


def test_a_tree_with_one_language_missing_is_not_recorded_and_names_it(tmp_path, monkeypatch):
    def drop(tree):
        (tree / "amd" / "logs" / "julia-hip.log").unlink()
        (tree / "amd" / "rc" / "julia-hip").unlink()
    rc, v, recorded, record = _judge_and_record(tmp_path, monkeypatch, drop)
    assert (rc, recorded, record) == (3, 2, None) and v["status"] == xv.INCOMPLETE
    assert [(m["language"], m["column"]) for m in v["missing"]] == [("julia", "amd")]
    absent = [r for r in v["comparison"] if r["status"] == "not exercised"]
    assert {(r["language"], r["column"]) for r in absent} == {("julia", "amd")} and len(absent) == 2
    assert all(r["why"].startswith("not run") and r["compared"] == 0 for r in absent)


def test_a_tree_with_one_differing_answer_fails_and_counts_it(tmp_path, monkeypatch):
    def differ(tree):
        log = tree / "nvidia" / "logs" / "rust-cuda.log"
        log.write_text(log.read_text().replace("predict\t" + D2, "predict\t" + "d" * 64))
    rc, v, recorded, record = _judge_and_record(tmp_path, monkeypatch, differ)
    assert (rc, recorded, record) == (1, 2, None)
    assert any(f.startswith("k1/predict differs") and "rust/nvidia" in f for f in v["findings"])
    row = [r for r in v["comparison"] if (r["language"], r["column"], r["group"]) == ("rust", "nvidia", "estimator")][0]
    assert (row["compared"], row["equal"], row["different"]) == (2, 1, 1)


def test_a_tampered_tree_fails(tmp_path, monkeypatch):
    rc, v, recorded, record = _judge_and_record(tmp_path, monkeypatch, tamper=True)
    assert (rc, recorded, record) == (1, 2, None) and v["tampered"]


def test_a_column_of_another_commit_or_other_packages_fails():
    cols = [_column("cpu"), _column("nvidia")]
    cols[1]["commit"] = "d" * 40
    assert any("column nvidia ran commit " + "d" * 40 in f for f in _verdict(cols)["findings"])
    cols = [_column("cpu"), _column("nvidia")]
    cols[1]["archives_sha256"] = "9"
    assert any("the Linux columns ran different packages" in f for f in _verdict(cols)["findings"])


def test_a_run_that_compared_nothing_never_passes():
    """No case, no column, an answer every language left out, an empty answer: each FAILS in words."""
    assert any("the case list holds no case" in f
               for f in xv.verdict([_column("cpu", {})], ["cpu"], [], "c" * 40, "s" * 64)["findings"])
    assert any("no column is claimed" in f for f in xv.verdict([], [], CASE_NAMES, "c" * 40, "s" * 64)["findings"])
    state_only = _column("cpu", {"k1/state": D1, "f1/y": D1})
    assert _verdict([state_only], claimed=("cpu",))["status"] == xv.PASS
    v = _verdict([state_only], claimed=("cpu",), required={"k1": "predict"})
    assert v["status"] == xv.FAIL and any("k1 printed no answer of predict" in f for f in v["findings"])
    empty = _column("cpu")
    for e in empty["languages"].values():
        e["forms"]["f1/y"]["shape"] = "0x1"
    assert any("f1/y is empty (0x1)" in f for f in _verdict([empty], claimed=("cpu",))["findings"])


def test_the_case_lists_groups_and_answers_are_read(tmp_path):
    groups, required = xv.case_groups(CASES), xv.required_answers(CASES)
    assert list(groups) == xv.case_names(CASES) and set(groups.values()) == set(xv.GROUPS)
    assert required["kmeans"] == "predict" and required["ridge_coef"] == "coef_" and "scvi" not in required
    bad = tmp_path / "cases.txt"
    bad.write_text("k1\testimater\tKMeans\tpredict\twhy\n")
    try:
        xv.case_names(bad)
    except ValueError as e:
        assert "no case, family or not_applicable line" in str(e)
    else:
        raise AssertionError("a line of an unknown kind was passed over")


def test_record_writes_only_a_passing_real_run_of_the_commit(tmp_path):
    cases = tmp_path / "cases.txt"
    cases.write_text(SMALL_LIST)
    good = xv.judge([_column("cpu"), _column("nvidia"), _column("amd")], ["cpu", "nvidia", "amd"], "c" * 40,
                    date="2026-12-23", cases_path=cases)
    assert good["status"] == xv.PASS, good["findings"]
    target = tmp_path / "record.json"
    # a document whose words say PASS and whose own columns do not is refused: a language cut out, an answer changed
    partial = copy.deepcopy(good)
    partial["columns"][1]["languages"]["go"]["status"] = "missing"
    assert "its own columns say INCOMPLETE" in xv.record(_write(tmp_path, partial), "c" * 40, target, cases)
    partial = copy.deepcopy(good)
    del partial["columns"][2]
    assert "its own columns say FAIL" in xv.record(_write(tmp_path, partial), "c" * 40, target, cases)
    edited = copy.deepcopy(good)
    edited["digests"]["f1/y"] = D2
    assert "does not state what its own columns say (digests)" in xv.record(_write(tmp_path, edited), "c" * 40, target,
                                                                            cases)
    assert not target.exists()
    for bad, why in ((dict(good, status=xv.FAIL), "says FAIL"), (dict(good, status=xv.INCOMPLETE), "says INCOMPLETE"),
                     (dict(good, form="rehearsal"), "never recorded"), (dict(good, commit="d" * 40), "is of commit"),
                     (dict(good, tampered="x"), "tampered"), (dict(good, format="other"), "not the cross-language"),
                     (dict(good, cases_sha256="0" * 64), "another case list"), (dict(good, date=""), "has no date"),
                     (dict(good, columns_claimed=["cpu", "nvidia"]), "claims no amd column")):
        assert why in xv.record(_write(tmp_path, bad), "c" * 40, target, cases)
        assert not target.exists()
    assert xv.record(_write(tmp_path, copy.deepcopy(good)), "c" * 40, target, cases) == ""
    assert json.loads(target.read_text())["status"] == xv.PASS


# ---- the case normalization (adapter_templates/cross_language.py), over made-up plans (lane w620c)


def _cl():
    from adapter_templates import cross_language
    return cross_language


def _plans(fit_x, method_x, fit_form="epochs"):
    fixture = {"rows": 2, "cols": 3, "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [0.0, 1.0], "y_codes": [0, 1]}
    y = {"name": "y", "optional": False, "shape": "[n]", "class_codes": False, "labels": False}
    fit = {"name": "fit", "inputs": [{"name": "X", "optional": False, "shape": fit_x}, y], "none_positional": []}
    transform = {"name": "transform", "inputs": [{"name": "X", "optional": False, "shape": method_x}],
                 "output_form": "rows", "output_dtype": "F32", "output_shape": "[n,k]"}
    return {"conformance": {"estimators": [{"name": "S", "digest": True, "fit_form": fit_form, "construct": [],
                                            "fixture": "f"}], "fixtures": {"f": fixture}},
            "estimators": [{"name": "S", "family": "F", "methods": [fit, transform]}]}


def test_a_rank3_x_is_read_as_rows_by_one_by_cols():
    """A rank-3 X is the fixture as rows x 1 x cols in every language (never rows x cols x 1, whose trailing axis of
    one MATLAB drops); its method reads the same rank-3 X."""
    case, why = _cl()._estimator_case("s", "S", "transform", _plans("[n,c,t]", "[n,c,t]"))
    assert why is None and case["x_steps"] == 1 and case["x"][:2] == (2, 3)
    assert case["y"] == ("targets", [0.0, 1.0]) and case["parts"] == ["state", "transform"]


def test_a_matrix_x_has_no_steps():
    case, why = _cl()._estimator_case("s", "S", "transform", _plans("[n,f]", "[n,f]", fit_form="xy"))
    assert why is None and case["x_steps"] == 0


def test_an_x_of_another_rank_or_form_is_a_gap():
    cl = _cl()
    assert "another rank" in cl._estimator_case("s", "S", "transform", _plans("[n,c,t]", "[n,f]"))[1]
    assert "rank-2 or rank-3" in cl._estimator_case("s", "S", "transform", _plans("[n,f]", "[n,f]"))[1]


def test_a_rank3_function_array_is_handed_in_its_stated_extents():
    # lane w646 (the generator printed "CROSS_LANGUAGE GAP spectral_conv1d: array x is of shape (1, 1, 2)"): a rank-3
    # case array is handed in its stated extents; a rank-4 one, or extents that do not hold its values, stays a gap
    cl = _cl()
    plan = {"params": [], "python_required": [], "signature": [{"name": "x", "array": True}],
            "arrays": [{"name": "x", "list": False, "named": False, "held": False, "part_of": None,
                        "adapter_filled": False, "optional": False, "none_positional": False}]}

    def case(shape):
        return {"values": [], "arrays": [{"key": "x", "dtype": "F32", "rows": 1, "cols": 2, "shape": shape,
                                          "data": [1.0, 2.0]}]}
    values, arrays, why = cl._function_case_inputs("f", plan, case([1, 1, 2]))
    assert why is None and arrays[0][2] == (1, 1, 2)
    # lane w651 (the generator printed "CROSS_LANGUAGE GAP spectral_conv1d: array weight is of shape (1, 1, 1, 2)
    # (rank 4)"): ANY rank 1 .. 8 in its stated extents; extents that do not hold its values, or a rank past the
    # core's 8, stay a gap
    values, arrays, why = cl._function_case_inputs("f", plan, case([1, 1, 1, 2]))
    assert why is None and arrays[0][2] == (1, 1, 1, 2)
    assert "rank 3" in cl._function_case_inputs("f", plan, case([1, 2, 2]))[2]
    assert "rank 9" in cl._function_case_inputs("f", plan, case([1] * 8 + [2]))[2]


def test_a_rank4_case_array_is_built_in_its_stated_extents_in_every_language():
    # lane w651: a planted rank-4 case array (2 x 1 x 3 x 2, row-major values 0 .. 11): one mechanism in every
    # language's builder, the stated extents (row-major languages), or the reversed extents filled and the axes
    # reversed (Julia, R, MATLAB: the core reads the same logical row-major elements)
    from adapter_templates import go_template, julia_template, matlab_template, r_template
    shape, data = (2, 1, 3, 2), [float(v) for v in range(12)]
    assert go_template._go_array("F32", shape, data).startswith("&mojolearn.Tensor[float32]{Extents: []int{2, 1, 3, 2},")
    assert julia_template._jl_array("F32", shape, data).endswith(", 2, 3, 1, 2), (4, 3, 2, 1))")
    assert r_template._r_array("F32", shape, data).endswith(", dim = c(2, 3, 1, 2)), c(4, 3, 2, 1))")
    assert matlab_template._m_array("F32", shape, data).endswith("]), 2, 3, 1, 2), [4 3 2 1])")
    # the rank-3 form is the same rule (lane w620c's X), and rank 2 keeps its matrix form
    assert julia_template._jl_array("F32", (1, 1, 2), [1.0, 2.0]).endswith(", 2, 1, 1), (3, 2, 1))")
    assert r_template._r_array("F32", (2, 3), data[:6]).startswith("matrix(")
    # audit w651a: MATLAB drops trailing extents of 1 at any rank, so an array whose stated shape ends in 1 goes with
    # its extents stated (mojolearn.Model.shaped) and keeps its rank; any other keeps MATLAB's own form
    assert matlab_template._m_array("F32", (2, 3, 1), data[:6]) == (
        "mojolearn.Model.shaped(permute(reshape(single([0.0 1.0 2.0 3.0 4.0 5.0]), 1, 3, 2), [3 2 1]), [2 3 1])")
    assert not matlab_template._m_array("F32", (2, 1, 3, 2), data).startswith("mojolearn.Model.shaped(")


#: (lane w658) cumsum's manifest row (src/capi/mojolearn_api.json; docs left out, dtype's choices cut to four): its one
#: output's dtype is the call's ("entry", lane w653: numpy's result dtypes)
CUMSUM_ROW = {
    "name": "cumsum", "module": "", "path": "cumsum", "doc": "", "devices": ["cpu", "gpu"],
    "modes": ["identical", "fast"], "c_pending": None,
    "signature": [{"name": "a", "array": True, "keyword_only": False},
                  {"name": "axis", "array": False, "keyword_only": False},
                  {"name": "dtype", "array": False, "keyword_only": False},
                  {"name": "out", "array": False, "keyword_only": False}],
    "params": [{"name": "axis", "value": "int|None", "default": None, "keyword_only": False, "stage": "fit_data",
                "doc": ""},
               {"name": "dtype", "value": "str|None", "default": None, "keyword_only": False, "stage": "fit", "doc": "",
                "type_as_name": True, "choices": ["float32", "float64", "int32", "int64"]},
               {"name": "out", "value": "array|None", "default": None, "keyword_only": False, "stage": "construct",
                "doc": ""}],
    "arrays": [{"name": "a", "role": "data", "dtypes": ["F32", "F64", "F16", "BOOL", "I8", "I16", "I32", "I64", "U8",
                                                        "U16", "U32", "U64"],
                "cast": None, "cast_from": [], "shape": "[...]", "rank": "any", "optional": False, "inplace": False,
                "order": "C"}],
    "outputs": [{"name": "result", "kind": "data", "dtype": "entry", "shape": "[...]", "rank": "any",
                 "conditional": False, "entry": True}],
    "takes_estimator": False, "result_object": False, "entry_result": True, "fixture": None}
#: its function cases (src/capi/tests/function_conformance_array_stats.json, as conformance.d' X record carries
#: them): the numpy docstring case states no output dtype, the 1 .. 70 case states F32
CUMSUM_NO_DTYPE = {"values": [], "arrays": [{"key": "a", "dtype": "F32", "rows": 2, "cols": 3,
                                             "data": [1, 2, 3, 4, 5, 6]}],
                   "expect": [{"name": "result", "values": [1, 3, 6, 10, 15, 21], "tolerance": 0, "shape": [6]}],
                   "refusal": None}
CUMSUM_F32 = {"values": [], "arrays": [{"key": "a", "dtype": "F32", "rows": 70, "cols": 0,
                                        "data": list(range(1, 71))}],
              "expect": [{"name": "result", "values": [k * (k + 1) // 2 for k in range(1, 71)], "tolerance": 0,
                          "dtype": "F32", "shape": [70]}], "refusal": None}


def _cumsum_plans(*cases):
    from adapter_templates import plan
    return {"functions": [plan.function_plan(CUMSUM_ROW)],
            "function_conformance": {"functions": [{"function": "cumsum", "cases": list(cases)}]}}


def test_an_output_whose_dtype_the_call_decides_takes_its_cases_dtype():
    # lane w658 (the orchestrator's generator run printed "CROSS_LANGUAGE GAP cumsum: cumsum's output result is not one
    # dense array"): an "entry" dtype output is one dense array; its dtype for the case is the one the case states, and a
    # case that states none is passed over for the next
    cl = _cl()
    case, why = cl._function_case("cumsum", "cumsum", _cumsum_plans(CUMSUM_NO_DTYPE, CUMSUM_F32))
    assert why is None and case["output_dtype"] == "F32" and case["output_name"] == "result"
    assert case["parts"] == ["result"] and case["arrays"][0][:3] == ("a", "F32", (70,))
    case, why = cl._function_case("cumsum", "cumsum", _cumsum_plans(CUMSUM_NO_DTYPE))
    assert case is None and why == ("cumsum's output result takes its dtype from the call (\"entry\") and its case "
                                    "states none of F32 / F64 / I32 / I64 (None)")
    # with out= the entry leaves the output out of some calls ("entry_omits"): a case that states it has it, one that does
    # not is passed over; an output another setting decides ("conditional" alone) stays a gap
    plans = _cumsum_plans(dict(CUMSUM_F32, expect=[]), CUMSUM_F32)
    plans["functions"][0]["outputs"][0].update(conditional=True, entry_omits=True)
    case, why = cl._function_case("cumsum", "cumsum", plans)
    assert why is None and case["arrays"][0][2] == (70,) and case["output_dtype"] == "F32"
    plans["function_conformance"]["functions"][0]["cases"].pop()
    assert "is not stated by its case" in cl._function_case("cumsum", "cumsum", plans)[1]
    del plans["functions"][0]["outputs"][0]["entry_omits"]
    assert "not one dense array" in cl._function_case("cumsum", "cumsum", plans)[1]


def test_the_mojo_runner_retypes_an_entry_output_to_its_cases_dtype(monkeypatch):
    # lane w658: the Mojo API holds a function's numbers as float64 (FunctionOutputs.get): the runner hands digest the
    # case's dtype back, exactly, and says held=F64, as for a schema-stated float32 output
    from adapter_templates import mojo_template as mj
    cl = _cl()
    case, _why = cl._function_case("cumsum", "cumsum", _cumsum_plans(CUMSUM_F32))
    monkeypatch.setattr(cl, "cases", lambda _plans: [case])
    monkeypatch.setattr(cl, "state_cases", lambda _plans: [])
    text = mj.cross_language_mojo({}, [])
    assert '    var answer = function_call(function_id("cumsum"), keys, values, array_keys, arrays)' in text
    assert '    digest_line("cumsum", "result", output_array(answer, "result", "F32"), "F32", "F64")' in text


def test_an_attribute_case_reads_a_dense_attribute_or_a_composed_ones_float_fields():
    # lane w646b (the attribute kind): the model fitted as an estimator case with no method, then the attribute read by
    # name; a dense attribute is its own part, a composed one each float field's "<attribute>.<field>" (an integer
    # field, which R and MATLAB cannot hold as int64, is not read); a state or list attribute stays a gap
    cl = _cl()
    plans = _plans("[n,f]", "[n,f]", fit_form="xy")
    plans["estimators"][0]["attributes"] = [
        {"name": "coef_", "dtype": "F32", "rank": 1},
        {"name": "history_", "dtype": "F64", "rank": 1}, {"name": "iter_", "dtype": "F64", "as": "I64", "rank": 0},
        {"name": "monitor_", "dtype": "F64", "rank": 0, "compose_given": True,
         "compose": {"fields": [("history", "history_"), ("iter", "iter_")], "params": [], "class": "M"}},
        {"name": "best_", "state": True, "dtype": "I64", "rank": 0}]
    case, why = cl._attribute_case("a", "S", "coef_", plans)
    assert why is None and case["kind"] == "attribute" and case["method"] is None
    assert case["attribute_rows"] == [("coef_", "coef_", "F32")] and case["parts"] == ["state", "coef_"]
    case, why = cl._attribute_case("m", "S", "monitor_", plans)
    assert why is None and case["attribute_rows"] == [("history", "monitor_.history", "F64")]
    assert case["parts"] == ["state", "monitor_.history"]
    assert "not one dense array" in cl._attribute_case("b", "S", "best_", plans)[1]
    assert "no attribute" in cl._attribute_case("n", "S", "nothing_", plans)[1]


def test_the_attribute_cases_are_listed_and_read():
    names = xv.case_names(CASES)
    assert {"ridge_coef", "hmm_monitor"} <= set(names)


# ---- lane w691: THE CPU DLPACK ELEMENT (kind dlpack) and the DECLARED OMISSIONS (kind not_applicable)

def _dlpack_pair(cl):
    """cumsum's normalized function case and its dlpack restatement (cross_language.py `_dlpack_case`)."""
    base, _why = cl._function_case("cumsum", "cumsum", _cumsum_plans(CUMSUM_F32))
    case, why = cl._dlpack_case("cumsum_dlpack", "cumsum", [base])
    assert why is None
    return base, case


def test_a_dlpack_case_restates_its_function_case_with_its_arrays_lent():
    cl = _cl()
    base, case = _dlpack_pair(cl)
    assert case["dlpack"] is True and case["same_as"] == "cumsum" and case["case"] == "cumsum_dlpack"
    assert case["kind"] == "function" and case["arrays"] == base["arrays"] and case["parts"] == base["parts"]
    assert "no function case listed before it" in cl._dlpack_case("d", "nothing", [base])[1]


def test_the_case_list_declares_the_dlpack_element_and_its_omissions():
    cl = _cl()
    assert "cumulative_trapezoid_dlpack" in xv.case_names(CASES)
    assert xv.same_as(CASES) == {"cumulative_trapezoid_dlpack": "cumulative_trapezoid"}
    declared = xv.declared_omissions(CASES)
    # (lane w691a: Python lends the arrays too, ml.dlpack_lend: only MATLAB, which has no DLPack owner, omits it)
    assert set(declared) == {("matlab", "cumulative_trapezoid_dlpack")}
    assert cl.omitted("python", "cumulative_trapezoid_dlpack") is None
    assert cl.not_applicable() == declared  # (the generator and the verdict read the same lines)
    assert cl.omitted("matlab", "cumulative_trapezoid_dlpack").startswith("MATLAB has no DLPack owner")
    assert cl.omitted("rust", "cumulative_trapezoid_dlpack") is None


def test_the_runners_lend_the_arrays_and_give_them_as_themselves(monkeypatch):
    # (the strings each template writes for a dlpack case: traced through cpp_template, rust_template, mojo_template)
    from adapter_templates import cpp_template, mojo_template, rust_template
    cl = _cl()
    _base, case = _dlpack_pair(cl)
    monkeypatch.setattr(cl, "cases", lambda _plans: [case])
    monkeypatch.setattr(cl, "state_cases", lambda _plans: [])
    cpp = cpp_template.cross_language_cpp({})
    assert "        try { t0 = mojolearn::dlpack_lend(mojolearn::Input(a0, {70})); } catch (const std::exception &) {}" \
        in cpp
    assert '        function("cumsum_dlpack", "cumsum", "result", {"a"}, {mojolearn::Input::dlpack(t0)}, ' in cpp
    rs = rust_template.cross_language_rs({})
    assert '        dlpack_function(&mut run, "cumsum_dlpack", "cumsum", "result", &[("a", ArrayRef::new(&a0, &[70])' in rs
    assert "match DlpackTensor::lend(a, false) {" in rs and "unsafe { DlpackTensor::lend" not in rs  # (w691a: safe)
    mojo = mojo_template.cross_language_mojo({}, [])
    assert "    var t0 = dlpack_lend(arrays[0])" in mojo and "    lent.append(FunctionArray.dlpack(t0))" in mojo
    assert '    var answer = function_call(function_id("cumsum"), keys, values, array_keys, lent)' in mojo
    assert "    _ = t0^  # (the deleter, once: after the call that read it)" in mojo
    # lane w691a: Python lends too (ml.dlpack_lend), the case in DLPACK_CASES only, each tensor closed after the call
    from adapter_templates import python_template
    py = python_template.cross_language_py(_cumsum_plans(CUMSUM_F32))
    assert py.count("    ('cumsum_dlpack', ") == 1 and "DLPACK_CASES = [\n    ('cumsum_dlpack', " in py
    assert "                lent.append(ml.dlpack_lend(np.array(data, dtype=DTYPES[dtype]).reshape(shape)))" in py
    assert "            for t in lent:\n                t.close()" in py


def test_a_written_array_goes_as_a_mutable_borrow_and_a_lent_one_as_a_plain_array(monkeypatch):
    # lane w701a (the join of w682d's FunctionArray with w691's dlpack case): the Rust runner hands an array the function
    # writes (the manifest's "inplace") as FunctionArray::Write over a `mut` local, one it reads as FunctionArray::Read,
    # and a dlpack case's arrays as the plain ArrayRefs `dlpack_function` takes; Mojo calls a writing function through
    # function_call_in_place
    from adapter_templates import mojo_template, plan, rust_template
    cl = _cl()
    base, lent = _dlpack_pair(cl)
    monkeypatch.setattr(cl, "state_cases", lambda _plans: [])
    read = plan.build_plans({"functions": [CUMSUM_ROW]})
    written = plan.build_plans({"functions": [
        dict(CUMSUM_ROW, arrays=[dict(CUMSUM_ROW["arrays"][0], inplace=True)])]})
    monkeypatch.setattr(cl, "cases", lambda _plans: [base])
    rs = rust_template.cross_language_rs(read)
    assert "        let a0: [f32; 70] = [" in rs
    assert '&[("a", FunctionArray::Read(ArrayRef::new(&a0, &[70]).expect("the case\'s shape")))]' in rs
    rs = rust_template.cross_language_rs(written)
    assert "        let mut a0: [f32; 70] = [" in rs
    assert '&[("a", FunctionArray::Write(mojolearn::ArrayMut::new(&mut a0, &[70]).expect("the case\'s shape")))]' in rs
    assert '    var answer = function_call(function_id("cumsum"), ' in mojo_template.cross_language_mojo(read, [])
    assert '    var answer = function_call_in_place(function_id("cumsum"), ' in \
        mojo_template.cross_language_mojo(written, [])
    monkeypatch.setattr(cl, "cases", lambda _plans: [lent])
    rs = rust_template.cross_language_rs(read)
    assert '&[("a", ArrayRef::new(&a0, &[70]).expect("the case\'s shape"))]' in rs
    assert '("a", FunctionArray::' not in rs


def test_a_declared_omission_prints_its_not_applicable_lines(monkeypatch):
    from adapter_templates import matlab_template
    cl = _cl()
    _base, case = _dlpack_pair(cl)
    monkeypatch.setattr(cl, "cases", lambda _plans: [case])
    monkeypatch.setattr(cl, "state_cases", lambda _plans: [])
    monkeypatch.setattr(cl, "not_applicable", lambda path=None: {("matlab", "cumsum_dlpack"): "no owner"})
    m = matlab_template.cross_language_m({}, [], [])
    assert "    fprintf('XLANG\\t%s\\t%s\\tNOT_APPLICABLE\\t%s\\n', 'cumsum_dlpack', 'result', 'no owner');" in m
    # undeclared, a DLPack case is a gap of the MATLAB runner (it has no form of it), never a silent host call
    monkeypatch.setattr(cl, "not_applicable", lambda path=None: {})
    del cl.GAPS[:]
    matlab_template.cross_language_m({}, [], [])
    assert any(c == "cumsum_dlpack" and "no DLPack owner" in why for c, why in cl.GAPS)
    del cl.GAPS[:]


def test_the_not_applicable_line_parses():
    p = xv.parse_runner("XLANG\tk1\tpredict\tNOT_APPLICABLE\tno DLPack owner\nXLANG_END\t1")
    assert p["lines"][("k1", "predict")] == ("not_applicable", "no DLPack owner")


def _with_omission(cols, lang="matlab"):
    """Every column's `lang` printing NOT_APPLICABLE for case k1 in place of its digests."""
    for col in cols:
        e = col["languages"][lang]
        for key in [k for k in e["digests"] if k.startswith("k1/")]:
            del e["digests"][key]
            e["forms"].pop(key, None)
            e.setdefault("not_applicable", {})[key] = "no form"
    return cols


def test_a_declared_omission_is_listed_never_agreement_and_passes():
    cols = _with_omission([_column("cpu"), _column("nvidia")])
    v = _verdict(cols, declared={("matlab", "k1"): "no form"})
    assert v["status"] == xv.PASS, v["findings"]
    assert {(o["language"], o["column"], o["case"], o["part"]) for o in v["not_applicable"]} == {
        ("matlab", c, "k1", p) for c in ("cpu", "nvidia") for p in ("state", "predict")}
    assert v["digests"]["k1/predict"] == D2  # (the nine others' digest; the omission is not one of them)


def test_more_languages_omitting_a_case_than_declared_fails():
    cols = _with_omission(_with_omission([_column("cpu"), _column("nvidia")]), "julia")
    v = _verdict(cols, declared={("matlab", "k1"): "no form"})
    assert v["status"] == xv.FAIL
    assert any(f.startswith("julia on cpu: k1/predict NOT APPLICABLE") and "declares no omission" in f
               for f in v["findings"]), v["findings"]
    assert not any(f.startswith("matlab") for f in v["findings"])


def test_a_case_every_language_omits_fails():
    cols = [_column("cpu")]
    for lang in xv.LANGUAGES:
        _with_omission(cols, lang)
    v = _verdict(cols, claimed=("cpu",), declared={(lang, "k1"): "no form" for lang in xv.LANGUAGES})
    assert v["status"] == xv.FAIL and "case k1 is omitted by every language that ran it: no digest answers it" in \
        v["findings"]


def test_a_dlpack_case_answers_its_targets_digests():
    digests = {"k1/state": D1, "k1/predict": D2, "f1/y": D1, "f1_dlpack/y": D1}
    v = xv.verdict([_column("cpu", digests)], ["cpu"], ["k1", "f1", "f1_dlpack"], "c" * 40, "s" * 64,
                   restates={"f1_dlpack": "f1"})
    assert v["status"] == xv.PASS, v["findings"]
    digests["f1_dlpack/y"] = D2
    v = xv.verdict([_column("cpu", digests)], ["cpu"], ["k1", "f1", "f1_dlpack"], "c" * 40, "s" * 64,
                   restates={"f1_dlpack": "f1"})
    assert v["status"] == xv.FAIL
    assert any(f.startswith("f1_dlpack/y differs from f1's") for f in v["findings"]), v["findings"]
