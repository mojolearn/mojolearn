"""tools/admit_public_references.py: the public tape / endpoint references, admitted fail closed at identity-admit;
tools/wheel_table_repack.py accepts only data in the two generated modules."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import wheel_table_repack as W  # noqa: E402

TOOL = ROOT / "tools" / "admit_public_references.py"
PKG = ROOT / "bindings" / "mojolearn"


def tree(tmp_path):
    """A tree holding just the verifier modules the admission loads (a copy: the tool writes into it)."""
    dst = tmp_path / "tree" / "bindings" / "mojolearn"
    dst.mkdir(parents=True)
    for f in list(PKG.glob("_verify*.py")) + list(PKG.glob("_verification*.py")):
        shutil.copy2(f, dst / f.name)
    return tmp_path / "tree"


def shipped_tape():
    """The shipped tape witnesses, with the fingerprints of the current fixtures (their bits are equal on all three)."""
    code = ("import sys, json; sys.path.insert(0, %r); import admit_public_references as P; "
            "light, _, _ = P.tree_modules(%r); "
            "import importlib; d = importlib.import_module('mojolearn._verification_light_reference').DATA; "
            "fp = {n: light.case_fingerprint(getattr(light, n)) for n in light.EXPECTED_CASES}; "
            "[w.__setitem__('case_sources', fp) for w in d['witnesses'].values()]; print(json.dumps(d))"
            % (str(ROOT / "tools"), str(ROOT)))
    return json.loads(subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                                     check=True).stdout)


def put(root, column, name, report):
    d = root / "public-references" / column
    d.mkdir(parents=True, exist_ok=True)
    (d / (name + ".json")).write_text(json.dumps(report))


def run(t, *roots):
    argv = [sys.executable, "-I", str(TOOL), "--tree", str(t)]
    for r in roots:
        argv += ["--from", str(r)]
    return subprocess.run(argv, capture_output=True, text=True)


def test_nothing_captured_is_owed_and_writes_nothing(tmp_path):
    t = tree(tmp_path)
    before = (t / "bindings/mojolearn/_verification_light_reference.py").read_bytes()
    (tmp_path / "caps").mkdir()
    p = run(t, tmp_path / "caps")
    assert p.returncode == 3, p.stderr
    assert "ADMIT-PUBLIC-OWED tape" in p.stdout and "ADMIT-PUBLIC-OWED endpoints" in p.stdout
    assert (t / "bindings/mojolearn/_verification_light_reference.py").read_bytes() == before


def test_stale_fixtures_are_refused(tmp_path):
    t = tree(tmp_path)
    import importlib.util
    spec = importlib.util.spec_from_file_location("ref", PKG / "_verification_light_reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    caps = tmp_path / "caps"
    for column, vendor in (("apple", "metal"), ("nvidia", "cuda"), ("amd", "hip")):
        put(caps, column, "tape", ref.DATA["witnesses"][vendor])
    p = run(t, caps)
    assert p.returncode == 1 and "fixture source is stale" in p.stderr


def test_three_equal_witnesses_are_admitted_and_a_differing_cpu_side_refused(tmp_path):
    data = shipped_tape()
    t = tree(tmp_path)
    caps = tmp_path / "caps"
    for column, vendor in (("apple", "metal"), ("nvidia", "cuda"), ("amd", "hip")):
        put(caps, column, "tape", data["witnesses"][vendor])
    put(caps, "nvidia", "tape-cpu", data["witnesses"]["metal"])
    p = run(t, caps)
    assert p.returncode == 3, p.stderr   # the endpoints are still owed
    assert "bindings/mojolearn/_verification_light_reference.py" in p.stdout
    written = (t / "bindings/mojolearn/_verification_light_reference.py").read_bytes()
    assert W.reference_module_data("mojolearn/_verification_light_reference.py", written)["witnesses"]
    # one bit moved on the CPU side: refused, nothing written
    bad = json.loads(json.dumps(data["witnesses"]["metal"]))
    case = next(iter(bad["cases"].values()))
    out = case["outputs"][0]
    raw = bytearray(bytes.fromhex(out["bytes_hex"]))
    raw[0] ^= 1
    out["bytes_hex"] = raw.hex()
    import hashlib
    out["sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
    put(caps, "amd", "tape-cpu", bad)
    t2 = tree(tmp_path / "second")
    before = (t2 / "bindings/mojolearn/_verification_light_reference.py").read_bytes()
    p = run(t2, caps)
    assert p.returncode == 1 and "CPU side" in p.stderr
    assert (t2 / "bindings/mojolearn/_verification_light_reference.py").read_bytes() == before


def test_repack_takes_only_data_modules():
    for name in W.REFERENCE_MODULES:
        assert isinstance(W.reference_module_data(name, (ROOT / "bindings" / name).read_bytes()), dict)
    with pytest.raises(W.RepackError):
        W.reference_module_data(W.REFERENCE_MODULES[0], b"import os\nDATA = {}\n")
    with pytest.raises(W.RepackError):
        W.reference_module_data(W.REFERENCE_MODULES[0], b"DATA = {}\nprint('x')\n")


# THE K-MEANS CARD (lane verify-ships, 2026-12-02): admitted from the apple, nvidia and amd captures, fail closed.
CARD = "bindings/mojolearn/reference_cards/kmeans.identical.fp32.v1.card"


def card_tree(tmp_path):
    t = tree(tmp_path)
    (t / "tools").mkdir()
    shutil.copy2(ROOT / "tools" / "identity_trace_diff.py", t / "tools")
    (t / CARD).parent.mkdir(parents=True)
    shutil.copy2(ROOT / CARD, t / CARD)
    return t


def card(device, hashes=("a" * 16, "b" * 16), commit="c" * 40, mode="identical"):
    head = ["# profile: kmeans.identical.fp32.v1", "# produced-at: 2026-12-02T00:00:00Z", "# commit: " + commit,
            "# numeric-mode: " + mode, "# host: box", "# device: " + device, "# mojolearn-version: 9.9.9"]
    body = ["%d\tstage%d\tf32\t4\t%s" % (i, i, h) for i, h in enumerate(hashes)]
    return dict(format="mojolearn.reference-card-capture.v1", rc=0, text="\n".join(head + body) + "\n")


def test_three_agreeing_cards_replace_the_placeholder(tmp_path):
    t = card_tree(tmp_path)
    caps = tmp_path / "caps"
    for column in ("apple", "nvidia", "amd"):
        put(caps, column, "card", card(column))
    p = run(t, caps)
    assert p.returncode == 3, p.stderr                    # the tape and the endpoints are still owed
    assert CARD in p.stdout
    text = (t / CARD).read_text()
    assert "FILL-IN" not in text and text.count("# confirmed-result: IDENTICAL over 2 stages") == 2


def test_a_missing_disagreeing_or_placeholder_card_is_refused(tmp_path):
    t = card_tree(tmp_path)
    before = (t / CARD).read_bytes()
    caps = tmp_path / "caps"
    put(caps, "apple", "card", card("apple"))
    put(caps, "nvidia", "card", card("nvidia"))
    p = run(t, caps)
    assert p.returncode == 3 and "ADMIT-PUBLIC-OWED card: no capture of the amd column" in p.stdout
    put(caps, "amd", "card", card("amd", hashes=("a" * 16, "c" * 16)))
    p = run(t, caps)
    assert p.returncode == 1 and "not IDENTICAL to the apple card" in p.stderr
    put(caps, "amd", "card", dict(card("amd"), text=card("amd")["text"] + "# provenance: FILL-IN\n"))
    p = run(t, caps)
    assert p.returncode == 1 and "placeholder token" in p.stderr
    put(caps, "amd", "card", card("amd", commit="d" * 40))
    p = run(t, caps)
    assert p.returncode == 1 and "commit lines differ" in p.stderr
    assert (t / CARD).read_bytes() == before
