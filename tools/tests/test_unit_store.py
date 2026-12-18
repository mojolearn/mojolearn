"""Tool tests for tools/ops/unit_store.py: the built C library units kept by key and shared by every box and pod.

No compiler runs. A column's keys are given (unit_store.Keys over made-up build keys and seams), the build is a stub that
writes each library it is asked for and its units.json row as capi_split.py build does, and the stores are a directory
(unit_store.DirStore) and R2 through a URL map whose file:// URLs reach a directory standing in for the bucket (as the
program cache's tests do, tools/tests/test_native_testsuite_cache.py), promoted by bincache.py's own promote.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bincache  # noqa: E402
import capi_split  # noqa: E402
import check_overlay  # noqa: E402
import unit_store as us  # noqa: E402

TARGET, MODE = "sm_89", "identical"
FLAGS = ["--target-cpu", "x86-64-v3", "--target-accelerator", "sm_89", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"]
#: the verify keys the checkout's guard expects (check_overlay.library_keys_problem `expected`)
VERIFY = {"alpha": "1" * 64, "beta": "2" * 64}


#: the box a library is linked on (unit_store.system_fields), fixed so the tests do not read the machine they run on
SYSTEM = {"os": {"id": "ubuntu", "version_id": "22.04", "glibc": "glibc 2.35", "machine": "x86_64",
                 "ld": "GNU ld (GNU Binutils for Ubuntu) 2.38", "cc": "cc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"},
          "apple": {}, "build_env": {}}


def _keys(build=None, seams=None, system=None) -> us.Keys:
    return us.Keys(TARGET, MODE, build or {"front": "a" * 64, "alpha": "b" * 64, "beta": "c" * 64},
                   seams or {"alpha": "seam-alpha", "beta": "seam-beta"}, FLAGS, system or SYSTEM)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Build:
    """capi_build.sh --split stubbed: writes each library of the plan (its bytes name the build and the library) and,
    for a unit that passed, its units.json row; the front's seams, and its sha256 when it passed, when it builds the
    front (capi_split.py build). `failed`: the libraries whose compile or checks fail (their file written, no row, no
    sha256; the build returns 1). `fail`: the build returns 1 before writing anything (a build that stops early)."""

    def __init__(self, keys: us.Keys, out: Path, tag: bytes = b"built", fail: bool = False, failed=()):
        self.keys, self.out, self.tag, self.fail, self.failed, self.calls = keys, out, tag, fail, set(failed), []

    def __call__(self, cmd, env, plan):
        self.calls.append((list(cmd), plan))
        if self.fail:
            return 1
        self.out.mkdir(parents=True, exist_ok=True)
        names = self.keys.names if plan == "all" else plan.split(",")
        rows, fronts = us.read_units(self.out)
        front = us.front_file(TARGET, MODE)
        for n in names:
            p = self.out / self.keys.fields[n]["file"]
            p.write_bytes(b"\x7fELF " + self.tag + b" " + n.encode() + b" RUNPATH=/root/builder/.pixi/envs/default/lib")
            rows = [r for r in rows if not (r.get("front") == front and r.get("unit") == n)]
            if n == "front":
                fronts[front] = {"seams": dict(self.keys.seams)}
                if n not in self.failed:
                    fronts[front]["sha256"] = _sha(p)
                continue
            if n in self.failed:
                continue
            rows.append({"unit": n, "file": p.name, "front": front, "sha256": _sha(p), "seam": self.keys.seams[n],
                         "families": [], "family_names": [], "tables": [], "other_exports": 0})
        us.write_units(self.out, rows, fronts)
        return 1 if self.failed & set(names) else 0


class Hooks:
    """finish_directory, write_unit_keys and the RUNPATH repoint stubbed and recorded."""

    def __init__(self):
        self.finished, self.recorded, self.repointed = 0, 0, []

    def finish(self, out_dir, target, mode, repo, env):
        self.finished += 1
        return 0

    def record(self, out_dir, keys, repo, env):
        # the record capi_split.py keys writes, from the units present (unit_store.write_unit_keys asks the same)
        _ok, why = us.present_libraries(out_dir, keys, keys.names)
        assert not why, why
        self.recorded += 1
        stem = us.front_file(TARGET, MODE).split(".")[0]
        (Path(out_dir) / f"{stem}.unit-keys.json").write_text(json.dumps(
            {"target": TARGET, "mode": MODE, "units": {u: {"key": k} for u, k in VERIFY.items()}}))
        return 0

    def repoint(self, directory, repo):
        # check_tiers.repoint_runtime's effect: the runtime directory in each library names this checkout's
        names = sorted(p.name for p in Path(directory).iterdir())
        self.repointed.append(names)
        for p in Path(directory).iterdir():
            p.write_bytes(p.read_bytes().replace(b"/root/builder/", b"/root/this-checkout/"))


def _assemble(out: Path, stores, keys=None, build=None, hooks=None, **kw):
    keys = keys or _keys()
    hooks = hooks or Hooks()
    build = build or Build(keys, out)
    rc = us.assemble(TARGET, MODE, out, stores=stores, keys=keys, run=build, finish=hooks.finish, record=hooks.record,
                     repoint=hooks.repoint, workers=4, **kw)
    return rc, build, hooks


def _stored(root: Path) -> list[str]:
    return sorted(p.parent.relative_to(root).as_posix() for p in root.rglob("meta.json"))


def test_a_green_build_is_put_and_a_second_box_fetches_every_library_and_builds_nothing(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    rc, build, _ = _assemble(tmp_path / "a", [store], keys)
    assert rc == 0 and [plan for _cmd, plan in build.calls] == ["all"]  # nothing stored: the whole build, as before
    assert "--units" not in " ".join(build.calls[0][0]) and "--no-generate" in build.calls[0][0]
    assert _stored(tmp_path / "store") == sorted(f"{TARGET}/{MODE}/{n}/{keys.key[n]}" for n in keys.names)
    # the second box: every library a hit, no compile; the directory's steps and its key record are its own
    out = tmp_path / "b"
    rc, build_b, hooks = _assemble(out, [store], keys)
    assert rc == 0 and build_b.calls == [] and hooks.finished == 1 and hooks.recorded == 1
    front = us.front_file(TARGET, MODE)
    assert check_overlay.library_keys_problem(out, front, TARGET, MODE, VERIFY) == ""
    rows, fronts = us.read_units(out)
    assert fronts[front] == {"seams": keys.seams, "sha256": _sha(out / front)}  # the placed front's bytes
    for r in rows:
        assert r["sha256"] == _sha(out / r["file"]) and r["seam"] == keys.seams[r["unit"]]
    assert sorted(r["unit"] for r in rows) == ["alpha", "beta"]
    # nothing fetched is put back (it is the store's own library, repointed)
    assert all(v == ["fetched"] for v in us.put([store], keys, out, keys.names).values())


def test_the_runpath_of_every_fetched_library_is_repointed_before_it_is_placed_and_the_store_keeps_its_bytes(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    built = {n: (tmp_path / "a" / keys.fields[n]["file"]).read_bytes() for n in keys.names}
    rc, _build, hooks = _assemble(tmp_path / "b", [store], keys)
    assert rc == 0
    # one repoint, over a directory holding the fetched files and nothing else
    assert hooks.repointed == [sorted(keys.fields[n]["file"] for n in keys.names)]
    for n in keys.names:
        placed = (tmp_path / "b" / keys.fields[n]["file"]).read_bytes()
        assert b"/root/this-checkout/" in placed and placed == built[n].replace(b"/root/builder/", b"/root/this-checkout/")
        stored = store.home(keys.key[n], keys.fields[n]) / keys.fields[n]["file"]
        assert stored.read_bytes() == built[n]  # the store's bytes are never changed by a repoint (a copy, not a link)


def test_the_default_repoint_is_check_tiers_repoint_runtime(tmp_path, monkeypatch):
    import check_tiers
    seen = []
    monkeypatch.setattr(check_tiers, "repoint_runtime", lambda d, repo: seen.append((sorted(p.name for p in Path(d).iterdir()), repo)))
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    hits = us.fetch([store], keys, keys.names, tmp_path / "b", ROOT, None, 2)
    assert sorted(hits) == sorted(keys.names) and seen == [(sorted(keys.fields[n]["file"] for n in keys.names), ROOT)]


def test_only_a_miss_is_built_beside_the_fetched_libraries_and_then_put(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    shutil.rmtree(store.home(keys.key["beta"], keys.fields["beta"]))  # beta's key is not stored
    out = tmp_path / "b"
    rc, build, hooks = _assemble(out, [store], keys)
    assert rc == 0 and [plan for _cmd, plan in build.calls] == ["beta"]
    cmd = build.calls[0][0]
    assert cmd[cmd.index("--split-args") + 1] == "--units beta" and "--no-generate" in cmd
    assert hooks.finished == 0 and hooks.recorded == 1  # capi_build.sh writes no record for a build of chosen units
    assert check_overlay.library_keys_problem(out, us.front_file(TARGET, MODE), TARGET, MODE, VERIFY) == ""
    assert (store.home(keys.key["beta"], keys.fields["beta"]) / "meta.json").is_file()  # the miss, built, is put
    # the fetched front's seams are this tree's, so capi_split.py build judges the fetched units beside it as kept rows
    rows, fronts = us.read_units(out)
    kept, problems = capi_split.judge_kept_rows(rows, us.front_file(TARGET, MODE), True, {"beta": None},
                                                fronts[us.front_file(TARGET, MODE)]["seams"],
                                                lambda name: _sha(out / name) if (out / name).is_file() else None)
    assert problems == [] and sorted(r["unit"] for r in kept) == ["alpha"]


def test_a_failed_build_puts_what_it_built_and_passed_and_nothing_else(tmp_path):
    # A RED BUILD KEEPS WHAT BUILT (module note WHAT IS STORED; check cpc1-0027 stored none of the 25 units that built)
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    rc, build, _ = _assemble(tmp_path / "a", [store], keys, build=Build(keys, tmp_path / "a", failed=("beta",)))
    assert rc == 1 and build.calls
    assert _stored(tmp_path / "store") == sorted(f"{TARGET}/{MODE}/{n}/{keys.key[n]}" for n in ("front", "alpha"))
    # a failing front is not put by bytes alone: only a front whose sha256 a passing build recorded
    store2 = us.DirStore(tmp_path / "store2")
    rc, _b, _h = _assemble(tmp_path / "f", [store2], keys, build=Build(keys, tmp_path / "f", failed=("front",)))
    assert rc == 1 and _stored(tmp_path / "store2") == sorted(f"{TARGET}/{MODE}/{n}/{keys.key[n]}"
                                                              for n in ("alpha", "beta"))
    # a build that stops before it writes anything puts nothing, and the old bytes of what it was to build are gone
    # (never taken for the new key's)
    moved = _keys(build={"front": "a" * 64, "alpha": "d" * 64, "beta": "c" * 64})
    store3 = us.DirStore(tmp_path / "store3")
    rc, build, _ = _assemble(tmp_path / "a", [store3], moved, build=Build(moved, tmp_path / "a", fail=True))
    assert rc == 1 and [plan for _c, plan in build.calls] == ["all"] and _stored(tmp_path / "store3") == []
    assert not (tmp_path / "a" / keys.fields["alpha"]["file"]).exists()
    # and a unit whose file is not the bytes its row recorded is never put
    rc, _b, _h = _assemble(tmp_path / "c", [store], keys)
    assert rc == 0
    shutil.rmtree(tmp_path / "store")
    (tmp_path / "c" / keys.fields["alpha"]["file"]).write_bytes(b"changed after the build")
    (tmp_path / "c" / us.FETCHED).unlink(missing_ok=True)
    said = us.put([us.DirStore(tmp_path / "store")], keys, tmp_path / "c", keys.names)
    assert "alpha" not in said and sorted(said) == ["beta", "front"]


def test_a_library_to_build_loses_its_record_with_its_file_so_old_bytes_written_again_are_never_taken(tmp_path):
    # drop_libraries (module note WHAT IS STORED): a compile that writes the very bytes of before and a build that then
    # stops before capi_split.py records anything must not leave the old row or the old front sha256 to vouch for them
    keys = _keys()
    out = tmp_path / "a"
    rc, _b, _h = _assemble(out, [us.DirStore(tmp_path / "store")], keys)
    assert rc == 0
    old = {n: (out / keys.fields[n]["file"]).read_bytes() for n in keys.names}
    moved = _keys(build={"front": "e" * 64, "alpha": "d" * 64, "beta": "c" * 64})

    def again(cmd, env, plan):
        for n in ("front", "alpha"):
            (out / moved.fields[n]["file"]).write_bytes(old[n])
        return 1
    store2 = us.DirStore(tmp_path / "store2")
    rc, _b, _h = _assemble(out, [store2], moved, build=again)
    assert rc == 1 and _stored(tmp_path / "store2") == []
    rows, fronts = us.read_units(out)
    assert rows == [] and "sha256" not in fronts[us.front_file(TARGET, MODE)]
    assert fronts[us.front_file(TARGET, MODE)]["seams"] == keys.seams  # the seams stay (capi_split.py THE SEAMS)


def test_the_same_key_with_other_bytes_is_refused_loudly_and_the_stored_library_kept(tmp_path, capsys):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    home = store.home(keys.key["alpha"], keys.fields["alpha"])
    before = (home / keys.fields["alpha"]["file"]).read_bytes()
    # another box builds alpha under the same key and gets other bytes
    other = tmp_path / "other"
    Build(keys, other, tag=b"another-compile")(["stub"], {}, "all")
    said = us.put([store], keys, other, ["alpha"])
    assert said["alpha"][0].startswith("dir conflict: BINCACHE CONFLICT key=" + keys.key["alpha"])
    assert "UNIT STORE CONFLICT" in capsys.readouterr().out
    assert (home / keys.fields["alpha"]["file"]).read_bytes() == before
    # the same bytes again: nothing to do
    assert us.put([store], keys, tmp_path / "a", ["alpha"])["alpha"] == ["dir same"]


def test_a_damaged_or_foreign_entry_is_a_miss_and_is_built(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    home = store.home(keys.key["alpha"], keys.fields["alpha"])
    (home / keys.fields["alpha"]["file"]).write_bytes(b"damaged")  # its meta.json sha256 no longer holds
    verdict, _ = store.get(keys.key["alpha"], keys.fields["alpha"], tmp_path / "probe")
    assert verdict.startswith("refused: sha256 mismatch") and "is removed" in verdict
    # the damaged entry is removed where it is found (it was refused at every fetch, and what was built in its place
    # was refused by `put` as a conflict with the damaged entry's record, or read as the same and the damage kept)
    assert not home.exists() and not list(home.parent.glob(".damaged.*"))
    rc, build, _ = _assemble(tmp_path / "b", [store], keys)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["alpha"]
    # what was built in its place is stored: the next job fetches every library and compiles nothing
    meta = json.loads((home / "meta.json").read_text())
    assert meta["files"][keys.fields["alpha"]["file"]] == _sha(home / keys.fields["alpha"]["file"])
    rc, build, _ = _assemble(tmp_path / "c", [store], keys)
    assert rc == 0 and build.calls == []
    # an entry with a wrong sha256 in its record, one with a file missing and one whose meta.json does not read
    beta = store.home(keys.key["beta"], keys.fields["beta"])
    meta = json.loads((beta / "meta.json").read_text())
    meta["files"][keys.fields["beta"]["file"]] = "0" * 64
    (beta / "meta.json").write_text(json.dumps(meta))
    assert store.get(keys.key["beta"], keys.fields["beta"], tmp_path / "probe2")[0].startswith("refused: sha256 mismatch")
    assert not beta.exists() and not any((tmp_path / "probe2").glob("libmojolearn_*"))
    front = store.home(keys.key["front"], keys.fields["front"])
    (front / us.RECORD).unlink()
    assert store.get(keys.key["front"], keys.fields["front"], tmp_path / "probe3")[0].startswith("refused: no record.json")
    rc, build, _ = _assemble(tmp_path / "d", [store], keys)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["front,beta"]
    (front / "meta.json").write_text("{ not json")
    assert "does not read" in store.get(keys.key["front"], keys.fields["front"], tmp_path / "probe4")[0]
    assert not front.exists()
    # an entry that was never there is a plain miss, and nothing is removed for it
    assert store.get(keys.key["front"], keys.fields["front"], tmp_path / "probe5") == ("miss", 0)
    rc, build, _ = _assemble(tmp_path / "e", [store], keys)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["front"] and len(_stored(tmp_path / "store")) == 3
    # a stored unit whose seam with the front is not this tree's is refused by its record
    moved = _keys(seams={"alpha": "seam-alpha", "beta": "another seam"})
    assert us.record_problem("beta", moved, store.home(keys.key["beta"], keys.fields["beta"]))[0] == \
        "its seam with the front is not this tree's"


def _lib_map(path: Path, r2: Path, gets=(), leg="job1", slots=4) -> Path:
    lines = ["#partition\tsplit/linux-x86_64", "#image\tnvidia_central:test", "#leg\t" + leg, "#namespace\tlib"]
    lines += [f"get\t{k}\tfile://{r2}/libstore/v1/split/linux-x86_64/{k}.tar.gz" for k in gets]
    lines += [f"put\t{i:03d}\tfile://{r2}/libstore/inbox/{leg}/{i:03d}.tar.gz" for i in range(slots)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


class _Bucket:
    """bincache.R2Store's three methods over a directory (the promote transport)."""

    def __init__(self, root: Path):
        self.root = root

    def fetch(self, name, dest):
        if not (self.root / name).is_file():
            return False
        shutil.copyfile(self.root / name, dest)
        return True

    def copy(self, src, dest):
        (self.root / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / src, self.root / dest)

    def delete(self, name):
        (self.root / name).unlink()


def test_a_unit_built_on_the_cpu_box_is_fetched_by_a_pod_through_r2(tmp_path):
    r2 = tmp_path / "r2"
    r2.mkdir()
    keys = _keys()
    # the CPU box: builds and uploads into its job's inbox, recording the uploads in its results
    up = tmp_path / "box-results/lib-uploads"
    box = us.R2Map.from_env({us.URLS_VAR: str(_lib_map(tmp_path / "box-map/lib-urls.tsv", r2)), us.UPLOADS_VAR: str(up)})
    rc, _b, _h = _assemble(tmp_path / "box", [box], keys)
    assert rc == 0 and len((up / "uploads.tsv").read_text().splitlines()) == 3
    # the Mac: promote re-derives each key from the recorded fields and moves the archive to its content address
    assert bincache.cmd_promote(["--namespace", "lib", str(up)], store=_Bucket(r2)) == 0
    for n in keys.names:
        assert (r2 / f"libstore/v1/split/linux-x86_64/{keys.key[n]}.tar.gz").is_file()
    # the pod: a map listing them; its own directory level is filled as it fetches
    pod_map = _lib_map(tmp_path / "pod-map/lib-urls.tsv", r2, gets=keys.key.values(), leg="job2")
    pod = us.R2Map.from_env({us.URLS_VAR: str(pod_map), "MOJOLEARN_RESULTS_DIR": str(tmp_path / "pod-results")})
    local = us.DirStore(tmp_path / "pod-dir")
    rc, build, hooks = _assemble(tmp_path / "pod", [local, pod], keys)
    assert rc == 0 and build.calls == [] and hooks.recorded == 1
    assert len(_stored(tmp_path / "pod-dir")) == 3
    for n in keys.names:
        assert (tmp_path / "pod" / keys.fields[n]["file"]).read_bytes() == \
            (tmp_path / "box" / keys.fields[n]["file"]).read_bytes().replace(b"/root/builder/", b"/root/this-checkout/")
    # a key the map lists is not uploaded again
    other = tmp_path / "other"
    Build(keys, other, tag=b"another")(["stub"], {}, "all")
    assert us.put([pod], keys, other, ["alpha"])["alpha"] == ["r2 present"]


def test_r2_refuses_an_archive_of_other_fields_and_promote_refuses_other_bytes_under_a_stored_key(tmp_path, capsys):
    r2 = tmp_path / "r2"
    r2.mkdir()
    keys = _keys()
    up = tmp_path / "res/lib-uploads"
    box = us.R2Map.from_env({us.URLS_VAR: str(_lib_map(tmp_path / "m1/lib-urls.tsv", r2)), us.UPLOADS_VAR: str(up)})
    _assemble(tmp_path / "box", [box], keys)
    assert bincache.cmd_promote(["--namespace", "lib", str(up)], store=_Bucket(r2)) == 0
    # an object stored under alpha's address that holds beta's manifest: refused, alpha is built
    obj = r2 / "libstore/v1/split/linux-x86_64"
    shutil.copyfile(obj / f"{keys.key['beta']}.tar.gz", obj / f"{keys.key['alpha']}.tar.gz")
    pod = us.R2Map.from_env({us.URLS_VAR: str(_lib_map(tmp_path / "m2/lib-urls.tsv", r2, gets=keys.key.values(),
                                                        leg="job2"))})
    rc, build, _ = _assemble(tmp_path / "pod", [pod], keys)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["alpha"]
    # another job built front with other bytes at the same time and uploaded it before the map listed it
    up2 = tmp_path / "res2/lib-uploads"
    late = us.R2Map.from_env({us.URLS_VAR: str(_lib_map(tmp_path / "m3/lib-urls.tsv", r2, leg="job3")),
                              us.UPLOADS_VAR: str(up2)})
    other = tmp_path / "other"
    Build(keys, other, tag=b"another-compile")(["stub"], {}, "all")
    assert us.put([late], keys, other, ["front"])["front"][0].startswith("r2 uploaded")
    before = (obj / f"{keys.key['front']}.tar.gz").read_bytes()
    assert bincache.cmd_promote(["--namespace", "lib", str(up2)], store=_Bucket(r2)) == 4
    assert "BINCACHE CONFLICT key=" + keys.key["front"] in capsys.readouterr().out
    assert (obj / f"{keys.key['front']}.tar.gz").read_bytes() == before


def test_with_no_store_the_build_is_exactly_the_capi_build_line_it_replaced(tmp_path):
    calls = []
    run = lambda cmd, env, plan: calls.append((cmd, plan)) or 0  # noqa: E731
    out = tmp_path / "lib"
    assert us.assemble(TARGET, MODE, out, stores=[], run=run) == 0
    assert calls == [(["bash", "tools/ops/capi_build.sh", "--target", TARGET, "--mode", MODE, "--split", "--out-dir",
                       str(out.resolve())], "all")]
    calls.clear()
    assert us.assemble("host", MODE, out, stores=[], run=run, wanted=["front", "alpha"], prefix=("pixi", "run")) == 0
    assert calls == [(["pixi", "run", "bash", "tools/ops/capi_build.sh", "--target", "host", "--mode", MODE, "--split",
                       "--out-dir", str(out.resolve()), "--split-args", "--units front,alpha"], "front,alpha")]
    # the caller ran the generators (check_tiers.py lib, before its one key computation): not again
    calls.clear()
    out.mkdir(parents=True, exist_ok=True)
    old = out / us.library_file("alpha", "host", MODE)
    old.write_bytes(b"an older alpha")
    keep = out / us.library_file("beta", "host", MODE)
    keep.write_bytes(b"beta, not built now")
    assert us.assemble("host", MODE, out, stores=[], run=run, wanted=["alpha"], generated=True) == 0
    assert calls == [(["bash", "tools/ops/capi_build.sh", "--target", "host", "--mode", MODE, "--split", "--out-dir",
                       str(out.resolve()), "--no-generate", "--split-args", "--units alpha"], "alpha")]
    # what is built is removed first (module note WHAT IS STORED), nothing else
    assert not old.exists() and keep.read_bytes() == b"beta, not built now"


def test_a_fault_build_uses_no_store_and_the_stores_come_in_order(tmp_path):
    env = {us.DIR_VAR: str(tmp_path / "d")}
    assert [s.where for s in us.stores_from_env(env)] == ["dir"]
    assert us.stores_from_env(dict(env, MOJOLEARN_HOST_SABOTAGE="1")) == []
    m = _lib_map(tmp_path / "m/lib-urls.tsv", tmp_path / "r2")
    assert [s.where for s in us.stores_from_env(dict(env, **{us.URLS_VAR: str(m)}))] == ["dir", "r2"]
    # a map of another namespace is not used
    (tmp_path / "ts.tsv").write_text(m.read_text().replace("#namespace\tlib", "#namespace\tts"))
    assert us.R2Map.from_env({us.URLS_VAR: str(tmp_path / "ts.tsv")}) is None


def test_the_store_key_reads_an_unset_compile_jobs_as_the_builds_default_and_keeps_the_c_compiler(monkeypatch):
    # audit w101a-unit-store: the lane left the C compiler out of the store key; `mojo build` links every unit with the
    # box's system linker, so the compiler stays in, as in the library build key
    # (2026-12-15: the rule is capi_split.KEY_ENV_DEFAULTS, read by every library build key; unit_store.store_common,
    # which set and restored the variable around the call for the store key only, is removed)
    import core_reach
    monkeypatch.delenv("MOJOLEARN_COMPILE_JOBS", raising=False)
    monkeypatch.setattr(capi_split, "_cc_identity", lambda: "cc (Ubuntu 11.4.0) 11.4.0")
    unset = core_reach.build_common(TARGET, MODE, FLAGS)
    assert "MOJOLEARN_COMPILE_JOBS" not in __import__("os").environ  # read, never set
    monkeypatch.setenv("MOJOLEARN_COMPILE_JOBS", "1")
    assert core_reach.build_common(TARGET, MODE, FLAGS) == unset
    monkeypatch.setattr(capi_split, "_cc_identity", lambda: "cc (Ubuntu 13.2.0) 13.2.0")
    assert core_reach.build_common(TARGET, MODE, FLAGS) != unset
    monkeypatch.setattr(capi_split, "_cc_identity", lambda: "cc (Ubuntu 11.4.0) 11.4.0")
    monkeypatch.setenv("MOJOLEARN_COMPILE_JOBS", "4")
    assert core_reach.build_common(TARGET, MODE, FLAGS) != unset
    assert not hasattr(us, "store_common") and not hasattr(us, "ENV_DEFAULTS")
    # and the key moves with the library build key, the target and the flags
    a, b = _keys(), _keys(build={"front": "a" * 64, "alpha": "e" * 64, "beta": "c" * 64})
    assert a.key["front"] == b.key["front"] and a.key["alpha"] != b.key["alpha"]
    assert us.Keys("sm_80", MODE, a.build, a.seams, FLAGS, SYSTEM).key["front"] != a.key["front"]


def test_a_library_linked_on_another_box_is_a_miss_and_is_built(tmp_path):
    # audit w101a-unit-store: the box's OS, glibc, linker, C compiler and MOJO_/MODULAR_ build environment are in the
    # store key (unit_store.system_fields); a unit linked on another image is never fetched
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    for field, value in (("ld", "GNU ld (GNU Binutils for Ubuntu) 2.42"), ("glibc", "glibc 2.39"),
                         ("cc", "cc (Ubuntu 13.2.0-23ubuntu4) 13.2.0")):
        other = _keys(system=dict(SYSTEM, os=dict(SYSTEM["os"], **{field: value})))
        assert all(other.key[n] != keys.key[n] for n in keys.names), field
    other = _keys(system=dict(SYSTEM, build_env={"MODULAR_MOJO_MAX_DRIVER_PATH": "/x"}))
    assert other.key["front"] != keys.key["front"]
    other = _keys(system=dict(SYSTEM, os=dict(SYSTEM["os"], ld="GNU ld (GNU Binutils for Ubuntu) 2.42")))
    rc, build, _ = _assemble(tmp_path / "b", [store], other)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["all"]
    # the default fields are this box's own (bincache.os_fields, the program cache's ts_build_env)
    import native_testsuite_cache
    got = us.system_fields({"MODULAR_X": "1", "MOJOLEARN_RESULTS_DIR": "/r", "MODULAR_NVPTX_COMPILER_PATH": "/p"})
    assert got["os"] == bincache.os_fields() and got["build_env"] == {"MODULAR_X": "1"}
    # a stage variable that changes bytes and is not in capi_split.KEY_ENV (the fatbin flags) is keyed too
    assert got["stage_env"] == {"MOJOLEARN_FATBIN_FLAGS": "-"}
    assert us.system_fields({"MOJOLEARN_FATBIN_FLAGS": "--compress-all --compress-mode=size"})["stage_env"] == \
        {"MOJOLEARN_FATBIN_FLAGS": "--compress-all --compress-mode=size"}
    assert got["build_env"] == native_testsuite_cache.ts_build_env({"MODULAR_X": "1", "MODULAR_NVPTX_COMPILER_PATH": "/p"})


def test_a_fetched_library_whose_runpath_was_not_repointed_is_a_miss_and_is_built(tmp_path):
    # audit w101a-unit-store: check_tiers.repoint_runtime names what it could not repoint (no LIEF, no runtime
    # directory, LIEF failed); the lane placed such a library anyway, naming the builder's worktree
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    hooks = Hooks()
    alpha = keys.fields["alpha"]["file"]

    def repoint(directory, repo):
        Hooks.repoint(hooks, directory, repo)
        (Path(directory) / alpha).write_bytes(b"\x7fELF built alpha RUNPATH=/root/builder/.pixi/envs/default/lib")
        return [alpha]
    hooks.repoint = repoint
    out = tmp_path / "b"
    rc, build, _ = _assemble(out, [store], keys, hooks=hooks)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["alpha"]
    assert b"/root/builder/" in (out / alpha).read_bytes() and b"built alpha" in (out / alpha).read_bytes()
    assert alpha not in us.read_fetched(out)
    for n in ("front", "beta"):
        assert b"/root/this-checkout/" in (out / keys.fields[n]["file"]).read_bytes()
    # no repoint at all (every file named): nothing is placed, everything is built
    hooks2 = Hooks()
    hooks2.repoint = lambda d, r: sorted(p.name for p in Path(d).iterdir())
    rc, build, _ = _assemble(tmp_path / "c", [store], keys, hooks=hooks2)
    assert rc == 0 and [plan for _c, plan in build.calls] == ["all"]


def test_more_split_arguments_use_no_store(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    calls = []
    run = lambda cmd, env, plan: calls.append((cmd, plan)) or 0  # noqa: E731
    out = tmp_path / "b"
    assert us.assemble(TARGET, MODE, out, stores=[store], keys=keys, run=run, split_args="--flags=-D X=1") == 0
    assert calls == [(["bash", "tools/ops/capi_build.sh", "--target", TARGET, "--mode", MODE, "--split", "--out-dir",
                       str(out.resolve()), "--split-args", "--flags=-D X=1"], "all")]
    assert not any(out.glob("libmojolearn_*"))  # nothing fetched


def test_the_laptops_schedule_arguments_keep_the_store(tmp_path):
    # (lane w504) tools/ops/apple_release_build.sh builds with `--slot --workers 1` (the laptop rule): those decide only
    # when and how many compiles run, so the store is kept and they reach the build of the misses; any other argument
    # beside them still refuses the store
    assert us.schedule_only("--slot --workers 1") and us.schedule_only("--workers=2") and us.schedule_only("--slot")
    for bad in ("", "--workers 0", "--workers", "--workers x", "--slot=1", "--slot --flags=-D X=1",
                "--slot --units alpha", "--reserve-gib 4", "'unclosed"):
        assert not us.schedule_only(bad), bad
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    shutil.rmtree(store.home(keys.key["beta"], keys.fields["beta"]))
    rc, build, _ = _assemble(tmp_path / "b", [store], keys, split_args="--slot --workers 1")
    assert rc == 0 and [plan for _cmd, plan in build.calls] == ["beta"]
    cmd = build.calls[0][0]
    assert cmd[cmd.index("--split-args") + 1] == "--units beta --slot --workers 1"
    calls = []
    run = lambda cmd, env, plan: calls.append((cmd, plan)) or 0  # noqa: E731
    out = tmp_path / "c"
    us.assemble(TARGET, MODE, out, stores=[store], keys=keys, run=run, split_args="--slot --workers 1 --flags=-D X=1")
    assert [plan for _c, plan in calls] == ["all"] and not any(out.glob("libmojolearn_*"))


def test_the_put_command_is_gone_and_the_build_step_puts():
    # (2026-12-16: no job called `unit_store.py put` any more; `assemble` puts what it compiled, check_tiers.py lib
    # calls the function)
    assert not hasattr(us, "cmd_put")
    try:
        us.main(["put", "--target", TARGET, "--mode", MODE, "--out-dir", "x"])
    except SystemExit as exc:
        assert exc.code == 2       # argparse: no such command
    else:
        raise AssertionError("unit_store.py put was accepted")


def test_the_callers_use_the_store_and_the_directory_steps_stay_in_step_with_capi_build():
    link = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    body = link[link.index("\nlink_build() {"):link.index("\n}\n", link.index("\nlink_build() {"))]
    assert 'python3 tools/ops/unit_store.py build --target "$target" --mode "$mode" --out-dir "$LNK_DIR"' in body
    tiers = (ROOT / "tools/ops/check_tiers.py").read_text()
    assert "unit_store.assemble(a.target, a.mode, store" in tiers and "unit_store.put(stores, keys, store" in tiers
    # audit w101a-unit-store: the store's KEPT libraries are put only when the library build keys judged them
    assert 'put_all=by_build or plan == "all"' in tiers and "stores_from_env(env) if by_build else []" in tiers
    assert 'by_build = built is not None and "build" in kept' in tiers
    job = (ROOT / "tools/ops/capi_release_build_job.sh").read_text()
    # 2026-12-16: the release build assembles each library from the store (fetched by key, the rest compiled and put by
    # the same step, the fetched ones audited again); the separate put of every green library after the builds went
    assert ('build=(python3 tools/ops/unit_store.py build --target "$t" --mode "$m" --out-dir "$d" --no-generate '
            '--audit-fetched)' in job and "unit_store.py put --target" not in job)
    assert 'export MOJOLEARN_UNIT_STORE="${MOJOLEARN_UNIT_STORE-$BASE/unit-store}"' in job
    central = (ROOT / "tools/nvidia_central.sh").read_text()
    assert '. "$ROOT/tools/ops/unit_store_mint.sh"' in central and 'unit_store_stage "$TMPD"' in central
    assert "MOJOLEARN_UNIT_STORE_URLS=$LSMAP" in central
    mint = (ROOT / "tools/ops/unit_store_mint.sh").read_text()
    assert "capi_release_build_job.sh|native_checks_gpu_job.sh|cpu_box_checks_job.sh" in mint
    assert "plan --namespace lib" in mint and "umask 077" in mint and "lib-urls.tsv" in mint
    assert bincache.NAMESPACES["lib"]["objects"] == "libstore/v1" and bincache.NAMESPACES["lib"]["sabotage"] is None
    assert '"promote", "--namespace", "lib"' in (ROOT / "tools/box_persist.py").read_text()
    assert any("lib-urls.tsv" in line and "echo secret" in line
               for line in (ROOT / "tools/box_persist_run.sh").read_text().splitlines())
    # finish_directory runs what capi_build.sh --split runs after the split build
    build = (ROOT / "tools/ops/capi_build.sh").read_text()
    start = build.index('if [ "$split" = 1 ]; then')
    split = build[start:build.index("    write_unit_keys split\n", start)]
    import inspect
    finish = inspect.getsource(us.finish_directory)
    for word in ("adapters/select/mojolearn_select.c", "-DMOJOLEARN_SELECT_MAIN", "host_math.py audit",
                 "capi_wheel.py columns", "libmojolearn_select.hostmath.json"):
        assert word.split(" ")[0] in split, word
    for word in ('"adapters/select/mojolearn_select.c"', '"-DMOJOLEARN_SELECT_MAIN"', '"tools/ops/host_math.py", "audit"',
                 '"tools/ops/capi_wheel.py", "columns"', '"libmojolearn_select.hostmath.json"', "build_helper"):
        assert word in finish, word


# ---- THE SAME BYTES WHETHER COMPILED OR FETCHED (lane w506; unit_store.same_bytes)

def _lief(directory, repo):
    """LIEF's rewrite as the 0.9.1 builds showed it: the whole file written again in another layout (here: a prefix),
    with the runtime directory of this checkout. A file already rewritten is the same bytes again."""
    for p in Path(directory).iterdir():
        body = p.read_bytes().replace(b"/root/builder/", b"/root/this-checkout/")
        p.write_bytes(body if body.startswith(b"LIEF:") else b"LIEF:" + body)


class Ship:
    """The seams of a directory that ships: the audit and the columns.json writer recorded."""

    def __init__(self, audit_rc=0):
        self.audited, self.columns, self.audit_rc = [], 0, audit_rc

    def audit(self, out_dir, target, mode, files, flags):
        self.audited.append(sorted(files))
        return self.audit_rc

    def write_columns(self, out_dir, repo, env):
        self.columns += 1
        return 0


def _ship(out, stores, keys, ship, hooks=None, canonical=_lief, **kw):
    hooks = hooks or Hooks()
    hooks.repoint = _lief   # a fetch rewrites the file as LIEF does
    return _assemble(out, stores, keys, hooks=hooks, audit_fetched=True, audit=ship.audit, canonical=canonical,
                     columns=ship.write_columns, **kw)


def test_a_library_compiled_in_a_shipping_directory_ships_the_bytes_a_later_fetch_ships(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    a, b = tmp_path / "a", tmp_path / "b"
    ship_a, ship_b = Ship(), Ship()
    rc, build_a, hooks_a = _ship(a, [store], keys, ship_a)
    assert rc == 0 and [plan for _cmd, plan in build_a.calls] == ["all"]
    rc, build_b, _ = _ship(b, [store], keys, ship_b)
    assert rc == 0 and build_b.calls == []   # the second job compiles nothing
    files = [keys.fields[n]["file"] for n in keys.names]
    for f in files:
        # the job that compiled a library and the job that fetched it ship the same bytes (their only difference before
        # the wheel pack is the job's own directory name, which this stub writes alike)
        assert (a / f).read_bytes() == (b / f).read_bytes() and (a / f).read_bytes().startswith(b"LIEF:")
    for n in keys.names:
        # the store holds each library as compiled, never the placed bytes
        stored = store.home(keys.key[n], keys.fields[n]) / keys.fields[n]["file"]
        assert not stored.read_bytes().startswith(b"LIEF:")
    # the compiling job audited the placed bytes again, wrote its key record for them and columns.json
    assert ship_a.audited == [sorted(files)] and ship_a.columns == 1 and hooks_a.recorded == 1
    front = us.front_file(TARGET, MODE)
    rows, fronts = us.read_units(a)
    assert fronts[front]["sha256"] == _sha(a / front)
    assert all(r["sha256"] == _sha(a / r["file"]) for r in rows) and len(rows) == 2
    assert us.present_libraries(a, keys, keys.names, front_recorded=True)[1] == []
    # nothing puts the placed bytes back under the key the compiled bytes hold
    assert all(v == ["fetched"] for v in us.put([store], keys, a, keys.names).values())


def test_only_what_this_job_compiled_is_rewritten_and_a_directory_that_does_not_ship_is_left_as_compiled(tmp_path):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    ship = Ship()
    _ship(tmp_path / "a", [store], keys, ship)
    # one unit's key moves: the next shipping job fetches two libraries and compiles one
    keys2 = _keys(build={"front": "a" * 64, "alpha": "b" * 64, "beta": "d" * 64})
    ship2 = Ship()
    out = tmp_path / "b"
    rc, build, _ = _ship(out, [store], keys2, ship2)
    assert rc == 0 and [plan for _cmd, plan in build.calls] == ["beta"]
    beta = keys2.fields["beta"]["file"]
    # the fetched ones are audited as placed from a store, the compiled one after its rewrite
    assert sorted(keys2.fields[n]["file"] for n in ("front", "alpha")) in ship2.audited and [beta] in ship2.audited
    assert (out / beta).read_bytes().startswith(b"LIEF:")
    # a directory that does not ship (a check job's library): compiled libraries stay as the compiler wrote them
    plain = tmp_path / "c"
    rc, _build, _hooks = _assemble(plain, [us.DirStore(tmp_path / "other")], keys, canonical=_lief)
    assert rc == 0
    assert all(not (plain / keys.fields[n]["file"]).read_bytes().startswith(b"LIEF:") for n in keys.names)


def test_a_library_that_cannot_be_rewritten_ships_as_compiled_and_is_said_and_a_red_audit_refuses(tmp_path, capsys):
    keys = _keys()
    front = us.front_file(TARGET, MODE)

    def partly(directory, repo):
        _lief(directory, repo)
        (Path(directory) / front).write_bytes((Path(directory) / front).read_bytes()[len(b"LIEF:"):])
        return [front]   # (as check_tiers.repoint_runtime names what it could not write)

    ship = Ship()
    out = tmp_path / "a"
    rc, _build, _hooks = _ship(out, [us.DirStore(tmp_path / "store")], keys, ship, canonical=partly)
    assert rc == 0
    said = capsys.readouterr().out
    assert "front %s ships as compiled (its runtime directory could not be rewritten)" % keys.key["front"][:12] in said
    assert not (out / front).read_bytes().startswith(b"LIEF:")
    assert ship.audited == [sorted(keys.fields[n]["file"] for n in ("alpha", "beta"))]
    _rows, fronts = us.read_units(out)
    assert fronts[front]["sha256"] == _sha(out / front)   # its record still names its bytes
    # the placed bytes fail the build's audits: the assembly is red, by its message
    rc, _build, _hooks = _ship(tmp_path / "r", [us.DirStore(tmp_path / "store2")], keys, Ship(audit_rc=1))
    assert rc == 6
    assert "libraries compiled here do not pass the build's audits on the bytes that would ship" in capsys.readouterr().out


def test_the_forced_rewrite_is_check_tiers_repoint_runtime_with_force(tmp_path, monkeypatch):
    import check_tiers
    seen = []
    monkeypatch.setattr(check_tiers, "repoint_runtime",
                        lambda d, repo, force=False: seen.append((sorted(p.name for p in Path(d).iterdir()), force)))
    (tmp_path / "x.so").write_bytes(b"x")
    assert us._rewrite_runtime(tmp_path, ROOT) is None and seen == [(["x.so"], True)]
    # the script LIEF runs writes the file under force also when the path is already this checkout's
    assert 'force = len(sys.argv) > 3 and sys.argv[3] == "force"' in check_tiers._REPOINT
    assert "elif force and any(p.endswith(SUFFIX) for p in paths):" in check_tiers._REPOINT
    compile(check_tiers._REPOINT, "repoint", "exec")


# ---- THE ALARM (lane w506; unit_store.DirStore.put, REBUILT_LOG): a library built again for a stored key is compared

def test_a_library_built_again_for_a_stored_key_is_compared_and_the_outcome_is_recorded(tmp_path, capsys):
    store = us.DirStore(tmp_path / "store")
    keys = _keys()
    _assemble(tmp_path / "a", [store], keys)
    log = tmp_path / "store" / us.REBUILT_LOG
    assert not log.exists()   # a first build is no rebuild
    # the same key compiled again to OTHER bytes (the stub's tag is in the file): loud, counted, recorded, the stored kept
    other = tmp_path / "other"
    Build(keys, other, tag=b"BUILT")(["stub"], {}, "all")
    capsys.readouterr()
    said = us.put([store], keys, other, ["alpha"], extra={"built_here": ["alpha"]})
    out = capsys.readouterr().out
    assert "UNIT STORE ALARM: %s %s %s (key %s) was built again on" % (
        TARGET, MODE, keys.fields["alpha"]["library"], keys.key["alpha"][:12]) in out
    assert "5 of %d bytes differ" % (other / keys.fields["alpha"]["file"]).stat().st_size in out   # built -> BUILT
    assert "the build of this library is NOT reproducible" in out and "UNIT STORE CONFLICT" in out
    assert "5 of " in said["alpha"][0] and "the stored one is kept" in said["alpha"][0]
    rows = [ln.split("\t") for ln in log.read_text().splitlines()]
    assert len(rows) == 1 and rows[0][1] == keys.key["alpha"] and rows[0][5:7] == ["differ", "5"]
    # compiled again to the SAME bytes: said as reproduced, recorded as same
    again = tmp_path / "again"
    Build(keys, again)(["stub"], {}, "all")
    assert us.put([store], keys, again, ["beta"], extra={"built_here": ["beta"]})["beta"] == ["dir same"]
    assert "reproduced: %s %s %s" % (TARGET, MODE, keys.fields["beta"]["library"]) in capsys.readouterr().out
    rows = [ln.split("\t") for ln in log.read_text().splitlines()]
    assert len(rows) == 2 and rows[1][5:7] == ["same", "0"]
    # a kept library put again (not compiled by this call) is no rebuild: nothing is recorded
    us.put([store], keys, again, ["front"])
    assert len(log.read_text().splitlines()) == 2
    # the word never reaches a stored record
    meta = json.loads((store.home(keys.key["alpha"], keys.fields["alpha"]) / "meta.json").read_text())
    assert "built_here" not in meta


def test_bytes_differing_counts_positions_and_a_length_difference(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"abcdef")
    b.write_bytes(b"abXdeY12")
    assert us.bytes_differing(a, b) == (4, 8)
    assert us.bytes_differing(a, a) == (0, 6)
