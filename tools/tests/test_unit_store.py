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


def test_what_one_command_of_the_laptop_puts_the_other_takes_and_a_differing_input_never(tmp_path):
    # lane w976: at 93047bca7d the laptop compiled the same 79 host libraries twice, once by the development command and
    # once by the release's. Both are now one command over one store: the second takes every library, compiling none
    here = dict(SYSTEM, toolchain=["mojo-1.2.0-release"])
    store = us.DirStore(tmp_path / "store")
    rc, build, _ = _assemble(tmp_path / "development", [store], _keys(system=here), split_args="--slot --workers 1")
    assert rc == 0 and [plan for _cmd, plan in build.calls] == ["all"]
    rc, build, _ = _assemble(tmp_path / "release", [store], _keys(system=here), split_args="--slot --workers 1")
    assert rc == 0 and build.calls == []
    # any other input of the bytes: another key, so a miss
    keys = _keys(system=here)
    for system in (dict(here, toolchain=["mojo-1.2.1-release"]), dict(here, apple={"sdk": "27.0"}),
                   dict(here, os=dict(here["os"], cc="Apple clang version 22")),
                   dict(here, build_env={"MODULAR_HOME": "/another/toolchain/share/max"})):
        other = _keys(system=system)
        assert all(other.key[n] != keys.key[n] for n in keys.names)
        assert all(store.get(other.key[n], other.fields[n], tmp_path / "x" / n)[0] == "miss" for n in keys.names)


def _checkout(root: Path, build: str = "release") -> Path:
    meta = root / ".pixi/envs/default/conda-meta"
    meta.mkdir(parents=True)
    (meta / ("mojo-compiler-1.2.0-%s.json" % build)).write_text("{}")
    (meta / "python-3.14.0-x.json").write_text("{}")
    return root


def test_the_system_fields_name_the_installed_toolchain_and_never_the_checkouts_path(tmp_path, monkeypatch):
    # lane w976a: MODULAR_HOME named the checkout, so no worktree could take another's library
    monkeypatch.setattr(bincache, "os_fields", lambda: {"id": "x"})
    monkeypatch.setattr(bincache, "darwin_toolchain", lambda: {})

    def fields(repo, home):
        return us.system_fields({"MODULAR_HOME": str(home), "MODULAR_X": "1"}, repo)
    a, b = _checkout(tmp_path / "a"), _checkout(tmp_path / "longer-name")
    own = ".pixi/envs/default/share/max"
    assert fields(a, a / own) == fields(b, b / own) == us.system_fields({"MODULAR_X": "1"}, a)
    assert fields(a, a / own)["toolchain"] == ["mojo-compiler-1.2.0-release"]
    # another build of the compiler, or a toolchain that is not the checkout's own, is another key
    assert fields(_checkout(tmp_path / "c", "other"), tmp_path / "c" / own) != fields(a, a / own)
    assert fields(a, b / own)["build_env"] == {"MODULAR_HOME": str(b / own), "MODULAR_X": "1"}
    # no installed package can be named: the path stays, so nothing is shared
    bare = tmp_path / "bare"
    assert fields(bare, bare / own)["build_env"]["MODULAR_HOME"] == str(bare / own)


def _staged(tmp_path, name, shared):
    """A staged tree of the front, `alpha` (which shares core/shared.mojo with it) and `beta`; its keys as checkout_keys
    makes them (core_reach.tree_facts over the real walk)."""
    import core_reach
    tree = tmp_path / name
    files = {"capi/front.mojo": "from core.shared import shared\n", "capi/alpha.mojo": "from core.shared import shared\n",
             "capi/beta.mojo": "def beta():\n    pass\n", "core/shared.mojo": shared}
    for rel, text in files.items():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text(text)
    roots = [("front", "capi/front.mojo"), ("alpha", "capi/alpha.mojo"), ("beta", "capi/beta.mojo")]
    keys, _closures, seams = core_reach.tree_facts(tree, roots, b"column", 1)
    return us.Keys(TARGET, MODE, {n: v["key"] for n, v in keys.items()}, seams, FLAGS, SYSTEM, code=us.by_code(FLAGS))


SHARED = 'def shared():\n    print("a # b")\n'


def test_a_comment_edit_takes_every_library_and_a_code_or_string_edit_does_not(tmp_path):
    store = us.DirStore(tmp_path / "store")
    one = _staged(tmp_path, "one", SHARED)
    assert _assemble(tmp_path / "a", [store], one)[0] == 0
    commented = _staged(tmp_path, "two", '# why\ndef shared():\n    """What it does."""\n\n    print("a # b")  # says it\n')
    assert commented.key == one.key and commented.seams["alpha"] != one.seams["alpha"]
    rc, build, _ = _assemble(tmp_path / "b", [store], commented)
    assert rc == 0 and build.calls == []
    # the rows and the front's record carry THIS tree's seams, so the build beside them judges none as stale
    rows, fronts = us.read_units(tmp_path / "b")
    front = us.front_file(TARGET, MODE)
    assert {r["unit"]: r["seam"] for r in rows} == commented.seams and fronts[front]["seams"] == commented.seams
    assert capi_split.judge_kept_rows(rows, front, True, {"beta": None}, commented.seams,
                                      lambda name: _sha(tmp_path / "b" / name))[1] == []
    for name, text in (("code", SHARED + "    print(1)\n"), ("string", SHARED.replace("a # b", "a # c"))):
        moved = _staged(tmp_path, name, text)
        assert sorted(n for n in one.key if moved.key[n] != one.key[n]) == ["alpha", "front"], name
        rc, build, _ = _assemble(tmp_path / ("out-" + name), [store], moved)
        assert rc == 0 and [plan for _cmd, plan in build.calls] == ["front,alpha"], name
    # keys over raw bytes (a debug level): a row of another seam is refused as before
    strict = us.Keys(TARGET, MODE, one.build, commented.seams, FLAGS, SYSTEM)
    entry = store.home(one.key["alpha"], one.fields["alpha"])
    assert us.record_problem("alpha", strict, entry)[0] == "its seam with the front is not this tree's"
    assert not us.by_code(FLAGS + ["--debug-level", "full"])


def test_a_kept_library_is_brought_to_this_trees_seam_and_no_other(tmp_path):
    one = _staged(tmp_path, "one", SHARED)
    out = tmp_path / "a"
    _assemble(out, [us.DirStore(tmp_path / "store")], one)
    now = _staged(tmp_path, "two", "# why\n" + SHARED)
    assert us.reseam(out, now, ["alpha"]) == 1             # the front is rebuilt: its record is the build's to write
    rows, fronts = us.read_units(out)
    front = us.front_file(TARGET, MODE)
    assert next(r for r in rows if r["unit"] == "alpha")["seam"] == now.seams["alpha"]
    assert fronts[front]["seams"] == one.seams
    assert us.reseam(out, now, ["front", "alpha", "beta"]) == 1 and us.read_units(out)[1][front]["seams"] == now.seams
    assert "sha256" in us.read_units(out)[1][front] and us.reseam(out, now, now.names) == 0
    # raw keys hold the seam themselves: nothing is rewritten
    assert us.reseam(out, us.Keys(TARGET, MODE, one.build, one.seams, FLAGS, SYSTEM), one.names) == 0


def test_the_held_answer_reads_the_directory_store_alone(tmp_path):
    keys = _keys()
    store = us.DirStore(tmp_path / "store")
    assert us.held([store], keys) == ([], ["front", "alpha", "beta"])
    _assemble(tmp_path / "a", [store], keys)
    shutil.rmtree(store.home(keys.key["beta"], keys.fields["beta"]))
    assert us.held([store], keys) == (["front", "alpha"], ["beta"]) and us.held([], keys)[0] == []


def _macho(rpaths):
    """A 64-bit Mach-O header with one LC_RPATH a path (what tools/ops/capi_wheel.py macho_dynamic reads)."""
    import struct
    commands = b""
    for p in rpaths:
        text = p.encode() + b"\0"
        size = (12 + len(text) + 7) & ~7
        commands += struct.pack("<III", 0x8000001C, size, 12) + text.ljust(size - 12, b"\0")
    return struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, len(rpaths), len(commands), 0, 0) + commands


def test_a_macos_library_of_another_checkout_gets_this_ones_run_path_and_its_own_is_not_touched(tmp_path):
    import subprocess

    import check_tiers
    runtime = tmp_path / "here/.pixi/envs/default/lib"
    runtime.mkdir(parents=True)
    libs = tmp_path / "libs"
    libs.mkdir()
    other = "/w/other-tree/.pixi/envs/default/lib"
    (libs / "libother.dylib").write_bytes(_macho([other, "/usr/lib/swift"]))
    (libs / "libown.dylib").write_bytes(_macho([str(runtime)]))
    (libs / "libboth.dylib").write_bytes(_macho([str(runtime), other]))
    (libs / "libtext.dylib").write_bytes(b"no image")
    calls = []

    def run(cmd, **_kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    assert check_tiers.repoint_macos(libs, runtime, run) == []
    by = {name: [c for c in calls if c[-1] == str(libs / name)] for name in ("libother.dylib", "libown.dylib",
                                                                          "libboth.dylib", "libtext.dylib")}
    assert by["libother.dylib"] == [["install_name_tool", "-rpath", other, str(runtime), str(libs / "libother.dylib")],
                                    ["codesign", "--force", "--sign", "-", str(libs / "libother.dylib")]]
    assert by["libboth.dylib"][0][1:3] == ["-delete_rpath", other]
    assert by["libown.dylib"] == by["libtext.dylib"] == []
    # one that cannot be rewritten or signed is named, so the fetch counts it as a miss and builds it
    assert check_tiers.repoint_macos(libs, runtime, lambda cmd, **_k: subprocess.CompletedProcess(cmd, 1, "", "no")) == [
        "libboth.dylib", "libother.dylib"]
    # a checkout with no runtime directory: every library that names one is a miss
    assert check_tiers.repoint_macos(libs, tmp_path / "absent/.pixi/envs/default/lib", run) == [
        "libboth.dylib", "libother.dylib", "libown.dylib"]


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
    # the selector's macOS link words are the same in both (its minimum macOS is what lets it load on an older Mac)
    for word in ("-mmacosx-version-min=11.0", "-Wl,-install_name,@rpath/libmojolearn_select.dylib",
                 "-Wl,-headerpad_max_install_names"):
        assert word in split and word in finish, word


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


# ---- THE SAME BYTES WHETHER COMPILED OR FETCHED (lane w506; tools/ops/check_tiers.py repoint_in_place)

def _elf(runpath: bytes, body: bytes = b"CODE" * 8) -> bytes:
    """A minimal ELF64 little-endian image with a dynamic section whose DT_RUNPATH names RUNPATH: the header, a body,
    the dynamic string table, the dynamic entries, three section headers (null, .dynstr, .dynamic)."""
    import struct
    strtab = b"\0libc.so.6\0" + runpath + b"\0"
    str_off = 64 + len(body)
    dyn_off = str_off + len(strtab)
    dyn = struct.pack("<qQ", 1, 1) + struct.pack("<qQ", 29, 11) + struct.pack("<qQ", 0, 0)   # NEEDED, RUNPATH, NULL
    sh_off = dyn_off + len(dyn)

    def sh(kind, off, size, link):
        return struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, off, size, link, 0, 1, 0)
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 0x28, sh_off)
    struct.pack_into("<HH", header, 0x3A, 64, 3)
    return bytes(header) + body + strtab + dyn + sh(0, 0, 0, 0) + sh(3, str_off, len(strtab), 0) + sh(6, dyn_off, len(dyn), 1)


def test_a_fetched_library_is_the_compiled_bytes_but_for_the_characters_of_its_runtime_directory(tmp_path):
    """The 0.9.1 defect: a fetched library was written again by LIEF in another layout, so the job that compiled a
    library and the job that fetched it shipped other bytes. Now the new runtime directory, which is as long as the
    old one, is written over it in place: the two files differ in those characters and nowhere else, and the wheel
    pack writes `$ORIGIN` over exactly that string in both."""
    import check_tiers
    old = b"/root/cpu-checks/wt/nvc-cpuchk-20261218T132843Z-4391a8/.pixi/envs/default/lib"
    new = "/root/cpu-checks/wt/nvc-cpuchk-20261218T183000Z-77aa01/.pixi/envs/default/lib"
    compiled = _elf(old)
    lib = tmp_path / "libmojolearn_unit_cluster_sm_80_fast.so"
    lib.write_bytes(compiled)
    assert check_tiers.repoint_in_place(lib, new) == "1"
    fetched = lib.read_bytes()
    assert len(fetched) == len(compiled) and new.encode() in fetched and old not in fetched
    differing = [i for i in range(len(compiled)) if compiled[i] != fetched[i]]
    at = compiled.index(old)
    assert differing and all(at <= i < at + len(old) for i in differing)     # only inside that one string
    # what the pack does to both (patchelf writes the shorter `$ORIGIN` over the old path in place): the same bytes
    def packed(data, path):
        at = data.index(path)
        return data[:at] + b"$ORIGIN\0" + b"X" * (len(path) - 8) + data[at + len(path):]
    assert packed(compiled, old) == packed(fetched, new.encode())
    # already this checkout's: nothing written
    assert check_tiers.repoint_in_place(lib, new) == "0" and lib.read_bytes() == fetched
    # a directory of another length cannot be written in place: nothing is written and the caller is told
    assert check_tiers.repoint_in_place(lib, "/workspace/other-home/.pixi/envs/default/lib") == "layout"
    assert lib.read_bytes() == fetched
    # a colon list keeps its other entries; a file that is not ELF64 is said
    lib.write_bytes(_elf(old + b":$ORIGIN"))
    assert check_tiers.repoint_in_place(lib, new) == "1" and (new + ":$ORIGIN").encode() in lib.read_bytes()
    other = tmp_path / "x.so"
    other.write_bytes(b"not an elf")
    assert check_tiers.repoint_in_place(other, new) == "not ELF64"
    # LIEF stays for a path of another length only, and nothing forces a rewrite any more
    assert "force" not in check_tiers._REPOINT and not hasattr(us, "same_bytes")


def test_two_jobs_pack_the_same_run_path_bytes(tmp_path):
    """(lane w506) patchelf writes `$ORIGIN` over the start of the old run path and leaves the rest, the job's own
    directory, in the file: one library from two jobs shipped with other bytes. The pack first writes a fixed word
    over the job's directory, in place, so both files are the same bytes before patchelf and so after it."""
    import check_tiers
    a = tmp_path / "a.so"
    b = tmp_path / "b.so"
    a.write_bytes(_elf(b"/root/cpu-checks/wt/nvc-cpuchk-20261218T132843Z-4391a8/.pixi/envs/default/lib"))
    b.write_bytes(_elf(b"/root/cpu-checks/wt/nvc-cpuchk-20261218T183000Z-77aa01/.pixi/envs/default/lib"))
    assert a.read_bytes() != b.read_bytes() and len(a.read_bytes()) == len(b.read_bytes())
    assert check_tiers.canonical_runtime(a) == "1" and check_tiers.canonical_runtime(b) == "1"
    assert a.read_bytes() == b.read_bytes()
    fixed = b"/" + b"_" * (len("/root/cpu-checks/wt/nvc-cpuchk-20261218T132843Z-4391a8") - 1) + b"/.pixi/envs/default/lib"
    assert fixed in a.read_bytes() and b"cpu-checks" not in a.read_bytes()
    assert check_tiers.canonical_runtime(a) == "0"                       # already the fixed word
    c = tmp_path / "c.so"
    c.write_bytes(_elf(b"$ORIGIN"))                                      # nothing of a job in it: untouched
    before = c.read_bytes()
    assert check_tiers.canonical_runtime(c) == "0" and c.read_bytes() == before
    other = tmp_path / "x.dylib"
    other.write_bytes(b"\xcf\xfa\xed\xfe not an elf")
    assert check_tiers.canonical_runtime(other) == "not ELF64"


def test_the_run_path_is_content_so_the_pack_writes_one_run_path(tmp_path):
    """(lane w506) The library's content identity (tools/ops/content_identity.py; its own tests are
    tools/tests/test_content_identity.py) holds the run path: two libraries that differ there are two identities.
    That is why the pack makes the run path bytes the same in every job (the test above), and no reader has to
    guess which bytes of a string table are dead."""
    import check_tiers
    import content_identity
    a = tmp_path / "a.so"
    b = tmp_path / "b.so"
    a.write_bytes(_elf(b"/root/cpu-checks/wt/nvc-cpuchk-20261218T132843Z-4391a8/.pixi/envs/default/lib"))
    b.write_bytes(_elf(b"/root/cpu-checks/wt/nvc-cpuchk-20261218T183000Z-77aa01/.pixi/envs/default/lib"))
    assert content_identity.identity(a.read_bytes()) != content_identity.identity(b.read_bytes())
    check_tiers.canonical_runtime(a)
    check_tiers.canonical_runtime(b)
    assert content_identity.identity(a.read_bytes()) == content_identity.identity(b.read_bytes())


# ---------------------------------------------------------------- A FINISHED UNIT IS STORED AT ONCE (lane w645)

UNITS5 = ["u1", "u2", "u3", "u4", "u5"]


def _host_keys(target="host", mode="identical") -> us.Keys:
    build = {"front": "a" * 64, **{u: str(i) * 64 for i, u in enumerate(UNITS5, 1)}}
    return us.Keys(target, mode, build, {u: "seam-" + u for u in UNITS5}, ["--target-cpu", "x86-64-v3"], SYSTEM)


def _describe(keys, name, path, paths):
    """describe_library's answer for the stub libraries: the row LinedBuild writes for a passed unit."""
    if name == "front":
        return None, None, []
    return ({"unit": name, "file": Path(path).name, "front": us.front_file(keys.target, keys.mode), "sha256": _sha(path),
             "seam": keys.seams[name], "families": [], "family_names": [], "tables": [], "other_exports": 0}, None, [])


EARLY = {"describe": _describe, "paths": {}}


class LinedBuild:
    """capi_split.py build stubbed WITH its per-library lines: each library of the plan is written and its
    `capi_split: <unit> rc=N ...` line printed as it finishes (the units first, the front last); the rows and the
    front's sha256 only at the end, as capi_split.py writes units.json. `stop_after`: the build ends right after that
    library's line (killed, or stopped at a failure), writing no row. `device`: bytes of device code for these units.
    `row_extra`: fields the build's rows carry otherwise than the row put at once."""

    def __init__(self, keys, out, failed=(), stop_after=None, device=(), row_extra=None):
        self.keys, self.out, self.failed, self.stop_after = keys, Path(out), set(failed), stop_after
        self.device, self.row_extra, self.calls = set(device), dict(row_extra or {}), []

    def __call__(self, cmd, env, plan):
        self.calls.append(plan)
        names = self.keys.names if plan == "all" else plan.split(",")
        order = [n for n in names if n != "front"] + (["front"] if "front" in names else [])
        self.out.mkdir(parents=True, exist_ok=True)
        for n in order:
            body = b"\x7fELF built " + n.encode() + b" RUNPATH=/root/builder/.pixi/envs/default/lib"
            if n in self.device:
                body += b" .target " + self.keys.target.encode()
            (self.out / self.keys.fields[n]["file"]).write_bytes(body)
            print("capi_split: %-14s rc=%d %5ds peak=1.0 GiB (est 1.0)" % (n, 1 if n in self.failed else 0, 10),
                  flush=True)
            if n == self.stop_after:
                return 1
        rows, fronts = us.read_units(self.out)
        front = us.front_file(self.keys.target, self.keys.mode)
        for n in names:
            p = self.out / self.keys.fields[n]["file"]
            rows = [r for r in rows if not (r.get("front") == front and r.get("unit") == n)]
            if n == "front":
                fronts[front] = {"seams": dict(self.keys.seams)}
                if n not in self.failed:
                    fronts[front]["sha256"] = _sha(p)
            elif n not in self.failed:
                rows.append(dict(_describe(self.keys, n, p, {})[0], **self.row_extra))
        us.write_units(self.out, rows, fronts)
        return 1 if self.failed & set(names) else 0


def _early_assemble(out, stores, keys, build):
    hooks = Hooks()
    rc = us.assemble(keys.target, keys.mode, out, stores=stores, keys=keys, run=build, finish=hooks.finish,
                     record=hooks.record, repoint=hooks.repoint, workers=4, early_hooks=EARLY)
    return rc, hooks


def test_unit_3_of_5_fails_and_units_1_and_2_are_stored_and_fetched_by_the_next_run(tmp_path, capsys):
    # round 5: the cap killed the build after 7 of 25 sm_80 libraries had finished, and the store got none of them
    keys = _host_keys()
    store = us.DirStore(tmp_path / "store")
    first = LinedBuild(keys, tmp_path / "a", failed=("u3",), stop_after="u3")
    rc, _h = _early_assemble(tmp_path / "a", [store], keys, first)
    assert rc == 1 and first.calls == ["all"]
    assert _stored(tmp_path / "store") == sorted(f"host/identical/{n}/{keys.key[n]}" for n in ("u1", "u2"))
    out = capsys.readouterr().out
    assert "unit_store: put at once u1 " in out and "unit_store: put at once u2 " in out and "put at once u3" not in out
    # stored while the build ran, never recorded by it (it stopped): each stays, valid by its own key
    assert "put at once and not recorded by the build: u1" in out
    # the next run fetches them and builds only the rest; what it builds is put as it finishes
    second = LinedBuild(keys, tmp_path / "b")
    rc, hooks = _early_assemble(tmp_path / "b", [store], keys, second)
    assert rc == 0 and second.calls == ["front,u3,u4,u5"] and hooks.recorded == 1
    assert _stored(tmp_path / "store") == sorted(f"host/identical/{n}/{keys.key[n]}" for n in keys.names)
    out = capsys.readouterr().out
    assert "fetched u1 " in out and "fetched u2 " in out and "put at once 4, put: nothing" in out


def test_a_row_put_at_once_that_the_build_writes_otherwise_is_taken_back_and_the_builds_put(tmp_path, capsys):
    keys = _host_keys()
    store = us.DirStore(tmp_path / "store")
    rc, _h = _early_assemble(tmp_path / "a", [store], keys, LinedBuild(keys, tmp_path / "a", row_extra={"other_exports": 1}))
    assert rc == 0
    out = capsys.readouterr().out
    assert "UNIT STORE EARLY ROW DIFFERS: host identical u1: the row put at once differs from the build's in other_exports" in out
    rec = json.loads((tmp_path / "store" / "host" / "identical" / "u1" / keys.key["u1"] / us.RECORD).read_text())
    assert rec["row"]["other_exports"] == 1   # the build's own row is the one stored
    assert _stored(tmp_path / "store") == sorted(f"host/identical/{n}/{keys.key[n]}" for n in keys.names)


def test_a_stopped_build_says_what_finished_and_is_stored_and_what_never_ran(tmp_path):
    keys = _host_keys()
    out = tmp_path / "a"
    out.mkdir()
    ep = us.EarlyPut([us.DirStore(tmp_path / "store")], keys, out, keys.names, whole=True, **EARLY)
    for n, rc in (("u1", 0), ("u2", 0), ("u3", 1)):
        (out / keys.fields[n]["file"]).write_bytes(b"lib " + n.encode())
        ep.line("capi_split: %-14s rc=%d    10s peak=1.0 GiB (est 1.0) user=9s\n" % (n, rc))
    ep.wait()
    lines = ep.status("signal SIGTERM")
    assert lines[0].startswith("host identical: STOPPED (signal SIGTERM) after ")
    assert lines[1] == "  finished and stored in every store at once: 2: u1,u2"
    assert lines[2] == "  finished, not stored: 0: none" and lines[3] == "  failed: 1: u3"
    assert lines[4] == "  compiling or not started (no slots record): 3: front,u4,u5"
    # with the box's compile cores named: what held a core when it stopped, and what never started
    slots = tmp_path / "slots"
    (slots / "run").mkdir(parents=True)
    import os
    (slots / "run" / str(os.getpid())).write_text("u4\thost\tidentical\t%s\t0\t1\n" % (out / keys.fields["u4"]["file"]))
    ep.slots_dir = str(slots)
    lines = ep.status("signal SIGTERM")
    assert lines[4] == "  compiling when stopped: 1: u4" and lines[5] == "  never started: 2: front,u5"


def test_a_gpu_build_stores_nothing_until_a_library_of_it_carries_device_code(tmp_path):
    # capi_split.py build's whole-split read-back (whole_ok): a whole sm_80 build in which no library carries sm_80
    # code records none; so nothing of it is put at once before one does, and then the held ones go too
    keys = _host_keys("sm_80", "fast")
    out = tmp_path / "a"
    out.mkdir()
    ep = us.EarlyPut([us.DirStore(tmp_path / "store")], keys, out, keys.names, whole=True, **EARLY)
    (out / keys.fields["u1"]["file"]).write_bytes(b"host code only")
    ep.line("capi_split: u1 rc=0 10s peak=1.0 GiB (est 1.0)")
    ep.wait()
    assert ep.stored == {} and [h[0] for h in ep.held] == ["u1"]
    ep = us.EarlyPut([us.DirStore(tmp_path / "store")], keys, out, keys.names, whole=True, **EARLY)
    (out / keys.fields["u2"]["file"]).write_bytes(b"kernels .target sm_80 ...")
    ep.line("capi_split: u1 rc=0 10s peak=1.0 GiB (est 1.0)")
    ep.line("capi_split: u2 rc=0 10s peak=1.0 GiB (est 1.0)")
    ep.wait()
    assert sorted(ep.stored) == ["u1", "u2"] and ep.held == []
    # a build of chosen units is no whole build: no read-back to wait for
    ep = us.EarlyPut([us.DirStore(tmp_path / "store2")], keys, out, ["u1"], whole=False, **EARLY)
    assert ep.device_seen


def test_what_is_not_put_at_once_and_why(tmp_path):
    # an NVIDIA identical build: its rows carry the device program its worker read before the native cubin stage
    ep = us.EarlyPut([us.DirStore(tmp_path / "store")], _keys(), tmp_path, ["alpha"], whole=False, **EARLY)
    assert ep.reason.startswith("an NVIDIA identical build") and ep.pool is None
    ep.line("capi_split: alpha rc=0 10s peak=1.0 GiB (est 1.0)")
    assert ep.futures == [] and ep.finished == ["alpha"]
    # a build that staged in a random directory: its code digests name a path not known here
    keys = _host_keys()
    ep = us.EarlyPut([us.DirStore(tmp_path / "store")], keys, tmp_path, keys.names, whole=True, **EARLY)
    ep.line("capi_split: NOT REPRODUCIBLE: another build of host identical holds ...")
    ep.line("capi_split: u1 rc=0 10s peak=1.0 GiB (est 1.0)")
    ep.wait()
    assert ep.futures == [] and "NOT REPRODUCIBLE" in ep.reason
    # no store: nothing to put
    assert us.EarlyPut([], keys, tmp_path, keys.names, whole=True).reason == "no store"


def test_the_row_put_at_once_has_the_fields_of_the_row_capi_split_writes():
    # describe_library makes the units.json row capi_split.py build writes at its end (THE ROW): the same fields
    import inspect
    import re
    src = (ROOT / "tools" / "ops" / "capi_split.py").read_text()
    block = src[src.index("built_rows.append({"):]
    theirs = set(re.findall(r'"(\w+)":', block[:block.index("})")]))
    mine = inspect.getsource(us.describe_library)
    mine = mine[mine.index("row = {"):]
    assert set(re.findall(r'"(\w+)":', mine[:mine.index("}\n")])) == theirs
    # capi_split.py gets no hook (it is in every library's build key): the store watches the build's own lines
    assert not [rel for rel in capi_split.KEY_BUILD if rel.endswith(("unit_store.py", "compile_sched.py"))]
    # both runners pass the build's output through sys.stdout, which the watcher reads
    tiers = (ROOT / "tools" / "ops" / "check_tiers.py").read_text()
    assert "sys.stdout.write(line)" in tiers[tiers.index("def run_claiming"):tiers.index("def run_claiming") + 1600]
    store = (ROOT / "tools" / "ops" / "unit_store.py").read_text()
    assert "sys.stdout.write(line)" in store[store.index("def run_build"):store.index("def run_build") + 900]


def test_a_box_jobs_build_reserves_by_the_carried_table_and_any_other_build_as_before(tmp_path, monkeypatch, capsys):
    # lane w873: the memory plan (compile_sched.write_planned_peaks) is written before a box job's build and only then;
    # the planted stale row of the directory never reaches the build, and the build's environment names the shapes
    import compile_sched
    monkeypatch.delenv(compile_sched.HISTORY_ENV, raising=False)
    history = tmp_path / "h.tsv"
    history.write_text(compile_sched.history_text([{"target": "host", "mode": "identical", "unit": "prep",
                                                    "toolchain": "t", "compiler_s": 428.0, "peak_gib": 56.0,
                                                    "when": 1.0, "shape": "of the old cut"}]))
    shapes = tmp_path / "shapes.json"
    shapes.write_text(json.dumps({"prep": "of the new cut"}))
    table = "unit\tseconds\tpeak_gib\test_gib\trc\nprep\t428\t56.00\t56.0\t0\n"
    seen = []

    def build(cmd, env, plan):
        seen.append((plan, (Path(cmd[cmd.index("--out-dir") + 1]) / "peaks.tsv").read_text(),
                     env.get(compile_sched.SHAPES_ENV)))
        return 1
    base = {"MOJOLEARN_UNIT_STORE": "", compile_sched.HISTORY_ENV: str(history), compile_sched.SHAPES_ENV: str(shapes)}
    for i, env in enumerate((base, dict(base, SCHED_LEDGER_ENTRY=str(tmp_path / "ledger" / "job-lib-cpu")))):
        out = tmp_path / ("out%d" % i)
        out.mkdir()
        (out / "peaks.tsv").write_text(table)
        us.assemble("host", "identical", out, repo=tmp_path, env=env, stores=[], wanted=["prep"], run=build)
    assert seen[0] == ("prep", table, str(shapes))
    assert capi_split.read_peaks(str(tmp_path / "out1" / "peaks.tsv")) == {"prep": compile_sched.UNMEASURED_PEAK_GIB}
    assert seen[1][1] != table and seen[1][2] == str(shapes)
    assert "1 at the default 2.0 GiB (none measured): prep (its record, 56.0 GiB, is of another cut of the unit)" in capsys.readouterr().out
    # with no shapes named, a build that walked its own closures writes them
    keys = us.Keys("host", "identical", {"front": "f" * 64}, {}, [], {}, closures={"front": set()})
    env = us.shapes_for_build({}, keys, tmp_path / "out1")
    assert compile_sched.read_shapes(env[compile_sched.SHAPES_ENV]).keys() == {"front"}
    assert us.shapes_for_build({}, us.Keys("host", "identical", {}, {}, [], {}), tmp_path / "out1") == {}


# ---------------------------------------------------------------- audit w645a: the cases the lane's tests left out

def test_a_killed_build_keeps_what_finished_and_says_so(tmp_path, monkeypatch, capsys):
    # the job's cap sends TERM to the build in the middle: the two libraries that finished are in the store already,
    # and the build's last lines say what finished and is stored and what never finished
    import os
    import signal
    import time
    import pytest
    keys = _host_keys()
    out = tmp_path / "a"
    out.mkdir()
    ep = us.EarlyPut([us.DirStore(tmp_path / "store")], keys, out, keys.names, whole=True, **EARLY)

    def build():
        for n in ("u1", "u2"):
            (out / keys.fields[n]["file"]).write_bytes(b"lib " + n.encode())
            print("capi_split: %-14s rc=0    10s peak=1.0 GiB (est 1.0)" % n, flush=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)   # the handler ends the build here
        return 0

    def exit_now(code):
        raise SystemExit(code)
    monkeypatch.setattr(us.os, "_exit", exit_now)
    monkeypatch.setenv("UNIT_STORE_TERM_WAIT", "10")
    with pytest.raises(SystemExit) as stopped:
        us.run_watched(ep, build)
    assert stopped.value.code == 128 + signal.SIGTERM
    assert _stored(tmp_path / "store") == sorted(f"host/identical/{n}/{keys.key[n]}" for n in ("u1", "u2"))
    said = capsys.readouterr().out
    assert "unit_store: host identical: STOPPED (signal SIGTERM)" in said
    assert "finished and stored in every store at once: 2: u1,u2" in said and "front,u3,u4,u5" in said


class _FlakyR2:
    """A store whose first put fails as an HTTP PUT can (`skipped: ...`), then takes the library."""
    where = "r2"

    def __init__(self):
        self.puts, self.fail = [], 1

    def put(self, key, fields, entry, extra):
        self.puts.append((key, sorted(p.name for p in Path(entry).iterdir())))
        if self.fail:
            self.fail -= 1
            return "skipped: PUT HTTP 500"
        return "uploaded 7"

    def get(self, key, fields, dest):
        return "miss", 0


def test_an_early_put_a_store_skipped_is_tried_again_at_the_end(tmp_path, capsys):
    # fail soft, retried: settle's answer keeps a library out of the end put, so a skipped R2 upload is made there
    keys = _host_keys()
    out = tmp_path / "a"
    out.mkdir()
    r2 = _FlakyR2()
    ep = us.EarlyPut([us.DirStore(tmp_path / "store"), r2], keys, out, keys.names, whole=True, **EARLY)
    (out / keys.fields["u1"]["file"]).write_bytes(b"lib u1")
    ep.line("capi_split: u1             rc=0    10s peak=1.0 GiB (est 1.0)")
    ep.wait()
    assert ep.said["u1"] == ["dir stored", "r2 skipped: PUT HTTP 500"]
    assert "u1" in ep.settle()
    assert [k for k, _files in r2.puts] == [keys.key["u1"]] * 2 and r2.puts[1][1] == sorted([keys.fields["u1"]["file"],
                                                                                           us.RECORD])
    assert ep.said["u1"] == ["dir stored", "r2 uploaded 7"]
    assert "unit_store: put again at the end u1 " in capsys.readouterr().out


def test_a_partial_line_of_another_thread_never_hides_a_builds_line():
    # print writes its text and its newline apart: a put's `say` in a pool thread between them must not join the
    # build's `capi_split: <unit> rc=0` line (it then matched nothing), and a partial line is never handed on
    import io
    import threading
    got = []
    lines = us._Lines(io.StringIO(), got.append)
    t = threading.Thread(target=lambda: lines.write("unit_store: put at once u9"))
    t.start()
    t.join()
    lines.write("capi_split: u1 rc=0 10s peak=1.0 GiB (est 1.0)\n")
    assert got == ["capi_split: u1 rc=0 10s peak=1.0 GiB (est 1.0)"]
    lines.write("capi_split: u2 rc=0 10s")
    assert len(got) == 1   # no newline yet: nothing handed on
    lines.write(" peak=1.0 GiB (est 1.0)\n")
    assert got[1] == "capi_split: u2 rc=0 10s peak=1.0 GiB (est 1.0)"


# ---------------------------------------------------------------- lane w943: the Metal build of 2026-12-26

_WRONG = ("capi_split: REFUSING: libmojolearn_unit_u1_metal_identical.dylib: %d of its %d Metal libraries compiled for "
          "macOS 26.0, not macOS 15.0 (tools/ops/macos_floor.py METAL_MINIMUM_MACOS; --target-accelerator apple-m1 "
          "compiles for it)")


def test_a_metal_librarys_key_holds_its_kernels_macos_and_no_other_key_moved():
    host = us.fields_of("host", "identical", "u1", "a" * 64, [], SYSTEM)
    assert sorted(host) == ["args", "build_key", "file", "library", "mode", "platform", "schema", "system", "target"]
    metal = us.fields_of("metal", "identical", "u1", "a" * 64, [], SYSTEM)
    assert metal.pop("metal_minimum_macos") == "15.0" and sorted(metal) == sorted(host)


def test_a_build_whose_every_kernel_is_for_the_wrong_macos_ends_at_the_first_refused_unit(tmp_path, capsys):
    import time
    script = tmp_path / "build.sh"
    # the refusal, then a compile below another shell that would run for a minute
    script.write_text("echo '%s'\nbash -c 'sleep 60; touch %s'\necho never\n" % (_WRONG % (7, 7), tmp_path / "ran"))
    began = time.time()
    assert us.run_build(["bash", str(script)], {"PATH": "/usr/bin:/bin"}, "all", tmp_path) == 5
    assert time.time() - began < 30 and not (tmp_path / "ran").exists()
    out = capsys.readouterr().out
    assert "7 of its 7 Metal libraries" in out and "ending the build" in out and "never" not in out
    # one kernel of many is that unit's own fault: the build goes on
    script.write_text("echo '%s'\necho after\nexit 1\n" % (_WRONG % (1, 7)))
    assert us.run_build(["bash", str(script)], {"PATH": "/usr/bin:/bin"}, "all", tmp_path) == 1
    out = capsys.readouterr().out
    assert "after" in out and "ending the build" not in out


def test_a_units_log_is_summed_up_in_one_line_with_the_reason_it_failed(tmp_path):
    log = tmp_path / "nnseq.log"
    log.write_text("./a.mojo:1:2: warning: positional `__getitem__` is deprecated, use `unsafe_offset=` instead\n" * 3
                   + "./a.mojo:1:2: warning: 'bitcast' is deprecated, use 'unsafe_bitcast' instead\n"
                   + "./a.mojo:9:9: warning: assignment to 'x' was never used\n"
                   + "Function 'k' has Metal-unsupported instructions\nLLVM ERROR: Failed to verify LLVM IR for Metal\n")
    words = "5 warnings (3 positional `__getitem__`, 1 other deprecations, 1 others) in %s" % log
    assert us.log_note(log, 0) == words
    assert us.log_note(log, 1) == ("FAILED: Function 'k' has Metal-unsupported instructions | LLVM ERROR: Failed to "
                                   "verify LLVM IR for Metal; " + words)
    assert us.log_note(tmp_path / "absent.log", 1) == ""


def test_a_staging_lock_written_before_the_machine_started_is_removed(tmp_path):
    import os
    lock = tmp_path / "mojolearn-capi-split" / "metal_identical.pid"
    lock.parent.mkdir()
    lock.write_text("%d\n" % os.getpid())   # a live process number: only the time tells
    env = {"MOJOLEARN_STAGE_HOME": str(tmp_path)}
    made = lock.stat().st_mtime
    asked = []

    def another(pid):
        asked.append(pid)
        return "/usr/sbin/another program"
    assert not us.drop_dead_stage_lock("metal", "identical", env, booted=made - 10, command=another) and lock.exists()
    # a clock set forward moves the machine's start past a live build's lock: its process still says what it is
    assert not us.drop_dead_stage_lock("metal", "identical", env, booted=made + 10,
                                       command=lambda pid: "python3 tools/ops/capi_split.py build") and lock.exists()
    assert us.drop_dead_stage_lock("metal", "identical", env, booted=made + 10, command=another) and not lock.exists()
    assert asked == [str(os.getpid())] and us.command_of(str(os.getpid())) and us.command_of("") == ""
    assert not us.drop_dead_stage_lock("metal", "identical", env, booted=made + 10)
