"""The per-race evidence stays small (2026-11-14, L40S pod nvc1, 80 GB disk; AGENTS.md "What a run keeps", 2026-12-04).

The measurement of ba08dac006 filled the pod: every race's run.tar.gz held the bytes of each loaded native module
(about 150 MB per race, 27 GB over 179 races) and the scored receipt twice. Since 2026-12-04 no race writes an
archive at all, opponent or not: a loaded module is recorded by its sha256, path and size in loaded.json (no copy),
and archive() remains only for the tools that still call it (its deduplication is tested below).

Run: ~/mojolearn-evidence/venv-tools/bin/python -m pytest -q -p no:cacheprovider tools/test_bench_board_evidence_size.py
"""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from unittest.mock import patch
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E = load("bench_board_evidence")
SO_BYTES = os.urandom(1024 * 1024)          # a 1 MB "native module"
RECEIPT = b"PK\x03\x04 scored receipt bytes " + os.urandom(4096)


class EvidenceSize(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "board"
        self.out.mkdir()
        site = Path(self.tmp.name) / "venv" / "site-packages" / "mojolearn"
        site.mkdir(parents=True)
        self.so = site / "_mojolearn_native.cpython-312-x86_64-linux-gnu.so"
        self.so.write_bytes(SO_BYTES)
        self.so_sha = hashlib.sha256(SO_BYTES).hexdigest()
        self.ctx = dict(out=str(self.out), with_opponents=True, measurement_inventory={},
                        measurement_source={"status": "commit"}, artifact_identity={"wheel": "mojolearn_nvidia-0.8.67-candidate.whl"})

    def race(self, name):
        """One sealed race: a worker that loaded the module, one scored receipt and its run/work twin."""
        d = self.out / "evidence" / "runs" / name
        (d / "workers").mkdir(parents=True)
        E.write(d / "recipe.json", {"race": name})
        time.sleep(0.01)
        E.write(d / "workers" / "1.json", dict(status="recorded", arms={"ours": "mojolearn"},
                                               loaded_mojolearn_files={str(self.so): self.so_sha}))
        scored = d / "scored" / "1-abc"
        scored.mkdir(parents=True)
        (scored / "outputs.npz").write_bytes(RECEIPT)
        work = self.out / "work"
        work.mkdir(exist_ok=True)
        (work / ("kmeans-taxi-%s-ours.npz" % name)).write_bytes(RECEIPT)
        rec = dict(family="classical2", lane="kmeans", dataset="taxi", arms=["ours"], cells=[])
        E.seal(self.ctx, d, dict(source={}, dataset={"identity": "abc"}, hardware={}), rec)
        return d, rec

    def test_race_writes_no_archive_and_records_the_module(self):
        with patch.object(E, "upload", side_effect=AssertionError("nothing goes to R2")):
            d, rec = self.race("race-1")
            self.race("race-2")
        self.assertEqual(sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*.tar.gz")), [])
        self.assertFalse((self.out / "evidence" / "loaded").exists())
        loaded = json.loads((d / "loaded.json").read_text())
        self.assertEqual(loaded["artifact_identity"], self.ctx["artifact_identity"])
        (mod,) = loaded["modules"]
        self.assertEqual((mod["sha256"], mod["path"], mod["bytes"]), (self.so_sha, str(self.so), len(SO_BYTES)))
        self.assertEqual(mod["archive"]["status"], "not-archived")
        self.assertEqual(json.loads((d / "upload.json").read_text())["run"]["status"], "not-archived")
        self.assertEqual(rec["evidence_receipt"]["status"], "not-archived")

    def test_changed_module_is_a_retention_failure(self):
        d = self.out / "evidence" / "runs" / "race-x"
        (d / "workers").mkdir(parents=True)
        E.write(d / "recipe.json", {"race": "x"})
        E.write(d / "workers" / "1.json", dict(status="recorded", arms={"ours": "mojolearn"},
                                               loaded_mojolearn_files={str(self.so): "0" * 64}))
        rec = dict(family="classical2", lane="kmeans", dataset="taxi", arms=["ours"],
                   cells=[dict(arm="ours", status="ok", mode="identical")])
        E.seal(self.ctx, d, dict(source={}, dataset={"identity": "abc"}, hardware={}), rec)
        self.assertIn("loaded bytes: " + str(self.so), rec["cells"][0]["measurement"]["missing"])
        self.assertFalse((self.out / "evidence" / "loaded").exists() and
                         list((self.out / "evidence" / "loaded").iterdir()))

    def test_archive_dedupe_is_deterministic_and_complete(self):
        p1, p2 = Path(self.tmp.name) / "a.tar.gz", Path(self.tmp.name) / "b.tar.gz"
        members = {"run/work/x.npz": b"same", "scored/1/outputs.npz": b"same", "log": b"other", "e1": b"", "e2": b""}
        r1, r2 = E.archive(p1, members), E.archive(p2, dict(reversed(list(members.items()))))
        self.assertEqual(r1["sha256"], r2["sha256"])
        with tarfile.open(p1) as tf:
            for name, payload in members.items():
                self.assertEqual(tf.extractfile(name).read(), payload)
            self.assertTrue(tf.getmember("run/work/x.npz").islnk())
            self.assertTrue(tf.getmember("e2").isfile(), "empty members stay regular files")
        x = Path(self.tmp.name) / "x"
        with tarfile.open(p1) as tf:
            tf.extractall(x, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(x)
        self.assertEqual((x / "run/work/x.npz").read_bytes(), b"same")


if __name__ == "__main__":
    unittest.main()
