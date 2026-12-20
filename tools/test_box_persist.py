#!/usr/bin/env python3
"""tools/test_box_persist.py -- tests tools/box_persist.py + tools/box_persist_run.sh with NO R2 and NO box: a fake
S3 server (PUT/GET, SigV4 query-signature and expiry checked) on 127.0.0.1, the box root in a temp dir, and fake
ssh shims for tools/do_amd_steward.sh run and tools/dev_pod.sh run.

  python3 tools/test_box_persist.py                 the tests (about a minute)
  python3 tools/test_box_persist.py --serve PORT DIR   the fake S3 alone (objects under DIR), for docker tests
"""
import datetime
import hashlib
import http.server
import io
import json
import os
import shutil
import signal
import socketserver
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import box_persist  # noqa: E402

AKID, SECRET, BUCKET = "AKFAKE", "fakesecret/123", "fakebucket"


# ---------------------------------------------------------------- the fake S3
class FakeS3(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port=0, store_dir=None):
        self.objects = {}
        self.log = []
        self.clock_offset = 0          # seconds added to the server clock (expiry tests)
        self.fail_puts = 0             # answer 500 to this many PUTs
        self.put_delay = 0.0           # seconds each PUT takes (an upload in flight)
        self.store_dir = store_dir
        super().__init__(("0.0.0.0" if store_dir else "127.0.0.1", port), Handler)

    @property
    def endpoint(self):
        return "http://127.0.0.1:%d" % self.server_address[1]

    def key_of(self, path):
        p = urllib.parse.unquote(path)
        pre = "/%s/" % BUCKET
        return p[len(pre):] if p.startswith(pre) else None


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _auth(self, method):
        u = urllib.parse.urlsplit(self.path)
        q = dict(urllib.parse.parse_qsl(u.query, keep_blank_values=True))
        need = ("X-Amz-Algorithm", "X-Amz-Credential", "X-Amz-Date", "X-Amz-Expires", "X-Amz-SignedHeaders", "X-Amz-Signature")
        if any(k not in q for k in need):
            return None, 403
        if not q["X-Amz-Credential"].startswith(AKID + "/"):
            return None, 403
        want = box_persist.sigv4_query(method, "http", self.headers["Host"], u.path, AKID, SECRET,
                                      q["X-Amz-Date"], int(q["X-Amz-Expires"]))
        if not want.endswith("X-Amz-Signature=" + q["X-Amz-Signature"]):
            return None, 403
        t0 = datetime.datetime.strptime(q["X-Amz-Date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
        if time.time() + self.server.clock_offset > t0 + int(q["X-Amz-Expires"]):
            return None, 403
        k = self.server.key_of(u.path)
        return k, (200 if k else 404)

    def _reply(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_PUT(self):
        k, code = self._auth("PUT")
        n = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(n) if n else b""
        if code != 200:
            return self._reply(code)
        if self.server.put_delay:
            time.sleep(self.server.put_delay)
        if self.server.fail_puts > 0:
            self.server.fail_puts -= 1
            return self._reply(500)
        self.server.objects[k] = data
        self.server.log.append(("PUT", k, len(data)))
        if self.server.store_dir:
            p = os.path.join(self.server.store_dir, k)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(data)
        self._reply(200)

    def do_GET(self):
        k, code = self._auth("GET")
        if code != 200:
            return self._reply(code)
        if k not in self.server.objects:
            return self._reply(404)
        self.server.log.append(("GET", k, 0))
        self._reply(200, self.server.objects[k])


# ---------------------------------------------------------------- helpers
def sh256(b):
    return hashlib.sha256(b).hexdigest()


def tar_names(b):
    with tarfile.open(fileobj=io.BytesIO(b)) as tf:
        return sorted(n[2:] if n.startswith("./") else n for n in tf.getnames())


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = FakeS3()
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        self.srv.objects.clear()
        self.srv.log.clear()
        self.srv.clock_offset = 0
        self.srv.fail_puts = 0
        self.srv.put_delay = 0.0
        self.w = tempfile.mkdtemp(prefix="bpt.")
        self.addCleanup(shutil.rmtree, self.w, True)
        creds = os.path.join(self.w, "r2")
        with open(creds, "w") as fh:
            fh.write("R2_ACCOUNT_ID=acct\nexport R2_ACCESS_KEY_ID=%s\nR2_SECRET_ACCESS_KEY='%s'\nR2_BUCKET=%s\n" % (AKID, SECRET, BUCKET))
        self.box = os.path.join(self.w, "box")
        self.env = dict(os.environ, MOJOLEARN_R2_CREDS=creds, MOJOLEARN_R2_ENDPOINT=self.srv.endpoint,
                        MOJOLEARN_PERSIST_HOME=os.path.join(self.w, "home"), PERSIST_POLL_SEC="0.2",
                        PERSIST_TERM_GRACE_SEC="3")
        self.env.pop("MOJOLEARN_ALLOW_UNPERSISTED", None)
        self.env.pop("BOX_PERSIST_ROOT", None)
        self.n = 0

    def tool(self, *args, check=True, inp=None):
        r = subprocess.run([sys.executable, os.path.join(HERE, "box_persist.py")] + list(args), env=self.env,
                           capture_output=True, text=True, input=inp)
        if check and r.returncode != 0:
            self.fail("box_persist.py %s rc=%s\n%s" % (args, r.returncode, r.stderr[-2000:]))
        return r

    def stage(self, every_sec=3600, slots=2, extra=()):
        """prepare + run the installer into the temp box root; returns (tag, json path on the box)"""
        self.n += 1
        tag = "t%d-%s" % (self.n, os.urandom(3).hex())
        r = self.tool("prepare", "--tag", tag, "--slots", str(slots), "--every-sec", str(every_sec),
                      "--days", "1", "--box-root", self.box, *extra)
        inst = subprocess.run(["bash", "-s"], input=r.stdout, capture_output=True, text=True, env=self.env)
        self.assertEqual(inst.returncode, 0, inst.stderr)
        line = [x for x in inst.stdout.splitlines() if x.startswith("BOX_PERSIST_STAGED ")]
        self.assertTrue(line, inst.stdout)
        return tag, line[0].split(" ", 1)[1]

    def runner(self, js, res, cmd, wait=True, timeout=60):
        p = subprocess.Popen(["bash", os.path.join(self.box, "bin", "box_persist_run.sh"), js, res, "--", "bash", "-c", cmd],
                             env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             preexec_fn=_terminal_signals)
        if not wait:
            return p
        out, err = p.communicate(timeout=timeout)
        return p.returncode, out, err

    def prefix(self, tag):
        return "measurements/box-jobs/%s/%s" % (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"), tag)

    def obj(self, tag, name):
        return self.srv.objects.get("%s/%s" % (self.prefix(tag), name))

    def whole(self, tag, name):
        """Upload `name` (final.tgz, 00.tgz, ...) as the box streamed it: its pieces <base>.NN.tgz concatenated in
        order (tools/box_persist_run.sh put_pieces); None when no piece landed."""
        parts, i = [], 0
        while True:
            b = self.obj(tag, box_persist.piece_name(name, i))
            if b is None:
                break
            parts.append(b)
            i += 1
        return b"".join(parts) if parts else None

    def manifest(self, tag):
        b = self.obj(tag, "manifest.json")
        self.assertIsNotNone(b, "no manifest.json landed")
        return json.loads(b.decode())

    def plog(self, res):
        with open(os.path.join(res, "persist.log")) as fh:
            return fh.read()

    def wait_for(self, cond, secs=20):
        t = time.time()
        while time.time() - t < secs:
            if cond():
                return True
            time.sleep(0.1)
        return False


# ---------------------------------------------------------------- the tests
class TestSigning(Base):
    def test_aws_presign_known_answer(self):
        # the AWS SigV4 documentation's presigned GET example (query auth, UNSIGNED-PAYLOAD, host only)
        u = box_persist.sigv4_query("GET", "https", "examplebucket.s3.amazonaws.com", "/test.txt",
                                    "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                                    "20130524T000000Z", 86400, region="us-east-1")
        self.assertTrue(u.endswith("X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"), u)

    def test_mint_json(self):
        r = self.tool("mint", "--tag", "m1", "--slots", "3", "--every-min", "5", "--days", "2", "--keep", "out/bin/*")
        p = r.stdout.strip()
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
        with open(p) as fh:
            text = fh.read()
        j = json.loads(text)
        for k in ("slot.00.p00.put", "slot.00.p00.sha.put", "slot.02.sha.put", "final.p00.put", "final.p00.get",
                  "final.sha.put", "manifest.put"):
            self.assertIn(k, j)
        self.assertNotIn("slot.03.sha.put", j)
        # 8 GB in 3800 MB pieces by default: 3 piece URLs per upload, and no single-object URL is minted
        self.assertEqual(j["pieces"], "3")
        self.assertIn("final.p02.put", j)
        self.assertNotIn("final.p03.put", j)
        self.assertNotIn("final.put", j)
        self.assertEqual(j["every_sec"], "300")
        self.assertEqual(j["keeps"], "out/bin/*")
        self.assertNotIn("excludes", j)
        self.assertIn("/%s/measurements/box-jobs/" % BUCKET, j["final.p00.put"])
        self.assertIn("/final.00.tgz?", j["final.p00.put"])
        self.assertNotIn(SECRET, text)
        self.assertEqual(len(text.strip().splitlines()), len(j) + 2)     # one key per line (the box reads it with sed)
        self.assertIn("\tm1\t", open(os.path.join(self.w, "home", "index.tsv")).read())
        self.assertNotEqual(self.tool("mint", "--tag", "m1", check=False).returncode, 0, "a reused tag must be refused")
        # remint keeps the tag, date and prefix, mints more pieces, keeps the old json beside the new one
        r = self.tool("remint", "--tag", "m1", "--slots", "3", "--max-total-gb", "200")
        self.assertEqual(r.stdout.strip(), p)
        j2 = json.load(open(p))
        self.assertEqual((j2["tag"], j2["date"], j2["prefix"]), (j["tag"], j["date"], j["prefix"]))
        self.assertEqual(j2["pieces"], str(-(-200 * 1024 // 3800)))
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
        self.assertTrue([f for f in os.listdir(os.path.dirname(p)) if f.startswith("persist.json.prev-")])
        self.assertEqual(open(os.path.join(self.w, "home", "index.tsv")).read().count("\tm1\t"), 1)
        self.assertEqual(self.tool("mint", "--tag", "m1", "--force").returncode, 0, "mint --force is remint")
        self.assertNotEqual(self.tool("remint", "--tag", "never-minted", check=False).returncode, 0)
        self.assertNotEqual(self.tool("mint", "--tag", "m3", "--max-mb", "0.05", check=False).returncode, 0,
                            "over 100 piece URLs per upload is refused")
        self.assertNotEqual(self.tool("mint", "--tag", "m2", "--days", "8", check=False).returncode, 0, "over 7 days")
        self.assertNotEqual(self.tool("mint", "--tag", "bad/tag", check=False).returncode, 0)


class TestRun(Base):
    def test_success_final_upload(self):
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        rc, out, _ = self.runner(js, res, 'echo hello; echo data > "$MOJOLEARN_RESULTS_DIR/out.txt"; exit 3')
        self.assertEqual(rc, 3, "the command's exit status passes through")
        self.assertIn("hello", out, "output still streams to stdout")
        fin = self.whole(tag, "final.tgz")
        self.assertIsNotNone(fin)
        self.assertEqual(self.obj(tag, "final.tgz.sha256").decode().split()[0], sh256(fin))
        self.assertEqual(self.obj(tag, "final.00.tgz.sha256").decode().split()[0], sh256(self.obj(tag, "final.00.tgz")))
        self.assertIsNone(self.obj(tag, "final.tgz"), "no single-object upload: the stream is cut in pieces")
        names = tar_names(fin)
        self.assertIn("out.txt", names)
        self.assertIn("command.log", names)
        m = self.manifest(tag)
        self.assertEqual((m["state"], m["exit"]), ("final", "3"))
        self.assertEqual(m["uploads"][-1]["sha256"], sh256(fin))
        self.assertEqual([x["name"] for x in m["uploads"][-1]["pieces"]], ["final.00.tgz"])
        log = self.plog(res)
        self.assertIn("UPLOADED name=final.tgz", log)
        self.assertIn("READBACK-OK name=final.tgz", log)
        self.assertFalse(os.listdir(os.path.join(self.box, "active")), "the job is unregistered at its end")

    def test_slot_rotation(self):
        tag, js = self.stage(every_sec=1, slots=2)
        res = os.path.join(self.w, "res")
        # The job runs until three periodic slot uploads have landed, not for a fixed time: on a loaded box (a
        # CPU pod running every test file at once) one upload cycle took about 4 s, so a fixed 5.5 s job saw two.
        flag = os.path.join(self.w, "done.flag")
        p = self.runner(js, res, "while [ ! -e %s ]; do sleep 0.1; done" % flag, wait=False)
        slot_puts = lambda: sum(1 for x in self.srv.log if x[0] == "PUT" and x[1].endswith(("/00.00.tgz", "/01.00.tgz")))
        landed = self.wait_for(lambda: slot_puts() >= 3, secs=90)
        open(flag, "w").close()
        p.communicate(timeout=60)
        self.assertTrue(landed, "three periodic uploads within 90 s")
        self.assertEqual(p.returncode, 0)
        m = self.manifest(tag)
        periodic = [u["name"] for u in m["uploads"] if u["label"] == "periodic"]
        self.assertGreaterEqual(len(periodic), 3, m)
        self.assertEqual(periodic[:3], ["00.tgz", "01.tgz", "00.tgz"])
        self.assertIsNotNone(self.whole(tag, "00.tgz"))
        self.assertIsNotNone(self.whole(tag, "01.tgz"))
        self.assertIsNone(self.whole(tag, "02.tgz"))
        self.assertEqual(self.obj(tag, "01.tgz.sha256").decode().split()[0], sh256(self.whole(tag, "01.tgz")))
        self.assertEqual(m["uploads"][-1]["name"], "final.tgz")

    def test_results_bundle_allow_list(self):
        # AGENTS.md "What a run keeps" (2026-12-04): only the results bundle leaves the box: results kept whole, long
        # logs as their tail + first error block + marker lines, pinned paths whole, everything else dropped
        tag, js = self.stage(extra=("--keep", "pinned/*"))
        res = os.path.join(self.w, "res")
        for d in ("venv/lib", ".pixi/envs", "artifacts", ".cache", "keep", "sub/__pycache__", "pinned", "evidence/cpu/smoke"):
            os.makedirs(os.path.join(res, d), exist_ok=True)
        files = {"venv/lib/x.json": "x", ".pixi/envs/y.json": "y", "artifacts/m.whl": "w", "artifacts/notes.txt": "n",
                 ".cache/z.json": "z", "keep/real.json": "{}", "keep/rows.tsv": "a\tb\n", "sub/__pycache__/c.pyc": "c",
                 "sub/a.py": "src", "my.persist.json": "{}", "ts-urls.tsv": "secret", "model.npz": "arr",
                 "src.tar.gz": "tgz", "pinned/run_gpu": "\x7fELFbinary", "evidence/cpu/smoke/job.log": "e\n" * 500,
                 "status": "ok", "small.log": "short log\n", "job.exit": "0\n"}
        for rel, body in files.items():
            with open(os.path.join(res, rel), "w") as fh:
                fh.write(body)
        with open(os.path.join(res, "persist-keep.txt"), "w") as fh:
            fh.write("# the job's own pins\nartifacts/m.whl\n")
        with open(os.path.join(res, "long.log"), "w") as fh:
            for i in range(3000):
                fh.write("row %d\n" % i)
                if i == 10:
                    fh.write("Traceback (most recent call last):\n  boom\n")
                if i == 1500:
                    fh.write("RECORDED lane-x rc=0 admissible=yes\n")
        shutil.copy(js, os.path.join(res, "persist.json"))
        rc, _, _ = self.runner(js, res, "true")
        self.assertEqual(rc, 0)
        fin = self.whole(tag, "final.tgz")
        names = [n for n in tar_names(fin) if n not in ("", ".")]
        for n in names:
            for bad in ("venv", ".pixi", ".cache", "__pycache__", "persist.json", "ts-urls", ".npz", ".tar.gz", "a.py"):
                self.assertNotIn(bad, n, names)
        for good in ("keep/real.json", "keep/rows.tsv", "artifacts/notes.txt", "artifacts/m.whl", "pinned/run_gpu",
                     "evidence/cpu/smoke/job.log", "status", "small.log", "job.exit", "persist.log", "command.log",
                     "long.log", "persist-bundle.tsv", "persist-keep.txt"):
            self.assertIn(good, names)
        with tarfile.open(fileobj=io.BytesIO(fin)) as tf:
            tail = tf.extractfile("./long.log").read().decode()
            self.assertEqual(tf.extractfile("./evidence/cpu/smoke/job.log").read(), b"e\n" * 500, "evidence is pinned whole")
            self.assertEqual(tf.extractfile("./small.log").read(), b"short log\n")
            rows = tf.extractfile("./persist-bundle.tsv").read().decode()
        self.assertTrue(tail.startswith("# box_persist: long.log is "), tail[:200])
        self.assertIn("Traceback (most recent call last):", tail)
        self.assertIn("RECORDED lane-x rc=0 admissible=yes", tail)
        self.assertIn("row 2999", tail)
        self.assertNotIn("row 700\n", tail)
        self.assertLess(len(tail), 16 * 1024)
        self.assertIn("long.log\ttail\t", rows)
        self.assertIn("model.npz\tdrop\t", rows)
        self.assertIn("pinned/run_gpu\tpin\t", rows)
        self.assertIn("ts-urls.tsv\tsecret\t", rows)
        self.assertRegex(self.plog(res), r"BUNDLE files=\d+ kept=\d+ tailed=\d+ pinned=3 dropped=\d+")
        self.assertFalse(os.path.exists(os.path.join(self.box, "state", tag, "bundle")), "the staged bundle is removed")

    def test_oversize_results(self):
        # a results file over PERSIST_RESULT_MAX_BYTES: JSON is dropped (OVERSIZE row), other text keeps its tail
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        os.makedirs(res)
        with open(os.path.join(res, "big.json"), "w") as fh:
            fh.write("[" + "0," * 5000 + "0]")
        with open(os.path.join(res, "big.txt"), "w") as fh:
            fh.write("".join("t%d\n" % i for i in range(5000)))
        self.env["PERSIST_RESULT_MAX_BYTES"] = "4096"
        try:
            rc, _, _ = self.runner(js, res, "true")
        finally:
            self.env.pop("PERSIST_RESULT_MAX_BYTES", None)
        self.assertEqual(rc, 0)
        fin = self.whole(tag, "final.tgz")
        names = tar_names(fin)
        self.assertNotIn("big.json", names)
        self.assertIn("big.txt", names)
        with tarfile.open(fileobj=io.BytesIO(fin)) as tf:
            self.assertIn("big.json\toversize\t", tf.extractfile("./persist-bundle.tsv").read().decode())
            self.assertIn("t4999", tf.extractfile("./big.txt").read().decode())

    def test_bundle_mode_on_any_dir(self):
        # `--bundle <dir> <out>` builds the same bundle anywhere (the Mac's results dirs), with PERSIST_KEEPS pins
        src, out = os.path.join(self.w, "src"), os.path.join(self.w, "out")
        os.makedirs(os.path.join(src, "w"))
        for rel, body in (("r.json", "{}"), ("w/m.bin", "b"), ("w/k.npz", "k")):
            with open(os.path.join(src, rel), "w") as fh:
                fh.write(body)
        r = subprocess.run(["bash", os.path.join(HERE, "box_persist_run.sh"), "--bundle", src, out],
                           env=dict(self.env, PERSIST_KEEPS="w/k.npz"), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("BUNDLE files=3 kept=1 tailed=0 pinned=1 dropped=1", r.stdout)
        got = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs)
        self.assertEqual(got, ["persist-bundle.tsv", "r.json", "w/k.npz"])

    def test_streamed_in_pieces_one_on_disk(self):
        # a results dir larger than max_bytes leaves the box WHOLE, streamed in max_bytes pieces with at most one
        # piece on the box's disk at a time (2026-11-14: the staging tarball of a 27 GB results dir could never be
        # built on the full 80 GB pod); nothing is left out and no PERSIST_TRUNCATED note is written
        tag, js = self.stage(extra=("--max-mb", "0.05", "--max-total-gb", "0.001", "--keep", "huge.bin",
                                    "--keep", "ev/*"))
        res = os.path.join(self.w, "res")
        os.makedirs(os.path.join(res, "ev"))
        big = os.urandom(200000)
        for name in ("ev/a run.tar.gz", "huge.bin"):
            with open(os.path.join(res, name), "wb") as fh:
                fh.write(big)
        with open(os.path.join(res, "BOARD.md"), "w") as fh:
            fh.write("board")
        state = os.path.join(self.box, "state", tag)
        calls, disk = os.path.join(self.w, "tar.calls"), os.path.join(self.w, "disk.lst")
        shim = os.path.join(self.w, "shim")
        os.makedirs(shim)
        with open(os.path.join(shim, "tar"), "w") as fh:
            fh.write('#!/bin/bash\necho "$*" >> %s\nexec %s "$@"\n' % (calls, shutil.which("tar")))
        # every PUT records the bytes on the box's state dir at that moment: the piece being sent, nothing more
        # (the staged bundle/ is hard links to the results dir, no second copy, so it is not counted)
        with open(os.path.join(shim, "curl"), "w") as fh:
            fh.write('#!/bin/bash\nfind %s -path %s/bundle -prune -o -type f -exec cat {} + 2>/dev/null | wc -c >> %s\n'
                     'exec %s "$@"\n' % (state, state, disk, shutil.which("curl")))
        for f in ("tar", "curl"):
            os.chmod(os.path.join(shim, f), 0o755)
        self.env["PATH"] = shim + os.pathsep + self.env.get("PATH", os.environ["PATH"])
        rc, _, _ = self.runner(js, res, "true")
        self.assertEqual(rc, 0, self.plog(res))
        fin = self.whole(tag, "final.tgz")
        with tarfile.open(fileobj=io.BytesIO(fin)) as tf:
            self.assertEqual(tf.extractfile("./huge.bin").read(), big)
            self.assertEqual(tf.extractfile("./ev/a run.tar.gz").read(), big)
        self.assertIn("BOARD.md", tar_names(fin))
        self.assertNotIn("PERSIST_TRUNCATED.txt", tar_names(fin))
        self.assertFalse(os.path.exists(os.path.join(res, "PERSIST_TRUNCATED.txt")))
        m = self.manifest(tag)
        pieces = m["uploads"][-1]["pieces"]
        piece_bytes = 12 * 4096                    # 0.05 MiB rounded down to whole 4 KiB blocks
        self.assertGreaterEqual(len(pieces), 3, m)
        self.assertEqual([x["name"] for x in pieces], ["final.%02d.tgz" % i for i in range(len(pieces))])
        self.assertTrue(all(x["bytes"] == piece_bytes for x in pieces[:-1]), pieces)
        self.assertEqual(sum(x["bytes"] for x in pieces), len(fin))
        self.assertEqual(m["uploads"][-1]["sha256"], sh256(fin))
        for x in pieces:
            self.assertEqual(self.obj(tag, x["name"] + ".sha256").decode().split()[0], x["sha256"])
            self.assertEqual(sh256(self.obj(tag, x["name"])), x["sha256"])
        with open(calls) as fh:
            self.assertEqual(len([ln for ln in fh if "-cf -" in ln]), 1, "one streamed tar per snapshot")
        with open(disk) as fh:
            seen = [int(x) for x in fh.read().split()]
        self.assertTrue(seen)
        # the piece, its sidecar, the job's small state files: never two pieces, never the whole stream
        self.assertLess(max(seen), 2 * piece_bytes, seen)
        self.assertLess(max(seen), len(fin), seen)
        self.assertFalse(os.path.exists(os.path.join(state, "piece")))
        self.assertIn("pieces=%d" % len(pieces), self.plog(res))

    def test_over_budget_is_refused_and_kept_active(self):
        # more pieces than were minted: the upload fails loudly (OVER-BUDGET) and the job stays registered for
        # --flush-all; a remint with a larger --max-total-gb under the same tag then lands the whole results dir
        tag, js = self.stage(extra=("--max-mb", "0.05", "--max-total-gb", "0.00004", "--keep", "huge.bin"))
        with open(js) as fh:
            self.assertEqual(json.load(fh)["pieces"], "1")
        res = os.path.join(self.w, "res")
        os.makedirs(res)
        with open(os.path.join(res, "huge.bin"), "wb") as fh:
            fh.write(os.urandom(200000))
        rc, _, _ = self.runner(js, res, "true")
        self.assertEqual(rc, 0)
        log = self.plog(res)
        self.assertIn("OVER-BUDGET name=final.tgz", log)
        self.assertIn("KEPT-ACTIVE", log)
        self.assertNotIn("UPLOADED name=final.tgz", log)
        self.assertTrue(os.path.exists(os.path.join(self.box, "active", tag + ".env")))
        r = self.tool("prepare", "--tag", tag, "--force", "--slots", "2", "--days", "1", "--box-root", self.box,
                      "--max-mb", "0.05", "--max-total-gb", "0.001", "--keep", "huge.bin")
        inst = subprocess.run(["bash", "-s"], input=r.stdout, capture_output=True, text=True, env=self.env)
        self.assertEqual(inst.returncode, 0, inst.stderr)
        r = subprocess.run(["bash", os.path.join(self.box, "bin", "box_persist_run.sh"), "--flush-all", "30"],
                           env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with tarfile.open(fileobj=io.BytesIO(self.whole(tag, "final.tgz"))) as tf:
            self.assertEqual(len(tf.extractfile("./huge.bin").read()), 200000)
        dest = os.path.join(self.w, "fetched")
        r = self.tool("fetch", "--tag", tag, "--dest", dest, "--extract")
        self.assertIn("VERIFIED final.tgz", r.stdout)
        self.assertEqual(os.path.getsize(os.path.join(dest, "final", "huge.bin")), 200000)

    def _signal(self, sig, code):
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        marker = os.path.join(self.w, "child.pid")
        p = self.runner(js, res, 'echo $$ > %s; echo partial > "$MOJOLEARN_RESULTS_DIR/p.txt"; sleep 60' % marker, wait=False)
        self.assertTrue(self.wait_for(lambda: os.path.exists(os.path.join(res, "p.txt"))))
        p.send_signal(sig)
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, code)
        fin = self.whole(tag, "final.tgz")
        self.assertIsNotNone(fin, "the trap uploads final.tgz")
        self.assertIn("p.txt", tar_names(fin))
        m = self.manifest(tag)
        self.assertEqual(m["exit"], str(code))
        self.assertIn("signal=", m["why"])
        child = int(open(marker).read())
        self.assertTrue(self.wait_for(lambda: not _alive(child), 10), "the command was stopped")

    def test_term_trap(self):
        self._signal(signal.SIGTERM, 143)

    def test_int_trap(self):
        self._signal(signal.SIGINT, 130)

    def test_term_during_periodic_upload(self):
        # the trap's final upload must not wait on the lock of the periodic upload it interrupted
        tag, js = self.stage(every_sec=1)
        res = os.path.join(self.w, "res")
        self.srv.put_delay = 1.5
        p = self.runner(js, res, "sleep 60", wait=False)
        self.assertTrue(self.wait_for(lambda: any(x[0] == "PUT" for x in self.srv.log) or
                                      os.path.exists(os.path.join(self.box, "state", tag, "lock")), 20))
        self.assertTrue(self.wait_for(lambda: os.path.exists(os.path.join(self.box, "state", tag, "lock")), 20))
        p.send_signal(signal.SIGTERM)
        t0 = time.time()
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, 143)
        self.assertLess(time.time() - t0, 30, "the final upload did not wait on its own lock")
        self.assertIsNotNone(self.whole(tag, "final.tgz"), self.plog(res))

    def test_hup_ignored(self):
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        p = self.runner(js, res, 'sleep 2; echo survived > "$MOJOLEARN_RESULTS_DIR/s.txt"', wait=False)
        time.sleep(0.7)
        p.send_signal(signal.SIGHUP)
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0, "an ssh drop (HUP) does not stop the job")
        self.assertIn("s.txt", tar_names(self.whole(tag, "final.tgz")))

    def test_flush_all(self):
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        p = self.runner(js, res, 'echo mid > "$MOJOLEARN_RESULTS_DIR/mid.txt"; sleep 60', wait=False)
        try:
            self.assertTrue(self.wait_for(lambda: os.path.exists(os.path.join(res, "mid.txt"))))
            self.assertTrue(os.path.exists(os.path.join(self.box, "active", tag + ".env")))
            r = subprocess.run(["bash", os.path.join(self.box, "bin", "box_persist_run.sh"), "--flush-all", "30"],
                               env=self.env, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("flush-all done", r.stdout)
            self.assertIn("mid.txt", tar_names(self.whole(tag, "final.tgz")))
            self.assertEqual(self.manifest(tag)["state"], "flushed")
            self.assertIsNone(p.poll(), "the job keeps running after a flush")
        finally:
            p.terminate()
            p.communicate(timeout=60)
        self.assertEqual(self.manifest(tag)["state"], "final")

    def test_flush_all_no_jobs(self):
        self.stage()
        r = subprocess.run(["bash", os.path.join(self.box, "bin", "box_persist_run.sh"), "--flush-all", "5"],
                           env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0)
        self.assertIn("no active jobs", r.stdout)

    def test_expired_urls(self):
        tag, js = self.stage()
        with open(js) as fh:
            j = json.load(fh)
        j["expires_epoch"] = str(int(time.time()) - 100)
        os.chmod(js, 0o600)
        with open(js, "w") as fh:
            fh.write(box_persist.flat_json(j))
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, "echo ok")
        self.assertEqual(rc, 0, "the command runs regardless")
        self.assertIn("EXPIRED", self.plog(res))
        self.assertEqual([x for x in self.srv.log if x[0] == "PUT"], [], "nothing is sent past the expiry")

    def test_server_rejects_expired(self):
        tag, js = self.stage()
        self.srv.clock_offset = 2 * 86400          # the URLs (1 day) are past their expiry at the server
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, "exit 0")
        self.assertEqual(rc, 0)
        self.assertIn("REJECTED name=final.00.tgz http=403", self.plog(res))
        self.assertIsNone(self.whole(tag, "final.tgz"))

    def test_unreachable_endpoint(self):
        self.env["MOJOLEARN_R2_ENDPOINT"] = "http://127.0.0.1:9"
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, "exit 5")
        self.assertEqual(rc, 5)
        self.assertIn("FAILED name=final.00.tgz http=000", self.plog(res))
        # the failed upload's piece is deleted (staging tarballs filled an 80 GB pod on 2026-11-13)
        self.assertFalse(os.path.exists(os.path.join(self.box, "state", tag, "piece")))

    def test_failed_final_retried_by_flush_all(self):
        tag, js = self.stage()
        self.srv.fail_puts = 100                   # every PUT fails: the final does not land
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, "echo late > \"$MOJOLEARN_RESULTS_DIR/l.txt\"; exit 2")
        self.assertEqual(rc, 2)
        self.assertIn("KEPT-ACTIVE", self.plog(res))
        self.assertTrue(os.path.exists(os.path.join(self.box, "active", tag + ".env")))
        self.srv.fail_puts = 0                     # the box's dead-man path: flush-all before the delete
        r = subprocess.run(["bash", os.path.join(self.box, "bin", "box_persist_run.sh"), "--flush-all", "30"],
                           env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("l.txt", tar_names(self.whole(tag, "final.tgz")))
        self.assertTrue(self.wait_for(lambda: not os.path.exists(os.path.join(self.box, "active", tag + ".env")), 5),
                        "a flushed job that already ended is unregistered")

    def test_retry_after_5xx(self):
        tag, js = self.stage()
        self.srv.fail_puts = 1                     # curl --retry covers one transient 500
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, "true")
        self.assertEqual(rc, 0)
        self.assertIsNotNone(self.whole(tag, "final.tgz"), self.plog(res))


class TestFetch(Base):
    def test_fetch_verify_and_tamper(self):
        tag, js = self.stage(every_sec=1, slots=2)
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, 'echo result > "$MOJOLEARN_RESULTS_DIR/r.txt"; sleep 2.5')
        self.assertEqual(rc, 0)
        dest = os.path.join(self.w, "fetched")
        r = self.tool("fetch", "--tag", tag, "--dest", dest, "--all", "--extract")
        self.assertIn("MANIFEST state=final exit=0", r.stdout)
        self.assertIn("VERIFIED final.tgz", r.stdout)
        self.assertIn("VERIFIED 00.tgz", r.stdout)
        with open(os.path.join(dest, "final", "r.txt")) as fh:
            self.assertEqual(fh.read().strip(), "result")
        # the extracted tarballs are not kept beside their trees (R2 keeps the verified objects) ...
        self.assertIn("DROPPED", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(dest, "final.tgz")))
        self.assertFalse(os.path.exists(os.path.join(dest, "00.tgz")))
        # ... unless the caller reads the tarball itself (--keep-tarball)
        keep = os.path.join(self.w, "fetched-keep")
        r = self.tool("fetch", "--tag", tag, "--dest", keep, "--extract", "--keep-tarball")
        self.assertNotIn("DROPPED", r.stdout)
        self.assertTrue(os.path.exists(os.path.join(keep, "final.tgz")))
        self.assertTrue(os.path.exists(os.path.join(keep, "final", "r.txt")))
        r = self.tool("fetch", "--tag", tag, "--list")
        self.assertIn("LANDED final.tgz", r.stdout)
        self.assertNotIn("VERIFIED", r.stdout)
        self.srv.objects["%s/final.00.tgz" % self.prefix(tag)] = b"tampered"
        r = self.tool("fetch", "--tag", tag, "--dest", os.path.join(self.w, "f2"), check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("VERIFY-FAILED final.00.tgz", r.stdout)
        self.assertIn("VERIFY-FAILED final.tgz", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.w, "f2", "final.tgz")), "no partial final.tgz is left")

    def test_pin_copies_under_pinned_and_fetch_reads_it(self):
        # box_persist.py pin: every object of the job under pinned/ (the 30-day rule of tools/r2_lifecycle.py does
        # not cover it), verified; once the job's own objects expire, fetch reads the pinned copy
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        rc, _, _ = self.runner(js, res, 'echo result > "$MOJOLEARN_RESULTS_DIR/r.txt"')
        self.assertEqual(rc, 0)
        r = self.tool("pin", "--tag", tag)
        self.assertNotIn("PIN-FAILED", r.stdout)
        own = [k for k in self.srv.objects if k.startswith(self.prefix(tag) + "/")]
        self.assertTrue(own)
        for k in own:
            self.assertEqual(self.srv.objects.get(box_persist.PIN_ROOT + "/" + k), self.srv.objects[k], k)
            self.assertIn("PINNED %s/%s" % (box_persist.PIN_ROOT, k), r.stdout)
        self.assertIn("\t%s\t" % tag, open(os.path.join(self.w, "home", "pinned.tsv")).read())
        for k in own:                       # the lifecycle rule expired the job's own objects
            del self.srv.objects[k]
        dest = os.path.join(self.w, "fetched")
        r = self.tool("fetch", "--tag", tag, "--dest", dest, "--extract")
        self.assertIn("PINNED-COPY pinned/", r.stdout)
        self.assertIn("VERIFIED final.tgz", r.stdout)
        with open(os.path.join(dest, "final", "r.txt")) as fh:
            self.assertEqual(fh.read().strip(), "result")
        # a job with nothing in R2 pins nothing and fails loudly
        r = self.tool("pin", "--tag", "never-ran", "--date", "2026-01-01", check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("PIN-FAILED", r.stdout)

    def test_fetch_extract_skips_absolute_symlink(self):
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        self.runner(js, res, "true")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            link = tarfile.TarInfo("out/tmp/pytest-of-root/pytest-0/test_xcurrent")
            link.type = tarfile.SYMTYPE
            link.linkname = "/tmp/pytest-of-root/pytest-0/test_x0"
            tf.addfile(link)
            data = b"PASS\n"
            reg = tarfile.TarInfo("out/gate-smoke.json")
            reg.size = len(data)
            tf.addfile(reg, io.BytesIO(data))
        body = buf.getvalue()
        self.srv.objects["%s/final.tgz" % self.prefix(tag)] = body
        self.srv.objects["%s/final.tgz.sha256" % self.prefix(tag)] = (
            hashlib.sha256(body).hexdigest() + "  final.tgz\n").encode()
        dest = os.path.join(self.w, "fx")
        r = self.tool("fetch", "--tag", tag, "--dest", dest, "--extract", check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SKIPPED out/tmp/pytest-of-root/pytest-0/test_xcurrent (symbolic link", r.stdout)
        self.assertIn("EXTRACTED final.tgz", r.stdout)
        with open(os.path.join(dest, "final", "out", "gate-smoke.json")) as fh:
            self.assertEqual(fh.read(), "PASS\n")
        self.assertFalse(os.path.lexists(os.path.join(dest, "final", "out", "tmp", "pytest-of-root", "pytest-0",
                                                      "test_xcurrent")))

    def test_fetch_without_manifest(self):
        tag, js = self.stage()
        res = os.path.join(self.w, "res")
        self.runner(js, res, "true")
        del self.srv.objects["%s/manifest.json" % self.prefix(tag)]
        r = self.tool("fetch", "--tag", tag, "--dest", os.path.join(self.w, "f"))
        self.assertIn("MANIFEST missing", r.stdout)
        self.assertIn("VERIFIED final.tgz", r.stdout)

    def test_fetch_nothing(self):
        tag, _ = self.stage()
        r = self.tool("fetch", "--tag", tag, "--list", check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOTHING LANDED", r.stdout)


class TestTlsContext(unittest.TestCase):
    """The pixi Python reported "http 0" for every R2 GET until SSL_CERT_FILE was set by hand (0.8.65)."""

    def setUp(self):
        self.saved = os.environ.pop("SSL_CERT_FILE", None)

    def tearDown(self):
        os.environ.pop("SSL_CERT_FILE", None)
        if self.saved is not None:
            os.environ["SSL_CERT_FILE"] = self.saved

    def test_a_named_bundle_wins(self):
        import ssl
        seen = []
        real = ssl.create_default_context
        try:
            ssl.create_default_context = lambda cafile=None, **k: seen.append(cafile) or real()
            with tempfile.NamedTemporaryFile(suffix=".pem") as f:
                os.environ["SSL_CERT_FILE"] = f.name
                box_persist.tls_context()
                self.assertEqual(seen, [f.name])
        finally:
            ssl.create_default_context = real

    def test_some_bundle_is_named_without_the_variable(self):
        import ssl
        seen = []
        real = ssl.create_default_context
        try:
            ssl.create_default_context = lambda cafile=None, **k: seen.append(cafile) or real()
            box_persist.tls_context()
        finally:
            ssl.create_default_context = real
        self.assertEqual(len(seen), 1)
        if any(os.path.isfile(p) for p in box_persist._SYSTEM_CA_BUNDLES):
            self.assertIsNotNone(seen[0])


class TestOptOut(Base):
    def test_opt_out(self):
        r = self.tool("opt-out", "--tool", "x", "--detail", "d1", check=False)
        self.assertEqual(r.returncode, 1)
        self.assertIn("REFUSED", r.stderr)
        self.env["MOJOLEARN_ALLOW_UNPERSISTED"] = "1"
        r = self.tool("opt-out", "--tool", "x", "--detail", "d2", check=False)
        self.assertEqual(r.returncode, 0)
        log = open(os.path.join(self.w, "home", "unpersisted.log")).read()
        self.assertIn("REFUSED\td1", log)
        self.assertIn("ALLOWED\td2", log)


class TestEntryPoints(Base):
    """do_amd_steward.sh run and dev_pod.sh run, with an ssh shim that runs the box command locally."""

    def shim(self):
        b = os.path.join(self.w, "bin")
        os.makedirs(b, exist_ok=True)
        with open(os.path.join(b, "ssh"), "w") as fh:
            fh.write('#!/bin/bash\n# test shim: drop ssh options and the target, run the command here\n'
                     'while [ $# -gt 0 ]; do case "$1" in -o|-p|-i) shift 2 ;; -t|-tt|-T) shift ;; *) break ;; esac; done\n'
                     'shift\nc="$*"\n[ -z "${SHIM_TREE:-}" ] || c=${c//\\/root\\/mojolearn/$SHIM_TREE}\nexec bash -c "$c"\n')
        os.chmod(os.path.join(b, "ssh"), 0o755)
        tree = os.path.join(self.w, "tree")
        os.makedirs(tree, exist_ok=True)
        self.env.update(PATH=b + ":" + self.env["PATH"], MOJOLEARN_BOX_PERSIST_ROOT=self.box)
        return tree

    def landed_tags(self):
        return sorted({k.split("/")[3] for k in self.srv.objects if k.endswith("/final.00.tgz")})

    def test_do_amd_steward_run(self):
        tree = self.shim()
        st = os.path.join(self.w, "steward")
        os.makedirs(st)
        with open(os.path.join(st, "state.env"), "w") as fh:
            fh.write("DROPLET_ID=1\nIP=127.0.0.1\n")
        script = os.path.join(ROOT, "tools", "do_amd_steward.sh")
        env = dict(self.env, MOJOLEARN_STEWARD_DO_STATE=st, SHIM_TREE=tree)   # the shim maps /root/mojolearn to the tree
        r = subprocess.run(["bash", script, "run", "stw", "out", 'echo steward-job > "$MOJOLEARN_RESULTS_DIR/x.txt"; echo hi'],
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        tags = self.landed_tags()
        self.assertEqual(len(tags), 1, tags)
        self.assertTrue(tags[0].startswith("stw-"))
        self.assertIn("x.txt", tar_names(self.whole(tags[0], "final.tgz")))
        self.assertTrue(os.path.exists(os.path.join(tree, "out", "x.txt")), "the results dir is relative to the tree")
        self.assertIn("hi", r.stdout)
        r = subprocess.run(["bash", script, "run", "--no-persist", "stw", "out", "true"],
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0, "--no-persist refuses without MOJOLEARN_ALLOW_UNPERSISTED=1")

    def test_dev_pod_run(self):
        tree = self.shim()
        dps = os.path.join(self.w, "devpods")
        os.makedirs(os.path.join(dps, "lanex"))
        with open(os.path.join(dps, "lanex", "state.env"), "w") as fh:
            fh.write("PROVIDER=runpod\nVENDOR=nvidia\nPOD_ID=fake\nSSH_TARGET='-p 22 root@127.0.0.1'\nBOX_DIR=%s\nBOX_SUDO=0\nBOX_ENV=\n" % tree)
        env = dict(self.env, MOJOLEARN_DEVPOD_STATE=dps, MOJOLEARN_AMD_CENTRAL_CONF=os.path.join(self.w, "none"))
        script = os.path.join(ROOT, "tools", "dev_pod.sh")
        r = subprocess.run(["bash", script, "run", "lanex", "--results", "myres", 'echo devpod > "$MOJOLEARN_RESULTS_DIR/d.txt"; exit 7'],
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 7, r.stderr[-1500:])
        tags = self.landed_tags()
        self.assertEqual(len(tags), 1, (tags, r.stderr[-800:]))
        self.assertTrue(tags[0].startswith("dp-lanex-"))
        self.assertTrue(os.path.exists(os.path.join(tree, "myres", "d.txt")), "a relative --results is in the tree")
        self.assertIn("d.txt", tar_names(self.whole(tags[0], "final.tgz")))
        r = subprocess.run(["bash", script, "run", "lanex", "--no-persist", "true"], env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        r = subprocess.run(["bash", script, "run", "lanex", "--no-persist", "true"],
                           env=dict(env, MOJOLEARN_ALLOW_UNPERSISTED="1"), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])


class TestHooks(unittest.TestCase):
    """every self-destruct path flushes before its delete; every entry point stages persistence"""

    def read(self, f):
        with open(os.path.join(HERE, f)) as fh:
            return fh.read()

    def test_selfdestruct_paths_flush_before_delete(self):
        # (2026-12-19) the on-box self-destruct unit of a droplet and of a Hot Aisle VM is one template,
        # tools/deadman_lib.sh `deadman_box_unit`: its flush is checked there, and both tools must take it from there
        for f, delete in (("runpod_guard.sh", "-X DELETE"), ("gpu_queue_box.sh", "-X DELETE"),
                          ("deadman_lib.sh", "-X DELETE '@URL@'")):
            s = self.read(f)
            i, j = s.find("--flush-all"), s.find(delete)
            self.assertGreater(i, 0, f)
            self.assertLess(i, j, "%s: the flush comes before the delete" % f)
        for f, call in (("do_amd_steward.sh", 'deadman_box_unit "$G" "$DO_API/droplets/$1"'),
                        ("hotaisle_vm_lib.sh", 'deadman_box_unit "$2" "$HA_API/teams/$HA_TEAM/$HA_RES/$1/?force=true"')):
            s = self.read(f)
            self.assertIn(call, s, f)
            self.assertNotIn("cat > /etc/systemd/system/mojolearn-selfkill.service", s, f)

    def test_entry_points_stage(self):
        for f, what in (("nvidia_central.sh", "bp_prepare \"nvc-$lane\""), ("do_amd_steward.sh", "bp_prepare \"$tag\""),
                        ("dev_pod.sh", "bp_prepare \"dp-$KEY\"")):
            self.assertIn(what, self.read(f), f)


def _terminal_signals():
    # The runner starts as it would from a terminal: SIGINT and SIGQUIT at their defaults. A test run started in the
    # background by a non-interactive shell (`cmd &`, as tools/ops/cpu_box_checks_job.sh starts the tool tests on the
    # box) inherits both IGNORED, and bash can neither trap nor reset a signal ignored on entry, so the INT trap under
    # test never ran and test_int_trap waited out its 60 s (box job nvc-cpuchk-20261120T174232Z-018cbd).
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGQUIT, signal.SIG_DFL)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--serve":
        s = FakeS3(int(sys.argv[2]), store_dir=sys.argv[3])
        print("fake S3 on port %d, bucket %s, objects under %s" % (s.server_address[1], BUCKET, sys.argv[3]), flush=True)
        s.serve_forever()
    else:
        unittest.main(verbosity=2)
