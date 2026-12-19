#!/usr/bin/env python3
"""tools/box_persist.py -- THE MAC SIDE of box-persisted jobs: every job on a rented RunPod or DigitalOcean box
writes its results to R2 FROM THE BOX, so they survive the Mac disconnecting (Andrew, 2026-10-26).

The R2 credentials never leave this Mac (~/.mojolearn_r2, or $MOJOLEARN_R2_CREDS). This tool signs presigned
PUT and GET URLs for one job's keys only and hands them to the box as a 0600 json on ssh stdin; the box runs
the job under tools/box_persist_run.sh, which uploads a tarball of the results directory's RESULTS BUNDLE (its
allow-list: results JSON/TSV, summaries, status, the probe, log tails, a failed row's error block; never binaries,
wheels, archives, arrays or full logs; AGENTS.md "What a run keeps") every few minutes and on any exit. The URLs
expire (at most 7 days, the SigV4 limit). Box-job objects in R2 expire after 30 days (tools/r2_lifecycle.py);
`pin` copies a job a board, the paper or a release needs under pinned/, which the rule does not cover.

  box_persist.py mint --tag TAG [--slots N] [--every-min M] [--days D] [--max-mb MB] [--max-total-gb GB]
                      [--readback final|all|none] [--keep PATTERN]... [--out PATH] [--tool NAME] [--force]
        writes the job's persist json (0600) to ~/mojolearn-evidence/box-persist/<tag>/persist.json and prints
        its path. Keys: measurements/box-jobs/<YYYY-MM-DD>/<tag>/{00..N-1}.tgz.sha256, final.tgz.sha256, the
        pieces <base>.{00..P-1}.tgz(.sha256) of each (P = ceil(GB*1024/MB), default 8 GB in 3800 MB pieces),
        manifest.json. --keep PATTERN pins paths of the results dir (a shell glob over the relative path, * crosses
        /) into the bundle whole: only what a board, the paper or a release reads back. A job may also list
        patterns in <results>/persist-keep.txt.
  box_persist.py prepare <mint options> [--box-root /root/box-persist]
        mint, then print a bash installer for the box on stdout: it writes box_persist_run.sh to
        <box-root>/bin/ and the json to <box-root>/jobs/<tag>/persist.json (0600) and prints
        BOX_PERSIST_STAGED <json path>. Pipe it to `ssh <box> bash -s`; nothing lands in any argv.
  box_persist.py fetch --tag TAG [--date YYYY-MM-DD] [--dest DIR] [--all|--list] [--extract [--keep-tarball]]
        reads the job's manifest.json from R2 and every sha256 sidecar, prints what landed (LANDED name sha
        bytes), downloads final.tgz (else the newest slot; --all: every object) and verifies each against its
        sidecar (VERIFIED / VERIFY-FAILED, exit 1 on any failure). --list downloads nothing. An upload streamed
        in pieces (final.00.tgz, final.01.tgz, ...) is downloaded piece by piece, each verified, and concatenated
        in order back into final.tgz. --extract unpacks each verified tarball into <dest>/<name without .tgz>/ and
        then deletes the local tarball (DROPPED line): it duplicates the extracted tree, and the verified object
        stays in R2 (2026-11-21: a 35 MB final.tgz sat beside its own extraction; results are kept, archives of
        what is already held are not). --keep-tarball keeps it, for a caller that reads the tarball itself.
  box_persist.py remint --tag TAG <mint options>
        re-mints the URLs of an existing job under the SAME tag, date and prefix (more pieces, a later expiry); the
        old json is kept as persist.json.prev-<utc>. `mint --force` does the same. Stage it on the box with
        `prepare --force` (the running job re-reads pieces and expiry before every upload).
  box_persist.py pin --tag TAG [--date YYYY-MM-DD]
        copies every object of the job (manifest, sidecars, pieces) from measurements/box-jobs/<date>/<tag>/ to
        pinned/measurements/box-jobs/<date>/<tag>/, verified by sha256 (PINNED / PIN-FAILED lines; exit 1 on any
        failure): the 30-day expiry of measurements/box-jobs/ never reaches it. fetch reads the pinned copy when
        the job's own objects are gone.
  box_persist.py expire [--days 30] [--apply]
        lists measurements/box-jobs/ and measurements/box-archive/ and deletes every object older than --days (never
        anything under pinned/), in parallel; prints EXPIRE counts and GB per prefix, then EXPIRED deleted/failed. A
        dry run unless --apply. tools/nvidia_central.sh down and tools/do_amd_steward.sh down run it with --apply once
        at their end (the R2 token cannot set a bucket lifecycle rule, so tools/r2_lifecycle.py apply is refused).
  box_persist.py opt-out --tool NAME --detail TEXT
        the explicit --no-persist path of the box entry points: always logged to
        ~/mojolearn-evidence/box-persist/unpersisted.log; exit 0 only with MOJOLEARN_ALLOW_UNPERSISTED=1.
  box_persist.py new-tag PREFIX
        prints PREFIX-<utc>-<random>, a fresh job tag.

The box entry points that use this by default: tools/nvidia_central.sh submit, tools/do_amd_steward.sh run,
tools/dev_pod.sh run. Environment: MOJOLEARN_PERSIST_HOME (local state, default
~/mojolearn-evidence/box-persist), MOJOLEARN_R2_CREDS, MOJOLEARN_R2_ENDPOINT (tests: a fake S3 at
http://host:port; path-style /<bucket>/<key> either way). Tests: tools/test_box_persist.py.
"""
import argparse
import datetime
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "box_persist_run.sh")
MAX_EXPIRY_SEC = 7 * 24 * 3600          # SigV4 presigned URLs: 7 days at most
MAX_PIECES = 100                        # piece objects <base>.00.tgz .. <base>.99.tgz per upload
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
KEY_ROOT = "measurements/box-jobs"
#: what tools/r2_lifecycle.py never expires: a pinned job is a copy of its objects under this prefix
PIN_ROOT = "pinned"


def home():
    return os.environ.get("MOJOLEARN_PERSIST_HOME") or os.path.expanduser("~/mojolearn-evidence/box-persist")


def die(msg, code=1):
    sys.stderr.write("box_persist: %s\n" % msg)
    sys.exit(code)


# ---------------------------------------------------------------- credentials and signing
def load_creds():
    path = os.environ.get("MOJOLEARN_R2_CREDS") or os.path.expanduser("~/.mojolearn_r2")
    if not os.path.isfile(path):
        die("no R2 credentials file %s: cannot mint persistence URLs" % path)
    vals = {}
    with open(path) as fh:
        for line in fh:
            m = re.match(r"^\s*(?:export\s+)?(R2_[A-Z_]+)\s*=\s*(.*?)\s*$", line)
            if m:
                v = m.group(2)
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                vals[m.group(1)] = v
    for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        if not vals.get(k):
            die("%s is missing %s" % (path, k))
    return vals


def sigv4_query(method, scheme, host, uri, akid, secret, amzdate, expires, region="auto", service="s3", extra=None):
    """A SigV4 query-string presigned URL (UNSIGNED-PAYLOAD, only the host header signed); EXTRA: more query
    parameters (a ListObjectsV2 call's list-type, prefix, continuation-token)."""
    datestamp = amzdate[:8]
    scope = "%s/%s/%s/aws4_request" % (datestamp, region, service)
    q = {"X-Amz-Algorithm": "AWS4-HMAC-SHA256",
         "X-Amz-Credential": "%s/%s" % (akid, scope),
         "X-Amz-Date": amzdate,
         "X-Amz-Expires": str(int(expires)),
         "X-Amz-SignedHeaders": "host"}
    q.update(extra or {})
    cqs = "&".join("%s=%s" % (urllib.parse.quote(k, safe="-_.~"), urllib.parse.quote(v, safe="-_.~"))
                   for k, v in sorted(q.items()))
    creq = "\n".join([method, uri, cqs, "host:%s\n" % host, "host", "UNSIGNED-PAYLOAD"])
    sts = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope, hashlib.sha256(creq.encode()).hexdigest()])
    k = hmac.new(("AWS4" + secret).encode(), datestamp.encode(), hashlib.sha256).digest()
    for part in (region, service, "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    return "%s://%s%s?%s&X-Amz-Signature=%s" % (scheme, host, uri, cqs, sig)


class Signer:
    def __init__(self, creds=None, now=None):
        self.c = creds or load_creds()
        self.now = now or datetime.datetime.now(datetime.timezone.utc)
        ep = os.environ.get("MOJOLEARN_R2_ENDPOINT", "")
        if ep:
            p = urllib.parse.urlparse(ep)
            self.scheme, self.host, self.base = p.scheme, p.netloc, p.path.rstrip("/")
        else:
            self.scheme, self.host, self.base = "https", "%s.r2.cloudflarestorage.com" % self.c["R2_ACCOUNT_ID"], ""

    def url(self, method, key, secs, query=None):
        if not 1 <= secs <= MAX_EXPIRY_SEC:
            die("expiry %ss is outside 1..%s (7 days, the SigV4 limit)" % (secs, MAX_EXPIRY_SEC))
        path = "%s/%s" % (self.c["R2_BUCKET"], key) if key else self.c["R2_BUCKET"]
        uri = self.base + "/" + urllib.parse.quote(path, safe="/~")
        return sigv4_query(method, self.scheme, self.host, uri, self.c["R2_ACCESS_KEY_ID"],
                           self.c["R2_SECRET_ACCESS_KEY"], self.now.strftime("%Y%m%dT%H%M%SZ"), secs, extra=query)


# ---------------------------------------------------------------- mint
def prefix_for(date, tag):
    return "%s/%s/%s" % (KEY_ROOT, date, tag)


def pieces_for(max_total_gb, max_mb):
    """Piece URLs per upload: enough for a results dir of max_total_gb in pieces of max_mb."""
    return max(1, int(math.ceil(max_total_gb * 1024.0 / max_mb)))


def piece_name(name, i):
    """final.tgz -> final.00.tgz; 00.tgz -> 00.00.tgz (the R2 object of piece i of upload `name`)."""
    return "%s.%02d.tgz" % (name[:-len(".tgz")], i)


def mint(a, remint=False):
    if not TAG_RE.match(a.tag):
        die("tag must match %s" % TAG_RE.pattern)
    if not 1 <= a.slots <= 99:
        die("--slots must be 1..99")
    if a.every_min <= 0:
        die("--every-min must be > 0")
    if not 0 < a.days <= 7:
        die("--days must be in (0, 7]: a presigned URL lives 7 days at most")
    if a.max_mb <= 0 or a.max_total_gb <= 0:
        die("--max-mb and --max-total-gb must be > 0")
    out = a.out or os.path.join(home(), a.tag, "persist.json")
    previous = None
    if os.path.exists(out):
        if not (remint or a.force):
            die("%s exists: tags are one per job (box_persist.py new-tag), or `remint --tag %s` to re-mint the "
                "same job's URLs under the same tag and prefix" % (out, a.tag))
        with open(out) as fh:
            previous = json.load(fh)
    elif remint:
        die("remint: no persist json %s for tag %s (mint it first)" % (out, a.tag))
    s = Signer()
    secs = int(a.days * 86400)
    now = s.now
    # a re-mint keeps the job's tag, date and prefix: the box keeps writing under the same R2 keys
    date = (previous or {}).get("date") or now.strftime("%Y-%m-%d")
    prefix = prefix_for(date, a.tag)
    if previous and previous.get("prefix") not in (None, prefix):
        die("remint: %s holds prefix %s, not %s" % (out, previous.get("prefix"), prefix))
    pieces = pieces_for(a.max_total_gb, a.max_mb)
    if pieces > MAX_PIECES:
        die("--max-total-gb %g in --max-mb %g pieces needs %d piece URLs per upload, over %d: raise --max-mb (at most "
            "5000, one R2 PUT) or lower --max-total-gb" % (a.max_total_gb, a.max_mb, pieces, MAX_PIECES))
    exp_epoch = int(now.timestamp()) + secs
    j = {
        "tag": a.tag, "date": date, "prefix": prefix, "tool": a.tool or "",
        "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_epoch": str(exp_epoch),
        "expires_utc": datetime.datetime.fromtimestamp(exp_epoch, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "every_sec": str(int(round(a.every_min * 60))) if a.every_sec is None else str(a.every_sec),
        "slots": str(a.slots), "max_bytes": str(int(a.max_mb * 1024 * 1024)), "readback": a.readback,
        "pieces": str(pieces), "max_total_gb": "%g" % a.max_total_gb,
        "keeps": " ".join(a.keep or []),
    }
    if previous:
        j["reminted_utc"] = j["created_utc"]
        j["created_utc"] = previous.get("created_utc", j["created_utc"])
    for p in a.keep or []:
        if '"' in p or "\\" in p or "\n" in p or " " in p:
            die("a --keep pattern may not hold quotes, backslashes, spaces or newlines")
    # every upload is streamed in pieces (tools/box_persist_run.sh put_pieces): per upload, `pieces` piece objects
    # <base>.NN.tgz (PUT, GET for the read-back, PUT of its sidecar) and the whole stream's <name>.sha256
    objs = [("slot.%02d" % i, "%02d.tgz" % i) for i in range(a.slots)] + [("final", "final.tgz")]
    for name, obj in objs:
        key = "%s/%s" % (prefix, obj)
        j[name + ".sha.put"] = s.url("PUT", key + ".sha256", secs)
        for i in range(pieces):
            pkey = "%s/%s" % (prefix, piece_name(obj, i))
            j["%s.p%02d.put" % (name, i)] = s.url("PUT", pkey, secs)
            j["%s.p%02d.get" % (name, i)] = s.url("GET", pkey, secs)
            j["%s.p%02d.sha.put" % (name, i)] = s.url("PUT", pkey + ".sha256", secs)
    j["manifest.put"] = s.url("PUT", prefix + "/manifest.json", secs)
    for k, v in j.items():   # the box reads this file with sed: one "key": "value" per line, no quotes in values
        if '"' in v or "\n" in v or "\\" in v:
            die("value of %s cannot go in a flat json" % k)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if previous:
        # keep the replaced json beside it; write the new one atomically (temp file + rename)
        os.replace(out, "%s.prev-%s" % (out, now.strftime("%Y%m%dT%H%M%SZ")))
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(flat_json(j))
    os.replace(tmp, out)
    if not previous:
        index_row(a.tag, date, prefix, a.slots, j["every_sec"], j["expires_utc"], a.tool or "")
    return out, j


def flat_json(d):
    lines = ["  %s: %s" % (json.dumps(k), json.dumps(v)) for k, v in d.items()]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def index_row(tag, date, prefix, slots, every, expires, tool):
    os.makedirs(home(), exist_ok=True)
    idx = os.path.join(home(), "index.tsv")
    new = not os.path.exists(idx)
    with open(idx, "a") as fh:
        if new:
            fh.write("utc\ttag\tdate\tprefix\tslots\tevery_sec\texpires_utc\ttool\n")
        fh.write("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" % (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            tag, date, prefix, slots, every, expires, tool))


def installer(json_path, j, box_root):
    with open(RUNNER) as fh:
        runner = fh.read()
    with open(json_path) as fh:
        body = fh.read()
    for marker, text in (("BOX_PERSIST_RUN_EOF", runner), ("BOX_PERSIST_JSON_EOF", body)):
        if ("\n%s\n" % marker) in ("\n" + text):
            die("heredoc marker %s occurs in the payload" % marker)
    r = box_root
    t = j["tag"]
    return """set -eu
umask 077
R=%(r)s
mkdir -p "$R/bin" "$R/jobs/%(t)s" "$R/active" "$R/state"
cat > "$R/bin/box_persist_run.sh.new" <<'BOX_PERSIST_RUN_EOF'
%(runner)sBOX_PERSIST_RUN_EOF
chmod 755 "$R/bin/box_persist_run.sh.new" && mv -f "$R/bin/box_persist_run.sh.new" "$R/bin/box_persist_run.sh"
cat > "$R/jobs/%(t)s/persist.json" <<'BOX_PERSIST_JSON_EOF'
%(body)sBOX_PERSIST_JSON_EOF
chmod 600 "$R/jobs/%(t)s/persist.json"
command -v curl > /dev/null 2>&1 || echo "box_persist: WARNING no curl on this box: the job will run but nothing reaches R2" >&2
echo "BOX_PERSIST_STAGED $R/jobs/%(t)s/persist.json"
""" % {"r": r, "t": t, "runner": runner if runner.endswith("\n") else runner + "\n",
       "body": body if body.endswith("\n") else body + "\n"}


# ---------------------------------------------------------------- fetch
_SYSTEM_CA_BUNDLES = ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt")


def tls_context():
    """The CA bundle for R2 GETs. The pixi Python's OpenSSL has no usable default bundle on this Mac: every GET
    failed with "http 0" (CERTIFICATE_VERIFY_FAILED) unless SSL_CERT_FILE was set by hand (0.8.65 fetches).
    Order: SSL_CERT_FILE when set, else certifi when importable, else the first system bundle that exists, else
    Python's default."""
    import ssl
    env = os.environ.get("SSL_CERT_FILE")
    if env and os.path.isfile(env):
        return ssl.create_default_context(cafile=env)
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for path in _SYSTEM_CA_BUNDLES:
        if os.path.isfile(path):
            return ssl.create_default_context(cafile=path)
    return ssl.create_default_context()


def http_get(url, dest=None, timeout=600):
    try:
        ctx = tls_context() if url.startswith("https:") else None
        with urllib.request.urlopen(url, timeout=timeout, context=ctx) as r:
            if dest is None:
                return r.status, r.read()
            h = hashlib.sha256()
            with open(dest, "wb") as fh:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
                    fh.write(b)
            return r.status, h.hexdigest()
    except urllib.error.HTTPError as e:
        return e.code, None
    except (urllib.error.URLError, OSError) as e:
        return 0, str(e)


def find_job(tag):
    """(date, slots) of a tag from the local index, else from its local persist json."""
    idx = os.path.join(home(), "index.tsv")
    date, slots = None, None
    if os.path.exists(idx):
        with open(idx) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 5 and f[1] == tag:
                    date, slots = f[2], f[4]
    if date is None:
        p = os.path.join(home(), tag, "persist.json")
        if os.path.exists(p):
            with open(p) as fh:
                d = json.load(fh)
            date, slots = d.get("date"), d.get("slots")
    try:
        slots = int(slots)
    except (TypeError, ValueError):
        slots = 99
    return date, slots


def extract_tolerant(path, dest):
    """Extract a verified archive member by member. Links (symbolic or hard) and any member the "data" filter
    rejects are skipped with one SKIPPED line each; everything else lands. A results dir can hold scratch such as
    pytest's absolute `<test>current` symlinks: one of those must never abort the extraction midway (0.8.64 gate
    fetches). Returns the list of (member, reason) skipped."""
    os.makedirs(dest, exist_ok=True)
    skipped = []
    has_filter = hasattr(tarfile, "data_filter")
    with tarfile.open(path) as tf:
        for m in tf:
            reason = None
            if m.issym() or m.islnk():
                reason = "%s link -> %s" % ("symbolic" if m.issym() else "hard", m.linkname)
            elif not (m.isfile() or m.isdir()):
                reason = "not a regular file or directory"
            elif not has_filter:
                # no data filter in this Python: refuse what it would refuse (absolute or escaping names)
                name = os.path.normpath(m.name)
                if os.path.isabs(m.name) or name == ".." or name.startswith(".." + os.sep):
                    reason = "path outside the destination"
            if reason is None:
                try:
                    if has_filter:
                        tf.extract(m, dest, filter="data")
                    else:
                        tf.extract(m, dest)
                except (tarfile.TarError, OSError) as e:   # FilterError is a TarError
                    reason = "%s: %s" % (type(e).__name__, e)
            if reason is not None:
                skipped.append((m.name, reason))
                print("SKIPPED %s (%s)" % (m.name, reason))
    return skipped


def download(s, prefix, n, sha, pieces, p):
    """Bring upload `n` home to p: (http code, sha256 of p, pieces). Uploads since 2026-11-14 are streamed pieces
    (<base>.NN.tgz, tools/box_persist_run.sh put_pieces): each piece is verified against its manifest sha256
    (else its own sidecar) and appended in order; p's sha256 is the whole stream's. An older single-object upload
    (`n` itself) is taken when the manifest lists no pieces and the object exists."""
    if not pieces:
        code, got = http_get(s.url("GET", "%s/%s" % (prefix, n), 3600), p, 3600)
        if code == 200:
            return code, got, 0
    part, tmp = p + ".part", p + ".piece"
    h, i, code = hashlib.sha256(), 0, 404
    with open(part, "wb") as out:
        while True:
            if pieces:
                if i >= len(pieces):
                    break
                pn, psha = pieces[i]["name"], pieces[i]["sha256"]
            else:
                # no manifest: probe the sidecars in order; stop where the whole stream's sha256 is reached
                pn = piece_name(n, i)
                c, body = http_get(s.url("GET", "%s/%s.sha256" % (prefix, pn), 3600), None, 60)
                if c != 200:
                    break
                psha = body.decode().split()[0]
            code, got = http_get(s.url("GET", "%s/%s" % (prefix, pn), 3600), tmp, 3600)
            if code != 200 or got != psha:
                print("VERIFY-FAILED %s http=%s sha256=%s want=%s" % (pn, code, got, psha))
                out.close()
                for f in (tmp, part):
                    if os.path.exists(f):
                        os.unlink(f)
                return code if code != 200 else 0, got, i
            with open(tmp, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
                    out.write(b)
            os.unlink(tmp)
            i += 1
            if not pieces and h.copy().hexdigest() == sha:
                break
    if i == 0:
        os.unlink(part)
        return code, None, 0
    os.replace(part, p)
    return 200, h.hexdigest(), i


def fetch(a):
    if not TAG_RE.match(a.tag):
        die("bad tag")
    date, nslots = find_job(a.tag)
    date = a.date or date
    if not date:
        die("no date for tag %s (no index row; pass --date YYYY-MM-DD)" % a.tag)
    s = Signer()
    prefix = prefix_for(date, a.tag)
    dest = a.dest or os.path.join(home(), a.tag, "fetched")
    os.makedirs(dest, exist_ok=True)
    code, body = http_get(s.url("GET", prefix + "/manifest.json", 3600), None, 120)
    if code != 200:
        # the job's own objects expired after 30 days (tools/r2_lifecycle.py): its pinned copy, when there is one
        pcode, pbody = http_get(s.url("GET", "%s/%s/manifest.json" % (PIN_ROOT, prefix), 3600), None, 120)
        if pcode == 200:
            prefix, code, body = "%s/%s" % (PIN_ROOT, prefix), pcode, pbody
            print("PINNED-COPY %s/" % prefix)
    manifest = None
    if code == 200:
        manifest = json.loads(body.decode())
        with open(os.path.join(dest, "manifest.json"), "wb") as fh:
            fh.write(body)
        print("MANIFEST state=%s exit=%s updated=%s uploads=%d" % (
            manifest.get("state"), manifest.get("exit"), manifest.get("updated_utc"), len(manifest.get("uploads", []))))
    else:
        print("MANIFEST missing (http %s): probing every sidecar" % code)
    latest = {}
    if manifest:
        for u in manifest.get("uploads", []):
            latest[u["name"]] = u          # later entries win: a ring slot is overwritten
        names = sorted(latest, key=lambda n: latest[n]["seq"])
        if "final.tgz" not in names:
            names.append("final.tgz")   # a final upload whose manifest PUT failed still counts
    else:
        names = ["%02d.tgz" % i for i in range(nslots)] + ["final.tgz"]
    landed = []
    for n in names:
        code, body = http_get(s.url("GET", "%s/%s.sha256" % (prefix, n), 3600), None, 60)
        if code != 200:
            if n in latest:
                print("MISSING %s (sidecar http %s)" % (n, code))
            continue
        sha = body.decode().split()[0]
        u = latest.get(n, {})
        if u and u.get("sha256") != sha:
            # the ring slot was overwritten after this manifest: the sidecar is the truth
            u = {}
        landed.append((n, sha, u))
        print("LANDED %s sha256=%s bytes=%s utc=%s label=%s" % (n, sha, u.get("bytes", "?"), u.get("utc", "?"), u.get("label", "?")))
    if not landed:
        print("NOTHING LANDED under %s/" % prefix)
        return 1
    if a.list:
        return 0
    if a.all:
        want = landed
    else:
        fin = [x for x in landed if x[0] == "final.tgz"]
        want = fin or [max(landed, key=lambda x: x[2].get("seq", -1))]
    bad = 0
    for n, sha, u in want:
        p = os.path.join(dest, n)
        code, got, npieces = download(s, prefix, n, sha, u.get("pieces"), p)
        if code == 200 and got == sha:
            print("VERIFIED %s -> %s (pieces=%d)" % (n, p, npieces))
            if a.extract:
                x = os.path.join(dest, n[:-4])
                skipped = extract_tolerant(p, x)
                print("EXTRACTED %s -> %s (%d skipped)" % (n, x, len(skipped)))
                if n == "final.tgz":
                    promote_ts(x)
                if not a.keep_tarball:
                    os.unlink(p)
                    print("DROPPED %s (extracted to %s; R2 keeps the verified object, sha256=%s)" % (p, x, sha))
        else:
            bad += 1
            print("VERIFY-FAILED %s http=%s sha256=%s want=%s" % (n, code, got, sha))
    if getattr(a, "evidence", False) and not bad:
        # the job's staged evidence parts into verification/latest/<column>/ of this tree, committed
        # (tools/verification_evidence.py; verify-complete, Andrew 2026-11-26)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import verification_evidence
        columns = verification_evidence.install([dest], commit=True)
        print("EVIDENCE %s" % (", ".join(columns) if columns else "none staged in this job"))
    return 1 if bad else 0


def bundle_urls(tag, secs=7200, date=None, signer=None, getter=None):
    """[(presigned GET URL, sha256)] of the pieces of job TAG's final results bundle, in order (lane w506, 2026-12-18:
    tools/release_tool/candidate.py hands them to .github/workflows/release-assets.yml, which downloads the bundle
    from R2 and uploads the release's Linux assets from a runner, so the 1.4 GB the CPU box built never travels
    through the laptop). Each URL reads ONE object and expires after SECS (two hours by default); the R2 credentials
    stay on this Mac. An unpieced final.tgz is one entry, with its sidecar's sha256. Raises ValueError (by message)
    when the job has no final bundle. GETTER(url) -> (code, body) and SIGNER are the tests' seams."""
    if not TAG_RE.match(tag):
        raise ValueError("bad tag %r" % tag)
    date = date or find_job(tag)[0]
    if not date:
        raise ValueError("no date for tag %s (no index row)" % tag)
    s = signer or Signer()
    get = getter or (lambda url: http_get(url, None, 120))
    prefix = prefix_for(date, tag)
    code, body = get(s.url("GET", prefix + "/manifest.json", 600))
    if code != 200:
        pcode, pbody = get(s.url("GET", "%s/%s/manifest.json" % (PIN_ROOT, prefix), 600))
        if pcode != 200:
            raise ValueError("no manifest.json of %s in R2 (http %s)" % (tag, code))
        prefix, body = "%s/%s" % (PIN_ROOT, prefix), pbody
    final = None
    for u in json.loads(body.decode()).get("uploads", []):
        if u.get("name") == "final.tgz":
            final = u          # later entries win
    if final is None:
        raise ValueError("the job %s has no final results bundle in R2 yet" % tag)
    pieces = final.get("pieces") or []
    if pieces:
        return [(s.url("GET", "%s/%s" % (prefix, p["name"]), secs), p["sha256"]) for p in pieces]
    code, body = get(s.url("GET", "%s/final.tgz.sha256" % prefix, 600))
    if code != 200:
        raise ValueError("no sha256 sidecar of %s's final.tgz (http %s)" % (tag, code))
    return [(s.url("GET", "%s/final.tgz" % prefix, secs), body.decode().split()[0])]


def http_put(url, path, timeout=3600):
    """PUT the file at PATH to a presigned URL; the HTTP status (0: no answer)."""
    try:
        ctx = tls_context() if url.startswith("https:") else None
        with open(path, "rb") as fh:
            req = urllib.request.Request(url, data=fh, method="PUT",
                                         headers={"Content-Length": str(os.path.getsize(path))})
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def pin_objects(manifest):
    """[(object name, sha256 or None)] of a job to pin: manifest.json, and for the latest upload of every name its
    whole-stream sidecar and each piece with its sidecar (the piece sha256 is checked on the copy)."""
    latest = {}
    for u in manifest.get("uploads", []):
        latest[u["name"]] = u
    objs = [("manifest.json", None)]
    for name in sorted(latest):
        objs.append((name + ".sha256", None))
        for piece in latest[name].get("pieces") or []:
            objs.append((piece["name"], piece["sha256"]))
            objs.append((piece["name"] + ".sha256", None))
    return objs


def pin(a):
    """Copy a job's objects under pinned/ (tools/r2_lifecycle.py expires measurements/box-jobs/, never pinned/)."""
    if not TAG_RE.match(a.tag):
        die("bad tag")
    date = a.date or find_job(a.tag)[0]
    if not date:
        die("no date for tag %s (no index row; pass --date YYYY-MM-DD)" % a.tag)
    s = Signer()
    src = prefix_for(date, a.tag)
    dst = "%s/%s" % (PIN_ROOT, src)
    code, body = http_get(s.url("GET", src + "/manifest.json", 3600), None, 120)
    if code != 200:
        print("PIN-FAILED %s/manifest.json http=%s (nothing pinned)" % (src, code))
        return 1
    bad = 0
    work = os.path.join(home(), a.tag, "pin.tmp")
    os.makedirs(os.path.dirname(work), exist_ok=True)
    for name, want in pin_objects(json.loads(body.decode())):
        code, got = http_get(s.url("GET", "%s/%s" % (src, name), 3600), work, 3600)
        if code != 200 or (want and got != want):
            bad += 1
            print("PIN-FAILED %s http=%s sha256=%s want=%s" % (name, code, got, want))
            continue
        put = http_put(s.url("PUT", "%s/%s" % (dst, name), 3600), work)
        back, again = http_get(s.url("GET", "%s/%s" % (dst, name), 3600), work + ".back", 3600)
        if put // 100 != 2 or back != 200 or again != got:
            bad += 1
            print("PIN-FAILED %s put=%s readback=%s" % (name, put, back))
        else:
            print("PINNED %s/%s sha256=%s" % (dst, name, got))
        for f in (work, work + ".back"):
            if os.path.exists(f):
                os.unlink(f)
    if not bad:
        with open(os.path.join(home(), "pinned.tsv"), "a") as fh:
            fh.write("%s\t%s\t%s\n" % (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                        a.tag, dst))
    return 1 if bad else 0


# ---------------------------------------------------------------- expire (the 30-day rule, without bucket lifecycle)
#: what `expire` deletes from: every box-persisted job and every teardown archive. pinned/ is never listed.
EXPIRE_PREFIXES = (KEY_ROOT + "/", "measurements/box-archive/")
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def parse_list(body):
    """(objects [(key, last-modified datetime, size)], next continuation token or None) of one ListObjectsV2 page."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(body)
    out = []
    for c in root.findall(_S3 + "Contents"):
        when = datetime.datetime.strptime(c.findtext(_S3 + "LastModified")[:19], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=datetime.timezone.utc)
        out.append((c.findtext(_S3 + "Key"), when, int(c.findtext(_S3 + "Size") or 0)))
    more = (root.findtext(_S3 + "IsTruncated") or "false") == "true"
    return out, (root.findtext(_S3 + "NextContinuationToken") if more else None)


def list_prefix(s, prefix):
    """Every object under PREFIX (paged ListObjectsV2 through presigned GETs)."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        code, body = http_get(s.url("GET", "", 600, query=q), None, 120)
        if code != 200:
            raise OSError("list %s: http %s" % (prefix, code))
        page, token = parse_list(body)
        out.extend(page)
        if not token:
            return out


def http_delete(url, timeout=120):
    try:
        ctx = tls_context() if url.startswith("https:") else None
        with urllib.request.urlopen(urllib.request.Request(url, method="DELETE"), timeout=timeout, context=ctx) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def expire(a, lister=None, deleter=None, now=None):
    """Delete box-job objects older than --days (AGENTS.md "What a run keeps": box-job uploads expire after 30 days
    unless pinned; the R2 token cannot set a bucket lifecycle, so this does it). Dry run unless --apply. Lists
    EXPIRE_PREFIXES only, so a pinned copy (pinned/...) is never touched; a key under pinned/ is refused anyway.
    Deletes run in parallel (independent objects; the worker count is I/O-bound, not the core count)."""
    import concurrent.futures
    if a.days <= 0:
        die("--days must be > 0")
    now = now or datetime.datetime.now(datetime.timezone.utc)
    cutoff = now - datetime.timedelta(days=a.days)
    s = None if (lister and deleter) else Signer()
    lister = lister or (lambda prefix: list_prefix(s, prefix))
    deleter = deleter or (lambda key: http_delete(s.url("DELETE", key, 600)))
    old = []
    for prefix in EXPIRE_PREFIXES:
        objs = lister(prefix)
        mine = [o for o in objs if o[1] < cutoff and o[0].startswith(prefix) and not o[0].startswith(PIN_ROOT + "/")]
        old.extend(mine)
        print("EXPIRE prefix=%s objects=%d gb=%.2f older_than_%gd=%d old_gb=%.2f" % (
            prefix, len(objs), sum(o[2] for o in objs) / 1e9, a.days, len(mine), sum(o[2] for o in mine) / 1e9))
    gb = sum(o[2] for o in old) / 1e9
    if not a.apply:
        print("EXPIRE dry-run: %d objects, %.2f GB would be deleted (--apply deletes)" % (len(old), gb))
        return 0
    failed = []
    if old:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, len(old))) as pool:
            for (key, _, _), code in zip(old, pool.map(lambda o: deleter(o[0]), old)):
                if code not in (200, 204, 404):
                    failed.append((key, code))
    for key, code in failed[:20]:
        print("EXPIRE-FAILED %s http=%s" % (key, code))
    print("EXPIRED deleted=%d failed=%d gb=%.2f" % (len(old) - len(failed), len(failed),
                                                    sum(o[2] for o in old if o[0] not in dict(failed)) / 1e9))
    return 1 if failed else 0


def promote_ts(extracted):
    """The native-check programs a job uploaded to R2's inbox (its results' ts-uploads/, written by
    tools/ops/native_testsuite_cache.py) go to their content address: tools/bincache.py promote --namespace ts, which
    re-derives each key from the recorded fields and refuses a fault build. Only the final results are complete. A
    failure prints its line and never fails the fetch: the inbox objects stay, and the same command promotes them
    later (sh tools/bincache_leg.sh promote --namespace ts <dir>)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for root, _dirs, files in os.walk(extracted):
        if os.path.basename(root) == "ts-uploads" and "uploads.tsv" in files:
            r = subprocess.run(["sh", os.path.join(here, "bincache_leg.sh"), "promote", "--namespace", "ts", root],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            last = (r.stdout.strip().splitlines() or ["no output"])[-1]
            print("TS-PROMOTE %s: %s (rc=%d)" % (root, last, r.returncode))
        elif os.path.basename(root) == "lib-uploads" and "uploads.tsv" in files:
            # THE UNIT STORE (tools/ops/unit_store.py, lane w101-unit-store): the library units the job built, the same
            # way, namespace "lib"; a unit is fetched by the jobs submitted after this promote. A key already holding
            # other bytes is refused (BINCACHE CONFLICT in the output) and the existing object kept
            r = subprocess.run(["sh", os.path.join(here, "bincache_leg.sh"), "promote", "--namespace", "lib", root],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in r.stdout.splitlines():
                if "CONFLICT" in line:
                    print("LIB-PROMOTE " + line.strip()[:400])
            last = (r.stdout.strip().splitlines() or ["no output"])[-1]
            print("LIB-PROMOTE %s: %s (rc=%d)" % (root, last, r.returncode))


# ---------------------------------------------------------------- opt-out
def opt_out(a):
    allowed = os.environ.get("MOJOLEARN_ALLOW_UNPERSISTED", "") == "1"
    os.makedirs(home(), exist_ok=True)
    with open(os.path.join(home(), "unpersisted.log"), "a") as fh:
        fh.write("%s\t%s\t%s\t%s\n" % (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                       a.tool, "ALLOWED" if allowed else "REFUSED", a.detail))
    if not allowed:
        sys.stderr.write("box_persist: %s --no-persist REFUSED: every rented-box job persists its results to R2 from "
                         "the box. MOJOLEARN_ALLOW_UNPERSISTED=1 runs it unpersisted (logged to %s).\n"
                         % (a.tool, os.path.join(home(), "unpersisted.log")))
        return 1
    sys.stderr.write("box_persist: %s runs UNPERSISTED (MOJOLEARN_ALLOW_UNPERSISTED=1; logged)\n" % a.tool)
    return 0


def new_tag(prefix):
    p = re.sub(r"[^A-Za-z0-9._-]", "-", prefix)[:60] or "job"
    return "%s-%s-%s" % (p, datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"), secrets.token_hex(3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def mint_args(p):
        p.add_argument("--tag", required=True)
        p.add_argument("--slots", type=int, default=2)  # 2026-11-15: each slot is a whole re-tar of the results dir; 4 slots plus the final cost 5x its size in R2
        p.add_argument("--every-min", type=float, default=15.0)
        p.add_argument("--every-sec", type=int, default=None, help=argparse.SUPPRESS)   # tests
        p.add_argument("--days", type=float, default=3.0)
        p.add_argument("--max-mb", type=float, default=3800.0)   # one piece; one R2 PUT takes 5 GB at most
        # the largest results dir one upload may stream: sets how many piece URLs are minted per upload
        # (2026-12-04: the bundle holds results and log tails only; 8 GB leaves room for pinned paths)
        p.add_argument("--max-total-gb", type=float, default=8.0)
        p.add_argument("--force", action="store_true", help="re-mint an existing tag (same as remint)")
        p.add_argument("--readback", choices=("final", "all", "none"), default="final")
        p.add_argument("--keep", action="append",
                       help="pin results-dir paths matching this glob into the bundle whole (repeatable)")
        p.add_argument("--out")
        p.add_argument("--tool")
    mint_args(sub.add_parser("mint"))
    mint_args(sub.add_parser("remint"))
    pp = sub.add_parser("prepare")
    mint_args(pp)
    pp.add_argument("--box-root", default="/root/box-persist")
    f = sub.add_parser("fetch")
    f.add_argument("--tag", required=True)
    f.add_argument("--date")
    f.add_argument("--dest")
    g = f.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true")
    g.add_argument("--list", action="store_true")
    f.add_argument("--extract", action="store_true")
    f.add_argument("--keep-tarball", action="store_true",
                   help="with --extract: keep the downloaded tarball beside its extraction")
    f.add_argument("--evidence", action="store_true",
                   help="with --extract: write the job's staged evidence into verification/latest/<column>/ and "
                        "commit it (tools/verification_evidence.py install)")
    pn = sub.add_parser("pin")
    pn.add_argument("--tag", required=True)
    pn.add_argument("--date")
    ex = sub.add_parser("expire")
    ex.add_argument("--days", type=float, default=30.0)
    ex.add_argument("--apply", action="store_true", help="delete (default: dry run, counts only)")
    o = sub.add_parser("opt-out")
    o.add_argument("--tool", required=True)
    o.add_argument("--detail", default="")
    t = sub.add_parser("new-tag")
    t.add_argument("prefix")
    a = ap.parse_args(argv)
    if a.cmd in ("mint", "remint"):
        out, _ = mint(a, remint=a.cmd == "remint")
        print(out)
        return 0
    if a.cmd == "prepare":
        if not re.match(r"^/[A-Za-z0-9._/-]+$", a.box_root):
            die("--box-root must be an absolute plain path")
        out, j = mint(a)
        sys.stdout.write(installer(out, j, a.box_root))
        sys.stderr.write("box_persist: job %s persists to R2 %s/ (fetch: tools/box_persist.py fetch --tag %s)\n"
                         % (a.tag, j["prefix"], a.tag))
        return 0
    if a.cmd == "fetch":
        if a.evidence and not a.extract:
            die("--evidence needs --extract (the staged parts are inside the tarball)")
        return fetch(a)
    if a.cmd == "pin":
        return pin(a)
    if a.cmd == "expire":
        return expire(a)
    if a.cmd == "opt-out":
        return opt_out(a)
    if a.cmd == "new-tag":
        print(new_tag(a.prefix))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
