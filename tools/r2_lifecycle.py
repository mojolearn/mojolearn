#!/usr/bin/env python3
"""tools/r2_lifecycle.py -- THE R2 EXPIRY OF BOX-JOB UPLOADS (AGENTS.md "What a run keeps", Andrew, 2026-12-04):
box-job uploads to R2 expire after 30 days unless a board, the paper or a release record pins them.

The bucket's lifecycle configuration (S3 PutBucketLifecycleConfiguration, which R2 supports) gets one rule per
prefix of EXPIRE_PREFIXES, each expiring its objects DAYS days after they were written:

    measurements/box-jobs/      every box-persisted job (tools/box_persist_run.sh, tools/box_persist.py)
    measurements/box-archive/   the teardown archives (tools/box_archive.sh)

A pinned job is a copy of its objects under pinned/ (`tools/box_persist.py pin --tag <tag>`), which no rule here
covers. No rule is ever written for a protected prefix (PROTECTED: the binding cache, datasets, corpus, gbm-bench,
opponents, release evidence and readiness, runs/, pinned/): `check` refuses a document that would.

    python3 tools/r2_lifecycle.py print           the rules this tool owns, as the XML document (no network)
    python3 tools/r2_lifecycle.py show            the bucket's current lifecycle configuration (read only)
    python3 tools/r2_lifecycle.py plan            the document `apply` would PUT: the bucket's rules that are not
                                                  this tool's, kept as they are, plus this tool's (read only)
    python3 tools/r2_lifecycle.py apply           PUT that document, read it back and check every rule of this tool
                                                  is there (LIFECYCLE-APPLIED / LIFECYCLE-FAILED). The orchestrator
                                                  runs it; it replaces the bucket's whole configuration, which is why
                                                  it always merges with what is there first.

Credentials: ~/.mojolearn_r2 or $MOJOLEARN_R2_CREDS (tools/box_persist.py load_creds); $MOJOLEARN_R2_ENDPOINT for a
test server. Tests: tools/tests/test_r2_lifecycle.py (no network).
"""
import argparse
import base64
import datetime
import hashlib
import hmac
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import box_persist  # noqa: E402

DAYS = 30
#: rule id -> prefix: the only rules this tool writes
EXPIRE_PREFIXES = {
    "mojolearn-box-jobs-expire-30d": "measurements/box-jobs/",
    "mojolearn-box-archive-expire-30d": "measurements/box-archive/",
}
#: never expired by any rule of this tool (Andrew, 2026-12-04; caches are never touched, AGENTS.md "Keep caches")
PROTECTED = ("bincache/", "tscache/", "datasets", "corpus", "gbm-bench", "opponents", "release-evidence",
             "release-readiness", "runs/", box_persist.PIN_ROOT + "/", "cache/", "models/")
NS = "http://s3.amazonaws.com/doc/2006-03-01/"


def _q(tag):
    return "{%s}%s" % (NS, tag)


def own_rules(days=DAYS):
    """[(id, prefix, days)] of this tool's rules."""
    return [(rid, prefix, days) for rid, prefix in sorted(EXPIRE_PREFIXES.items())]


def check(rules):
    """Refuse a rule set whose prefix is empty or could reach a protected prefix (either is a prefix of the other)."""
    for rid, prefix, days in rules:
        if not prefix or not prefix.endswith("/"):
            raise SystemExit("r2_lifecycle: rule %s has prefix %r: a rule needs a non-empty prefix ending in /"
                             % (rid, prefix))
        for p in PROTECTED:
            if prefix.startswith(p) or p.startswith(prefix):
                raise SystemExit("r2_lifecycle: rule %s (prefix %s) would reach the protected prefix %s"
                                 % (rid, prefix, p))
        if not isinstance(days, int) or days < 1:
            raise SystemExit("r2_lifecycle: rule %s needs whole days >= 1" % rid)
    return rules


def rule_element(rid, prefix, days):
    r = ET.Element("Rule")
    ET.SubElement(r, "ID").text = rid
    f = ET.SubElement(r, "Filter")
    ET.SubElement(f, "Prefix").text = prefix
    ET.SubElement(r, "Status").text = "Enabled"
    e = ET.SubElement(r, "Expiration")
    ET.SubElement(e, "Days").text = str(days)
    return r


def foreign_rules(current_xml):
    """The rules of the bucket's current configuration that are not this tool's, as elements without namespace."""
    if not current_xml:
        return []
    root = ET.fromstring(current_xml)
    out = []
    for r in list(root):
        if r.tag not in ("Rule", _q("Rule")):
            continue
        for el in r.iter():   # write them back without the namespace prefix ElementTree would invent
            if isinstance(el.tag, str) and el.tag.startswith("{"):
                el.tag = el.tag.split("}", 1)[1]
        rid = r.findtext("ID")
        if rid in EXPIRE_PREFIXES:
            continue
        out.append(r)
    return out


def document(current_xml=None, days=DAYS):
    """The configuration to PUT: the bucket's foreign rules unchanged, then this tool's rules (bytes, UTF-8)."""
    root = ET.Element("LifecycleConfiguration", xmlns=NS)
    for r in foreign_rules(current_xml):
        root.append(r)
    for rid, prefix, d in check(own_rules(days)):
        root.append(rule_element(rid, prefix, d))
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")


def rules_in(xml):
    """{id: (prefix, days, status)} of a configuration document."""
    out = {}
    if not xml:
        return out
    for r in ET.fromstring(xml):
        if r.tag not in ("Rule", _q("Rule")):
            continue
        g = lambda path: r.findtext(path) or r.findtext("/".join(_q(p) for p in path.split("/")))  # noqa: E731
        out[g("ID")] = (g("Filter/Prefix") or g("Prefix"), g("Expiration/Days"), g("Status"))
    return out


# ---------------------------------------------------------------- the bucket's ?lifecycle subresource (SigV4 headers)
def signed_request(method, body=b"", creds=None, now=None):
    """(url, headers) of a header-signed SigV4 request to the bucket's ?lifecycle subresource."""
    c = creds or box_persist.load_creds()
    now = now or datetime.datetime.now(datetime.timezone.utc)
    ep = os.environ.get("MOJOLEARN_R2_ENDPOINT", "")
    if ep:
        p = urllib.parse.urlparse(ep)
        scheme, host, base = p.scheme, p.netloc, p.path.rstrip("/")
    else:
        scheme, host, base = "https", "%s.r2.cloudflarestorage.com" % c["R2_ACCOUNT_ID"], ""
    uri = base + "/" + urllib.parse.quote(c["R2_BUCKET"], safe="~")
    amzdate = now.strftime("%Y%m%dT%H%M%SZ")
    datestamp = amzdate[:8]
    payload = hashlib.sha256(body).hexdigest()
    headers = {"host": host, "x-amz-content-sha256": payload, "x-amz-date": amzdate}
    if method == "PUT":
        headers["content-md5"] = base64.b64encode(hashlib.md5(body).digest()).decode()
        headers["content-type"] = "application/xml"
    names = sorted(headers)
    creq = "\n".join([method, uri, "lifecycle=", "".join("%s:%s\n" % (k, headers[k]) for k in names),
                      ";".join(names), payload])
    scope = "%s/auto/s3/aws4_request" % datestamp
    sts = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope, hashlib.sha256(creq.encode()).hexdigest()])
    k = hmac.new(("AWS4" + c["R2_SECRET_ACCESS_KEY"]).encode(), datestamp.encode(), hashlib.sha256).digest()
    for part in ("auto", "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = "AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%s" % (
        c["R2_ACCESS_KEY_ID"], scope, ";".join(names), sig)
    return "%s://%s%s?lifecycle=" % (scheme, host, uri), headers


def call(method, body=b"", opener=urllib.request.urlopen):
    """(status, body) of GET or PUT ?lifecycle; 404 (no configuration yet) is a status, not an error."""
    url, headers = signed_request(method, body)
    req = urllib.request.Request(url, data=body if method == "PUT" else None, method=method,
                                 headers={k: v for k, v in headers.items() if k != "host"})
    try:
        ctx = box_persist.tls_context() if url.startswith("https:") else None
        with opener(req, timeout=120, context=ctx) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def current(opener=urllib.request.urlopen):
    code, body = call("GET", opener=opener)
    if code == 404:
        return None
    if code != 200:
        raise SystemExit("r2_lifecycle: GET ?lifecycle http %s: %s" % (code, body[:300].decode(errors="replace")))
    return body


def apply(opener=urllib.request.urlopen):
    doc = document(current(opener))
    code, body = call("PUT", doc, opener=opener)
    if code // 100 != 2:
        print("LIFECYCLE-FAILED put http=%s %s" % (code, body[:300].decode(errors="replace")))
        return 1
    got = rules_in(current(opener))
    bad = [rid for rid, prefix, days in own_rules() if got.get(rid, (None,))[:2] != (prefix, str(days))]
    for rid, prefix, days in own_rules():
        print("%s %s prefix=%s days=%s" % ("LIFECYCLE-FAILED" if rid in bad else "LIFECYCLE-APPLIED", rid, prefix, days))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("print", "show", "plan", "apply"))
    a = ap.parse_args(argv)
    if a.cmd == "print":
        sys.stdout.write(document().decode() + "\n")
        return 0
    if a.cmd == "show":
        cur = current()
        sys.stdout.write((cur.decode() if cur else "no lifecycle configuration") + "\n")
        return 0
    if a.cmd == "plan":
        sys.stdout.write(document(current()).decode() + "\n")
        return 0
    return apply()


if __name__ == "__main__":
    sys.exit(main())
