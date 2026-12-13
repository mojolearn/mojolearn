"""tools/r2_lifecycle.py: the lifecycle document, its refusals and the apply merge, with no network (a fake opener)."""
import datetime
import io
import os
import sys
import urllib.error

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import r2_lifecycle as L  # noqa: E402

CREDS = {"R2_ACCOUNT_ID": "acct", "R2_ACCESS_KEY_ID": "AKFAKE", "R2_SECRET_ACCESS_KEY": "s3cret", "R2_BUCKET": "bkt"}
FOREIGN = (b'<?xml version="1.0" encoding="UTF-8"?><LifecycleConfiguration xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
           b'<Rule><ID>abort-multipart</ID><Filter><Prefix></Prefix></Filter><Status>Enabled</Status>'
           b'<AbortIncompleteMultipartUpload><DaysAfterInitiation>7</DaysAfterInitiation></AbortIncompleteMultipartUpload></Rule>'
           b'<Rule><ID>mojolearn-box-jobs-expire-30d</ID><Filter><Prefix>measurements/box-jobs/</Prefix></Filter>'
           b'<Status>Enabled</Status><Expiration><Days>90</Days></Expiration></Rule></LifecycleConfiguration>')


def test_document_expires_box_jobs_and_archives_after_30_days():
    rules = L.rules_in(L.document())
    assert rules == {"mojolearn-box-jobs-expire-30d": ("measurements/box-jobs/", "30", "Enabled"),
                     "mojolearn-box-archive-expire-30d": ("measurements/box-archive/", "30", "Enabled")}


def test_no_rule_reaches_a_protected_prefix():
    for rid, prefix, _ in L.own_rules():
        for p in L.PROTECTED:
            assert not prefix.startswith(p) and not p.startswith(prefix), (rid, p)
    for p in ("bincache/", "datasets", "corpus", "gbm-bench", "opponents", "release-evidence", "release-readiness",
              "runs/", "pinned/"):
        assert any(q.startswith(p) or p.startswith(q) for q in L.PROTECTED), p
    with pytest.raises(SystemExit):
        L.check([("x", "bincache/v1/", 30)])
    with pytest.raises(SystemExit):
        L.check([("x", "pinned/measurements/box-jobs/", 30)])
    with pytest.raises(SystemExit):
        L.check([("x", "", 30)])
    with pytest.raises(SystemExit):
        L.check([("x", "measurements/box-jobs/", 0)])


def test_merge_keeps_foreign_rules_and_replaces_its_own():
    rules = L.rules_in(L.document(FOREIGN))
    assert "abort-multipart" in rules
    assert rules["mojolearn-box-jobs-expire-30d"] == ("measurements/box-jobs/", "30", "Enabled")
    assert sum(1 for r in rules if r.startswith("mojolearn-")) == 2
    assert b"DaysAfterInitiation>7<" in L.document(FOREIGN)
    assert b"ns0:" not in L.document(FOREIGN)


def test_signed_request_names_the_lifecycle_subresource(monkeypatch):
    monkeypatch.delenv("MOJOLEARN_R2_ENDPOINT", raising=False)
    now = datetime.datetime(2026, 12, 4, 12, 0, 0, tzinfo=datetime.timezone.utc)
    url, h = L.signed_request("PUT", b"<x/>", creds=CREDS, now=now)
    assert url == "https://acct.r2.cloudflarestorage.com/bkt?lifecycle="
    assert h["x-amz-date"] == "20261204T120000Z" and "content-md5" in h
    assert h["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKFAKE/20261204/auto/s3/aws4_request, "
                                         "SignedHeaders=content-md5;content-type;host;x-amz-content-sha256;x-amz-date, Signature=")
    assert "s3cret" not in str(h)
    # deterministic: the same request signs the same way
    assert L.signed_request("PUT", b"<x/>", creds=CREDS, now=now) == (url, h)


class FakeBucket:
    def __init__(self, config=None):
        self.config, self.calls = config, []

    def __call__(self, req, timeout=None, context=None):
        self.calls.append((req.get_method(), req.full_url))
        if req.get_method() == "PUT":
            self.config = req.data
            return _Resp(200, b"")
        if self.config is None:
            raise urllib.error.HTTPError(req.full_url, 404, "NoSuchLifecycleConfiguration", {}, io.BytesIO(b""))
        return _Resp(200, self.config)


class _Resp(io.BytesIO):
    def __init__(self, status, body):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_apply_merges_puts_and_reads_back(monkeypatch, capsys):
    monkeypatch.setattr(L.box_persist, "load_creds", lambda: CREDS)
    monkeypatch.setenv("MOJOLEARN_R2_ENDPOINT", "http://127.0.0.1:9")
    bucket = FakeBucket(FOREIGN)
    assert L.apply(opener=bucket) == 0
    assert [m for m, _ in bucket.calls] == ["GET", "PUT", "GET"]
    assert all(u.endswith("/bkt?lifecycle=") for _, u in bucket.calls)
    rules = L.rules_in(bucket.config)
    assert "abort-multipart" in rules and rules["mojolearn-box-archive-expire-30d"][1] == "30"
    assert capsys.readouterr().out.count("LIFECYCLE-APPLIED") == 2
    empty = FakeBucket(None)
    assert L.apply(opener=empty) == 0
    assert set(L.rules_in(empty.config)) == set(L.EXPIRE_PREFIXES)
