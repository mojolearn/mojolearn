"""tools/box_persist.py expire: the 30-day rule on box-job objects, with no network (injected list and delete)."""
import argparse
import datetime
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import box_persist as B  # noqa: E402

NOW = datetime.datetime(2026, 12, 4, 12, 0, 0, tzinfo=datetime.timezone.utc)
DAY = datetime.timedelta(days=1)


def objects():
    return {
        "measurements/box-jobs/": [("measurements/box-jobs/2026-10-01/t1/final.00.tgz", NOW - 60 * DAY, 2 * 10**9),
                                   ("measurements/box-jobs/2026-10-01/t1/manifest.json", NOW - 60 * DAY, 100),
                                   ("measurements/box-jobs/2026-12-01/t2/final.00.tgz", NOW - 3 * DAY, 10**9),
                                   ("pinned/measurements/box-jobs/2026-10-01/t1/final.00.tgz", NOW - 60 * DAY, 5)],
        "measurements/box-archive/": [("measurements/box-archive/do-amd/x.tgz", NOW - 31 * DAY, 10**9)],
    }


def run(apply, fail=()):
    deleted, lock = [], threading.Lock()

    def deleter(key):
        with lock:
            deleted.append(key)
        return 500 if key in fail else 204
    rc = B.expire(argparse.Namespace(days=30.0, apply=apply), lister=lambda p: objects()[p], deleter=deleter, now=NOW)
    return rc, sorted(deleted)


def test_dry_run_deletes_nothing_and_counts(capsys):
    rc, deleted = run(False)
    out = capsys.readouterr().out
    assert rc == 0 and deleted == []
    assert "EXPIRE prefix=measurements/box-jobs/ objects=4" in out and "older_than_30d=2" in out
    assert "3 objects, 3.00 GB would be deleted" in out


def test_apply_deletes_old_objects_never_pinned_or_recent(capsys):
    rc, deleted = run(True)
    assert rc == 0
    assert deleted == ["measurements/box-archive/do-amd/x.tgz",
                       "measurements/box-jobs/2026-10-01/t1/final.00.tgz",
                       "measurements/box-jobs/2026-10-01/t1/manifest.json"]
    assert "EXPIRED deleted=3 failed=0 gb=3.00" in capsys.readouterr().out


def test_a_failed_delete_is_reported_and_fails(capsys):
    rc, _ = run(True, fail={"measurements/box-archive/do-amd/x.tgz"})
    out = capsys.readouterr().out
    assert rc == 1
    assert "EXPIRE-FAILED measurements/box-archive/do-amd/x.tgz http=500" in out
    assert "EXPIRED deleted=2 failed=1 gb=2.00" in out


def test_list_page_parses_and_pages():
    body = (b'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            b'<IsTruncated>true</IsTruncated><NextContinuationToken>tok</NextContinuationToken>'
            b'<Contents><Key>measurements/box-jobs/a</Key><LastModified>2026-10-01T03:04:05.000Z</LastModified>'
            b'<Size>7</Size></Contents></ListBucketResult>')
    objs, token = B.parse_list(body)
    assert objs == [("measurements/box-jobs/a", datetime.datetime(2026, 10, 1, 3, 4, 5, tzinfo=datetime.timezone.utc), 7)]
    assert token == "tok"
    assert B.parse_list(body.replace(b"<IsTruncated>true", b"<IsTruncated>false"))[1] is None


def test_list_url_is_signed_with_its_query():
    u = B.sigv4_query("GET", "https", "h", "/bkt", "AK", "SK", "20261204T120000Z", 600,
                      extra={"list-type": "2", "prefix": "measurements/box-jobs/"})
    assert "list-type=2" in u and "prefix=measurements%2Fbox-jobs%2F" in u and "X-Amz-Signature=" in u


def test_down_commands_call_it_once():
    root = os.path.dirname(os.path.dirname(HERE))
    for f in ("tools/nvidia_central.sh", "tools/do_amd_steward.sh"):
        assert open(os.path.join(root, f)).read().count("box_persist.py\" expire --days 30 --apply") == 1, f
