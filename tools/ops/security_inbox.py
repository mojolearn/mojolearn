# SPDX-License-Identifier: Apache-2.0
"""Refresh Mojolearn's local security inbox from GitHub. No mailbox, issue or CI job.

Only fixed fields leave gh. Never log API bodies, stderr, submitted text or secret
values. Each independent feed gets a reader. A failed feed makes the snapshot
incomplete and the command exits nonzero, even if other feeds were empty.
"""
import concurrent.futures
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

REPO = "mojolearn/mojolearn"
INBOX = Path.home() / "mojolearn-evidence" / "security" / "inbox.json"
FEEDS = {
    "dependabot": ("dependabot/alerts?state=open", ".number", ".security_advisory.severity"),
    "secret-scanning": ("secret-scanning/alerts?state=open", ".number", "null"),
    "advisories": ("security-advisories", ".ghsa_id", ".severity"),
}
STATES = {"open", "triage", "draft", "published", "closed", "withdrawn"}
SEVERITIES = {"critical", "high", "medium", "moderate", "low", "unknown"}


def reporting_status():
    """An empty list of advisories says nothing about whether users can report privately."""
    try:
        result = subprocess.run(["gh", "api", "--hostname", "github.com", "--method", "GET",
                                 "repos/%s/private-vulnerability-reporting" % REPO, "--jq", ".enabled"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                                timeout=15, text=True)
        return {"true": "enabled", "false": "disabled"}.get(result.stdout.strip(), "unavailable")
    except (ValueError, OSError, subprocess.SubprocessError):
        return "unavailable"


def read_feed(feed):
    endpoint, key, severity = FEEDS[feed]
    endpoint += ("&" if "?" in endpoint else "?") + "per_page=100"
    fields = ".[] | [%s, .state, (%s // \"unknown\")] | @json" % (key, severity)
    command = ["gh", "api", "--hostname", "github.com", "--method", "GET",
               "repos/%s/%s" % (REPO, endpoint), "--paginate", "--jq", fields]
    try:
        response = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  check=True, timeout=90, text=True)
        alerts = []
        for line in response.stdout.splitlines():
            ident, state, level = json.loads(line)
            if state not in STATES or level not in SEVERITIES:
                raise ValueError
            if feed == "advisories":
                if not re.fullmatch(r"GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4}", ident):
                    raise ValueError
                if state in {"published", "closed", "withdrawn"}:
                    continue
            elif type(ident) is not int or ident <= 0 or state != "open":
                raise ValueError
            alerts.append(dict(id=ident, state=state, severity=level,
                               url="https://github.com/%s/security/%s/%s" % (REPO, feed, ident)))
        return dict(status="ok", alerts=alerts)
    except (ValueError, TypeError, OSError, subprocess.SubprocessError):
        return dict(status="unavailable", alerts=None)


def refresh(path=INBOX):
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(FEEDS) + 1, os.cpu_count() or 1)) as pool:
        reporting = pool.submit(reporting_status)
        feeds = dict(zip(FEEDS, pool.map(read_feed, FEEDS)))
        feeds["advisories"]["private_reporting"] = reporting.result()
    snapshot = dict(repository=REPO, checked_at=dt.datetime.now(dt.timezone.utc).isoformat(), feeds=feeds)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink() or path.parent.stat().st_uid != os.getuid():
        raise PermissionError("Use a private directory owned by this user")
    path.parent.chmod(0o700)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(snapshot, handle, indent=2)
        handle.write("\n")
    os.replace(handle.name, path)
    return feeds


def incomplete(feeds):
    return (any(result["status"] != "ok" for result in feeds.values())
            or feeds["advisories"]["private_reporting"] != "enabled")


def release_notice():
    """Keep the release transcript generic. An unreadable inbox never means zero alerts."""
    try:
        feeds = refresh()
    except OSError:
        print("WARNING: security inbox could not be written. Ignore any previous snapshot.")
        return
    if incomplete(feeds):
        print("WARNING: incomplete security inbox. Review the private snapshot before publishing.")
    elif any(result["alerts"] for result in feeds.values()):
        print("Review the private security inbox before publishing.")
    else:
        print("Security inbox refreshed.")


def main():
    feeds = refresh()
    for name, result in feeds.items():
        print(name, len(result["alerts"]) if result["status"] == "ok" else "unavailable")
    print("private reporting", feeds["advisories"]["private_reporting"])
    print(INBOX)
    return int(incomplete(feeds))


if __name__ == "__main__":
    raise SystemExit(main())
