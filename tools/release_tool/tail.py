# SPDX-License-Identifier: Apache-2.0
"""THE TAIL ON GITHUB (lane w506, 2026-12-19; Andrew: "why does crates.io the tags the record homebrew julia ... need the
laptop? can that go in ci cd?"). tools/release_tool/; the command is tools/release_capi.py.

After the admission, everything left is small and needs no Mac: PyPI, the published check, the crates, the evidence
commit with the tags and main, the Homebrew tap, the Julia registration. `--publish pypi --tail` makes this
Mac's publish step do only what needs its files (the release gate, the sealed candidate) and then hand the rest to
.github/workflows/release-tail.yml in ONE dispatch. A rerun reads that run: owed while it works, FAILED naming the
stage that stopped (rerun the failed jobs on GitHub: every stage resumes), and when it is green the stages' records
come back into this Mac's state.

What travels. The stages run THIS TOOL on a runner (`release_capi.py tail <stage>`: the same steps, no second copy),
so they need the release's state and the small files the record is made of. `tail_pack` puts them in one archive:
the state file, the columns' reports and records, the admission, the ledger, the audit, the sums, the keys bundle,
the logs and this freeze's kept evidence table. It holds this machine's paths and raw logs, so it is NOT public: it
is an asset of a DRAFT release (release-state-<version>-<commit12>, readable only with the repository's token),
pinned by its sha256 in the dispatch. The wheels and archives are not in it: the runner takes them from the
candidate release and checks each against the freeze manifest (tools/ops/release_tail_restore.sh).

The one secret (a repository secret, never printed, never an input): CARGO_REGISTRY_TOKEN for the crates. The stage
stops with one line naming it when it is not set. The Homebrew tap is another repository and needs no secret: when
the run is green this Mac pushes it with its own GitHub login (channels.machine_channels), and moves the R package's
branch in this repository (channels.publish_r_branch: R-universe builds from it); both are the end of `tail_read`.
The tail's own homebrew job pushes the tap only when a secret HOMEBREW_TAP_TOKEN exists, and says so when not.
"""

from .base import *  # noqa: F401,F403

TAIL_WORKFLOW = "release-tail.yml"
#: the stages a runner runs, in order (release-tail.yml's jobs), and the release steps each one completes
TAIL_STAGES = ("pypi", "published", "crates", "record")
#: what goes into the state archive, relative to the release's directory of this freeze (state.rel)
TAIL_FILES = ("reports", "records", "admit.json", "ledger.json", "audit.json", "SHA256SUMS", "logs", "published")
#: the keys of the state a runner's stages write, brought back into this Mac's state when the run is green
TAIL_STATE = ("testpypi", "crates", "tags_pushed", "main_moved")
TAIL_STEPS = ("publish", "published", "crates", "record")


class Tail:
    @property
    def tail_tag(self):
        return "release-state-%s-%s" % (self.version, self.commit[:12])

    def tail_pack(self):
        """(the archive, its sha256): the state and the record's small files (the module note), paths relative to the
        evidence root so a runner unpacks them where this tool looks (MOJOLEARN_EVIDENCE_ROOT)."""
        import tarfile
        self.table_keep()
        out = self.rel / "release-state.tar.gz"
        base = EVIDENCE
        wanted = [self.state_path] + [self.rel / n for n in TAIL_FILES + (CC.KEYS_BUNDLE,)] + [self.table_kept]
        with tarfile.open(out, "w:gz") as tar:
            for p in wanted:
                if p.exists():
                    tar.add(str(p), arcname=str(p.relative_to(base)))
        return out, sha256(out)

    def tail(self):
        """The publish step's end under --tail: the state archive on the draft release, release-tail.yml dispatched
        once on the candidate tag (its run found by a token in its run-name), then read on every rerun."""
        st = self.state.get("tail") or {}
        logs = self.rel / "logs"
        if st.get("candidate") != self.candidate_tag or not st.get("token"):
            import secrets
            archive, digest = self.tail_pack()
            tag = self.tail_tag
            # the draft that holds the archive: made again whole (a draft is private and never a user's download)
            run(["gh", "release", "delete", tag, "--repo", REPO, "--yes"], logs / "tail-draft.log", check=False)
            run(["gh", "release", "create", tag, "--repo", REPO, "--draft", "--prerelease", "--target", self.checks,
                 "--title", "Mojolearn %s release state (private)" % self.version, "--notes",
                 "The state the release's last stages run from. Not a download.", str(archive)],
                logs / "tail-draft.log")
            token = secrets.token_hex(6)
            # (channels.py) a channel the readiness gate holds back is not handed over; the workflow runs from THE
            # CHANNEL REF (the current tooling), with the seal's sha256 as its proof of what it may publish
            held = self.state.get("held") or {}
            asked = [c.strip() for c in (getattr(self.args, "channels", "") or "").split(",") if c.strip()]
            inputs = dict(version=self.version, candidate_tag=self.candidate_tag,
                          manifest_sha256=self.state["manifest_sha256"],
                          seal_sha256=(self.state.get("seal") or {}).get("sha256", ""),
                          state_tag=tag, state_sha256=digest,
                          crates="true" if getattr(self.args, "crates", False) and "crates" not in held else "false",
                          channels=",".join(c for c in asked if c not in held), token=token)
            cmd = ["gh", "workflow", "run", TAIL_WORKFLOW, "--repo", REPO, "--ref", self.push_channel_ref()]
            for k, v in inputs.items():
                cmd += ["-f", "%s=%s" % (k, v)]
            run(cmd, logs / "tail-dispatch.log")
            self.state["tail"] = dict(candidate=self.candidate_tag, token=token, state_sha256=digest, at=now(),
                                      crates=inputs["crates"], channels=inputs["channels"])
            self.save()
            raise Owed("%s dispatched on %s (run-name token %s): PyPI, the published check%s, the record%s run on "
                       "GitHub; rerun the release to read it" % (
                           TAIL_WORKFLOW, self.candidate_tag, token,
                           ", the crates" if inputs["crates"] == "true" else "",
                           (" and " + inputs["channels"]) if inputs["channels"] else ""))
        return self.tail_read(st, logs)

    def tail_run(self, st, logs):
        """The tail's workflow run (its id and view), found by the token in its run-name; None while GitHub does not
        list it yet."""
        run(["gh", "run", "list", "--repo", REPO, "--workflow", TAIL_WORKFLOW, "--event", "workflow_dispatch",
             "--limit", "30", "--json", "databaseId,displayTitle,status,conclusion"], logs / "tail-list.log")
        found = [r for r in json.loads((logs / "tail-list.log").read_text() or "[]")
                 if str(r.get("displayTitle", "")).endswith(st["token"])]
        if not found:
            return None
        run_id = str(found[0]["databaseId"])
        run(["gh", "run", "view", run_id, "--repo", REPO, "--json", "status,conclusion,jobs,url"],
            logs / "tail-view.log")
        return dict(json.loads((logs / "tail-view.log").read_text()), id=run_id)

    def tail_read(self, st, logs):
        """The dispatched tail read: OWED while it runs (with each stage's state), FAILED naming the stages that
        stopped, and green: the stages' records taken into this state (the state file the last stage left, the
        run's artifact release-tail-state), so publish, published, crates and record are done here too."""
        view = self.tail_run(st, logs)
        if view is None:
            raise Owed("%s (token %s) is not listed yet: rerun the release to read it" % (TAIL_WORKFLOW, st["token"]))
        jobs = ["%s %s" % (j.get("name"), j.get("conclusion") or j.get("status")) for j in view.get("jobs") or []]
        self.state["tail"] = dict(st, run_id=view["id"], url=view.get("url"), jobs=jobs)
        self.save()
        if view.get("status") != "completed":
            raise Owed("%s run %s is running (%s): rerun the release to read it" % (
                TAIL_WORKFLOW, view["id"], "; ".join(jobs) or "no job yet"))
        if view.get("conclusion") != "success":
            red = [j for j in jobs if not j.endswith((" success", " skipped"))]
            raise Failed("%s run %s ended %s (%s): fix what the stage says, then rerun its failed jobs on GitHub "
                         "(`gh run rerun %s --failed`: a green stage is not run again) and rerun the release (%s)" % (
                             TAIL_WORKFLOW, view["id"], view.get("conclusion"), "; ".join(red) or "no job named",
                             view["id"], view.get("url")), kind="infrastructure")
        dest = self.rel / "tail-state"
        if dest.exists():
            shutil.rmtree(dest)
        run(["gh", "run", "download", view["id"], "--repo", REPO, "-n", "release-tail-state", "-D", dest],
            logs / "tail-download.log")
        theirs = json.loads((dest / "capi-state.json").read_text())
        if theirs.get("commit") != self.commit or theirs.get("manifest_sha256") != self.state.get("manifest_sha256"):
            raise Failed("the tail's state is of %s (manifest %s), not this freeze's %s (%s)" % (
                str(theirs.get("commit"))[:12], str(theirs.get("manifest_sha256"))[:12], self.commit[:12],
                str(self.state.get("manifest_sha256"))[:12]))
        for k in TAIL_STATE:
            if k in theirs:
                self.state[k] = theirs[k]
        for s in TAIL_STEPS:
            if (theirs.get("steps") or {}).get(s):
                self.state["steps"][s] = theirs["steps"][s]
        self.save()
        missing = [s for s in ("publish", "published", "record") if not self.done(s)]
        if missing:
            raise Failed("the tail's run %s is green but its state does not hold %s done (%s)" % (
                view["id"], ", ".join(missing), dest / "capi-state.json"))
        # the tail is green, so the tag exists: what this machine pushes (the R package's branch in this repository,
        # channels.publish_r_branch; the Homebrew tap with its own login, channels.machine_channels). A failure here
        # fails the publish step with the tail's work kept; the rerun reads the green run again and tries only the
        # channel left
        pushed = "; ".join(x for x in (self.publish_r_branch(), self.machine_channels()) if x)
        return "published to pypi by %s run %s (%s); %s%s" % (
            TAIL_WORKFLOW, view["id"], view.get("url"), self.state["steps"]["record"].get("line", ""),
            "; " + pushed if pushed else "")

    def tail_stage(self, stage):
        """One stage, ON A RUNNER (release-tail.yml; `release_capi.py tail <stage> --version V`): the state restored
        under MOJOLEARN_EVIDENCE_ROOT (tools/ops/release_tail_restore.sh). `pypi` is the upload (publish_upload) and
        marks the publish step done; the others are the release's own steps, through go(). Returns the exit code."""
        if stage not in TAIL_STAGES:
            raise Failed("no stage %r (one of %s)" % (stage, ", ".join(TAIL_STAGES)))
        if not self.commit or not self.state.get("manifest_sha256"):
            raise Failed("no sealed freeze in the restored state (%s)" % self.state_path)
        if stage == "pypi":
            if self.done("publish") and self.state["steps"]["publish"].get("publish") == "pypi":
                print("== publish: done (%s)" % self.state["steps"]["publish"]["line"])
                return 0
            line = self.publish_upload("pypi")
            self.mark("publish", "done", line, publish="pypi")
            print("== publish: done (%s)" % line)
            return 0
        self.args.only = stage
        rc = self.go()
        # (a stage that ends owed is not green on a runner: nothing reruns it there but a person)
        if rc == 0 and not self.done(stage):
            print("== %s: not done (%s)" % (stage, (self.state["steps"].get(stage) or {}).get("line", "")))
            return 1
        return rc
