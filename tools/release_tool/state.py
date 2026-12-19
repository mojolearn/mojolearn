# SPDX-License-Identifier: Apache-2.0
"""The release's state and its frozen tree (tools/release_tool/; the command is tools/release_capi.py).

THE STATE is one JSON file, ~/mojolearn-evidence/release/<version>/capi-state.json: the frozen commit, each step's
record (status, line, when it began and ended, its box job and tag), what this freeze carried, and THE CARRY (per
version, kept across freezes). A step is resumable because its record is here; `mark` is the one writer of a step's
record.

THE FROZEN TREE AND THE FREEZE BRANCH (lane w501; 2026-12-18: build-linux's read failed "the checkout is at X, not the
frozen Y" because a tooling commit landed on the branch while the box job ran, and the verify-smoke dispatch failed
"No ref found for: HEAD" from a detached checkout). freeze-commit pushes release/<version>-frozen-<sha10> at the frozen
commit; every later step works in THE FROZEN TREE, a clean worktree of exactly that commit which this tool creates
under the release's directory and reuses (moved to the new commit by a --refreeze): the evidence table
(docs/tests/latest/, seeded from the checkout's, which freeze-commit just wrote), the laptop's scripts and every check
of "the checkout is at the frozen commit" read that tree, so a commit on the release checkout's branch changes nothing
of a running release. Moved by a --refreeze, it is cleaned of whatever the old freeze left (its own .pixi aside) and
keeps the old freeze's install rows, which verdict_table judges by key. No laptop step runs pixi in it.
"""

from .base import *  # noqa: F401,F403


class State:
    #: True for a measurement build (driver.Candidate): no freeze, no frozen tree, no R2 record map, no release workflows
    measurement_build = False

    def __init__(self, args):
        self.args = args
        self.version = args.version
        self.dir = EVIDENCE / "release" / self.version
        self.state_path = self.dir / "capi-state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {"steps": {}}
        self.orch = dict(os.environ, MOJOLEARN_ORCHESTRATOR="1")

    # ---- state
    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True) + "\n")
        tmp.replace(self.state_path)

    def done(self, step):
        return (self.state["steps"].get(step) or {}).get("status") == "done"

    def mark(self, step, status, line, **extra):
        # (lane w506) `began`: when this step first started in this freeze, kept while it is owed or failed, so the
        # status can say how long it has taken; a step that ends green adds its duration to the record --plan's cost
        # lines read (tools/release_tool/status.py note_timing: <evidence>/release/timings.tsv)
        prev = self.state["steps"].get(step) or {}
        began = prev.get("began") if prev.get("status") in ("owed", "failed") else None
        self.state["steps"][step] = dict(extra, status=status, line=line, at=now(), began=began or now())
        self.save()
        if status == "done":
            STATUS.note_timing(EVIDENCE, self.version, self.commit, step, self.state["steps"][step])

    @property
    def commit(self):
        return self.state.get("commit")

    @property
    def checks(self):
        """THE CHECKS COMMIT (lane w506, 2026-12-19; Andrew: "freeze the shipped bytes, not a commit"). `commit` is the
        source the shipped bytes were built from: it names the release's directory, the candidate tags, the wheels, the
        version tags, and it never moves without a rebuild (--refreeze). `checks` is the commit whose check programs,
        gate scripts and evidence table the steps after the build use: the frozen tree is at it, every row and table
        is written for it, the box jobs are synced to it. It is `commit` until `--retool` moves it (retool), which is
        allowed only to a descendant that changes nothing a shipped file is built from; then what a moved file feeds
        reruns by its key and nothing else does."""
        return self.state.get("checks_commit") or self.commit

    @property
    def rel(self):
        return self.dir / (self.commit or "unfrozen")[:12]

    def dist(self, platform):
        return self.rel / "dist" / platform

    def wheels(self):
        return sorted(self.rel.glob("dist/*/*.whl"))

    # ---- THE FROZEN TREE AND THE FREEZE BRANCH (lane w501; the module note)
    #: a measurement build (Candidate) works in the checkout; a release in its frozen tree
    uses_tree = True

    @property
    def freeze_branch(self):
        """The branch freeze-commit pushes at the frozen commit: the ref every workflow of this freeze is dispatched on
        (never the checkout's HEAD, which a detached checkout does not have) and the record step's evidence goes to."""
        return "release/%s-frozen-%s" % (self.version, (self.commit or "")[:10])

    @property
    def tree_path(self):
        """Where THE FROZEN TREE lives: one per version, moved from freeze to freeze (its .pixi stays with it)."""
        return self.dir / "frozen-tree"

    @property
    def repo(self):
        """The checkout every step after freeze-commit reads and writes: THE FROZEN TREE once ensure_tree made it for
        this commit, else the release checkout (ROOT: the freeze itself, a measurement build, a step called alone)."""
        if self.state.get("tree_commit") and self.state.get("tree_commit") == self.checks:
            return self.tree_path
        return ROOT

    def repo_git(self, *args, check=True):
        """git in self.repo (the plain git() when that is the release checkout)."""
        repo = self.repo
        kw = {} if check else {"check": False}
        return git(*args, **kw) if repo == ROOT else git("-C", str(repo), *args, **kw)

    @staticmethod
    def tree_changes(tree):
        """The tracked changes of TREE outside the evidence table (written after the freeze, by design)."""
        out = git("-C", str(tree), "status", "--porcelain", "--untracked-files=no", check=False)
        return [ln for ln in out.splitlines() if ln.strip()
                and not ln.split(None, 1)[-1].startswith(LATEST_DIR + "/")]

    def ensure_tree(self):
        """THE FROZEN TREE of this freeze: a clean worktree of exactly self.commit at tree_path, made by this tool and
        reused. A tree at another commit (a --refreeze) is moved to this one (`checkout --force --detach`: it holds
        nothing but the evidence table of the old freeze, which is of that commit only); a missing or broken one is made
        again. When it is made or moved, its evidence table is seeded from the release checkout's (freeze-commit wrote
        the release run's table there, for exactly this commit). FAILS when the tree is not exactly the commit after
        that. Returns the tree."""
        try:
            tree = self._ensure_tree()
        except subprocess.CalledProcessError as e:
            raise Failed("the frozen tree %s could not be made at %s: %s" % (
                self.tree_path, (self.checks or "?")[:12], ((e.stderr or "") if isinstance(e.stderr, str)
                                                            else "").strip()[-300:] or e))
        # THE WHOLE TREE (lane w506, 2026-12-19): a release checkout made lean (a sparse checkout) hands its patterns to
        # the worktrees made from it, and at 0.9.1 the record step's `git add` of bench/results/release_evidence/ was
        # refused because that directory was outside them. The frozen tree always holds every path of its commit.
        git("-C", str(tree), "sparse-checkout", "disable", check=False)
        self.table_restore()
        return tree

    # ---- THE KEPT TABLE (lane w506, 2026-12-19). At 0.9.1 admit refused because the release worktree's
    # docs/tests/latest held an older commit's table: a `git checkout -- docs/tests/latest` there had put the committed
    # one back over the freeze's own. The freeze's table is now kept outside every git worktree, after each step, and
    # put back before a step when the tree's is no longer of this freeze.
    @property
    def table_kept(self):
        return self.dir / "evidence-table" / (self.checks or "unfrozen")[:12]

    def table_sha(self, directory):
        """The commit the evidence table under DIRECTORY was written for ("" when there is none)."""
        try:
            return VT.read_table(Path(directory))[0].get("sha") or ""
        except (OSError, ValueError, KeyError):
            return ""

    def table_keep(self):
        """Keep the frozen tree's evidence table (docs/tests/latest/, whole: every table and log) beside the release's
        state, when it is this freeze's (its head names the checks commit). Written to a new directory and renamed, so
        a kept table is never half a copy."""
        src = self.repo / LATEST_DIR
        if self.repo == ROOT or not self.checks or self.table_sha(src) != self.checks:
            return False
        dst = self.table_kept
        tmp = dst.with_name(dst.name + ".new")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, tmp)
        if dst.exists():
            shutil.rmtree(dst)
        tmp.rename(dst)
        return True

    def table_restore(self):
        """Put the kept table back when the frozen tree's evidence table is not this freeze's (gone, or another
        commit's: something outside this tool rewrote it) and the kept one is. Says so in one line."""
        dest = self.tree_path / LATEST_DIR
        if not self.checks or self.state.get("tree_commit") != self.checks or self.table_sha(dest) == self.checks:
            return False
        if self.table_sha(self.table_kept) != self.checks:
            return False
        found = self.table_sha(dest)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.table_kept, dest)
        print("the frozen tree's evidence table was %s; this freeze's kept table of %s is put back (%s)" % (
            ("of %s" % found[:12]) if found else "gone", self.checks[:12], self.table_kept))
        return True

    def _ensure_tree(self):
        tree = self.tree_path
        want = git("rev-parse", self.checks + "^{commit}")
        head = git("-C", str(tree), "rev-parse", "HEAD", check=False) if (tree / ".git").exists() else ""
        if head and head != want and self.state.get("tree_commit") == want and self.evidence_on(tree, want, head):
            # (audit w505a) THIS freeze's tree with the record step's evidence commit on it (a record step retried after
            # its commit: a refused push or a refused fast-forward of main). It was taken for another freeze's tree and
            # moved back with `checkout --force` and `git clean`, which reset the evidence table to the frozen commit's
            # and reseeded it from the release checkout: the retry then committed a table without the admitted columns,
            # the fast tables and the linked rows. Kept as it is
            changes = self.tree_changes(tree)
            if changes:
                raise Failed("the frozen tree %s holds the evidence commit %s with changes (%s)" % (
                    tree, head[:12], ", ".join(changes[:4])))
            return tree
        if head == want and self.state.get("tree_commit") == want:
            changes = self.tree_changes(tree)
            if not changes:
                return tree
            # this freeze's tree with a stray change outside the evidence table: those files restored from the commit
            # (the table, written by this freeze's steps, is kept)
            git("-C", str(tree), "checkout", "-q", want, "--", *[ln.split(None, 1)[-1] for ln in changes])
        else:
            kept = None
            if head and (tree / ".git").exists():
                # (audit w501a) THE INSTALL ROWS of the old freeze (the GPU gates' linked rows among them) are kept
                # beside the new freeze's table: verdict_table.install_gate takes a row executed at another commit only
                # when its key and every file it ran over are this commit's, else it is stale and the part runs
                kept = self.dir / "frozen-tree-install-rows"
                if kept.exists():
                    shutil.rmtree(kept)
                # (lane w506: the brew row's log too, logs/brew/: the brew and toolbox rows are carried by key now)
                for rel in (VT.INSTALL_TABLE, VT.INSTALL_LOGS.rstrip("/"), VT.BREW_LOGS.rstrip("/")):
                    src = tree / LATEST_DIR / rel
                    if src.is_file():
                        kept.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, kept / rel)
                    elif src.is_dir():
                        shutil.copytree(src, kept / rel)
                # another freeze's tree (a --refreeze): moved; it holds nothing of this commit. (audit w501a) Every
                # untracked or ignored file the old freeze's steps left goes too (a stray build output is never read by
                # this freeze's steps), the tree's own pixi environment aside
                git("-C", str(tree), "checkout", "-q", "--force", "--detach", want)
                git("-C", str(tree), "clean", "-q", "-ffdx", "-e", ".pixi")
            else:
                if tree.exists():
                    shutil.rmtree(tree, ignore_errors=True)
                # (a registration whose directory is gone makes `worktree add` refuse the path: pruned first)
                git("worktree", "prune", check=False)
                tree.parent.mkdir(parents=True, exist_ok=True)
                git("worktree", "add", "--detach", str(tree), want)
            # the evidence table of this freeze: the one freeze-commit wrote in the release checkout
            seeded = tree / LATEST_DIR
            source = ROOT / LATEST_DIR
            # (lane w506) THE KEPT TABLE of this commit, when the release checkout's is another commit's (the checkout
            # moved on, or its table was put back to the committed one)
            if self.table_sha(source) != want and self.table_sha(self.table_kept) == want:
                source = self.table_kept
            if source.is_dir():
                if seeded.exists():
                    shutil.rmtree(seeded)
                shutil.copytree(source, seeded)
            if kept is not None and (kept / VT.INSTALL_TABLE).is_file():
                # (the old freeze's rows are of this version and newer than the checkout's committed table, which is the
                # last release's: they replace it, logs with them; each row is judged by its key, never taken as such)
                seeded.mkdir(parents=True, exist_ok=True)
                shutil.copy2(kept / VT.INSTALL_TABLE, seeded / VT.INSTALL_TABLE)
                logs = seeded / VT.INSTALL_LOGS.rstrip("/")
                if logs.exists():
                    shutil.rmtree(logs)
                if (kept / VT.INSTALL_LOGS.rstrip("/")).is_dir():
                    shutil.copytree(kept / VT.INSTALL_LOGS.rstrip("/"), logs)
                brew_logs = seeded / VT.BREW_LOGS.rstrip("/")
                if (kept / VT.BREW_LOGS.rstrip("/")).is_dir():
                    if brew_logs.exists():
                        shutil.rmtree(brew_logs)
                    shutil.copytree(kept / VT.BREW_LOGS.rstrip("/"), brew_logs)
        head = git("-C", str(tree), "rev-parse", "HEAD", check=False)
        changes = self.tree_changes(tree)
        if head != want or changes:
            raise Failed("the frozen tree %s is at %s%s, not exactly the frozen commit %s" % (
                tree, head[:12] or "nothing", " with changes (%s)" % ", ".join(changes[:4]) if changes else "",
                want[:12]))
        self.state["tree_commit"] = want
        self.save()
        return tree

    @staticmethod
    def evidence_on(tree, want, head):
        """(audit w505a) True when HEAD of TREE is the record step's evidence on the frozen commit WANT: WANT is its
        ancestor and every file that differs between them is under the evidence table (docs/tests/latest/) or the
        release evidence set (tools/release_evidence_set.py EVIDENCE_DIR)."""
        import release_evidence_set as ES
        if subprocess.run(["git", "-C", str(tree), "merge-base", "--is-ancestor", want, head],
                          capture_output=True).returncode != 0:
            return False
        changed = git("-C", str(tree), "diff", "--name-only", want, head, check=False).splitlines()
        allowed = (LATEST_DIR.rstrip("/") + "/", str(ES.EVIDENCE_DIR).rstrip("/") + "/")
        # (lane w506) and the records commit's own files, which the evidence commit sits on (channels.records_commit)
        from .channels import RECORDS_FILES
        return bool(changed) and all(p.startswith(allowed) or p in RECORDS_FILES for p in changed)

    def mojo_compiler(self):
        """THE PINNED MOJO of the frozen tree's one laptop compile (native_archive.py mojo, build-macos), as its --mojo
        arguments. (audit w501a: the lane linked the tree's .pixi to the checkout's, and `pixi run --manifest-path
        <tree>/pixi.toml` through that link could rewrite the checkout's environment's records, or make a second
        multi-GB environment when it judged the link unsatisfied.) When the tree's pixi.toml and pixi.lock are the
        checkout's, the compiler is the checkout's environment, named explicitly: a script in the release's directory
        that runs `pixi run --frozen --manifest-path <checkout>/pixi.toml mojo`; otherwise [] and native_archive.py uses
        the tree's own (pixi makes it once, at its first use, and it stays with the tree across freezes: `git clean`
        spares .pixi). Every other laptop step runs this tool's Python (PY) and the checkout's runtime libraries."""
        tree = self.repo
        same = tree == ROOT or all((ROOT / f).is_file() and (tree / f).is_file()
                                   and (ROOT / f).read_bytes() == (tree / f).read_bytes()
                                   for f in ("pixi.toml", "pixi.lock"))
        if not same:
            return []
        wrapper = self.dir / "mojo-of-the-checkout.sh"
        wrapper.parent.mkdir(parents=True, exist_ok=True)
        wrapper.write_text("#!/bin/sh\n# tools/release_capi.py mojo_compiler: the release checkout's pinned Mojo\n"
                           "exec pixi run --frozen --manifest-path '%s' mojo \"$@\"\n" % (ROOT / "pixi.toml"))
        wrapper.chmod(0o755)
        return ["--mojo", str(wrapper)]

    def push_freeze_branch(self, head):
        """THE FREEZE BRANCH: release/<version>-frozen-<sha10> pushed at HEAD (a branch of that name at another commit
        cannot exist: the name holds the sha). FAILS naming git's words when the push is refused."""
        branch = "release/%s-frozen-%s" % (self.version, head[:10])
        try:
            git("push", "-q", "origin", "%s:refs/heads/%s" % (head, branch))
        except subprocess.CalledProcessError as e:
            raise Failed("the freeze branch %s was not pushed: %s" % (branch, (e.stderr or "").strip()[-300:]))
        return branch

    def refreeze(self):
        """--refreeze: the state of the old freeze (PER_FREEZE, every step's record) is set aside under "freezes" (its
        commit, when, each step's status and line) and dropped; what is kept is per version and keyed by content: THE
        CARRY, the release run's record (by commit), the TestPyPI record (by manifest), the crates and tags records."""
        old = self.state.get("commit")
        if old:
            self.state.setdefault("freezes", []).append(dict(
                commit=old, at=now(), steps={s: {k: st[k] for k in ("status", "line", "tag", "inputs") if k in st}
                                             for s, st in (self.state.get("steps") or {}).items()}))
        for k in PER_FREEZE:
            self.state.pop(k, None)
        self.state["steps"] = {}
