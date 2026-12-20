# SPDX-License-Identifier: Apache-2.0
"""THE SEAL AND THE CHANNELS (lane w506, 2026-12-19). tools/release_tool/; the command is tools/release_capi.py.

The principle (the review Andrew endorsed): "A distribution failure must never invalidate successful product
verification unless the product artifacts or relevant verification inputs change."

    development branch -> freeze the product artifacts once -> verify the exact artifacts once
        -> SEAL the artifacts and the evidence -> the channels, each FROM the seal

THE SEAL (tools/ops/release_seal.py). When the admission and the release gate have passed, the publish step seals the
candidate release once: the files, the evidence tables and release-seal.json, which names every one by sha256 and
says what passed. From then on the publish step runs no gate again: a rerun re-hashes the seal (seal_problems) and
goes to the channels. A channel's workflow runs from THE CHANNEL REF, the current tooling pushed to
release/<version>-channels, never from the frozen commit's copy of the tooling, and proves only what matters: the
seal is the recorded one and every byte it uploads is the seal's. A workflow, a runner label or a limit can be fixed
and dispatched again as often as it takes; nothing is frozen, built or verified again.

ONE READINESS GATE FOR EVERY CHANNEL (Andrew, 2026-12-19: "we should test for every language first.... before
releasing for any language right?"). Before the first upload to any channel, `readiness` makes one table for the
SEALED artifacts: per channel, what was tested without publishing, green or red, and where the evidence is. Nothing is
published anywhere unless every row is green, or the orchestrator holds a channel back by name (`--hold crates,julia`:
exactly those are left out, the rest go, and --status says which are held and why).

THE ORDER OF THE CHANNELS, and why a later failure cannot leave a user with a broken install: every channel but PyPI
and crates.io installs the native library from the sealed GitHub release, which exists before any channel starts.
  1. PyPI: mojolearn-core, then mojolearn-nvidia and mojolearn-amd, then mojolearn (each package after the ones it
     requires, in one workflow run), then the published check
  2. crates.io: mojolearn-sys, then mojolearn, which requires exactly it
  3. the record: the evidence commit, then the tags v<version> (Lean 4 reads it) and go/mojolearn/v<version> (the Go
     proxy keeps a tag's content for ever) together, then the GitHub release made the latest (the MATLAB toolbox and
     the archives), then main. The tags come after PyPI and crates.io because they cannot be taken back
  4. Homebrew: the formula's URLs are the sealed release's
  5. Julia: Artifacts.toml of the sealed archives, the registration (General merges it days later)
  6. R: R-universe and CRAN, by hand (docs/release/R.md)
A channel that fails after others published is retried alone, from the seal; it invalidates nothing.

TestPyPI is a rehearsal (`--publish testpypi`): never a step of the PyPI path; a file over its 100 MiB limit is left
out there with a plain line; whatever it answers is recorded and blocks nothing.
"""

from .base import *  # noqa: F401,F403

#: the channels a release publishes to, in the order above
CHANNELS = ("pypi", "crates", "go", "lean", "matlab", "homebrew", "julia", "r")
#: the install row (tools/ops/verdict_table.py THE INSTALL ROWS) and what it tests, per channel
INSTALL_OF = {
    "pypi": ("python", "the wheels installed into a fresh environment, the package imported and run"),
    "crates": ("rust", "`cargo publish --dry-run --workspace` of both crates and the program over the real library"),
    "go": ("go", "the Go module built and run over the sealed archive"),
    "lean": ("lean", "the Lean package built with Lake and run"),
    "matlab": ("matlab", "the MATLAB package's gateway built and run"),
    "homebrew": ("brew", "the formula installed from the sealed archive, `brew test`"),
    "julia": ("julia", "the Julia package added into a clean depot from the sealed archives"),
    "r": ("r", "`R CMD build` and `R CMD check --as-cran`"),
}
#: languages with no index of their own: they ship in the sealed GitHub release's archives
ARCHIVE_LANGUAGES = ("c", "cpp", "mojo")
GREEN, RED, HELD = "green", "RED", "held"
#: the repository secret a channel's job needs when the tail publishes it (tail.py), by channel
SECRET_OF = {"crates": "CARGO_REGISTRY_TOKEN"}
#: THE CHANNEL THIS MACHINE PUSHES (2026-12-19). The Homebrew tap is another repository of the organization. A
#: workflow of this repository could push to it only with a token someone makes and stores as a secret; the
#: organization allows no deploy keys, and no such token exists. The release machine's own GitHub login (git and gh,
#: as the operator set them up) has the right to push to it, so the release tool pushes it itself, after the
#: record: {channel: (the environment variable that names another repository, the repository)}. No token is read,
#: stored or printed here: git asks gh's credential helper. (The tail has a small job that pushes the tap when a
#: secret HOMEBREW_TAP_TOKEN exists; without it the job says so and this machine's step does the work.)
MACHINE_CHANNELS = {"homebrew": ("MOJOLEARN_HOMEBREW_TAP", "mojolearn/homebrew-tap")}
#: THE R PACKAGE'S BRANCH in this repository: the one ref R-universe's registry names, set once (docs/release/R.md
#: "R-universe"; publish_r_branch moves it at a release whose R package changed). The registry repository is never
#: written by a release.
R_BRANCH = "r-package"
R_UNIVERSE_API = "https://mojolearn.r-universe.dev/api/packages/mojolearn"


def r_universe_serves(opener=None):
    """One plain sentence: what R-universe serves of mojolearn now (its version and the commit it was built from),
    read from its public API. Never a failure: R-universe builds on its own schedule, some time after the branch
    moves, and may not answer."""
    import urllib.request
    try:
        with (opener or urllib.request.urlopen)(R_UNIVERSE_API, timeout=30) as got:
            doc = json.loads(got.read().decode("utf-8", "replace"))
        return "R-universe serves mojolearn %s now (built from %s)" % (
            doc.get("Version", "?"), str(doc.get("RemoteSha") or "?")[:12])
    except Exception as e:   # noqa: BLE001  (a report line, never a gate)
        return "R-universe did not say what it serves now (%s)" % type(e).__name__
#: a push or a clone over an intermittent connection: tries, and the seconds between two
MACHINE_TRIES, MACHINE_WAIT = 6, 20
#: git, with the machine's gh login as its credential for github.com (the helper hands it to git; nothing here sees it)
GIT_AS_GH = ("git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential")


def machine_repository(channel):
    """The repository the release machine pushes for CHANNEL (MACHINE_CHANNELS; its variable names another one)."""
    variable, default = MACHINE_CHANNELS[channel]
    return os.environ.get(variable) or default


def universe_problem(root):
    """"" when packaging/r-universe/packages.json (the copy of the registry's one file) has exactly one entry of
    mojolearn that builds r/mojolearn from R_BRANCH, else what is wrong with it."""
    try:
        doc = json.loads((Path(root) / "packaging" / "r-universe" / "packages.json").read_text())
    except (OSError, ValueError) as e:
        return "packaging/r-universe/packages.json cannot be read (%s)" % e
    mine = [e for e in doc if isinstance(e, dict) and e.get("package") == "mojolearn"]
    if len(mine) != 1:
        return "packaging/r-universe/packages.json holds %d entries of mojolearn" % len(mine)
    if mine[0].get("branch") != R_BRANCH or mine[0].get("subdir") != "r/mojolearn":
        return "packaging/r-universe/packages.json builds %s of %s, not r/mojolearn of the branch %s" % (
            mine[0].get("subdir"), mine[0].get("branch"), R_BRANCH)
    return ""
READINESS_FILE = "READINESS.md"


def artifact_rows(wheels, version, crates_bytes=None, opener=None, sizes=None):
    """The readiness rows that are read from the candidate's files alone (the same rows in the rehearsal, before a
    freeze, and at the gate, over the sealed files): [(channel, what, state, evidence)]. WHEELS: the wheel paths;
    CRATES_BYTES: {crate: an upper bound of its packed size}; OPENER, SIZES: for a test."""
    import release_channels as RCH   # tools/ops is on sys.path (base)
    names = [Path(w).name for w in wheels]
    rows = []
    over = RCH.size_problems("pypi", wheels, sizes=sizes)
    rows.append(("pypi", "each wheel against PyPI's file limit for its project", RED if over else GREEN,
                 "; ".join(over) or "%d wheels fit (packaging/pypi_limits.json)" % len(names)))
    labels, bad = RCH.runners(names)
    rows.append(("pypi", "a hosted runner for every platform tag (the import jobs)", RED if bad or not labels else GREEN,
                 "; ".join(bad) or "import jobs on %s" % ", ".join(labels)))
    taken, unknown = RCH.taken_problems("pypi", names, opener)
    rows.append(("pypi", "the version is free on PyPI", RED if taken or unknown else GREEN,
                 "; ".join(taken + ["not answered: " + u for u in unknown]) or "%s is on PyPI for none of %s" % (
                     version, ", ".join(sorted({RCH.project_of(n) for n in names})))))
    crates = ["%s-%s.crate" % (c, version) for c in CRATES]
    taken, unknown = RCH.taken_problems("crates.io", crates, opener)
    rows.append(("crates", "the version is free on crates.io", RED if taken or unknown else GREEN,
                 "; ".join(taken + ["not answered: " + u for u in unknown]) or "%s of %s is not there" % (
                     version, " and ".join(CRATES))))
    if crates_bytes is not None:
        most = RCH.limit("crates.io", "")[0]
        big = ["%s: its files are %s before packing, over crates.io's %s for one .crate: ask %s for a limit for %s" % (
            c, RCH.mb(n), RCH.mb(most), RCH.ASK["crates.io"], c) for c, n in sorted(crates_bytes.items()) if n > most]
        rows.append(("crates", "each crate against crates.io's size limit", RED if big else GREEN,
                     "; ".join(big) or ", ".join("%s at most %s" % (c, RCH.mb(n)) for c, n in sorted(crates_bytes.items()))))
    late = RCH.size_problems("testpypi", wheels, sizes=sizes)
    rows.append(("testpypi", "a rehearsal only: what it will leave out", GREEN,
                 "; ".join("left out: " + s.split(":")[0] for s in late) or "every wheel fits TestPyPI's limit"))
    return rows


def cran_description_problem(root):
    """"" when r/mojolearn/DESCRIPTION's Description field may be sent to CRAN as it opens, else what CRAN refuses
    (2026-12-19, CRAN's check: "The Description field should not start with the package name"). The text is read,
    never changed here: its wording is Andrew's."""
    path = Path(root) / "r" / "mojolearn" / "DESCRIPTION"
    try:
        text = path.read_text()
    except OSError as e:
        return "r/mojolearn/DESCRIPTION cannot be read (%s)" % e
    package = re.search(r"^Package:\s*(\S+)", text, re.M)
    field = re.search(r"^Description:\s*((?:.*\n?)(?:[ \t]+.*\n?)*)", text, re.M)
    if not package or not field:
        return "r/mojolearn/DESCRIPTION has no Package or no Description field"
    opening = re.sub(r"^[\s'\"`]+", "", " ".join(field.group(1).split()))
    name = package.group(1)
    if re.match(r"(?:the\s+)?%s\b" % re.escape(name), opening, re.I) or re.match(r"this package\b", opening, re.I):
        return ("the Description field opens with the package name or \"This package\" (%r): CRAN refuses that. The "
                "wording is Andrew's to choose" % opening[:60])
    return ""


def crate_bytes(root, commit="HEAD"):
    """{crate: the bytes of its tracked files at COMMIT}: an upper bound of the packed .crate (cargo packs the
    tracked files of the crate's directory and compresses them). rust/<crate>/ in the repository."""
    out = {}
    for crate in CRATES:
        listing = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-l", commit, "--", "rust/%s" % crate],
                                 capture_output=True, text=True).stdout
        out[crate] = sum(int(parts[3]) for parts in (ln.split(None, 4) for ln in listing.splitlines())
                         if len(parts) == 5 and parts[3].isdigit())
    return out


#: THE RECORDS (Andrew, 2026-12-19: "should that be part of our ci cd? if so update to fix that"). The files that tell
#: a language's package where the released archives are and what they hash to. They can only be written once the
#: archives exist, so the frozen commit cannot hold them; at 0.9.1 they were written by hand after the tag, and the tag
#: v0.9.1 did not carry them.
#: JULIA ONLY (Andrew, 2026-12-19). Julia's Pkg installs an artifact by the exact address and hash its Artifacts.toml
#: names, read from the package's own commit: that file must be in the tagged commit, so the records commit stays.
#: The R package has no such file: it pins no release and reads each release's manifest when the user installs the
#: library (r/mojolearn/R/library.R; tools/ops/native_archive.py manifest; publication.release_manifest).
RECORDS_FILES = ("julia/Mojolearn.jl/Artifacts.toml", "julia/Mojolearn.jl/README.md")
JULIA_INSTALL_MARK = 'Pkg.add(url = "https://github.com/%s", subdir = "julia/Mojolearn.jl")'
JULIA_INSTALL = '''```julia
using Pkg
%s
Pkg.test("Mojolearn")                        # loads the library, fits and predicts one model
```

Pkg installs the Mojolearn native library with the package, as an artifact: the libraries of the release, for macOS
on Apple silicon (CPU and Metal) and Linux x86-64 with glibc (CPU; the NVIDIA and AMD libraries too where their driver
is installed). Nothing is compiled, and no Python or library path is needed. When the package loads it uses the GPU
library whose device is present, else the CPU library. The variables below take the place of the artifact for a
library of your own.

'''


def julia_readme(text, repo):
    """The Julia package's README with the install from the repository at the top of its Install section
    (docs/release/JULIA.md step 3: true from the commit that holds Artifacts.toml). The same text when it is there
    already; ValueError when the README has no `## Install` heading to put it under."""
    mark = JULIA_INSTALL_MARK % repo
    if mark in text:
        return text
    head = "## Install\n\n"
    if head not in text:
        raise ValueError("julia/Mojolearn.jl/README.md has no `## Install` section")
    return text.replace(head, head + JULIA_INSTALL % mark, 1)


class Channels:
    # ---- THE RECORDS COMMIT: one ref that carries the archives' addresses and hashes for every consumer
    @property
    def records_branch(self):
        return "release/%s-records-%s" % (self.version, (self.commit or "")[:10])

    def records_commit(self):
        """THE RECORDS COMMIT, made once, right after the candidate is sealed: ONE commit on top of the checks commit
        that changes exactly RECORDS_FILES: the Julia package's Artifacts.toml (tools/ops/julia_artifacts.jl) and the
        install lines of its README, written from the sealed archives of both platforms with the candidate release's
        download address (the R package needs no such file: RECORDS_FILES). No shipped
        byte of the verified artifacts is in it or built from it. It is pushed to release/<version>-records, and the
        record step puts the tags v<version> and go/mojolearn/v<version> ON it (the evidence commit stays a child of
        the checks commit and is what main moves to, so the next release's source never holds this release's
        addresses), so one ref, the tag, carries the records for every consumer: the Julia Registrator's commit, and
        the R jobs' checkout when the R package is published. THE ONE REF IS THE TAG v<version> (it cannot move, and
        it is on this commit); the tail's R-universe and Julia jobs both name it and nothing else. The branch release/<version>-records-<commit10>
        only holds the commit until the tag exists (for 0.9.1, made by hand, the ref was the branch
        release/0.9.1-records). Made in its own worktree (the frozen tree stays at the checks commit, with its
        evidence table). Returns the commit; a commit already made for this candidate is returned as it is."""
        have = self.state.get("records") or {}
        if have.get("candidate") == self.candidate_tag and have.get("commit"):
            return have["commit"]
        logs = self.rel / "logs"
        base = "https://github.com/%s/releases/download/%s" % (REPO, self.candidate_tag)
        natives = [self.native(p) for p in ("linux", "macos")]
        if not all((n / "NATIVE-SHA256SUMS").is_file() for n in natives):
            raise Failed("the records are written from both platforms' native archives (%s)" % ", ".join(
                str(n) for n in natives))
        if not shutil.which("julia"):
            raise Failed("no julia on PATH: julia/Mojolearn.jl/Artifacts.toml is written by tools/ops/julia_artifacts.jl",
                         kind="dependency")
        tree = self.rel / "records-tree"
        if tree.exists():
            git("worktree", "remove", "--force", str(tree), check=False)
            shutil.rmtree(tree, ignore_errors=True)
        git("worktree", "prune", check=False)
        git("worktree", "add", "--detach", str(tree), self.checks)
        try:
            git("-C", str(tree), "sparse-checkout", "disable", check=False)
            native_args = [a for n in natives for a in ("--native", str(n))]
            run(["julia", "--startup-file=no", "-t", "auto", "tools/ops/julia_artifacts.jl", *native_args,
                 "--url-base", base, "--out", "julia/Mojolearn.jl/Artifacts.toml"], logs / "records-julia.log", cwd=tree)
            readme = tree / "julia" / "Mojolearn.jl" / "README.md"
            try:
                readme.write_text(julia_readme(readme.read_text(), REPO))
            except ValueError as e:
                raise Failed(str(e))
            git("-C", str(tree), "add", "--", *RECORDS_FILES)
            other = [ln for ln in git("-C", str(tree), "status", "--porcelain", "--untracked-files=all").splitlines()
                     if ln.strip() and ln.split(None, 1)[-1] not in RECORDS_FILES]
            if other:
                raise Failed("writing the records changed other files than %s: %s" % (
                    ", ".join(RECORDS_FILES), ", ".join(other[:6])))
            if subprocess.run(["git", "-C", str(tree), "diff", "--cached", "--quiet"]).returncode != 0:
                git("-C", str(tree), "-c", "user.name=Mojolearn release", "-c",
                    "user.email=release@mojolearn.org", "commit", "-q", "-m",
                    "Mojolearn %s: the record of the released archives (Julia)" % self.version)
            commit = git("-C", str(tree), "rev-parse", "HEAD")
            try:
                git("-C", str(tree), "push", "-q", "origin", "HEAD:refs/heads/%s" % self.records_branch)
            except subprocess.CalledProcessError as e:
                raise Failed("the records commit %s was not pushed to %s: %s" % (commit[:12], self.records_branch, (
                    (e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-200:]), kind="infrastructure")
        finally:
            git("worktree", "remove", "--force", str(tree), check=False)
        self.state["records"] = dict(candidate=self.candidate_tag, commit=commit, branch=self.records_branch,
                                     url_base=base, at=now(), files=list(RECORDS_FILES))
        self.save()
        return commit

    def release_ref_commit(self):
        """The commit the release's tags go on: the records commit when there is one, else the frozen commit."""
        return (self.state.get("records") or {}).get("commit") or self.commit

    # ---- THE CHANNELS THIS MACHINE PUSHES: the Homebrew tap and the R-universe registry (MACHINE_CHANNELS)
    def machine_try(self, cmd, log, what, cwd=None):
        """CMD until it exits 0, at most MACHINE_TRIES times with MACHINE_WAIT seconds between (the connection of the
        release machine comes and goes); FAILS (infrastructure) naming WHAT and the log after the last one."""
        for attempt in range(1, MACHINE_TRIES + 1):
            if run(cmd, log, check=False, cwd=cwd) == 0:
                return
            if attempt < MACHINE_TRIES:
                time.sleep(MACHINE_WAIT)
        raise Failed("%s did not succeed in %d tries (see %s). Nothing else is undone: rerun the release and only "
                     "this channel is tried again" % (what, MACHINE_TRIES, log), kind="infrastructure")

    def machine_clone(self, channel):
        """A fresh clone of CHANNEL's repository under the release's directory, with this machine's login; (the
        clone, the repository, its branch)."""
        repo = machine_repository(channel)
        dest = self.rel / "channels" / channel
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        log = self.rel / "logs" / ("channel-%s.log" % channel)
        self.machine_try([*GIT_AS_GH, "clone", "--quiet", "https://github.com/%s.git" % repo, str(dest)], log,
                         "the clone of %s" % repo)
        branch = git("-C", str(dest), "rev-parse", "--abbrev-ref", "HEAD")
        return dest, repo, branch

    def machine_commit(self, tree, paths, message):
        """PATHS committed in TREE when they changed (the release's own author when the machine sets none)."""
        git("-C", str(tree), "add", "--", *paths)
        if subprocess.run(["git", "-C", str(tree), "diff", "--cached", "--quiet"]).returncode == 0:
            return False
        named = subprocess.run(["git", "-C", str(tree), "config", "user.email"], capture_output=True, text=True)
        who = [] if named.stdout.strip() else ["-c", "user.name=Mojolearn release", "-c",
                                               "user.email=release@mojolearn.org"]
        git("-C", str(tree), *who, "commit", "-q", "-m", message)
        return True

    def machine_pushed(self, tree, repo, refs, log):
        """The proof of a push: each of REFS (full names) read back from the repository and equal to the clone's
        own commit of it; FAILS naming the first that is not."""
        self.machine_try([*GIT_AS_GH, "-C", str(tree), "ls-remote", "origin", *refs], log,
                         "reading %s back" % repo)
        listed = subprocess.run([*GIT_AS_GH, "-C", str(tree), "ls-remote", "origin", *refs], capture_output=True,
                                text=True)
        there = dict(reversed(ln.split(None, 1)) for ln in listed.stdout.splitlines() if ln.strip())
        for ref in refs:
            mine = git("-C", str(tree), "rev-parse", ref + "^{commit}")
            # a lightweight tag and a branch list the commit itself
            if there.get(ref) != mine:
                raise Failed("%s: %s is %s there, %s here: the push is not confirmed. Rerun the release and only this "
                             "channel is tried again" % (repo, ref, str(there.get(ref))[:12], mine[:12]),
                             kind="infrastructure")

    def publish_homebrew(self):
        """THE HOMEBREW TAP (docs/release/HOMEBREW.md "The release step"): the sealed candidate's formula (the file
        the seal and the freeze manifest hash, self.rel/homebrew/Formula/mojolearn.rb) committed as
        Formula/mojolearn.rb in the tap and tagged v<version> there, pushed with this machine's login and read
        back. Run again, it finds the formula and the tag there and pushes nothing. A tag v<version> that holds
        another formula FAILS: a tag is never moved."""
        formula = self.rel / "homebrew" / "Formula" / "mojolearn.rb"
        if not formula.is_file():
            raise Failed("the sealed candidate's formula is not here (%s): the candidate step writes it" % formula)
        tree, repo, branch = self.machine_clone("homebrew")
        log = self.rel / "logs" / "channel-homebrew.log"
        tag = "v" + self.version
        (tree / "Formula").mkdir(exist_ok=True)
        tagged = subprocess.run(["git", "-C", str(tree), "show", "%s:Formula/mojolearn.rb" % tag],
                                capture_output=True)
        has_tag = subprocess.run(["git", "-C", str(tree), "rev-parse", "-q", "--verify", "refs/tags/" + tag],
                                 capture_output=True).returncode == 0
        if has_tag:
            if tagged.returncode != 0 or tagged.stdout != formula.read_bytes():
                raise Failed("%s already has the tag %s with another formula than the sealed one: a tag is never "
                             "moved" % (repo, tag))
            return "the tap %s holds mojolearn %s (tag %s, there already)" % (repo, self.version, tag)
        shutil.copyfile(formula, tree / "Formula" / "mojolearn.rb")
        self.machine_commit(tree, ["Formula/mojolearn.rb"], "mojolearn %s" % self.version)
        git("-C", str(tree), "tag", tag)
        self.machine_try([*GIT_AS_GH, "-C", str(tree), "push", "--quiet", "--atomic", "origin",
                          "HEAD:refs/heads/%s" % branch, "refs/tags/%s" % tag], log, "the push to %s" % repo)
        self.machine_pushed(tree, repo, ["refs/heads/%s" % branch, "refs/tags/%s" % tag], log)
        return "the tap %s holds mojolearn %s (tag %s, read back)" % (repo, self.version, tag)

    def publish_r_branch(self):
        """THE R PACKAGE'S BRANCH (docs/release/R.md "R-universe"): R-universe's registry names ONE branch of this
        repository, R_BRANCH, once and for ever; R-universe rebuilds by itself whenever that branch moves. So a
        release publishes the R package there by moving the branch, inside this repository (the token of the tail's
        record job may push it, and so may the release machine): no other repository is written and no secret is
        needed. The branch is moved, FAST-FORWARD ONLY, to the checks commit (the verified source: r/mojolearn there
        is the tag's; each release's checks commit descends from the one before, which the tags' records commits do
        not), and only when r/mojolearn changed since the last R publication (tools/ops/r_package.py). The pushed
        ref is read back. Run again it finds the branch there. Returns one line; "" when the r channel was not asked
        for or is held back."""
        if "r" not in self.asked_channels() or "r" in (self.state.get("held") or {}):
            return ""
        have = (self.state.get("r_branch") or {})
        if have.get("candidate") == self.candidate_tag:
            return have["line"]
        changed, _since, why = RP.decide(self.version, self.checks, root=ROOT)
        ref = "refs/heads/" + R_BRANCH
        if changed:
            target = git("rev-parse", self.checks + "^{commit}")
            log = self.rel / "logs" / "channel-r.log"
            self.machine_try(["git", "-C", str(ROOT), "push", "--quiet", "origin", "%s:%s" % (target, ref)], log,
                             "the fast-forward of %s to %s (a push git refuses means the branch holds commits "
                             "this release does not descend from)" % (R_BRANCH, target[:12]))
            there = git("ls-remote", "origin", ref, check=False).split()
            if not there or there[0] != target:
                raise Failed("%s is %s on origin, not the %s just pushed: rerun the record step" % (
                    R_BRANCH, (there[0] if there else "absent")[:12], target[:12]), kind="infrastructure")
            line = "%s: the branch %s is at %s (read back); R-universe rebuilds from it by itself. %s" % (
                why, R_BRANCH, target[:12], r_universe_serves())
        else:
            line = "%s; the branch %s stays where it is. %s" % (why, R_BRANCH, r_universe_serves())
        self.state["r_branch"] = dict(candidate=self.candidate_tag, line=line, at=now())
        self.save()
        return line

    def machine_channels(self):
        """The Homebrew tap, after the record (the tag exists), when this run asked for the channel and the readiness
        gate did not hold it back; on the release machine only (a runner of the tail has no login for the tap and
        runs none of this). Done once per candidate: its line is kept, and a rerun tries only what is not done.
        Returns one line ("" when nothing was asked)."""
        if os.environ.get("GITHUB_ACTIONS") == "true":
            return ""
        held = self.state.get("held") or {}
        done = self.state.setdefault("machine_channels", {})
        lines = []
        for channel, step in (("homebrew", self.publish_homebrew),):
            if channel not in self.asked_channels() or channel in held:
                continue
            have = done.get(channel) or {}
            if have.get("candidate") != self.candidate_tag:
                have = dict(candidate=self.candidate_tag, line=step(), at=now())
                done[channel] = have
                self.save()
            lines.append(have["line"])
        return "; ".join(lines)

    # ---- THE CHANNEL REF: the current tooling, on a branch the publishing environments allow
    @property
    def channel_ref(self):
        return "release/%s-channels" % self.version

    def push_channel_ref(self):
        """The release checkout's HEAD (the current tooling) on origin's release/<version>-channels, the ref every
        channel workflow is dispatched on. Fast-forward only; nothing is pushed when origin's branch is already HEAD
        (a runner's stage: its checkout IS that branch). Returns the ref."""
        ref = self.channel_ref
        head = git("rev-parse", "HEAD")
        listed = git("ls-remote", "origin", "refs/heads/" + ref, check=False).split()
        if listed and listed[0] == head:
            return ref
        try:
            git("push", "-q", "origin", "%s:refs/heads/%s" % (head, ref))
        except subprocess.CalledProcessError as e:
            raise Failed("the channel ref %s was not moved to %s (fast-forward only: check out a commit that holds "
                         "origin's %s, or merge it): %s" % (ref, head[:12], ref, (
                             (e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-200:]),
                         kind="infrastructure")
        return ref

    # ---- THE SEAL
    def seal_file(self):
        return self.rel / "release-seal.json"

    def write_seal(self, tables, hashes):
        """release-seal.json for this candidate (tools/ops/release_seal.py make): the freeze manifest's files and
        libraries, the evidence TABLES (their sha256 from HASHES), the records' sha256 and what passed. Called by
        seal_candidate, after the admission and the release gate passed. Returns the file."""
        import release_seal as SEAL   # tools/ops is on sys.path (base)
        from .publication import tool_digest
        manifest = self.state.get("freeze_manifest") or {}
        records = {}
        for rel in ["admit.json", "ledger.json"] + ["reports/%s.json" % c for c in sorted(COLUMNS)]:
            if (self.rel / rel).is_file():
                records[rel] = sha256(self.rel / rel)
        admit = {}
        try:
            admit = json.loads((self.rel / "admit.json").read_text())
        except (OSError, ValueError):
            pass
        doc = SEAL.make(self.version, self.commit, self.checks, manifest.get("files") or {},
                        manifest.get("libraries") or {}, {Path(t).name: hashes[t] for t in tables}, records,
                        dict(release_gate="passed", admission=str(admit.get("verdict") or "unknown"),
                             columns=sorted(COLUMNS), at=now(), tool_sha256=tool_digest(),
                             carried=sorted((self.state.get("carried") or {}))))
        path = self.seal_file()
        digest = SEAL.write(path, doc)
        self.state["seal"] = dict(candidate=self.candidate_tag, sha256=digest, body_sha256=doc["sha256"], at=now(),
                                  evidence=doc["evidence"])
        self.save()
        return path

    def sealed(self):
        """True when this freeze's candidate was sealed by this tool and the seal file is still those bytes."""
        seal = self.state.get("seal") or {}
        return bool(seal.get("candidate") == self.candidate_tag and seal.get("sha256")
                    and self.seal_file().is_file() and sha256(self.seal_file()) == seal["sha256"])

    def seal_problems(self):
        """What is wrong between the seal and this machine's files, hashed again: the shipped files and libraries
        (manifest_problems), the records (the admission, the ledger, each column's document) and the seal's own
        digest. [] when the sealed thing is intact. No gate runs here: the gate passed once, before the seal."""
        import release_seal as SEAL
        try:
            doc = json.loads(self.seal_file().read_text())
        except (OSError, ValueError) as e:
            return ["the seal file cannot be read (%s)" % e]
        problems = []
        if doc.get("sha256") != SEAL.body_digest(doc):
            problems.append("the seal file was changed after it was written")
        for name, want in sorted((doc.get("records") or {}).items()):
            p = self.rel / name
            if not p.is_file() or sha256(p) != want:
                problems.append("the record %s is not the sealed bytes" % name)
        return problems + self.manifest_problems()

    # ---- ONE READINESS GATE FOR EVERY CHANNEL
    def held(self):
        """{channel: why} of the channels held back: named by --hold now, or by an earlier run of this freeze."""
        held = dict(self.state.get("held") or {})
        for c in (getattr(self.args, "hold", "") or "").split(","):
            c = c.strip()
            if c and c not in held:
                if c not in CHANNELS:
                    raise Failed("--hold %s: no such channel (the channels: %s)" % (c, ", ".join(CHANNELS)))
                held[c] = "held back by --hold on %s" % now()
        return held

    def asked_channels(self):
        """The channels this run's flags publish beyond PyPI and the record (crates: --crates; --channels)."""
        asked = {c.strip() for c in (getattr(self.args, "channels", "") or "").split(",") if c.strip()}
        if getattr(self.args, "crates", False):
            asked.add("crates")
        return asked

    def readiness(self, opener=None):
        """THE READINESS TABLE for the sealed artifacts: [(channel, what was tested, green / RED / held, evidence)].
        Every channel's rows, whether this run publishes it or not: the ten install rows and the forms rows of the
        sealed content (verdict_table.install_gate and forms_gate, of these wheels and archives), the toolbox on both
        platforms, the files' sizes, the version's availability, the import jobs' runners (artifact_rows), the Go
        module's tag and the Julia registration's preconditions (the rehearsal's units, over this checkout), and the
        credential of each channel this run publishes. Reads the evidence table and asks the two indexes; runs no
        check again."""
        held = self.held()
        rows = []
        records = self.state.get("records") or {}
        rows.append(("julia", "the records commit: the Julia package's Artifacts.toml, written from the sealed archives",
                     GREEN if records.get("candidate") == self.candidate_tag and records.get("commit") else RED,
                     "%s on %s" % (str(records.get("commit"))[:12], records.get("branch")) if records.get("commit")
                     else "not made yet (channels.records_commit: it needs julia on this machine)"))
        install = VT.install_gate(self.repo, self.checks, self.linux_artifacts(), brew=self.macos_artifacts(),
                                  native=self.native_artifacts(), linked=tuple(VT.LINKED_VENDORS))
        forms = VT.forms_gate(self.repo, self.checks)

        def of(problems, kind, name):
            return [p for p in problems if p.startswith("%s %s:" % (kind, name)) or p.startswith("%s:" % kind)]
        table = "%s/%s" % (LATEST_DIR, VT.INSTALL_TABLE)
        for channel in CHANNELS:
            row, what = INSTALL_OF[channel]
            bad = of(install, "install", row) + (of(forms, "forms", row) if row != "brew" else [])
            rows.append((channel, "install and forms: " + what, RED if bad else GREEN, "; ".join(bad) or table))
        for lang in ARCHIVE_LANGUAGES:
            bad = of(install, "install", lang) + of(forms, "forms", lang)
            rows.append(("archives", "install and forms of %s over the sealed archive" % lang, RED if bad else GREEN,
                         "; ".join(bad) or table))
        bad = of(install, "install", VT.MLTBX)
        rows.append(("matlab", "the toolbox built, installed and run in MATLAB on Linux and macOS (matlab-toolbox.yml)",
                     RED if bad else GREEN, "; ".join(bad) or (self.state["steps"].get("toolbox") or {}).get("line", table)))
        linked = [p for p in install if p not in sum((of(install, "install", r) for r, _w in INSTALL_OF.values()), [])
                  and not any(p.startswith("install %s:" % x) for x in ARCHIVE_LANGUAGES + (VT.MLTBX,))]
        rows.append(("archives", "the linked languages on each GPU (go, rust, cpp, mojo take the GPU library)",
                     RED if linked else GREEN, "; ".join(linked[:4]) or table))
        rows += artifact_rows(self.wheels(), self.version, crate_bytes(ROOT, self.commit), opener)
        bad = cran_description_problem(self.repo)
        rows.append(("r", "CRAN's rule for the Description field's opening (r/mojolearn/DESCRIPTION)",
                     RED if bad else GREEN, bad or "it does not open with the package name"))
        # THE R PACKAGE PINS NO LIBRARY RELEASE (2026-12-19): it is published only when r/mojolearn changed
        # (tools/ops/r_package.py: the one rule, also the tail's R jobs'). Either answer is green: the row says which
        changed, _since, why = RP.decide(self.version, self.commit, root=ROOT)
        rows.append(("r", "is a new R package needed? (R-universe and the CRAN tarball only when r/mojolearn changed)",
                     GREEN, (why + ": the tail builds and checks the tarball, the record moves the branch %s that "
                             "R-universe builds; the CRAN form is Andrew's" % R_BRANCH) if changed else why))
        bad = universe_problem(self.repo)
        rows.append(("r", "R-universe's registry file names the R package's branch (packaging/r-universe/"
                     "packages.json)", RED if bad else GREEN, bad or "r/mojolearn of the branch %s" % R_BRANCH))
        # THE MANIFEST the R package reads in place of a checksum of its own: the sealed NATIVE-SHA256SUMS it is
        # written from at the record step (publication.release_manifest), and this tree's schema
        try:
            _v, c_api, schema = NA.library_identity(self.repo)
            sealed = self.state.get("native_sha256")
            rows.append(("r", "the release manifest's inputs (%s on the release v%s)" % (NA.MANIFEST_NAME, self.version),
                         GREEN if sealed else RED,
                         "C API %d, schema %d, the sealed NATIVE-SHA256SUMS %s" % (c_api, schema, sealed[:12])
                         if sealed else "the candidate holds no sealed NATIVE-SHA256SUMS yet"))
        except (OSError, KeyError, ValueError) as e:
            rows.append(("r", "the release manifest's inputs", RED, "%s: %s" % (type(e).__name__, str(e)[:200])))
        # THE RELEASE ON THE VERSION TAG (publication.version_release): MATLAB's File Exchange lists only GitHub
        # releases whose tag is a version, so the toolbox must be a file of the release v<version>
        try:
            toolbox, why = [p.name for p in self.toolbox_assets() if p.suffix == ".mltbx"], ""
        except (Failed, OSError, KeyError, ValueError, subprocess.CalledProcessError) as e:
            toolbox, why = [], str(e)[:200]
        rows.append(("matlab", "the toolbox file for the GitHub release on the tag v%s (File Exchange reads version "
                     "tags only)" % self.version, GREEN if toolbox else RED,
                     ", ".join(toolbox) or why or "the toolbox step left no .mltbx to attach"))
        workflow = (ROOT / ".github" / "workflows" / "release-provenance.yml").read_text()
        ordered = "needs: [candidate, imports]" in workflow
        rows.append(("pypi", "the import jobs run before the first upload", GREEN if ordered else RED,
                     "release-provenance.yml: publish_core needs the import jobs" if ordered else
                     "release-provenance.yml no longer makes the first upload wait for the import jobs"))
        try:
            tag = go_module_tag(self.version)
            there = git("ls-remote", "origin", "refs/tags/" + tag, "refs/tags/v" + self.version, check=False).split()
            moved = [there[i + 1] for i in range(0, len(there) - 1, 2) if there[i] != git("rev-parse", self.commit)]
            rows.append(("go", "the tags %s and v%s are free, or already on the frozen commit" % (tag, self.version),
                         RED if moved else GREEN, ("on another commit: " + ", ".join(moved)) if moved else "git ls-remote"))
        except Failed as e:
            rows.append(("go", "the Go module's tag for this version", RED, str(e)))
        # THE REHEARSAL'S OWN UNITS for what no install row holds, run here over this checkout (light, local, nothing
        # published; tools/release_rehearsal.py): the Go module as `go get` takes it, General's registration
        # preconditions for the Julia package
        for channel, unit_name, what in (("go", "go-module", "the Go module as the module proxy serves it"),
                                         ("julia", "julia-registration", "the Julia registration's preconditions")):
            try:
                import release_rehearsal as RR   # tools/ is on sys.path (base)
                ctx = RR.Context(self.version, self.rel / "readiness", self.commit, self.channel_ref,
                                 RR.find_inputs(self.version))
                got = RR.run_one(unit_name, ctx)
                rows.append((channel, "%s (the rehearsal's %s)" % (what, unit_name),
                             RED if got["status"] == RR.RED else GREEN,
                             "%s: %s (%s)" % (got["status"], got["line"][:200], got["log"])))
            except Exception as e:   # noqa: BLE001  (a unit that cannot run is its row's red, never the gate's end)
                rows.append((channel, "%s (the rehearsal's %s)" % (what, unit_name), RED,
                             "%s: %s" % (type(e).__name__, str(e)[:200])))
        asked = self.asked_channels()
        tail = getattr(self.args, "tail", False)
        secrets = None
        if tail and asked & set(SECRET_OF):
            listed = subprocess.run(["gh", "secret", "list", "--repo", REPO, "--json", "name"], capture_output=True,
                                    text=True)
            secrets = {s.get("name") for s in json.loads(listed.stdout or "[]")} if listed.returncode == 0 else None
        for channel in sorted(asked & set(SECRET_OF)):
            name = SECRET_OF[channel]
            if tail:
                ok = secrets is not None and name in secrets
                rows.append((channel, "the credential", GREEN if ok else RED,
                             "the repository secret %s is set" % name if ok else
                             "the repository secret %s is not set (or the secrets could not be listed)" % name))
            elif channel == "crates":
                where = cargo_credential_source()
                rows.append((channel, "the credential", GREEN if where else RED, where or
                             "cargo finds no crates.io credential (CARGO_REGISTRY_TOKEN, a credential provider)"))
        # THE CHANNELS THIS MACHINE PUSHES (MACHINE_CHANNELS): its own GitHub login must have the right to push to
        # the repository. GitHub answers that for the login gh holds; no token is read here and no secret is needed
        for channel in sorted(asked & set(MACHINE_CHANNELS)):
            repo = machine_repository(channel)
            may = subprocess.run(["gh", "api", "repos/%s" % repo, "--jq", ".permissions.push"], capture_output=True,
                                 text=True)
            ok = may.returncode == 0 and may.stdout.strip() == "true"
            rows.append((channel, "this machine's GitHub login may push to %s" % repo, GREEN if ok else RED,
                         "GitHub says it may; the release tool pushes it after the record" if ok else
                         "GitHub does not say this login may push to %s (%s)" % (
                             repo, (may.stderr or may.stdout).strip()[-160:] or "no answer")))
        return [(c, what, HELD if c in held and state == RED else state,
                 ("%s; %s" % (held[c], ev)) if c in held and state == RED else ev) for c, what, state, ev in rows]

    def readiness_gate(self):
        """THE GATE before the first upload to any channel: the table printed and kept (READINESS.md in the release's
        directory, state["readiness"]); FAILS, naming each red row, unless every row is green or its channel is held
        (--hold). A channel held back is published by no step of this run. Returns the gate's line."""
        rows = self.readiness()
        held = self.held()
        width = max(len(r[0]) for r in rows)
        lines = ["%-*s  %-5s  %s  (%s)" % (width, c, state, what, ev[:200]) for c, what, state, ev in rows]
        text = "# Readiness of Mojolearn %s (%s) for every channel, at %s\n\n| channel | what was tested | result | " \
               "evidence |\n|---|---|---|---|\n%s\n" % (
                   self.version, self.candidate_tag, now(),
                   "\n".join("| %s | %s | %s | %s |" % (c, what, state, ev.replace("|", "/")) for c, what, state, ev in rows))
        (self.rel / READINESS_FILE).write_text(text)
        print("THE READINESS OF EVERY CHANNEL (%s):" % (self.rel / READINESS_FILE))
        for line in lines:
            print("  " + line)
        red = [(c, what, ev) for c, what, state, ev in rows if state == RED]
        self.state["held"] = held
        self.state["readiness"] = dict(at=now(), candidate=self.candidate_tag, red=len(red),
                                       rows=[list(r) for r in rows])
        self.save()
        if red:
            raise Failed("nothing is published to any channel: %d readiness row(s) are red: %s. Fix them (the sealed "
                         "artifacts and their verification stand), or hold a channel back by name with --hold" % (
                             len(red), "; ".join("%s: %s: %s" % (c, what, ev[:160]) for c, what, ev in red[:6])),
                         kind="dependency")
        return "every channel is ready (%d rows green%s)" % (
            sum(1 for r in rows if r[2] == GREEN),
            "; held back: %s" % ", ".join(sorted(held)) if held else "")
