# SPDX-License-Identifier: Apache-2.0
"""stage-linux, candidate, toolbox: the release's files on GitHub (tools/release_tool/; the command is
tools/release_capi.py).

  stage-linux   THE GATES' OWN INPUTS on the immutable prerelease gate-linux-<version>-<commit12>, as soon as build-linux
                is green: the Linux wheels and SHA256SUMS, the keys bundle, the Linux native archives and their sums,
                the fast checks' programs. Their sha256 are kept (state linux_assets); the gates pin them
  candidate     every wheel, the keys, both platforms' native archives, the formula and the fast programs on the
                immutable prerelease gate-inputs-<version>-<commit12> (the MATLAB toolbox's input). Every Linux file
                stage-linux staged must be there with the same sha256
  toolbox       .github/workflows/matlab-toolbox.yml dispatched once on the gate-inputs tag, found by its token, read on a
                rerun; a macOS job no hosted runner took is rerun; green, its result becomes the install row mltbx

NO LARGE FILE TRAVELS THROUGH THIS MACHINE WHEN A COPY WITH ITS sha256 EXISTS ELSEWHERE (lane w506, 2026-12-18/19). The
0.9.1 candidate (1.4 GB) was uploaded from the laptop at 150 KB/s and failed five times on weak networks: a parallel
`gh release upload` left half-made assets, and a retry died on "already exists" or the tool refused the draft.
`upload_assets` now sends, per file:
  - a Linux file the CPU box built: .github/workflows/release-assets.yml downloads the build job's results bundle from R2
    by two-hour links (tools/box_persist.py bundle_urls) and uploads it from a GitHub runner;
  - a file another release of this freeze already holds (gate-linux for gate-inputs, gate-inputs for the release
    candidate): the same workflow copies it from that release;
  - only what exists only here (the macOS wheel and archive, small files): `gh release upload`, ONE FILE AT A TIME, each
    tried again on a network failure, a half-made asset of a failed try deleted first, progress kept in the state
    (`--status`: "uploading <tag>: N of M MB, K MB/s, about T minutes").
Whoever uploads, nothing is trusted for it: the workflow checks each file against the sha256 this tool pinned, the seal
compares every asset's digest with this tool's own sums before the draft is published, and the GPU gates and admit check
the sha256 of what they download. The gates need stage-linux only, which holds no file of this Mac.
"""

from .base import *  # noqa: F401,F403

#: a file at least this large is sent from where a copy already is, when there is one (upload_assets)
LARGE_ASSET = 1 << 20
#: the workflow that uploads from R2 or copies from another release, and how often one file is tried from this machine
ASSETS_WORKFLOW = "release-assets.yml"
UPLOAD_TRIES = 4


class Staging:
    @property
    def record_all(self):
        """--record-all (lane changed-only): every column runs every unit; the default takes a unit unchanged against a
        prior record of its column (tools/release_changed.py)."""
        return bool(getattr(self.args, "record_all", False))

    # ---- candidate and gates
    @property
    def candidate_tag(self):
        return "release-candidate-%s-%s" % (self.version, self.commit[:12])

    def sums(self):
        lines = {}
        for platform in ("linux", "macos"):
            for p in sorted(self.dist(platform).glob("*.whl")):
                lines[p.name] = sha256(p)
        path = self.rel / "SHA256SUMS"
        path.write_text("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))
        return path

    def keys_bundle(self):
        """THE KEYS BUNDLE (release_core_columns.KEYS_BUNDLE; lane changed-only): {library file: its SHIPPED keys} of
        every Linux library the build-linux job packed (tools/ops/capi_wheel.py pack wrote them into dist/unit-keys/
        AFTER relocating the libraries: audit changed-only D3; the built keys in libs/ name bytes no wheel carries and
        are never bundled), as one file stage-linux stages beside the Linux wheels (and the candidate carries again,
        the same bytes: lane w501). The gates unpack the Linux wheels
        only, so no Apple keys belong here (the Apple column binds the keys beside --macos-libs itself). It ships
        nothing (no wheel, no SHA256SUMS line); its own sha256 is kept in the state, given to the gates
        (CORE_KEYS_SHA256: a fetched bundle of other bytes is not used) and committed with the evidence set. A gate
        writes each entry beside its unpacked library, where tools/release_changed.py binds it to those bytes or
        takes no reuse."""
        bundle = {}
        d = self.rel / "linux-build"
        for p in sorted(d.rglob("unit-keys/lib*.unit-keys.json")) if d.is_dir() else []:
            try:
                doc = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if (isinstance(doc, dict) and doc.get("shipped_by") and str(doc.get("library", "")).startswith("lib")
                    and doc["library"] not in bundle):
                bundle[doc["library"]] = doc
        path = self.rel / CC.KEYS_BUNDLE
        path.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n")
        self.state["keys_bundle_sha256"] = sha256(path)
        return path

    def native_assets(self):
        """THE NATIVE ARCHIVES AND THE HOMEBREW FORMULA on the candidate (docs/release/HOMEBREW.md): every archive of both
        platforms (build-linux fetched the Linux ones, build-macos made the macOS one), one NATIVE-SHA256SUMS over them
        (each archive checked against its platform's line first), and the formula written for the candidate's download
        URL (tools/ops/native_archive.py formula) at homebrew/Formula/mojolearn.rb: the file the tap repository holds. They
        ship nothing to PyPI (no SHA256SUMS line: release-provenance.yml counts and uploads wheels only)."""
        lines = {}
        for platform in ("linux", "macos"):
            sums = self.native(platform) / "NATIVE-SHA256SUMS"
            if not sums.is_file():
                raise Owed("the %s native archives are not made yet (build-%s)" % (platform, platform))
            for line in sums.read_text().splitlines():
                if line.strip():
                    h, n = line.split(None, 1)
                    p = self.native(platform) / n.strip()
                    if not p.is_file() or sha256(p) != h:
                        raise Failed("%s does not match %s" % (p, sums))
                    lines[p.name] = (h, p)
        path = self.rel / "NATIVE-SHA256SUMS"
        path.write_text("".join("%s  %s\n" % (lines[n][0], n) for n in sorted(lines)))
        formula = self.rel / "homebrew" / "Formula" / "mojolearn.rb"
        run([PY, "tools/ops/native_archive.py", "formula", "--native", self.native("linux"), "--native", self.native("macos"),
             "--url-base", "https://github.com/%s/releases/download/%s" % (REPO, self.candidate_tag), "--out", formula],
            self.rel / "logs" / "formula.log", cwd=self.repo)
        self.state["native_sha256"] = sha256(path)
        return [lines[n][1] for n in sorted(lines)] + [path, formula]

    @property
    def gate_tag(self):
        # The rented machines download public assets without GitHub credentials.
        return "gate-inputs-%s-%s" % (self.version, self.commit[:12])

    @property
    def linux_tag(self):
        """THE GATES' OWN INPUTS (stage-linux): the immutable prerelease of the Linux files the GPU gates install."""
        return "gate-linux-%s-%s" % (self.version, self.commit[:12])

    def github(self, endpoint, *args):
        log = self.rel / "logs" / "release-api.log"
        run(["gh", "api", "repos/%s/%s" % (REPO, endpoint), *args], log)
        return json.loads(log.read_text())

    def tag_commit(self, tag):
        """The commit a release tag of this freeze points at. The gates' inputs (gate-linux, gate-inputs) are staged at
        the frozen commit, the source of their bytes. The release candidate, sealed at publication with the evidence
        tables, points at THE CHECKS COMMIT (state.checks; the frozen commit unless a --retool moved it):
        release-provenance.yml checks that tag out and gates the tables again for its checkout's commit, with that
        commit's gate."""
        return self.checks if tag == self.candidate_tag else self.commit

    def check_tag(self, tag, required):
        refs = self.github("git/matching-refs/tags/" + tag)
        targets = [r["object"]["sha"] for r in refs if r["ref"] == "refs/tags/" + tag]
        if (required or targets) and targets != [self.tag_commit(tag)]:
            raise Failed("%s must point at %s, %s" % (
                tag, self.tag_commit(tag),
                "the checks commit" if tag == self.candidate_tag else "the frozen commit"))

    def seal_release(self, tag, assets, hashes, title):
        """Resume only an exact published release or a matching, possibly partial draft. A DRAFT's asset that is not
        whole (a `gh release upload` the network cut: state not "uploaded", or other bytes than this tool's sums) is a
        leftover, deleted and sent again (lane w506: at 0.9.1 such a leftover made every retry fail on "already exists"
        or made this function refuse the draft); an asset of a name this release does not hold still refuses."""
        if self.github("immutable-releases").get("enabled") is not True:
            raise Failed("enable immutable releases in the repository before staging this release")
        expected = {p.name: "sha256:" + hashes[p] for p in assets}
        if len(expected) != len(assets) or not expected:
            raise Failed("empty or duplicate release asset names")

        self.check_tag(tag, required=False)
        # A tag lookup alone cannot distinguish a draft from a missing release.
        pages = self.github("releases?per_page=100", "--paginate", "--slurp")
        matches = [r for page in pages for r in page if r["tag_name"] == tag]
        if len(matches) > 1:
            raise Failed("multiple releases for " + tag)
        release = matches[0] if matches else self.github(
            "releases", "-X", "POST", "-f", "tag_name=" + tag, "-f", "target_commitish=" + self.tag_commit(tag),
            "-F", "draft=true", "-F", "prerelease=true", "-f", "name=" + title)
        endpoint = "releases/%d" % release["id"]

        def missing(doc, clean=False):
            if doc["tag_name"] != tag or doc["target_commitish"] != self.tag_commit(tag):
                raise Failed("wrong tag or commit for " + tag)
            have = set()
            for asset in doc["assets"]:
                name = asset["name"]
                whole = asset["state"] == "uploaded" and asset.get("digest") == expected.get(name)
                if clean and doc["draft"] and name in expected and name not in have and not whole:
                    # a leftover of an upload that did not finish: removed, so the file is sent again (the answer has
                    # no body, so not through github(), which reads JSON)
                    run(["gh", "api", "-X", "DELETE", "repos/%s/releases/assets/%d" % (REPO, asset["id"])],
                        self.rel / "logs" / "release-asset-delete.log")
                    continue
                if name in have or name not in expected or not whole:
                    raise Failed("unexpected or changed asset on %s: %s" % (tag, name))
                have.add(name)
            return [p for p in assets if p.name not in have]

        pending = missing(release, clean=True)
        if release["draft"]:
            if pending:
                self.upload_assets(tag, pending, hashes, lambda: missing(self.github(endpoint), clean=True))
            draft = self.github(endpoint)
            if missing(draft) or not draft["draft"]:
                raise Failed("draft incomplete or changed during upload: " + tag)
            self.check_tag(tag, required=False)
            release = self.github(endpoint, "-X", "PATCH", "-F", "draft=false", "-F", "prerelease=true")
        if missing(release) or release["draft"] or release.get("immutable") is not True:
            raise Failed("expected a complete immutable release for " + tag)
        self.check_tag(tag, required=True)
        (self.state.get("uploads") or {}).pop(tag, None)

    # ---- the uploads (the module note: no large file through this machine when a copy exists elsewhere)
    def assets_elsewhere(self, tag, pending, hashes):
        """(files of PENDING a GitHub runner can put on TAG, the release to copy from or "", whether the build job's R2
        bundle holds them): a large file another release of this freeze already holds with this sha256 (gate-linux for
        gate-inputs; gate-inputs for the release candidate), or a large Linux file the CPU box built (dist/linux,
        native/linux, fast-checks: fetched from the build job's bundle and checked against its sums)."""
        big = [p for p in pending if p.stat().st_size >= LARGE_ASSET]
        source = {self.gate_tag: (self.linux_tag, "linux_assets"),
                  self.candidate_tag: (self.gate_tag, "gate_assets")}.get(tag)
        if source:
            held = self.state.get(source[1]) or {}
            copies = [p for p in big if held.get(str(p.relative_to(self.rel))) == hashes[p]]
            if copies:
                return copies, source[0], False
        built = tuple(str(d.relative_to(self.rel)) + "/" for d in (
            self.dist("linux"), self.native("linux"), self.rel / FAST_DIR))
        from_box = [p for p in big if str(p.relative_to(self.rel)).startswith(built)]
        if from_box and (self.state["steps"].get("build-linux") or {}).get("tag"):
            return from_box, "", True
        return [], "", False

    def remote_upload(self, tag, files, hashes, from_tag, bundle):
        """FILES put on TAG by .github/workflows/release-assets.yml (a GitHub runner): dispatched once with each file's
        pinned sha256, found by its run-name token, read on a rerun. OWED while it runs; FAILED (infrastructure: the
        inputs are unchanged, `--retry <step>` dispatches it again) when the run ended and files are still missing."""
        logs = self.rel / "logs"
        rec = (self.state.setdefault("uploads", {}).get(tag) or {})
        names = sorted(p.name for p in files)
        if rec.get("token") and rec.get("names") == names:
            run(["gh", "run", "list", "--repo", REPO, "--workflow", ASSETS_WORKFLOW, "--event", "workflow_dispatch",
                 "--limit", "50", "--json", "databaseId,displayTitle,status,conclusion"],
                logs / "assets-list.log", check=False)
            try:
                runs = json.loads((logs / "assets-list.log").read_text() or "[]")
            except ValueError:
                runs = []
            mine = [r for r in runs if rec["token"] in (r.get("displayTitle") or "").split()]
            if not mine or mine[0].get("status") != "completed":
                raise Owed("GitHub is putting %d files on %s from where they already are (%s run %s): rerun the "
                           "release to read it" % (len(files), tag, ASSETS_WORKFLOW,
                                                   mine[0].get("databaseId") if mine else "not listed yet"))
            self.state["uploads"].pop(tag, None)
            self.save()
            raise Failed("%s run %s ended %s and %d files are not on %s (%s): the inputs are unchanged, run the step "
                         "again" % (ASSETS_WORKFLOW, mine[0].get("databaseId"), mine[0].get("conclusion"), len(files),
                                    tag, ", ".join(names[:4])), kind="infrastructure")
        import secrets
        token = secrets.token_hex(6)
        wanted = "\n".join("%s  %s" % (hashes[p], p.name) for p in sorted(files, key=lambda p: p.name))
        cmd = ["gh", "workflow", "run", ASSETS_WORKFLOW, "--repo", REPO, "--ref", self.freeze_branch,
               "-f", "tag=" + tag, "-f", "wanted=" + wanted, "-f", "token=" + token]
        if from_tag:
            cmd += ["-f", "from_tag=" + from_tag]
        if bundle:
            import box_persist   # tools/ is on sys.path (base)
            try:
                urls = box_persist.bundle_urls(self.state["steps"]["build-linux"]["tag"])
            except (ValueError, OSError, SystemExit, KeyError) as e:
                raise Failed("the build job's results bundle cannot be linked for %s (%s)" % (ASSETS_WORKFLOW, e),
                             kind="infrastructure")
            cmd += ["-f", "bundle=" + "\n".join("%s  %s" % (sha, url) for url, sha in urls)]
        # (the command line holds the links: its log is not kept)
        log = logs / "assets-dispatch.log"
        try:
            run(cmd, log)
        finally:
            log.unlink(missing_ok=True)
        self.state["uploads"][tag] = dict(token=token, names=names, at=now(),
                                          megabytes=round(sum(p.stat().st_size for p in files) / 1e6))
        self.save()
        raise Owed("%s dispatched (token %s): GitHub puts %d files (%d MB) on %s from %s; rerun the release to read it"
                   % (ASSETS_WORKFLOW, token, len(files), self.state["uploads"][tag]["megabytes"], tag,
                      "the build job's results in R2" if bundle else from_tag))

    def upload_assets(self, tag, pending, hashes, still_missing):
        """PENDING put on the draft TAG (the module note): what a runner can put goes by the workflow (OWED while it
        runs); the rest goes from here ONE FILE AT A TIME, smallest first, each tried UPLOAD_TRIES times (a half-made
        asset of a failed try is deleted by STILL_MISSING, which reads the draft again and returns what is not whole
        yet). Progress is kept in state["upload"] for `--status`. FAILS (infrastructure) naming the file a network
        would not take; a rerun sends only what is still missing."""
        remote, from_tag, bundle = self.assets_elsewhere(tag, pending, hashes)
        local = sorted((p for p in pending if p not in remote), key=lambda p: p.stat().st_size)
        total = sum(p.stat().st_size for p in local)
        began, sent = time.time(), 0
        for i, p in enumerate(local):
            self.state["upload"] = dict(tag=tag, file=p.name, files=len(local), files_done=i, bytes=total,
                                        bytes_done=sent, began=now(), seconds=round(time.time() - began))
            self.save()
            for attempt in range(1, UPLOAD_TRIES + 1):
                rc = run(["gh", "release", "upload", tag, "--repo", REPO, p],
                         self.rel / "logs" / ("upload-%s.log" % tag), check=False)
                if p.name not in {q.name for q in still_missing()}:
                    break
                if attempt == UPLOAD_TRIES:
                    raise Failed("%s was not uploaded to %s after %d tries (rc %d, %s): the network; run the step "
                                 "again, it sends only what is missing (%d of %d files, %d of %d MB are there)" % (
                                     p.name, tag, UPLOAD_TRIES, rc, self.rel / "logs" / ("upload-%s.log" % tag), i,
                                     len(local), sent // 1000000, total // 1000000), kind="infrastructure")
                time.sleep(5 * attempt)
            sent += p.stat().st_size
        self.state.pop("upload", None)
        self.save()
        if remote:
            self.remote_upload(tag, remote, hashes, from_tag, bundle)

    def toolbox_assets(self):
        """Use the artifact of the exact MATLAB run that supplied the passed install row."""
        _, rows = VT.read_table(self.repo / LATEST_DIR, VT.INSTALL_TABLE)
        match = re.fullmatch(r"gh-([0-9]+)", rows.get(("install", VT.MLTBX), {}).get("job", ""))
        if not match:
            raise Failed("the MATLAB install row needs its gh-<run id>")
        job = match.group(1)
        info = self.github("actions/runs/" + job)
        if (info["head_sha"] != self.commit or info["head_branch"] != self.gate_tag
                or info["path"] != ".github/workflows/matlab-toolbox.yml" or info["conclusion"] != "success"):
            raise Failed("wrong MATLAB workflow, tag, commit or conclusion for run " + job)
        dest = self.rel / ("mltbx-" + job)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=self.rel) as folder:
                run(["gh", "run", "download", job, "--repo", REPO, "-n", "mltbx", "-D", folder],
                    self.rel / "logs" / "mltbx-download.log")
                Path(folder).rename(dest)
        package = dest / ("mojolearn-%s.mltbx" % self.version)
        sums = dest / "MLTBX-SHA256SUMS"
        if sums.read_text().split() != [sha256(package), package.name]:
            raise Failed("MATLAB toolbox checksum mismatch")
        return [package, sums]

    def seal_candidate(self, tables):
        manifest = self.state.get("gate_assets")
        if not manifest:
            raise Owed("stage immutable gate inputs before publication")
        inputs = [self.rel / n for n in manifest]
        assets = [*inputs, *tables, *self.toolbox_assets()]
        hashes = asset_hashes(assets)
        if any(hashes[self.rel / n] != digest for n, digest in manifest.items()):
            raise Failed("a staged input changed after the gates")
        sbom = self.rel / ("mojolearn-%s.cdx.json" % self.version)
        try:
            release_sbom.write(sbom, self.version, self.commit, hashes)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            raise Failed("cannot assemble the release SBOM: %s" % exc) from exc
        assets.append(sbom)
        hashes[sbom] = sha256(sbom)
        # THE SEAL (channels.py write_seal; tools/ops/release_seal.py): one file that names every shipped file and
        # every evidence table of this release by sha256 and says what passed; every channel publishes from it
        seal = self.write_seal(tables, hashes)
        assets.append(seal)
        hashes[seal] = sha256(seal)
        self.seal_release(self.candidate_tag, assets, hashes, "Mojolearn %s" % self.version)

    def linux_inputs(self):
        """THE GATES' OWN INPUTS (stage-linux): the Linux wheels and their SHA256SUMS (dist/linux/), the keys bundle,
        the Linux native archives and their NATIVE-SHA256SUMS (native/linux/: the gate's linked languages read its
        manylinux lines) and the fast checks' programs: everything a GPU gate downloads, nothing of the Mac."""
        wheels = sorted(self.dist("linux").glob("*.whl"))
        sums = self.dist("linux") / "SHA256SUMS"
        if not wheels or not sums.is_file():
            raise Owed("the Linux wheels are not fetched yet (build-linux)")
        native_sums = self.native("linux") / "NATIVE-SHA256SUMS"
        if not native_sums.is_file():
            raise Owed("the Linux native archives are not fetched yet (build-linux)")
        archives = [self.native("linux") / ln.split(None, 1)[1].strip()
                    for ln in native_sums.read_text().splitlines() if ln.strip()]
        return [*wheels, sums, self.keys_bundle(), *archives, native_sums, *self.fast_assets()]

    def step_stage_linux(self):
        """THE GATES' OWN INPUTS on the immutable prerelease gate-linux-<version>-<commit12>, staged as soon as
        build-linux is green: the gates are submitted from them while the Mac builds (lane w501). Their sha256 are kept
        (linux_assets, linux_sums_sha256): the candidate must hold the same bytes, and admit refuses a gated wheel that
        is not the candidate's."""
        if not self.done("build-linux"):
            raise Owed("build-linux has not passed")
        assets = self.linux_inputs()
        hashes = asset_hashes(assets)
        self.seal_release(self.linux_tag, assets, hashes, "Gate inputs (Linux) for Mojolearn %s" % self.version)
        self.state["linux_assets"] = {str(p.relative_to(self.rel)): hashes[p] for p in assets}
        self.state["linux_sums_sha256"] = hashes[self.dist("linux") / "SHA256SUMS"]
        self.save()
        return "%s holds %d Linux wheels (SHA256SUMS %s), the keys bundle, the Linux native archives and the fast " \
               "checks' programs" % (self.linux_tag, len([p for p in assets if p.suffix == ".whl"]),
                                     self.state["linux_sums_sha256"][:12])

    def staged_sha(self, path):
        """The sha256 stage-linux staged PATH (a file under this freeze's directory) with, "" when it staged none."""
        return (self.state.get("linux_assets") or {}).get(str(Path(path).relative_to(self.rel)), "")

    def staged_changes(self, sealed):
        """Every file stage-linux staged for the gates (but its two Linux-only sums files, which the candidate replaces
        by its own over both platforms) that SEALED ({path under rel: sha256}) does not hold with the same sha256."""
        staged = self.state.get("linux_assets") or {}
        if not staged:
            return ["no staged Linux inputs are recorded (stage-linux)"]
        own = {str(self.dist("linux").relative_to(self.rel) / "SHA256SUMS"),
               str(self.native("linux").relative_to(self.rel) / "NATIVE-SHA256SUMS")}
        changed = ["%s: staged %s, now %s" % (n, h[:12], (sealed.get(n) or "missing")[:12])
                   for n, h in sorted(staged.items()) if n not in own and sealed.get(n) != h]
        # (audit w501a) the two Linux sums files are not sealed again, but they are what the gates checked their
        # downloads against and what every install row's artifacts are: still those bytes on disk
        for n in sorted(own):
            if n in staged and (not (self.rel / n).is_file() or sha256(self.rel / n) != staged[n]):
                changed.append("%s: staged %s, now %s on disk" % (n, staged[n][:12], (
                    sha256(self.rel / n) if (self.rel / n).is_file() else "missing")[:12]))
        return changed

    def step_candidate(self):
        if not self.done("audit"):
            raise Owed("the audit has not passed")
        if not self.done("stage-linux"):
            raise Owed("the gates' Linux inputs are not staged (stage-linux)")
        sums = self.sums()
        keys = self.rel / CC.KEYS_BUNDLE   # stage-linux wrote it; its bytes are checked with the other staged files
        native = self.native_assets()
        fast = self.fast_assets()
        assets = [*self.wheels(), sums, keys, *native, *fast]
        hashes = asset_hashes(assets)
        # THE SAME LINUX BYTES THE GATES RAN (lane w501): every staged file, before anything is uploaded
        changed = self.staged_changes({str(p.relative_to(self.rel)): hashes[p] for p in assets})
        if changed:
            raise Failed("a gated Linux input changed after the gates were submitted (%s): %s; --refreeze" % (
                self.linux_tag, "; ".join(changed[:6])))
        self.seal_release(self.gate_tag, assets, hashes, "Gate inputs for Mojolearn %s" % self.version)
        self.state["gate_assets"] = {str(p.relative_to(self.rel)): hashes[p] for p in assets}
        self.state["manifest_sha256"] = sha256(sums)
        # THE FREEZE'S MANIFEST (lane w506, 2026-12-19; Andrew: "freeze the shipped bytes, not a commit"): the sha256 of
        # every file a user receives from this freeze and the source commit they were built from (freeze_manifest)
        self.state["freeze_manifest"] = self.freeze_manifest(assets, hashes)
        self.save()
        return "%s holds %d wheels and SHA256SUMS %s, %d native archives and the formula %s; the Linux files are the " \
               "gated ones of %s" % (self.gate_tag, len(self.wheels()), self.state["manifest_sha256"][:12],
                                      len(native) - 2, native[-1], self.linux_tag)

    def freeze_manifest(self, assets, hashes):
        """THE FREEZE AS BYTES: {"commit": the source commit, "files": {name: sha256} of every wheel, native archive
        and the formula, "libraries": {platform: {library file: sha256}} of every library inside the wheels (carry
        _library_scan)}, and "sha256" over that. What a piece of evidence must name to count for this freeze; two
        freezes with one manifest sha256 ship the same bytes whatever their commits."""
        files = {p.name: hashes[p] for p in assets
                 if p.suffix == ".whl" or p.name.endswith(".tar.gz") and p.parent.parent.name == "native"
                 or p.suffix == ".rb"}
        # (where each file is under the release's directory: admit and publish hash those very files again)
        paths = {p.name: str(p.relative_to(self.rel)) for p in assets if p.name in files}
        doc = dict(commit=self.commit, files=files, paths=paths,
                   libraries={platform: dict(self.library_files(platform)) for platform in ("linux", "macos")})
        # (each core library's content identity, carry.library_identity: what a verification is bound to, and what
        # `--plan --expect-unchanged` compares with the freeze before, unchanged.py)
        doc["content"] = {platform: dict(self.__dict__.get("_library_loaded", {}).get(platform, {}))
                          for platform in ("linux", "macos")}
        body = {k: v for k, v in doc.items() if k not in ("commit", "paths", "content")}
        doc["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return doc

    def step_toolbox(self):
        """THE MATLAB TOOLBOX (lane w505; was a manual step of docs/release/MATLAB.md, first run at the 0.9.1 release):
        .github/workflows/matlab-toolbox.yml dispatched once on the candidate's gate-inputs tag (`--ref <tag> -f
        tag=<tag> -f token=<token>`: it needs both platforms' native archives, which meet only on that tag), its run found
        by the token in its run-name (never "the latest run"), read on a rerun: owed while it runs, FAILED when it ends
        red (naming its failed jobs), and when green its `mltbx-result` artifact is downloaded and written as the
        install row mltbx (verdict_table.py write_install --unit mltbx, job gh-<run id>), which the publish gate wants;
        the publish step takes the toolbox from the same run (toolbox_assets). The run is on GitHub's free runners, so
        this Mac goes on to smoke-macos meanwhile. A red run is never dispatched again by this step: a fix is a new
        freeze, or --redo toolbox."""
        if not self.done("candidate"):
            raise Owed("the candidate's gate-inputs tag is not sealed yet (candidate): the toolbox needs both platforms' "
                       "native archives on it")
        st = self.state["steps"].get("toolbox") or {}
        logs = self.rel / "logs"
        tag = self.gate_tag
        token = st.get("token")
        if not token:
            import secrets
            token = secrets.token_hex(6)
            run(["gh", "workflow", "run", TOOLBOX_WORKFLOW, "--repo", REPO, "--ref", tag, "-f", "tag=" + tag,
                 "-f", "token=" + token], logs / "toolbox-dispatch.log")
            self.state["steps"]["toolbox"] = dict(st, token=token)
            self.save()
            raise Owed("%s dispatched on %s (run-name token %s): rerun the release to read it" % (
                TOOLBOX_WORKFLOW, tag, token))
        run(["gh", "run", "list", "--repo", REPO, "--workflow", TOOLBOX_WORKFLOW, "--branch", tag,
             "--event", "workflow_dispatch", "--limit", "50", "--json", "databaseId,displayTitle,status,conclusion"],
            logs / "toolbox-list.log")
        try:
            runs = json.loads((logs / "toolbox-list.log").read_text() or "[]")
        except ValueError:
            raise Owed("the run list of %s could not be read (%s)" % (TOOLBOX_WORKFLOW, logs / "toolbox-list.log"))
        mine = [r for r in runs if token in (r.get("displayTitle") or "").split()]
        if len(mine) > 1:
            raise Failed("%d %s runs carry the token %s: --redo toolbox" % (len(mine), TOOLBOX_WORKFLOW, token))
        if not mine:
            raise Owed("the %s run of token %s is not listed yet" % (TOOLBOX_WORKFLOW, token))
        run_id = str(mine[0]["databaseId"])
        if mine[0].get("status") != "completed":
            raise Owed("%s run %s is %s" % (TOOLBOX_WORKFLOW, run_id, mine[0].get("status")))
        # (audit w505a) THE macOS LEGS: the workflow concludes success with its macOS jobs failed or never run
        # (continue-on-error: Linux decides its row), and its toolbox then carries Linux only. The release never takes
        # that by itself: a macOS job no hosted runner took is rerun (with its dependents; a few times), any other
        # macOS failure FAILS the step, and only the orchestrator's --toolbox-linux-only accepts a Linux-only toolbox.
        # A run that ended red only because no hosted runner took a macOS job is rerun the same way
        mac, others = self.toolbox_macos(run_id)
        green = mine[0].get("conclusion") == "success"
        linux_only = bool(getattr(self.args, "toolbox_linux_only", False))
        if not green and (others or not mac or not all(job[3] for job in mac)):
            raise Failed("%s run %s ended %s (gh run view %s --repo %s): a fix is a new freeze, or --redo toolbox" % (
                TOOLBOX_WORKFLOW, run_id, mine[0].get("conclusion"), run_id, REPO))
        if mac and (not linux_only or not green):
            said = "; ".join("%s %s%s" % (name, concl, " (no hosted runner took it)" if cap else "")
                             for _jid, name, concl, cap in mac)
            reruns = int(st.get("reruns") or 0)
            if all(job[3] for job in mac) and reruns < TOOLBOX_RERUNS:
                first = sorted(mac, key=lambda j: (0 if j[1].startswith("mex") else 1, j[1]))[0]
                run(["gh", "run", "rerun", run_id, "--job", str(first[0]), "--repo", REPO],
                    logs / ("toolbox-rerun-%d.log" % (reruns + 1)))
                self.state["steps"]["toolbox"] = dict(st, token=token, reruns=reruns + 1)
                self.save()
                raise Owed("%s run %s: %s; its macOS job %s rerun with its dependents (%d of %d): rerun the release "
                           "to read it" % (TOOLBOX_WORKFLOW, run_id, said, first[1], reruns + 1, TOOLBOX_RERUNS))
            raise Failed("%s run %s: %s: the toolbox would carry Linux only, which the release never takes by itself "
                         "(--redo toolbox for a new run, or --toolbox-linux-only to accept Linux only, said in the "
                         "record)" % (TOOLBOX_WORKFLOW, run_id, said),
                         kind="infrastructure" if all(job[3] for job in mac) else "product")
        dest = self.rel / ("mltbx-result-" + run_id)
        if not dest.is_dir():
            with tempfile.TemporaryDirectory(dir=str(self.rel)) as folder:
                run(["gh", "run", "download", run_id, "--repo", REPO, "-n", "mltbx-result", "-D", folder],
                    logs / "toolbox-download.log")
                Path(folder).rename(dest)
        if self.repo_git("rev-parse", "HEAD") != self.checks:
            raise Failed("the checkout %s is at %s, not the frozen %s: the toolbox row is written at the frozen commit"
                         % (self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.checks[:12]))
        # (lane w506) the toolbox is made on the gate-inputs tag, which is at the frozen commit: after a --retool its
        # row is written as executed there, keyed by that commit's files, and counts for the checks commit by
        # verdict_table.install_carry (the same key and nothing it ran over moved)
        rc, written = VT.write_install(self.repo, dest, job="gh-" + run_id, unit=VT.MLTBX,
                                       ran_at=self.commit if self.checks != self.commit else "")
        if rc != 0:
            raise Failed("the toolbox row of run %s (%s): %s" % (run_id, dest, written))
        return "%s run %s green%s; the install row %s written (%s/%s)" % (
            TOOLBOX_WORKFLOW, run_id, (": LINUX ONLY, accepted by --toolbox-linux-only (macOS: %s)" % "; ".join(
                "%s %s" % (name, concl) for _jid, name, concl, _cap in mac)) if mac else "", VT.MLTBX,
            LATEST_DIR, VT.INSTALL_TABLE)

    #: (audit w505a) GitHub's words on a job no hosted runner took (the free macOS label's capacity), in its annotation
    RUNNER_CAPACITY_RE = re.compile(r"not acquired by Runner of type hosted", re.I)

    def toolbox_macos(self, run_id):
        """(audit w505a) The jobs of toolbox run RUN_ID's latest attempt that did not succeed: ([(job id, name,
        conclusion, whether GitHub's annotation says no hosted runner took it)] of the macOS jobs (matrix arch maca64),
        [names of every other job that neither succeeded nor was skipped])."""
        doc = self.github("actions/runs/%s/jobs?per_page=100" % run_id)
        out, others = [], []
        for job in (doc.get("jobs") or []) if isinstance(doc, dict) else []:
            if job.get("conclusion") == "success":
                continue
            if "maca64" not in (job.get("name") or ""):
                if job.get("conclusion") != "skipped":
                    others.append(job.get("name") or "?")
                continue
            try:
                notes = self.github("check-runs/%s/annotations" % job.get("id"))
            except Failed:
                notes = []
            cap = any(self.RUNNER_CAPACITY_RE.search(str(n.get("message") or "")) for n in notes or []
                      if isinstance(n, dict))
            out.append((job.get("id"), job.get("name") or "?", job.get("conclusion") or job.get("status") or "?", cap))
        return out, others
