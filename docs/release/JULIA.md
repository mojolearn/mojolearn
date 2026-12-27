# Releasing Mojolearn for Julia (General registry)

What a Julia user runs once General has merged the registration: `Pkg.add("Mojolearn")`. Pkg installs `julia/Mojolearn.jl` of the registered commit and, as
artifacts, the release's native archives (`tools/ops/native_archive.py archive`: the library files of the release's
wheels, byte for byte) named in `julia/Mojolearn.jl/Artifacts.toml`. The package loads the library from there; the
variables `MOJOLEARN_LIB_DIR` and `MOJOLEARN_RUNTIME_LIB_DIR` still take its place for development.

The artifacts are not lazy: Pkg installs at `Pkg.add` what the machine can use, and nothing is downloaded when the
package loads. The core archive is installed on macOS arm64 and Linux x86-64; the NVIDIA and AMD archives only on a
Linux machine with that driver (`julia/Mojolearn.jl/.pkg/select_artifacts.jl`, Pkg's artifact selection hook, the
mechanism the CUDA JLL packages use to download only what the machine's driver can run). Lazy GPU artifacts were the
other way: they would need LazyArtifacts and Pkg loaded when the package loads, a network download at the first
`using` on a GPU machine, and a GPU test of the package's own beside the selector's.

## At the release, in this order

The release tool does steps 3 to 5 (docs/RELEASE_CHECKLIST.md "Sealed artifacts, then channels"): right after the
candidate is sealed it writes `Artifacts.toml` and the README's install lines into the records commit, the tag
`v<version>` goes on that commit, and with `--channels julia` the tail installs the package from the tag on Linux and
macOS (`Pkg.add(url, rev = "v<version>", subdir)`, `Pkg.test`) and then posts the registration comment on the tag's
commit. The steps below say what each of those does.

1. **The archives exist.** The release's Linux build writes `native/` (the core, NVIDIA and AMD archives and
   `NATIVE-SHA256SUMS`) and its install checks run the julia unit over them (`tools/ops/install_checks.sh`: the
   package added with `Pkg.add` into a clean depot, its `Artifacts.toml` written from those archives with `file://`
   URLs, no `MOJOLEARN_*` variable, one fit and predict, `Pkg.test`). The Apple archive is written from the Apple
   wheels the same way (`python3 tools/ops/native_archive.py archive --wheels <Apple dist> --out <Apple native>`).
2. **The assets are uploaded.** Every archive and both `NATIVE-SHA256SUMS` files go to the GitHub release of
   `mojolearn/mojolearn` that the Homebrew formula downloads from (docs/release/HOMEBREW.md), so its download URL is
   `https://github.com/mojolearn/mojolearn/releases/download/<tag>/<file>`. They are never deleted or replaced:
   every registered version's `Artifacts.toml` points at them.
3. **`Artifacts.toml` is generated and committed** in the release's commit after the build (the frozen commit that
   built the archives cannot hold their hashes), from the same files that were uploaded:

   ```sh
   julia --startup-file=no -t auto tools/ops/julia_artifacts.jl \
       --native <Linux native> --native <Apple native> \
       --url-base https://github.com/mojolearn/mojolearn/releases/download/<tag> \
       --out julia/Mojolearn.jl/Artifacts.toml
   git add julia/Mojolearn.jl/Artifacts.toml
   ```

   The generator checks each archive against its `NATIVE-SHA256SUMS` line and that it is the version of
   `julia/Mojolearn.jl/Project.toml`, and computes `git-tree-sha1` as Pkg does when it installs the artifact
   (`Base.SHA1(Pkg.GitTools.tree_hash(dir))` of the archive unpacked by `Pkg.PlatformEngines.unpack`). The template
   is `packaging/julia/Artifacts.toml.in`; change the entries there, never the written file.

   In the same commit, the Install section of `julia/Mojolearn.jl/README.md` (until then: a checkout's library and the
   variables, which is all that works before this file exists) gains the install from the repository, true from this
   commit on:

   ```julia
   using Pkg
   Pkg.add(url = "https://github.com/mojolearn/mojolearn", subdir = "julia/Mojolearn.jl")
   Pkg.test("Mojolearn")                        # loads the library, fits and predicts one model
   ```

   with this paragraph under it: "Pkg installs the Mojolearn native library with the package, as an artifact: the
   libraries of the release, for macOS on Apple silicon (CPU and Metal) and Linux x86-64 with glibc (CPU; the NVIDIA
   and AMD libraries too where their driver is installed). Nothing is compiled, and no Python or library path is
   needed. When the package loads it uses the GPU library whose device is present, else the CPU library. The
   variables below take the place of the artifact for a library of your own." `Pkg.add("Mojolearn")` replaces the
   `url` line only after General has merged the registration (step 6): before that it fails for every user.
4. **The install check passes against the uploaded assets.** From a checkout of that commit, the julia unit alone
   with the committed file (it first checks that the file names exactly the local archives, no hash empty, then
   installs from the GitHub URLs into a clean depot):

   ```sh
   INSTALL_DIST=<dist> INSTALL_NATIVE=<native> INSTALL_JULIA_ARTIFACTS=committed \
       MOJOLEARN_RESULTS_DIR=<new directory> bash tools/ops/install_checks.sh julia
   ```

   once on the Linux machine (its `dist/` and `native/`) and once on the Mac (the Apple ones). `SUMMARY.md` says
   `result: green`. (These runs are of the registration commit; the release's install rows stay the build's.)
5. **The registration comment**, posted as a comment on that commit on GitHub (the Registrator app is installed on
   the repository), exactly:

   ```
   @JuliaRegistrator register subdir=julia/Mojolearn.jl
   ```

   The Registrator opens a pull request in JuliaRegistries/General for the version in `Project.toml`. A new package
   waits three days there before it can be merged automatically. If the automatic merge stops on a check (the table
   below), a General maintainer reviews the pull request by hand; the explanation for the maintainers is a comment on
   that pull request (below).
6. **After General has merged it**, the README's `Pkg.add(url = ...)` line becomes `Pkg.add("Mojolearn")`, and the Julia
   package gets its own tag, `Mojolearn-v<version>`, on the registered commit. The two tags are different things:
   `v<version>` is the library's, made at the release, and the archives are downloaded from it; `Mojolearn-v<version>`
   is the package's and exists only once General has the version. TagBot makes it (the name is what it gives a package in
   a subdirectory). Its workflow is added with the first merged version, not before: until then it has nothing to tag, and
   it needs write access to the repository. It is `.github/workflows/tagbot.yml`, the action pinned to a full commit
   (`tools/tests/test_actions_pinned.py`; `git ls-remote https://github.com/JuliaRegistries/TagBot refs/tags/v1` prints it):

   ```yaml
   name: TagBot
   on:
     issue_comment:
       types: [created]
     workflow_dispatch:
   permissions:
     contents: write
   jobs:
     tag:
       if: github.event_name == 'workflow_dispatch' || github.actor == 'JuliaTagBot'
       runs-on: ubuntu-latest
       steps:
         - uses: JuliaRegistries/TagBot@<commit>
           with:
             token: ${{ secrets.GITHUB_TOKEN }}
             subdir: julia/Mojolearn.jl
   ```

## The package's tests on GitHub

- `.github/workflows/light-checks.yml`, job `julia`: on every push that changes the package, the C header or the stand-in
  library, `Pkg.test` over the stand-in library (what the package sends and how it reads answers), on Julia 1.10 and the
  newest, with the share of the package's lines that ran.
- `.github/workflows/julia-package.yml`, by hand: the package installed as a user installs it, on macOS and Linux, on three
  Julia versions, with the default library and with the CPU library, and on a Mac whose Metal cannot be used. After step 3
  it is started for the records commit: `gh workflow run julia-package.yml --ref main -f rev=<records commit>`. All of
  its jobs green is a condition for step 5.

## What General's automatic merge checks, and where Mojolearn stands

"Unverified" marks a rule stated from knowledge of General's automatic merge (RegistryCI's AutoMerge guidelines) that
was not read again from its source for this release.

| check | state |
|---|---|
| name: capital first letter, ASCII letters and digits, at least 5 letters, no "julia" or "jl" | met: `Mojolearn` |
| name not too close to a registered name (edit distance and look-alike checks) | not checked here (needs the registry) |
| UUID present and new | `6a1f0d2c-3b7e-4c59-9e1a-5d8f2b4c7e10`; uniqueness not checked here |
| version: no prerelease or build data | met: 0.9.1. The guidelines page of RegistryCI read on 2026-12-15 lists no rule on the first version of a new package; a rule that a first version be 0.0.1, 0.1.0, 1.0.0 or X.0.0 is unverified and probably out of date |
| repository URL of a new package ends in `/Mojolearn.jl.git` | a listed guideline; `github.com/mojolearn/mojolearn.git` with `subdir=julia/Mojolearn.jl` does not end so. General's README says a new package in a subdirectory "will be handled by AutoMerge like any other package"; how this check treats it is unverified |
| `[compat]` for every dependency and `julia`, bounded above, no wildcard | met: `julia = "1.9"` (= 1.9 up to but not 2.0), every standard library `"1"` (any 1.x, so every Julia from 1.9 on) |
| the package loads (`import Mojolearn` on the registry's Linux x86-64 runner) | met by the install check; on that runner Pkg downloads the Linux core archive from the release, so the assets must be public before the comment |
| an OSI-approved licence in the package's directory | met: `julia/Mojolearn.jl/LICENSE` (Apache-2.0, the repository's) |
| no build step | met: no `deps/build.jl`; nothing is compiled at install |
| tests present | `julia/Mojolearn.jl/test/` (not run by the registry; run on GitHub, above) |

The compat rule applied: every entry of `[deps]` and `[weakdeps]`, `julia` included, has a `[compat]` entry, the
standard libraries too, as `"1"`. General's automatic merge has required upper-bounded compat for every non-standard
dependency for years; whether it now also requires it for standard libraries (some became upgradable in Julia 1.11)
is unverified, and `"1"` satisfies it either way, since every standard library from Julia 1.9 on is a 1.x version
(one without a version, in an older Julia, ignores compat). The lower bound `julia = "1.9"` is set by the package
extensions (`[weakdeps]` / `[extensions]`, which Julia reads from 1.9 on); the artifact selection hook
(`.pkg/select_artifacts.jl`) needs 1.7 and is covered by it.

## The first registration: the plan, and the fallbacks

The plan: register 0.9.1 as it is, from the subdirectory. Nothing found on 2026-12-15 says the automatic merge refuses
it: the guidelines page lists no first-version rule (an earlier version of this page said a first version 0.9.1 would
"for certain" be refused; that came from memory, is unverified and probably out of date), and General's README says a
package in a subdirectory is handled by the automatic merge like any other. The one listed guideline it may meet is
the repository URL ending in `/Mojolearn.jl.git`. The worst case is that the automatic merge stops and a General
maintainer reviews the pull request by hand; new packages wait three days in any case. How long a manual review takes
is unverified: it depends on who is available.

1. **Register 0.9.1 as it is (the plan).** One version everywhere (the library, every language's package and
   `tools/ops/check_versions.py` stay as they are), one repository. Only if the automatic merge stops, this comment on
   General's pull request:

   ```
   Mojolearn is a machine learning library whose core is a C library built from Mojo; its packages for Python, R,
   Rust, Go, C++, MATLAB and Julia live in one repository and share the library's version, so the Julia package's
   first registered version is the library's current one, 0.9.1, and it sits in the subdirectory julia/Mojolearn.jl
   of github.com/mojolearn/mojolearn. Its native libraries come from that repository's GitHub release assets through
   Artifacts.toml (no build step). Could a maintainer merge this registration by hand?
   ```

   If a maintainer asks for a standard first version, take choice 3; nothing else changes.
2. **A mirror repository `mojolearn/Mojolearn.jl`** holding only `julia/Mojolearn.jl`, pushed by the release (a split of
   that directory's history, or a copy committed on each release). It meets the repository-name guideline. Its cost: a second public repository kept in step by the release (a write
   token for it in the release, the Registrator app installed there too, issues and pull requests that land in the
   wrong repository), and every future registration made from it rather than from the commit that was verified.
3. **First registered version 0.1.0 (or 1.0.0) for the Julia package only.** For a maintainer who asks for a
   standard first version. Then the Julia package's version is its
   own and moves on its own from there (0.1.1, 0.1.2, ...), and the code that today requires one version must change
   with it: `tools/ops/check_versions.py` stops requiring `julia/Mojolearn.jl/Project.toml` to be the library's
   version; `tools/ops/julia_artifacts.jl` checks the archives against the library's version
   (`src/constants_generated.jl` `_PACKAGE_VERSION`, the library's, generated) instead of `Project.toml`'s;
   `test/runtests.jl` is unchanged (it compares the library's version with `_PACKAGE_VERSION`, which stays the
   library's), and the artifact names and archive file names are unchanged (they carry the library's version).

Choice 1 is the plan: it changes nothing, and at worst needs one comment and a maintainer's review. Choices 2 and 3
are taken only if a maintainer asks for them.
