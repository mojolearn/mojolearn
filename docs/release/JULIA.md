# Releasing Mojolearn for Julia (General registry)

What a Julia user runs: `Pkg.add("Mojolearn")`. Pkg installs `julia/Mojolearn.jl` of the registered commit and, as
artifacts, the release's native archives (`tools/ops/capi_wheel.py archive`: the library files of the release's
wheels, byte for byte) named in `julia/Mojolearn.jl/Artifacts.toml`. The package loads the library from there; the
variables `MOJOLEARN_LIB_DIR` and `MOJOLEARN_RUNTIME_LIB_DIR` still take its place for development.

The artifacts are not lazy: Pkg installs at `Pkg.add` what the machine can use, and nothing is downloaded when the
package loads. The core archive is installed on macOS arm64 and Linux x86-64; the NVIDIA and AMD archives only on a
Linux machine with that driver (`julia/Mojolearn.jl/.pkg/select_artifacts.jl`).

## At the release, in this order

1. **The archives exist.** The release's Linux build writes `native/` (the core, NVIDIA and AMD archives and
   `NATIVE-SHA256SUMS`) and its install checks run the julia unit over them (`tools/ops/install_checks.sh`: the
   package added with `Pkg.add` into a clean depot, its `Artifacts.toml` written from those archives with `file://`
   URLs, no `MOJOLEARN_*` variable, one fit and predict, `Pkg.test`). The Apple archive is written from the Apple
   wheels the same way (`python3 tools/ops/capi_wheel.py archive --wheels <Apple dist> --out <Apple native>`).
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
   waits three days there before it can be merged automatically.

## What General's automatic merge checks, and where Mojolearn stands

| check | state |
|---|---|
| name: capital first letter, ASCII letters and digits, at least 5 letters, no "julia" | met: `Mojolearn` |
| name not too close to a registered name (edit distance and look-alike checks) | not checked here (needs the registry) |
| UUID present and new | `6a1f0d2c-3b7e-4c59-9e1a-5d8f2b4c7e10`; uniqueness not checked here |
| first version of a new package is 0.0.1, 0.1.0, 1.0.0 (or X.0.0) | NOT met: 0.9.1. The automatic merge stops; a registry maintainer merges it by hand, or the version is changed |
| repository URL ends in `/Mojolearn.jl.git` | NOT met: `github.com/mojolearn/mojolearn` with `subdir=julia/Mojolearn.jl`; the same manual merge |
| `[compat]` for every dependency and `julia`, bounded above, no wildcard | met (`julia = "1.9"`, every standard library `"1"`) |
| the package loads (`import Mojolearn` on the registry's Linux x86-64 runner) | met by the install check; on that runner Pkg downloads the Linux core archive from the release |
| an OSI-approved licence in the package's directory | met: `julia/Mojolearn.jl/LICENSE` (Apache-2.0, the repository's) |
| no build step | met: no `deps/build.jl`; nothing is compiled at install |
| tests present | `julia/Mojolearn.jl/test/runtests.jl` (not run by the registry) |
