# The Lean 4 package: `require mojolearn from git ... @ "v<version>" / "lean"`

The Lean 4 adapter is the Lake package `mojolearn` in `lean/` (`lakefile.lean`, toolchain `leanprover/lean4:v4.29.1`
in `lean/lean-toolchain`, no dependency). It is an interface for calling Mojolearn from Lean 4, not a formal
verification of Mojolearn: no README, docstring or page may say that calling it from Lean 4 proves anything about its
numerics.

## Where users get it from

From this repository, by the release tag, with the package's directory as `subDir` (Andrew, 2026-12-15: it is an
adapter like the others, with no repository of its own):

```lean
require mojolearn from git "https://github.com/mojolearn/mojolearn" @ "v<version>" / "lean"
```

```toml
[[require]]
name = "mojolearn"
git = "https://github.com/mojolearn/mojolearn"
rev = "v<version>"
subDir = "lean"
```

- The version is the release tag `v<version>`, which the release already pushes on the frozen commit. Nothing more is
  prepared or pushed for Lean 4 at a release.
- What a user downloads: Lake materializes a git dependency with `git init`, `git remote add origin <url>`,
  `git fetch --tags --force --filter=tree:0 origin <rev>`, `git checkout --detach <hash> --` (Lake's
  `Lake/Util/Git.lean`, `Lake/Load/Materialize.lean`): the commits of the history but the trees and files of the ONE
  revision checked out; `subDir` is only the path joined on afterwards. Measured on this repository (2026-12-15): one
  snapshot at main is 537 MB of tracked files in 16,244 files (`lean/` is 2.9 MB of it); the full history (3.8 GB) is
  not fetched. So a Lean 4 user downloads about one snapshot, roughly 540 MB on disk, less over the network.
- Reservoir (reservoir.lean-lang.org) is not available: it indexes a repository whose top-level directory holds
  `lake-manifest.json`, and this package's manifest is in `lean/`. Making the repository's top a second way to the
  same package (a top-level `lakefile` whose `srcDir` and C paths point into `lean/`, a top-level `lean-toolchain`
  and `lake-manifest.json`) would be a second description of the package beside `lean/lakefile.lean`, or would move
  the package out of `lean/` and change every tool that builds it there; its behaviour in Lake 4.29.1 for a user who
  requires the top and one who requires `/ "lean"` is not certain without building it. It is not done, and no public
  text mentions Reservoir.

## What makes the package stand alone in `lean/`

- The C file includes the core's C header from beside itself: `lean/c/mojolearn_core.h`, written by
  `tools/ops/gen_adapters.py --lang lean` (`lean_template.core_header`: the model of `tools/ops/gen_core_header.py` rendered
  as `src/capi/mojolearn_core.h` is, with `MOJOLEARN_SCHEMA_HASH` from the manifest in place of the estimators header's
  include; the R package's header comes from the same renderer, `r_glue.api_header`). Before, the lakefile read
  `../src/capi`; now the package reads nothing outside `lean/`.
- The library is found when the C file is compiled, in the order of the Go and Rust packages: `MOJOLEARN_LIB_DIR`;
  the Homebrew formula (`$HOMEBREW_PREFIX/opt/mojolearn/lib`, else Homebrew's default prefix: `/opt/homebrew` on
  macOS, `/home/linuxbrew/.linuxbrew` on Linux); `/opt/mojolearn/lib`. Path checks only; nothing is downloaded or
  run. None: the build stops naming the three ways. The directory found is compiled into the C file
  (`MOJOLEARN_LEAN_LIB_DIR`); at run time the C file opens the library from `MOJOLEARN_LIB_DIR` when it is set, else
  from that directory, so a program runs with no variable and no library path, and a program moved to another
  machine still finds a library named by `MOJOLEARN_LIB_DIR`. No rpath is needed: the C file opens the library by
  its full path with dlopen, and the library finds the Mojo runtime libraries beside it by itself (RUNPATH
  `$ORIGIN`, LC_RPATH `@loader_path`). The library's directory is a compile argument of the one C file, so it is in
  that object's trace: another directory rebuilds that file only.
- `lake build` of the package itself (the Lean 4 modules) needs no library: the C file is compiled only when a program
  or a shared library is linked.
- `lakefile.lean` keeps its form: a custom `target` linked through `moreLinkObjs` (`extern_lib` is deprecated).
- A program's own package names `-ldl -lpthread` on Linux (the C file calls dlopen, dlsym and pthread mutexes; the
  toolchain's glibc may predate 2.34, which moved them into libc): Lake gives a program its own package's
  `moreLinkArgs` and the `moreLinkObjs` of every library it imports, but not a dependency's `moreLinkArgs` (Lake
  4.29.1 `Lake/Build/Executable.lean`, `LeanExe.linkArgs`). The README says so.

## Lake's prebuilt release archives (`releaseRepo`, `buildArchive`, `preferReleaseBuild`): not used

Lake can download a package's build directory (`.lake/build`) as a per-platform archive from the package's GitHub
release instead of building it, and falls back to building from source when the download fails. It could carry the
native library only by copying the library into the package's build directory and shipping that directory per
platform. That is worse than finding the existing installation:

- the archive also holds the package's compiled Lean 4 files, which are valid for one exact Lean 4 toolchain, so every
  toolchain a user might use would need its own archive per platform;
- when the download fails Lake builds from source without saying much, and that build has no library: the discovery
  above is needed anyway;
- it is a second distribution of the same library bytes beside the native archive and Homebrew, and a copy of a
  library of hundreds of megabytes inside every user project.

The library is never put into a git repository either way.

## The checks

- Install check (`tools/ops/install_checks.sh lean`, at the release, in the Linux build job; on the laptop the same
  command over the Apple archive, when the orchestrator runs it): the commit's committed `lean/` (`git archive HEAD
  lean`) at `lean/` of a git repository of the run, tagged `v<version>`; a fresh Lake project outside the checkout
  that requires it as a user does, `require mojolearn from git "file://<that repository>" @ "v<version>" / "lean"`
  (no network: the tree of the repository outside `lean/`, which the package never reads, is the only difference
  from requiring GitHub's); the release's core archive unpacked into a directory of the user's own and named by
  `MOJOLEARN_LIB_DIR` at build time only; the program (`lean/install_check/Main.lean`: one KMeans fit and predict)
  run with no variable and no library path; green only when it loaded the library from that directory. It writes
  neither the Homebrew prefix nor `/opt/mojolearn`, so it takes no lock. Red when `lake` is absent. It downloads the
  Lean 4 toolchain through elan when absent.
- Forms test (`bash tools/ops/adapter_forms.sh lean`, unchanged): it needs `lean/c/mojolearn_core.h` generated
  (`python3 tools/ops/gen_adapters.py --lang lean`) and `MOJOLEARN_LIB_DIR` exported to the stand-in library when it
  builds, which the script already does.
