# The Lean 4 package: `require mojolearn from git ... @ "v<version>"`

The Lean 4 adapter is the Lake package `mojolearn` in `lean/` (`lakefile.lean`, toolchain `leanprover/lean4:v4.29.1`
in `lean/lean-toolchain`, no dependency). It is an interface for calling Mojolearn from Lean 4, not a formal
verification of Mojolearn: no README, docstring or page may say that calling it from Lean 4 proves anything about its
numerics.

## For Andrew: where users get it from (decision)

Two ways, both versioned by a release tag. Both work with this branch: the package now stands alone (below).

| | (a) the monorepo | (b) its own repository (recommended) |
|---|---|---|
| a user writes | `require mojolearn from git "https://github.com/mojolearn/mojolearn" @ "v<version>" / "lean"` | `require mojolearn from git "https://github.com/mojolearn/mojolearn-lean4" @ "v<version>"` |
| what Lake clones | the whole repository, about 2.5 GB, whatever `/ "lean"` says (Lake clones a git dependency whole; `subDir` only says where the package is inside it) | the package only (the Lean 4 sources, the generated modules, the C file and its two headers) |
| version | the release tag `v<version>` of mojolearn/mojolearn, which the release already pushes | the tag `v<version>` of mojolearn/mojolearn-lean4, pushed by the orchestrator at the release |
| Reservoir (reservoir.lean-lang.org) | not eligible: no `lake-manifest.json` at the repository's top | eligible once it has two stars: a public repository that is not a fork, `lake-manifest.json` at its top, LICENSE (Apache-2.0, which GitHub recognizes); Reservoir indexes GitHub by itself, about daily |
| cost | every user downloads 2.5 GB to build | one more public repository, kept in step by the release step (never edited by hand), as the Homebrew tap is |
| install-checked by the release | no: it cannot be tested offline without cloning the monorepo; it differs from (b) only in where Lake finds the same files | yes: `tools/ops/install_checks.sh lean` requires (b)'s files by tag from a local git repository |

Recommendation: (b), with (a) documented in the package's README as also working. A 2.5 GB clone to build a small
package is not something a Lean 4 user expects, and Reservoir is where they look for packages.

Not checked here (no network was used; from the Reservoir and Lake pages as fetched 2026-12-15 and from memory where
marked): whether Reservoir also builds a package to show it (from memory: it shows build results per toolchain; the
package's default target, the Lean 4 modules, builds with no Mojolearn library, so such a build would pass); whether
Reservoir needs anything else of a repository whose package has no dependencies.

## What makes the package stand alone (this change)

- The C file includes the core's C header from beside itself: `lean/c/mojolearn_core.h`, written by
  `tools/ops/gen_adapters.py --lang lean` (`lean_template.core_header`: `src/capi/mojolearn_core_header.json` rendered
  as `src/capi/mojolearn_core.h` is, with `MOJOLEARN_SCHEMA_HASH` from the manifest in place of the estimators header's
  include; the R package's header comes from the same renderer, `r_glue.api_header`). Before, the lakefile read
  `../src/capi`, so the package built only inside a checkout.
- The library is found when the C file is compiled, in the order of the Go and Rust packages: `MOJOLEARN_LIB_DIR`;
  the Homebrew formula (`$HOMEBREW_PREFIX/opt/mojolearn/lib`, else Homebrew's default prefix); `/opt/mojolearn/lib`.
  Path checks only; nothing is downloaded or run. None: the build stops naming the three ways. The directory found is
  compiled into the C file (`MOJOLEARN_LEAN_LIB_DIR`), which opens the library from there when `MOJOLEARN_LIB_DIR` is
  not set at run time, so a program runs with no variable and no library path. No rpath is needed: the C file opens the
  library by its full path with dlopen, and the library finds the Mojo runtime libraries beside it by itself (RUNPATH
  `$ORIGIN`, LC_RPATH `@loader_path`). The library's directory is a compile argument of the one C file, so it is in that
  object's trace: another directory rebuilds that file only.
- `lake build` of the package itself (the Lean 4 modules) needs no library: the C file is compiled only when a program
  or a shared library is linked.
- `lakefile.lean` keeps its form: a custom `target` linked through `moreLinkObjs` (`extern_lib` is deprecated).
- A program's own package names `-ldl -lpthread` on Linux: Lake gives a program its own package's `moreLinkArgs` and
  the `moreLinkObjs` of every library it imports, but not a dependency's `moreLinkArgs` (Lake 4.29.1
  `Lake/Build/Executable.lean`, `LeanExe.linkArgs`). The README says so.

## Lake's prebuilt release archives (`releaseRepo`, `buildArchive`, `preferReleaseBuild`): not used

Lake can download a package's build directory (`.lake/build`) as a per-platform archive from the package's GitHub
release instead of building it, and falls back to building from source when the download fails. It could carry the
native library only by copying the library into the package's build directory and shipping that directory per
platform. That is worse than finding the existing installation:

- the archive also holds the package's compiled Lean 4 files, which are valid for one exact Lean 4 toolchain, so every
  toolchain a user might use would need its own archive per platform;
- when the download fails Lake builds from source without saying much, and that build has no library: the discovery
  above is needed anyway;
- it is a second distribution of the same library bytes beside the native archive and Homebrew, to be uploaded at every
  release to the package's repository, and a copy of a library of hundreds of megabytes inside every user project.

The library is never put into a git repository either way.

## The release step

- At the release (`tools/release_capi.py` record, first, before the evidence commit and the tags): the frozen commit's
  `lean/` is written into the release directory's `lean4/` by `tools/ops/native_archive.py lean4 --commit <frozen>
  --version <version> --out <dir>`: the COMMITTED tree (no `.lake`, nothing untracked), without the forms test
  (`StubForms.lean`, `StubFormsTyped.lean`: run in this repository over the stand-in library) and the install-check
  program (`install_check/`), with `LICENSE`, `NOTICE` and `CITATION.cff` at its top. Refused: a required file missing
  (the generated header included), a `lake-manifest.json` with dependencies, a generated `packageVersion` other than
  the release's.
- The orchestrator, after `--publish pypi` passed (pushing is its act, never the tool's):
  1. Once ever, with Andrew's word: create the public repository `github.com/mojolearn/mojolearn-lean4` (not a fork),
     its description "Mojolearn for Lean 4".
  2. Each release: clone it; replace every tracked file with the release directory's `lean4/` (`git rm -rq .` then
     copy the directory in); `git add -A`; commit "mojolearn <version>"; tag `v<version>`; push the branch and the tag.
     Nothing in it is edited by hand. A tag is never moved: a fix is a new release.
- (a) needs nothing more: the release already tags `v<version>` on the frozen commit of mojolearn/mojolearn.

## The checks

- Install check (`tools/ops/install_checks.sh lean`, at the release, in the Linux build job; on the laptop the same
  command over the Apple archive, when the orchestrator runs it): `native_archive.py lean4` of the commit, made a git repository of the run and tagged `v<version>`; a fresh Lake
  project outside the checkout that requires it by that tag through a `file://` URL (no network); the release's core
  archive unpacked into a directory of the user's own and named by `MOJOLEARN_LIB_DIR` at build time only; the program
  (`lean/install_check/Main.lean`: one KMeans fit and predict) run with no variable and no library path; green only
  when it loaded the library from that directory. It writes neither the Homebrew prefix nor `/opt/mojolearn`, so it
  takes no lock. Red when `lake` is absent. It downloads the Lean 4 toolchain through elan when absent.
- Forms test (`bash tools/ops/adapter_forms.sh lean`, unchanged): it needs `lean/c/mojolearn_core.h` generated
  (`python3 tools/ops/gen_adapters.py --lang lean`) and `MOJOLEARN_LIB_DIR` exported to the stand-in library when it
  builds, which the script already does.
