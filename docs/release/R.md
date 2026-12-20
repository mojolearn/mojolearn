# The R package on CRAN and on R-universe

The R package `mojolearn` (`r/mojolearn`) is one source package for both channels. It holds R code, documentation and
one generated C file; it compiles with R's own toolchain and links no Mojolearn library. The Mojolearn library
(compiled Mojo, far larger than CRAN allows a package to be) is installed after the package, by the user:
`mojolearn::install_mojolearn()` downloads a release's native archive over https, checks its SHA-256 against the
release's manifest, and unpacks it into `tools::R_user_dir("mojolearn", "data")`. A Homebrew installation or a
directory named by `MOJOLEARN_LIB_DIR` (or the option `mojolearn.lib_dir`) is used as it is. Nothing is downloaded
when the package is installed or loaded. Without the library the package loads, `mojolearn_available()` is FALSE, and
every model function stops with one sentence saying how to install it. Nothing has been submitted to CRAN: that
waits for Andrew's word.

## The package pins no library release

The R package follows the pattern of the R package `torch`: the package and the library it drives are two things with
two release rhythms, and the user fetches the library with one function after installing the package. (Andrew,
2026-12-19. Until then the package carried the SHA-256 of the archives of exactly its own version, in a file written
at every release, so every library release needed a new R package and a new CRAN submission.)

- **What the package works with.** A library whose C API version is the package's `.ml_abi_version` and whose
  estimator schema hash is its `.ml_schema_hash`: the two numbers the R wrappers and the C file were generated from
  (`src/capi/mojolearn_api.json`). The library answers the same two numbers when it is opened, and the C file binds
  no other library (`ml_bind`, `ml_abi_check`). That check is at load, for every way the library was found.
- **What `install_mojolearn()` installs.** By default the newest release the package works with. With
  `version = "0.9.2"`, that release, refused when the package does not work with it. A library the package cannot
  load is never installed. When the newest release has another C API version or schema, the newest release that
  matches is installed and one message says which release, why, and that a newer R package works with the newest
  library. When no release matches, it stops and says to update the R package.
- **Where it writes.** `tools::R_user_dir("mojolearn", "data")/<library version>/`, one version at a time (the
  others are removed); the package loads the library it finds there.

## The manifest

Each release publishes one small text file, `NATIVE-ARCHIVES.txt`, on its GitHub release `v<version>`:

    # release 0.9.3 c_api 15 schema 788968162977289930
    # earlier 0.9.2 c_api 15 schema 788968162977289930
    # archives https://github.com/mojolearn/mojolearn/releases/download/release-candidate-0.9.3-<commit12>/
    # platform linux-x86_64 mojolearn-0.9.3-manylinux_2_34_x86_64.tar.gz
    # platform macos-arm64 mojolearn-0.9.3-macosx_15_0_arm64.tar.gz
    # platform nvidia-linux-x86_64 mojolearn-nvidia-0.9.3-manylinux_2_34_x86_64.tar.gz
    <sha256>  mojolearn-0.9.3-manylinux_2_34_x86_64.tar.gz
    ...

- `release`: the release, its C API version and its schema hash. `earlier`: the same for each release before it that
  has a manifest. `archives`: where the files are (the sealed candidate release; the archives are not copied).
  `platform`: the archive of each platform. The last lines are the format of `sha256sum`, and `sha256sum -c` reads
  the file as it is (it skips the `#` lines).
- **One request finds the release.** The newest release's manifest is at a fixed address
  (`https://github.com/mojolearn/mojolearn/releases/latest/download/NATIVE-ARCHIVES.txt`), and its `release` and
  `earlier` lines list every release with its two numbers. A second request is made only when the newest matching
  release is an earlier one (its own manifest, for its files and hashes). `version =` reads that release's manifest
  directly.
- **Who writes it.** The record step of the release (`publication.release_manifest`,
  `tools/ops/native_archive.py manifest --sums`): from the sealed candidate's own `NATIVE-SHA256SUMS`, the
  candidate's download address, the frozen tree's C API version and schema hash, and the `earlier` lines taken from
  the manifest of the release that was the latest until then. It is attached to the release `v<version>` beside the
  MATLAB toolbox. The step then downloads it again and compares every archive it names with the sha256 GitHub itself
  holds for the candidate's file (`publication.manifest_published`); a difference stops the record step.
  The first release with a manifest starts the list: 0.9.1 has none, and the R package of 0.9.1 is the pinned one.

## What the download trusts

- **The default.** Every archive's SHA-256 is checked against the manifest before anything is unpacked. This
  protects against a damaged or cut-off download and against an archive that is not the one the release published.
  It trusts two things: the https connection to GitHub, and the manifest the release published there. Someone who
  could replace both the manifest and an archive on GitHub would not be caught.
- **The pinned form.** `install_mojolearn(sha256 = c("<archive file>" = "<hash>"))` (or unnamed, in the order core
  library, GPU library): the caller's own checksums. Every archive to install must have one; the release's manifest
  must agree with it before anything is downloaded, and the download is checked against it again. This trusts only
  where the caller got the checksums. It is the form the package had until 2026-12-19, moved from the package into
  the call.
- **Before unpacking, in both forms:** every archive member must be under `mojolearn-<version>/`, with no absolute
  path and no `..` part.
- **A mirror or a copy by hand.** `install_mojolearn(from = <https:// or file:// address, or a directory>)` reads one
  release's manifest and archives from one place. The same checks apply.

## CRAN's policy, point by point

- No download at installation or at load: only `install_mojolearn()` downloads, and only when the user calls it.
- Nothing is written outside the user data directory, and only after the user said yes (an interactive question, or
  `ask = FALSE`). The manifest and the archives are downloaded into the R session's temporary directory.
- Examples and tests run without the library: those that need it are inside `if (mojolearn_available())`.
- CRAN prefers a fixed version to "the latest". The package installs the newest release among those that answer its
  own C API version and schema, a set the package fixes, and `version =` names one release. `cran-comments.md` says
  this and asks for the team's agreement, as it does for the download itself.

## How the package reaches the library

- `R/library.R` (hand-written): at load, the option `mojolearn.lib_dir`, else `MOJOLEARN_LIB_DIR`, else the library
  under `R_user_dir("mojolearn", "data")`, else a Homebrew keg (`HOMEBREW_PREFIX`, `/opt/homebrew`, `/usr/local`,
  `/home/linuxbrew/.linuxbrew`). The two Mojo runtime libraries are opened first by full path, then the selector
  (`libmojolearn_select`, `adapters/select/mojolearn_select.c`: an explicit `MOJOLEARN_LIB_NAME`, else the GPU
  library of a device that is present, else the CPU library), then the chosen library, all with `dyn.load`.
  `getNativeSymbolInfo` finds the address of each core function the C file calls, and `ml_bind` stores them once in
  the C file's table, which checks the library's C API version and schema hash once, there (a library that does not
  match is not bound: the table goes back to its stand-ins and the reason is kept); `ml_abi_check` then compares
  the schema hash the R wrappers were generated from.
- The libraries are opened with `dyn.load`'s defaults (`local = TRUE`, `now = TRUE`), the flags every adapter uses,
  and never unloaded (no `.onUnload`): the Mojo runtime keeps worker threads in its library, and a model's finalizer
  calls the core at the next garbage collection.
- `src/mojolearn_glue.c` and `src/mojolearn_core_api.h` are generated (`tools/ops/gen_adapters.py --lang r`,
  `tools/ops/adapter_templates/r_glue.py` and `r_glue.c.in`): the header holds the core header's constants and types,
  with no function declaration; the glue calls every core function through a pointer of the table (a macro per
  function, so the template's calls stay written as calls). Until `ml_bind` sets them, each pointer is a stand-in
  that returns "refused" and gives the sentence `R/library.R` set. The cost is the same as a call into a linked
  library (an indirect call through one pointer; the addresses are looked up once, at load).
- Threads: under `R CMD check` (`_R_CHECK_LIMIT_CORES_`, which `--as-cran` sets, or `_R_CHECK_PACKAGE_NAME_`, which
  every `R CMD check` sets) the package sets `MOJOLEARN_CPU_THREADS=2` before it opens the library, unless the user
  set it. The core reads it once per process (`src/core/host_predict_threads.mojo`) and every host split goes through
  `src/core/host_parallel.mojo`, which caps it: no split of the host's work runs on more than two threads. What it
  does not hold: the Mojo runtime's own worker pool (sized by the runtime, not by this variable) exists once the
  runtime starts; its threads stay parked unless a split hands them work, so at most two work at once. The first
  check with the library installed shows it: R CMD check's "examples with CPU (user + system) or elapsed time"
  report must show CPU time at most about twice the elapsed time.

## The alternatives not taken

- Linking the library at installation (the package's design until 2026-12-15: `configure` with three
  `MOJOLEARN_*` variables, `-lmojolearn_core`): fails on CRAN's machines, which have no library, so the package would
  not install there, nor on Windows.
- The library inside the source tarball: "Source packages may not contain any form of binary executable code", and it
  is far over the 10 MB a tarball should not exceed.
- A download in `configure` (at installation): CRAN allows it "only as a last resort and with the agreement of the
  CRAN team", it fails on machines without network and on Windows, and it downloads without the user asking.
- The checksums of one release inside the package (the design until 2026-12-19): each library release then needed a
  new R package, a new R-universe build and a new CRAN submission, with nothing changed in the R interface.
- The chosen design may still draw that same sentence from a reviewer, because `install_mojolearn()` downloads
  compiled code; `r/mojolearn/cran-comments.md` explains it and asks for the team's agreement.

## When the R package is published

A Mojolearn release publishes a new R package only when `r/mojolearn` changed since the last R publication.

- **The rule** (`tools/ops/r_package.py`, one place): the last publication is the newest tag `cran-<x>` below the
  release's version (the tail puts each published tarball on the release `cran-<x>`). The package is unchanged when
  `git diff v<x> <release> -- r/mojolearn` changes only the two lines that repeat the version (`Version:` in
  DESCRIPTION, `.ml_package_version` in the generated R file). Anything else is a change; so is no earlier
  `cran-<x>` tag, or a comparison git cannot make.
- **Unchanged.** The readiness gate's row reads "R package unchanged since the CRAN version <x>: no submission
  needed". The branch R-universe builds stays where it is; no tarball is made. Users' packages go on working: their
  `install_mojolearn()` finds the new library by its manifest, when its schema is theirs.
- **Changed** (the estimator schema changed, so the generated wrappers changed; or the hand-written R code did). The
  row reads "changed since the CRAN version <x>: <files>". With `--channels r` the release fast-forwards the branch
  `r-package` (R-universe rebuilds from it), and the tail builds the tarball from the tag, runs
  `R CMD check --as-cran` and puts the tarball and the check's log on the release `cran-<version>`. The CRAN form
  stays Andrew's.
- The records commit holds no R file. It holds Julia's `Artifacts.toml`, which Julia's Pkg reads from the package's
  own commit (docs/release/JULIA.md).

## The install check and the tarball

1. The install check (`tools/ops/install_checks.sh`, unit `r`, in the Linux release build) builds the tarball of
   `r/mojolearn` as it is in the checkout (`R CMD build`), runs `R CMD check --as-cran` on it with no library and no
   network (`_R_CHECK_CRAN_INCOMING_REMOTE_=false`, `_R_CHECK_SYSTEM_CLOCK_=false`,
   `_R_CHECK_FUTURE_FILE_TIMESTAMPS_=false`, `--no-manual`, Suggests not forced), requires zero ERROR and zero
   WARNING and prints every NOTE (the whole log: `logs/r-00check.log`), then installs the tarball with no
   `MOJOLEARN_*` variable. It writes the release's manifest beside the release's archives in a directory of the run
   (`tools/ops/native_archive.py manifest --native`, the command the release publishes it with) and runs
   `r/install_check/install_check.R` with `from = file://<that directory>` into a fresh user data directory: three
   refusals first, each leaving nothing installed (a pinned sha256 the release does not match, a release named that
   is not the one there, a manifest of another schema), then the installation (the release matched to the package,
   every sha256 checked), one fit and one predict.
2. The published manifest is checked by the record step against the published archives' digests (above).
3. The tarball to submit is made from the release's tag:

       R CMD build --no-build-vignettes r/mojolearn          # -> mojolearn_<v>.tar.gz
       R CMD check --as-cran mojolearn_<v>.tar.gz           # with R-devel, on a machine with network and LaTeX

   CRAN asks that the check be run with the current R-devel on the tarball that is uploaded. The release box's check
   (step 1) runs the installed R, without the PDF manual and without the network checks; the last check before
   upload is this one, by Andrew or on win-builder / R-hub (`rhub::rhub_check()`), and its NOTEs are answered in
   `r/mojolearn/cran-comments.md`.

## Submitting to CRAN (Andrew; nothing is submitted without his word)

- The form: https://CRAN.R-project.org/submit.html. Upload `mojolearn_<v>.tar.gz`, give the maintainer's name and
  email as in DESCRIPTION, paste `r/mojolearn/cran-comments.md` into the comments box.
- CRAN sends a confirmation email to the maintainer's address; the submission goes ahead only after the link in it is
  clicked. Then the automatic incoming checks run (Debian and Windows), and a person reviews a first submission.
- An update later: the same form, a higher version, `cran-comments.md` saying what changed. It is needed only when
  the R package changed (above).

## Expected reviewer questions (and the answers in cran-comments.md)

| question | answer |
|---|---|
| "Only as a last resort and with the agreement of the CRAN team should a package download pre-compiled software." Why does `install_mojolearn()` download a library? | The library is compiled Mojo; R's toolchain cannot build it, and it is far over 10 MB. Nothing is downloaded at installation or at load. The download is one explicit function the user calls; it asks first (in a non-interactive session it refuses unless `ask = FALSE`), checks every archive's SHA-256 against the release's manifest before unpacking, and writes only under `R_user_dir`. It follows the pattern of `torch`. |
| Which version does it download? | The newest release whose C interface version and estimator schema are the package's, never one the package cannot load; `version =` names one fixed release; `sha256 =` pins the archives. |
| Examples are wrapped in `if (mojolearn_available())`. | They need the library, which CRAN's machines do not have; examples that need nothing (the arguments of each function, the module listings) run unconditionally. Where the library is installed they all run. |
| The package does nothing on CRAN's machines. | It installs, loads, documents and checks; its R code and C file are exercised up to the library boundary (the load-time search, the refusal). The library is checked by the release's own tests on Linux and macOS, NVIDIA and AMD. |
| Windows. | The package installs and loads on Windows; `mojolearn_available()` is FALSE and every model function says that the library is built for Linux x86-64 and macOS arm64 only. |
| Writing to the user's home. | Only `install_mojolearn()` writes, only into `tools::R_user_dir("mojolearn", "data")`, after asking (or with an explicit `ask = FALSE`); it removes the libraries of other versions; examples and tests write nothing. |
| Threads. | Under `R CMD check` the library is held to two working threads (`MOJOLEARN_CPU_THREADS=2`; every host split obeys it). |
| Package size, installed size NOTE. | About 1,276 help pages (one per estimator and function, generated from the library's schema); see `cran-comments.md` for the measured sizes. |

## R-universe (an additional channel; nothing is set up yet)

R-universe builds R packages from git and serves binaries for Windows, macOS and Linux
(https://docs.r-universe.dev/publish/set-up.html, read 2026-12-15): "Create a Git repository named (all lowercase)
<your-username>.r-universe.dev on your GitHub account, containing a packages.json file", a JSON array whose entries
have the required fields `package` and `url`, `subdir` when "the R package does not live in the root of the Git
repository", and `branch`, "any Git reference (either a branch or a tag)"; then "Install the R-universe GitHub app on
your account".

- `packaging/r-universe/packages.json` is that file for this repository: package `mojolearn`, the repository URL,
  subdir `r/mojolearn`, branch `r-package`. The registry repository `mojolearn/mojolearn.r-universe.dev` holds the
  same file. It is set once and never written by a release; no token or secret for it exists.
- **The branch `r-package`** of this repository is the R package as last published. A release whose R package
  changed fast-forwards it to the release's checks commit, the verified source (`channels.publish_r_branch`, at the
  end of the record; the pushed ref is read back). It is never forced. Why not `main`: between releases main's
  schema can be ahead of every published library, and an R package built from it would find no library to install.
  Why the checks commit and not the tag: the tag sits on the records commit, a side commit that the next release
  does not descend from, so a branch on it could not be fast-forwarded; `r/mojolearn` is the same on both.
- R-universe notices the branch move and rebuilds by itself (the build needs no Mojolearn library: the package
  compiles without it). The release's line says what R-universe serves at that moment, read from
  `https://mojolearn.r-universe.dev/api/packages/mojolearn`; the new build appears there later, on R-universe's
  schedule. Users install with
  `install.packages("mojolearn", repos = c("https://mojolearn.r-universe.dev", "https://cloud.r-project.org"))`,
  then call `mojolearn::install_mojolearn()` as CRAN users do.
- The same source package serves CRAN and R-universe: nothing differs between them.
