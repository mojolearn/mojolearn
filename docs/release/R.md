# The R package on CRAN and on R-universe

The R package `mojolearn` (`r/mojolearn`) is one source package for both channels. It holds R code, documentation and
one generated C file; it compiles with R's own toolchain and links no Mojolearn library. The Mojolearn library
(compiled Mojo, far larger than CRAN allows a package to be) is installed after the package, by the user:
`mojolearn::install_mojolearn()` downloads the release's native archive of the same version over https, checks its
SHA-256 against the package's record, and unpacks it into `tools::R_user_dir("mojolearn", "data")`. A Homebrew
installation or a directory named by `MOJOLEARN_LIB_DIR` (or the option `mojolearn.lib_dir`) is used as it is. Nothing
is downloaded when the package is installed or loaded. Without the library the package loads, `mojolearn_available()`
is FALSE, and every model function stops with one sentence saying how to install it. Nothing has been submitted to
CRAN or set up on R-universe: both wait for Andrew's word.

## How the package reaches the library

- `R/library.R` (hand-written): at load, the option `mojolearn.lib_dir`, else `MOJOLEARN_LIB_DIR`, else
  `R_user_dir("mojolearn", "data")/<version>/lib`, else a Homebrew keg (`HOMEBREW_PREFIX`, `/opt/homebrew`,
  `/usr/local`, `/home/linuxbrew/.linuxbrew`). The two Mojo runtime libraries are opened first by full path, then the
  selector (`libmojolearn_select`, `adapters/select/mojolearn_select.c`: an explicit `MOJOLEARN_LIB_NAME`, else the
  GPU library of a device that is present, else the CPU library), then the chosen library, all with `dyn.load`.
  `getNativeSymbolInfo` finds the address of each core function the C file calls, and `ml_bind` stores them once in
  the C file's table, which checks the library's C API version and schema hash once, there (a library of another
  version is not bound: the table goes back to its stand-ins and the reason is kept); `ml_abi_check` then compares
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
- `R/native_archives.R` is the package's record of the release's archives: the file and SHA-256 of each platform's
  core archive (`linux-x86_64`, `macos-arm64`) and of the GPU archives (`nvidia-linux-x86_64`, `amd-linux-x86_64`),
  and where they are downloaded from. It is empty in a development checkout (`install_mojolearn()` then says to use
  `MOJOLEARN_LIB_DIR`) and written at the release by `tools/ops/native_archive.py r`.

## The alternatives not taken

- Linking the library at installation (the package's design until 2026-12-15: `configure` with three
  `MOJOLEARN_*` variables, `-lmojolearn_core`): fails on CRAN's machines, which have no library, so the package would
  not install there, nor on Windows.
- The library inside the source tarball: "Source packages may not contain any form of binary executable code", and it
  is far over the 10 MB a tarball should not exceed.
- A download in `configure` (at installation): CRAN allows it "only as a last resort and with the agreement of the
  CRAN team", it fails on machines without network and on Windows, and it downloads without the user asking.
- The chosen design may still draw that same sentence from a reviewer, because `install_mojolearn()` downloads
  compiled code; `r/mojolearn/cran-comments.md` explains it and asks for the team's agreement.

## The release steps (orchestrator; after the native archives exist, before the tag is final)

The release tool does these (docs/RELEASE_CHECKLIST.md "Sealed artifacts, then channels"): right after the candidate
is sealed it writes `r/mojolearn/R/native_archives.R` into the records commit, the tag `v<version>` goes on that
commit, and with `--channels r` the tail sets R-universe's `packages.json` to the tag, builds the tarball from the
tag, runs `R CMD check --as-cran` and puts the tarball and the check's log on the release `cran-<version>`. The CRAN
form stays Andrew's. The steps below say what each of those does.

1. Write the record from the release's archives, with the address they are published at (the release's GitHub
   download directory, the same one the Homebrew formula names; see docs/release/HOMEBREW.md):

       python3 tools/ops/native_archive.py r --native <release>/native/linux --native <release>/native/macos \
           --url-base https://github.com/mojolearn/mojolearn/releases/download/<tag>/

   Commit `r/mojolearn/R/native_archives.R` ("R: the record of the <v> native archives"). The install check of R
   writes the same file into its own copy with the archives' directory as the address, so it checks the same code
   path before the record is committed.
2. The install check (`tools/ops/install_checks.sh`, unit `r`, in the Linux release build) builds the tarball
   (`R CMD build`), runs `R CMD check --as-cran` on it with no library and no network
   (`_R_CHECK_CRAN_INCOMING_REMOTE_=false`, `_R_CHECK_SYSTEM_CLOCK_=false`, `_R_CHECK_FUTURE_FILE_TIMESTAMPS_=false`,
   `--no-manual`, Suggests not forced), requires zero ERROR and zero
   WARNING and prints every NOTE (the whole log: `logs/r-00check.log`), then installs the tarball with no
   `MOJOLEARN_*` variable and runs `r/install_check/install_check.R`: `install_mojolearn(from = file://<archives>)`
   into a fresh user data directory (SHA-256 checked), one fit and one predict.
3. The tarball to submit is made from the release commit (with the record of step 1):

       R CMD build --no-build-vignettes r/mojolearn          # -> mojolearn_<v>.tar.gz
       R CMD check --as-cran mojolearn_<v>.tar.gz           # with R-devel, on a machine with network and LaTeX

   CRAN asks that the check be run with the current R-devel on the tarball that is uploaded. The release box's check
   (step 2) runs the installed R, without the PDF manual and without the network checks; the last check before
   upload is this one, by Andrew or on win-builder / R-hub (`rhub::rhub_check()`), and its NOTEs are answered in
   `r/mojolearn/cran-comments.md`.

## Submitting to CRAN (Andrew; nothing is submitted without his word)

- The form: https://CRAN.R-project.org/submit.html. Upload `mojolearn_<v>.tar.gz`, give the maintainer's name and
  email as in DESCRIPTION (Andrew Hendel, ajhendel@mojolearn.org), paste `r/mojolearn/cran-comments.md` into the
  comments box.
- CRAN sends a confirmation email to the maintainer's address; the submission goes ahead only after the link in it is
  clicked. Then the automatic incoming checks run (Debian and Windows), and a person reviews a first submission.
- An update later: the same form, a higher version, `cran-comments.md` saying what changed.

## Expected reviewer questions (and the answers in cran-comments.md)

| question | answer |
|---|---|
| "Only as a last resort and with the agreement of the CRAN team should a package download pre-compiled software." Why does `install_mojolearn()` download a library? | The library is compiled Mojo; R's toolchain cannot build it, and it is far over 10 MB. Nothing is downloaded at installation or at load. The download is one explicit function the user calls; it asks first (in a non-interactive session it refuses unless called with `ask = FALSE`), takes the fixed version equal to the package's, over https, checks the SHA-256 recorded in the package before unpacking, refuses an archive member with an absolute path or a `..` part, and writes only under `tools::R_user_dir("mojolearn", "data")`, keeping one version; `uninstall_mojolearn()` removes it. This is the design of torch (`install_torch()`) and tensorflow. We ask for the team's agreement in the comments. |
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
  subdir `r/mojolearn`, branch the release tag. At each release its `branch` is set to the release's tag (the commit
  that carries the record of step 1).
- At the release, with Andrew's word: the orchestrator creates the repository `mojolearn/mojolearn.r-universe.dev`
  with that `packages.json` as its only file, and Andrew installs the R-universe GitHub app on the `mojolearn`
  account. R-universe then builds the package itself; the build needs no Mojolearn library (the package compiles
  without it). Users install with
  `install.packages("mojolearn", repos = c("https://mojolearn.r-universe.dev", "https://cloud.r-project.org"))`,
  then call `mojolearn::install_mojolearn()` as CRAN users do.
- The same source package serves CRAN and R-universe: nothing differs between them.
