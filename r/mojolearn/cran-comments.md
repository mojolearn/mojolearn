## Submission

This is a new submission of the R package 'mojolearn', the R interface to the 'Mojolearn' machine learning library.

## The native library, and why install_mojolearn() downloads it

The estimators run in the 'Mojolearn' library, which is compiled 'Mojo' code (Modular's language and compiler). R's
toolchain cannot build it, and the compiled library with its Mojo runtime is far larger than a CRAN package may be, so
the source package contains no library and no binary of any kind: it is R code, Rd files and one C file that calls the
library through function pointers. The package installs, loads and passes its checks without the library; until the
library is present, mojolearn_available() is FALSE and every model function stops with one sentence saying how to
install it.

The library is obtained after installation by an explicit function the user calls, install_mojolearn(), in the way
'torch' (install_torch()) and 'tensorflow' obtain theirs. Nothing is downloaded when the package is installed or
loaded. install_mojolearn() asks for confirmation (in a non-interactive session it refuses unless called with
ask = FALSE, an explicit yes) and writes only under tools::R_user_dir("mojolearn", "data"), keeping one version (it
removes the libraries of other versions there); uninstall_mojolearn() removes the directory.

Which library it downloads follows the 'torch' pattern: the package does not carry the checksum of one library
build. It states what it works with, the C interface version and the estimator schema it was generated from, and a
library is loaded only when it answers the same two numbers. Each 'Mojolearn' release publishes a small manifest
with those two numbers and the SHA-256 of each of its archives. install_mojolearn() reads the manifest over https and
installs the newest release that matches the package (never a release the package cannot load; when the newest
release does not match, it installs the newest that does and says so), or the one fixed release the user names
(install_mojolearn(version = "0.9.2")). The SHA-256 of every archive is checked against the manifest before anything
is unpacked, and an archive member with an absolute path or a `..` part is refused. This check trusts the https
connection to GitHub and the manifest the release published; a user who wants to trust neither passes the checksums
(install_mojolearn(sha256 = ...)), and the release must match them. The reason for this design: a library release
that does not change the R interface then needs no new submission of this package.

We understand that "only as a last resort and with the agreement of the
CRAN team should a package download pre-compiled software": we ask for that agreement for this design, and will change
it if the team prefers another.

## Test environments

- Linux x86-64, the R installed on the release build machine: R CMD check --as-cran on the built tarball, without the
  library and without network checks (_R_CHECK_CRAN_INCOMING_REMOTE_=false, --no-manual); then the tarball installed,
  install_mojolearn() run against the release's manifest and archive, one fit and one predict.
- Before upload (to be filled in): R-devel with network and LaTeX (win-builder or R-hub; Linux, macOS arm64, Windows).

## R CMD check results

0 errors | 0 warnings | N notes (to be filled in from the last check before upload)

Notes we expect, and why:

- "New submission".
- Possibly "installed size is ... Mb" (help, R, libs): the package documents about 1,276 functions (one help page per
  estimator and function, generated from the library's schema), so the help and R directories are larger than usual.
  The source tarball is about 1 to 2 MB.
- Possibly "Packages suggested but not available for checking" on a machine without Bioconductor:
  'SingleCellExperiment', 'SummarizedExperiment' and 'S4Vectors' are Bioconductor packages, used only by the optional
  single-cell helpers and only when installed (requireNamespace).
- Possibly misspelled words in DESCRIPTION: GPUs, CPUs, M-series, Arm, NVIDIA, AMD, Bioconductor (all correct).

## Examples and tests

Examples that need the library run inside if (mojolearn_available()); examples that need nothing (each function's
arguments, the module listings) run everywhere. The tests check that the package loads and refuses cleanly without the
library, and fit one model where it is installed. Under R CMD check the library is held to two threads
(MOJOLEARN_CPU_THREADS=2, set when _R_CHECK_LIMIT_CORES_ or _R_CHECK_PACKAGE_NAME_ is set; every host split of the
library obeys it). Nothing writes outside tempdir() in examples or tests.

## Platforms

The library is built for Linux x86-64 and macOS arm64 (with NVIDIA and AMD GPU libraries on Linux). On Windows the
package installs and loads; mojolearn_available() is FALSE and every model function says the library is not built for
Windows.
