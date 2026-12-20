# The Homebrew tap: `brew install mojolearn/tap/mojolearn`

Homebrew users get Mojolearn's C library and its headers, for C, C++, Rust, Go, Julia, R, Lean 4 and Mojo without Python.
Python users keep `pip install mojolearn`. In `identical` mode Mojolearn returns the same bits on Apple M-series, NVIDIA
and AMD GPUs and on Arm and x86-64 CPUs.

## What the release makes (no step of its own)

| file | made by | where |
|---|---|---|
| `mojolearn-<v>-manylinux_<glibc>_x86_64.tar.gz`, `mojolearn-nvidia-<v>-...`, `mojolearn-amd-<v>-...` | the Linux release build job, from its green wheels (`tools/ops/capi_release_build_job.sh`, CAPI_NATIVE; `tools/ops/native_archive.py archive`) | the job's `native/`; `tools/release_capi.py` build-linux keeps them in `native/linux/` |
| `mojolearn-<v>-macosx_<floor>_arm64.tar.gz` | build-macos, from the macOS wheel it packed (`native_archive.py archive`) | `native/macos/` |
| `NATIVE-SHA256SUMS`, `mojolearn.rb` | the candidate step generates the formula with the final download URLs | the release directory (`homebrew/Formula/mojolearn.rb`) and, after the gates, the immutable `release-candidate-<v>-<commit12>` beside the wheels |

Each archive is the wheel's `mojolearn/lib/` byte for byte (the library, its family units, the Mojo runtime libraries,
`libMojolearnMath`, `libmojolearn_select` and its program `mojolearn_select`, `columns.json`, `units.json`) under
`mojolearn-<v>/lib/`, the licence, `VERSION` and `SHA256SUMS`. The core archive also carries, from the commit, the C
headers under `include/`, the C++ adapter (header-only: `include/mojolearn/*.hpp`, and its CMake package under
`lib/cmake/mojolearn/`, so `find_package(mojolearn)` works with `CMAKE_PREFIX_PATH` at the unpacked archive or the keg:
`cpp/README.md`) and the Mojo API precompiled (`lib/mojo/mojo_api.mojoc`, `tools/ops/native_archive.py mojo`, imported
with `-I <prefix>/lib/mojo`: `src/mojo_api/LINKING.md`). A vendor archive (NVIDIA, AMD) has its libraries only and
unpacks over the core one into the same `lib/`; the library choice (`adapters/select/mojolearn_select.c`) reads
`lib/columns.json` and takes a listed GPU library only when its file is there. The adapters that open the core at run
time (Python, Julia, MATLAB, Lean 4, R) call `libmojolearn_select` each time a program starts; the ones that link it
when they are built (Go's `mojolearn_env.sh`, Rust's build script, the C++ package, a Mojo build) run `lib/mojolearn_select`
then, on the building machine: so unpacking the NVIDIA or AMD archive beside the core one is all a GPU needs, and a
program built where no GPU is present links the CPU library (the AMD library bounds MAX's device memory manager
itself at its first use, `src/core/process_setup.mojo`, so a linked program needs no variable). The libraries load from wherever `lib/` is moved: Linux RUNPATH `$ORIGIN`; macOS LC_RPATH `@loader_path` and
install name `@rpath/<file>`, set by `tools/ops/capi_wheel.py pack` in the bytes the wheel ships too (then re-signed).

`tools/ops/native_archive.py` is a file of its own because `tools/ops/capi_wheel.py` is an input of every verify key
(`tools/ops/capi_split.py` KEY_BUILD, for `relocate`): an edit of the formula or of the archive layout changes no
shipped byte and re-verifies nothing. (The selector's program is in the wheel, not added by the archive tool, so that
the archive's `lib/` stays the wheel's bytes: that one change is `capi_wheel.py`'s.) The Mojo package is the one
member the archive tool builds itself: `native_archive.py mojo`, run by the Linux release build job and by build-macos
before `archive --mojo-package`, one `mojo precompile` with the checkout's pinned Mojo.

The formula (`packaging/homebrew/mojolearn.rb.in`) installs the core archive only: on macOS arm64 the CPU and Metal
libraries, on Linux x86-64 the CPU library. It is keg-only (the library loads its units and runtime from its own
directory). Its test compiles a C program against the installed header, links the library and checks its C interface
version, its version and its verify test count.

The install check `brew` (`tools/ops/install_checks.sh`) runs on the Mac: `tools/release_capi.py` smoke-macos runs
`install_checks.sh brew` over `dist/macos` and `native/macos` (the formula generated for the local archive, a `file://`
URL, tapped from a local git directory, `brew install`, `brew test`) and writes the brew row
(`tools/ops/verdict_table.py brew`); the publish gate wants it of the macOS wheels. The Linux release build states brew
"not on this machine" (the box runs as root and has no Homebrew). The formula's Linux block is therefore not
install-checked by the release.

## The release step (the release tool, on the release machine, with `--channels homebrew`)

1. The tap is the public repository `github.com/mojolearn/homebrew-tap` (its README is `packaging/homebrew/README.md`).
2. Each release, once the tag `v<v>` exists, the release tool (`tools/release_tool/channels.py publish_homebrew`)
   clones the tap, copies the release directory's `homebrew/Formula/mojolearn.rb` (the sealed file, also on the
   candidate as `mojolearn.rb`) to the tap's `Formula/mojolearn.rb`, commits "mojolearn <v>", tags `v<v>`, pushes
   the branch and the tag together, and reads both back. It uses the machine's own GitHub login (git through
   `gh`'s credential helper): no token is stored as a secret, read or printed. A clone or a push is tried up to six
   times. Run again it finds the tag and pushes nothing; a tag `v<v>` with another formula stops it, because a tag
   is never moved. The readiness gate checks beforehand that the login may push to the tap. (The tail's `homebrew`
   job does the same push from GitHub only when a repository secret `HOMEBREW_TAP_TOKEN` exists; without it the job
   says so and ends green, and this step does the work.)
3. Nothing else lives in the tap. Its URLs point at the candidate prerelease of `mojolearn/mojolearn`, which stays
   public with its assets.

## Homebrew rules relied on (from memory; marked where not checked)

- A formula is a Ruby class named after the file (`Mojolearn` for `mojolearn.rb`) with `desc` (at most 80 characters,
  not starting with an article or the name), `homepage`, `url`, `sha256`, `license`, an `install` method and a
  `test do` block.
- `on_macos` / `on_linux` may hold `url`, `sha256` and `depends_on`; `depends_on arch:` and `depends_on macos:` refuse
  another platform with Homebrew's own sentence. `bottle :unneeded` is removed and not used.
- `keg_only "<reason>"`; a third-party tap installs with `brew install <user>/<tap>/<formula>` from the repository
  `<user>/homebrew-<tap>`; `brew tap <user>/<tap> <path>` taps a local git directory (not checked here).
- On install Homebrew changes the install name of every macOS library in the keg to its `opt` path and re-signs it on
  Apple silicon; load commands and rpaths that start with `@rpath`, `@loader_path` or `@executable_path` are left as
  they are. Every library we link has `-headerpad_max_install_names` (`tools/ops/capi_build.sh`, the selector and
  `tools/ops/host_math.py`); the Mojo runtime libraries are Modular's and keep their own header room (not checked
  here: the brew install check on the Mac is where a library without room would fail).
- On Linux Homebrew may rewrite RUNPATH entries of a keg's ELF files; `$ORIGIN` entries are kept (not checked here).
- A formula with no bottle installs as a build from source: macOS needs the Command Line Tools (its test compiles with
  `ENV.cc` anyway). `Pathname#sha256` and `ENV.cc` in a test are Homebrew's (not checked here).
- Homebrew refuses to run as root outside a container: the reason the Linux build does not run the brew unit.
