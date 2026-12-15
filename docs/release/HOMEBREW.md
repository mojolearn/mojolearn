# The Homebrew tap: `brew install mojolearn/tap/mojolearn`

Homebrew users get Mojolearn's C library and its headers, for C, C++, Rust, Go, Julia, R, Lean and Mojo without Python.
Python users keep `pip install mojolearn`. In `identical` mode Mojolearn returns the same bits on Apple M-series, NVIDIA
and AMD GPUs and on Arm and x86-64 CPUs.

## What the release makes (no step of its own)

| file | made by | where |
|---|---|---|
| `mojolearn-<v>-manylinux_<glibc>_x86_64.tar.gz`, `mojolearn-nvidia-<v>-...`, `mojolearn-amd-<v>-...` | the Linux release build job, from its green wheels (`tools/ops/capi_release_build_job.sh`, CAPI_NATIVE; `tools/ops/capi_wheel.py archive`) | the job's `native/`; `tools/release_capi.py` build-linux keeps them in `native/linux/` |
| `mojolearn-<v>-macosx_<floor>_arm64.tar.gz` | build-macos, from the macOS wheel it packed (`capi_wheel.py archive`) | `native/macos/` |
| `NATIVE-SHA256SUMS`, `mojolearn.rb` | the candidate step (`capi_wheel.py formula`, its URLs the candidate prerelease's downloads) | the release directory (`homebrew/Formula/mojolearn.rb`) and the candidate prerelease `release-candidate-<v>-<commit12>` beside the wheels |

Each archive is the wheel's `mojolearn/lib/` byte for byte (the library, its family units, the Mojo runtime libraries,
`libMojolearnMath`, `libmojolearn_select`, `columns.json`, `units.json`) under `mojolearn-<v>/lib/`, with the commit's
headers under `include/` (core archive only), the licence, `VERSION` and `SHA256SUMS`. A vendor archive (NVIDIA, AMD)
has its libraries only and unpacks over the core one into the same `lib/`; the library choice
(`adapters/select/mojolearn_select.c`) reads `lib/columns.json` and takes a listed GPU library only when its file is
there. The libraries load from wherever `lib/` is moved: Linux RUNPATH `$ORIGIN`; macOS LC_RPATH `@loader_path` and
install name `@rpath/<file>`, set by `capi_wheel.py pack` in the bytes the wheel ships too.

The formula (`packaging/homebrew/mojolearn.rb.in`) installs the core archive only: on macOS arm64 the CPU and Metal
libraries, on Linux x86-64 the CPU library. It is keg-only (the library loads its units and runtime from its own
directory). Its test compiles a C program against the installed header, links the library and checks its C interface
version, its version and its verify test count.

The install check `brew` (`tools/ops/install_checks.sh`, in the release's Linux build with the languages) generates
the formula for the local archive (a `file://` URL), taps it from a local git directory, runs `brew install` and
`brew test`, and writes the `install brew` row the publish gate requires.

## The release step (orchestrator, once, after `--publish pypi` passed)

1. Once ever: create the public repository `github.com/mojolearn/homebrew-tap` with `packaging/homebrew/README.md` as
   its README.
2. Each release: copy the release directory's `homebrew/Formula/mojolearn.rb` (also on the candidate as
   `mojolearn.rb`) to the tap's `Formula/mojolearn.rb`, commit "mojolearn <v>", tag `v<v>`, push.
3. Nothing else lives in the tap. Its URLs point at the candidate prerelease of `mojolearn/mojolearn`, which stays
   public with its assets.

## Homebrew rules relied on (from memory; marked where not checked)

- A formula is a Ruby class named after the file (`Mojolearn` for `mojolearn.rb`) with `desc`, `homepage`, `url`,
  `sha256`, `license`, an `install` method and a `test do` block; `desc` does not start with an article or the name.
- `on_macos` / `on_linux` may hold `url`, `sha256` and `depends_on`; `depends_on arch:` and `depends_on macos:` refuse
  another platform with Homebrew's own sentence. `bottle :unneeded` is removed and not used.
- `keg_only "<reason>"`; a third-party tap installs with `brew install <user>/<tap>/<formula>` from the repository
  `<user>/homebrew-<tap>`; `brew tap <user>/<tap> <path>` taps a local git directory (not checked here).
- On install Homebrew rewrites the install names of the keg's macOS libraries to its own paths and re-signs them; the
  libraries are linked with `-headerpad_max_install_names` (`tools/ops/capi_build.sh`) so the longer names fit (not
  checked here). On Linux it may rewrite RUNPATH entries; `$ORIGIN` is kept (not checked here).
- `Pathname#sha256` and `ENV.cc` in a test are Homebrew's (not checked here).
- Homebrew refuses to run as root outside a container; the CPU box is a container (not checked here).
