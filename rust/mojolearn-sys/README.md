# mojolearn-sys

Mojolearn natively supports Rust. This crate exposes the raw C interface of `libmojolearn_core`, with every function of `mojolearn_core.h` as an
`extern "C"` declaration and every `#define` of `mojolearn_core.h` and `mojolearn_estimators.h` as a constant, with the
header's comments as their docs. The declarations are generated from the header; nothing is generated or downloaded
when the crate builds. Calling them is `unsafe`. Use the [`mojolearn`](https://crates.io/crates/mojolearn) crate,
which keeps the header's rules for you.

In `identical` mode Mojolearn returns the same bits on Apple M-series, NVIDIA and AMD GPUs and on Arm and x86-64
CPUs.

## The library

The library is not in the crate (it is per platform). Install it first, one of:

```sh
brew install mojolearn/tap/mojolearn                      # macOS (Apple silicon) and Linux (x86-64)
```

or the release's native archive for your platform (`mojolearn-<version>-<platform>.tar.gz`, a file of the GitHub
release) unpacked into `/opt/mojolearn`:

```sh
sudo mkdir -p /opt/mojolearn
sudo tar -xzf mojolearn-<version>-<platform>.tar.gz -C /opt/mojolearn --strip-components=1
```

`build.rs` looks, in order, in `MOJOLEARN_LIB_DIR` (the directory of `libmojolearn_core`, for an archive unpacked
anywhere else: its `lib/`), in the Homebrew formula (`brew --prefix mojolearn`), then in `/opt/mojolearn/lib`. When
none has the library the build stops with one message naming these three ways. Optional variables:
`MOJOLEARN_RUNTIME_LIB_DIR` (the Mojo runtime libraries the core library loads; default `MOJOLEARN_LIB_DIR`, where the
archive and the formula keep them) and `MOJOLEARN_LIB_NAME` (`mojolearn_core`, the CPU, or
`mojolearn_core_<target>_<identical|fast>` for a GPU library). With no name, the library is the one the directory's
`mojolearn_select` program chooses (the archive and the formula carry it): the `identical` library of the GPU present
on the building machine when its vendor archive is unpacked into the same directory, else the CPU library. The choice
is made when the crate is built: a crate built on a machine with no GPU links the CPU library. An AMD library is linked
only when named (`MOJOLEARN_LIB_NAME=mojolearn_core_gfx942_identical`, and the program started with
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824`); with no name an AMD machine links the CPU library, with a
cargo warning. When the choice program is absent or fails, the build links the CPU library with a cargo warning; a
named library that is not installed stops the build.

The crate's version is the library's version; use the library of the same release.

Licensed under the Apache License, Version 2.0 (`LICENSE`; `NOTICE`).
