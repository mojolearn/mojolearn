//go:build !mojolearn_env

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// WHERE A PLAIN `go build` FINDS THE CORE LIBRARY (hand-written). `go get github.com/mojolearn/mojolearn/go/mojolearn`
// fetches Go source only; the header (mojolearn_core.h) is read when the package is compiled and the library
// (libmojolearn_core) is linked into the program, through cgo. With nothing set, the package looks in this order:
//
//  1. the Homebrew formula (`brew install mojolearn/tap/mojolearn`, keg-only: packaging/homebrew/mojolearn.rb.in) at
//     Homebrew's default prefix: /opt/homebrew/opt/mojolearn on macOS, /home/linuxbrew/.linuxbrew/opt/mojolearn on Linux;
//  2. /opt/mojolearn: the release's native archive (mojolearn-<version>-<platform>.tar.gz) unpacked there with its top
//     directory stripped (include/ and lib/ directly under /opt/mojolearn);
//
// and links the CPU library, mojolearn_core (cgo runs no program, so the GPU library choice, lib/mojolearn_select,
// is made by mojolearn_env.sh, below, with no variable needed). Each directory is also written into the program as
// an rpath, so the program finds the library at run time with no DYLD_LIBRARY_PATH or LD_LIBRARY_PATH; the library
// finds the runtime libraries beside it by itself (RUNPATH $ORIGIN on Linux, LC_RPATH @loader_path on macOS: tools/ops/capi_wheel.py
// relocate).
//
// THE EXPLICIT OVERRIDE comes first, for development builds, a Homebrew at another prefix, an archive unpacked
// elsewhere or a GPU library: mojolearn_env.sh builds CGO_CFLAGS and CGO_LDFLAGS from the MOJOLEARN_* variables (or
// asks `brew --prefix mojolearn`) and adds the build tag mojolearn_env to GOFLAGS, which leaves this file out, so the
// library it names is the only one linked. (The go command puts CGO_CFLAGS and CGO_LDFLAGS before a package's #cgo
// flags, so a directory given there is searched first even without the tag; the tag also keeps a second library name
// out of the link.) None found: the header check in runtime.go stops the build naming the three places.
//
// cgo cannot run a command or read a variable in a #cgo line, so a Homebrew at another prefix is reached through
// mojolearn_env.sh. A directory that does not exist costs nothing at run time; on macOS the linker prints a warning
// for the one of the two -L directories that is absent (GNU ld and lld on Linux print nothing).
//
// ONLY THE PLATFORMS THE LIBRARY IS BUILT FOR: the release's native archives and the formula exist for macOS on Apple
// silicon (darwin/arm64, Homebrew's prefix /opt/homebrew) and Linux on x86-64 (linux/amd64, Homebrew's prefix
// /home/linuxbrew/.linuxbrew) only (tools/ops/capi_wheel.py PLATFORM_TAG), so every line below names its GOOS,GOARCH
// and nothing is linked elsewhere. On any other platform the header check in runtime.go stops the build with one
// sentence saying so, and without cgo cgo_required.go does.
//
// Cost (Care): none per call; these are build flags.

package mojolearn

/*
#cgo darwin,arm64 CFLAGS: -I/opt/homebrew/opt/mojolearn/include -I/opt/mojolearn/include
#cgo darwin,arm64 LDFLAGS: -L/opt/homebrew/opt/mojolearn/lib -Wl,-rpath,/opt/homebrew/opt/mojolearn/lib
#cgo darwin,arm64 LDFLAGS: -L/opt/mojolearn/lib -Wl,-rpath,/opt/mojolearn/lib -lmojolearn_core
#cgo linux,amd64 CFLAGS: -I/home/linuxbrew/.linuxbrew/opt/mojolearn/include -I/opt/mojolearn/include
#cgo linux,amd64 LDFLAGS: -L/home/linuxbrew/.linuxbrew/opt/mojolearn/lib -Wl,-rpath,/home/linuxbrew/.linuxbrew/opt/mojolearn/lib
#cgo linux,amd64 LDFLAGS: -L/opt/mojolearn/lib -Wl,-rpath,/opt/mojolearn/lib -lmojolearn_core
*/
import "C"
