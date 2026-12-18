# The Go module: `go get github.com/mojolearn/mojolearn/go/mojolearn`

The Go adapter is the module `github.com/mojolearn/mojolearn/go/mojolearn` (`go/mojolearn/go.mod`, `go 1.21`), the
directory `go/mojolearn` of the repository `github.com/mojolearn/mojolearn`. Programs import it as

    import "github.com/mojolearn/mojolearn/go/mojolearn"

and call it as `mojolearn` (the package name). Release `X.Y.Z` is module version `vX.Y.Z`, the repository tag
`go/mojolearn/vX.Y.Z`:

    go get github.com/mojolearn/mojolearn/go/mojolearn@vX.Y.Z

## What `go get` does

The module path is the repository's own GitHub path (Andrew, 2026-12-18: one path, no vanity domain, no alias, no
redirect). The go command knows github.com's form (`github.com/<owner>/<repository>` is the repository's root), so it
needs no discovery page: it asks the Go module proxy (proxy.golang.org) by default, or with `GOPROXY=direct` clones
`https://github.com/mojolearn/mojolearn` itself. No `?go-get=1` request is made and no page on mojolearn.org is
involved. The rest of the path, `go/mojolearn`, is the module's subdirectory of the repository, so its versions are
the tags `go/mojolearn/v...` (the go command's rule for a module in a subdirectory). Every module-aware Go reads this
form, `go 1.21` included. pkg.go.dev builds the documentation's source links from the github.com path.

`go get` of a package path not yet in `go.mod` also tries the shorter module paths, which are the same repository:
`github.com/mojolearn/mojolearn/go` is no module (no `go.mod` in `go/`, no `go/v...` tag);
`github.com/mojolearn/mojolearn` is the repository's root, which the go command takes as a module without a `go.mod`
at the root tag `v<version>` (or a pseudo-version), and which does not hold the package (a directory with its own
`go.mod` belongs to that module only). The longest path that holds the package wins and the shorter ones' answers are
passed over. The Go module proxy does the same lookups, so a fetch of the module at `vX.Y.Z` can also make the proxy
keep the root at `vX.Y.Z` (the public repository's files, if under the proxy's 500 MB): harmless, and nothing imports
it.

## Tags and what is cached for ever

- `tools/release_capi.py` step `record` (after `--publish pypi` passed) tags the frozen commit `v<version>` and
  `go/mojolearn/v<semver>` and pushes both (`go_module_tag`: `0.9.1` -> `go/mojolearn/v0.9.1`, a pre-release `0.9.2rc1`
  -> `go/mojolearn/v0.9.2-rc.1`; `go get` takes a pre-release only when it is named).
- v0 and v1 need no suffix. A v2 needs the module path `github.com/mojolearn/mojolearn/go/mojolearn/v2` in `go.mod`;
  `freeze-version` refuses a version 2 or later before anything is built.
- The first fetch of a version by anyone makes the Go module proxy (proxy.golang.org) keep that version's zip and
  `go.mod`, and the checksum database (sum.golang.org) record their hashes, for ever. A tag is never moved, deleted
  or reused: a deleted tag is still served, and a moved one fails every user's checksum. A bad version is fixed by a
  new version (with a `retract` line in its `go.mod`). The repository is public, so neither `GOPRIVATE` nor
  `GONOSUMDB` is needed by a user.
- The module zip holds the committed files of `go/mojolearn` at that commit: the Go files (the generated ones keep
  their `Code generated ... DO NOT EDIT.` line), `go.mod`, `README.md`, `mojolearn_env.sh`, and `LICENSE` and `NOTICE`
  (the repository's own bytes; pkg.go.dev shows documentation only for a module with a recognised licence in it).
  The module has no dependency and no `go.sum`.

## The native library

`go get` fetches Go source only (since Go 1.18 it builds nothing, so it needs no library). The package uses cgo by
design: `runtime.go` calls the C functions directly and takes its Go constants from the header, so it compiles
against `mojolearn_core.h` and links `libmojolearn_core` when the program is built (`go build`, `go vet` and `go test`
need both; pkg.go.dev renders the documentation from the source without building). With nothing set
(`go/mojolearn/runtime_library.go`, lines for darwin/arm64 and linux/amd64 only, the platforms the library is built
for) it looks in the Homebrew formula at Homebrew's default prefix (`/opt/homebrew/opt/mojolearn`,
`/home/linuxbrew/.linuxbrew/opt/mojolearn`), then in `/opt/mojolearn` (the native archive unpacked there with
`--strip-components=1`; root), links the CPU library and writes both as rpaths. The explicit override is
`mojolearn_env.sh`: the `MOJOLEARN_*` variables (the archive in a directory of one's own: `MOJOLEARN_LIB_DIR` alone,
no root), a Homebrew at another prefix, a GPU library (chosen with no variable by `lib/mojolearn_select`, which the
archive and the formula carry: the present GPU's `identical` library when its vendor archive is unpacked beside the
core one, at build time on the building machine, NVIDIA and AMD alike; `MOJOLEARN_LIB_NAME` wins); it sets the flags and the build tag
`mojolearn_env` that leaves the defaults out, so one library is linked. None found: the build stops at the header
check naming the places; on another platform the same check says the library is not built for it; without cgo
`cgo_required.go` says so. No `mojolearn.pc` is shipped: the package names its default
places itself, and a `#cgo pkg-config:` line would make pkg-config and a `PKG_CONFIG_PATH` (a keg-only formula's
`.pc` is not on pkg-config's default path) a requirement of every build.

## The install check

The `go` unit of `tools/ops/install_checks.sh` (in the release's Linux build): a fresh module outside the repository
that requires `github.com/mojolearn/mojolearn/go/mojolearn` at the release's version, served from a module proxy
directory built from the commit (`GOPROXY=file://`: `@v/list`, `.info`, `.mod`, and the zip from `git archive` of
`go/mojolearn`, the files the proxy serves for the tag), with a fresh module cache, no `replace`, no network (never
the real GitHub or proxy), no checksum database for this module (`GONOSUMDB`); the release's core archive unpacked
into `/opt/mojolearn` (refused if another install is there or a Homebrew one would be found first; removed after);
built and run with no `MOJOLEARN_*`, `CGO_*` or library path variable: one fit and one predict. Red when go is
absent. The go and brew units take turns (`homebrew_prefix_lock`): the brew unit's keg at Homebrew's default prefix
would otherwise be found first during the go build. (The brew unit runs only on macOS arm64, docs/release/HOMEBREW.md;
the lock matters where both are run on one Mac, e.g. `install_checks.sh go,brew` on the laptop.)

## The release step (orchestrator, in order)

1. Once, before the first release that carries the module: the repository `github.com/mojolearn/mojolearn` is public
   (the go command and the proxy clone it). Nothing on mojolearn.org is needed.
2. The release run's `record` step makes and pushes the tag `go/mojolearn/v<semver>` with `v<version>` on the frozen
   commit. Nothing else is done by hand.
3. The proof, from a clean module cache, outside any module:

       export GOMODCACHE="$(mktemp -d)" GOFLAGS=-modcacherw
       go list -m github.com/mojolearn/mojolearn/go/mojolearn@vX.Y.Z                  # through proxy.golang.org
       GOPROXY=direct go list -m github.com/mojolearn/mojolearn/go/mojolearn@vX.Y.Z   # from GitHub and the tag

   Each prints `github.com/mojolearn/mojolearn/go/mojolearn vX.Y.Z`. The first fetch also makes the version appear on
   pkg.go.dev, at `https://pkg.go.dev/github.com/mojolearn/mojolearn/go/mojolearn`.
