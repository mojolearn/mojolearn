# The Go module: `go get mojolearn.org/go/mojolearn`

The Go adapter is the module `mojolearn.org/go/mojolearn` (`go/mojolearn/go.mod`, `go 1.21`), the directory
`go/mojolearn` of `github.com/mojolearn/mojolearn`. Release `X.Y.Z` is module version `vX.Y.Z`, the repository tag
`go/mojolearn/vX.Y.Z`.

## Discovery (the site)

`go get` asks `https://mojolearn.org/go/mojolearn?go-get=1` for a `go-import` tag. Every page below answers

    <meta name="go-import" content="mojolearn.org git https://github.com/mojolearn/mojolearn">

The form: the import prefix `mojolearn.org` is the repository's root, so the module `mojolearn.org/go/mojolearn` is
the repository's subdirectory `go/mojolearn` and its versions are the tags `go/mojolearn/v...`. Every module-aware Go
reads this form, `go 1.21` included. The fourth `go-import` field (a subdirectory, so that the prefix could be the
module path itself) is new in Go 1.25, and older Go does not match a tag with four fields, so it is not used.
`go-source` is not added: the go command never reads it, and pkg.go.dev builds its source links from the `go-import`
repository URL when that is on github.com (from memory, not checked).

Because the prefix is shorter than the path asked, the go command also fetches `https://mojolearn.org/?go-get=1` and
requires the same tag there (the same three fields; the go command reads tags only before `<body>`). `go get` of a
path also tries the shorter module paths, which resolve to the same repository: `mojolearn.org/go` is no module (no
`go.mod` in `go/`, no `go/v...` tag); `mojolearn.org` is the repository's root, which the go command takes as a module
without a `go.mod` at the root tag `v<version>` (or a pseudo-version), and which does not hold the package (a
directory with its own `go.mod` belongs to that module only). The longest path that holds the package wins and the
shorter ones' answers are passed over. The Go module proxy does the same lookups, so a fetch of
`mojolearn.org/go/mojolearn@vX.Y.Z` can also make the proxy keep the root at `vX.Y.Z` (the public repository's files,
if under the proxy's 500 MB): harmless, and nothing imports it.

| request | page | made by |
|---|---|---|
| `https://mojolearn.org/?go-get=1` | the site's home page, the tag put into its `<head>` | `tools/publish_sites.sh` step `go-import` |
| `https://mojolearn.org/go?go-get=1` | `docs-site/mojolearn_org/go.html` served as `/go` | the same step copies it into the site |
| `https://mojolearn.org/go/mojolearn?go-get=1` | `docs-site/mojolearn_org/go/mojolearn.html` served as `/go/mojolearn` | the same |

The host: mojolearn.org is the Cloudflare Worker `mojolearn-org`, static assets from the mojolearn.org repository's
`dist/` (its `wrangler.jsonc`, `not_found_handling: 404-page`), built and deployed by `tools/publish_sites.sh`, the one
publish command, run only when Andrew says. A static host ignores the query `?go-get=1`: each path answers its page
with HTTP 200, and an unknown path the 404 page with status 404. The pages are `go.html` and `go/mojolearn.html`, not
`go/mojolearn/index.html`, because the assets' default HTML handling (auto-trailing-slash) answers `/go/mojolearn`
from `go/mojolearn.html` directly and would redirect it to `/go/mojolearn/` for an `index.html` (the go command
follows that redirect, so either works; from memory, checked by the curl lines below). The step refuses to replace a
page the mojolearn.org build already has and checks the tag, once, in the `<head>` of all three.

## Tags and what is cached for ever

- `tools/release_capi.py` step `record` (after `--publish pypi` passed) tags the frozen commit `v<version>` and
  `go/mojolearn/v<semver>` and pushes both (`go_module_tag`: `0.9.1` -> `go/mojolearn/v0.9.1`, a pre-release `0.9.2rc1`
  -> `go/mojolearn/v0.9.2-rc.1`; `go get` takes a pre-release only when it is named).
- v0 and v1 need no suffix. A v2 needs the module path `mojolearn.org/go/mojolearn/v2` in `go.mod`;
  `freeze-version` refuses a version 2 or later before anything is built.
- The first fetch of a version by anyone makes the Go module proxy (proxy.golang.org) keep that version's zip and
  `go.mod`, and the checksum database (sum.golang.org) record their hashes, for ever. A tag is never moved, deleted
  or reused: a deleted tag is still served, and a moved one fails every user's checksum. A bad version is fixed by a
  new version (with a `retract` line in its `go.mod`).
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
core one, at build time on the building machine; AMD only when named, since a linked program must start with
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE` set on AMD; `MOJOLEARN_LIB_NAME` wins); it sets the flags and the build tag
`mojolearn_env` that leaves the defaults out, so one library is linked. None found: the build stops at the header
check naming the places; on another platform the same check says the library is not built for it; without cgo
`cgo_required.go` says so. No `mojolearn.pc` is shipped: the package names its default
places itself, and a `#cgo pkg-config:` line would make pkg-config and a `PKG_CONFIG_PATH` (a keg-only formula's
`.pc` is not on pkg-config's default path) a requirement of every build.

## The install check

The `go` unit of `tools/ops/install_checks.sh` (in the release's Linux build): a fresh module outside the repository
that requires `mojolearn.org/go/mojolearn` at the release's version, served from a module proxy directory built from
the commit (`GOPROXY=file://`: `@v/list`, `.info`, `.mod`, and the zip from `git archive` of `go/mojolearn`), with a
fresh module cache, no `replace`, no network, no checksum database for this module; the release's core archive
unpacked into `/opt/mojolearn` (refused if another install is there or a Homebrew one would be found first; removed
after); built and run with no `MOJOLEARN_*`, `CGO_*` or library path variable: one fit and one predict. Red when go is
absent. The go and brew units take turns (`homebrew_prefix_lock`): the brew unit's keg at Homebrew's default prefix
would otherwise be found first during the go build. (The brew unit runs only on macOS arm64, docs/release/HOMEBREW.md;
the lock matters where both are run on one Mac, e.g. `install_checks.sh go,brew` on the laptop.)

## The release step (orchestrator, in order)

1. Once, before the first release that carries the module, and again only when the pages change: the repository
   `github.com/mojolearn/mojolearn` is public (the go command and the proxy clone it), and the site is published
   (`tools/publish_sites.sh`, on Andrew's word). Then each of the three must print the tag line above:

       curl -fsS 'https://mojolearn.org/go/mojolearn?go-get=1' | grep go-import
       curl -fsS 'https://mojolearn.org/go?go-get=1' | grep go-import
       curl -fsS 'https://mojolearn.org/?go-get=1' | grep go-import

2. The release run's `record` step makes and pushes the tag `go/mojolearn/v<semver>` with `v<version>` on the frozen
   commit. Nothing else is done by hand.
3. The proof, from a clean module cache, outside any module:

       export GOMODCACHE="$(mktemp -d)" GOFLAGS=-modcacherw
       go list -m mojolearn.org/go/mojolearn@vX.Y.Z                    # through proxy.golang.org
       GOPROXY=direct go list -m mojolearn.org/go/mojolearn@vX.Y.Z     # through the site and the tag themselves

   Each prints `mojolearn.org/go/mojolearn vX.Y.Z`. The first fetch also makes the version appear on pkg.go.dev.
