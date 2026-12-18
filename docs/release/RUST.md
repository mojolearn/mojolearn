# The Rust crates on crates.io: `mojolearn` and `mojolearn-sys`

Rust users add `mojolearn = "<version>"` to their `Cargo.toml`. Two crates are published from `rust/`:
`mojolearn-sys` (the C declarations, generated from the header, and the build script that finds the library) and
`mojolearn` (the safe adapter), which requires exactly the `mojolearn-sys` of its release (`=<version>`). Both have the
library's version, in Cargo's form (`tools/ops/check_versions.py` `cargo_version`: 0.9.1 stays 0.9.1, a pre-release
0.9.2rc1 is 0.9.2-rc.1).

## What is in a .crate, and what is not

Each crate's `include` list (its `Cargo.toml`) takes its sources, its build script, its README and the repository's
`LICENSE` and `NOTICE` (the same blobs, kept in each crate's directory). Expected sizes, compressed: `mojolearn-sys`
about 0.06 to 0.09 MB (src/lib.rs is 0.56 MB of text), `mojolearn` about 0.45 to 0.65 MB (src/ is 4.9 MB of text);
crates.io refuses a .crate over 10 MB. The install check prints both sizes.

The native library is not in a crate: it is per platform, and the core library alone is far over the limit.
`mojolearn-sys/build.rs` finds it installed, in order: `MOJOLEARN_LIB_DIR`; the Homebrew formula (`brew --prefix
mojolearn`, docs/release/HOMEBREW.md); `/opt/mojolearn/lib` (the release's native archive unpacked there, the place the
Go module looks too). None: one error naming the three ways. It downloads nothing (an offline build, a distribution
packager and docs.rs refuse a build script that fetches binaries). A program finds the library at run time through
the rpaths its own build.rs writes from `DEP_MOJOLEARN_LIB_DIR` (three lines, the `mojolearn` README "Building"): cargo
gives a build script's link arguments to its own package only, so no crate can put an rpath into a user's program.

docs.rs builds the documentation of every published crate with no network and no Mojolearn library: it sets
`DOCS_RS`, and `build.rs` then looks for nothing and links nothing (`[package.metadata.docs.rs]` in both manifests).
The declarations are checked-in generated Rust (no bindgen at build time), so the header is not needed there.

## The check (at the release, no step of its own)

The rust row of the install checks (`tools/ops/install_checks.sh` unit_rust, in the Linux release build job):
`cargo publish --dry-run --workspace` of the commit's `rust/` (packs both crates and builds each from the .crate, the
packed `mojolearn` against the packed `mojolearn-sys`; cargo 1.90 or later; uploads nothing; reads the crates.io
index); each .crate under 10 MiB and of the library's version; a fresh project outside the repository depending on
`mojolearn = "=<version>"` with crates.io replaced by a directory source of those two .crate files, built offline with
an empty `CARGO_HOME` and only `MOJOLEARN_LIB_DIR` set (the release's native archive, unpacked in the check's
directory); both crates' documentation built with `DOCS_RS=1` and no library; then one fit and one predict, the
program run with no library path variable. A crate that does not pack, build or document cleanly makes the row red; no
cargo is red, never skipped. The publish gate wants the row.

## The release step: `crates` (`tools/release_capi.py`)

```sh
pixi run release <version> --publish pypi --crates
```

Only with `--crates`, with `--publish pypi`, after the `published` step (the PyPI publication and its check), and with
a crates.io credential cargo can find itself; without any of them nothing is sent. The credential is one of:
`CARGO_REGISTRY_TOKEN` in the environment; a credential provider of cargo's own configuration (`[registry]
global-credential-providers` in `~/.cargo/config.toml`, for example `cargo:macos-keychain`, where `cargo login` stores
the token in the login Keychain); or `cargo login`'s `credentials.toml`. The token is cargo's to read: the release tool
asks only whether cargo has a place to look, and it is not written into the repository, the state file or a log. An
expired token or one without the publish scope is cargo's refusal at the publish, which the step reports. Never for a measurement build (`release candidate` runs build-linux only). From a clean worktree of
the frozen commit:

1. `cargo publish -p mojolearn-sys --no-verify`;
2. crates.io's sparse index (`https://index.crates.io/mo/jo/mojolearn-sys`) read every 15 s, up to ten minutes, until
   it lists that version (cargo waits too, but only for a while); not yet: the step is owed, run it again;
3. `cargo publish -p mojolearn --no-verify`.

`--no-verify`: the same sources were packed and built from scratch at the frozen commit by the install check, whose
row the publish gate required (only the `Cargo.lock` cargo writes into each .crate is resolved again, by the cargo that
publishes), so nothing is built again and the Mac needs no library for this step. The step is
resumable: each crate is recorded in the release state once published, and a recorded crate is not sent again. A
version crates.io already has (an upload whose record or answer was lost) makes `cargo publish` fail; the step counts
it as published only when cargo or crates.io says that version exists, or when the index lists it; any other failure
stops the step.

## What crates.io keeps

- A published version is permanent: it can never be overwritten and its code cannot be deleted. It can only be
  yanked (`cargo yank --version <v> mojolearn`), which stops new projects from choosing it; projects that locked it keep
  building. A mistake is fixed with a new version.
- Names are first come, first served: the first publish of `mojolearn-sys` and `mojolearn` reserves both names for the
  account whose token published them. Add co-owners with `cargo owner --add <login> <crate>`.
- crates.io's required fields are in the manifests: `license` (Apache-2.0), `description`, `homepage`, `repository`,
  `readme`; also `documentation`, `keywords` (five at most) and `categories` (from crates.io's fixed list).
