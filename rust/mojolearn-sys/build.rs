// SPDX-License-Identifier: Apache-2.0
//! Finds libmojolearn_core and emits the link lines. Nothing is generated and nothing is downloaded at build time:
//! src/lib.rs is generated once from capi/mojolearn_core.h by `python3 tools/ops/gen_adapters.py --lang rust`, and the
//! library is installed beside the crate, not shipped in it (it is per platform, and far over crates.io's 10 MB limit).
//! A build script that fetched binaries would be refused by offline builds, distribution packagers and docs.rs.
//!
//! WHERE, in order; the first place that holds the library is used:
//!   1. MOJOLEARN_LIB_DIR: the directory holding libmojolearn_core.so (Linux) or .dylib (macOS): the release's native
//!      archive unpacked anywhere (its lib/), or a development build (<repo>/build/capi: rust/.cargo/config.toml gives
//!      it to every cargo command run in the repository's rust/, with the pixi environment's runtime directory);
//!   2. the Homebrew formula (packaging/homebrew/mojolearn.rb.in, keg-only): `<brew --prefix mojolearn>/lib` when
//!      `brew` is on PATH, else Homebrew's default prefix (/opt/homebrew/opt/mojolearn on macOS,
//!      /home/linuxbrew/.linuxbrew/opt/mojolearn on Linux); no Homebrew is no error;
//!   3. /opt/mojolearn/lib: the release's native archive unpacked into /opt/mojolearn with its top directory stripped
//!      (the place the Go module looks too, go/mojolearn/runtime_library.go).
//! None holds it: the build stops with one message naming the three ways to get the library.
//!
//! The same variables as the other adapters (go/mojolearn/mojolearn_env.sh, cpp/CMakeLists.txt), each optional:
//!   MOJOLEARN_LIB_DIR          above
//!   MOJOLEARN_RUNTIME_LIB_DIR  the directory holding the Mojo runtime libraries the core library loads by @rpath
//!                              (libKGENCompilerRTShared, libAsyncRTMojoBindings); default: the library's directory,
//!                              where the native archive and the Homebrew formula keep them
//!   MOJOLEARN_LIB_NAME         the core library to link: mojolearn_core (the CPU column) or
//!                              mojolearn_core_<target>_<identical|fast> (a GPU column, tools/ops/capi_build.sh); default:
//!                              the one <lib>/mojolearn_select chooses (WHICH LIBRARY, below), else the CPU column
//! MOJOLEARN_CAPI_DIR (the header's directory) is not needed: the declarations were generated from the header.
//!
//! RUN TIME. The core library's directory and the runtime's are written as rpaths into this package's own tests and
//! examples. Cargo passes a build script's link arguments to its OWN package's targets only, never to a program that
//! depends on the crate, and stable Rust has no other way for a library to give a program an rpath. So the two
//! directories go on as `links` metadata (DEP_MOJOLEARN_CORE_LIB_DIR, DEP_MOJOLEARN_CORE_RUNTIME_LIB_DIR when it is
//! another directory), which the
//! `mojolearn` crate passes on to its dependents (DEP_MOJOLEARN_LIB_DIR, DEP_MOJOLEARN_RUNTIME_LIB_DIR): a program's
//! three-line build.rs writes them as its rpaths (rust/install_check/build.rs, the mojolearn README "Building").
//!
//! DOCS.RS builds the documentation with no Mojolearn library: it sets DOCS_RS for build scripts (`--cfg docsrs`
//! reaches rustdoc, not this script; CARGO_CFG_DOCSRS is read too, for a RUSTFLAGS that sets it). Then nothing is
//! looked for or linked; documentation is never linked.
//!
//! EVERY cargo command runs this script, `cargo clippy`, `cargo check` and `cargo doc` included (cargo gives a build
//! script no word for "only checking"), so each finds the library the same way.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The CPU library, linked when no name is given and no selector program chooses another.
const CPU_LIBRARY: &str = "mojolearn_core";
/// Where the release's native archive is unpacked by default (README; go/mojolearn/runtime_library.go).
const DEFAULT_DIR: &str = "/opt/mojolearn";

/// Stops the build with one clear message naming what is missing and the three ways to give it (no panic backtrace).
fn fail(message: &str) -> ! {
    eprintln!(
        "mojolearn-sys: {message}\n\
         \x20 the Mojolearn library (libmojolearn_core) is installed apart from this crate; one of:\n\
         \x20   1. Homebrew:  brew install mojolearn/tap/mojolearn\n\
         \x20   2. the release's native archive (mojolearn-<version>-<platform>.tar.gz, a file of the GitHub release at\n\
         \x20      https://github.com/mojolearn/mojolearn/releases) unpacked into {DEFAULT_DIR}:\n\
         \x20        sudo mkdir -p {DEFAULT_DIR} && sudo tar -xzf <archive> -C {DEFAULT_DIR} --strip-components=1\n\
         \x20   3. MOJOLEARN_LIB_DIR=<the directory of libmojolearn_core>: an archive unpacked elsewhere (its lib/), or a\n\
         \x20      development build (<repo>/build/capi, with MOJOLEARN_RUNTIME_LIB_DIR=<repo>/.pixi/envs/default/lib)\n\
         \x20 optionally MOJOLEARN_LIB_NAME (mojolearn_core, or mojolearn_core_<target>_<identical|fast>); see the\n\
         \x20 mojolearn-sys README"
    );
    std::process::exit(1);
}

fn var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.is_empty())
}

/// The file of library STEM in DIR (.so on Linux, .dylib on macOS), if there is one.
fn library_file(dir: &Path, stem: &str) -> Option<PathBuf> {
    ["so", "dylib"].iter().map(|ext| dir.join(format!("{stem}.{ext}"))).find(|f| f.is_file())
}

/// The Homebrew formula's lib/: `brew --prefix mojolearn` (any prefix) when brew runs, else the default prefix of the
/// target's system. None when brew is absent or answers nothing and the default holds no library.
fn homebrew_lib() -> Option<PathBuf> {
    let asked = Command::new("brew")
        .args(["--prefix", "mojolearn"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib"));
    let default = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => Some(PathBuf::from("/opt/homebrew/opt/mojolearn/lib")),
        Ok("linux") => Some(PathBuf::from("/home/linuxbrew/.linuxbrew/opt/mojolearn/lib")),
        _ => None,
    };
    asked.into_iter().chain(default).find(|dir| library_file(dir, &format!("lib{CPU_LIBRARY}")).is_some())
}

fn main() {
    // (not PATH, which decides whether brew is asked: a PATH that differs between a terminal and an editor would run
    // this script, and so rebuild both crates, at every switch; a library installed later is found by the next build
    // that has none, which always runs this script again)
    for name in ["MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR", "MOJOLEARN_LIB_NAME", "DOCS_RS", "CARGO_CFG_DOCSRS"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    if var("DOCS_RS").is_some() || env::var_os("CARGO_CFG_DOCSRS").is_some() {
        // documentation only: src/lib.rs names the library it linked (LINKED_LIBRARY); nothing is linked here
        println!("cargo:rustc-env=MOJOLEARN_LINKED_LIBRARY={CPU_LIBRARY}");
        return;
    }
    // WHERE (the module's docs): the explicit directory, the Homebrew formula, the default directory
    let lib_dir: PathBuf = if let Some(dir) = var("MOJOLEARN_LIB_DIR") {
        PathBuf::from(dir)
    } else if let Some(dir) = homebrew_lib() {
        dir
    } else if library_file(&Path::new(DEFAULT_DIR).join("lib"), &format!("lib{CPU_LIBRARY}")).is_some() {
        Path::new(DEFAULT_DIR).join("lib")
    } else {
        fail(&format!(
            "no libmojolearn_core: MOJOLEARN_LIB_DIR is not set, the Homebrew formula is not installed and \
             {DEFAULT_DIR}/lib holds no library"
        ));
    };
    let runtime_dir = var("MOJOLEARN_RUNTIME_LIB_DIR").map(PathBuf::from).unwrap_or_else(|| lib_dir.clone());
    // WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
    // MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU library;
    // else an error), run here as the program tools/ops/capi_build.sh builds beside the libraries
    // An explicit name goes to the selector too, which refuses a name that is no installed library (naming the
    // installed ones): this script has no name pattern of its own. The release's native archive and the Homebrew
    // formula carry the program (lib/mojolearn_select), so the core archive with the NVIDIA or AMD archive unpacked
    // into the same directory links the present GPU's identical library with nothing set. The choice is made here, when
    // the crate is built, on the building machine: a program built where no GPU is present links the CPU library.
    // Without the selector (a hand-made directory): the name as given, else the CPU library, with a cargo warning.
    // The selector failing or not running: a NAMED library is an error (the selector's text names the installed
    // ones); the automatic choice falls back to the CPU library with a cargo warning, never an error. On AMD the
    // program answers the CPU library unless the AMD one is named (a linked program misses the AMD process setup:
    // adapters/select/mojolearn_select.c, THE PROGRAM FORM'S AMD RULE); what it says on stderr becomes a warning.
    let explicit = var("MOJOLEARN_LIB_NAME");
    let select = lib_dir.join("mojolearn_select");
    let warn = |text: &str| {
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            println!("cargo:warning={line}");
        }
    };
    let lib_name = if select.is_file() {
        match Command::new(&select).arg(&lib_dir).arg(explicit.as_deref().unwrap_or("")).output() {
            Ok(out) if out.status.success() => {
                warn(&String::from_utf8_lossy(&out.stderr));
                String::from_utf8_lossy(&out.stdout).trim().to_owned()
            }
            Ok(out) if explicit.is_some() => fail(String::from_utf8_lossy(&out.stderr).trim()),
            Ok(out) => {
                warn(&String::from_utf8_lossy(&out.stderr));
                warn(&format!("mojolearn-sys: the library choice failed (above); linking the CPU library {CPU_LIBRARY}"));
                CPU_LIBRARY.to_owned()
            }
            Err(e) if explicit.is_some() => fail(&format!("cannot run {}: {e}", select.display())),
            Err(e) => {
                warn(&format!("mojolearn-sys: cannot run {}: {e}; linking the CPU library {CPU_LIBRARY}",
                              select.display()));
                CPU_LIBRARY.to_owned()
            }
        }
    } else {
        explicit.unwrap_or_else(|| {
            warn(&format!("mojolearn-sys: no library choice program (mojolearn_select) in {}; linking the CPU library \
                           {CPU_LIBRARY}", lib_dir.display()));
            CPU_LIBRARY.to_owned()
        })
    };
    if library_file(&lib_dir, &format!("lib{lib_name}")).is_none() {
        fail(&format!("no lib{lib_name}.so or .dylib in {}", lib_dir.display()));
    }
    for rt in ["libKGENCompilerRTShared", "libAsyncRTMojoBindings"] {
        if library_file(&runtime_dir, rt).is_none() {
            fail(&format!(
                "no {rt}.dylib or .so in {} (MOJOLEARN_RUNTIME_LIB_DIR; default: the library's directory)",
                runtime_dir.display()
            ));
        }
    }
    // a library installed or removed in a directory with a selector changes the choice above: its table runs this script
    // again (not the library file itself: a rebuilt library of the same name needs a new link, never a new compile of
    // both crates). A vendor archive unpacked later beside the core one leaves the table as it is (the core archive's
    // table already lists the vendor libraries; the selector skips a listed file that is absent), so after adding one
    // the README says `cargo clean -p mojolearn-sys` to have the choice made again
    if lib_dir.join("columns.json").is_file() {
        println!("cargo:rerun-if-changed={}", lib_dir.join("columns.json").display());
    }
    // absolute directories: they are also the run-time search paths (rpaths)
    let lib_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    let runtime_dir = runtime_dir.canonicalize().unwrap_or(runtime_dir);
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib={lib_name}");
    println!("cargo:rustc-env=MOJOLEARN_LINKED_LIBRARY={lib_name}");
    // this package's own tests and examples (cargo applies a build script's link arguments to its own package only)
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    if runtime_dir != lib_dir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", runtime_dir.display());
    }
    // for the crates that depend on this one directly (`links`): DEP_MOJOLEARN_CORE_LIB_DIR, and
    // DEP_MOJOLEARN_CORE_RUNTIME_LIB_DIR only when it is another directory (the archive and the formula keep the runtime
    // beside the library), so no program is linked with the same rpath twice (as this package's own link lines above)
    println!("cargo:lib_dir={}", lib_dir.display());
    if runtime_dir != lib_dir {
        println!("cargo:runtime_lib_dir={}", runtime_dir.display());
    }
}
