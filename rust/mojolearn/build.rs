// SPDX-License-Identifier: Apache-2.0
//! The run-time search paths of this crate's tests and examples: the core library's directory and the Mojo runtime's
//! (libmojolearn_core loads @rpath/libKGENCompilerRTShared and @rpath/libAsyncRTMojoBindings, resolved against the
//! loading image's rpaths), as the R package's Makevars writes them. mojolearn-sys found both
//! (DEP_MOJOLEARN_CORE_LIB_DIR, DEP_MOJOLEARN_CORE_RUNTIME_LIB_DIR). Nothing is generated here. A program that
//! depends on this crate links the library through mojolearn-sys and finds it at run time by the same two rpaths
//! (its own build.rs, or `RUSTFLAGS="-C link-arg=-Wl,-rpath,<dir>"`) or by LD_LIBRARY_PATH / DYLD_LIBRARY_PATH.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for key in ["DEP_MOJOLEARN_CORE_LIB_DIR", "DEP_MOJOLEARN_CORE_RUNTIME_LIB_DIR"] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Ok(dir) = env::var(key) {
            println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{dir}");
            println!("cargo:rustc-link-arg-examples=-Wl,-rpath,{dir}");
        }
    }
}
