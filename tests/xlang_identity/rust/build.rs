// SPDX-License-Identifier: Apache-2.0
//! The runner binary's run-time search paths: the core library's directory and the Mojo runtime's (the mojolearn
//! crate gives them to its own tests only), so `xlang_rust` starts with no LD_LIBRARY_PATH / DYLD_LIBRARY_PATH.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // the core library's own dependencies are found through the program's DT_RPATH (not a DT_RUNPATH)
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags");
    }
    for name in ["MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR"] {
        println!("cargo:rerun-if-env-changed={name}");
        if let Ok(dir) = env::var(name) {
            if !dir.is_empty() {
                println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
            }
        }
    }
}
