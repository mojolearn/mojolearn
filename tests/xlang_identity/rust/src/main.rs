// SPDX-License-Identifier: Apache-2.0
//! The Rust runner of the cross-language identity cases (lane xlang-identity; contract:
//! verification/records/cross_language_identity/README.md). Every case is made through the generated Rust types
//! (rust/mojolearn/src/estimators.rs: `Ridge::builder().set(..).build()`, `fit`, `predict`, `coef_`, ...); each output
//! is the core's, written in the case's dtype, row-major, to `<out_dir>/<case>.<output>.bin`;
//! `<out_dir>/<case>.status` is "ok" or the error's text.
//!
//!     xlang_rust <cases_dir> <out_dir>
//!
//! The cases are src/cases_generated.rs (tools/ops/gen_xlang_identity.py). Serial by nature: eight small fits sharing
//! one library.
mod cases_generated;
mod digests;

use std::collections::HashMap;
use std::error::Error;
use std::process::exit;

use mojolearn::{MatrixView, Target};

/// What a case returns: nothing, or the first error (the core's refusal text, or an I/O error).
pub type Outcome = Result<(), Box<dyn Error>>;

/// One input of cases.json (the generated ARRAYS): `cols` 0 for a vector, `classes` > 0 for class labels (int32).
pub struct ArraySpec {
    pub name: &'static str,
    pub file: &'static str,
    pub dtype: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub classes: usize,
}

struct Array {
    f32: Vec<f32>,
    i32: Vec<i32>,
    rows: usize,
    cols: usize,
    classes: usize,
}

/// The inputs, read once.
pub struct Inputs {
    arrays: HashMap<&'static str, Array>,
}

impl Inputs {
    fn load(dir: &str) -> Result<Inputs, Box<dyn Error>> {
        let mut arrays = HashMap::new();
        for s in cases_generated::ARRAYS {
            let bytes = std::fs::read(format!("{dir}/{}", s.file))?;
            let n = s.rows * s.cols.max(1);
            if bytes.len() != 4 * n {
                return Err(format!("xlang_rust: {} holds {} bytes, expected {}", s.file, bytes.len(), 4 * n).into());
            }
            let words = bytes.chunks_exact(4).map(|w| [w[0], w[1], w[2], w[3]]);
            let mut a = Array { f32: Vec::new(), i32: Vec::new(), rows: s.rows, cols: s.cols, classes: s.classes };
            if s.dtype == "I32" {
                a.i32 = words.map(i32::from_le_bytes).collect();
            } else {
                a.f32 = words.map(f32::from_le_bytes).collect();
            }
            arrays.insert(s.name, a);
        }
        Ok(Inputs { arrays })
    }

    fn get(&self, name: &str) -> Result<&Array, Box<dyn Error>> {
        self.arrays.get(name).ok_or_else(|| format!("xlang_rust: no input {name}").into())
    }

    /// A matrix input as a row-major view.
    pub fn x(&self, name: &str) -> Result<MatrixView<'_, f32>, Box<dyn Error>> {
        let a = self.get(name)?;
        Ok(MatrixView::new(a.f32.as_slice(), a.rows, a.cols)?)
    }

    /// A y: a regressor's float targets, or a classifier's integer labels (0 .. classes-1: the core encodes them).
    pub fn y(&self, name: &str) -> Result<Target<'_>, Box<dyn Error>> {
        let a = self.get(name)?;
        Ok(if a.classes > 0 { Target::from(&a.i32) } else { Target::from(&a.f32) })
    }
}

/// An element a generated method or accessor returns: its cases.json dtype and its own little-endian bytes.
pub trait Word: Copy {
    const DTYPE: &'static str;
    fn le(self, buf: &mut Vec<u8>);
}

impl Word for f32 {
    const DTYPE: &'static str = "F32";
    fn le(self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.to_le_bytes());
    }
}

impl Word for f64 {
    const DTYPE: &'static str = "F64";
    fn le(self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.to_le_bytes());
    }
}

impl Word for i32 {
    const DTYPE: &'static str = "I32";
    fn le(self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.to_le_bytes());
    }
}

impl Word for i64 {
    const DTYPE: &'static str = "I64";
    fn le(self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.to_le_bytes());
    }
}

/// Writes an output as its own row-major little-endian bytes. The element type the accessor returns must BE the
/// case's dtype: the words are written as the core answered them, never through another type (a float32 widened and
/// narrowed back, a float read as an integer); a different element type fails the case, in words.
pub fn put<T: Word>(out: &str, id: &str, name: &str, data: &[T], dtype: &str) -> Outcome {
    if T::DTYPE != dtype {
        return Err(format!("xlang_rust: {id}.{name}: the Rust accessor returns {}, cases.json says {dtype}", T::DTYPE)
            .into());
    }
    let mut buf = Vec::with_capacity(data.len() * std::mem::size_of::<T>());
    for &v in data {
        v.le(&mut buf);
    }
    std::fs::write(format!("{out}/{id}.{name}.bin"), buf)?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: xlang_rust <cases_dir> <out_dir>");
        exit(2);
    }
    let inputs = match Inputs::load(&args[1]) {
        Ok(inputs) => inputs,
        Err(e) => {
            eprintln!("{e}");
            exit(2);
        }
    };
    let mut failures = 0;
    for (id, run) in cases_generated::CASES {
        let status = match run(&inputs, &args[2]) {
            Ok(()) => String::from("ok"),
            Err(e) => {
                failures += 1;
                e.to_string()
            }
        };
        if let Err(e) = std::fs::write(format!("{}/{}.status", args[2], id), &status) {
            eprintln!("xlang_rust: {e}");
            exit(2);
        }
        println!("xlang_rust: {id} {}", if status == "ok" { "ok" } else { "FAILED" });
    }
    // lane thin3-g1: the digest(value) cases (cases.json "digests")
    let digests = match digests::cases(&args[1]) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("{e}");
            exit(2);
        }
    };
    for (id, value) in &digests {
        let status = match digests::run(id, value, &args[2]) {
            Ok(()) => String::from("ok"),
            Err(e) => {
                failures += 1;
                e.to_string()
            }
        };
        if let Err(e) = std::fs::write(format!("{}/{}.status", args[2], id), &status) {
            eprintln!("xlang_rust: {e}");
            exit(2);
        }
        println!("xlang_rust: {id} {}", if status == "ok" { "ok" } else { "FAILED" });
    }
    if failures > 0 {
        exit(1);
    }
}
