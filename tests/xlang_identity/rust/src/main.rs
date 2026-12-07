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

/// An element a generated method or accessor returns, as a number (exact for every element type the cases use).
pub trait Num: Copy {
    fn as_f64(self) -> f64;
    fn as_i64(self) -> i64;
}

impl Num for f32 {
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
    fn as_i64(self) -> i64 {
        self as i64
    }
}

impl Num for f64 {
    fn as_f64(self) -> f64 {
        self
    }
    fn as_i64(self) -> i64 {
        self as i64
    }
}

impl Num for i32 {
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
    fn as_i64(self) -> i64 {
        i64::from(self)
    }
}

impl Num for i64 {
    fn as_f64(self) -> f64 {
        self as f64
    }
    fn as_i64(self) -> i64 {
        self
    }
}

/// Writes an output as the row-major bytes of `dtype` (the values are the core's; only the container changes).
pub fn put<T: Num>(out: &str, id: &str, name: &str, data: &[T], dtype: &str) -> Outcome {
    let mut buf = Vec::with_capacity(data.len() * 8);
    for &v in data {
        match dtype {
            "F32" => buf.extend_from_slice(&(v.as_f64() as f32).to_le_bytes()),
            "F64" => buf.extend_from_slice(&v.as_f64().to_le_bytes()),
            "I32" => buf.extend_from_slice(&(v.as_i64() as i32).to_le_bytes()),
            "I64" => buf.extend_from_slice(&v.as_i64().to_le_bytes()),
            _ => return Err(format!("xlang_rust: {id}.{name}: dtype {dtype}").into()),
        }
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
    if failures > 0 {
        exit(1);
    }
}
