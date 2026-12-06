// SPDX-License-Identifier: Apache-2.0
//! THE HAND-WRITTEN RUNTIME OF THE RUST ADAPTER (lane A-RUST, 2026-12-06).
//!
//! Every estimator struct, builder, function and constant of this crate is GENERATED from
//! capi/mojolearn_api.json (tools/ops/adapter_templates/rust_template.py) and calls the generic code below. This file
//! names no estimator, parameter, default, choice or attribute storage: the core makes each model BY NAME from the
//! named values it is given (its defaults, checks, refusal texts and stages), fits and calls it by the operation the
//! core answers for a method name, and reads attributes by name. What stays here is Rust's idiom only:
//!
//! - values: a [`Value`] per parameter, packed ONCE per call into the C arrays (`kinds`, `numbers`, `integers`,
//!   `texts`, `tuples`, `handles`);
//! - arrays BY VIEW: [`MatrixView`] / [`View`] / [`ArrayRef`] hand the caller's slice to the core by pointer. The
//!   adapter never copies an input. The core reads a float32 row-major X as it is and casts any other accepted dtype
//!   (float64, int32, int64) or a column-major layout ONCE, itself, into row-major float32;
//! - outputs: an owning [`Matrix`] (one `Vec`, written by the core in the dtype asked for), or the caller's own
//!   buffer through a `*_into` method ([`MatrixViewMut`]: no allocation);
//! - text labels: Rust strings stay Rust's (the core takes numbers): a fit on text labels encodes them once into
//!   int32 codes over their sorted distinct values and maps predictions back; NUMERIC labels are the core's;
//! - errors: a nonzero return becomes [`Error`] with the core's whole text (`"ValueError: ..."`) and its class word
//!   as [`ErrorKind`]; nothing here panics on a refusal;
//! - lifetime: [`Estimator`] owns its core state; `Drop` frees it exactly once, [`Estimator::close`] frees it and
//!   reports the status;
//! - threads: the C library lets a state be used from one thread at a time and lets independent states run at once
//!   only for families whose capability mask has `MOJOLEARN_GIL_FREE`; every other family is called one operation
//!   at a time per process. So an [`Estimator`] is `Send` (it may move to another thread) and never `Sync`, and
//!   every call on a state of a family without `GIL_FREE` (and every schema read, construction and function call,
//!   for which the header states no rule) holds one process-wide lock for the duration of that one C call.
//!
//! Every `unsafe` block of the crate is in this file, each with the header's invariant it relies on.

use std::borrow::Cow;
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use mojolearn_sys as sys;

// ---- errors ------------------------------------------------------------------------------------------------------

/// The class word of a refusal: the Python exception class the core writes before the first `": "` of its text
/// (`"ValueError: n_clusters must be ..."` is [`ErrorKind::ValueError`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// `ValueError`.
    ValueError,
    /// `TypeError`.
    TypeError,
    /// `AttributeError` (an unknown method or attribute, as Python raises it).
    AttributeError,
    /// `NotImplementedError`.
    NotImplementedError,
    /// `KeyError`.
    KeyError,
    /// `IndexError`.
    IndexError,
    /// `RuntimeError`.
    RuntimeError,
    /// `NotFittedError` (scikit-learn's).
    NotFittedError,
    /// `ImportError`: the linked library is not the one this crate was generated for.
    ImportError,
    /// Any other class word, or `""` when the text starts with none.
    Other(String),
}

impl ErrorKind {
    fn from_word(word: &str) -> ErrorKind {
        match word {
            "ValueError" => ErrorKind::ValueError,
            "TypeError" => ErrorKind::TypeError,
            "AttributeError" => ErrorKind::AttributeError,
            "NotImplementedError" => ErrorKind::NotImplementedError,
            "KeyError" => ErrorKind::KeyError,
            "IndexError" => ErrorKind::IndexError,
            "RuntimeError" => ErrorKind::RuntimeError,
            "NotFittedError" => ErrorKind::NotFittedError,
            "ImportError" => ErrorKind::ImportError,
            other => ErrorKind::Other(other.to_owned()),
        }
    }

    /// The class word itself (`"ValueError"`; `""` for a text without one).
    pub fn as_str(&self) -> &str {
        match self {
            ErrorKind::ValueError => "ValueError",
            ErrorKind::TypeError => "TypeError",
            ErrorKind::AttributeError => "AttributeError",
            ErrorKind::NotImplementedError => "NotImplementedError",
            ErrorKind::KeyError => "KeyError",
            ErrorKind::IndexError => "IndexError",
            ErrorKind::RuntimeError => "RuntimeError",
            ErrorKind::NotFittedError => "NotFittedError",
            ErrorKind::ImportError => "ImportError",
            ErrorKind::Other(word) => word,
        }
    }
}

/// A refusal: the core's full text (or this adapter's, in the same form) and its class word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    text: String,
}

/// The result of every fallible call of this crate.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    fn from_text(text: String) -> Error {
        let kind = match text.split_once(": ") {
            Some((word, _))
                if word.starts_with(|c: char| c.is_ascii_uppercase())
                    && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') =>
            {
                ErrorKind::from_word(word)
            }
            _ => ErrorKind::Other(String::new()),
        };
        Error { kind, text }
    }

    /// An error this adapter raises itself (a buffer that cannot hold its shape, a text with a NUL byte, ...), in the
    /// core's form `"<Class>: <message>"`.
    pub(crate) fn adapter(class: &str, message: impl fmt::Display) -> Error {
        Error::from_text(format!("{class}: {message}"))
    }

    /// The class word of the refusal.
    pub fn kind(&self) -> &ErrorKind {
        &self.kind
    }

    /// The whole text, class word included, exactly as the core wrote it.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The text after the class word (the whole text when it has none).
    pub fn message(&self) -> &str {
        match self.kind {
            ErrorKind::Other(ref word) if word.is_empty() => &self.text,
            _ => self.text.split_once(": ").map_or(self.text.as_str(), |(_, rest)| rest),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::error::Error for Error {}

fn nul_error(what: &str) -> Error {
    Error::adapter("ValueError", format!("{what} holds a NUL byte, which a C string cannot carry"))
}

fn c_string(text: &str, what: &str) -> Result<CString> {
    CString::new(text).map_err(|_| nul_error(what))
}

/// The calling thread's refusal text after a nonzero return (read at once, on the same thread: the core keeps one
/// text per thread and a later call may replace it).
fn core_error(what: &str, rc: i64) -> Error {
    // SAFETY: buf NULL and cap 0 ask only for the length of this thread's text (header, mojolearn_core_last_error:
    // "call with buf NULL to size a buffer"); nothing is written.
    let len = unsafe { sys::mojolearn_core_last_error(ptr::null_mut(), 0) };
    if len <= 0 {
        return Error::adapter("RuntimeError", format!("mojolearn core: {what} failed (code {rc}) with no error text"));
    }
    let mut buf = vec![0u8; len as usize + 1];
    // SAFETY: buf is len + 1 writable bytes and cap says so; the core copies at most cap - 1 bytes and a NUL.
    let got = unsafe { sys::mojolearn_core_last_error(buf.as_mut_ptr().cast::<c_char>(), buf.len() as i64) };
    buf.truncate((got.max(0) as usize).min(len as usize));
    Error::from_text(String::from_utf8_lossy(&buf).into_owned())
}

#[inline]
fn check(what: &str, rc: i64) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(core_error(what, rc))
    }
}

fn whole(value: i64, what: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::adapter("RuntimeError", format!("mojolearn core answered {what} = {value}")))
}

fn product(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| Error::adapter("ValueError", format!("{rows} x {cols} elements overflow this machine's sizes")))
}

// ---- the process lock (the header's THREADS rule) ------------------------------------------------------------------

static SERIAL: Mutex<()> = Mutex::new(());

/// Runs one C call, holding the process lock unless the state's family is `GIL_FREE`. Never nested: every closure
/// passed here is one C call and nothing else.
#[inline]
fn ffi<R>(gil_free: bool, call: impl FnOnce() -> R) -> R {
    let _guard: Option<MutexGuard<'static, ()>> =
        if gil_free { None } else { Some(SERIAL.lock().unwrap_or_else(PoisonError::into_inner)) };
    call()
}

// ---- the library: load check and column ----------------------------------------------------------------------------

static LOADED: OnceLock<Result<()>> = OnceLock::new();

/// Refuses, once per process, a library of another C API version or another estimator schema than the one this
/// crate was generated from (every construction and function lookup asks; after the first it is one atomic load).
pub(crate) fn ensure_loaded() -> Result<()> {
    LOADED
        .get_or_init(|| {
            // SAFETY: an info function with no argument; it reads no state (header "info").
            let abi = unsafe { sys::mojolearn_core_abi_version() };
            if abi != sys::MOJOLEARN_CORE_ABI_VERSION {
                return Err(Error::adapter(
                    "ImportError",
                    format!(
                        "lib{} has C API version {abi}, and this crate was generated for version {}: rebuild the crate \
                         against the library it links",
                        sys::LINKED_LIBRARY,
                        sys::MOJOLEARN_CORE_ABI_VERSION
                    ),
                ));
            }
            // SAFETY: as above.
            let hash = unsafe { sys::mojolearn_core_schema_hash() };
            if hash != crate::estimators::SCHEMA_HASH {
                return Err(Error::adapter(
                    "ImportError",
                    format!(
                        "lib{} was built from estimator schema {hash}, and this crate was generated from schema {}: \
                         rebuild the library and regenerate the crate from one checkout",
                        sys::LINKED_LIBRARY,
                        crate::estimators::SCHEMA_HASH
                    ),
                ));
            }
            Ok(())
        })
        .clone()
}

/// The device a library runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    /// The host's CPU.
    Cpu,
    /// A GPU.
    Gpu,
}

impl Device {
    /// The word a `device` parameter takes for it (`"cpu"`, `"gpu"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
        }
    }
}

/// The vendor of a library's column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    /// The CPU column.
    Cpu,
    /// Apple's Metal.
    Metal,
    /// NVIDIA's CUDA.
    Cuda,
    /// AMD's HIP.
    Hip,
}

impl Vendor {
    /// `"cpu"`, `"metal"`, `"cuda"` or `"hip"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Vendor::Cpu => "cpu",
            Vendor::Metal => "metal",
            Vendor::Cuda => "cuda",
            Vendor::Hip => "hip",
        }
    }
}

/// A numeric mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// `identical`: the same bits on Apple, NVIDIA and AMD GPUs.
    Identical,
    /// `fast`.
    Fast,
}

impl Mode {
    /// The word a `numeric_mode` parameter takes for it (`"identical"`, `"fast"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Identical => "identical",
            Mode::Fast => "fast",
        }
    }
}

/// The column of the linked library: every model of this process runs there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Column {
    /// The device every call runs on.
    pub device: Device,
    /// Its vendor.
    pub vendor: Vendor,
    /// The library's numeric mode.
    pub mode: Mode,
}

/// The column (device, vendor, numeric mode) of the linked core library. One library serves one column and mode;
/// the build picks it (`MOJOLEARN_LIB_NAME`, see the README).
pub fn column() -> Result<Column> {
    ensure_loaded()?;
    let (mut device, mut vendor, mut mode) = (0i64, 0i64, 0i64);
    // SAFETY: three live i64 out-pointers (the header allows NULL for each; none is NULL).
    let rc = unsafe { sys::mojolearn_core_column(&mut device, &mut vendor, &mut mode) };
    check("core_column", rc)?;
    let unknown = |what: &str, v: i64| Error::adapter("RuntimeError", format!("mojolearn core answered {what} {v}"));
    Ok(Column {
        device: match device {
            sys::MOJOLEARN_DEVICE_CPU => Device::Cpu,
            sys::MOJOLEARN_DEVICE_GPU => Device::Gpu,
            v => return Err(unknown("device", v)),
        },
        vendor: match vendor {
            sys::MOJOLEARN_VENDOR_CPU => Vendor::Cpu,
            sys::MOJOLEARN_VENDOR_METAL => Vendor::Metal,
            sys::MOJOLEARN_VENDOR_CUDA => Vendor::Cuda,
            sys::MOJOLEARN_VENDOR_HIP => Vendor::Hip,
            v => return Err(unknown("vendor", v)),
        },
        mode: match mode {
            sys::MOJOLEARN_MODE_IDENTICAL => Mode::Identical,
            sys::MOJOLEARN_MODE_FAST => Mode::Fast,
            v => return Err(unknown("numeric mode", v)),
        },
    })
}

/// The name of the core library this crate linked (`mojolearn_core`, or `mojolearn_core_<target>_<mode>`).
pub fn linked_library() -> &'static str {
    sys::LINKED_LIBRARY
}

// ---- arrays in ---------------------------------------------------------------------------------------------------

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// An element type the core takes and writes: `f32`, `f64`, `i32`, `i64`.
pub trait Element: Copy + Default + fmt::Debug + PartialEq + Send + Sync + sealed::Sealed + 'static {
    /// Its `MOJOLEARN_DTYPE_*` word.
    const DTYPE: i64;
}

impl Element for f32 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_F32;
}
impl Element for f64 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_F64;
}
impl Element for i32 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_I32;
}
impl Element for i64 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_I64;
}

/// The order of a matrix's elements in its slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// C order: element (i, j) at `i * cols + j`.
    RowMajor,
    /// Fortran order: element (i, j) at `i + j * rows` (an R, Julia or Fortran matrix as it is).
    ColumnMajor,
}

fn layout_bit(layout: Layout) -> i64 {
    match layout {
        Layout::RowMajor => 0,
        Layout::ColumnMajor => sys::MOJOLEARN_LAYOUT_COLUMN_MAJOR,
    }
}

fn shape_check(len: usize, rows: usize, cols: usize, what: &str) -> Result<()> {
    if product(rows, cols)? == len {
        Ok(())
    } else {
        Err(Error::adapter("ValueError", format!("{what}: {len} elements are not a {rows} x {cols} matrix")))
    }
}

/// A borrowed matrix: the caller's slice, its shape and its layout. Nothing is copied.
#[derive(Clone, Copy, Debug)]
pub struct MatrixView<'a, T: Element> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    layout: Layout,
}

impl<'a, T: Element> MatrixView<'a, T> {
    /// A row-major `rows` x `cols` view of `data` (refused when `data` does not hold exactly that many elements).
    pub fn new(data: &'a [T], rows: usize, cols: usize) -> Result<Self> {
        shape_check(data.len(), rows, cols, "MatrixView::new")?;
        Ok(MatrixView { data, rows, cols, layout: Layout::RowMajor })
    }

    /// A column-major `rows` x `cols` view of `data`: passed as it is; the core casts it once into row-major float32.
    pub fn column_major(data: &'a [T], rows: usize, cols: usize) -> Result<Self> {
        shape_check(data.len(), rows, cols, "MatrixView::column_major")?;
        Ok(MatrixView { data, rows, cols, layout: Layout::ColumnMajor })
    }

    /// A vector as a one-column matrix (y, sample weights).
    pub fn vector(data: &'a [T]) -> Self {
        MatrixView { data, rows: data.len(), cols: 1, layout: Layout::RowMajor }
    }

    /// Its rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Its columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Its layout.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The borrowed elements, in the view's layout.
    pub fn data(&self) -> &'a [T] {
        self.data
    }
}

/// A borrowed matrix the core writes into: the caller's buffer for a `*_into` method (no allocation by the adapter).
#[derive(Debug)]
pub struct MatrixViewMut<'a, T: Element> {
    data: &'a mut [T],
    rows: usize,
    cols: usize,
    layout: Layout,
}

impl<'a, T: Element> MatrixViewMut<'a, T> {
    /// A row-major `rows` x `cols` view of `data` (refused when `data` does not hold exactly that many elements).
    pub fn new(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self> {
        shape_check(data.len(), rows, cols, "MatrixViewMut::new")?;
        Ok(MatrixViewMut { data, rows, cols, layout: Layout::RowMajor })
    }

    /// A column-major `rows` x `cols` view of `data`: the core writes it in that layout.
    pub fn column_major(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self> {
        shape_check(data.len(), rows, cols, "MatrixViewMut::column_major")?;
        Ok(MatrixViewMut { data, rows, cols, layout: Layout::ColumnMajor })
    }

    /// Its rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Its columns.
    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// The input form every method takes: a matrix or a vector of any [`Element`], borrowed (made from a
/// [`MatrixView`], a slice, a `&Vec` or a `&Matrix`).
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    data: *const c_void,
    rows: i64,
    cols: i64,
    dtype: i64,
    _borrow: PhantomData<&'a [u8]>,
}

impl View<'_> {
    /// Its rows.
    pub fn rows(&self) -> usize {
        self.rows as usize
    }

    /// Its columns.
    pub fn cols(&self) -> usize {
        self.cols as usize
    }

    fn element(&self) -> i64 {
        self.dtype & !sys::MOJOLEARN_LAYOUT_COLUMN_MAJOR
    }
}

impl<'a, T: Element> From<MatrixView<'a, T>> for View<'a> {
    fn from(m: MatrixView<'a, T>) -> View<'a> {
        View {
            data: m.data.as_ptr().cast::<c_void>(),
            rows: m.rows as i64,
            cols: m.cols as i64,
            dtype: T::DTYPE | layout_bit(m.layout),
            _borrow: PhantomData,
        }
    }
}

impl<'a, 'b, T: Element> From<&'b MatrixView<'a, T>> for View<'a> {
    fn from(m: &'b MatrixView<'a, T>) -> View<'a> {
        (*m).into()
    }
}

impl<'a, T: Element> From<&'a [T]> for View<'a> {
    fn from(v: &'a [T]) -> View<'a> {
        MatrixView::vector(v).into()
    }
}

impl<'a, T: Element> From<&'a Vec<T>> for View<'a> {
    fn from(v: &'a Vec<T>) -> View<'a> {
        MatrixView::vector(v.as_slice()).into()
    }
}

impl<'a, T: Element> From<&'a Matrix<T>> for View<'a> {
    fn from(m: &'a Matrix<T>) -> View<'a> {
        m.view().into()
    }
}

/// Text labels of a classifier fit (the Rust program's own strings).
#[derive(Clone, Copy, Debug)]
pub enum TextLabels<'a> {
    /// `&[&str]`.
    Str(&'a [&'a str]),
    /// `&[String]`.
    String(&'a [String]),
}

impl<'a> TextLabels<'a> {
    fn len(&self) -> usize {
        match self {
            TextLabels::Str(v) => v.len(),
            TextLabels::String(v) => v.len(),
        }
    }

    fn get(&self, i: usize) -> &'a str {
        match *self {
            TextLabels::Str(v) => v[i],
            TextLabels::String(v) => v[i].as_str(),
        }
    }
}

/// y of a fit or a score.
///
/// A regressor takes numbers (a vector, or a matrix of one column per target). A classifier takes its labels:
/// NUMBERS (any [`Element`]) are the core's (it encodes them, keeps `classes_` and predicts the labels back);
/// TEXT (`&[&str]`, `&[String]`) is encoded here once into int32 codes over the sorted distinct strings (code-point
/// order, as Python sorts them) and predictions are mapped back to the strings; `Target::codes` passes class codes
/// 0 .. classes-1 as they are.
#[derive(Clone, Copy, Debug)]
pub enum Target<'a> {
    /// Numbers: a regressor's targets or a classifier's numeric labels.
    Numeric(View<'a>),
    /// Class codes 0 .. classes-1 and the class count.
    Codes {
        /// One code per row.
        codes: &'a [i32],
        /// The class count.
        classes: usize,
    },
    /// Text labels.
    Text(TextLabels<'a>),
}

impl<'a> Target<'a> {
    /// Class codes 0 .. classes-1, passed as they are.
    pub fn codes(codes: &'a [i32], classes: usize) -> Self {
        Target::Codes { codes, classes }
    }

    fn cols(&self) -> i64 {
        match self {
            Target::Numeric(v) => v.cols,
            _ => 1,
        }
    }
}

impl<'a> From<View<'a>> for Target<'a> {
    fn from(v: View<'a>) -> Target<'a> {
        Target::Numeric(v)
    }
}

impl<'a, T: Element> From<MatrixView<'a, T>> for Target<'a> {
    fn from(m: MatrixView<'a, T>) -> Target<'a> {
        Target::Numeric(m.into())
    }
}

impl<'a, T: Element> From<&'a [T]> for Target<'a> {
    fn from(v: &'a [T]) -> Target<'a> {
        Target::Numeric(v.into())
    }
}

impl<'a, T: Element> From<&'a Vec<T>> for Target<'a> {
    fn from(v: &'a Vec<T>) -> Target<'a> {
        Target::Numeric(v.into())
    }
}

impl<'a> From<&'a [&'a str]> for Target<'a> {
    fn from(v: &'a [&'a str]) -> Target<'a> {
        Target::Text(TextLabels::Str(v))
    }
}

impl<'a> From<&'a [String]> for Target<'a> {
    fn from(v: &'a [String]) -> Target<'a> {
        Target::Text(TextLabels::String(v))
    }
}

impl<'a> From<&'a Vec<String>> for Target<'a> {
    fn from(v: &'a Vec<String>) -> Target<'a> {
        Target::Text(TextLabels::String(v.as_slice()))
    }
}

// ---- arrays out --------------------------------------------------------------------------------------------------

/// An owned row-major matrix the core wrote (one `Vec`; a vector output is one column).
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<T: Element> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

impl<T: Element> Matrix<T> {
    /// Its rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Its columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The elements, row-major.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// The elements, row-major, without a copy.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Element (row, col), or None outside the matrix.
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row < self.rows && col < self.cols {
            self.data.get(row * self.cols + col).copied()
        } else {
            None
        }
    }

    /// Row `row`, or None outside the matrix.
    pub fn row(&self, row: usize) -> Option<&[T]> {
        if row < self.rows {
            self.data.get(row * self.cols..(row + 1) * self.cols)
        } else {
            None
        }
    }

    /// A borrowed view of it (to pass it back to a method).
    pub fn view(&self) -> MatrixView<'_, T> {
        MatrixView { data: &self.data, rows: self.rows, cols: self.cols, layout: Layout::RowMajor }
    }
}

/// Class labels a classifier gives back, in the form it was fitted with.
#[derive(Clone, Debug, PartialEq)]
pub enum Labels {
    /// Float labels (a fit on f32 / f64 labels).
    F64(Vec<f64>),
    /// Integer labels (a fit on i32 / i64 labels).
    I64(Vec<i64>),
    /// Class codes 0 .. classes-1 (a fit on [`Target::codes`]).
    Codes(Vec<i32>),
    /// The text labels a fit on text took.
    Text(Vec<String>),
}

impl Labels {
    /// The number of labels.
    pub fn len(&self) -> usize {
        match self {
            Labels::F64(v) => v.len(),
            Labels::I64(v) => v.len(),
            Labels::Codes(v) => v.len(),
            Labels::Text(v) => v.len(),
        }
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The output of a method called by name ([`Estimator::call`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// float32 rows.
    F32(Matrix<f32>),
    /// float64 rows.
    F64(Matrix<f64>),
    /// int32 rows (cluster numbers from 0, ...).
    I32(Matrix<i32>),
    /// int64 rows.
    I64(Matrix<i64>),
    /// Class labels.
    Labels(Labels),
    /// One number (a score).
    Scalar(f64),
}

/// A fitted attribute read by name ([`Estimator::attribute`]), in its stored dtype.
#[derive(Clone, Debug, PartialEq)]
pub enum Attribute {
    /// float32 (a scalar is 1 x 1, a vector 1 x n).
    F32(Matrix<f32>),
    /// float64.
    F64(Matrix<f64>),
    /// int32.
    I32(Matrix<i32>),
    /// int64.
    I64(Matrix<i64>),
    /// Bytes.
    Bytes(Vec<u8>),
    /// Text values.
    Text(Vec<String>),
    /// The classes of a classifier, in its labels' form.
    Labels(Labels),
}

// ---- values (named parameters) -------------------------------------------------------------------------------------

/// A state handle given as a parameter value: a nested estimator. The core CLONES its settings when the estimator
/// that takes it is made, so the nested one may be dropped at once; a freed or foreign handle is refused by the core
/// in words (its state table checks every handle: never a dangling pointer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateRef {
    handle: i64,
}

/// One item of a list of estimators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Nested {
    /// An estimator.
    State(StateRef),
    /// `'drop'`, where the parameter takes it.
    Drop,
    /// `'passthrough'`, where the parameter takes it.
    Passthrough,
}

impl Nested {
    fn word(self) -> i64 {
        match self {
            Nested::State(s) => s.handle,
            Nested::Drop => sys::MOJOLEARN_HANDLE_DROP,
            Nested::Passthrough => sys::MOJOLEARN_HANDLE_PASSTHROUGH,
        }
    }
}

impl From<&Estimator> for Nested {
    fn from(e: &Estimator) -> Nested {
        Nested::State(e.state_ref())
    }
}

/// A dict value.
#[derive(Clone, Debug, PartialEq)]
pub enum Dict {
    /// Text keys (`class_weight={"a": 2.0}`).
    Text(Vec<(String, f64)>),
    /// Numeric keys (`class_weight={0: 1.0, 1: 3.0}`).
    Numbers(Vec<(f64, f64)>),
}

/// One parameter value: Python's int, float, bool, str, None, tuple of numbers, array, dict, estimator or list of
/// estimators. The core reads it as the parameter's schema says and refuses a value it does not take in Python's
/// words; nothing is checked here.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// `None`.
    None,
    /// An int, exact over all 64 bits.
    Int(i64),
    /// A float.
    Float(f64),
    /// A bool.
    Bool(bool),
    /// A str.
    Text(String),
    /// A tuple or list of numbers.
    Numbers(Vec<f64>),
    /// A float64 array, row-major: `cols` 0 is a vector.
    Array {
        /// The elements, row-major.
        data: Vec<f64>,
        /// Its columns (0: a vector).
        cols: usize,
    },
    /// A dict.
    Dict(Dict),
    /// A nested estimator (or `'drop'` / `'passthrough'`).
    Estimator(Nested),
    /// A list of estimators, named (`[(name, estimator), ...]`) or plain.
    EstimatorList {
        /// The names, one per item (None: a plain list).
        names: Option<Vec<String>>,
        /// The items.
        items: Vec<Nested>,
    },
}

impl Value {
    /// A row-major float64 matrix value (`rows` x `cols`; copied once into the value).
    pub fn array(data: &[f64], rows: usize, cols: usize) -> Result<Value> {
        shape_check(data.len(), rows, cols, "Value::array")?;
        Ok(Value::Array { data: data.to_vec(), cols })
    }

    /// A float64 vector value (copied once into the value).
    pub fn vector(data: &[f64]) -> Value {
        Value::Array { data: data.to_vec(), cols: 0 }
    }

    /// A plain list of estimators.
    pub fn estimators(items: &[Nested]) -> Value {
        Value::EstimatorList { names: None, items: items.to_vec() }
    }

    /// A list of (name, estimator) pairs.
    pub fn named_estimators(items: &[(&str, Nested)]) -> Value {
        Value::EstimatorList {
            names: Some(items.iter().map(|(n, _)| (*n).to_owned()).collect()),
            items: items.iter().map(|(_, e)| *e).collect(),
        }
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Value {
        Value::Int(v)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Value {
        Value::Int(i64::from(v))
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Value {
        Value::Float(v)
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Value {
        Value::Float(f64::from(v))
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Value {
        Value::Bool(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Value {
        Value::Text(v.to_owned())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Value {
        Value::Text(v)
    }
}
impl From<&[f64]> for Value {
    fn from(v: &[f64]) -> Value {
        Value::Numbers(v.to_vec())
    }
}
impl From<Vec<f64>> for Value {
    fn from(v: Vec<f64>) -> Value {
        Value::Numbers(v)
    }
}
impl From<Dict> for Value {
    fn from(v: Dict) -> Value {
        Value::Dict(v)
    }
}
impl From<Nested> for Value {
    fn from(v: Nested) -> Value {
        Value::Estimator(v)
    }
}
impl From<&Estimator> for Value {
    fn from(e: &Estimator) -> Value {
        Value::Estimator(Nested::from(e))
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Value {
        v.map_or(Value::None, Into::into)
    }
}

/// A key: a generated parameter name (static) or one a caller gave.
pub(crate) type Key = Cow<'static, CStr>;

/// Named values: what a builder sets (only the parameters given are sent; the core applies the rest's defaults).
#[derive(Clone, Debug, Default)]
pub struct Params {
    entries: Vec<(Key, Value)>,
    error: Option<Error>,
}

impl Params {
    /// No values.
    pub fn new() -> Self {
        Params::default()
    }

    /// Sets parameter `name` (its Python name) to `value`, replacing an earlier value of the same name.
    pub fn set(&mut self, name: &str, value: impl Into<Value>) -> &mut Self {
        match c_string(name, "a parameter name") {
            Ok(key) => self.put(Cow::Owned(key), value.into()),
            Err(e) => self.error = Some(e),
        }
        self
    }

    /// [`Params::set`], by value (for chaining).
    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.set(name, value);
        self
    }

    pub(crate) fn put_static(&mut self, key: &'static CStr, value: Value) {
        self.put(Cow::Borrowed(key), value);
    }

    fn put(&mut self, key: Key, value: Value) {
        // a builder sets a handful of parameters once per construction: a scan, never per row
        if let Some(entry) = self.entries.iter_mut().find(|(k, _)| k.as_ref() == key.as_ref()) {
            entry.1 = value;
        } else {
            self.entries.push((key, value));
        }
    }

    /// The number of values set.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when none is set.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn ready(&self) -> Result<()> {
        match &self.error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }
}

/// The optional inputs of a call: sample weights and the method's keywords (by their Python names; the core refuses
/// an unknown keyword in Python's words: `"<Class>.fit() got an unexpected keyword argument ..."`).
#[derive(Clone, Debug, Default)]
pub struct Options<'a> {
    sample_weight: Option<View<'a>>,
    keywords: Params,
}

impl<'a> Options<'a> {
    /// No weights, no keywords.
    pub fn new() -> Self {
        Options::default()
    }

    /// Sample weights, one per row (float32 or float64; borrowed, cast once by the core).
    pub fn sample_weight(mut self, weights: impl Into<View<'a>>) -> Self {
        self.sample_weight = Some(weights.into());
        self
    }

    /// One keyword of the method (`feature_importances`, `copy`, ...).
    pub fn keyword(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.keywords.set(name, value);
        self
    }

    fn weights(&self) -> (*const c_void, i64, i64) {
        match &self.sample_weight {
            Some(w) => (w.data, w.rows * w.cols, w.element()),
            None => (ptr::null(), 0, 0),
        }
    }
}

fn weights_of(options: Option<&Options<'_>>) -> (*const c_void, i64, i64) {
    options.map_or((ptr::null(), 0, 0), Options::weights)
}

/// The C arrays of n named values, built once per call; every pointer points into `self` or into the values it
/// borrows ('v), so they stay valid while it lives.
struct Packed<'v> {
    keys: Vec<*const c_char>,
    kinds: Vec<i64>,
    numbers: Vec<f64>,
    integers: Vec<i64>,
    texts: Vec<*const c_char>,
    tuples: Vec<*const f64>,
    handles: Vec<*const i64>,
    owned_text: Vec<CString>,
    owned_f64: Vec<Vec<f64>>,
    owned_i64: Vec<Vec<i64>>,
    _values: PhantomData<&'v Value>,
}

fn or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        ptr::null()
    } else {
        v.as_ptr()
    }
}

fn joined(parts: impl Iterator<Item = impl AsRef<str>>, what: &str) -> Result<CString> {
    let mut text = String::new();
    for (i, p) in parts.enumerate() {
        let p = p.as_ref();
        if p.contains('\u{1f}') {
            return Err(Error::adapter("ValueError", format!("{what} {p:?} holds the unit separator (0x1f)")));
        }
        if i > 0 {
            text.push('\u{1f}');
        }
        text.push_str(p);
    }
    c_string(&text, what)
}

impl<'v> Packed<'v> {
    fn empty() -> Self {
        Packed {
            keys: Vec::new(),
            kinds: Vec::new(),
            numbers: Vec::new(),
            integers: Vec::new(),
            texts: Vec::new(),
            tuples: Vec::new(),
            handles: Vec::new(),
            owned_text: Vec::new(),
            owned_f64: Vec::new(),
            owned_i64: Vec::new(),
            _values: PhantomData,
        }
    }

    fn params(params: &'v Params) -> Result<Self> {
        params.ready()?;
        let mut p = Packed::empty();
        for (key, value) in &params.entries {
            p.keys.push(key.as_ptr());
            p.push(value)?;
        }
        Ok(p)
    }

    fn values(values: &'v [Value]) -> Result<Self> {
        let mut p = Packed::empty();
        for value in values {
            p.push(value)?;
        }
        Ok(p)
    }

    fn row(&mut self, kind: i64, number: f64, integer: i64, text: *const c_char, tuple: *const f64, handles: *const i64) {
        self.kinds.push(kind);
        self.numbers.push(number);
        self.integers.push(integer);
        self.texts.push(text);
        self.tuples.push(tuple);
        self.handles.push(handles);
    }

    fn push(&mut self, value: &'v Value) -> Result<()> {
        let none = ptr::null();
        match value {
            Value::None => self.row(sys::MOJOLEARN_VALUE_NONE, 0.0, 0, none, ptr::null(), ptr::null()),
            Value::Int(v) => self.row(sys::MOJOLEARN_VALUE_INT, *v as f64, *v, none, ptr::null(), ptr::null()),
            Value::Float(v) => self.row(sys::MOJOLEARN_VALUE_FLOAT, *v, 0, none, ptr::null(), ptr::null()),
            Value::Bool(v) => {
                self.row(sys::MOJOLEARN_VALUE_BOOL, f64::from(u8::from(*v)), i64::from(*v), none, ptr::null(), ptr::null())
            }
            Value::Text(s) => {
                let c = c_string(s, "a text value")?;
                let text = c.as_ptr(); // the CString's heap buffer does not move when the CString is moved below
                self.owned_text.push(c);
                self.row(sys::MOJOLEARN_VALUE_TEXT, 0.0, 0, text, ptr::null(), ptr::null());
            }
            Value::Numbers(v) => self.row(sys::MOJOLEARN_VALUE_NUMBERS, 0.0, v.len() as i64, none, v.as_ptr(), ptr::null()),
            Value::Array { data, cols } => {
                self.row(sys::MOJOLEARN_VALUE_ARRAY, *cols as f64, data.len() as i64, none, data.as_ptr(), ptr::null())
            }
            Value::Dict(Dict::Text(entries)) => {
                let keys = joined(entries.iter().map(|(k, _)| k.as_str()), "a dict key")?;
                let values: Vec<f64> = entries.iter().map(|(_, v)| *v).collect();
                let (k, v) = (keys.as_ptr(), values.as_ptr());
                self.owned_text.push(keys);
                self.owned_f64.push(values);
                self.row(sys::MOJOLEARN_VALUE_DICT, 0.0, entries.len() as i64, k, v, ptr::null());
            }
            Value::Dict(Dict::Numbers(entries)) => {
                let mut flat: Vec<f64> = entries.iter().map(|(k, _)| *k).collect();
                flat.extend(entries.iter().map(|(_, v)| *v));
                let v = flat.as_ptr();
                self.owned_f64.push(flat);
                self.row(sys::MOJOLEARN_VALUE_DICT, 0.0, entries.len() as i64, none, v, ptr::null());
            }
            Value::Estimator(n) => self.row(sys::MOJOLEARN_VALUE_ESTIMATOR, 0.0, n.word(), none, ptr::null(), ptr::null()),
            Value::EstimatorList { names, items } => {
                let words: Vec<i64> = items.iter().map(|n| n.word()).collect();
                let names_ptr = match names {
                    Some(names) => {
                        let c = joined(names.iter(), "an estimator name")?;
                        let p = c.as_ptr();
                        self.owned_text.push(c);
                        p
                    }
                    None => none,
                };
                let h = words.as_ptr();
                self.owned_i64.push(words);
                self.row(sys::MOJOLEARN_VALUE_ESTIMATOR_LIST, 0.0, items.len() as i64, names_ptr, ptr::null(), h);
            }
        }
        Ok(())
    }

    fn n(&self) -> i64 {
        self.kinds.len() as i64
    }
    fn keys(&self) -> *const *const c_char {
        or_null(&self.keys)
    }
    fn kinds(&self) -> *const i64 {
        or_null(&self.kinds)
    }
    fn numbers(&self) -> *const f64 {
        or_null(&self.numbers)
    }
    fn integers(&self) -> *const i64 {
        or_null(&self.integers)
    }
    fn texts(&self) -> *const *const c_char {
        or_null(&self.texts)
    }
    fn tuples(&self) -> *const *const f64 {
        or_null(&self.tuples)
    }
    fn handles(&self) -> *const *const i64 {
        or_null(&self.handles)
    }
}

// ---- methods: what the core answers for a name, resolved once -----------------------------------------------------

/// What the core says of a method (mojolearn_estimator_method and _method_output).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MethodInfo {
    op: i64,
    fit_output: i64,
    inputs: i64,
    output: i64,
    output_dtype: i64,
    role: i64,
    query: i64,
    rank: i64,
}

impl MethodInfo {
    /// Its `MOJOLEARN_OP_*` operation.
    pub fn op(&self) -> i64 {
        self.op
    }

    /// Its `MOJOLEARN_INPUT_*` mask.
    pub fn inputs(&self) -> i64 {
        self.inputs
    }

    /// True when it takes y.
    pub fn takes_y(&self) -> bool {
        self.inputs & sys::MOJOLEARN_INPUT_Y != 0
    }

    /// True when its y is a classifier's labels (class codes, or numeric labels the core encodes).
    pub fn takes_class_codes(&self) -> bool {
        self.inputs & sys::MOJOLEARN_INPUT_Y_CODES != 0
    }

    /// True when its y may be numeric labels the core encodes.
    pub fn takes_numeric_labels(&self) -> bool {
        self.inputs & sys::MOJOLEARN_INPUT_Y_LABELS != 0
    }

    /// True when it takes sample weights.
    pub fn takes_sample_weight(&self) -> bool {
        self.inputs & sys::MOJOLEARN_INPUT_WEIGHTS != 0
    }

    /// Its query word, or -1.
    pub fn query(&self) -> i64 {
        self.query
    }

    fn flags(&self) -> i64 {
        if self.query >= 0 {
            (self.query + 1) & sys::MOJOLEARN_QUERY_MASK
        } else {
            0
        }
    }
}

fn lookup_method(estimator: &CStr, method: &CStr) -> Result<MethodInfo> {
    ensure_loaded()?;
    let mut s = MethodInfo::default();
    let rc = ffi(false, || {
        // SAFETY: estimator and method are NUL-terminated; name_buf NULL with cap 0 and count NULL (the header: "Every
        // output pointer may be NULL"); the seven other out-pointers are fields of the live local `s`.
        unsafe {
            sys::mojolearn_estimator_method(
                estimator.as_ptr(),
                method.as_ptr(),
                0,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                &mut s.op,
                &mut s.fit_output,
                &mut s.inputs,
                &mut s.output,
                &mut s.output_dtype,
                &mut s.role,
                &mut s.query,
            )
        }
    });
    check("estimator_method", rc)?;
    let (mut dtype, mut rank) = (0i64, 0i64);
    let rc = ffi(false, || {
        // SAFETY: as above; output 0 always exists ("A method of one output answers one output named as the method");
        // name_buf and n_outputs NULL ("Every pointer but method may be NULL").
        unsafe {
            sys::mojolearn_estimator_method_output(
                estimator.as_ptr(),
                method.as_ptr(),
                0,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                &mut dtype,
                &mut rank,
            )
        }
    });
    check("estimator_method_output", rc)?;
    s.rank = rank;
    Ok(s)
}

/// A generated method's lookup, made at its first call and kept for the process (the core's answer for a name never
/// changes within one library): every later call reads it with one atomic load, no name lookup.
pub(crate) struct MethodCell {
    estimator: &'static CStr,
    method: &'static CStr,
    info: OnceLock<Result<MethodInfo>>,
}

impl MethodCell {
    pub(crate) const fn new(estimator: &'static CStr, method: &'static CStr) -> Self {
        MethodCell { estimator, method, info: OnceLock::new() }
    }

    pub(crate) fn get(&self) -> Result<MethodInfo> {
        self.info.get_or_init(|| lookup_method(self.estimator, self.method)).clone()
    }
}

/// How a fit method's training output is sized before the fit (the manifest's shape rule).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Width {
    /// `[n]`: one column.
    One,
    /// `[n,d]`: the columns of X.
    XCols,
    /// `[n,t]`: the columns of y.
    YCols,
}

/// A warning a fit left (the core's text, as Python raises it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    category: WarningCategory,
    text: String,
}

impl Warning {
    /// Its class.
    pub fn category(&self) -> WarningCategory {
        self.category
    }

    /// Its text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.category.as_str(), self.text)
    }
}

/// The class of a [`Warning`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarningCategory {
    /// `UserWarning`.
    User,
    /// `RuntimeWarning`.
    Runtime,
    /// scikit-learn's `UndefinedMetricWarning`.
    UndefinedMetric,
    /// A category word this crate does not name.
    Other(i64),
}

impl WarningCategory {
    fn from_word(word: i64) -> Self {
        match word {
            sys::MOJOLEARN_NOTICE_CATEGORY_USER => WarningCategory::User,
            sys::MOJOLEARN_NOTICE_CATEGORY_RUNTIME => WarningCategory::Runtime,
            sys::MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC => WarningCategory::UndefinedMetric,
            other => WarningCategory::Other(other),
        }
    }

    /// Python's class name.
    pub fn as_str(self) -> &'static str {
        match self {
            WarningCategory::User => "UserWarning",
            WarningCategory::Runtime => "RuntimeWarning",
            WarningCategory::UndefinedMetric => "UndefinedMetricWarning",
            WarningCategory::Other(_) => "Warning",
        }
    }
}

/// A parameter's value as the core gives it back ([`Estimator::get_param`]).
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    /// `None`.
    None,
    /// An int.
    Int(i64),
    /// A float.
    Float(f64),
    /// A bool.
    Bool(bool),
    /// A str.
    Text(String),
    /// A nested estimator's handle, as given.
    Estimator(StateRef),
    /// A value of several elements (tuple, array, dict, list of estimators): its `MOJOLEARN_VALUE_*` kind and
    /// element count (the C call answers no elements).
    Elements {
        /// Its `MOJOLEARN_VALUE_*` kind.
        kind: i64,
        /// Its element count.
        count: i64,
    },
}

// ---- the estimator -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum LabelState {
    Unset,
    Core,
    Codes,
    Text(Vec<String>),
}

/// One core state made by name: an estimator of the schema, fitted in place. Dropping it frees the core state;
/// [`Estimator::close`] frees it and reports the status. `Send`, never `Sync`; no `Clone` (a state is one object of
/// the core: make another with the same parameters instead).
#[derive(Debug)]
pub struct Estimator {
    name: Key,
    family: i64,
    state: i64,
    mask: i64,
    labels: LabelState,
    warnings: Vec<Warning>,
    _one_thread_at_a_time: PhantomData<Cell<()>>,
}

/// y as the core takes it for one call, and what a fit leaves the labels as.
struct YArg {
    data: *const c_void,
    rows: i64,
    cols: i64,
    dtype: i64,
    classes: i64,
    labels: Option<LabelState>,
    _codes: Option<Vec<i32>>,
}

impl YArg {
    fn none() -> Self {
        YArg { data: ptr::null(), rows: 0, cols: 0, dtype: 0, classes: 0, labels: None, _codes: None }
    }

    fn view(v: View<'_>, classes: i64, labels: Option<LabelState>) -> Self {
        YArg { data: v.data, rows: v.rows, cols: v.cols, dtype: v.dtype, classes, labels, _codes: None }
    }

    fn codes(codes: Vec<i32>, classes: i64, labels: Option<LabelState>) -> Self {
        // the Vec's heap buffer does not move when it is moved into the struct
        let data = codes.as_ptr().cast::<c_void>();
        let rows = codes.len() as i64;
        YArg { data, rows, cols: 1, dtype: sys::MOJOLEARN_DTYPE_I32, classes, labels, _codes: Some(codes) }
    }

    fn borrowed_codes(codes: &[i32], classes: i64, labels: Option<LabelState>) -> Self {
        YArg {
            data: codes.as_ptr().cast::<c_void>(),
            rows: codes.len() as i64,
            cols: 1,
            dtype: sys::MOJOLEARN_DTYPE_I32,
            classes,
            labels,
            _codes: None,
        }
    }
}

/// Text labels into int32 codes over their sorted distinct values (one pass to collect, one sort of the distinct
/// values, one binary search per row): the language's own labels, as the header asks ("it passes int32 codes and
/// their class count").
fn encode_text(t: TextLabels<'_>) -> (Vec<i32>, Vec<String>) {
    let mut levels: Vec<&str> = (0..t.len()).map(|i| t.get(i)).collect();
    levels.sort_unstable();
    levels.dedup();
    let codes = (0..t.len()).map(|i| levels.binary_search(&t.get(i)).map_or(-1, |k| k as i32)).collect();
    (codes, levels.into_iter().map(str::to_owned).collect())
}

/// Text labels into the codes of the levels a fit saw (a score's y).
fn codes_of(t: TextLabels<'_>, levels: &[String]) -> Result<Vec<i32>> {
    (0..t.len())
        .map(|i| {
            let label = t.get(i);
            levels
                .binary_search_by(|l| l.as_str().cmp(label))
                .map(|k| k as i32)
                .map_err(|_| Error::adapter("ValueError", format!("y holds the label {label:?}, which the fit did not see")))
        })
        .collect()
}

fn texts_of(codes: &[i32], levels: &[String]) -> Result<Vec<String>> {
    codes
        .iter()
        .map(|&c| {
            usize::try_from(c)
                .ok()
                .and_then(|k| levels.get(k).cloned())
                .ok_or_else(|| Error::adapter("RuntimeError", format!("mojolearn core predicted class code {c}")))
        })
        .collect()
}

/// A RESULT handle, freed when dropped.
struct ResultHandle(i64);

impl Drop for ResultHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            let id = self.0;
            // SAFETY: a result handle the core minted for this call and nothing else frees; freeing 0 or a freed one
            // is nothing to free (header, mojolearn_result_free).
            let _ = ffi(false, || unsafe { sys::mojolearn_result_free(id) });
        }
    }
}

/// An output buffer of one call.
struct OutBuf {
    data: *mut c_void,
    rows: i64,
    cols: i64,
    dtype: i64,
}

impl OutBuf {
    fn none() -> Self {
        OutBuf { data: ptr::null_mut(), rows: 0, cols: 0, dtype: 0 }
    }

    fn of<T: Element>(data: &mut [T], rows: usize, cols: usize, dtype: i64) -> Self {
        OutBuf { data: data.as_mut_ptr().cast::<c_void>(), rows: rows as i64, cols: cols as i64, dtype }
    }
}

impl Estimator {
    /// An estimator of the schema by its Python class name, from named values (the core's constructor checks run now
    /// and refuse in Python's words; every other check runs at fit, as in Python).
    pub fn new(name: &str, params: &Params) -> Result<Estimator> {
        Estimator::make(Cow::Owned(c_string(name, "an estimator name")?), params)
    }

    pub(crate) fn make_static(name: &'static CStr, params: &Params) -> Result<Estimator> {
        Estimator::make(Cow::Borrowed(name), params)
    }

    fn make(name: Key, params: &Params) -> Result<Estimator> {
        ensure_loaded()?;
        let packed = Packed::params(params)?;
        let (mut family, mut state) = (0i64, 0i64);
        let rc = ffi(false, || {
            // SAFETY: name is NUL-terminated; packed holds n keys, kinds, numbers, integers, texts, tuples and handles
            // (each array n long, or NULL when n is 0), every pointer into storage `packed` or `params` owns, alive for
            // the call; the core borrows them for the call only (header "OWNERSHIP"); family and state are live locals.
            unsafe {
                sys::mojolearn_estimator_new_with_handles(
                    name.as_ptr(),
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                    &mut family,
                    &mut state,
                )
            }
        });
        check("estimator_new", rc)?;
        let mut est = Estimator {
            name,
            family,
            state,
            mask: 0,
            labels: LabelState::Unset,
            warnings: Vec::new(),
            _one_thread_at_a_time: PhantomData,
        };
        let mut mask = 0i64;
        let rc = ffi(false, || {
            // SAFETY: a live handle of `family` this call minted; mask a live local; devices and modes NULL (the
            // header: "Any pointer may be NULL (not all three)").
            unsafe { sys::mojolearn_member_capabilities(family, state, &mut mask, ptr::null_mut(), ptr::null_mut()) }
        });
        check("member_capabilities", rc)?; // on a refusal `est` is dropped here and its state freed
        est.mask = mask;
        Ok(est)
    }

    /// The Python class name it was made by.
    pub fn name(&self) -> &str {
        self.name.to_str().unwrap_or("")
    }

    /// Its `MOJOLEARN_FAMILY_*` member family.
    pub fn family(&self) -> i64 {
        self.family
    }

    /// Its handle as a parameter value of another estimator (a nested estimator).
    pub fn state_ref(&self) -> StateRef {
        StateRef { handle: self.state }
    }

    /// True when its family may run on several threads at once (`MOJOLEARN_GIL_FREE`): its calls take no lock.
    pub fn gil_free(&self) -> bool {
        self.mask & sys::MOJOLEARN_GIL_FREE != 0
    }

    /// Frees the core state now and reports the status (dropping it frees it too, without a status).
    pub fn close(mut self) -> Result<()> {
        let (family, state) = (self.family, self.state);
        self.state = 0;
        if state == 0 {
            return Ok(());
        }
        // SAFETY: a live handle of `family` owned by this value alone; it is cleared above, so Drop frees nothing.
        let rc = ffi(self.gil_free(), || unsafe { sys::mojolearn_member_free(family, state) });
        check("member_free", rc)
    }

    /// The warnings the last fit left, in Python's order and words.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// What the core says of method `method` (one lookup; the generated methods keep theirs).
    pub fn method_info(&self, method: &str) -> Result<MethodInfo> {
        lookup_method(&self.name, &c_string(method, "a method name")?)
    }

    /// True when the estimator has method `method`.
    pub fn has_method(&self, method: &str) -> bool {
        self.method_info(method).is_ok()
    }

    /// True when the estimator has fitted attribute `attribute`.
    pub fn has_attribute(&self, attribute: &str) -> bool {
        self.attribute_kind(attribute).is_ok()
    }

    /// The fitted digest: 64 lowercase hex digits over the fitted state, the same string as Python's `digest_` for
    /// the same fit. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs, so the same
    /// fit gives the same digest on every column. Refused in words in `fast` mode and for an unfitted state.
    pub fn digest(&self) -> Result<String> {
        let mut buf = [0u8; 65];
        let mut len = 0i64;
        let (family, state) = (self.family, self.state);
        let rc = ffi(self.gil_free(), || {
            // SAFETY: buf is 65 writable bytes and cap says so (the header asks cap >= 65); len a live local.
            unsafe { sys::mojolearn_member_digest(family, state, buf.as_mut_ptr().cast::<c_char>(), 65, &mut len) }
        });
        check("member_digest", rc)?;
        let n = (len.max(0) as usize).min(64);
        Ok(String::from_utf8_lossy(&buf[..n]).into_owned())
    }

    // ---- fit -----------------------------------------------------------------------------------------------------

    fn y_arg(&self, info: &MethodInfo, y: Option<Target<'_>>, partial: bool) -> Result<YArg> {
        let Some(y) = y else { return Ok(YArg::none()) };
        if !info.takes_y() {
            // scikit-learn's convention: a y given to an estimator that takes none is not read
            return Ok(YArg::none());
        }
        if info.takes_class_codes() {
            return Ok(match y {
                // numeric labels: the core encodes them (a partial_fit refuses them in the core's words)
                Target::Numeric(v) => YArg::view(v, sys::MOJOLEARN_CLASSES_LABELS, Some(LabelState::Core)),
                Target::Codes { codes, classes } => {
                    YArg::borrowed_codes(codes, classes as i64, Some(LabelState::Codes))
                }
                Target::Text(t) => match (&self.labels, partial) {
                    // a later batch keeps the classes of the first
                    (LabelState::Text(levels), true) => {
                        let codes = codes_of(t, levels)?;
                        YArg::codes(codes, levels.len() as i64, None)
                    }
                    _ => {
                        let (codes, levels) = encode_text(t);
                        let classes = levels.len() as i64;
                        YArg::codes(codes, classes, Some(LabelState::Text(levels)))
                    }
                },
            });
        }
        match y {
            Target::Numeric(v) => Ok(YArg::view(v, 0, None)),
            Target::Codes { codes, classes } => Ok(YArg::borrowed_codes(codes, classes as i64, None)),
            Target::Text(_) => Err(Error::adapter(
                "TypeError",
                format!("{}: y is numbers for this estimator; text labels are a classifier's", self.name()),
            )),
        }
    }

    fn fit_raw(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>, out: OutBuf) -> Result<()> {
        let partial = info.op == sys::MOJOLEARN_OP_PARTIAL_FIT;
        let yarg = self.y_arg(&info, y, partial)?;
        let (w, w_len, w_dtype) = weights_of(options);
        let packed = match options {
            Some(o) => Packed::params(&o.keywords)?,
            None => Packed::empty(),
        };
        let flags = if partial { sys::MOJOLEARN_OP_PARTIAL_FIT } else { 0 };
        let fit_output = if out.data.is_null() { 0 } else { info.fit_output };
        let (family, state) = (self.family, self.state);
        let rc = ffi(self.gil_free(), || {
            // SAFETY: a live handle of `family`; x, y and the weights point at caller slices (or codes this call owns)
            // holding rows x cols elements of their dtype words, borrowed for the call only ("OWNERSHIP"); dst is NULL
            // with 0 x 0 or a buffer of exactly dst_rows x dst_cols elements of dst_dtype that the call writes; the
            // keywords are `packed`'s n arrays (NULL when n is 0).
            unsafe {
                sys::mojolearn_member_fit(
                    family,
                    state,
                    x.data,
                    x.rows,
                    x.cols,
                    x.dtype,
                    yarg.data,
                    yarg.rows,
                    yarg.cols,
                    yarg.dtype,
                    w,
                    w_len,
                    w_dtype,
                    yarg.classes,
                    flags,
                    fit_output,
                    out.data,
                    out.rows,
                    out.cols,
                    out.dtype,
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                )
            }
        });
        check("member_fit", rc)?;
        if let Some(labels) = yarg.labels {
            self.labels = labels;
        } else if !partial {
            self.labels = LabelState::Unset;
        }
        self.collect_warnings()
    }

    pub(crate) fn fit_spec(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<()> {
        self.fit_raw(info, x, y, options, OutBuf::none())
    }

    pub(crate) fn fit_rows<T: Element>(
        &mut self,
        info: MethodInfo,
        x: View<'_>,
        y: Option<Target<'_>>,
        options: Option<&Options<'_>>,
        width: Width,
    ) -> Result<Matrix<T>> {
        let rows = x.rows();
        let cols = match width {
            Width::One => 1,
            Width::XCols => x.cols(),
            Width::YCols => y.map_or(1, |t| t.cols()) as usize,
        };
        let mut data = vec![T::default(); product(rows, cols)?];
        let out = OutBuf::of(&mut data, rows, cols, T::DTYPE);
        self.fit_raw(info, x, y, options, out)?;
        Ok(Matrix { data, rows, cols })
    }

    pub(crate) fn fit_labels(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<Labels> {
        let rows = x.rows();
        // the output's dtype is decided by the labels' form before the fit: float labels come back float64, integer
        // labels int64, text labels and codes as int32 codes
        match y {
            Some(Target::Numeric(v))
                if v.element() == sys::MOJOLEARN_DTYPE_F32 || v.element() == sys::MOJOLEARN_DTYPE_F64 =>
            {
                let mut data = vec![0f64; rows];
                self.fit_raw(info, x, y, options, OutBuf::of(&mut data, rows, 1, sys::MOJOLEARN_DTYPE_F64))?;
                Ok(Labels::F64(data))
            }
            Some(Target::Numeric(_)) => {
                let mut data = vec![0i64; rows];
                self.fit_raw(info, x, y, options, OutBuf::of(&mut data, rows, 1, sys::MOJOLEARN_DTYPE_I64))?;
                Ok(Labels::I64(data))
            }
            _ => {
                let mut data = vec![0i32; rows];
                self.fit_raw(info, x, y, options, OutBuf::of(&mut data, rows, 1, sys::MOJOLEARN_DTYPE_I32))?;
                self.codes_out(data)
            }
        }
    }

    fn codes_out(&self, codes: Vec<i32>) -> Result<Labels> {
        match &self.labels {
            LabelState::Text(levels) => Ok(Labels::Text(texts_of(&codes, levels)?)),
            _ => Ok(Labels::Codes(codes)),
        }
    }

    fn collect_warnings(&mut self) -> Result<()> {
        self.warnings.clear();
        if self.mask & sys::MOJOLEARN_CAN_NOTICES == 0 {
            return Ok(()); // a kind that leaves no warnings: no call
        }
        let (family, state, gil_free) = (self.family, self.state, self.gil_free());
        let mut count = 0i64;
        let rc = ffi(gil_free, || {
            // SAFETY: index -1 answers the count alone; buf, length and category NULL ("Every pointer may be NULL").
            unsafe {
                sys::mojolearn_estimator_notice(family, state, -1, ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut(), &mut count)
            }
        });
        check("estimator_notice", rc)?;
        for i in 0..count {
            let (mut len, mut category) = (0i64, 0i64);
            let rc = ffi(gil_free, || {
                // SAFETY: buf NULL asks the length alone; len and category live locals.
                unsafe {
                    sys::mojolearn_estimator_notice(family, state, i, ptr::null_mut(), 0, &mut len, &mut category, ptr::null_mut())
                }
            });
            check("estimator_notice", rc)?;
            let mut buf = vec![0u8; whole(len, "a warning's length")? + 1];
            let cap = buf.len() as i64;
            let rc = ffi(gil_free, || {
                // SAFETY: buf is len + 1 writable bytes and cap says so: the text and its NUL fit.
                unsafe {
                    sys::mojolearn_estimator_notice(family, state, i, buf.as_mut_ptr().cast::<c_char>(), cap, &mut len, &mut category, ptr::null_mut())
                }
            });
            check("estimator_notice", rc)?;
            buf.truncate((len.max(0) as usize).min(buf.len() - 1));
            self.warnings.push(Warning {
                category: WarningCategory::from_word(category),
                text: String::from_utf8_lossy(&buf).into_owned(),
            });
        }
        Ok(())
    }

    // ---- calls ---------------------------------------------------------------------------------------------------

    fn output_cols(&self, info: &MethodInfo, x: &View<'_>) -> Result<(usize, i64)> {
        let (mut cols, mut dtype) = (0i64, 0i64);
        let (family, state, op, features) = (self.family, self.state, info.op, x.cols);
        let rc = ffi(self.gil_free(), || {
            // SAFETY: a live handle; cols and dtype live locals.
            unsafe { sys::mojolearn_member_outputs(family, state, op, features, 0, &mut cols, &mut dtype) }
        });
        check("member_outputs", rc)?;
        Ok((whole(cols, "an output's columns")?, dtype))
    }

    /// One call: member_call, or member_call_named when the options carry keywords.
    fn call_raw(&self, info: &MethodInfo, x: &View<'_>, y: &YArg, out: &OutBuf, options: Option<&Options<'_>>, value: *mut f64) -> Result<()> {
        let (w, w_len, w_dtype) = weights_of(options);
        let (family, state, op, flags) = (self.family, self.state, info.op, info.flags());
        let keywords = options.map_or(false, |o| !o.keywords.is_empty());
        if !keywords {
            let rc = ffi(self.gil_free(), || {
                // SAFETY: a live handle; x, y and the weights point at slices of rows x cols elements of their dtype
                // words, borrowed for the call only; dst NULL with 0 x 0 or exactly dst_rows x dst_cols elements of
                // dst_dtype, written by the call; value NULL or a live f64.
                unsafe {
                    sys::mojolearn_member_call(
                        family, state, op, x.data, x.rows, x.cols, x.dtype, y.data, y.rows, y.cols, y.dtype, w, w_len,
                        w_dtype, out.data, out.rows, out.cols, out.dtype, flags, value,
                    )
                }
            });
            return check("member_call", rc);
        }
        let packed = match options {
            Some(o) => Packed::params(&o.keywords)?,
            None => Packed::empty(),
        };
        let n_dst = if out.data.is_null() { 0 } else { 1 };
        let dsts = [out.data];
        let ranks = [if info.rank == 1 { 1 } else { 2 }];
        let extents = [out.rows, out.cols];
        let shapes = [extents.as_ptr()];
        let dtypes = [out.dtype];
        let mut result = 0i64;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: as member_call above; the keywords are `packed`'s n arrays; no array block (n_arrays 0, its
            // pointers NULL); n_dst buffers described by the one-element rank, shape and dtype arrays above, each
            // shape pointing at `extents`; result a live local.
            unsafe {
                sys::mojolearn_member_call_named(
                    family,
                    state,
                    op,
                    x.data,
                    x.rows,
                    x.cols,
                    x.dtype,
                    y.data,
                    y.rows,
                    y.cols,
                    y.dtype,
                    w,
                    w_len,
                    w_dtype,
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    n_dst,
                    dsts.as_ptr(),
                    ranks.as_ptr(),
                    shapes.as_ptr(),
                    dtypes.as_ptr(),
                    flags,
                    value,
                    &mut result,
                )
            }
        });
        let _result = ResultHandle(result); // a method offered here keeps none; freed if one came back
        check("member_call_named", rc)
    }

    pub(crate) fn call_rows<T: Element>(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<Matrix<T>> {
        let (cols, _) = self.output_cols(&info, &x)?;
        let rows = x.rows();
        let mut data = vec![T::default(); product(rows, cols)?];
        let out = OutBuf::of(&mut data, rows, cols, T::DTYPE);
        self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut())?;
        Ok(Matrix { data, rows, cols })
    }

    pub(crate) fn call_into<T: Element>(&self, info: MethodInfo, x: View<'_>, dst: MatrixViewMut<'_, T>, options: Option<&Options<'_>>) -> Result<()> {
        let (cols, _) = self.output_cols(&info, &x)?;
        if dst.rows != x.rows() || dst.cols != cols {
            return Err(Error::adapter(
                "ValueError",
                format!("{}: the output is {} x {cols}, and dst is {} x {}", self.name(), x.rows(), dst.rows, dst.cols),
            ));
        }
        let dtype = T::DTYPE | layout_bit(dst.layout);
        let out = OutBuf::of(dst.data, dst.rows, dst.cols, dtype);
        self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut())
    }

    pub(crate) fn call_labels(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<Labels> {
        let (cols, dtype) = self.output_cols(&info, &x)?;
        let rows = x.rows();
        let n = product(rows, cols)?;
        match &self.labels {
            LabelState::Core if dtype == sys::MOJOLEARN_DTYPE_I64 || dtype == sys::MOJOLEARN_DTYPE_I32 => {
                let mut data = vec![0i64; n];
                let out = OutBuf::of(&mut data, rows, cols, sys::MOJOLEARN_DTYPE_I64);
                self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut())?;
                Ok(Labels::I64(data))
            }
            LabelState::Core => {
                let mut data = vec![0f64; n];
                let out = OutBuf::of(&mut data, rows, cols, sys::MOJOLEARN_DTYPE_F64);
                self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut())?;
                Ok(Labels::F64(data))
            }
            _ => {
                let mut data = vec![0i32; n];
                let out = OutBuf::of(&mut data, rows, cols, sys::MOJOLEARN_DTYPE_I32);
                self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut())?;
                self.codes_out(data)
            }
        }
    }

    pub(crate) fn call_scalar(&self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<f64> {
        let yarg = match y {
            None => YArg::none(),
            Some(Target::Numeric(v)) => YArg::view(v, 0, None),
            Some(Target::Codes { codes, .. }) => YArg::borrowed_codes(codes, 0, None),
            Some(Target::Text(t)) => match &self.labels {
                LabelState::Text(levels) => YArg::codes(codes_of(t, levels)?, 0, None),
                _ => {
                    return Err(Error::adapter(
                        "TypeError",
                        format!("{}: y is text labels, and the fit did not take text labels", self.name()),
                    ))
                }
            },
        };
        let mut value = f64::NAN;
        self.call_raw(&info, &x, &yarg, &OutBuf::none(), options, &mut value)?;
        Ok(value)
    }

    /// Fits by the method `fit` (by name: the generated structs call theirs without a lookup).
    pub fn fit<'a>(&mut self, x: impl Into<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<()> {
        let info = self.method_info("fit")?;
        self.fit_spec(info, x.into(), y, Some(options))
    }

    /// Calls method `method` by name: rows (by the core's output dtype and role), class labels, or one number (a
    /// score, which takes `y`).
    pub fn call<'a>(&self, method: &str, x: impl Into<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<Output> {
        let info = self.method_info(method)?;
        let x = x.into();
        if info.output == sys::MOJOLEARN_OUTPUT_SCALAR {
            return self.call_scalar(info, x, y, Some(options)).map(Output::Scalar);
        }
        if info.output != sys::MOJOLEARN_OUTPUT_ROWS || info.op == sys::MOJOLEARN_OP_FIT {
            return Err(Error::adapter(
                "TypeError",
                format!("{}.{method} gives no rows or score to a call: fit it with fit()", self.name()),
            ));
        }
        if info.role == sys::MOJOLEARN_ROLE_CLASS_CODES {
            return self.call_labels(info, x, Some(options)).map(Output::Labels);
        }
        Ok(match info.output_dtype {
            sys::MOJOLEARN_DTYPE_I32 => Output::I32(self.call_rows(info, x, Some(options))?),
            sys::MOJOLEARN_DTYPE_I64 => Output::I64(self.call_rows(info, x, Some(options))?),
            sys::MOJOLEARN_DTYPE_F64 => Output::F64(self.call_rows(info, x, Some(options))?),
            _ => Output::F32(self.call_rows(info, x, Some(options))?),
        })
    }

    /// Calls method `method` IN PLACE: the core reads `x` and writes the result back into the same buffer (an
    /// in-place transform, `copy=False`; the header's form: the caller's X given as dst).
    pub fn call_in_place<T: Element>(&self, method: &str, x: MatrixViewMut<'_, T>, options: &Options<'_>) -> Result<()> {
        let info = self.method_info(method)?;
        let dtype = T::DTYPE | layout_bit(x.layout);
        let out = OutBuf::of(x.data, x.rows, x.cols, dtype);
        let view = View { data: out.data.cast_const(), rows: out.rows, cols: out.cols, dtype, _borrow: PhantomData };
        self.call_raw(&info, &view, &YArg::none(), &out, Some(options), ptr::null_mut())
    }

    // ---- attributes ----------------------------------------------------------------------------------------------

    fn attribute_kind(&self, attribute: &str) -> Result<(CString, i64)> {
        let key = c_string(attribute, "an attribute name")?;
        let (mut rank, mut dtype) = (0i64, 0i64);
        let rc = ffi(false, || {
            // SAFETY: estimator and attribute are NUL-terminated; name_buf NULL with cap 0, count NULL; rank and dtype
            // live locals.
            unsafe {
                sys::mojolearn_estimator_attribute_info(self.name.as_ptr(), key.as_ptr(), 0, ptr::null_mut(), 0, ptr::null_mut(), &mut rank, &mut dtype)
            }
        });
        check("estimator_attribute_info", rc)?;
        Ok((key, dtype))
    }

    fn attr_size(&self, attribute: &CStr) -> Result<(usize, usize, i64)> {
        let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: dst NULL sizes the attribute; rows, cols and dtype live locals.
            unsafe {
                sys::mojolearn_estimator_attribute(self.name.as_ptr(), state, attribute.as_ptr(), ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype)
            }
        });
        check("estimator_attribute", rc)?;
        Ok((whole(rows, "an attribute's rows")?, whole(cols, "an attribute's columns")?, dtype))
    }

    fn attr_copy(&self, attribute: &CStr, dst: *mut c_void, bytes: usize, dst_dtype: i64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: dst is `bytes` writable bytes and dst_bytes says so (the core refuses a shorter buffer and
            // writes nothing); rows, cols and dtype live locals.
            unsafe {
                sys::mojolearn_estimator_attribute(self.name.as_ptr(), state, attribute.as_ptr(), dst, bytes as i64, dst_dtype, &mut rows, &mut cols, &mut dtype)
            }
        });
        check("estimator_attribute", rc)
    }

    pub(crate) fn attribute_matrix<T: Element>(&self, attribute: &CStr) -> Result<Matrix<T>> {
        let (rows, cols, _) = self.attr_size(attribute)?;
        let mut data = vec![T::default(); product(rows, cols)?];
        self.attr_copy(attribute, data.as_mut_ptr().cast::<c_void>(), data.len() * size_of::<T>(), T::DTYPE)?;
        Ok(Matrix { data, rows, cols })
    }

    pub(crate) fn attribute_f64(&self, attribute: &CStr) -> Result<f64> {
        let m = self.attribute_matrix::<f64>(attribute)?;
        m.as_slice().first().copied().ok_or_else(|| empty_attribute(attribute))
    }

    pub(crate) fn attribute_i64(&self, attribute: &CStr) -> Result<i64> {
        let m = self.attribute_matrix::<i64>(attribute)?;
        m.as_slice().first().copied().ok_or_else(|| empty_attribute(attribute))
    }

    pub(crate) fn attribute_bool(&self, attribute: &CStr) -> Result<bool> {
        Ok(self.attribute_i64(attribute)? != 0)
    }

    pub(crate) fn attribute_labels(&self, attribute: &CStr) -> Result<Labels> {
        if let LabelState::Text(levels) = &self.labels {
            return Ok(Labels::Text(levels.clone())); // the core holds the codes; the strings are this program's
        }
        let (rows, cols, dtype) = self.attr_size(attribute)?;
        let n = product(rows, cols)?;
        if dtype == sys::MOJOLEARN_DTYPE_I64 || dtype == sys::MOJOLEARN_DTYPE_I32 {
            let mut data = vec![0i64; n];
            self.attr_copy(attribute, data.as_mut_ptr().cast::<c_void>(), n * 8, sys::MOJOLEARN_DTYPE_I64)?;
            Ok(Labels::I64(data))
        } else {
            let mut data = vec![0f64; n];
            self.attr_copy(attribute, data.as_mut_ptr().cast::<c_void>(), n * 8, sys::MOJOLEARN_DTYPE_F64)?;
            Ok(Labels::F64(data))
        }
    }

    fn attr_bytes(&self, attribute: &CStr) -> Result<Vec<u8>> {
        let (rows, cols, _) = self.attr_size(attribute)?;
        let mut data = vec![0u8; product(rows, cols)?];
        self.attr_copy(attribute, data.as_mut_ptr().cast::<c_void>(), data.len(), -1)?;
        Ok(data)
    }

    pub(crate) fn attribute_text(&self, attribute: &CStr) -> Result<Vec<String>> {
        // UTF-8 values, each followed by a NUL byte (MOJOLEARN_DTYPE_TEXT)
        let bytes = self.attr_bytes(attribute)?;
        let body = bytes.strip_suffix(&[0u8]).unwrap_or(&bytes);
        if body.is_empty() && bytes.len() <= 1 {
            return Ok(Vec::new());
        }
        Ok(body.split(|b| *b == 0).map(|s| String::from_utf8_lossy(s).into_owned()).collect())
    }

    pub(crate) fn attribute_list(&self, attribute: &CStr) -> Result<Vec<Matrix<f64>>> {
        let mut items = 0i64;
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: NUL-terminated names; items a live local.
            unsafe { sys::mojolearn_estimator_attribute_items(self.name.as_ptr(), state, attribute.as_ptr(), &mut items) }
        });
        check("estimator_attribute_items", rc)?;
        let mut out = Vec::with_capacity(whole(items, "a list attribute's items").unwrap_or(0));
        for item in 0..items {
            let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
            let rc = ffi(self.gil_free(), || {
                // SAFETY: dst NULL sizes item `item` (0 .. items-1); rows, cols and dtype live locals.
                unsafe {
                    sys::mojolearn_estimator_attribute_item(self.name.as_ptr(), state, attribute.as_ptr(), item, ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype)
                }
            });
            check("estimator_attribute_item", rc)?;
            let (r, c) = (whole(rows, "an item's rows")?, whole(cols, "an item's columns")?);
            let mut data = vec![0f64; product(r, c)?];
            if !data.is_empty() {
                let bytes = (data.len() * 8) as i64;
                let dst = data.as_mut_ptr().cast::<c_void>();
                let rc = ffi(self.gil_free(), || {
                    // SAFETY: dst is `bytes` writable bytes of r x c float64 and dst_bytes says so.
                    unsafe {
                        sys::mojolearn_estimator_attribute_item(self.name.as_ptr(), state, attribute.as_ptr(), item, dst, bytes, sys::MOJOLEARN_DTYPE_F64, &mut rows, &mut cols, &mut dtype)
                    }
                });
                check("estimator_attribute_item", rc)?;
            }
            out.push(Matrix { data, rows: r, cols: c });
        }
        Ok(out)
    }

    /// Fitted attribute `attribute` by its Python name, in its stored dtype (the core says where it is stored and
    /// refuses an unknown name in Python's AttributeError words).
    pub fn attribute(&self, attribute: &str) -> Result<Attribute> {
        let (key, declared) = self.attribute_kind(attribute)?;
        if declared == -1 {
            return self.attribute_labels(&key).map(Attribute::Labels); // the labels' own dtype (classes_)
        }
        let (_, _, dtype) = self.attr_size(&key)?;
        Ok(match dtype {
            sys::MOJOLEARN_DTYPE_F32 => Attribute::F32(self.attribute_matrix(&key)?),
            sys::MOJOLEARN_DTYPE_F64 => Attribute::F64(self.attribute_matrix(&key)?),
            sys::MOJOLEARN_DTYPE_I32 => Attribute::I32(self.attribute_matrix(&key)?),
            sys::MOJOLEARN_DTYPE_I64 => Attribute::I64(self.attribute_matrix(&key)?),
            sys::MOJOLEARN_DTYPE_TEXT => Attribute::Text(self.attribute_text(&key)?),
            _ => Attribute::Bytes(self.attr_bytes(&key)?),
        })
    }

    // ---- scikit-learn's parameter calls (ABI 9) --------------------------------------------------------------------

    /// scikit-learn's `set_params`, before the fit: the values replace or join the state's own and the state is made
    /// again from them (its constructor checks run again; the handle stays the same).
    pub fn set_params(&mut self, params: &Params) -> Result<()> {
        let packed = Packed::params(params)?;
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: a live handle; packed's n arrays (NULL when n is 0), borrowed for the call only.
            unsafe {
                sys::mojolearn_estimator_set_params(
                    state,
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                )
            }
        });
        check("estimator_set_params", rc)
    }

    /// scikit-learn's `get_params()[key]`: the value the state was made with, else the parameter's default.
    pub fn get_param(&self, key: &str) -> Result<ParamValue> {
        let k = c_string(key, "a parameter name")?;
        let (mut kind, mut number, mut integer, mut handle) = (0i64, 0f64, 0i64, 0i64);
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: NUL-terminated key; text_buf NULL with cap 0 (a TEXT is read below with a buffer); the other
            // out-pointers live locals.
            unsafe { sys::mojolearn_estimator_get_param(state, k.as_ptr(), &mut kind, &mut number, &mut integer, ptr::null_mut(), 0, &mut handle) }
        });
        check("estimator_get_param", rc)?;
        Ok(match kind {
            sys::MOJOLEARN_VALUE_NONE => ParamValue::None,
            sys::MOJOLEARN_VALUE_INT => ParamValue::Int(integer),
            sys::MOJOLEARN_VALUE_FLOAT => ParamValue::Float(number),
            sys::MOJOLEARN_VALUE_BOOL => ParamValue::Bool(number != 0.0),
            sys::MOJOLEARN_VALUE_ESTIMATOR => ParamValue::Estimator(StateRef { handle }),
            sys::MOJOLEARN_VALUE_TEXT => {
                // the call answers no text length: one buffer of 4096 bytes (a parameter's text is a short word or
                // a path); a longer text is refused by the core in words, never cut
                let mut buf = vec![0u8; 4096];
                let cap = buf.len() as i64;
                let rc = ffi(self.gil_free(), || {
                    // SAFETY: buf is cap writable bytes; the core refuses (writing nothing) when the text and its
                    // NUL do not fit.
                    unsafe {
                        sys::mojolearn_estimator_get_param(state, k.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), buf.as_mut_ptr().cast::<c_char>(), cap, ptr::null_mut())
                    }
                });
                check("estimator_get_param", rc)?;
                let text = CStr::from_bytes_until_nul(&buf).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                ParamValue::Text(text)
            }
            other => ParamValue::Elements { kind: other, count: integer },
        })
    }

    /// One entry of a search's `param_grid`: dict `grid` of a list of dicts (0 for one dict), parameter `key`, its
    /// candidate values. Before the fit, once per (dict, key).
    pub fn grid(&mut self, grid: usize, key: &str, values: &[Value]) -> Result<()> {
        let k = c_string(key, "a parameter name")?;
        let packed = Packed::values(values)?;
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: NUL-terminated key; packed's n value arrays (no keys), borrowed for the call only.
            unsafe {
                sys::mojolearn_estimator_grid(
                    state,
                    grid as i64,
                    k.as_ptr(),
                    packed.n(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                )
            }
        });
        check("estimator_grid", rc)
    }

    /// Explicit folds of a `cv` parameter: fold `fold` (given in order 0, 1, ...) of train and test row numbers.
    pub fn folds(&mut self, fold: usize, train: &[i64], test: &[i64]) -> Result<()> {
        let state = self.state;
        let rc = ffi(self.gil_free(), || {
            // SAFETY: two caller slices of n_train and n_test int64 row numbers, borrowed for the call only.
            unsafe { sys::mojolearn_estimator_folds(state, fold as i64, train.as_ptr(), train.len() as i64, test.as_ptr(), test.len() as i64) }
        });
        check("estimator_folds", rc)
    }
}

fn empty_attribute(attribute: &CStr) -> Error {
    Error::adapter("ValueError", format!("attribute {} is empty", attribute.to_string_lossy()))
}

impl Drop for Estimator {
    fn drop(&mut self) {
        if self.state != 0 {
            let (family, state) = (self.family, self.state);
            self.state = 0;
            // SAFETY: a live handle of `family` owned by this value alone, freed exactly once (cleared above). The
            // status is not reported from a destructor: close() reports it.
            let _ = ffi(self.gil_free(), || unsafe { sys::mojolearn_member_free(family, state) });
        }
    }
}

// ---- functions (ABI 9) --------------------------------------------------------------------------------------------

/// A borrowed array argument of a function: rank 0 .. 8, row-major (a rank-2 matrix may be column-major).
#[derive(Clone, Copy, Debug)]
pub struct ArrayRef<'a> {
    data: *const c_void,
    rank: i64,
    shape: [i64; 8],
    dtype: i64,
    _borrow: PhantomData<&'a [u8]>,
}

impl<'a> ArrayRef<'a> {
    /// A row-major array of the given extents (refused when `data` does not hold their product, or above rank 8).
    pub fn new<T: Element>(data: &'a [T], shape: &[usize]) -> Result<Self> {
        if shape.len() > 8 {
            return Err(Error::adapter("ValueError", format!("an array has at most 8 axes; this one has {}", shape.len())));
        }
        let mut count = 1usize;
        let mut extents = [0i64; 8];
        for (k, &e) in shape.iter().enumerate() {
            count = product(count, e)?;
            extents[k] = e as i64;
        }
        if count != data.len() {
            return Err(Error::adapter("ValueError", format!("{} elements are not an array of shape {shape:?}", data.len())));
        }
        Ok(ArrayRef { data: data.as_ptr().cast::<c_void>(), rank: shape.len() as i64, shape: extents, dtype: T::DTYPE, _borrow: PhantomData })
    }
}

impl<'a, T: Element> From<&'a [T]> for ArrayRef<'a> {
    fn from(v: &'a [T]) -> ArrayRef<'a> {
        let mut shape = [0i64; 8];
        shape[0] = v.len() as i64;
        ArrayRef { data: v.as_ptr().cast::<c_void>(), rank: 1, shape, dtype: T::DTYPE, _borrow: PhantomData }
    }
}

impl<'a, T: Element> From<&'a Vec<T>> for ArrayRef<'a> {
    fn from(v: &'a Vec<T>) -> ArrayRef<'a> {
        v.as_slice().into()
    }
}

impl<'a, T: Element> From<MatrixView<'a, T>> for ArrayRef<'a> {
    fn from(m: MatrixView<'a, T>) -> ArrayRef<'a> {
        let mut shape = [0i64; 8];
        shape[0] = m.rows as i64;
        shape[1] = m.cols as i64;
        ArrayRef { data: m.data.as_ptr().cast::<c_void>(), rank: 2, shape, dtype: T::DTYPE | layout_bit(m.layout), _borrow: PhantomData }
    }
}

impl<'a, T: Element> From<&'a Matrix<T>> for ArrayRef<'a> {
    fn from(m: &'a Matrix<T>) -> ArrayRef<'a> {
        m.view().into()
    }
}

/// The elements of a function output.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayData {
    /// float32.
    F32(Vec<f32>),
    /// float64.
    F64(Vec<f64>),
    /// int32.
    I32(Vec<i32>),
    /// int64.
    I64(Vec<i64>),
    /// Bytes (uint8, or NUL-ended UTF-8 texts).
    U8(Vec<u8>),
}

/// An array output: its extents (row-major) and elements.
#[derive(Clone, Debug, PartialEq)]
pub struct NdArray {
    shape: Vec<usize>,
    data: ArrayData,
}

impl NdArray {
    /// Its extents.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Its elements, row-major.
    pub fn data(&self) -> &ArrayData {
        &self.data
    }

    /// Its elements, without a copy.
    pub fn into_data(self) -> ArrayData {
        self.data
    }
}

/// One output of a function.
#[derive(Clone, Debug, PartialEq)]
pub enum FunctionOutput {
    /// A number.
    Scalar(f64),
    /// An array.
    Array(NdArray),
}

/// The outputs of a function call, by name, in the function's order (an output that does not exist for the values
/// given is absent).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outputs {
    items: Vec<(String, FunctionOutput)>,
}

impl Outputs {
    /// Output `name`.
    pub fn get(&self, name: &str) -> Option<&FunctionOutput> {
        self.items.iter().find(|(n, _)| n == name).map(|(_, o)| o)
    }

    /// Output `name` as a number.
    pub fn scalar(&self, name: &str) -> Option<f64> {
        match self.get(name) {
            Some(FunctionOutput::Scalar(v)) => Some(*v),
            _ => None,
        }
    }

    /// The outputs in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &FunctionOutput)> {
        self.items.iter().map(|(n, o)| (n.as_str(), o))
    }

    /// The number of outputs.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

#[derive(Clone, Debug)]
struct FunctionMeta {
    id: i64,
    outputs: Vec<(CString, i64)>,
}

fn find_function(path: &CStr) -> Result<FunctionMeta> {
    ensure_loaded()?;
    let mut id = 0i64;
    // SAFETY: a NUL-terminated path; id a live local.
    let rc = ffi(false, || unsafe { sys::mojolearn_function_find(path.as_ptr(), &mut id) });
    check("function_find", rc)?;
    let mut n_outputs = 0i64;
    let rc = ffi(false, || {
        // SAFETY: an id the core answered; n_params, n_arrays, devices and modes NULL (counts the caller does not
        // need; the header lets a pointer be NULL as the other info calls do).
        unsafe { sys::mojolearn_function_describe(id, ptr::null_mut(), ptr::null_mut(), &mut n_outputs, ptr::null_mut(), ptr::null_mut()) }
    });
    check("function_describe", rc)?;
    let mut outputs = Vec::new();
    for k in 0..n_outputs {
        // the call answers no name length: 256 bytes hold a Python identifier; a longer one is refused in words
        let mut buf = [0u8; 256];
        let (mut kind, mut dtype, mut rank) = (0i64, 0i64, 0i64);
        let rc = ffi(false, || {
            // SAFETY: buf is 256 writable bytes and cap says so; the other out-pointers live locals.
            unsafe { sys::mojolearn_function_output(id, k, buf.as_mut_ptr().cast::<c_char>(), 256, &mut kind, &mut dtype, &mut rank) }
        });
        check("function_output", rc)?;
        let name = CStr::from_bytes_until_nul(&buf).map(CStr::to_owned).unwrap_or_default();
        outputs.push((name, kind));
    }
    Ok(FunctionMeta { id, outputs })
}

/// A generated function's id and output names, found at its first call and kept for the process (a call by id
/// looks nothing up).
pub(crate) struct FunctionCell {
    path: &'static CStr,
    meta: OnceLock<Result<FunctionMeta>>,
}

impl FunctionCell {
    pub(crate) const fn new(path: &'static CStr) -> Self {
        FunctionCell { path, meta: OnceLock::new() }
    }

    fn get(&self) -> Result<&FunctionMeta> {
        self.meta.get_or_init(|| find_function(self.path)).as_ref().map_err(Clone::clone)
    }
}

fn alloc_output(dtype: i64, count: usize) -> Result<(ArrayData, *mut c_void)> {
    let mut data = match dtype {
        sys::MOJOLEARN_DTYPE_F32 => ArrayData::F32(vec![0.0; count]),
        sys::MOJOLEARN_DTYPE_F64 => ArrayData::F64(vec![0.0; count]),
        sys::MOJOLEARN_DTYPE_I32 => ArrayData::I32(vec![0; count]),
        sys::MOJOLEARN_DTYPE_I64 => ArrayData::I64(vec![0; count]),
        sys::MOJOLEARN_DTYPE_U8 | sys::MOJOLEARN_DTYPE_TEXT => ArrayData::U8(vec![0; count]),
        other => {
            return Err(Error::adapter("NotImplementedError", format!("an output of dtype {other} has no Rust form in this crate yet")))
        }
    };
    // the Vec's heap buffer does not move when the enum is moved
    let p = match &mut data {
        ArrayData::F32(v) => v.as_mut_ptr().cast::<c_void>(),
        ArrayData::F64(v) => v.as_mut_ptr().cast::<c_void>(),
        ArrayData::I32(v) => v.as_mut_ptr().cast::<c_void>(),
        ArrayData::I64(v) => v.as_mut_ptr().cast::<c_void>(),
        ArrayData::U8(v) => v.as_mut_ptr().cast::<c_void>(),
    };
    Ok((data, p))
}

fn element_size(dtype: i64) -> usize {
    match dtype {
        sys::MOJOLEARN_DTYPE_F64 | sys::MOJOLEARN_DTYPE_I64 => 8,
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_I32 => 4,
        _ => 1,
    }
}

fn read_result(result: i64, name: &CStr) -> Result<NdArray> {
    let mut rank = 0i64;
    let mut extents = [0i64; 8];
    // SAFETY: a live result handle; a NUL-terminated field name; extents is 8 writable int64 (header: "shape[0 .. 7]").
    let rc = ffi(false, || unsafe { sys::mojolearn_result_shape(result, name.as_ptr(), &mut rank, extents.as_mut_ptr()) });
    check("result_shape", rc)?;
    let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
    // SAFETY: dst NULL sizes the field; rows, cols and dtype live locals.
    let rc = ffi(false, || unsafe { sys::mojolearn_result_get(result, name.as_ptr(), ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype) });
    check("result_get", rc)?;
    let count = product(whole(rows, "a result's rows")?, whole(cols, "a result's columns")?.max(1))?;
    let (data, p) = alloc_output(dtype, count)?;
    let bytes = (count * element_size(dtype)) as i64;
    if count > 0 {
        // SAFETY: p is `bytes` writable bytes of `count` elements of the stored dtype (dst_dtype -1 as stored).
        let rc = ffi(false, || unsafe { sys::mojolearn_result_get(result, name.as_ptr(), p, bytes, -1, &mut rows, &mut cols, &mut dtype) });
        check("result_get", rc)?;
    }
    let shape = extents[..whole(rank, "a result's rank")?.min(8)].iter().map(|&e| e.max(0) as usize).collect();
    Ok(NdArray { shape, data })
}

/// The values and arrays of one function call (the generated wrappers fill it).
#[derive(Debug, Default)]
pub(crate) struct FunctionCall<'a> {
    arrays: Vec<(Key, ArrayRef<'a>)>,
    params: Params,
}

impl<'a> FunctionCall<'a> {
    pub(crate) fn new() -> Self {
        FunctionCall { arrays: Vec::new(), params: Params::new() }
    }

    pub(crate) fn array(&mut self, key: &'static CStr, array: ArrayRef<'a>) {
        self.arrays.push((Cow::Borrowed(key), array));
    }

    pub(crate) fn value(&mut self, key: &'static CStr, value: Value) {
        self.params.put_static(key, value);
    }

    pub(crate) fn keyword(&mut self, name: &str, value: Value) {
        self.params.set(name, value);
    }

    pub(crate) fn run(&self, cell: &FunctionCell) -> Result<Outputs> {
        let meta = cell.get()?;
        let packed = Packed::params(&self.params)?;
        let keys: Vec<*const c_char> = self.arrays.iter().map(|(k, _)| k.as_ptr()).collect();
        let datas: Vec<*const c_void> = self.arrays.iter().map(|(_, a)| a.data).collect();
        let ranks: Vec<i64> = self.arrays.iter().map(|(_, a)| a.rank).collect();
        let shapes: Vec<*const i64> = self.arrays.iter().map(|(_, a)| a.shape.as_ptr()).collect();
        let dtypes: Vec<i64> = self.arrays.iter().map(|(_, a)| a.dtype).collect();
        let n_arrays = self.arrays.len() as i64;
        let n_out = meta.outputs.len();
        let mut out_ranks = vec![0i64; n_out];
        let mut out_shapes = vec![0i64; n_out * 8];
        let mut out_dtypes = vec![0i64; n_out];
        let (ranks_w, shapes_w, dtypes_w) = (out_ranks.as_mut_ptr(), out_shapes.as_mut_ptr(), out_dtypes.as_mut_ptr());
        let id = meta.id;
        let rc = ffi(false, || {
            // SAFETY: packed's n value arrays; n_arrays keys, ranks and shape pointers (each at 8 extents an ArrayRef
            // owns); out_ranks / out_dtypes n_outputs and out_shapes n_outputs * 8 writable words (header,
            // mojolearn_function_outputs). No data is read.
            unsafe {
                sys::mojolearn_function_outputs(
                    id,
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                    n_arrays,
                    or_null(&keys),
                    or_null(&ranks),
                    or_null(&shapes),
                    ranks_w,
                    shapes_w,
                    dtypes_w,
                )
            }
        });
        check("function_outputs", rc)?;
        // one buffer per array output whose extents the inputs give; a data-sized one is kept in the RESULT
        let mut buffers: Vec<Option<ArrayData>> = Vec::with_capacity(n_out);
        let mut dsts: Vec<*mut c_void> = vec![ptr::null_mut(); n_out];
        let mut dst_shapes: Vec<*const i64> = Vec::with_capacity(n_out);
        let mut n_scalars = 0usize;
        for k in 0..n_out {
            dst_shapes.push(out_shapes[k * 8..].as_ptr());
            let kind = meta.outputs[k].1;
            if kind == sys::MOJOLEARN_OUTPUT_KIND_SCALAR {
                n_scalars += 1;
                buffers.push(None);
                continue;
            }
            let rank = out_ranks[k].clamp(0, 8) as usize;
            let extents = &out_shapes[k * 8..k * 8 + rank];
            if kind == sys::MOJOLEARN_OUTPUT_KIND_ARRAY && out_dtypes[k] >= 0 && extents.iter().all(|&e| e >= 0) {
                let count = extents.iter().try_fold(1usize, |acc, &e| product(acc, e as usize))?;
                let (data, p) = alloc_output(out_dtypes[k], count)?;
                dsts[k] = p;
                buffers.push(Some(data));
            } else {
                buffers.push(None);
            }
        }
        let mut values = vec![f64::NAN; n_scalars];
        let values_w = if values.is_empty() { ptr::null_mut() } else { values.as_mut_ptr() };
        let mut result = 0i64;
        let rc = ffi(false, || {
            // SAFETY: as mojolearn_function_outputs above, plus the arrays' data pointers (caller slices of their
            // shapes and dtypes, borrowed for the call); dsts[k] NULL or a buffer of exactly the extents and dtype the
            // core answered for output k; values n_scalars writable doubles; result a live local.
            unsafe {
                sys::mojolearn_function_call(
                    id,
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                    n_arrays,
                    or_null(&keys),
                    or_null(&datas),
                    or_null(&ranks),
                    or_null(&shapes),
                    or_null(&dtypes),
                    n_out as i64,
                    or_null(&dsts),
                    or_null(&out_ranks),
                    or_null(&dst_shapes),
                    or_null(&out_dtypes),
                    values_w,
                    n_scalars as i64,
                    &mut result,
                )
            }
        });
        let result = ResultHandle(result);
        check("function_call", rc)?;
        let mut items = Vec::with_capacity(n_out);
        let mut scalar = 0usize;
        for (k, buffer) in buffers.into_iter().enumerate() {
            let (name, kind) = &meta.outputs[k];
            let shown = name.to_string_lossy().into_owned();
            if *kind == sys::MOJOLEARN_OUTPUT_KIND_SCALAR {
                let v = values[scalar];
                scalar += 1;
                if out_dtypes[k] >= 0 {
                    items.push((shown, FunctionOutput::Scalar(v)));
                }
                continue;
            }
            match buffer {
                Some(data) => {
                    let rank = out_ranks[k].clamp(0, 8) as usize;
                    let shape = out_shapes[k * 8..k * 8 + rank].iter().map(|&e| e as usize).collect();
                    items.push((shown, FunctionOutput::Array(NdArray { shape, data })));
                }
                None if result.0 != 0 && out_dtypes[k] >= 0 => {
                    items.push((shown, FunctionOutput::Array(read_result(result.0, name)?)));
                }
                None => {} // absent for these values
            }
        }
        Ok(Outputs { items })
    }
}

/// Calls the public function at `path` (`"metrics.r2_score"`) by name, with arrays and values by their Python names
/// (the generated wrappers do the same with the path found once).
pub fn call_function(path: &str, arrays: &[(&str, ArrayRef<'_>)], values: &[(&str, Value)]) -> Result<Outputs> {
    let path = c_string(path, "a function path")?;
    let meta = find_function(&path)?;
    let cell = FunctionCell { path: c"", meta: OnceLock::new() };
    let _ = cell.meta.set(Ok(meta));
    let mut call = FunctionCall::new();
    for (k, a) in arrays {
        call.arrays.push((Cow::Owned(c_string(k, "an array name")?), *a));
    }
    for (k, v) in values {
        call.keyword(k, v.clone());
    }
    call.run(&cell)
}

// ---- constants -----------------------------------------------------------------------------------------------------

/// A public constant that is a table (nested lists and dicts): its value, as data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstValue {
    /// `None`.
    None,
    /// A bool.
    Bool(bool),
    /// An int.
    Int(i64),
    /// A float.
    Float(f64),
    /// A str.
    Text(&'static str),
    /// A list or tuple.
    List(&'static [ConstValue]),
    /// A dict with text keys, in order.
    Dict(&'static [(&'static str, ConstValue)]),
}

// ---- the optional ndarray views ------------------------------------------------------------------------------------

#[cfg(feature = "ndarray")]
mod ndarray_views {
    use super::{Error, MatrixView, Result, Target, View};
    use super::Element;

    fn strided() -> Error {
        Error::adapter(
            "ValueError",
            "a strided ndarray view has no borrowed form: pass a contiguous (C or Fortran order) view, or copy it \
             with .as_standard_layout()",
        )
    }

    /// A C-order view is a row-major view and a Fortran-order view a column-major one, both without a copy; a strided
    /// view is refused (a `From` would have to hide a copy or panic).
    impl<'a, T: Element> TryFrom<ndarray::ArrayView2<'a, T>> for MatrixView<'a, T> {
        type Error = Error;

        fn try_from(a: ndarray::ArrayView2<'a, T>) -> Result<MatrixView<'a, T>> {
            let (rows, cols) = a.dim();
            if let Some(s) = a.to_slice() {
                return MatrixView::new(s, rows, cols);
            }
            match a.reversed_axes().to_slice() {
                Some(s) => MatrixView::column_major(s, rows, cols),
                None => Err(strided()),
            }
        }
    }

    impl<'a, T: Element> TryFrom<ndarray::ArrayView1<'a, T>> for View<'a> {
        type Error = Error;

        fn try_from(a: ndarray::ArrayView1<'a, T>) -> Result<View<'a>> {
            a.to_slice().map(View::from).ok_or_else(strided)
        }
    }

    impl<'a, T: Element> TryFrom<ndarray::ArrayView2<'a, T>> for View<'a> {
        type Error = Error;

        fn try_from(a: ndarray::ArrayView2<'a, T>) -> Result<View<'a>> {
            MatrixView::try_from(a).map(View::from)
        }
    }

    impl<'a, T: Element> TryFrom<ndarray::ArrayView1<'a, T>> for Target<'a> {
        type Error = Error;

        fn try_from(a: ndarray::ArrayView1<'a, T>) -> Result<Target<'a>> {
            View::try_from(a).map(Target::Numeric)
        }
    }
}
