// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
//! - labels: a classifier takes NUMERIC labels or TEXT labels ([`PackedText`]: the strings copied once into one
//!   buffer of NUL-ended UTF-8 values, capi/mojolearn_core.h "THE LABELS RULE"), and the core encodes them, keeps
//!   `classes_` and answers predictions; or class codes 0 .. classes-1. The adapter encodes, routes and maps nothing
//!   (ABI 14: y goes as given, MOJOLEARN_CLASSES_GIVEN; a prediction on text labels is the labels the core writes,
//!   [`TextLabels`]);
//! - outputs: THE PRESENTED FORM (ABI 14: mojolearn_member_output_form with the call's flags and X's rows: ask,
//!   allocate the rows x columns of the dtype it answers, call; TEXT labels answered in a RESULT); a fit's output is
//!   asked of the state before the fit. No width, dtype or label map here;
//! - errors: a nonzero return becomes [`Error`] with the core's whole text (`"ValueError: ..."`) and its class word
//!   as [`ErrorKind`], read on the same thread before any other C call; nothing here panics on a refusal;
//! - lifetime: [`Estimator`] owns its core state; `Drop` frees it exactly once, [`Estimator::release`] frees it and
//!   reports the status;
//! - threads, exactly as capi/mojolearn_core.h "THREADS" states them: the info calls, every schema read and every
//!   function-description read, construction, free and the RESULT reads take no lock here (the core's own tables
//!   lock what they must); "ONE STATE IS USED FROM ONE THREAD AT A TIME", so an [`Estimator`] is `Send` and never
//!   `Sync`; the ONE PROCESS-WIDE LOCK (a kind without MOJOLEARN_GIL_FREE, every function call, every load, the verify)
//!   is taken by the core itself (core/process_lock.mojo, wave 6 decision 5): this crate takes none and decides
//!   nothing about it. "A nested handle given to a construction is read ... during the call: do not free or fit that
//!   nested state on another thread during it": a state handed out as a [`StateRef`] gets a use lock, held by its own
//!   calls and free and by every call that passes the [`StateRef`] (all such locks in one order).
//!
//! Every `unsafe` block of the crate is in this file, each with the header's invariant it relies on.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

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

/// A refusal: the core's text (or this adapter's, in the same form), its class word and its FIELDS: the named values a
/// refusal carries besides its message (an import refusal's `source`, the path it was given, as Python's
/// `UnsupportedModel.source`) and the constructs an import refused. Every part is the CORE's answer
/// (mojolearn_core_last_error_result, lane adopt-rust-mojo B8 / R7): this crate parses no refusal text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    stale_form: bool,
    kind: ErrorKind,
    text: String,
    fields: Vec<(String, String)>,
    /// (name, op, why) of each construct an import refused, op None for a value: the RESULT's "problems" tuples
    problems: Vec<(String, Option<String>, String)>,
    /// what a refused function had warned of before its refusal
    warnings: Vec<Warning>,
}

/// The result of every fallible call of this crate.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// The value of the refusal's field `name` (`"source"`: the path an import refusal was given), or None.
    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// What the refusal is, for a program: the core's stable identifier (`"INVALID_ARGUMENT"`, `"NOT_FITTED"`, ...). The
    /// fields `"operation"`, `"argument"`, `"reason"`, `"supported"` and `"see"` ([`Error::field`]) say more, empty where
    /// the refusal states none.
    pub fn code(&self) -> &str {
        match self.field("error") {
            Some(own) if !own.is_empty() => own,
            _ => crate::estimators::error_word(self.kind.as_str()),
        }
    }

    /// Every field of the refusal (name, value), in the core's order (the "@problem" lines are [`Error::problems`]).
    pub fn fields(&self) -> &[(String, String)] {
        &self.fields
    }

    /// The constructs an import refused (Python's `UnsupportedModel.problems`), in graph order: (name, op, why), op
    /// None for a value, as the core answers them (its "problems" tuples); empty for any other refusal.
    pub fn problems(&self) -> Vec<(&str, Option<&str>, &str)> {
        self.problems.iter().map(|(n, o, w)| (n.as_str(), o.as_deref(), w.as_str())).collect()
    }

    /// The warnings a refused function gave before its refusal (`cross_val_score`'s fits), in the order Python raises
    /// them; empty for any other refusal (a refused fit's are its model's warnings).
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// An error this adapter raises itself (a buffer that cannot hold its shape, a text with a NUL byte, ...), in the
    /// core's form `"<Class>: <message>"`: its class word given, never read back from the text.
    pub(crate) fn adapter(class: &str, message: impl fmt::Display) -> Error {
        Error { stale_form: false, kind: ErrorKind::from_word(class), text: format!("{class}: {message}"), fields: Vec::new(), problems: Vec::new(), warnings: Vec::new() }
    }

    /// The class word of the refusal (the core's "kind": `ErrorKind::Other("Error")` when its text names none).
    pub fn kind(&self) -> &ErrorKind {
        &self.kind
    }

    /// The whole text, class word included, exactly as the core wrote it, without its field lines ([`Error::field`]).
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The text after the class word (the whole text when it does not begin with it).
    pub fn message(&self) -> &str {
        self.text.strip_prefix(self.kind.as_str()).and_then(|rest| rest.strip_prefix(": ")).unwrap_or(&self.text)
    }
}

// (Deleted, lane fields-form: `text_field_raw`, the raw two-call read of a TEXT word field shared by refusal_field and
// form_word; ResultRead::text_word answers the same from the RESULT's one read, and ResultRead::raw reads it with no
// `check`.)

// (Deleted, lane fields-form: `refusal_field`, one refusal part by a sizing and a copy call; core_error reads every
// part from the refusal's one read, ResultRead::text_word.)

// (Deleted, lane fields-form: `refusal_names`, the refusal's names by mojolearn_result_form and two
// mojolearn_result_name calls each; core_error reads them from the refusal's one read, ResultRead::raw.)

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

/// The calling thread's refusal after a nonzero return, AS THE CORE PARTS IT (mojolearn_core_last_error_result, ABI 15,
/// lane adopt-rust-mojo B8 / R7: "kind", "message" (the text before its field lines), every "@name" field, "problems"
/// (name, op, why) tuples), read at once on the same thread (the core keeps one refusal per thread and a later call may
/// replace it), the RESULT freed. The RESULT's few field reads replace the two text reads, on the refusal path only
/// (nothing on success). (Deleted: `split_fields`
/// and `Error::from_text`, this crate's parse of the "Class: message\n@name: value\n@problem: a\tb\tc" text.)
fn core_error(what: &str, rc: i64) -> Error {
    let mut handle = 0i64;
    // SAFETY: handle a live local (rc 0 with *result 0 when the thread holds no refusal).
    let got = unsafe { sys::mojolearn_core_last_error_result(&mut handle) };
    if got != 0 || handle == 0 {
        return Error::adapter("RuntimeError", format!("mojolearn core: {what} failed (code {rc}) with no error text"));
    }
    let result = ResultHandle(handle); // freed when it goes, on every path below
    // (lane fields-form: the refusal's ONE read, RAW (no `check`: no second refusal read while this one is built), every
    // part copied from it; was a form call, two calls per name and two per text part. A failed read: no parts)
    let Ok(read) = ResultRead::raw(result.0) else {
        return Error::adapter("RuntimeError", format!("mojolearn core: {what} failed (code {rc}) and its refusal could not be read"));
    };
    let field = |name: &str| read.text_word(name);
    let text = |name: &str| field(name).flatten().unwrap_or_default();
    let kind = ErrorKind::from_word(&text("kind"));
    let message = text("message");
    let mut fields = Vec::new();
    for name in read.public_names() {
        // driver-loop: over the refusal's few fields; "kind" / "message" / "text" and the nested "problems" are parts
        if matches!(name.as_str(), "kind" | "message" | "text") || name.contains('.') {
            continue;
        }
        if let Some(Some(value)) = field(&name) {
            fields.push((name, value));
        }
    }
    let mut problems = Vec::new();
    for i in 0.. {
        // driver-loop: over an import refusal's problems (a few); the first absent tuple ends them
        let part = |p: usize| field(&format!("problems.{i}.{p}"));
        let (Some(name), Some(op), Some(why)) = (part(0), part(1), part(2)) else { break };
        problems.push((name.unwrap_or_default(), op, why.unwrap_or_default()));
    }
    Error { stale_form: rc == sys::MOJOLEARN_FORM_STALE, kind, text: message, fields, problems, warnings: Vec::new() }
}

/// `n` zeroed elements, or an error naming `what` when they cannot be allocated (a size the core answers is never
/// trusted to fit: no capacity-overflow panic, no abort).
fn zeroed<T: Copy + Default>(n: usize, what: &str) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::adapter("MemoryError", format!("{what}: {n} elements cannot be allocated")))?;
    v.resize(n, T::default());
    Ok(v)
}

/// A size as the header's int64 word (a size this machine holds but C's int64 does not is refused, never cut).
fn word(n: usize, what: &str) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::adapter("ValueError", format!("{what} = {n} does not fit the C library's int64")))
}

/// The byte count of `n` elements of `size` bytes, as the header's int64 word.
fn byte_word(n: usize, size: usize, what: &str) -> Result<i64> {
    word(product(n, size)?, what)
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

// ---- the locks (the header's THREADS rule) ------------------------------------------------------------------------
//
// THE PROCESS-WIDE LOCK IS THE CORE'S (wave 6 decision 5, core/process_lock.mojo): the core takes it itself for every
// call naming a state of a kind without MOJOLEARN_GIL_FREE, every function call, every load and the verify. (Deleted,
// lane g1-size2: this adapter's PROCESS_LOCK, `kind_lock`, `ffi` and the `lock` fields of Estimator / FunctionMeta;
// every C call is made directly.) What stays here is the caller's side: ONE STATE ONE THREAD.

/// The USE LOCK of one state that has been handed out as a nested value ([`StateRef`]). capi/mojolearn_core.h "THREADS":
/// "A nested handle given to a construction is read (its settings cloned) during the call: do not free or fit that
/// nested state on another thread during it", and "ONE STATE IS USED FROM ONE THREAD AT A TIME ... (a mutex per state
/// handle in the adapter)". An [`Estimator`] is never `Sync`, so its owner is one thread at a time; but a [`StateRef`] is
/// a plain value that another thread may hold, and every call that passes it (a construction, set_params, grid, a
/// method's or a function's keywords) makes the core read that state. So the state gets this lock the first time a
/// [`StateRef`] of it is made: from then on every C call naming the state, its free, and every call passing a
/// [`StateRef`] of it hold it. A state never handed out has none and pays one atomic load per C call (`OnceLock::get`).
type StateLock = Arc<Mutex<()>>;

/// The held use locks of one C call (see [`StateLock`]): the named state's own, or, when the call also passes nested
/// states, every one of them, taken in ONE ORDER (by address, each once) so two calls that pass each other's states
/// cannot deadlock. State locks are always taken before the core's process lock (taken inside the C call) and never
/// while it is held.
struct StateGuards<'l> {
    _one: Option<MutexGuard<'l, ()>>,
    _many: Vec<MutexGuard<'l, ()>>,
}

fn lock_states<'l>(own: Option<&'l StateLock>, nested: &[&'l StateLock]) -> StateGuards<'l> {
    let take = |l: &'l StateLock| l.lock().unwrap_or_else(PoisonError::into_inner);
    if nested.is_empty() {
        // the common call: the named state's lock if it was ever handed out, no allocation
        return StateGuards { _one: own.map(take), _many: Vec::new() };
    }
    let mut locks: Vec<&'l StateLock> = own.into_iter().chain(nested.iter().copied()).collect();
    locks.sort_by_key(|l| Arc::as_ptr(*l));
    locks.dedup_by(|a, b| Arc::ptr_eq(*a, *b));
    StateGuards { _one: None, _many: locks.into_iter().map(take).collect() }
}

// ---- the library: load check and column ----------------------------------------------------------------------------

static LOADED: OnceLock<Result<()>> = OnceLock::new();

// This runtime is written for the C API version 14 (lane W2-GEN T-CR: mojolearn_estimator_class, MOJOLEARN_OP_NAMES
// with a RESULT, MOJOLEARN_VALUE_LENT, the ABI 11 dtypes; lane CORE-VERIFY: the core verify, `verify_columns`; lane
// adapters2, ABI 14: the strided descriptor, y as given, the presented forms, the TREE value, the one-call
// construction, the device word): a -sys crate of another header does not compile with it, and a linked library of
// another version is refused at the first call (ensure_loaded).
const _: () = assert!(sys::MOJOLEARN_CORE_ABI_VERSION == 17);

/// Refuses, once per process, a library of another C API version or another estimator schema than the one this
/// crate was generated from (every construction and function lookup asks; after the first it is one atomic load).
pub(crate) fn ensure_loaded() -> Result<()> {
    LOADED
        .get_or_init(|| {
            // SAFETY: an info function with no argument and no pointer (header "info").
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

/// A device as the core's device word (ABI 14, lane adapters2; core-admission row 22: mojolearn_device_word): None is
/// Python's None (the library's own column), a [`Device`] its text; the core answers the word (and refuses any other
/// text in the constructor's words). No device word is decided here.
pub fn device_word(device: Option<Device>) -> Result<i64> {
    let text = device.map(|d| c_string(d.as_str(), "a device")).transpose()?;
    let mut word = 0i64;
    // SAFETY: device NULL (None) or a NUL-terminated text; is_text 1; word a live local ("Any time, any thread").
    let rc = unsafe { sys::mojolearn_device_word(text.as_ref().map_or(ptr::null(), |t| t.as_ptr()), 1, &mut word) };
    check("device_word", rc)?;
    Ok(word)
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
        // the words are the manifest's vendor_codes (generated: crate::estimators::vendor_word), not a table here
        crate::estimators::vendor_word(match self {
            Vendor::Cpu => sys::MOJOLEARN_VENDOR_CPU,
            Vendor::Metal => sys::MOJOLEARN_VENDOR_METAL,
            Vendor::Cuda => sys::MOJOLEARN_VENDOR_CUDA,
            Vendor::Hip => sys::MOJOLEARN_VENDOR_HIP,
        })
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
    column_of(device, vendor, mode)
}

/// The package version this library was generated with (mojolearn_core_version, ABI 10): the Python package's version
/// file, read by the core's generator.
pub fn core_version() -> Result<String> {
    ensure_loaded()?;
    // SAFETY: buf NULL with cap 0 asks the length, else buf is cap writable bytes (answer_bytes); len a live local.
    answer_text("core_version", |buf, cap, len| unsafe { sys::mojolearn_core_version(buf, cap, len) })
}

/// The bytes of a text of `len` bytes and its NUL (the text buffer protocol's second call).
fn text_size(len: i64, what: &str) -> Result<usize> {
    whole(len, what)?
        .checked_add(1)
        .ok_or_else(|| Error::adapter("RuntimeError", format!("mojolearn core answered {what} of {len} bytes")))
}

/// THE ONE READER OF THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h: *length written first, always; buf NULL asks the
/// length; a short buffer refused, nothing written): `call(buf, cap, length)` twice, the length (buf NULL, cap 0) then
/// the bytes into a buffer of length + 1 (the NUL dropped); None when `stop()`, read after the first call, ends the
/// read (a notice past the end, a parameter that is no text). A refusal in the core's words. Once per read (lane
/// thin9-g1: the copies in core_version, model_format, state_class, result_names, both warning loops, get_param,
/// function_output, save_bytes and to_saved_state merged into this one).
fn answer_bytes(
    what: &str,
    mut call: impl FnMut(*mut c_char, i64, *mut i64) -> i64,
    stop: impl FnOnce() -> bool,
) -> Result<Option<Vec<u8>>> {
    let mut len = 0i64;
    check(what, call(ptr::null_mut(), 0, &mut len))?;
    if stop() {
        return Ok(None);
    }
    let size = text_size(len, what)?;
    let mut buf = zeroed::<u8>(size, what)?;
    let cap = word(size, what)?;
    check(what, call(buf.as_mut_ptr().cast::<c_char>(), cap, &mut len))?;
    buf.truncate(usize::try_from(len).unwrap_or(0).min(size - 1));
    Ok(Some(buf))
}

/// [`answer_bytes`] read whole, as UTF-8 text.
fn answer_text(what: &str, call: impl FnMut(*mut c_char, i64, *mut i64) -> i64) -> Result<String> {
    let bytes = answer_bytes(what, call, || false)?.unwrap_or_default();
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// [`answer_text`] as a C string (a class or field name handed back to the core).
fn answer_cstring(what: &str, call: impl FnMut(*mut c_char, i64, *mut i64) -> i64) -> Result<CString> {
    let bytes = answer_bytes(what, call, || false)?.unwrap_or_default();
    CString::new(bytes).map_err(|_| Error::adapter("RuntimeError", format!("mojolearn core: {what} wrote a NUL inside a name")))
}

/// A column from the header's three words (mojolearn_core_column, mojolearn_member_used).
fn column_of(device: i64, vendor: i64, mode: i64) -> Result<Column> {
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

/// `len` elements are a `rows` x `cols` matrix, and both extents fit the header's int64 words (an empty slice with
/// an extent above i64::MAX is refused here, so every later `as i64` of a view's extent is exact).
fn shape_check(len: usize, rows: usize, cols: usize, what: &str) -> Result<()> {
    word(rows, what)?;
    word(cols, what)?;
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
    /// made by `vector` (a slice, a `&Vec`): an array of rank 1, Python's 1-D y; else rank 2
    vector: bool,
}

impl<'a, T: Element> MatrixView<'a, T> {
    /// A row-major `rows` x `cols` view of `data` (refused when `data` does not hold exactly that many elements). As a
    /// fit's y it is a matrix, one column included (an (n, 1) y: MOJOLEARN_LAYOUT_Y_MATRIX; a fit whose y is a vector
    /// ravels it with scikit-learn's DataConversionWarning).
    pub fn new(data: &'a [T], rows: usize, cols: usize) -> Result<Self> {
        shape_check(data.len(), rows, cols, "MatrixView::new")?;
        Ok(MatrixView { data, rows, cols, layout: Layout::RowMajor, vector: false })
    }

    /// A column-major `rows` x `cols` view of `data`: passed as it is; the core casts it once into row-major float32.
    pub fn column_major(data: &'a [T], rows: usize, cols: usize) -> Result<Self> {
        shape_check(data.len(), rows, cols, "MatrixView::column_major")?;
        Ok(MatrixView { data, rows, cols, layout: Layout::ColumnMajor, vector: false })
    }

    /// A vector as a one-column matrix (y, sample weights): of rank 1 (Python's 1-D y).
    pub fn vector(data: &'a [T]) -> Self {
        MatrixView { data, rows: data.len(), cols: 1, layout: Layout::RowMajor, vector: true }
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
/// [`MatrixView`], a slice, a `&Vec` or a `&Matrix`), a sparse matrix ([`SparseMatrix`], by its descriptor), or a
/// rank-3 sequence batch ([`View::sequences`]).
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    data: *const c_void,
    rows: i64,
    cols: i64,
    dtype: i64,
    /// 0 for a matrix; t for X of rank 3 (n x t x f, passed as its rank-3 descriptor: View::pass)
    steps: i64,
    /// a dense array of rank 2 (a MatrixView not made by `vector`): as a fit's y it carries
    /// MOJOLEARN_LAYOUT_Y_MATRIX (YArg::fit_dtype)
    matrix: bool,
    _borrow: PhantomData<&'a [u8]>,
}

impl<'a> View<'a> {
    /// Its rows.
    pub fn rows(&self) -> usize {
        self.rows as usize
    }

    /// Its columns (for a sequence batch: steps x features).
    pub fn cols(&self) -> usize {
        self.cols as usize
    }

    /// X of rank 3 (a recurrent model's batch: `rows` sequences x `steps` steps x `features` features), row-major,
    /// borrowed: passed as ONE rank-3 strided descriptor (View::pass), the sizing ask included. No copy.
    pub fn sequences<T: Element>(data: &'a [T], rows: usize, steps: usize, features: usize) -> Result<View<'a>> {
        let cols = product(steps, features)?;
        shape_check(data.len(), rows, cols, "View::sequences")?;
        let t = word(steps, "the steps of a sequence batch")?;
        if t <= 0 {
            // (steps marks the rank-3 form; 0 steps has no per-step width to describe. thin5-g1: the old upper bound,
            // the flags word's step field, went with the step word)
            return Err(Error::adapter("ValueError", format!("View::sequences: {steps} steps: a batch has at least one")));
        }
        let mut v: View<'a> = MatrixView::new(data, rows, cols)?.into();
        v.steps = t;
        Ok(v)
    }

    /// ABI 15 (lane forms-a round 2, MOJOLEARN_INPUT_X4): a rank-4 X (n x c x h x w, a CNN's images), row-major,
    /// borrowed: the header's form, n rows of c * h * w values in C order, no steps word. No copy.
    pub fn images<T: Element>(data: &'a [T], n: usize, c: usize, h: usize, w: usize) -> Result<View<'a>> {
        let cols = product(product(c, h)?, w)?;
        shape_check(data.len(), n, cols, "View::images")?;
        Ok(MatrixView::new(data, n, cols)?.into())
    }

    fn element(&self) -> i64 {
        self.dtype & !sys::MOJOLEARN_LAYOUT_COLUMN_MAJOR
    }

    // (Deleted, lane behind-c-a E2: `y_element`, a described y's element word for the sizing ask: the core reads it,
    // mojolearn_member_call_form.)

    /// X AS THE CALL PASSES IT (lane adapters-thin, row 22): a sequence batch (rank 3, n x t x f row-major) is ONE
    /// `mojolearn_strided` descriptor of rank 3 (MOJOLEARN_LAYOUT_STRIDED), which the core reads as n rows of t * f
    /// with t steps; any other X as it is. The descriptor lives in the returned value, a local of the call (no heap).
    /// (Deleted: the MOJOLEARN_X_STEPS(t) flags word this crate computed.)
    fn pass(&self) -> XPass {
        let mut p = XPass { desc: None, data: self.data, dtype: self.dtype };
        if self.steps > 0 && !self.data.is_null() {
            // exact: the extents came from usize values shape_check bounded (View::sequences)
            p.desc = Some(describe(self.data, self.dtype, &[self.rows, self.steps, self.cols / self.steps], None, 0));
        }
        p
    }

    /// No X (a method without X, MOJOLEARN_INPUT_NO_X: "takes x NULL").
    pub(crate) fn none() -> View<'a> {
        View { data: ptr::null(), rows: 0, cols: 0, dtype: 0, steps: 0, matrix: false, _borrow: PhantomData }
    }
}

/// X as one call passes it ([`View::pass`]): the descriptor of a sequence batch, held while the call runs.
struct XPass {
    desc: Option<sys::mojolearn_strided>,
    data: *const c_void,
    dtype: i64,
}

impl XPass {
    /// x's pointer: the descriptor's address for a sequence batch (this value outlives the call), else the data.
    fn data(&self) -> *const c_void {
        match &self.desc {
            Some(d) => ptr::addr_of!(*d).cast::<c_void>(),
            None => self.data,
        }
    }

    /// x's dtype word: MOJOLEARN_LAYOUT_STRIDED for a sequence batch, else the view's.
    fn dtype(&self) -> i64 {
        if self.desc.is_some() {
            sys::MOJOLEARN_LAYOUT_STRIDED
        } else {
            self.dtype
        }
    }
}

impl<'a, T: Element> From<MatrixView<'a, T>> for View<'a> {
    fn from(m: MatrixView<'a, T>) -> View<'a> {
        // exact: every MatrixView's extents fit int64 (shape_check; a vector's length is at most isize::MAX; a
        // Matrix's extents came from the core's int64 words)
        View {
            data: m.data.as_ptr().cast::<c_void>(),
            rows: m.rows as i64,
            cols: m.cols as i64,
            dtype: T::DTYPE | layout_bit(m.layout),
            steps: 0,
            matrix: !m.vector,
            _borrow: PhantomData,
        }
    }
}

// ---- sparse input (ABI 10, decision (g)) ----------------------------------------------------------------------------

/// An index type of a sparse matrix's indices and pointers: `i32` or `i64` (header: MOJOLEARN_DTYPE_I32 / _I64;
/// unsigned 64-bit indices are passed as i64).
pub trait SparseIndex: Element {}
impl SparseIndex for i32 {}
impl SparseIndex for i64 {}

/// A borrowed SPARSE matrix (capi/mojolearn_core.h `mojolearn_sparse`, ABI 10): the caller's index, pointer and value
/// slices handed to the core by one descriptor, passed where X goes (`View::from(&sparse)`, x_dtype
/// MOJOLEARN_LAYOUT_SPARSE) or as a function's array (`ArrayRef::from(&sparse)`). Nothing is copied. The logical matrix
/// is rows x cols (samples x features). Which methods take it is the core's (the manifest's MOJOLEARN_INPUT_SPARSE;
/// UMAP's fit with metric='precomputed' today); any other refuses in its words. The slices' lengths travel in the
/// descriptor (MOJOLEARN_SPARSE_COUNTED), so the core refuses a slice shorter than the shape and nnz say before it
/// reads it; every length, index bound and order is the core's to check.
/// Rust's ecosystem has no sparse type in std; `sprs` is not integrated (no build here to check its API against).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SparseMatrix<'a> {
    desc: sys::mojolearn_sparse,
    /// ABI 15 (MOJOLEARN_SPARSE_COUNTED, set by `make`): the element counts of `pointers`, `indices` and `data` (0 for
    /// None), the three words right after the twelve (repr(C): `desc` is 8-aligned with no padding), so the
    /// descriptor is fifteen words and the core refuses a short part in words before reading it
    counts: [i64; 3],
    _borrow: PhantomData<&'a [u8]>,
}

impl<'a> SparseMatrix<'a> {
    fn make<I: SparseIndex, P: SparseIndex, D: Element>(
        layout: i64,
        rows: usize,
        cols: usize,
        pointers: &'a [P],
        indices: &'a [I],
        data: Option<&'a [D]>,
    ) -> Result<Self> {
        // the slices' lengths go over as the three counts (MOJOLEARN_SPARSE_COUNTED): the core refuses a part whose
        // length disagrees with the shape and nnz (src/core/sparse_counts.mojo); Rust decides nothing
        let nnz = indices.len();
        Ok(SparseMatrix {
            desc: sys::mojolearn_sparse {
                layout,
                rows: word(rows, "a sparse matrix's rows")?,
                cols: word(cols, "a sparse matrix's columns")?,
                nnz: word(nnz, "a sparse matrix's stored entries")?,
                data: data.map_or(ptr::null(), |d| d.as_ptr().cast::<c_void>()),
                data_dtype: if data.is_some() { D::DTYPE } else { sys::MOJOLEARN_DTYPE_F64 },
                indices: indices.as_ptr().cast::<c_void>(),
                index_dtype: I::DTYPE,
                pointers: pointers.as_ptr().cast::<c_void>(),
                pointer_dtype: P::DTYPE,
                flags: sys::MOJOLEARN_SPARSE_COUNTED,
                reserved: 0,
            },
            counts: [
                word(pointers.len(), "a sparse matrix's pointer words")?,
                word(nnz, "a sparse matrix's indices")?,
                word(data.map_or(0, |d| d.len()), "a sparse matrix's values")?,
            ],
            _borrow: PhantomData,
        })
    }

    /// CSR: `indptr` rows + 1 offsets, `indices` the column of each stored entry, `data` its value (None: every stored
    /// value is 1, a pattern matrix).
    pub fn csr<I: SparseIndex, P: SparseIndex, D: Element>(
        rows: usize,
        cols: usize,
        indptr: &'a [P],
        indices: &'a [I],
        data: Option<&'a [D]>,
    ) -> Result<Self> {
        Self::make(sys::MOJOLEARN_SPARSE_CSR, rows, cols, indptr, indices, data)
    }

    /// CSC: `indptr` cols + 1 offsets, `indices` the row of each stored entry, `data` its value (None: all 1).
    pub fn csc<I: SparseIndex, P: SparseIndex, D: Element>(
        rows: usize,
        cols: usize,
        indptr: &'a [P],
        indices: &'a [I],
        data: Option<&'a [D]>,
    ) -> Result<Self> {
        Self::make(sys::MOJOLEARN_SPARSE_CSC, rows, cols, indptr, indices, data)
    }

    /// COO: the row and the column of each stored entry, `data` its value (None: all 1).
    pub fn coo<I: SparseIndex, D: Element>(
        rows: usize,
        cols: usize,
        row: &'a [I],
        col: &'a [I],
        data: Option<&'a [D]>,
    ) -> Result<Self> {
        Self::make(sys::MOJOLEARN_SPARSE_COO, rows, cols, row, col, data)
    }

    /// Indices and pointers count from 1 (MOJOLEARN_SPARSE_ONE_BASED: Julia's, Fortran's).
    pub fn one_based(mut self) -> Self {
        self.desc.flags |= sys::MOJOLEARN_SPARSE_ONE_BASED;
        self
    }

    /// The caller promises strictly ascending minor indices within each major line and no duplicates
    /// (MOJOLEARN_SPARSE_CANONICAL): the core skips its ascending scan, never its bounds check.
    pub fn canonical(mut self) -> Self {
        self.desc.flags |= sys::MOJOLEARN_SPARSE_CANONICAL;
        self
    }

    /// Its rows.
    pub fn rows(&self) -> usize {
        self.desc.rows as usize
    }

    /// Its columns.
    pub fn cols(&self) -> usize {
        self.desc.cols as usize
    }

    /// Its stored entries.
    pub fn nnz(&self) -> usize {
        self.desc.nnz as usize
    }

    fn descriptor(&self) -> *const c_void {
        ptr::addr_of!(self.desc).cast::<c_void>()
    }
}

/// An index array of a sparse answer, as the core gave it (int64 offsets, int32 or int64 columns).
fn sparse_words(output: Option<&FunctionOutput>) -> Option<(*const c_void, i64, usize)> {
    match output {
        Some(FunctionOutput::Array(a)) => match a.data() {
            ArrayData::I32(v) => Some((v.as_ptr().cast::<c_void>(), i32::DTYPE, v.len())),
            ArrayData::I64(v) => Some((v.as_ptr().cast::<c_void>(), i64::DTYPE, v.len())),
            _ => None,
        },
        _ => None,
    }
}

impl FunctionOutput {
    /// A sparse output of a function (`sparse.linalg.splu`'s L and U: its CSR parts data, indices, indptr and shape)
    /// as a borrowed [`SparseMatrix`], to give to another function as it is (`ArrayRef::from(&matrix)`); nothing is
    /// copied. `None` for any other output.
    pub fn as_sparse(&self) -> Option<SparseMatrix<'_>> {
        let parts = match self {
            FunctionOutput::Map(parts) => parts,
            _ => return None,
        };
        let shape = match parts.get("shape") {
            Some(FunctionOutput::Array(a)) => match a.data() {
                ArrayData::I64(v) if v.len() == 2 => [v[0], v[1]],
                _ => return None,
            },
            _ => return None,
        };
        let (indices, index_dtype, nnz) = sparse_words(parts.get("indices"))?;
        let (pointers, pointer_dtype, offsets) = sparse_words(parts.get("indptr"))?;
        let (data, data_dtype, values) = match parts.get("data") {
            Some(FunctionOutput::Array(a)) => match a.data() {
                ArrayData::F32(v) => (v.as_ptr().cast::<c_void>(), f32::DTYPE, v.len()),
                ArrayData::F64(v) => (v.as_ptr().cast::<c_void>(), f64::DTYPE, v.len()),
                _ => return None,
            },
            _ => return None,
        };
        let entries = nnz as i64;
        Some(SparseMatrix {
            desc: sys::mojolearn_sparse {
                layout: sys::MOJOLEARN_SPARSE_CSR,
                rows: shape[0],
                cols: shape[1],
                nnz: entries,
                data,
                data_dtype,
                indices,
                index_dtype,
                pointers,
                pointer_dtype,
                flags: sys::MOJOLEARN_SPARSE_COUNTED,
                reserved: 0,
            },
            counts: [offsets as i64, entries, values as i64],
            _borrow: PhantomData,
        })
    }
}

impl<'b, 'a: 'b> From<&'b SparseMatrix<'a>> for View<'b> {
    /// The descriptor where X goes: x_dtype MOJOLEARN_LAYOUT_SPARSE, rows / cols the descriptor's (header, ABI 10).
    fn from(s: &'b SparseMatrix<'a>) -> View<'b> {
        View {
            data: s.descriptor(),
            rows: s.desc.rows,
            cols: s.desc.cols,
            dtype: sys::MOJOLEARN_LAYOUT_SPARSE,
            steps: 0,
            matrix: false,
            _borrow: PhantomData,
        }
    }
}

// ---- THE TABLE X (lane forms-c, ABI 15; capi/mojolearn_core.h "A TABLE X", plan.py TABLE_FORM) -----------------------

/// The element type of a categorical column's codes: `i8` .. `i64`, `u8` .. `u64` (the core reads any of them).
pub trait CodeElement: Copy + code_sealed::Sealed + 'static {
    /// Its `MOJOLEARN_DTYPE_*` word.
    const DTYPE: i64;
}

mod code_sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

impl CodeElement for i8 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_I8;
}
impl CodeElement for i16 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_I16;
}
impl CodeElement for i32 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_I32;
}
impl CodeElement for i64 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_I64;
}
impl CodeElement for u8 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_U8;
}
impl CodeElement for u16 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_U16;
}
impl CodeElement for u32 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_U32;
}
impl CodeElement for u64 {
    const DTYPE: i64 = sys::MOJOLEARN_DTYPE_U64;
}

/// A borrowed slice by its address, element count, dtype word and element size (one rank-1 strided descriptor).
#[derive(Clone, Copy, Debug)]
struct Lent {
    data: *const c_void,
    len: usize,
    dtype: i64,
    size: usize,
}

/// A CELLS piece's buffers, laid out ONCE (header MOJOLEARN_COLUMN_CELLS): a tag per row, an int64 word per row, the
/// texts' bytes back to back, rows + 1 offsets.
#[derive(Clone, Debug)]
struct Cells {
    tags: Vec<u8>,
    words: Vec<i64>,
    text: Vec<u8>,
    offsets: Vec<i64>,
}

#[derive(Clone, Debug)]
enum ColumnKind {
    Numbers(Lent),
    Texts(Cells),
    Codes { codes: Lent, flags: i64, categories: Box<ColumnKind> },
    // lane interchange: one Arrow C data interface chunk (struct ArrowArray *, struct ArrowSchema *), passed through
    Arrow { array: *const c_void, schema: *const c_void, rows: usize },
}

/// One column of a [`Table`]: numbers lent by pointer, texts with missing values laid out once, or a categorical by its
/// codes and categories.
#[derive(Clone, Debug)]
pub struct TableColumn<'a> {
    kind: ColumnKind,
    _borrow: PhantomData<&'a [u8]>,
}

impl<'a> TableColumn<'a> {
    fn of(kind: ColumnKind) -> Self {
        TableColumn { kind, _borrow: PhantomData }
    }

    /// A column of numbers, lent by pointer (a rank-1 `mojolearn_strided` over the slice: no copy; the core converts
    /// once).
    pub fn numbers<T: Element>(data: &'a [T]) -> Self {
        TableColumn::of(ColumnKind::Numbers(Lent {
            data: data.as_ptr().cast::<c_void>(),
            len: data.len(),
            dtype: T::DTYPE,
            size: size_of::<T>(),
        }))
    }

    /// A column of texts, `None` the missing category (Python's None), laid out ONCE here as one CELLS piece: a tag per
    /// row (MOJOLEARN_CELL_TEXT / _NONE), a word per row (0), the UTF-8 bytes back to back, rows + 1 offsets.
    pub fn texts<S: AsRef<str>>(values: &[Option<S>]) -> Self {
        let n = values.len();
        let size: usize = values.iter().map(|v| v.as_ref().map_or(0, |s| s.as_ref().len())).sum();
        let mut tags = vec![0u8; n.max(1)];
        let words = vec![0i64; n.max(1)];
        let mut text = Vec::with_capacity(size.max(1));
        let mut offsets = vec![0i64; n + 1];
        // driver-loop: over the column's cells, the one layout (the CELLS piece)
        for (r, v) in values.iter().enumerate() {
            match v {
                Some(s) => {
                    tags[r] = sys::MOJOLEARN_CELL_TEXT as u8;
                    text.extend_from_slice(s.as_ref().as_bytes());
                }
                None => tags[r] = sys::MOJOLEARN_CELL_NONE as u8,
            }
            offsets[r + 1] = text.len() as i64;
        }
        if text.is_empty() {
            text.push(0);
        }
        TableColumn::of(ColumnKind::Texts(Cells { tags, words, text, offsets }))
    }

    /// A categorical column: codes counting from 0 (a negative code is missing) into `categories` (a texts or numbers
    /// column: the categories in code order), the codes lent by pointer as one CODES piece (no code is shifted).
    pub fn categorical<C: CodeElement>(codes: &'a [C], categories: TableColumn<'a>) -> Self {
        TableColumn::of(ColumnKind::Codes {
            codes: Lent { data: codes.as_ptr().cast::<c_void>(), len: codes.len(), dtype: C::DTYPE, size: size_of::<C>() },
            flags: 0,
            categories: Box::new(categories.kind),
        })
    }

    /// The codes count from 1 (code c is category c - 1; 0 or below is missing): MOJOLEARN_COLUMN_ONE_BASED, read so by
    /// the core. A column that is not categorical is returned as it is.
    pub fn one_based(mut self) -> Self {
        if let ColumnKind::Codes { flags, .. } = &mut self.kind {
            *flags |= sys::MOJOLEARN_COLUMN_ONE_BASED;
        }
        self
    }

    /// lane interchange (header "DLPACK AND THE ARROW C DATA INTERFACE"): a column given as ONE Arrow C data interface
    /// chunk, passed through as a MOJOLEARN_COLUMN_ARROW piece (the core reads it: numbers by pointer where it can, a
    /// matrix from a fixed-size list, strings and dictionaries as GradientBoosting's categories; nulls as the core's
    /// rule says). A table of such columns is also taken as a y, a sample_weight or a function's array. BORROWED: both
    /// structs stay the caller's for `'a`; release them once after the last call ([`arrow_release`]).
    ///
    /// # Safety
    /// `array` and `schema` must be live, unreleased Arrow C data interface structs that outlive `'a`.
    pub unsafe fn arrow(array: *const c_void, schema: *const c_void) -> Self {
        // SAFETY: the caller's live ArrowArray: its first word is the length (the Arrow C data interface)
        let rows = if array.is_null() { 0 } else { unsafe { *array.cast::<i64>() }.max(0) as usize };
        TableColumn::of(ColumnKind::Arrow { array, schema, rows })
    }

    /// Its rows.
    pub fn rows(&self) -> usize {
        match &self.kind {
            ColumnKind::Numbers(l) | ColumnKind::Codes { codes: l, .. } => l.len,
            ColumnKind::Texts(c) => c.offsets.len() - 1,
            ColumnKind::Arrow { rows, .. } => *rows,
        }
    }
}

/// THE TABLE X: an X whose columns are not all numbers (texts with missing values, categoricals), passed where X goes
/// as ONE borrowed `mojolearn_table` with MOJOLEARN_X_TABLE in x_dtype (`View::from(&table)`), and as a fit's
/// `eval_set` X (`Options::keyword_array("eval_set", &table)`). Its descriptors are built once by [`Table::new`] and
/// owned by the table; the numbers and codes stay the caller's slices (borrowed for `'a`), the texts are the cells
/// laid out once. LIFETIME: every piece is lent for the one call (the borrow keeps them alive until it returns); the
/// core copies what a fitted model keeps (the category map). Only GradientBoosting reads text and categorical columns
/// (its `cat_features`); any other estimator refuses a column that is not numbers in words. Nothing here encodes,
/// sorts, hashes, parses or shifts a value or a code.
#[derive(Debug)]
pub struct Table<'a> {
    rows: usize,
    columns: Vec<TableColumn<'a>>,
    // the descriptors, kept at stable heap addresses the pieces and the table point at (read by the core only): each
    // Box keeps its address while the Vec grows, which clippy's vec_box does not see
    #[allow(clippy::vec_box)]
    _descs: Vec<Box<sys::mojolearn_strided>>,
    #[allow(clippy::vec_box)]
    _blocks: Vec<Box<sys::mojolearn_column>>,
    _pieces: Vec<sys::mojolearn_column>,
    table: Box<sys::mojolearn_table>,
}

fn rank1(l: &Lent) -> sys::mojolearn_strided {
    let data = if l.len == 0 { ptr::addr_of!(EMPTY_CELL).cast::<c_void>() } else { l.data };
    describe(data, l.dtype, &[l.len as i64], Some(&[l.size as i64]), 0)
}

/// THE ONE ARRAY DESCRIPTION (header `mojolearn_strided`; lane thin9-g1: the five copies that wrote its 22 words, the
/// sequence X's, a table piece's, a float32 value's, ArrayRef's and the ndarray view's, merged): `extents` (at most 8)
/// of `dtype` at `data`, with the BYTE strides `byte_strides`, or (None) dense row-major ones of `size` bytes per
/// element (0: the dtype's own). The caller's bytes by pointer, nothing copied; once per array per call.
pub(crate) fn describe(
    data: *const c_void,
    dtype: i64,
    extents: &[i64],
    byte_strides: Option<&[i64]>,
    size: i64,
) -> sys::mojolearn_strided {
    let r = extents.len().min(8);
    let (mut ext, mut st) = ([0i64; 8], [0i64; 8]);
    let mut step = if size > 0 { size } else { element_size(dtype) as i64 };
    for k in (0..r).rev() {
        // driver-loop: over the axes (at most 8), last first
        ext[k] = extents[k];
        st[k] = byte_strides.map_or(step, |s| s[k]);
        step = step.saturating_mul(extents[k].max(1));
    }
    sys::mojolearn_strided {
        data,
        dtype,
        rank: r as i64,
        unit: -1,
        flags: 0,
        count: 0,
        extent0: ext[0],
        extent1: ext[1],
        extent2: ext[2],
        extent3: ext[3],
        extent4: ext[4],
        extent5: ext[5],
        extent6: ext[6],
        extent7: ext[7],
        stride0: st[0],
        stride1: st[1],
        stride2: st[2],
        stride3: st[3],
        stride4: st[4],
        stride5: st[5],
        stride6: st[6],
        stride7: st[7],
    }
}

/// The non-NULL address of a 0-row piece's buffer (never read: a 0-row piece has no element).
static EMPTY_CELL: [u64; 1] = [0];

fn blank_piece(kind: i64, feature: i64, rows: i64) -> sys::mojolearn_column {
    sys::mojolearn_column {
        kind,
        feature,
        rows,
        flags: 0,
        data: ptr::null(),
        aux: ptr::null(),
        text: ptr::null(),
        offsets: ptr::null(),
        itemsize: 0,
        stride: 0,
        count: 0,
        reserved: 0,
    }
}

impl<'a> Table<'a> {
    /// The table of `rows` samples and these columns (X's column order), its descriptors built once (one per column; a
    /// categorical's categories one more). A column of other rows is refused in words.
    pub fn new(rows: usize, columns: Vec<TableColumn<'a>>) -> Result<Table<'a>> {
        word(rows, "a table's rows")?;
        if columns.is_empty() {
            return Err(Error::adapter("ValueError", "a table needs at least one column"));
        }
        let mut descs: Vec<Box<sys::mojolearn_strided>> = Vec::new();
        let mut blocks: Vec<Box<sys::mojolearn_column>> = Vec::new();
        let mut pieces = Vec::with_capacity(columns.len());
        // driver-loop: over the table's columns (one descriptor each)
        for (j, c) in columns.iter().enumerate() {
            if c.rows() != rows {
                return Err(Error::adapter(
                    "ValueError",
                    format!("table column {j} holds {} rows; the table has {rows}", c.rows()),
                ));
            }
            pieces.push(Table::piece(&c.kind, j as i64, &mut descs, &mut blocks)?);
        }
        let table = Box::new(sys::mojolearn_table {
            rows: rows as i64,
            cols: word(columns.len(), "a table's columns")?,
            n_pieces: pieces.len() as i64,
            pieces: pieces.as_ptr(),
            flags: 0,
            reserved: 0,
        });
        Ok(Table { rows, columns, _descs: descs, _blocks: blocks, _pieces: pieces, table })
    }

    #[allow(clippy::vec_box)] // the boxes are the stable addresses the pieces point at (Table's fields)
    fn piece(
        kind: &ColumnKind,
        feature: i64,
        descs: &mut Vec<Box<sys::mojolearn_strided>>,
        blocks: &mut Vec<Box<sys::mojolearn_column>>,
    ) -> Result<sys::mojolearn_column> {
        Ok(match kind {
            ColumnKind::Numbers(l) => {
                let d = Box::new(rank1(l));
                let mut p = blank_piece(sys::MOJOLEARN_COLUMN_NUMBERS, feature, l.len as i64);
                p.data = ptr::addr_of!(*d).cast::<c_void>();
                descs.push(d);
                p
            }
            ColumnKind::Texts(c) => {
                let mut p = blank_piece(sys::MOJOLEARN_COLUMN_CELLS, feature, (c.offsets.len() - 1) as i64);
                p.data = c.tags.as_ptr().cast::<c_void>();
                p.aux = c.words.as_ptr().cast::<c_void>();
                p.text = c.text.as_ptr().cast::<c_void>();
                p.offsets = c.offsets.as_ptr();
                p
            }
            ColumnKind::Codes { codes, flags, categories } => {
                if matches!(**categories, ColumnKind::Codes { .. }) {
                    return Err(Error::adapter(
                        "ValueError",
                        format!("table column {feature}'s categories are a categorical (give texts or numbers)"),
                    ));
                }
                let block = Box::new(Table::piece(categories, feature, descs, blocks)?);
                let d = Box::new(rank1(codes));
                let mut p = blank_piece(sys::MOJOLEARN_COLUMN_CODES, feature, codes.len as i64);
                p.flags = *flags;
                p.data = ptr::addr_of!(*d).cast::<c_void>();
                p.aux = ptr::addr_of!(*block).cast::<c_void>();
                p.count = 1;
                descs.push(d);
                blocks.push(block);
                p
            }
            ColumnKind::Arrow { array, schema, rows } => {
                let mut p = blank_piece(sys::MOJOLEARN_COLUMN_ARROW, feature, *rows as i64);
                p.data = *array;
                p.aux = *schema;
                p
            }
        })
    }

    /// Its rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Its columns.
    pub fn cols(&self) -> usize {
        self.columns.len()
    }

    #[cfg(test)]
    fn descriptor(&self) -> &sys::mojolearn_table {
        &self.table
    }
}

impl<'b, 'a: 'b> From<&'b Table<'a>> for View<'b> {
    /// The table where X goes: x_dtype MOJOLEARN_X_TABLE, rows / cols the table's (header "A TABLE X").
    fn from(t: &'b Table<'a>) -> View<'b> {
        View {
            data: ptr::addr_of!(*t.table).cast::<c_void>(),
            rows: t.rows as i64,
            cols: t.columns.len() as i64,
            dtype: sys::MOJOLEARN_X_TABLE,
            steps: 0,
            matrix: false,
            _borrow: PhantomData,
        }
    }
}

impl<'a> From<&'a PackedText> for View<'a> {
    /// A TEXT X (a text vectorizer's or a tokenizer's documents: x_dtype MOJOLEARN_DTYPE_TEXT, rows its value count,
    /// one column; the NUL-ended values back to back), borrowed. A method that takes no text X refuses it in words.
    fn from(t: &'a PackedText) -> View<'a> {
        let (rank, rows, cols) = t.extents();
        View {
            data: t.described(),
            rows,
            cols,
            dtype: TEXT_DESCRIBED,
            steps: 0,
            matrix: rank == 2,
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

/// y of a fit or a score.
///
/// A regressor takes numbers (a vector, or a matrix of one column per target). A classifier takes its labels as
/// NUMBERS (any [`Element`]), or as TEXT ([`PackedText`]): the core encodes either, keeps `classes_` and answers the
/// predictions; or class codes 0 .. classes-1 with [`Target::codes`].
#[derive(Clone, Copy, Debug)]
pub enum Target<'a> {
    /// Numbers: a regressor's targets or a classifier's numeric labels.
    Numeric(View<'a>),
    /// Text labels packed once: one per row ([`PackedText::new`]) or one per row and output ([`PackedText::matrix`]).
    Text(&'a PackedText),
    /// Class codes 0 .. classes-1 and the class count.
    Codes {
        /// One code per row and output, row-major.
        codes: &'a [i32],
        /// The class count.
        classes: usize,
        /// The outputs (columns): 1 a vector of codes (rank 1), more a rows x outputs matrix (several outputs).
        outputs: usize,
    },
}

impl<'a> Target<'a> {
    /// Class codes 0 .. classes-1, passed as they are.
    pub fn codes(codes: &'a [i32], classes: usize) -> Self {
        Target::Codes { codes, classes, outputs: 1 }
    }

    /// Class codes of several outputs: a row-major rows x `outputs` matrix of codes 0 .. classes-1 (scikit-learn's 2-D
    /// integer y; the core encodes each output's classes), passed as it is. A length that is no whole number of rows is
    /// refused.
    pub fn codes_outputs(codes: &'a [i32], outputs: usize, classes: usize) -> Result<Self> {
        shape_check(codes.len(), if outputs == 0 { 0 } else { codes.len() / outputs }, outputs, "Target::codes_outputs")?;
        Ok(Target::Codes { codes, classes, outputs })
    }

    // (Deleted, lane behind-c-a E2: `targets` and `word`, y's columns and dtype word for the sizing ask: the ask is
    // mojolearn_member_call_form with y as the call passes it, and the core reads both.)
}

impl<'a> From<&'a PackedText> for Target<'a> {
    fn from(t: &'a PackedText) -> Target<'a> {
        Target::Text(t)
    }
}

/// Text labels as the C library takes them (capi/mojolearn_core.h "THE LABELS RULE"): ONE buffer holding each value's
/// UTF-8 bytes followed by a NUL byte. Rust's strings are not NUL-ended, so they are copied once, here, into that
/// buffer; build it once and pass it by reference to every fit and score. The core sorts and encodes the labels
/// (Python's order: by code point), not this crate.
#[derive(Debug)]
pub struct PackedText {
    bytes: Vec<u8>,
    count: usize,
    /// The values of one row: 1 (rank 1), or the outputs of [`PackedText::matrix`] (rank 2).
    outputs: usize,
    /// The words of the buffer's `mojolearn_strided` (the header's "DESCRIBED TEXTS": its address, TEXT, its rank, its
    /// byte count, its value count or its rows and columns), passed where the texts go. The buffer is never changed
    /// after it is made, so its address holds while this value lives, wherever the value itself is moved.
    desc: [i64; sys::MOJOLEARN_STRIDED_WORDS as usize],
}

/// The dtype word that goes with [`PackedText::described`].
const TEXT_DESCRIBED: i64 = sys::MOJOLEARN_LAYOUT_STRIDED | sys::MOJOLEARN_DTYPE_TEXT;

impl Clone for PackedText {
    fn clone(&self) -> PackedText {
        PackedText::over(self.bytes.clone(), self.count, self.outputs) // (its own buffer's address, never this one's)
    }
}

impl PartialEq for PackedText {
    fn eq(&self, other: &PackedText) -> bool {
        self.count == other.count && self.outputs == other.outputs && self.bytes == other.bytes
    }
}

impl Eq for PackedText {}

impl PackedText {
    /// The packed buffer of `count` values, `outputs` a row, with its description.
    fn over(bytes: Vec<u8>, count: usize, outputs: usize) -> PackedText {
        let mut desc = [0i64; sys::MOJOLEARN_STRIDED_WORDS as usize];
        desc[0] = bytes.as_ptr() as usize as i64;
        desc[1] = sys::MOJOLEARN_DTYPE_TEXT;
        desc[2] = if outputs > 1 { 2 } else { 1 };
        desc[5] = bytes.len() as i64;
        desc[6] = (count / outputs) as i64; // `new` checked the count fits int64
        desc[7] = if outputs > 1 { outputs as i64 } else { 0 };
        PackedText { bytes, count, outputs, desc }
    }

    /// The extents an array of these values has: rank 1, [count], or rank 2, [rows, outputs].
    fn extents(&self) -> (i64, i64, i64) {
        // (rank, rows, columns): `new` checked the count, which bounds both, fits int64
        (self.desc[2], self.desc[6], self.outputs as i64)
    }

    /// The descriptor's address, given with the dtype word [`TEXT_DESCRIBED`] for as long as `self` is borrowed.
    fn described(&self) -> *const c_void {
        self.desc.as_ptr().cast::<c_void>()
    }

    /// The values packed into one buffer (one copy of their bytes). A value holding a NUL byte, which ends a text, is
    /// refused by the core where the texts are used: the buffer states its byte count.
    pub fn new<S: AsRef<str>>(values: &[S]) -> Result<PackedText> {
        let mut size = values.len();
        for v in values {
            size = size
                .checked_add(v.as_ref().len())
                .ok_or_else(|| Error::adapter("ValueError", "the text labels' bytes overflow this machine's sizes"))?;
        }
        word(values.len(), "the text labels' count")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| Error::adapter("MemoryError", format!("the text labels: {size} bytes cannot be allocated")))?;
        for v in values {
            bytes.extend_from_slice(v.as_ref().as_bytes());
            bytes.push(0);
        }
        Ok(PackedText::over(bytes, values.len(), 1))
    }

    /// The text labels of SEVERAL OUTPUTS: `values` a row-major rows x `outputs` matrix of texts, packed as
    /// [`PackedText::new`] packs one output's (scikit-learn's 2-D y of str; the core encodes each output's classes). A
    /// length that is no rows x outputs is refused.
    pub fn matrix<S: AsRef<str>>(values: &[S], rows: usize, outputs: usize) -> Result<PackedText> {
        shape_check(values.len(), rows, outputs, "PackedText::matrix")?;
        let packed = PackedText::new(values)?;
        Ok(PackedText::over(packed.bytes, packed.count, outputs.max(1)))
    }

    /// The values of one row: 1, or the outputs given to [`PackedText::matrix`].
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// The number of values (rows x outputs).
    pub fn len(&self) -> usize {
        self.count
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The packed bytes (each value followed by its NUL).
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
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
        MatrixView { data: &self.data, rows: self.rows, cols: self.cols, layout: Layout::RowMajor, vector: false }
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
    /// Text labels (a fit on [`PackedText`]).
    Text(TextLabels),
}

impl Labels {
    /// The number of labels.
    pub fn len(&self) -> usize {
        match self {
            Labels::F64(v) => v.len(),
            Labels::I64(v) => v.len(),
            Labels::Codes(v) => v.len(),
            Labels::Text(t) => t.len(),
        }
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Text labels a classifier fitted on text gives back: the LABELS the core wrote (ABI 14, lane adapters2;
/// core-labels-out row 5: mojolearn_member_output_form answers them in a RESULT field), one per row, or one per row
/// and output, row by row, of a fit on several outputs ([`TextLabels::outputs`]). (Deleted: the class
/// indices and the classes_ this crate mapped them through.)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextLabels {
    labels: Vec<String>,
    outputs: usize,
}

impl TextLabels {
    /// The number of labels (rows x outputs).
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// The labels of one row: 1, or the outputs of a fit on several.
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Label `row` (of several outputs: label row x outputs + output), or None outside.
    pub fn get(&self, row: usize) -> Option<&str> {
        self.labels.get(row).map(String::as_str)
    }

    /// The labels in row order.
    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        self.labels.iter().map(String::as_str)
    }

    /// The labels as owned strings.
    pub fn to_vec(&self) -> Vec<String> {
        self.labels.clone()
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
    /// The named fields of a method whose outputs are a RESULT (data-sized or several outputs).
    Fields(Outputs),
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

/// A RESULT ATTRIBUTE in the form the core gives it ([`Estimator::attribute_result`]; lane rust-offered: a search's
/// `cv_results_` / `best_params_` / `best_estimator_`, a meta-estimator's `estimators_` / `named_estimators_`): a value,
/// or the NEW fitted states it hands out, each an [`Estimator`] of its class that the caller owns (dropping it frees
/// it).
#[derive(Debug)]
// one answer per attribute read (never held in bulk): a Box<Estimator> would only change the type callers match on
#[allow(clippy::large_enum_variant)]
pub enum AttributeResult {
    /// A value (MOJOLEARN_RESULT_FORM_VALUE: a number, a text, an array; _FIELDS: the fields by name as a
    /// [`FunctionOutput::Map`], or the list / tuple the core nested; _CSR: a sparse matrix), as the one nested reader
    /// reads it.
    Value(FunctionOutput),
    /// One state (MOJOLEARN_RESULT_FORM_STATE: `best_estimator_`, `final_estimator_`).
    State(Estimator),
    /// States in order (MOJOLEARN_RESULT_FORM_STATES: `estimators_`).
    States(Vec<Estimator>),
    /// States by name, in order (MOJOLEARN_RESULT_FORM_NAMED_STATES: `named_estimators_`).
    NamedStates(Vec<(String, Estimator)>),
}

impl AttributeResult {
    /// The value, or None when the attribute hands out states.
    pub fn into_value(self) -> Option<FunctionOutput> {
        match self {
            AttributeResult::Value(v) => Some(v),
            _ => None,
        }
    }

    /// The one state, or None for another form.
    pub fn into_estimator(self) -> Option<Estimator> {
        match self {
            AttributeResult::State(e) => Some(e),
            _ => None,
        }
    }

    /// Every state in order (one for a single state, the names dropped for named states); empty for a value.
    pub fn into_estimators(self) -> Vec<Estimator> {
        match self {
            AttributeResult::Value(_) => Vec::new(),
            AttributeResult::State(e) => vec![e],
            AttributeResult::States(v) => v,
            AttributeResult::NamedStates(v) => v.into_iter().map(|(_, e)| e).collect(),
        }
    }

    /// The states by name, or None for another form.
    pub fn into_named(self) -> Option<Vec<(String, Estimator)>> {
        match self {
            AttributeResult::NamedStates(v) => Some(v),
            _ => None,
        }
    }
}

// ---- values (named parameters) -------------------------------------------------------------------------------------

/// A state handle given as a parameter value: a nested estimator. The core CLONES its settings when the estimator
/// that takes it is made, so the nested one may be dropped at once; a freed or foreign handle is refused by the core
/// in words (its state table checks every handle: never a dangling pointer). It carries the state's use lock
/// ([`StateLock`]): every call that passes it holds that lock, so the core never reads the state while its owner fits,
/// calls or frees it on another thread (header "THREADS"). Equal when the handles are equal.
#[derive(Clone, Debug)]
pub struct StateRef {
    handle: i64,
    lock: StateLock,
    // (lane w17-core, cpc1-0092 clippy dead_code: the class name and family it was made as were never read, so they
    // are gone; a handle-valued attribute names its states from the RESULT's own handles and families)
    /// THE LENT RULE (ABI 11, decision (q); header MOJOLEARN_VALUE_LENT): "a state made from it (... a meta-estimator's
    /// nested clone) borrows the same buffer under the same rule, so its life extends to the last such state". The
    /// state's lent values (shared, no copy), so an estimator made with this ref keeps them alive after the nested
    /// estimator itself is dropped. Arc clones of a handful of values, once per hand-out (never per call or per row).
    /// Held, never read: holding it is its whole job.
    #[allow(dead_code)]
    keep: Vec<Arc<Value>>,
}

impl PartialEq for StateRef {
    fn eq(&self, other: &StateRef) -> bool {
        self.handle == other.handle
    }
}

impl Eq for StateRef {}

impl std::hash::Hash for StateRef {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.handle.hash(state);
    }
}

/// One item of a list of estimators.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nested {
    /// An estimator.
    State(StateRef),
    /// `'drop'`, where the parameter takes it.
    Drop,
    /// `'passthrough'`, where the parameter takes it.
    Passthrough,
}

impl Nested {
    fn word(&self) -> i64 {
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
    /// Text keys whose values are numbers or texts (`rope_scaling={"type": "linear", "factor": 2.0}`).
    Mixed(Vec<(String, DictValue)>),
}

/// One value of a [`Dict::Mixed`].
#[derive(Clone, Debug, PartialEq)]
pub enum DictValue {
    /// A number.
    Number(f64),
    /// A text.
    Text(String),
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
    /// A str (one holding a NUL byte travels as a TREE of one TEXT leaf with its length, as Python sends it).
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
    /// An EXACT int64 array (ABI 10, MOJOLEARN_VALUE_INTEGERS: naive Bayes classes above 2^53, index lists, an int list
    /// Python checks by type; a partial_fit's integer `classes`), row-major: `cols` 0 is a vector.
    Integers {
        /// The elements, row-major.
        data: Vec<i64>,
        /// Its columns (0: a vector).
        cols: usize,
    },
    /// A boolean mask (lane wiring-rows, ABI 15: MOJOLEARN_VALUE_INTEGERS of 0 / 1 marked MOJOLEARN_VALUE_BOOLS), as
    /// Python's NumPy bool array: a parameter that takes a mask or indices (TotalCountNormalizer's `columns`) reads a
    /// mask. Made by [`Value::bools`].
    Bools(Vec<bool>),
    /// A list of texts (a categories list, a partial_fit's text `classes`, a tokenizer's encode_batch texts, an index's
    /// names), sent as ONE TEXT COLUMN (ABI 16, MOJOLEARN_VALUE_TEXT_COLUMN: the bytes back to back and their offsets,
    /// packed once); a NUL byte inside a text is an ordinary byte.
    Texts(Vec<String>),
    /// A list of texts ALREADY laid out as ONE TEXT COLUMN (lane w663a; ABI 16, MOJOLEARN_VALUE_TEXT_COLUMN): `bytes`
    /// the texts' UTF-8 bytes back to back, `offsets` their n + 1 int64 offsets (text k is
    /// `bytes[offsets[k]..offsets[k + 1]]`), lent to the call as they are (no copy at the call). Made by
    /// [`Value::texts`] from borrowed texts (`&[&str]`, `&[String]`) in one copy and two allocations, with no `String`
    /// per text; a caller may also build it from an Arrow large_utf8 array's two buffers. A second form beside `Texts`
    /// only because it is the packed one (`Texts` holds Strings a caller already owns); both reach the core as the same
    /// column.
    TextColumn {
        /// The texts' UTF-8 bytes back to back.
        bytes: Vec<u8>,
        /// Their n + 1 offsets into `bytes`.
        offsets: Vec<i64>,
    },
    /// Time points as int64 NANOSECONDS since 1970 (ABI 11, MOJOLEARN_VALUE_DATETIMES; numpy datetime64[ns]), laid
    /// out as [`Value::Integers`]: read only by a parameter whose times may be datetimes (ProphetForecaster's
    /// `changepoints`), refused in that parameter's words elsewhere. Made by [`Value::datetimes`].
    DateTimes {
        /// The nanoseconds, row-major.
        ns: Vec<i64>,
        /// Its columns (0: a vector).
        cols: usize,
    },
    /// Session tensor ids (lane wire-gen, C52: Python's list of tensors given to one parameter;
    /// MOJOLEARN_VALUE_TENSORS). One id alone is [`Value::Int`].
    Tensors(Vec<i64>),
    /// Byte strings that may hold NUL bytes (ABI 13, MOJOLEARN_VALUE_BYTES: a vocabulary's tokens), laid out back to
    /// back with their lengths when sent.
    Bytes(Vec<Vec<u8>>),
    /// A list of values (ABI 14, MOJOLEARN_VALUE_TREE: Python's list; a param_grid's list of dicts, a candidate list):
    /// sent as ONE nested value the core reads (a grid's checks, a JSON-text parameter's text).
    List(Vec<Value>),
    /// A tuple of values of any kind (MOJOLEARN_TREE_TUPLE: Python's tuple, a digest's tuple; lane thin3-g1:
    /// [`Value::Numbers`] is a tuple of numbers only): sent as ONE nested value.
    Tuple(Vec<Value>),
    /// A dict of text keys and values of any kind (ABI 14, MOJOLEARN_VALUE_TREE: one dict of a param_grid, a settings
    /// dict), in this order: sent as ONE nested value.
    Map(Vec<(String, Value)>),
    /// lane adapters-thin (row 6, capi/mojolearn_core.h MOJOLEARN_TREE_BYTES): bytes inside a nested value (Python's
    /// bytes: digest(value)), sent as a TREE node whose text is the raw bytes (the core writes their hex).
    ByteString(Vec<u8>),
    /// An int of any size, as its decimal text: a named value goes as MOJOLEARN_VALUE_UNTYPED | INT, a node of a nested
    /// value as MOJOLEARN_TREE_BIGINT (the header's one form of an integer outside int64; the core reads both).
    BigInt(String),
    /// A record inside a nested value (Python's result object, any object: MOJOLEARN_TREE_RECORD): its class name and
    /// EVERY field in order (the core keeps the public ones).
    Record(String, Vec<(String, Value)>),
    /// Any other value inside a nested value, by its type name (MOJOLEARN_TREE_OTHER; the core refuses it where reached).
    Other(String),
    /// A tensor of a `Session` (its id) inside a nested value, told from the number (MOJOLEARN_TREE_TENSOR, lane w885):
    /// what a [`SessionTensor`] is as a value, and the parts of [`Value::sparse_tensor`].
    Tensor(i64),
    /// An array inside a nested value (MOJOLEARN_TREE_ARRAY): its index in the array list sent beside the TREE
    /// (digest's `items`: [`TreeArg::tree`]).
    ArrayItem(usize),
    /// The value sent as ONE TREE whatever it is (a leaf as a one-node tree: digest's `structure`).
    Tree(Box<Value>),
    /// A float32 array (ABI 15, lane forms-a: an NN block's state piece), row-major (`cols` 0: a vector), DESCRIBED to
    /// the core over the shared buffer (MOJOLEARN_VALUE_STRIDED, no conversion). Given to a construction or set_params
    /// it is LENT for the state's life (the core keeps a view of a dense one of >= 64 elements and reads and writes the
    /// state in place): the estimator holds this [`SharedF32`] (its params), so the buffer stays alive and unmoved;
    /// the caller keeps a clone to read the state between calls ([`SharedF32::to_vec`]). Made by [`Value::float32`].
    Float32 {
        /// The elements, row-major (shared with the caller and the core).
        data: SharedF32,
        /// Its columns (0: a vector).
        cols: usize,
    },
    /// An array of ANY shape (rank 1 .. 8) and element type (lane w560-array-params), DESCRIBED to the core
    /// (MOJOLEARN_VALUE_STRIDED: an integer type as INTEGERS, a float type as ARRAY): its true shape and element type
    /// reach the parameter, which takes any rank where it reads them (RandomStream's array parameters, choice's `a`,
    /// answered in its own element type) and refuses a rank above 2 in its words elsewhere. Made by [`Value::shaped`].
    Shaped {
        /// The elements' bytes in C (row-major) order, native byte order.
        bytes: Vec<u8>,
        /// Its element type (MOJOLEARN_DTYPE_*).
        dtype: i64,
        /// Its extents, axis 0 first.
        shape: Vec<i64>,
        /// An integer (or bool) element type: sent as INTEGERS.
        ints: bool,
    },
}

/// An element type [`Value::shaped`] describes (lane w560-array-params): its MOJOLEARN_DTYPE_* word and whether it is
/// an integer type.
pub trait ShapedElement: Copy {
    /// The element type's MOJOLEARN_DTYPE_* word.
    const DTYPE: i64;
    /// An integer (or bool) type.
    const INTS: bool;
}
macro_rules! shaped_element {
    ($($t:ty => $d:ident, $i:expr);* $(;)?) => {
        $(impl ShapedElement for $t { const DTYPE: i64 = sys::$d; const INTS: bool = $i; })*
    };
}
shaped_element!(f32 => MOJOLEARN_DTYPE_F32, false; f64 => MOJOLEARN_DTYPE_F64, false; i8 => MOJOLEARN_DTYPE_I8, true;
                u8 => MOJOLEARN_DTYPE_U8, true; i16 => MOJOLEARN_DTYPE_I16, true; u16 => MOJOLEARN_DTYPE_U16, true;
                i32 => MOJOLEARN_DTYPE_I32, true; u32 => MOJOLEARN_DTYPE_U32, true; i64 => MOJOLEARN_DTYPE_I64, true;
                u64 => MOJOLEARN_DTYPE_U64, true; bool => MOJOLEARN_DTYPE_BOOL, true);

impl Value {
    /// An array value of any `shape` (its extents, rank 1 .. 8, product `data.len()`) and element type `T`, its
    /// elements `data` in C (row-major) order (lane w560-array-params; see [`Value::Shaped`]). Refused when the shape
    /// does not hold the elements. One copy of the elements' bytes into the value.
    pub fn shaped<T: ShapedElement>(data: &[T], shape: &[usize]) -> Result<Value> {
        let count: usize = shape.iter().product();
        if shape.is_empty() || shape.len() > 8 || count != data.len() {
            return Err(Error::adapter("ValueError", format!("{} elements are not an array of shape {shape:?} (rank 1 .. 8)",
                                                            data.len())));
        }
        // SAFETY: T is one of the plain element types above (no padding, no pointers): its bytes are its value
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) };
        Ok(Value::Shaped { bytes: bytes.to_vec(), dtype: T::DTYPE, shape: shape.iter().map(|&e| e as i64).collect(),
                           ints: T::INTS })
    }
}

/// A float32 buffer SHARED WITH THE CORE (ABI 15, lane forms-a; header MOJOLEARN_VALUE_LENT: "an owned Vec / Arc in
/// Rust"): allocated once, never moved or resized, kept alive by every holder (the caller's clones, the estimator it
/// was lent to, every state cloned from that one). The core may write it in place during a call of the estimator it
/// was lent to, so its elements are interior-mutable (`UnsafeCell`); read them between such calls.
#[derive(Clone)]
pub struct SharedF32(Arc<SharedF32Buf>);

struct SharedF32Buf(Box<[std::cell::UnsafeCell<f32>]>);

// SAFETY: the elements are written only by the core during a call of the one estimator the buffer was lent to, which
// is used from one thread at a time (header "THREADS"); this crate reads them only through `to_vec` / `get`, which the
// caller makes between such calls (the same rule as any buffer the C library borrows).
unsafe impl Send for SharedF32Buf {}
// SAFETY: as Send above.
unsafe impl Sync for SharedF32Buf {}

impl SharedF32 {
    /// A shared buffer holding `data` (moved in, no copy of its elements beyond the one allocation).
    pub fn new(data: Vec<f32>) -> SharedF32 {
        SharedF32(Arc::new(SharedF32Buf(data.into_iter().map(std::cell::UnsafeCell::new).collect())))
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.0 .0.len()
    }

    /// True when it holds none.
    pub fn is_empty(&self) -> bool {
        self.0 .0.is_empty()
    }

    /// Element `i` as it is now (read between calls of the estimator it was lent to).
    pub fn get(&self, i: usize) -> Option<f32> {
        // SAFETY: no call of the core runs on this buffer while the caller reads it (the type's rule)
        self.0 .0.get(i).map(|c| unsafe { *c.get() })
    }

    /// The elements as they are now (one copy; read between calls of the estimator it was lent to).
    pub fn to_vec(&self) -> Vec<f32> {
        // SAFETY: as `get`
        self.0 .0.iter().map(|c| unsafe { *c.get() }).collect()
    }

    /// The address the core reads and writes (the first element; NULL when empty).
    fn as_ptr(&self) -> *const f32 {
        if self.0 .0.is_empty() {
            ptr::null()
        } else {
            self.0 .0.as_ptr().cast::<f32>()
        }
    }
}

impl fmt::Debug for SharedF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SharedF32({} elements at {:p})", self.len(), self.as_ptr())
    }
}

impl PartialEq for SharedF32 {
    /// The same buffer (one allocation shared), never an element comparison.
    fn eq(&self, other: &SharedF32) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// One TEXT leaf of a TREE with its length (a dict's key, a text value): [`tree_node`]'s own form of a text.
fn tree_text(s: &str, words: &mut Vec<i64>, nums: &mut Vec<f64>, texts: &mut Vec<u8>) {
    words.extend_from_slice(&[sys::MOJOLEARN_VALUE_TEXT, s.len() as i64 + 1]); // (a str's length fits an isize)
    nums.push(0.0);
    texts.extend_from_slice(s.as_bytes());
    texts.push(0);
}

/// A nested value laid out as the core reads a TREE value (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE): pre-order nodes,
/// two int64 words each (kind | child count << 8; an INT's exact value or an ESTIMATOR's word), one f64 each (a FLOAT's
/// / BOOL's value) and one NUL-ended text each (a TEXT's). Layout only: one walk of the value.
fn tree_node<'v>(v: &'v Value, words: &mut Vec<i64>, nums: &mut Vec<f64>, texts: &mut Vec<u8>, nested: &mut Vec<&'v StateLock>) -> Result<()> {
    if let Value::Tree(inner) = v {
        return tree_node(inner, words, nums, texts, nested);
    }
    // this node's own words, number and text first (pre-order), then its children
    const NO_TEXT: &[u8] = b"";
    let (kind, count, exact, number, text): (i64, usize, i64, f64, &[u8]) = match v {
        Value::None => (sys::MOJOLEARN_VALUE_NONE, 0, 0, 0.0, NO_TEXT),
        // thin3-core / thin4-g1: a BYTES leaf goes RAW with word 2 = its count + 1 (the core writes the hex; this
        // runtime's hex writer deleted); a Vec's length is at most isize::MAX: `as i64` is exact
        Value::ByteString(b) => (sys::MOJOLEARN_TREE_BYTES, 0, b.len() as i64 + 1, 0.0, b.as_slice()),
        Value::BigInt(d) => (sys::MOJOLEARN_TREE_BIGINT, 0, 0, 0.0, d.as_bytes()),
        Value::Other(t) => (sys::MOJOLEARN_TREE_OTHER, 0, 0, 0.0, t.as_bytes()),
        Value::Tensor(id) => (sys::MOJOLEARN_TREE_TENSOR, 0, *id, 0.0, NO_TEXT),
        Value::Record(class, fields) => (sys::MOJOLEARN_TREE_RECORD, fields.len(), 0, 0.0, class.as_bytes()),
        // a slice index is at most isize::MAX: `as i64` is exact
        Value::ArrayItem(k) => (sys::MOJOLEARN_TREE_ARRAY, 0, *k as i64, 0.0, NO_TEXT),
        Value::Int(i) => (sys::MOJOLEARN_VALUE_INT, 0, *i, *i as f64, NO_TEXT),
        Value::Float(f) => (sys::MOJOLEARN_VALUE_FLOAT, 0, 0, *f, NO_TEXT),
        Value::Bool(b) => (sys::MOJOLEARN_VALUE_BOOL, 0, 0, f64::from(u8::from(*b)), NO_TEXT),
        // thin2-g1 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): word 2 = its UTF-8 byte length + 1, so the
        // core reads it whole (a NUL byte inside kept); a String's length is at most isize::MAX: `as i64` is exact
        Value::Text(s) => (sys::MOJOLEARN_VALUE_TEXT, 0, s.len() as i64 + 1, 0.0, s.as_bytes()),
        Value::Estimator(n) => {
            if let Nested::State(s) = n {
                nested.push(&s.lock);
            }
            (sys::MOJOLEARN_VALUE_ESTIMATOR, 0, n.word(), 0.0, NO_TEXT)
        }
        Value::Numbers(items) => (sys::MOJOLEARN_TREE_TUPLE, items.len(), 0, 0.0, NO_TEXT),
        Value::List(items) => (sys::MOJOLEARN_TREE_LIST, items.len(), 0, 0.0, NO_TEXT),
        Value::Tuple(items) => (sys::MOJOLEARN_TREE_TUPLE, items.len(), 0, 0.0, NO_TEXT),
        Value::Map(entries) => (sys::MOJOLEARN_TREE_DICT, entries.len(), 0, 0.0, NO_TEXT),
        Value::Dict(Dict::Text(entries)) => (sys::MOJOLEARN_TREE_DICT, entries.len(), 0, 0.0, NO_TEXT),
        Value::Dict(Dict::Mixed(entries)) => (sys::MOJOLEARN_TREE_DICT, entries.len(), 0, 0.0, NO_TEXT),
        other => {
            return Err(Error::adapter("TypeError", format!("{other:?} is not a value the core takes inside a nested value")));
        }
    };
    // a TEXT or BYTES leaf travels with its length (above); every other node's text is NUL-ended, so a NUL there is
    // refused
    if kind != sys::MOJOLEARN_VALUE_TEXT && kind != sys::MOJOLEARN_TREE_BYTES && text.contains(&0) {
        return Err(nul_error("a text inside a nested value"));
    }
    words.extend_from_slice(&[kind | ((count as i64) << 8), exact]);
    nums.push(number);
    texts.extend_from_slice(text);
    texts.push(0);
    match v {
        Value::Numbers(items) => {
            for x in items {
                tree_node(&Value::Float(*x), words, nums, texts, &mut Vec::new())?;
            }
        }
        Value::List(items) | Value::Tuple(items) => {
            for x in items {
                tree_node(x, words, nums, texts, nested)?;
            }
        }
        Value::Map(entries) | Value::Record(_, entries) => {
            for (k, x) in entries {
                // the key node (a TEXT leaf with its length, as above: a key holding NUL travels whole), then its value
                tree_text(k, words, nums, texts);
                tree_node(x, words, nums, texts, nested)?;
            }
        }
        Value::Dict(Dict::Text(entries)) => {
            for (k, x) in entries {
                tree_text(k, words, nums, texts);
                tree_node(&Value::Float(*x), words, nums, texts, &mut Vec::new())?;
            }
        }
        Value::Dict(Dict::Mixed(entries)) => {
            for (k, x) in entries {
                tree_text(k, words, nums, texts);
                match x {
                    DictValue::Number(n) => tree_node(&Value::Float(*n), words, nums, texts, &mut Vec::new())?,
                    DictValue::Text(t) => tree_text(t, words, nums, texts),
                }
            }
        }
        _ => {}
    }
    Ok(())
}

impl Value {
    /// A sparse matrix whose parts are tensors of a `Session` ([`Value::Tensor`]), by the names of SciPy's parts, for a
    /// function's argument; `format` is "csr", "csc", or "coo", whose `indices` are the columns and `indptr` the rows.
    /// `shape` is `Value::List(vec![rows, columns])`, or a tensor holding them. Rows and columns count from 0.
    pub fn sparse_tensor(data: Value, indices: Value, indptr: Value, shape: Value, format: &str) -> Value {
        let (minor, major) = if format == "coo" { ("col", "row") } else { ("indices", "indptr") };
        Value::Map(vec![
            ("@sparse".to_owned(), Value::Text(format.to_owned())),
            ("data".to_owned(), data),
            (minor.to_owned(), indices),
            (major.to_owned(), indptr),
            ("shape".to_owned(), shape),
        ])
    }

    /// A datetimes value (ABI 11, MOJOLEARN_VALUE_DATETIMES): the [`DateTimes`]' nanoseconds (copied once into the
    /// value; the conversion from `SystemTime` was made once by [`DateTimes::new`]).
    pub fn datetimes(times: &DateTimes) -> Value {
        Value::DateTimes { ns: times.ns.clone(), cols: 0 }
    }

    /// A row-major float64 matrix value (`rows` x `cols`; copied once into the value).
    pub fn array(data: &[f64], rows: usize, cols: usize) -> Result<Value> {
        shape_check(data.len(), rows, cols, "Value::array")?;
        Ok(Value::Array { data: data.to_vec(), cols })
    }

    /// A float64 vector value (copied once into the value).
    pub fn vector(data: &[f64]) -> Value {
        Value::Array { data: data.to_vec(), cols: 0 }
    }

    /// An exact int64 vector value (copied once into the value).
    pub fn integers(data: &[i64]) -> Value {
        Value::Integers { data: data.to_vec(), cols: 0 }
    }

    /// A boolean mask value (copied once into the value; lane wiring-rows).
    pub fn bools(data: &[bool]) -> Value {
        Value::Bools(data.to_vec())
    }

    /// A list of texts, copied once into ONE TEXT COLUMN ([`Value::TextColumn`]; lane w663a: was a `String` made per
    /// text, then packed again at the call): one pass over the items for the byte count, one copy of their bytes
    /// writing each offset as it goes; two allocations, nothing per text.
    pub fn texts<S: AsRef<str>>(items: &[S]) -> Value {
        let total: usize = items.iter().map(|s| s.as_ref().len()).sum();
        let mut bytes: Vec<u8> = Vec::with_capacity(total);
        let mut offsets: Vec<i64> = Vec::with_capacity(items.len() + 1);
        offsets.push(0);
        for s in items {
            bytes.extend_from_slice(s.as_ref().as_bytes());
            offsets.push(bytes.len() as i64);
        }
        Value::TextColumn { bytes, offsets }
    }

    /// lane adapt2 (nn1b W4: a keyword whose manifest "tuple_items" lists item types, Python's list of tuples; an int
    /// field as its decimal text): ONE nested value, a list of tuples of texts, which the core reads (lane w712,
    /// deleted: each tuple's fields joined by a separator here).
    pub fn tuple_texts<S: AsRef<str>>(tuples: &[&[S]]) -> Value {
        let row = |t: &[S]| Value::Tuple(t.iter().map(|s| Value::Text(s.as_ref().to_owned())).collect());
        Value::List(tuples.iter().map(|t| row(t)).collect())
    }

    /// lane adapt2 (nn2b2 W2: a function parameter marked "lent_text"): an integer beyond i64 (a seed up to 2^64 - 1)
    /// as its decimal text; the core reads the digits.
    pub fn decimal(digits: &str) -> Value {
        Value::Text(digits.to_owned())
    }

    /// A plain list of estimators.
    pub fn estimators(items: &[Nested]) -> Value {
        Value::EstimatorList { names: None, items: items.to_vec() }
    }

    /// A list of (name, estimator) pairs.
    pub fn named_estimators(items: &[(&str, Nested)]) -> Value {
        Value::EstimatorList {
            names: Some(items.iter().map(|(n, _)| (*n).to_owned()).collect()),
            items: items.iter().map(|(_, e)| e.clone()).collect(),
        }
    }

    /// EXPLICIT FOLDS (scikit-learn's list of (train, test) index pairs given as `cv`: TargetEncoder's,
    /// cross_validate's, a search's) as ONE TREE (lane adapters-thin, rows 7, 8: a list of pairs, each a list of two
    /// lists of ints), the nested value any list is. The core recognises explicit folds in it and checks them in
    /// scikit-learn's words. The rows are 0-based, as Rust counts. (Deleted: THE FOLDS WORDS, Value::FoldPairs.)
    pub fn fold_pairs(pairs: &[(&[i64], &[i64])]) -> Value {
        let side = |rows: &[i64]| Value::List(rows.iter().map(|&r| Value::Int(r)).collect());
        Value::List(pairs.iter().map(|(train, test)| Value::List(vec![side(train), side(test)])).collect())
    }

    /// A float32 array value over a SHARED buffer (`cols` 0: a vector; refused when `cols` does not divide its length).
    /// Lent on a construction (the NN blocks' in-place state): see [`Value::Float32`].
    pub fn float32(data: SharedF32, cols: usize) -> Result<Value> {
        if cols > 0 && data.len() % cols != 0 {
            return Err(Error::adapter("ValueError", format!("{} float32 elements are not rows of {cols} columns", data.len())));
        }
        Ok(Value::Float32 { data, cols })
    }
}

/// The `mojolearn_strided` of a [`Value::Float32`]: rank 2 row-major (byte strides 4 x cols, 4), or rank 1 for a vector.
fn f32_descriptor(data: &SharedF32, cols: usize) -> sys::mojolearn_strided {
    // a buffer's length is at most isize::MAX: `as i64` is exact
    let p = data.as_ptr().cast::<c_void>();
    if cols == 0 {
        describe(p, sys::MOJOLEARN_DTYPE_F32, &[data.len() as i64], None, 0)
    } else {
        describe(p, sys::MOJOLEARN_DTYPE_F32, &[(data.len() / cols) as i64, cols as i64], None, 0)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Value {
        Value::Int(v)
    }
}
/// A u64 below 2^63 is an int; from 2^63 on a [`Value::BigInt`] of its digits, the header's one form of an integer
/// outside int64 (MOJOLEARN_VALUE_UNTYPED | INT as a named value, a MOJOLEARN_TREE_BIGINT node inside a nested value),
/// which the core takes or refuses in its own words. (Was a TEXT value.)
impl From<u64> for Value {
    fn from(v: u64) -> Value {
        match i64::try_from(v) {
            Ok(i) => Value::Int(i),
            Err(_) => Value::BigInt(v.to_string()),
        }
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

/// THE BUILDER SETTERS (adapters-dedup-PLAN.md Layer 2, lane thin-g1): the generated builders' setters as ONE table, a
/// row per parameter (its doc comments, `ident(Type) c"name" => |value| <its Value>;`), each expanded to
/// `pub fn ident(mut self, value: Type) -> Self` putting the value under the parameter's name: the same public API
/// and rustdoc the template wrote out whole before. Used inside a builder's `impl` (whose struct holds `params`).
macro_rules! setters {
    ($($(#[$attr:meta])* $ident:ident($ty:ty) $key:literal => |$v:ident| $conv:expr;)*) => {
        $(
            $(#[$attr])*
            pub fn $ident(mut self, $v: $ty) -> Self {
                self.params.put_static($key, $conv);
                self
            }
        )*
    };
}
pub(crate) use setters;

/// A FUNCTION WRAPPER'S BODY: the call builder `$s` with the required arguments sent, one statement of [`FunctionCall`]
/// each (`array(c"a", a.into())`, `value(c"n", Value::Int(n))`). Written as statements, so a call costs what the same
/// statements written out cost.
macro_rules! call_of {
    ($s:ident $(, $m:ident($($e:expr),+))*) => {{
        #[allow(unused_mut)] // (a function without a required argument)
        let mut call = $crate::runtime::FunctionCall::new();
        $(call.$m($($e),+);)*
        $s { call }
    }};
}
pub(crate) use call_of;

/// A FUNCTION'S CALL BUILDER: the type `$s` of the function `$f` whose cell is `$cell`, `keyword`, the parts named in
/// brackets, and a row per optional argument (its doc comments, `name: Type = statement;`), each expanded to
/// `pub fn name(mut self, name: Type) -> Self` with that statement of [`FunctionCall`]. The parts: `[call]`, `call()`
/// answering the [`Outputs`] (a function that answers an object or a model writes its own); `[call_in Session function]`,
/// `call_in` through that method of that class.
macro_rules! call_builder {
    (@$cell:ident call) => {
        /// Runs it: one `mojolearn_function_call` (the function found once per process, by its path).
        pub fn call(self) -> $crate::runtime::Result<$crate::runtime::Outputs> {
            self.call.run(&$cell)
        }
    };
    (@$cell:ident call_in $session:ident $function:ident) => {
        /// Runs it in `session` (a [`crate::SessionTensor`], or an array, in each array's place): the answer's tensors.
        pub fn call_in(self, session: &$crate::estimators::$session) -> $crate::runtime::Result<$crate::runtime::SessionAnswer> {
            let call = |arrays: &[Option<$crate::runtime::ArrayRef<'_>>], options: &$crate::runtime::Options<'_>| session.$function(arrays, options);
            self.call.run_in(&$cell, &call)
        }
    };
    ($f:ident => $s:ident<$lt:lifetime>, $cell:ident $([$($part:tt)+])*; $($(#[$attr:meta])* $arg:ident: $ty:ty = $m:ident($($e:expr),+);)*) => {
        #[doc = concat!("The call of [`", stringify!($f), "`]: its optional arguments, then [`", stringify!($s), "::call`].")]
        #[must_use]
        pub struct $s<$lt> {
            call: $crate::runtime::FunctionCall<$lt>,
        }

        impl<$lt> $s<$lt> {
            $(
                $(#[$attr])*
                pub fn $arg(mut self, $arg: $ty) -> Self {
                    self.call.$m($($e),+);
                    self
                }
            )*

            /// Any other keyword by its Python name (the core refuses an unknown one in Python's words).
            pub fn keyword(mut self, name: &str, value: impl Into<$crate::runtime::Value>) -> Self {
                self.call.keyword(name, value.into());
                self
            }

            $($crate::runtime::call_builder!(@$cell $($part)+);)*
        }
    };
}
pub(crate) use call_builder;

/// A FROZEN DISTRIBUTION'S SETTERS: the rows of [`call_builder`], each statement into the held arguments ([`Held`]).
/// Used inside the type's `impl` (its struct holds `held`).
macro_rules! held_setters {
    ($($(#[$attr:meta])* $arg:ident: $ty:ty = $m:ident($($e:expr),+);)*) => {
        $(
            $(#[$attr])*
            pub fn $arg(mut self, $arg: $ty) -> Self {
                self.held.$m($($e),+);
                self
            }
        )*
    };
}
pub(crate) use held_setters;

/// A FROZEN DISTRIBUTION'S METHODS: a row per method (its doc comments, `name(own: Type, ...) -> Builder, [held, ...];`),
/// each the function's builder made of the method's own arguments and the held required ones, with the held optional
/// ones applied. Used inside the type's `impl`, in the module of the functions.
macro_rules! held_methods {
    ($($(#[$attr:meta])* $f:ident($($arg:ident: $ty:ty),*) -> $s:ty, [$($fixed:ident),*];)*) => {
        $(
            $(#[$attr])*
            pub fn $f(&self $(, $arg: $ty)*) -> $s {
                let mut builder = $f($($arg,)* $(self.$fixed),*);
                self.held.apply(&mut builder.call);
                builder
            }
        )*
    };
}
pub(crate) use held_methods;

/// THE ESTIMATOR SHELL (lane thin6-g1, decided item 7: the generated wrappers' repeated parts once): the type
/// `pub struct $name { inner: Estimator }` (its docs the caller's, then the builder note), its builder
/// `pub struct $builder { params: Params }` with `set`, `$name::builder()`, the private `from_inner` that
/// [`estimator_members`] uses, and `From<&$name> for Value`; with `plain`, also the builder's `build()` (one
/// construction call). `custom`: the template writes the type's own `build` (named, construct_with, construct_input).
/// The same public API and rustdoc the template wrote out whole per estimator before (~45 lines each).
macro_rules! estimator_type {
    ($(#[$doc:meta])* $name:ident, $(#[$bdoc:meta])* $builder:ident, $c:literal, plain) => {
        $crate::runtime::estimator_type!($(#[$doc])* $name, $(#[$bdoc])* $builder, $c, custom);

        impl $builder {
            /// Makes the estimator: the core's constructor checks run now, in Python's words; every other check runs
            /// at fit, as in Python. ARRAY / INTEGERS values are lent to the core (no copy) and kept by the
            /// estimator.
            pub fn build(self) -> $crate::runtime::Result<$name> {
                Ok($name { inner: $crate::runtime::Estimator::make_static($c, self.params)? })
            }
        }
    };
    ($(#[$doc:meta])* $name:ident, $(#[$bdoc:meta])* $builder:ident, $c:literal, custom) => {
        $(#[$doc])*
        ///
        #[doc = concat!("Made by [`", stringify!($name), "::builder`] with the Python class's parameters: only the ones set are sent; the core")]
        /// applies every default, check and refusal text. Fitted in place; dropping it frees its core state.
        #[derive(Debug)]
        pub struct $name {
            inner: $crate::runtime::Estimator,
        }

        $(#[$bdoc])*
        #[derive(Clone, Debug, Default)]
        #[must_use]
        pub struct $builder {
            params: $crate::runtime::Params,
        }

        impl $builder {
            /// Any parameter by its Python name, as any [`Value`] (the core refuses an unknown name in Python's
            /// words).
            pub fn set(mut self, name: &str, value: impl Into<$crate::runtime::Value>) -> Self {
                self.params.set(name, value);
                self
            }
        }

        impl $name {
            /// A builder with every parameter at the Python class's default.
            pub fn builder() -> $builder {
                $builder::default()
            }

            #[allow(dead_code)] // the target of estimator_members' clone_unfitted / restore_state and the loads
            // (audit w632a: crate-visible, so a generated function that answers ONE new state of this class returns
            // this struct of it: functions.rs `call`)
            pub(crate) fn from_inner(inner: $crate::runtime::Estimator) -> Self {
                $name { inner }
            }
        }

        impl $crate::runtime::SessionClass for $builder {
            #[doc(hidden)]
            fn settings(self) -> (&'static std::ffi::CStr, $crate::runtime::Params) {
                ($c, self.params)
            }
        }

        impl From<&$name> for $crate::runtime::Value {
            /// The estimator as a nested estimator value (its handle; the core clones its settings).
            fn from(e: &$name) -> $crate::runtime::Value {
                $crate::runtime::Value::from(&e.inner)
            }
        }

        impl AsRef<$crate::runtime::Estimator> for $name {
            /// The estimator's core state: an item of a varargs constructor's slice (lane w664, the manifest's
            /// class-level "varargs": `Sequential::with_layers(&[&a, &b, &c])`), read for its handle only.
            fn as_ref(&self) -> &$crate::runtime::Estimator {
                &self.inner
            }
        }
    };
}
pub(crate) use estimator_type;

/// THE ONE-CALL MEMBERS (lane thin6-g1, decided item 7): a generated method or attribute accessor whose body is one
/// call of the generic [`Estimator`] is ONE row, `#[doc = "..."] ro|rw name['a, T: Element](arg: Type, ...) -> Ret =
/// call(expr, ...);`, expanded to `pub fn name<'a, T: Element>(&self | &mut self, arg: Type, ...) -> Result<Ret> {
/// self.inner.call(expr, ...) }`: the same public API and rustdoc the template wrote out as five lines each before
/// (doc, signature, body, brace, blank). `ro` takes `&self`, `rw` `&mut self`. Used inside the type's `impl` (its
/// struct holds `inner: Estimator`).
macro_rules! members {
    (@one ro $(#[$attr:meta])* $name:ident $([$($gen:tt)*])? ($($arg:ident: $aty:ty),*) -> $ret:ty = $call:ident($($e:expr),*)) => {
        $(#[$attr])*
        pub fn $name $(<$($gen)*>)? (&self $(, $arg: $aty)*) -> $crate::runtime::Result<$ret> {
            self.inner.$call($($e),*)
        }
    };
    (@one rw $(#[$attr:meta])* $name:ident $([$($gen:tt)*])? ($($arg:ident: $aty:ty),*) -> $ret:ty = $call:ident($($e:expr),*)) => {
        $(#[$attr])*
        pub fn $name $(<$($gen)*>)? (&mut self $(, $arg: $aty)*) -> $crate::runtime::Result<$ret> {
            self.inner.$call($($e),*)
        }
    };
    ($($(#[$attr:meta])* $recv:ident $name:ident $([$($gen:tt)*])? ($($arg:ident: $aty:ty),*) -> $ret:ty = $call:ident($($e:expr),*);)*) => {
        $(
            $crate::runtime::members!(@one $recv $(#[$attr])* $name $([$($gen)*])? ($($arg: $aty),*) -> $ret = $call($($e),*));
        )*
    };
}
pub(crate) use members;

/// THE MEMBERS EVERY GENERATED ESTIMATOR HAS (lane thin4-g1, D4 docs-once): digest, training_digest,
/// runtime_numeric_mode, runtime_vendor, clone_unfitted, warnings, to_saved_state, restore_state, kernel_devices,
/// kernel_modes, as_estimator, as_estimator_mut, into_estimator and release, written ONCE here with their docs (rustdoc
/// shows them on every type, the class's Python name in the text) instead of ~70 generated lines per estimator. Used
/// inside the type's `impl` (its struct holds `inner: Estimator` and has `fn from_inner(inner: Estimator) -> Self`).
///
/// NAMES (orchestrator's decision, audit left-rust, 2026-12-10): a generated member keeps the CORE's name; these are
/// the runtime's own helpers, named so that no core method or attribute meets them (was: close, vendor_used,
/// numeric_mode_used, save_state, devices, modes, which Session's close / save_state, CausalLM's vendor_used and
/// numeric_mode_used, DistributedIVFIndex's devices met). The Rust template fails generation, naming both sides, if a
/// core name ever meets one of them (rust_template.RUNTIME_HELPERS). ONE RULE (lane rust-offered, 2026-12-10): the
/// generic [`Estimator`] names these helpers the same (`release`, `runtime_vendor`, `runtime_numeric_mode`,
/// `to_saved_state`, `save_bytes`, `load_bytes`; was `close`, `vendor_used`, `numeric_mode_used`, `save_state`, `save`,
/// `load`), so a helper has one name in the crate whichever type it is called on.
macro_rules! estimator_members {
    ($py:literal, [$($dev:literal),*], [$($mode:literal),*]) => {
        /// The fitted digest: 64 lowercase hex digits, the core's rule (refused in words in `fast` mode and before
        /// a fit).
        pub fn digest(&self) -> Result<String> {
            self.inner.digest()
        }

        /// The training digest: 64 lowercase hex digits over the fit's training records ([`Estimator::training_digest`]).
        pub fn training_digest(&self) -> Result<String> {
            self.inner.training_digest()
        }

        /// Python's `numeric_mode_used()`: the numeric mode this model runs in.
        pub fn runtime_numeric_mode(&self) -> Result<Mode> {
            self.inner.runtime_numeric_mode()
        }

        /// Python's `vendor_used()`: the vendor of the column this model runs on.
        pub fn runtime_vendor(&self) -> Result<Vendor> {
            self.inner.runtime_vendor()
        }

        #[doc = concat!("scikit-learn's `clone`: a new unfitted `", $py, "` with these parameters ([`Estimator::clone_unfitted`]).")]
        pub fn clone_unfitted(&self) -> Result<Self> {
            Ok(Self::from_inner(self.inner.clone_unfitted()?))
        }

        /// The warnings the last fit left, in Python's words.
        pub fn warnings(&self) -> &[Warning] {
            self.inner.warnings()
        }

        /// The fitted state as plain data ([`Estimator::to_saved_state`]).
        pub fn to_saved_state(&self) -> Result<SavedState> {
            self.inner.to_saved_state()
        }

        #[doc = concat!("A fitted `", $py, "` made again from a state it saved ([`Estimator::restore_state`]); a state of another estimator is refused.")]
        pub fn restore_state(saved: &SavedState) -> Result<Self> {
            // (lane behind-c-a: the class expected is this type's, so the core refuses a state of another class in its
            // words, mojolearn_state_load; deleted: this macro's own class compare and refusal text)
            Ok(Self::from_inner(Estimator::restore_state_as(saved, $py)?))
        }

        /// The devices its family has kernels for (the manifest's; the builder's `device` takes one of them); the
        /// linked library runs one column ([`crate::column`]).
        pub fn kernel_devices() -> &'static [&'static str] {
            &[$($dev),*]
        }

        /// The numeric modes its family has kernels for (the manifest's; the builder's `numeric_mode` takes one of
        /// them); the linked library runs one mode ([`crate::column`]).
        pub fn kernel_modes() -> &'static [&'static str] {
            &[$($mode),*]
        }

        /// The generic estimator under it (methods by name, set_params, get_param, ...).
        pub fn as_estimator(&self) -> &Estimator {
            &self.inner
        }

        /// The generic estimator under it, mutably.
        pub fn as_estimator_mut(&mut self) -> &mut Estimator {
            &mut self.inner
        }

        /// The generic estimator under it, by value.
        pub fn into_estimator(self) -> Estimator {
            self.inner
        }

        /// Frees the core state now and reports the status ([`Estimator::release`]).
        pub fn release(self) -> Result<()> {
            self.inner.release()
        }
    };
}
pub(crate) use estimator_members;

/// THE MODEL FILE MEMBERS of a class the core's model file serves (lane thin4-g1, D4): save_bytes, save_to, load_bytes
/// and load_from, written once (as [`estimator_members`]). (Audit left-rust, 2026-12-10: save / load renamed
/// save_bytes / load_bytes, the runtime's helpers, so the core's own `Sequential.load` keeps its name.)
macro_rules! model_file_members {
    ($py:literal, $c:literal) => {
        /// The model file's bytes, Python's `save` format ([`Estimator::save_bytes`]).
        pub fn save_bytes(&self) -> Result<Vec<u8>> {
            self.inner.save_bytes()
        }

        /// The model file written to `path` ([`Estimator::save_to`]).
        pub fn save_to(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
            self.inner.save_to(path)
        }

        #[doc = concat!("A fitted `", $py, "` from a model file's bytes (a file Python saved included; one of another class is refused in words), on `device` (None: the library's column) ([`Estimator::load_bytes`]).")]
        pub fn load_bytes(bytes: &[u8], device: Option<Device>) -> Result<Self> {
            Ok(Self::from_inner(Estimator::load_static($c, bytes, device)?))
        }

        /// [`Self::load_bytes`] from a file.
        pub fn load_from(path: impl AsRef<std::path::Path>, device: Option<Device>) -> Result<Self> {
            Ok(Self::from_inner(Estimator::load_from_static($c, path.as_ref(), device)?))
        }
    };
}
pub(crate) use model_file_members;

/// Named values: what a builder sets (only the parameters given are sent; the core applies the rest's defaults).
///
/// Each value is SHARED (an `Arc`), never copied by a clone: ABI 11 (decision (q)) lends a constructor's and
/// set_params' ARRAY / INTEGERS values to the core for the state's life (MOJOLEARN_VALUE_LENT), so the estimator keeps
/// its values, and a clone of it (whose state may keep the same pointers) shares them.
#[derive(Clone, Debug, Default)]
pub struct Params {
    entries: Vec<(Key, Arc<Value>)>,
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
        self.put_shared(key, Arc::new(value));
    }

    /// Sets a shared value (a set_params value kept by the estimator: the one the core was lent, no copy).
    fn put_shared(&mut self, key: Key, value: Arc<Value>) {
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

/// AN ESTIMATOR THAT KEEPS THE CALLER'S ARRAYS (an optimizer's params; adapters4, genfix4 G4-2, the manifest's
/// "held_by"): a method of another estimator that takes it (GradScaler::step(optimizer, ...)) passes these arrays first
/// in its block and the estimator itself as its value. Implemented by every generated type that keeps arrays.
pub trait HeldArrays {
    /// The arrays it keeps (the caller's own, borrowed for its life; never copied).
    fn held_arrays(&self) -> &[ArrayRef<'_>];
    /// It as a value (its estimator handle, as `Value::from(&it)`).
    fn held_value(&self) -> Value;
}

/// The optional inputs of a call: sample weights and the method's keywords (by their Python names; the core refuses
/// an unknown keyword in Python's words: `"<Class>.fit() got an unexpected keyword argument ..."`).
#[derive(Clone, Debug, Default)]
pub struct Options<'a> {
    sample_weight: Option<View<'a>>,
    /// lane w39-owners: a dense MATRIX sample_weight (more than one column: a sequence estimator's (n_records,
    /// max_length), one weight a step) DESCRIBED once, a rank-2 `mojolearn_strided` over the caller's own elements
    /// (boxed: stable while the options move), passed with MOJOLEARN_LAYOUT_STRIDED so the core reads its shape and
    /// refuses it for an estimator that takes one weight a row in words naming that shape (was: rows * cols elements as
    /// a plain vector, refused in its length words). None for a vector, a described or a sparse weight.
    weight_desc: Option<Box<sys::mojolearn_strided>>,
    keywords: Params,
    /// lane wire-gen2 (lack-a2 W10): a fit's keyword ARRAYS (`keyword_array`), sent in the call's array block.
    arrays: Vec<(String, View<'a>)>,
    /// lane mrun-g1: a method's NAMED arrays of any rank and dtype (`array`), sent in the call's array block with their
    /// own rank, extents and dtype by [`Estimator::call_member`].
    refs: Vec<(String, ArrayRef<'a>)>,
}

impl<'a> Options<'a> {
    /// No weights, no keywords.
    pub fn new() -> Self {
        Options::default()
    }

    /// Sample weights, one per row (float32 or float64; borrowed, cast once by the core); a matrix of more than one
    /// column keeps its shape (a sequence estimator's one weight a step; any other estimator refuses it, naming it).
    pub fn sample_weight(mut self, weights: impl Into<View<'a>>) -> Self {
        let w: View<'a> = weights.into();
        self.weight_desc = None;
        let plain = w.dtype & !sys::MOJOLEARN_LAYOUT_COLUMN_MAJOR & !0xff == 0;
        if w.matrix && w.cols > 1 && !w.data.is_null() && plain {
            // layout words only (the core decides): the caller's bytes, row-major or column-major, by byte strides
            let e = element_size(w.element()) as i64;
            let strides = if w.dtype & sys::MOJOLEARN_LAYOUT_COLUMN_MAJOR != 0 { [e, e * w.rows] } else { [e * w.cols, e] };
            self.weight_desc = Some(Box::new(describe(w.data, w.element(), &[w.rows, w.cols], Some(&strides), 0)));
        }
        self.sample_weight = Some(w);
        self
    }

    /// One keyword of the method (`feature_importances`, `copy`, ...).
    pub fn keyword(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.keywords.set(name, value);
        self
    }

    /// lane wire-gen2 (lack-a2 W10): one array of a fit keyword whose value is arrays (GradientBoosting's eval_set
    /// tuple (X_val, y_val): call it once per item, in order, with the same name; group_id, pairs, pairs_weight):
    /// sent in the call's array block under that name, borrowed for the call (the core casts once).
    pub fn keyword_array(mut self, name: &str, array: impl Into<View<'a>>) -> Self {
        self.arrays.push((name.to_owned(), array.into()));
        self
    }

    /// lane mrun-g1: one array the method takes BY NAME (Embedding.forward's `ids`, a layer's `grad_out`), of any rank
    /// and element type ([`ArrayRef`]), borrowed for the call: sent in the call's array block under that name by
    /// [`Estimator::call_member`] (the core checks it against the method's arrays in its words).
    pub fn array(mut self, name: &str, array: ArrayRef<'a>) -> Self {
        self.refs.push((name.to_owned(), array));
        self
    }

    fn weights(&self) -> (*const c_void, i64, i64) {
        match (&self.weight_desc, &self.sample_weight) {
            // a described matrix: the descriptor's address (it says the shape; the length word is not read for it)
            (Some(d), _) => (ptr::addr_of!(**d).cast::<c_void>(), d.extent0, sys::MOJOLEARN_LAYOUT_STRIDED),
            (None, Some(w)) => (w.data, w.rows * w.cols, w.element()),
            (None, None) => (ptr::null(), 0, 0),
        }
    }
}

fn weights_of(options: Option<&Options<'_>>) -> (*const c_void, i64, i64) {
    options.map_or((ptr::null(), 0, 0), Options::weights)
}

// (Deleted, lane behind-c-a E1: `has_block`, the test that chose mojolearn_member_call_named over mojolearn_member_fit /
// _call for a call with an array block: every call is the one named call, which takes the block.)

/// THE CALL'S ARRAY BLOCK (audit of lane rust-offered: a named array was DROPPED by every call path but the dynamic
/// one: fit_spec sent only the keyword arrays, call_raw and mojolearn_member_fit no block at all, named_handle only the
/// named arrays): every array the options carry, the fit's keyword arrays ([`Options::keyword_array`], in order, a
/// tuple's items repeated under one key) then the method's named arrays ([`Options::array`], each with its own rank,
/// extents and dtype), in the five C arrays of mojolearn_member_call_named. Built once per call (no copy of any
/// element); every pointer points into `self` or into the options' borrowed arrays, so the block is valid while both
/// live. Empty (all NULL, n 0) without options or arrays.
#[derive(Default)]
struct ArrayBlock {
    keys: Vec<CString>,
    key_ptrs: Vec<*const c_char>,
    ptrs: Vec<*const c_void>,
    ranks: Vec<i64>,
    /// a keyword array's (rows, cols) extents (shapes point here; reserved before the first push: no reallocation)
    extents: Vec<[i64; 2]>,
    shapes: Vec<*const i64>,
    dtypes: Vec<i64>,
    /// a BOOL named array's descriptor (ArrayRef::word_for; reserved before the first push: no reallocation)
    descs: Vec<sys::mojolearn_strided>,
}

impl ArrayBlock {
    fn of(options: Option<&Options<'_>>) -> Result<ArrayBlock> {
        let Some(o) = options else { return Ok(ArrayBlock::default()) };
        let n = o.arrays.len() + o.refs.len();
        if n == 0 {
            return Ok(ArrayBlock::default());
        }
        let mut b = ArrayBlock {
            keys: Vec::with_capacity(n),
            key_ptrs: Vec::with_capacity(n),
            ptrs: Vec::with_capacity(n),
            ranks: Vec::with_capacity(n),
            extents: Vec::with_capacity(o.arrays.len()),
            shapes: Vec::with_capacity(n),
            dtypes: Vec::with_capacity(n),
            descs: Vec::with_capacity(o.refs.len()),
        };
        for (k, v) in &o.arrays {
            // driver-loop: over the call's keyword arrays (a handful)
            b.keys.push(c_string(k, "a keyword array's name")?);
            b.ptrs.push(v.data);
            b.dtypes.push(v.dtype);
            // (lane forms-c: a Table, eval_set's X, is rank 2 rows x cols whatever its width, its dtype word
            // MOJOLEARN_X_TABLE: capi/mojolearn_core.h "A TABLE X"; lane last-g1: a matrix, one column included, is rank
            // 2 as the caller's View states it (`matrix`), never guessed from its width)
            b.ranks.push(if v.matrix || v.cols > 1 || v.dtype == sys::MOJOLEARN_X_TABLE { 2 } else { 1 });
            b.extents.push([v.rows, v.cols]);
        }
        for e in &b.extents {
            b.shapes.push(e.as_ptr());
        }
        for (k, a) in &o.refs {
            // driver-loop: over the call's named arrays (a handful)
            b.keys.push(c_string(k, "an array's name")?);
            b.push_ref(Some(a));
        }
        for k in &b.keys {
            b.key_ptrs.push(k.as_ptr());
        }
        Ok(b)
    }

    /// A block of `n` ArrayRefs' words only (no keys), `descs` reserved for every one so no descriptor moves.
    fn with_refs(n: usize) -> ArrayBlock {
        ArrayBlock {
            ptrs: Vec::with_capacity(n),
            ranks: Vec::with_capacity(n),
            shapes: Vec::with_capacity(n),
            dtypes: Vec::with_capacity(n),
            descs: Vec::with_capacity(n),
            ..ArrayBlock::default()
        }
    }

    /// ONE ArrayRef entry (lane adapters-b-owed: the one form of the options' named arrays, a construction's block, an
    /// admit method's arrays and a function's arrays; each had its own copy): its word as every block passes it
    /// (ArrayRef::word_for, lane last-g1: a BOOL array DESCRIBED into `descs`, which must have room: reserved before the
    /// first push, so no descriptor moves), its rank, extents and dtype; an absent one (None) NULL, rank 0, F32.
    fn push_ref(&mut self, a: Option<&ArrayRef<'_>>) {
        match a {
            Some(a) => {
                let (p, d) = a.word_for(&mut self.descs);
                self.ptrs.push(p);
                self.dtypes.push(d);
                self.ranks.push(a.rank);
                self.shapes.push(a.shape.as_ptr());
            }
            None => {
                self.ptrs.push(ptr::null());
                self.dtypes.push(sys::MOJOLEARN_DTYPE_F32);
                self.ranks.push(0);
                self.shapes.push(ptr::null());
            }
        }
    }

    /// A ragged call's items appended under one static `key` (audit of lane behind-c-a: call_ragged built its own block
    /// and DROPPED the options' arrays): item i rank 1 of `lengths[i]` elements (`lengths` the caller's, alive past the
    /// call), `parts[i]` its data and dtype word. Once per call; no element copied.
    fn push_items(&mut self, key: &'static CStr, parts: &[(*const c_void, i64, i64)], lengths: &[i64]) {
        for (p, len) in parts.iter().zip(lengths) {
            // driver-loop: over the call's items (one view each)
            self.key_ptrs.push(key.as_ptr());
            self.ptrs.push(p.0);
            self.ranks.push(1);
            self.shapes.push(len as *const i64);
            self.dtypes.push(p.2);
        }
    }

    /// The block's entry count (a handful: exact).
    fn n(&self) -> i64 {
        self.ptrs.len() as i64
    }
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
    owned_bytes: Vec<Vec<u8>>,
    /// lane forms-a: the strided descriptors of float32 values (boxed: each address stays put while the pack grows)
    #[allow(clippy::vec_box)]
    owned_desc: Vec<Box<sys::mojolearn_strided>>,
    /// The use locks of the nested states these values pass (held for the call that reads them: [`lock_states`]).
    nested: Vec<&'v StateLock>,
    /// A construction's or set_params' values (ABI 11, decision (q)): MOJOLEARN_VALUE_LENT is or-ed into the kind of
    /// EVERY ARRAY (and float32) value, whatever its size (lane adapters-thin, row 9: the core alone decides view or
    /// copy), whose buffer the estimator then keeps (its `params`) for the state's life.
    lend: bool,
    _values: PhantomData<&'v Value>,
}

fn or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        ptr::null()
    } else {
        v.as_ptr()
    }
}

/// A writable buffer's pointer, NULL when it is empty (a sized-first answer of 0 elements: nothing to write).
fn or_null_mut<T>(v: &mut [T]) -> *mut T {
    if v.is_empty() {
        ptr::null_mut()
    } else {
        v.as_mut_ptr()
    }
}

impl<'v> Packed<'v> {
    /// The options' keywords packed once ([`Packed::params`]), or none (nothing allocated) without options.
    fn of(options: Option<&'v Options<'_>>) -> Result<Self> {
        match options {
            Some(o) => Packed::params(&o.keywords),
            None => Ok(Packed::empty()),
        }
    }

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
            owned_bytes: Vec::new(),
            owned_desc: Vec::new(),
            nested: Vec::new(),
            lend: false,
            _values: PhantomData,
        }
    }

    /// lane del-g1 (core12): a NAMED fit's class count ([`Target::codes`]: y int32 codes 0 .. count-1), the reserved INT
    /// keyword "__classes__" mojolearn_member_call_named takes as mojolearn_member_fit takes its `classes`; nothing for
    /// any other y (its word MOJOLEARN_CLASSES_GIVEN, not a count). Once per call.
    fn classes(&mut self, classes: i64) {
        if classes > 0 {
            self.keys.push(c"__classes__".as_ptr());
            self.row(sys::MOJOLEARN_VALUE_INT, classes as f64, classes, ptr::null(), ptr::null(), ptr::null());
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

    /// A construction's or set_params' values, LENT (ABI 11): the caller keeps `params` (its shared values) alive and
    /// unmodified for the state's life (the estimator holds them).
    fn lent_params(params: &'v Params) -> Result<Self> {
        params.ready()?;
        let mut p = Packed::empty();
        p.lend = true;
        for (key, value) in &params.entries {
            p.keys.push(key.as_ptr());
            p.push(value)?;
        }
        Ok(p)
    }

    /// The kind word of an ARRAY value: with MOJOLEARN_VALUE_LENT in a lending pack, whatever its size (lane
    /// adapters-thin, row 9: the core keeps a view where its rule lends and copies the rest). INTEGERS / DATETIMES never
    /// carry it: the core copies them (their int64 conversion) whatever the flag says.
    fn lent_kind(&self, kind: i64) -> i64 {
        if self.lend && kind == sys::MOJOLEARN_VALUE_ARRAY {
            kind | sys::MOJOLEARN_VALUE_LENT
        } else {
            kind
        }
    }

    // (lane w17-core, cpc1-0092 clippy dead_code: only the unit tests below pack a bare value list)
    #[cfg(test)]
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

    /// ONE TREE value's row (its layout from `tree_node`), the three buffers held by the pack for the call.
    fn tree_row(&mut self, words: Vec<i64>, nums: Vec<f64>, texts: Vec<u8>) {
        let (w, n, t) = (words.as_ptr(), nums.as_ptr(), texts.as_ptr().cast::<c_char>());
        let count = nums.len() as i64;
        self.owned_i64.push(words);
        self.owned_f64.push(nums);
        self.owned_bytes.push(texts);
        self.row(sys::MOJOLEARN_VALUE_TREE, 0.0, count, t, n, w);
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
            Value::Text(s) if s.contains('\0') => {
                // a TEXT value ends at its NUL: a text holding one travels as a TREE of one TEXT leaf with its length
                // (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as Python sends it; the core takes it where it
                // can (a tokenizer's text) and refuses it in its own words elsewhere
                let (mut words, mut nums, mut texts) = (Vec::new(), Vec::new(), Vec::new());
                tree_node(value, &mut words, &mut nums, &mut texts, &mut self.nested)?;
                self.tree_row(words, nums, texts);
            }
            Value::Text(s) => {
                let c = c_string(s, "a text value")?;
                let text = c.as_ptr(); // the CString's heap buffer does not move when the CString is moved below
                self.owned_text.push(c);
                self.row(sys::MOJOLEARN_VALUE_TEXT, 0.0, 0, text, ptr::null(), ptr::null());
            }
            Value::BigInt(d) => {
                // the header's one form of an integer outside int64: UNTYPED | INT, texts[i] its decimal spelling (the
                // core takes the low word itself; integers[i] is not read)
                let c = c_string(d, "an integer's digits")?;
                let text = c.as_ptr();
                self.owned_text.push(c);
                self.row(sys::MOJOLEARN_VALUE_INT | sys::MOJOLEARN_VALUE_UNTYPED, 0.0, 0, text, ptr::null(), ptr::null());
            }
            Value::Numbers(v) => self.row(sys::MOJOLEARN_VALUE_NUMBERS, 0.0, v.len() as i64, none, v.as_ptr(), ptr::null()),
            Value::Array { data, cols } => {
                let kind = self.lent_kind(sys::MOJOLEARN_VALUE_ARRAY);
                self.row(kind, *cols as f64, data.len() as i64, none, or_null(data), ptr::null())
            }
            Value::Dict(Dict::Text(_) | Dict::Mixed(_)) => {
                // ONE TREE like any nested value (`tree_node`): the core reads it as the dict it is (lane w712, deleted:
                // the keys and texts joined by separators here, the NaN in place of a text, and the refusals of a key
                // or text holding a separator)
                let (mut words, mut nums, mut texts) = (Vec::new(), Vec::new(), Vec::new());
                tree_node(value, &mut words, &mut nums, &mut texts, &mut self.nested)?;
                self.tree_row(words, nums, texts);
            }
            Value::Dict(Dict::Numbers(entries)) => {
                let mut flat: Vec<f64> = entries.iter().map(|(k, _)| *k).collect();
                flat.extend(entries.iter().map(|(_, v)| *v));
                let v = flat.as_ptr();
                self.owned_f64.push(flat);
                self.row(sys::MOJOLEARN_VALUE_DICT, 0.0, entries.len() as i64, none, v, ptr::null());
            }
            Value::Estimator(n) => {
                if let Nested::State(s) = n {
                    self.nested.push(&s.lock);
                }
                self.row(sys::MOJOLEARN_VALUE_ESTIMATOR, 0.0, n.word(), none, ptr::null(), ptr::null());
            }
            Value::EstimatorList { names, items } => {
                for n in items {
                    if let Nested::State(s) = n {
                        self.nested.push(&s.lock);
                    }
                }
                let words: Vec<i64> = items.iter().map(Nested::word).collect();
                let mut kind = sys::MOJOLEARN_VALUE_ESTIMATOR_LIST;
                let mut names_desc = ptr::null::<f64>();
                if let Some(names) = names {
                    // lane w712: tuples[i] the names' descriptor with their byte count (the header's "DESCRIBED TEXTS"),
                    // both kept for the call: a name may hold any character but NUL, which the core refuses (deleted:
                    // the names joined by a separator here, and the refusal of a name holding it)
                    let packed = PackedText::new(names)?;
                    let data = packed.bytes.as_ptr().cast::<c_void>();
                    let mut desc = Box::new(describe(data, sys::MOJOLEARN_DTYPE_TEXT, &[names.len() as i64], None, 1));
                    desc.count = packed.bytes.len() as i64;
                    names_desc = ptr::addr_of!(*desc).cast::<f64>();
                    self.owned_bytes.push(packed.bytes);
                    self.owned_desc.push(desc);
                    kind |= sys::MOJOLEARN_VALUE_STRIDED;
                }
                let h = words.as_ptr();
                self.owned_i64.push(words);
                self.row(kind, 0.0, items.len() as i64, none, names_desc, h);
            }
            Value::Integers { data, cols } => {
                // "tuples[i] points at its int64 elements row-major" (header, MOJOLEARN_VALUE_INTEGERS): the tuple
                // slot is typed `const double *` in the C prototype, so the int64 words travel through it as bytes
                let p = or_null(data).cast::<f64>();
                let kind = self.lent_kind(sys::MOJOLEARN_VALUE_INTEGERS);
                self.row(kind, *cols as f64, data.len() as i64, none, p, ptr::null());
            }
            Value::Bools(items) => {
                // lane wiring-rows (ABI 15): a mask, INTEGERS marked MOJOLEARN_VALUE_BOOLS, described as it is (a Rust
                // bool is one byte 0 or 1; lane w712, deleted: each made an i64 here), alive with `value`
                let n = items.len() as i64;
                let desc = Box::new(describe(items.as_ptr().cast::<c_void>(), sys::MOJOLEARN_DTYPE_BOOL, &[n], None, 0));
                let d = ptr::addr_of!(*desc).cast::<f64>();
                self.owned_desc.push(desc);
                let kind = sys::MOJOLEARN_VALUE_INTEGERS | sys::MOJOLEARN_VALUE_BOOLS | sys::MOJOLEARN_VALUE_STRIDED;
                self.row(kind, 0.0, n, none, d, ptr::null());
            }
            Value::Texts(items) => {
                // ABI 16 (lane w663, task L2): ONE TEXT COLUMN, "texts[i] the bytes, tuples[i] the n + 1 offsets,
                // numbers[i] their width": the items' bytes back to back and their int64 offsets, packed in one pass
                // (two allocations). A NUL inside an item is an ordinary byte (was: such a list sent as a TREE)
                let total: usize = items.iter().map(String::len).sum();
                let mut bytes: Vec<u8> = Vec::with_capacity(total.max(1));
                let mut offsets: Vec<i64> = Vec::with_capacity(items.len() + 1);
                offsets.push(0);
                for s in items {
                    bytes.extend_from_slice(s.as_bytes());
                    offsets.push(bytes.len() as i64);
                }
                if bytes.is_empty() {
                    bytes.push(0); // a real address for a column of empty values (no byte of it is read)
                }
                let p = bytes.as_ptr().cast::<c_char>();
                let o = offsets.as_ptr().cast::<f64>();
                self.owned_bytes.push(bytes);
                self.owned_i64.push(offsets);
                self.row(sys::MOJOLEARN_VALUE_TEXT_COLUMN, 8.0, items.len() as i64, p, o, ptr::null());
            }
            Value::TextColumn { bytes, offsets } => {
                // lane w663a: the column as it is, lent by pointer for the call (`value` outlives the pack): no copy.
                // An empty Vec's pointer is a non-null dangling one, which the core reads no byte of
                let n = offsets.len().saturating_sub(1) as i64;
                let p = bytes.as_ptr().cast::<c_char>();
                let o = offsets.as_ptr().cast::<f64>();
                self.row(sys::MOJOLEARN_VALUE_TEXT_COLUMN, 8.0, n, p, o, ptr::null());
            }
            Value::DateTimes { ns, cols } => {
                // "laid out as INTEGERS (integers[i] its count, numbers[i] its columns, tuples[i] its int64 words)";
                // lent as an INTEGERS value is (header MOJOLEARN_VALUE_LENT: "an ARRAY, INTEGERS or DATETIMES value")
                let p = or_null(ns).cast::<f64>();
                let kind = self.lent_kind(sys::MOJOLEARN_VALUE_DATETIMES);
                self.row(kind, *cols as f64, ns.len() as i64, none, p, ptr::null());
            }
            Value::Tensors(ids) => {
                // ABI 13 (wire-core A3.3): integers[i] the count n, handles[i] the n int64 tensor ids (borrowed)
                self.row(sys::MOJOLEARN_VALUE_TENSORS, 0.0, ids.len() as i64, none, ptr::null(), or_null(ids));
            }
            Value::Bytes(items) => {
                // ABI 13 (wire-core A3.3): integers[i] the item count, texts[i] the items back to back, handles[i]
                // their int64 lengths (one copy of the bytes, as Texts)
                let mut bytes = Vec::new();
                let mut lengths = Vec::with_capacity(items.len());
                for it in items {
                    bytes.extend_from_slice(it);
                    lengths.push(word(it.len(), "a byte string's length")?);
                }
                let (b, l) = (bytes.as_ptr().cast::<c_char>(), lengths.as_ptr());
                self.owned_bytes.push(bytes);
                self.owned_i64.push(lengths);
                self.row(VALUE_BYTES, 0.0, items.len() as i64, b, ptr::null(), l);
            }
            Value::List(_) | Value::Tuple(_) | Value::Map(_) | Value::ByteString(_) | Value::Record(..)
            | Value::Other(_) | Value::Tensor(_) | Value::ArrayItem(_) | Value::Tree(_) => {
                // ABI 14 (lane adapters2; core-params W9): ONE TREE value: integers[i] the node count, handles[i] the
                // node words, tuples[i] the node numbers, texts[i] the node texts back to back
                let (mut words, mut nums, mut texts) = (Vec::new(), Vec::new(), Vec::new());
                tree_node(value, &mut words, &mut nums, &mut texts, &mut self.nested)?;
                self.tree_row(words, nums, texts);
            }
            Value::Float32 { data, cols } => {
                // ABI 15 (lane forms-a): tuples[i] one mojolearn_strided over the shared float32 buffer
                // (ARRAY | STRIDED), LENT in a lending pack (every size; the core decides view or copy): the estimator
                // keeps the value (its params) for the state's life
                let mut kind = sys::MOJOLEARN_VALUE_ARRAY | sys::MOJOLEARN_VALUE_STRIDED;
                if self.lend {
                    kind |= sys::MOJOLEARN_VALUE_LENT;
                }
                let desc = Box::new(f32_descriptor(data, *cols));
                let d = ptr::addr_of!(*desc).cast::<f64>();
                self.owned_desc.push(desc);
                self.row(kind, *cols as f64, data.len() as i64, none, d, ptr::null());
            }
            Value::Shaped { bytes, dtype, shape, ints } => {
                // lane w560-array-params: tuples[i] one mojolearn_strided of the value's shape and element type over
                // its bytes (INTEGERS | STRIDED for an integer type, ARRAY | STRIDED for a float one), both kept for
                // the call; never lent (the core copies it once)
                let base = if *ints { sys::MOJOLEARN_VALUE_INTEGERS } else { sys::MOJOLEARN_VALUE_ARRAY };
                let desc = Box::new(describe(bytes.as_ptr().cast::<c_void>(), *dtype, shape, None, 0));
                let d = ptr::addr_of!(*desc).cast::<f64>();
                self.owned_desc.push(desc);
                let count: i64 = shape.iter().product();
                let cols = if shape.len() >= 2 { shape[shape.len() - 1] as f64 } else { 0.0 };
                self.row(base | sys::MOJOLEARN_VALUE_STRIDED, cols, count, none, d, ptr::null());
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
    // (Deleted, lane behind-c-a E1: `takes_handles`, the scan of the keywords' kinds that sent a fit holding
    // ESTIMATOR / TREE / BYTES values to mojolearn_member_call_named: every fit is that call.)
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
    // no lock: a schema read ("THREADS": ANY TIME, ANY THREAD)
    let rc = {
        // SAFETY: estimator and method are NUL-terminated; name_buf NULL with cap 0 and count NULL (NULL RULES,
        // mojolearn_estimator_method: "name_buf NULL = the name is not written (not a refusal); every out may be
        // NULL"); the seven other out-pointers are fields of the live local `s`.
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
    };
    check("estimator_method", rc)?;
    let (mut dtype, mut rank) = (0i64, 0i64);
    let rc = {
        // SAFETY: as above; output 0 always exists ("A method of one output answers one output named as the method");
        // name_buf and n_outputs NULL (NULL RULES, mojolearn_estimator_method_output: "name_buf and every out may be
        // NULL").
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
    };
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

    /// What the warning is, for a program: the fields a refusal has ([`Error::field`]) as (name, value), `"error"` the
    /// core's stable identifier (`"NOT_CONVERGED"`; empty for a warning about none of their conditions), `"operation"`,
    /// `"argument"`, `"reason"`, `"supported"` and `"see"`. `operation` is what was called (`"Lasso"`), empty to read it from
    /// the words. Worked out when asked.
    pub fn details(&self, operation: &str) -> Result<Vec<(String, String)>> {
        let text = c_string(&self.text, "a warning's text")?;
        let called = c_string(operation, "an operation's name")?;
        let called = if operation.is_empty() { ptr::null() } else { called.as_ptr() };
        let mut handle = 0i64;
        // SAFETY: `text` NUL-ended and alive through the call, `handle` a live local; `called` is shadowed below its owner.
        check("notice_details", unsafe { sys::mojolearn_notice_details(text.as_ptr(), called, &mut handle) })?;
        let result = ResultHandle(handle); // freed when it goes
        let read = ResultRead::new(result.0)?;
        Ok(read
            .public_names()
            .into_iter()
            .map(|name| {
                let value = read.text_word(&name).flatten().unwrap_or_default();
                (name, value)
            })
            .collect())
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
    /// scikit-learn's `DataConversionWarning` (an (n, 1) y raveled for a fit whose y is a vector).
    DataConversion,
    /// `DeprecationWarning` (a loaded file's: a .npy header's invalid escape sequence).
    Deprecation,
    /// numpy's `ComplexWarning`.
    Complex,
    /// Mojolearn's `NumericProfileSpeedWarning` (a numeric profile measured slower than fp32_v1 on this vendor).
    NumericProfileSpeed,
    /// scikit-learn's `FitFailedWarning` (a search or cross-validation kept going past failed fits under a numeric
    /// `error_score`).
    FitFailed,
    /// SciPy's `OptimizeWarning` (`optimize::minimize`'s unknown solver options, an initial guess outside the
    /// bounds).
    Optimize,
    /// SciPy's `ConstantInputWarning` (`stats::pearsonr` of a constant input: the correlation is not defined).
    ConstantInput,
    /// A category word this crate does not name.
    Other(i64),
}

impl WarningCategory {
    pub(crate) fn from_word(word: i64) -> Self {
        match word {
            sys::MOJOLEARN_NOTICE_CATEGORY_USER => WarningCategory::User,
            sys::MOJOLEARN_NOTICE_CATEGORY_RUNTIME => WarningCategory::Runtime,
            sys::MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC => WarningCategory::UndefinedMetric,
            sys::MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION => WarningCategory::DataConversion,
            sys::MOJOLEARN_NOTICE_CATEGORY_DEPRECATION => WarningCategory::Deprecation,
            sys::MOJOLEARN_NOTICE_CATEGORY_COMPLEX => WarningCategory::Complex,
            sys::MOJOLEARN_NOTICE_CATEGORY_NUMERIC_SPEED => WarningCategory::NumericProfileSpeed,
            sys::MOJOLEARN_NOTICE_CATEGORY_FIT_FAILED => WarningCategory::FitFailed,
            sys::MOJOLEARN_NOTICE_CATEGORY_OPTIMIZE => WarningCategory::Optimize,
            sys::MOJOLEARN_NOTICE_CATEGORY_CONSTANT_INPUT => WarningCategory::ConstantInput,
            other => WarningCategory::Other(other),
        }
    }

    /// The header's category word of this class (the inverse of `from_word`).
    fn word(self) -> i64 {
        match self {
            WarningCategory::User => sys::MOJOLEARN_NOTICE_CATEGORY_USER,
            WarningCategory::Runtime => sys::MOJOLEARN_NOTICE_CATEGORY_RUNTIME,
            WarningCategory::UndefinedMetric => sys::MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC,
            WarningCategory::DataConversion => sys::MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION,
            WarningCategory::Deprecation => sys::MOJOLEARN_NOTICE_CATEGORY_DEPRECATION,
            WarningCategory::Complex => sys::MOJOLEARN_NOTICE_CATEGORY_COMPLEX,
            WarningCategory::NumericProfileSpeed => sys::MOJOLEARN_NOTICE_CATEGORY_NUMERIC_SPEED,
            WarningCategory::FitFailed => sys::MOJOLEARN_NOTICE_CATEGORY_FIT_FAILED,
            WarningCategory::Optimize => sys::MOJOLEARN_NOTICE_CATEGORY_OPTIMIZE,
            WarningCategory::ConstantInput => sys::MOJOLEARN_NOTICE_CATEGORY_CONSTANT_INPUT,
            WarningCategory::Other(other) => other,
        }
    }

    /// Python's class name: the manifest's `notice_categories` (generated: crate::estimators::category_word, the
    /// core's own words; was a table of class names here).
    pub fn as_str(self) -> &'static str {
        crate::estimators::category_word(self.word())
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
    /// A tuple or list of numbers.
    Numbers(Vec<f64>),
    /// A float64 array, row-major (`cols` 0: a vector), as [`Value::Array`].
    Array {
        /// The elements, row-major.
        data: Vec<f64>,
        /// Its columns (0: a vector).
        cols: usize,
    },
    /// A dict.
    Dict(Dict),
    /// A list of estimators (named or plain), each as given.
    EstimatorList {
        /// The names (None: a plain list).
        names: Option<Vec<String>>,
        /// The items (a [`Nested::State`] as given, or 'drop' / 'passthrough').
        items: Vec<Nested>,
    },
    /// An exact int64 array (ABI 10, MOJOLEARN_VALUE_INTEGERS), row-major (`cols` 0: a vector).
    Integers {
        /// The elements, row-major.
        data: Vec<i64>,
        /// Its columns (0: a vector).
        cols: usize,
    },
    /// A list of texts (ABI 10, MOJOLEARN_VALUE_TEXTS).
    Texts(Vec<String>),
    /// Datetimes (ABI 11, MOJOLEARN_VALUE_DATETIMES; ProphetForecaster's `changepoints`), their nanoseconds since 1970
    /// as the core converts them (ABI 15, lane forms-a: mojolearn_estimator_get_param_times).
    DateTimes(DateTimes),
    /// A nested value (MOJOLEARN_VALUE_TREE: a param_grid, param groups), as a caller sends one (lane thin8-g1:
    /// mojolearn_estimator_get_param_tree; [`Value::List`], [`Value::Tuple`], [`Value::Map`] and their leaves).
    Tree(Value),
    /// A value of a kind this crate does not name (its `MOJOLEARN_VALUE_*` word and element count).
    Other {
        /// Its `MOJOLEARN_VALUE_*` kind.
        kind: i64,
        /// Its element count.
        count: i64,
    },
}

// ---- the estimator -------------------------------------------------------------------------------------------------

// (ABI 14, lane adapters2; core-labels-out rows 4-7: the label state this runtime kept, the form of a fit's labels and
// the text classes_ read after it, are gone: y goes as given and the core presents every output, the labels
// themselves included: mojolearn_member_output_form)

/// One core state made by name: an estimator of the schema, fitted in place. Dropping it frees the core state;
/// [`Estimator::release`] frees it and reports the status. No `Clone` (a state is one object of the core: make another
/// with the same parameters instead).
///
/// `Send`: capi/mojolearn_core.h "THREADS" says "ONE STATE IS USED FROM ONE THREAD AT A TIME" (any one thread, so it
/// may move), and every call that names the state of a kind without `MOJOLEARN_GIL_FREE` takes its family's lock.
/// Never `Sync` (the `PhantomData<Cell<()>>` field): two threads at once on one state is the caller's to prevent, and
/// Rust's borrow rules prevent it here. The one way the core reads a state from another thread is a [`StateRef`] passed
/// as a value there; that read and this owner's calls exclude each other through the state's use lock ([`StateLock`]).
#[derive(Debug)]
pub struct Estimator {
    name: Key,
    family: i64,
    state: i64,
    mask: i64,
    /// The named values it was made with (and set_params' since): what [`Estimator::to_saved_state`] keeps to make it
    /// again.
    params: Params,
    /// False for a state the core made from data this adapter did not give (a model file, a handle-valued attribute):
    /// its values are the core's, so [`Estimator::to_saved_state`] (which needs them) refuses; [`Estimator::save_bytes`]
    /// serves it.
    params_known: bool,
    /// ABI 11 (decision (q), the LENT rule): values lent to ANOTHER state that this state may read through: the nested
    /// candidates a search was given ([`Estimator::grid`]) and, for a state the core handed out (a handle-valued
    /// attribute's new state), every value its holder was lent (its fitted clones borrow the same buffers). Shared Arcs,
    /// no copy; released when this estimator is dropped, after its state is freed.
    holds: Vec<Arc<Value>>,
    /// Its use lock, made when a [`StateRef`] of it is first handed out ([`StateLock`]); empty until then.
    shared: OnceLock<StateLock>,
    warnings: Vec<Warning>,
    /// The last fit call answered MOJOLEARN_NOTICED (check_noticed; read and cleared by collect_warnings).
    noticed: Cell<bool>,
    /// The methods called by name on this estimator ([`Estimator::method_info`]): the core's words read ONCE per
    /// method name and kept (lane adapters-cost: was a CString and two C lookups by name per call). The estimator is
    /// used from one thread at a time (never Sync), so a RefCell suffices; its class is set before any call.
    methods: RefCell<Vec<(String, MethodInfo)>>,
    /// The presented forms of its plain calls (lane predict-cache: [`Estimator::kept_form`]); one thread at a time, as
    /// `methods`. A new estimator (made, loaded, restored, cloned) starts with none.
    forms: RefCell<KeptForms>,
    /// Audit predict-cache: its own count of calls that may change its state (the first half of its
    /// [`Estimator::form_generation`]); one thread at a time, as `forms`.
    form_own: Cell<u64>,
    /// Audit predict-cache: it holds nested states (made or set with an estimator value, or a call passed one):
    /// [`Estimator::linked`].
    nests: Cell<bool>,
    _one_thread_at_a_time: PhantomData<Cell<()>>,
}

/// y as the core takes it for one call (borrowed from the caller: the adapter makes no copy of y).
struct YArg {
    data: *const c_void,
    rows: i64,
    cols: i64,
    dtype: i64,
    classes: i64,
    /// a dense y of rank 2 (View::matrix)
    matrix: bool,
}

impl YArg {
    fn none() -> Self {
        YArg { data: ptr::null(), rows: 0, cols: 0, dtype: 0, classes: 0, matrix: false }
    }

    fn view(v: View<'_>, classes: i64) -> Self {
        YArg { data: v.data, rows: v.rows, cols: v.cols, dtype: v.dtype, classes, matrix: v.matrix }
    }

    /// y's dtype word for a FIT (ABI 15): MOJOLEARN_LAYOUT_Y_MATRIX or-ed in exactly when y is a dense matrix (rank 2,
    /// one column included: MatrixView::new), never for a vector (a slice, a `&Vec`, MatrixView::vector, text, codes),
    /// so a fit whose y is a vector raises scikit-learn's DataConversionWarning for an (n, 1) y as Python does
    /// (MOJOLEARN_INPUT_Y_VECTOR). A lookup.
    fn fit_dtype(&self) -> i64 {
        if self.matrix && !self.data.is_null() {
            self.dtype | sys::MOJOLEARN_LAYOUT_Y_MATRIX
        } else {
            self.dtype
        }
    }

    /// A TEXT y (header "THE LABELS RULE": y_dtype MOJOLEARN_DTYPE_TEXT, y_rows x y_cols its outputs, the packed
    /// buffer borrowed as it is).
    fn text(t: &PackedText, classes: i64) -> Result<Self> {
        let (_, rows, cols) = t.extents();
        Ok(YArg {
            data: t.described(),
            rows,
            cols,
            dtype: TEXT_DESCRIBED,
            classes,
            matrix: false,
        })
    }

    fn codes(codes: &[i32], classes: usize, outputs: usize) -> Result<Self> {
        // several outputs (Target::codes_outputs): rows x outputs, rank 2 (was always one column of codes.len() rows:
        // a 6 x 2 codes y reached the core as 12 rows, "y has 12 rows, X has 6")
        let outputs = outputs.max(1);
        Ok(YArg {
            data: codes.as_ptr().cast::<c_void>(),
            rows: word(codes.len() / outputs, "y's rows")?,
            cols: word(outputs, "y's outputs")?,
            dtype: sys::MOJOLEARN_DTYPE_I32,
            classes: word(classes, "the class count")?,
            matrix: outputs > 1,
        })
    }
}

/// A RESULT handle, freed when dropped (after the call's error text was read: it is made after `check`'s read or
/// dropped after it).
struct ResultHandle(i64);

impl Drop for ResultHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            let id = self.0;
            // SAFETY: a result handle the core minted for this call and nothing else frees; the header,
            // mojolearn_result_free: "0 and a result already freed are nothing to free".
            let _ = unsafe { sys::mojolearn_result_free(id) };
        }
    }
}

/// An output's presented form (mojolearn_member_call_form, lane behind-c-a E2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutForm {
    check: i64,
    rows: usize,
    cols: usize,
    dtype: i64,
    #[allow(dead_code)] // the rank the core presents (a matrix and a vector are both rows x cols here)
    rank: i64,
    /// MOJOLEARN_CALL_FORM_RESULT (a keyword-sized answer asked with keywords included: the core forms it so; deleted,
    /// lane behind-c-a E2: `keyword_sized`, this runtime's own test of MOJOLEARN_CALL_FORM_KEYWORDS)
    via_result: bool,
}

/// THE KEPT FORMS (lane predict-cache, Andrew 2026-12-11; the model is Go's `presentedForm`, audit adopt-go-cpp). THE
/// RULE (audit predict-cache): a plain call's presented form is kept on its estimator ([`KeptForms`]) with the
/// generation it was asked at ([`Estimator::form_generation`]) and used only while that is unchanged. The generation
/// is the estimator's OWN count of its calls that may change its state (a fit, a partial step, any call with a query
/// word, set_params, set_attribute: [`Estimator::state_changed`]) and, for a LINKED estimator only
/// ([`Estimator::linked`]: it holds nested states, a [`StateRef`] of it was handed out, or the core made it from
/// another state's data), this PROCESS-WIDE count: what crosses estimators, bumped by a linked estimator's change and
/// by every function call (which may fit the estimators it is given). So a serving loop predicting on one estimator
/// keeps its forms while another, unlinked estimator fits on another thread. (A meta-estimator CLONES the nested
/// estimators it is given when it is made, capi/mojolearn_core.h MOJOLEARN_VALUE_ESTIMATOR, and the states an
/// attribute hands back are new states: so only a function call reaches a state through another handle. A linked
/// estimator's own change bumps the process-wide count too: conservative, and only linked estimators read it.)
static FORM_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Marks every LINKED estimator's kept presented forms stale ([`FORM_GENERATION`]). One atomic add, once per such call.
fn state_may_change() {
    FORM_GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// True when `v` passes a nested estimator (a value of an estimator that holds other states: a meta-estimator). A scan
/// of the construction's or set_params' handful of values, once per such call (never per predict).
fn has_estimator(v: &Value) -> bool {
    match v {
        Value::Estimator(Nested::State(_)) => true,
        Value::EstimatorList { items, .. } => items.iter().any(|n| matches!(n, Nested::State(_))),
        Value::List(items) | Value::Tuple(items) => items.iter().any(has_estimator),
        Value::Map(entries) | Value::Record(_, entries) => entries.iter().any(|(_, v)| has_estimator(v)),
        Value::Tree(inner) => has_estimator(inner),
        _ => false,
    }
}

/// A PLAIN call (lane predict-cache): an op that changes no state (predict, predict_proba, decision, score, transform,
/// inverse_transform, predict_std, score_samples, names) with no query word. Every method that changes its state
/// outside a fit carries a query word (a decode session's step / decode / forward / sync_state / load_state / close, a
/// layer verb, add_seasonality: core/schema/*.json), so a plain call never changes its own presented form. Two compares.
fn plain_call(op: i64, flags: i64) -> bool {
    // (the ops are the manifest's ops_keep_state, generated: crate::estimators::op_keeps_state; was a list here)
    flags & sys::MOJOLEARN_QUERY_MASK == 0 && crate::estimators::op_keeps_state(op)
}

/// The presented forms an estimator keeps (its few plain methods at their few X shapes).
const FORM_SLOTS: usize = 8;

/// What a plain call's presented form depends on besides the state: its op and flags (the query field: 0 for a
/// kept form), X's rows, columns, dtype word and a sequence batch's steps, and the keyword count (the core's ask sees
/// no keyword value: mojolearn_member_call_form takes the count only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FormKey {
    op: i64,
    flags: i64,
    rows: i64,
    cols: i64,
    dtype: i64,
    steps: i64,
}

/// An estimator's form generation ([`Estimator::form_generation`]): its own count, and the process-wide one for a
/// linked estimator (u64::MAX for an unlinked one: never a count, so a form kept while unlinked is asked again once the
/// estimator is linked).
type FormGen = (u64, u64);

/// The kept presented forms of one estimator: (key, the [`FormGen`] it was asked at, the core's answer); at most
/// [`FORM_SLOTS`], the oldest replaced first. Allocated by the first kept form only.
#[derive(Debug, Default)]
struct KeptForms {
    entries: Vec<(FormKey, FormGen, OutForm)>,
    next: usize,
}

impl KeptForms {
    fn find(&self, key: &FormKey, generation: FormGen) -> Option<OutForm> {
        // small-loop(the estimator's few kept forms)
        self.entries.iter().find(|(k, g, _)| k == key && *g == generation).map(|(_, _, f)| *f)
    }

    fn keep(&mut self, key: FormKey, generation: FormGen, form: OutForm) {
        if let Some(e) = self.entries.iter_mut().find(|(k, _, _)| *k == key) {
            *e = (key, generation, form); // (a stale entry of the same key: replaced in place)
        } else if self.entries.len() < FORM_SLOTS {
            self.entries.push((key, generation, form));
        } else {
            self.entries[self.next] = (key, generation, form);
            self.next = (self.next + 1) % FORM_SLOTS;
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.next = 0;
    }
}

/// The labels a RESULT answers (ABI 14: TEXT labels the core wrote as the labels themselves, or numbers): its first
/// output field. Layout only.
fn labels_of(result: i64) -> Result<Labels> {
    // (lane adopt-rust-mojo R9: the RESULT's first output field read ONCE in the labels' form: TEXT as its texts,
    // int64 / int32 as stored, any real dtype ASKED IN FLOAT64 of the core (mojolearn_result_get's dst dtype: one
    // converted copy, field_as). Deleted: the float32 -> float64 widening loop here, and the read of every field of
    // the RESULT (read_fields) only to take its first.)
    if result == 0 {
        return Err(Error::adapter("RuntimeError", "mojolearn core answered no RESULT for the labels"));
    }
    // (lane fields-form: the RESULT's one read names the field and lists its dtype and bytes; a labels field stored as
    // read is copied from it, a float32 one asked in float64 of the core by name: one call. Was two name calls, a
    // sizing call and the read)
    let read = ResultRead::new(result)?;
    if read.public_count() == 0 {
        return Err(Error::adapter("RuntimeError", "mojolearn core answered no labels field"));
    }
    let name = read.name_at(0);
    let none = || Error::adapter("RuntimeError", "mojolearn core answered a None labels field");
    let entry = read.entry_at(0);
    Ok(match entry.dtype {
        sys::MOJOLEARN_DTYPE_TEXT => match read.field_at(0)? {
            Some(FunctionOutput::Texts(t)) => Labels::Text(TextLabels { labels: t, outputs: entry.outputs()? }),
            Some(FunctionOutput::Text(t)) => Labels::Text(TextLabels { labels: vec![t], outputs: 1 }),
            _ => return Err(none()),
        },
        sys::MOJOLEARN_DTYPE_I64 => Labels::I64(read.field_as::<i64>(name)?.ok_or_else(none)?),
        sys::MOJOLEARN_DTYPE_I32 => Labels::Codes(read.field_as::<i32>(name)?.ok_or_else(none)?),
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_F64 => Labels::F64(read.field_as::<f64>(name)?.ok_or_else(none)?),
        _ => return Err(Error::adapter("RuntimeError", format!("mojolearn core answered labels {name} of another dtype"))),
    })
}

/// The array a RESULT answers for a rows output the core sizes by the call's keywords (lane fix-round2b: a field-form
/// method): its first output field, in the dtype and shape the core gave it, MOVED out of the call's outputs (audit of
/// lane fix-round2b: the lane cloned it, a second copy of the whole output per call). Layout only.
fn array_of(outputs: Outputs) -> Result<NdArray> {
    for (name, out) in outputs.items.into_iter() {
        if name.starts_with('@') {
            continue;
        }
        return match out {
            FunctionOutput::Array(a) => Ok(a),
            _ => Err(Error::adapter("RuntimeError", format!("mojolearn core answered {name} of another form"))),
        };
    }
    Err(Error::adapter("RuntimeError", "mojolearn core answered no output field"))
}

/// The first output field of a RESULT as a Matrix of T (audit of lane rust-offered: a fit output asked with an array
/// block, [`Estimator::fit_rows`]): its rows and columns asked once (a vector: rows x 1), then ONE
/// mojolearn_result_get that converts to T in the core (as [`Estimator::fit_rows`]' dst call does). Layout only.
fn result_matrix<T: Element>(result: i64) -> Result<Matrix<T>> {
    if result == 0 {
        return Err(Error::adapter("RuntimeError", "mojolearn core answered no RESULT for a fit output"));
    }
    // (lane fields-form: the RESULT's one read, its first field copied from it when stored as T, else converted by the
    // core by name; was two name calls, a sizing call and the copy)
    let read = ResultRead::new(result)?;
    if read.public_count() == 0 {
        return Err(Error::adapter("RuntimeError", "mojolearn core answered no output field"));
    }
    if read.form[0] == sys::MOJOLEARN_RESULT_FORM_CSR {
        // (a CSR answer's first field is its stored values, never a Matrix)
        return Err(Error::adapter(
            "TypeError",
            "mojolearn: this estimator answers a sparse matrix here: call the method's _csr form (transform_csr, fit_transform_csr)",
        ));
    }
    read.matrix_at::<T>(0)?.ok_or_else(|| Error::adapter("RuntimeError", "mojolearn core answered a None output field"))
}

/// THE DST BLOCK of one call ([`Estimator::invoke`]): n output buffers, each with its rank, shape pointer and dtype,
/// all borrowed from the caller (its stack or its parts); none: four empty slices, NULL to the core.
#[derive(Clone, Copy)]
struct DstBlock<'d> {
    data: &'d [*mut c_void],
    ranks: &'d [i64],
    shapes: &'d [*const i64],
    dtypes: &'d [i64],
}

impl<'d> DstBlock<'d> {
    fn none() -> Self {
        DstBlock { data: &[], ranks: &[], shapes: &[], dtypes: &[] }
    }

    fn of(data: &'d [*mut c_void], ranks: &'d [i64], shapes: &'d [*const i64], dtypes: &'d [i64]) -> Self {
        DstBlock { data, ranks, shapes, dtypes }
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

    /// `rows` and `cols` come from a view (shape_check) or from the core's int64 words, so `as i64` is exact.
    fn of<T: Element>(data: &mut [T], rows: usize, cols: usize, dtype: i64) -> Self {
        OutBuf { data: data.as_mut_ptr().cast::<c_void>(), rows: rows as i64, cols: cols as i64, dtype }
    }
}

impl Estimator {
    /// An estimator of the schema by its Python class name, from named values (the core's constructor checks run now
    /// and refuse in Python's words; every other check runs at fit, as in Python).
    pub fn new(name: &str, params: &Params) -> Result<Estimator> {
        Estimator::make(Cow::Owned(c_string(name, "an estimator name")?), params.clone())
    }

    /// A generated builder's construction: its values are moved in (kept for [`Estimator::to_saved_state`]; no copy).
    pub(crate) fn make_static(name: &'static CStr, params: Params) -> Result<Estimator> {
        Estimator::make(Cow::Borrowed(name), params)
    }

    fn make(name: Key, params: Params) -> Result<Estimator> {
        // lane del-g1 (core12): the state is of the class the core answers for it (mojolearn_estimator_class, one read
        // per construction, off every loop), a class name and a named constructor's entry ("SCVI.load") alike: no
        // test of the name's form here
        let entry = name.as_ptr();
        let made = Estimator::made(params, |p, family, state| {
            // SAFETY: entry is NUL-terminated and alive (`name` is held to the end of this function); p holds n keys,
            // kinds, numbers, integers, texts, tuples and handles, each array n long (NULL only when n is 0), every
            // pointer into storage `p` or `params` owns, alive for the call; "every array is borrowed for the call";
            // family and state are live locals.
            unsafe {
                sys::mojolearn_estimator_new_with_handles(
                    entry, p.n(), p.keys(), p.kinds(), p.numbers(), p.integers(), p.texts(), p.tuples(), p.handles(),
                    family, state,
                )
            }
        });
        drop(name);
        made
    }

    /// A model made from ANOTHER FRAMEWORK's model description (mojolearn_estimator_new_framework, ABI 14): framework
    /// "parsnip" (tidymodels: model "logistic_reg", mode "classification"; parsnip's main arguments by parsnip's names
    /// and set_engine()'s by the estimator's, in `params`). The core chooses the estimator and converts the arguments;
    /// the model is of the class the core answers.
    pub fn from_framework(framework: &str, model: &str, mode: &str, params: &Params) -> Result<Estimator> {
        let f = c_string(framework, "a framework name")?;
        let m = c_string(model, "a model name")?;
        let d = c_string(mode, "a mode")?;
        Estimator::made(params.clone(), |p, family, state| {
            // SAFETY: as `make`; framework, model and mode NUL-terminated.
            unsafe {
                sys::mojolearn_estimator_new_framework(
                    f.as_ptr(), m.as_ptr(), d.as_ptr(), p.n(), p.keys(), p.kinds(), p.numbers(), p.integers(),
                    p.texts(), p.tuples(), p.handles(), family, state,
                )
            }
        })
    }

    /// THE ONE CONSTRUCTION from values (lane thin9-g1: by name, by a named constructor, by a framework's description):
    /// `call` makes the state from the packed values, under the nested states' use locks ("A nested handle given to a
    /// construction is read ... during the call"; no family lock: "CONSTRUCTION and FREE ... may run on any thread at
    /// once"). ABI 11: ARRAY / INTEGERS values LENT (no copy): `params` moves into the estimator and keeps them until the
    /// state is freed. The class is the one the core answers for the state (mojolearn_estimator_class).
    fn made(params: Params, call: impl FnOnce(&Packed<'_>, &mut i64, &mut i64) -> i64) -> Result<Estimator> {
        ensure_loaded()?;
        let packed = Packed::lent_params(&params)?;
        let (mut family, mut state) = (0i64, 0i64);
        let nested = lock_states(None, &packed.nested);
        let rc = call(&packed, &mut family, &mut state);
        drop(nested);
        check("estimator_new", rc)?;
        drop(packed); // its pointers into `params` end here; the values move into the estimator
        Estimator::adopt_minted(family, state, params, true)
    }

    /// A state the core minted for this caller, owned now (Drop frees it, also when the class read refuses), of the
    /// class the core answers for it (mojolearn_estimator_class).
    fn adopt_minted(family: i64, state: i64, params: Params, params_known: bool) -> Result<Estimator> {
        let mut est = Estimator::adopt(Cow::Borrowed(c""), family, state, params, params_known)?;
        est.name = Cow::Owned(est.state_class()?);
        Ok(est)
    }

    /// ADOPTS A RAW STATE (the C form of a state answered as (family, handle) words: a RESULT's int64 pairs, a handle a
    /// C caller hands over): owned from here on, freed once by Drop, of the class the core answers for it.
    ///
    /// # Safety
    /// `state` is a live handle of `family` that the core minted for this caller and that nothing else owns (no other
    /// [`Estimator`], no RESULT that frees it): two owners would free it twice.
    pub unsafe fn from_raw(family: i64, state: i64) -> Result<Estimator> {
        ensure_loaded()?;
        Estimator::adopt_minted(family, state, Params::new(), false)
    }

    /// THE ONE-CALL CONSTRUCTION (ABI 14, lane adapters2; core-state row 28: mojolearn_estimator_new_with_block): the
    /// values, the construction's array block (`block`: each array with its name, "" for the declared order: an
    /// optimizer's kept params) handed by the core to the methods the schema delivers it to (a block's named weights,
    /// the arrays a constructing fit reads), and `x`, the data a class fits on at construction (WaveletPacket(data)),
    /// fitted in the same call. Any refusal frees the state (the core's). (Deleted: the second and third calls of the
    /// generated builders: the bind call, construct_with's array call, the constructing fit.)
    #[allow(dead_code)] // a target of the GENERATED builders
    pub(crate) fn make_block_static(name: &'static CStr, params: Params, block: &[(&str, ArrayRef<'_>)], x: Option<View<'_>>) -> Result<Estimator> {
        ensure_loaded()?;
        let packed = Packed::lent_params(&params)?;
        let n = block.len();
        let ckeys: Vec<CString> = block.iter().map(|(k, _)| c_string(k, "an array name")).collect::<Result<_>>()?;
        let named = block.iter().any(|(k, _)| !k.is_empty());
        let key_ptrs: Vec<*const c_char> = ckeys.iter().map(|c| c.as_ptr()).collect();
        let mut words = ArrayBlock::with_refs(n); // (the one builder: ArrayBlock::push_ref)
        for (_, a) in block {
            // driver-loop: over the construction's arrays (once)
            words.push_ref(Some(a));
        }
        let x = x.unwrap_or_else(View::none);
        let (mut family, mut state) = (0i64, 0i64);
        let nested = lock_states(None, &packed.nested);
        let rc = {
            // SAFETY: as `make`; the array block's five arrays hold n entries each (NULL when n is 0), pointing at the
            // caller's borrowed arrays, `ckeys` and `words`' descriptors, all alive past the call; x a borrowed view or NULL.
            unsafe {
                sys::mojolearn_estimator_new_with_block(
                    name.as_ptr(),
                    packed.n(),
                    packed.keys(),
                    packed.kinds(),
                    packed.numbers(),
                    packed.integers(),
                    packed.texts(),
                    packed.tuples(),
                    packed.handles(),
                    word(n, "the array count").unwrap_or(0),
                    if named { or_null(&key_ptrs) } else { ptr::null() },
                    or_null(&words.ptrs),
                    or_null(&words.ranks),
                    or_null(&words.shapes),
                    or_null(&words.dtypes),
                    x.data,
                    x.rows,
                    x.cols,
                    x.dtype,
                    &mut family,
                    &mut state,
                )
            }
        };
        drop(nested);
        check("estimator_new", rc)?;
        drop((packed, words, ckeys, key_ptrs));
        Estimator::adopt(Cow::Borrowed(name), family, state, params, true)
    }

    /// Takes ownership of a state the core minted (by name, by a model load, by a clone, or a handle-valued
    /// attribute's new state): from here on Drop frees it exactly once, also when the capability read below refuses.
    /// One capability read (the core takes the process-wide lock itself, core/process_lock.mojo: nothing decided here).
    fn adopt(name: Key, family: i64, state: i64, params: Params, params_known: bool) -> Result<Estimator> {
        let nests = params.entries.iter().any(|(_, v)| has_estimator(v)); // (audit predict-cache: Estimator::linked)
        let mut est = Estimator {
            name,
            family,
            state,
            mask: 0,
            params,
            params_known,
            holds: Vec::new(),
            shared: OnceLock::new(),
            warnings: Vec::new(),
            noticed: Cell::new(false),
            methods: RefCell::new(Vec::new()),
            forms: RefCell::new(KeptForms::default()),
            form_own: Cell::new(0),
            nests: Cell::new(nests),
            _one_thread_at_a_time: PhantomData,
        };
        let mut mask = 0i64;
        // SAFETY: a live handle of `family` this call minted; mask a live local; devices and modes NULL (the header's
        // NULL RULES: "mask, devices, modes: each may be NULL, not all three").
        let rc = unsafe { sys::mojolearn_member_capabilities(family, state, &mut mask, ptr::null_mut(), ptr::null_mut()) };
        check("member_capabilities", rc)?; // on a refusal `est` is dropped here and its state freed
        // ABI 15: the mask carries MOJOLEARN_CALL_NOTICES (never a capability) while the new state holds a
        // construction's warnings (a CausalLM's NumericProfileSpeedWarning): read once, now; the mask keeps the kind's
        // capabilities only
        est.mask = mask & !sys::MOJOLEARN_CALL_NOTICES;
        if mask & sys::MOJOLEARN_CALL_NOTICES != 0 {
            est.read_notices()?;
        }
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

    /// Its handle as a parameter value of another estimator (a nested estimator). From now on this state's calls hold
    /// its use lock ([`StateLock`]), as does every call that passes the [`StateRef`].
    pub fn state_ref(&self) -> StateRef {
        StateRef {
            handle: self.state,
            lock: Arc::clone(self.use_lock()),
            keep: self.lent_values(),
        }
    }

    /// Every value whose buffer this state (or a state it holds) may have been lent (ABI 11, decision (q)): its own
    /// construction and set_params values and what it holds for others ([`Estimator::holds`]), as shared Arcs (no copy).
    fn lent_values(&self) -> Vec<Arc<Value>> {
        self.params.entries.iter().map(|(_, v)| Arc::clone(v)).chain(self.holds.iter().cloned()).collect()
    }

    fn use_lock(&self) -> &StateLock {
        self.shared.get_or_init(StateLock::default)
    }

    /// Runs one C call that names this state: its use lock if it was ever handed out, and the use locks of the nested
    /// states `nested` the call passes (one order). The process-wide lock is the core's (core/process_lock.mojo: it
    /// takes it for a kind without MOJOLEARN_GIL_FREE; lane g1-size2 deleted this adapter's PROCESS_LOCK).
    #[inline]
    fn locked<R>(&self, nested: &[&StateLock], call: impl FnOnce() -> R) -> R {
        let _states = lock_states(self.shared.get(), nested);
        call()
    }

    /// True when its family may run on several threads at once (`MOJOLEARN_GIL_FREE`): the core takes no process lock
    /// for its calls.
    pub fn gil_free(&self) -> bool {
        self.mask & sys::MOJOLEARN_GIL_FREE != 0
    }

    /// Frees the core state now and reports the status (dropping it frees it too, without a status). (Lane rust-offered:
    /// was `close`; the generated types' helper is `release`, and a core method may be named `close`: one name.)
    pub fn release(mut self) -> Result<()> {
        let (family, state) = (self.family, self.state);
        self.state = 0;
        if state == 0 {
            return Ok(());
        }
        // SAFETY: a live handle of `family` owned by this value alone; it is cleared above, so Drop frees nothing. No
        // process lock: "CONSTRUCTION and FREE (... mojolearn_member_free) may run on any thread at once"; its use lock,
        // so a call passing a StateRef of it ("do not free ... that nested state on another thread during it") ends
        // first (a later one is refused by the state table's generation check, in words).
        let rc = {
            let _states = lock_states(self.shared.get(), &[]);
            unsafe { sys::mojolearn_member_free(family, state) }
        };
        check("member_free", rc)
    }

    /// The warnings the last fit left (before the first fit: the construction's or the load's), in Python's order and
    /// words.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// What the core says of method `method`: one lookup per method name, then kept (the generated methods keep
    /// theirs). A refusal is not kept: the next call asks again and is refused again in the core's words.
    pub fn method_info(&self, method: &str) -> Result<MethodInfo> {
        if let Some((_, info)) = self.methods.borrow().iter().find(|(name, _)| name == method) {
            return Ok(*info);
        }
        let info = lookup_method(&self.name, &c_string(method, "a method name")?)?;
        self.methods.borrow_mut().push((method.to_owned(), info));
        Ok(info)
    }

    /// True when the estimator has method `method`.
    pub fn has_method(&self, method: &str) -> bool {
        self.method_info(method).is_ok()
    }

    /// True when the estimator has fitted attribute `attribute`.
    pub fn has_attribute(&self, attribute: &str) -> bool {
        self.attribute_kind(attribute).is_ok()
    }

    /// The fitted digest: 64 lowercase hex digits over the fitted attributes that decide the answers and the settings
    /// (the core's rule, core/member_digest.mojo). In `identical` mode, Mojolearn returns the same bits on Apple,
    /// NVIDIA and AMD GPUs, so the same fit gives the same digest on every column. Refused in words in `fast` mode and
    /// for an unfitted state.
    pub fn digest(&self) -> Result<String> {
        self.digest_of(false)
    }

    /// The training digest (ABI 10): 64 lowercase hex digits over the fit's training records (iteration counts,
    /// losses, convergence), the core's rule. Refused as [`Estimator::digest`] is.
    pub fn training_digest(&self) -> Result<String> {
        self.digest_of(true)
    }

    fn digest_of(&self, training: bool) -> Result<String> {
        let mut buf = [0u8; 65];
        let mut len = 0i64;
        let (family, state) = (self.family, self.state);
        let rc = self.locked(&[], || {
            // SAFETY: buf is 65 writable bytes and cap says so (the header asks cap >= 65); len a live local.
            unsafe {
                if training {
                    sys::mojolearn_member_training_digest(family, state, buf.as_mut_ptr().cast::<c_char>(), 65, &mut len)
                } else {
                    sys::mojolearn_member_digest(family, state, buf.as_mut_ptr().cast::<c_char>(), 65, &mut len)
                }
            }
        });
        check(if training { "member_training_digest" } else { "member_digest" }, rc)?;
        let n = usize::try_from(len).unwrap_or(0).min(64);
        Ok(String::from_utf8_lossy(buf.get(..n).unwrap_or_default()).into_owned())
    }

    /// The column this state runs on (mojolearn_member_used, ABI 10): its device, vendor and numeric mode, from its
    /// route record. Needs no fit.
    pub fn used(&self) -> Result<Column> {
        let (family, state) = (self.family, self.state);
        let (mut device, mut vendor, mut mode) = (0i64, 0i64, 0i64);
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; three live out-pointers (NULL RULES: "each may be NULL, not all three").
            unsafe { sys::mojolearn_member_used(family, state, &mut device, &mut vendor, &mut mode) }
        });
        check("member_used", rc)?;
        column_of(device, vendor, mode)
    }

    /// Python's `numeric_mode_used()`: the numeric mode this state runs in.
    pub fn runtime_numeric_mode(&self) -> Result<Mode> {
        self.used().map(|c| c.mode)
    }

    /// Python's `vendor_used()`: the vendor of the column this state runs on.
    pub fn runtime_vendor(&self) -> Result<Vendor> {
        self.used().map(|c| c.vendor)
    }

    // ---- model files, clone (ABI 10) -------------------------------------------------------------------------------

    /// The MODEL FILE of the fitted state (mojolearn_model_save): the bytes the Python package's `save` writes, so a
    /// file saved here loads in Python and one saved in Python loads here ([`Estimator::load_bytes`]). The core's refusals
    /// in Python's words (an unfitted state; an estimator with no model format). The sizing call and the copy call are
    /// one operation of the state (header "THREADS": the built file is kept on the state between them), made here under
    /// one hold of its locks.
    pub fn save_bytes(&self) -> Result<Vec<u8>> {
        let (family, state) = (self.family, self.state);
        let _states = lock_states(self.shared.get(), &[]);
        // SAFETY: buf NULL asks the length and keeps the built file for the copy call, then buf is cap writable bytes
        // (answer_bytes; "call again with a buffer of that length, which takes the kept bytes"); len a live local.
        let bytes = answer_bytes(
            "model_save",
            |buf, cap, len| unsafe { sys::mojolearn_model_save(family, state, buf.cast::<c_void>(), cap, len) },
            || false,
        )?;
        Ok(bytes.unwrap_or_default())
    }

    /// [`Estimator::save_bytes`] written to `path` (the file is this language's; its content is the core's).
    pub fn save_to(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let bytes = self.save_bytes()?;
        let path = path.as_ref();
        std::fs::write(path, bytes)
            .map_err(|e| Error::adapter("OSError", format!("cannot write the model file {}: {e}", path.display())))
    }

    /// A FITTED estimator of class `name` from a model file's bytes (mojolearn_model_load; any format this library
    /// serves, a file the Python package saved included), on `device` (None: the library's column). ABI 11: the
    /// file's class is read from the core (mojolearn_estimator_class) and a file of another class than `name` is
    /// refused in words ([`Estimator::load_any`] takes the file's own class). The reader's refusals are the core's.
    pub fn load_bytes(name: &str, bytes: &[u8], device: Option<Device>) -> Result<Estimator> {
        Estimator::load_named(Cow::Owned(c_string(name, "an estimator name")?), bytes, device)
    }

    /// [`Estimator::load_bytes`] from a file.
    pub fn load_from(name: &str, path: impl AsRef<std::path::Path>, device: Option<Device>) -> Result<Estimator> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::adapter("OSError", format!("cannot read the model file {}: {e}", path.display())))?;
        Estimator::load_bytes(name, &bytes, device)
    }

    /// A generated struct's typed load: its own class name.
    pub(crate) fn load_static(name: &'static CStr, bytes: &[u8], device: Option<Device>) -> Result<Estimator> {
        Estimator::load_named(Cow::Borrowed(name), bytes, device)
    }

    /// A generated struct's typed load from a file.
    pub(crate) fn load_from_static(name: &'static CStr, path: &std::path::Path, device: Option<Device>) -> Result<Estimator> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::adapter("OSError", format!("cannot read the model file {}: {e}", path.display())))?;
        Estimator::load_named(Cow::Borrowed(name), &bytes, device)
    }

    fn load_named(name: Key, bytes: &[u8], device: Option<Device>) -> Result<Estimator> {
        ensure_loaded()?;
        let device = device_word(device)?;
        let length = word(bytes.len(), "a model file's length")?;
        let (mut family, mut state) = (0i64, 0i64);
        // (the core takes the process-wide lock for a load: core/process_lock.mojo)
        // SAFETY: `length` readable bytes, borrowed for the call ("bytes NULL only with length 0": a slice's pointer
        // is never NULL); the expected class a NUL-terminated name; family and state live locals. ABI 14 (core-state
        // row 21): the core refuses a file of another class in its words.
        let rc = unsafe {
            sys::mojolearn_model_load_as(bytes.as_ptr().cast::<c_void>(), length, device, name.as_ptr(), &mut family, &mut state)
        };
        check("model_load", rc)?;
        // owns the state from here; a loaded classifier's labels are the core's (it presents every output, ABI 14)
        let mut est = Estimator::adopt(name, family, state, Params::new(), false)?;
        est.load_warnings()?;
        Ok(est)
    }

    /// ABI 15: a load's warnings (a .npy header's DeprecationWarning), read once after the load (one call when there
    /// are none) into `warnings`; `adopt` read them already when the mask said so.
    fn load_warnings(&mut self) -> Result<()> {
        if self.warnings.is_empty() {
            self.read_notices()?;
        }
        Ok(())
    }

    /// A FITTED estimator of the class a model file holds (ABI 11: the class the core answers for the loaded state,
    /// mojolearn_estimator_class; nothing named by the caller), on `device` (None: the library's column).
    pub fn load_any(bytes: &[u8], device: Option<Device>) -> Result<Estimator> {
        ensure_loaded()?;
        let device = device_word(device)?;
        let length = word(bytes.len(), "a model file's length")?;
        let (mut family, mut state) = (0i64, 0i64);
        // SAFETY: as Estimator::load_named (the core takes the process-wide lock for a load).
        let rc = unsafe { sys::mojolearn_model_load(bytes.as_ptr().cast::<c_void>(), length, device, &mut family, &mut state) };
        check("model_load", rc)?;
        let mut est = Estimator::adopt_minted(family, state, Params::new(), false)?;
        est.load_warnings()?;
        Ok(est)
    }

    /// The format tag of a model file's bytes (mojolearn_model_format: `"mojolearn-kmeans-1"`, ...), without loading
    /// it.
    pub fn model_format(bytes: &[u8]) -> Result<String> {
        ensure_loaded()?;
        let length = word(bytes.len(), "a model file's length")?;
        let src = bytes.as_ptr().cast::<c_void>();
        // SAFETY: `length` readable bytes; buf NULL asks the length, else cap writable bytes (answer_bytes); "it reads
        // the caller's bytes only": no lock.
        answer_text("model_format", |buf, cap, len| unsafe { sys::mojolearn_model_format(src, length, buf, cap, len) })
    }

    /// scikit-learn's `clone` (mojolearn_estimator_clone, ABI 10): a NEW UNFITTED estimator with this one's parameters
    /// (nested estimators as the core cloned them at construction), made by the core.
    pub fn clone_unfitted(&self) -> Result<Estimator> {
        let state = self.state;
        let (mut family, mut clone) = (0i64, 0i64);
        // names this state: its use lock (the core takes the process-wide lock for a kind without MOJOLEARN_GIL_FREE)
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; family and clone live locals (NULL RULES: "family, clone may NOT be NULL").
            unsafe { sys::mojolearn_estimator_clone(state, &mut family, &mut clone) }
        });
        check("estimator_clone", rc)?;
        // the clone keeps this one's values SHARED (Arc clones, no copy): its state may keep the pointers this state
        // was lent (ABI 11); its class is the one the core answers for it (mojolearn_estimator_class)
        let mut est = Estimator::adopt(self.name.clone(), family, clone, self.params.clone(), self.params_known)?;
        est.holds = self.holds.clone();
        est.name = Cow::Owned(est.state_class()?);
        Ok(est)
    }

    // ---- fit -----------------------------------------------------------------------------------------------------

    fn y_arg(y: Option<Target<'_>>) -> Result<YArg> {
        let Some(y) = y else { return Ok(YArg::none()) };
        // (Deleted, lane thin8-g1 after capi-root2 J1 / core9: the test of the method's inputs that dropped a y the
        // estimator takes none of; the core ignores such a y itself, scikit-learn's convention, so it is sent as given)
        // ABI 14 (lane adapters2; core-labels-out row 4): y AS THE CALLER HOLDS IT, classes MOJOLEARN_CLASSES_GIVEN: the
        // core routes it by the method's schema (labels encoded, targets cast, a y taken as given kept) and refuses in
        // its words; class codes with their count are the header's own form. (Deleted: the routing by the method's
        // inputs and the label form kept from it.)
        match y {
            Target::Numeric(v) => Ok(YArg::view(v, sys::MOJOLEARN_CLASSES_GIVEN)),
            Target::Text(t) => YArg::text(t, sys::MOJOLEARN_CLASSES_GIVEN),
            Target::Codes { codes, classes, outputs } => YArg::codes(codes, classes, outputs),
        }
    }

    /// THE FIT (lane behind-c-a, E1): every fit and partial step is ONE mojolearn_member_call_named (op FIT or
    /// PARTIAL_FIT; the keywords, Target::codes' count as "__classes__", the call's array block; the fit output's dst
    /// when `out` holds one, its operation in the flags' query field), asking its warnings (MOJOLEARN_CALL_NOTICES) with
    /// a matrix y marked (YArg::fit_dtype). (Deleted: the choice among mojolearn_member_fit, `fit_arrays` and the named
    /// call by `Packed::takes_handles` and `has_block`; the core takes every form through the one entry.)
    fn fit_raw(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>, out: OutBuf) -> Result<()> {
        let yarg = Estimator::y_arg(y)?;
        let op = if info.op == sys::MOJOLEARN_OP_PARTIAL_FIT { sys::MOJOLEARN_OP_PARTIAL_FIT } else { sys::MOJOLEARN_OP_FIT };
        let query = if out.data.is_null() { 0 } else { info.fit_output & sys::MOJOLEARN_QUERY_MASK };
        let dsts = [out.data];
        let ranks = [2i64];
        let extents = [out.rows, out.cols];
        let shapes = [extents.as_ptr()];
        let dtypes = [out.dtype];
        let dst = if out.data.is_null() { DstBlock::none() } else { DstBlock::of(&dsts, &ranks, &shapes, &dtypes) };
        self.noticed.set(false);
        // (audit of lane behind-c-a: the one call, Estimator::invoke; deleted, this function's own copy of it. The
        // weights, the keywords with the class count, the keyword arrays, the y word: as before; a fit keeps no RESULT)
        let fitted = self.invoke(op, query | sys::MOJOLEARN_CALL_NOTICES, &x, &yarg, weights_of(options),
                                 Packed::of(options)?, &ArrayBlock::of(options)?, dst, ptr::null_mut());
        match fitted {
            Ok(_) => self.collect_warnings(),
            Err(refusal) => Err(self.refused_fit(refusal)),
        }
    }

    /// The refusal of a fit, after the warnings its members gave before it are kept (`warnings`): the state's mask
    /// carries MOJOLEARN_CALL_NOTICES while it holds some. `refusal`'s text was read before this. The refusal path only.
    fn refused_fit(&mut self, refusal: Error) -> Error {
        self.warnings.clear();
        let (family, state, mut mask) = (self.family, self.state, 0i64);
        if self.mask & sys::MOJOLEARN_CAN_NOTICES != 0 {
            // SAFETY: a live handle; mask a live local, the two other answers NULL ("Every pointer may be NULL").
            let rc = unsafe { sys::mojolearn_member_capabilities(family, state, &mut mask, ptr::null_mut(), ptr::null_mut()) };
            if rc == 0 && mask & sys::MOJOLEARN_CALL_NOTICES != 0 {
                let _ = self.read_notices(); // (a warning read that fails never replaces the refusal)
            }
        }
        refusal
    }

    pub(crate) fn fit_spec(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<()> {
        self.fit_raw(info, x, y, options, OutBuf::none())
    }

    /// The presented form of a fit's output, asked BEFORE the fit with the fit's own arguments (lane behind-c-a, E2:
    /// mojolearn_member_call_form with op FIT and the fit output in the query field: the core makes the fit-output ask,
    /// a table y's word included). (Deleted: this runtime's op / MOJOLEARN_SIZE_FIT_OUTPUT translation and its
    /// mojolearn_member_y_word call for a table y.)
    fn fit_output_form(&self, info: &MethodInfo, x: &View<'_>, y: Option<&Target<'_>>, options: Option<&Options<'_>>) -> Result<OutForm> {
        let yarg = Estimator::y_arg(y.copied())?;
        self.call_form(sys::MOJOLEARN_OP_FIT, info.fit_output & sys::MOJOLEARN_QUERY_MASK, x, &yarg, options)
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn fit_rows<T: Element>(
        &mut self,
        info: MethodInfo,
        x: View<'_>,
        y: Option<Target<'_>>,
        options: Option<&Options<'_>>,
    ) -> Result<Matrix<T>> {
        let f = self.fit_output_form(&info, &x, y.as_ref(), options)?;
        if f.via_result {
            // MOJOLEARN_CALL_FORM_RESULT (a width only the fit decides, ...): ONE mojolearn_member_call_named with op
            // FIT, the fit output's query and n_dst 0, the output kept in the RESULT by the core (header "ANY
            // fit_output ... asked here with n_dst 0 and result not NULL"), read once in T by the core (result_matrix)
            let yarg = Estimator::y_arg(y)?;
            let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
            self.noticed.set(false);
            let made = self.named_handle(sys::MOJOLEARN_OP_FIT, flags, &x, &yarg, options, ptr::null_mut());
            let result = made.map_err(|refusal| self.refused_fit(refusal))?;
            self.collect_warnings()?;
            return result_matrix::<T>(result.0);
        }
        let (rows, cols) = (f.rows, f.cols);
        let mut data = zeroed::<T>(product(rows, cols)?, "the fit's output")?;
        let out = OutBuf::of(&mut data, rows, cols, T::DTYPE);
        self.fit_raw(info, x, y, options, out)?;
        Ok(Matrix { data, rows, cols })
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn fit_labels(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<Labels> {
        // ABI 14 (lane adapters2; core-labels-out rows 5, 7): the labels in the form the core presents: TEXT labels in a
        // RESULT field (the labels themselves), numbers in the fit's own dtype. (Deleted: the dtype chosen from y's
        // form here, the class-index map through classes_.) Lane behind-c-a (E1, E2): a fit given named or keyword
        // arrays is sized and called as any other (the one call takes its block; deleted: its RESULT detour).
        let form = Some(self.fit_output_form(&info, &x, y.as_ref(), options)?);
        let Some(f) = form.filter(|f| !f.via_result) else {
            let yarg = Estimator::y_arg(y)?;
            // (the fit asks for its warnings: MOJOLEARN_CALL_NOTICES, ABI 15)
            let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
            self.noticed.set(false);
            let made = self.named_handle(info.op, flags, &x, &yarg, options, ptr::null_mut());
            let result = made.map_err(|refusal| self.refused_fit(refusal))?;
            self.collect_warnings()?;
            return labels_of(result.0);
        };
        let n = product(f.rows, f.cols)?;
        match f.dtype {
            sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_F64 => {
                let mut data = zeroed::<f64>(n, "the fit's labels")?;
                self.fit_raw(info, x, y, options, OutBuf::of(&mut data, f.rows, f.cols, sys::MOJOLEARN_DTYPE_F64))?;
                Ok(Labels::F64(data))
            }
            sys::MOJOLEARN_DTYPE_I64 => {
                let mut data = zeroed::<i64>(n, "the fit's labels")?;
                self.fit_raw(info, x, y, options, OutBuf::of(&mut data, f.rows, f.cols, sys::MOJOLEARN_DTYPE_I64))?;
                Ok(Labels::I64(data))
            }
            _ => {
                let mut data = zeroed::<i32>(n, "the fit's labels")?;
                self.fit_raw(info, x, y, options, OutBuf::of(&mut data, f.rows, f.cols, sys::MOJOLEARN_DTYPE_I32))?;
                Ok(Labels::Codes(data))
            }
        }
    }

    /// The warnings of the fit just made: asked of a kind whose fits may leave some (MOJOLEARN_CAN_NOTICES) and of any
    /// fit that answered MOJOLEARN_NOTICED (ABI 15: an (n, 1) y's DataConversionWarning, before the family's own).
    fn collect_warnings(&mut self) -> Result<()> {
        self.warnings.clear();
        let noticed = self.noticed.replace(false);
        if self.mask & sys::MOJOLEARN_CAN_NOTICES == 0 && !noticed {
            return Ok(()); // a kind that leaves no warnings and a fit that left none: no call
        }
        self.read_notices()
    }

    /// A call made with MOJOLEARN_CALL_NOTICES: its MOJOLEARN_NOTICED answer is success with warnings to read (kept in
    /// `noticed` for collect_warnings), any other non-zero answer a refusal.
    fn check_noticed(&self, what: &str, rc: i64) -> Result<()> {
        if rc == sys::MOJOLEARN_NOTICED {
            self.noticed.set(true);
            return Ok(());
        }
        check(what, rc)
    }

    /// Appends the state's warnings (mojolearn_estimator_notice: a fit's, a construction's, a load's) to `warnings`:
    /// one call for the count (none: that one call), two per warning.
    fn read_notices(&mut self) -> Result<()> {
        let (family, state) = (self.family, self.state);
        let mut count = 0i64;
        let rc = self.locked(&[], || {
            // SAFETY: index -1 answers the count alone; buf, length and category NULL ("Every pointer may be NULL").
            unsafe {
                sys::mojolearn_estimator_notice(family, state, -1, ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut(), &mut count)
            }
        });
        check("estimator_notice", rc)?;
        let found = read_warnings("estimator_notice", Some(count), |i, buf, cap, len, category| {
            // SAFETY: buf NULL with cap 0 asks the length, else buf is cap writable bytes (answer_bytes); len and
            // category live locals.
            self.locked(&[], || unsafe { sys::mojolearn_estimator_notice(family, state, i, buf, cap, len, category, ptr::null_mut()) })
        })?;
        self.warnings.extend(found);
        Ok(())
    }

    // ---- calls ---------------------------------------------------------------------------------------------------

    /// THE PRESENTED FORM of the coming call's output (lane behind-c-a, E2: mojolearn_member_call_form), asked with the
    /// call's own op, flags, X, y and keyword count: rows, columns, dtype (a class-coded output of a fit on numeric
    /// labels: the labels' own), rank and whether the core answers it in a RESULT field (TEXT labels, a keyword-sized
    /// answer asked with keywords, a zero-width answer). A form the core cannot give is refused in its words. (Deleted:
    /// this runtime's choice between mojolearn_member_output_form and _output_form_x by a strided X, its targets and y
    /// word, and its test of MOJOLEARN_CALL_FORM_KEYWORDS against the call's keywords: the core makes the ask.)
    fn call_form(&self, op: i64, flags: i64, x: &View<'_>, y: &YArg, options: Option<&Options<'_>>) -> Result<OutForm> {
        let mut form = [0i64; sys::MOJOLEARN_X_FORM_WORDS as usize];
        let (family, state) = (self.family, self.state);
        let xp = x.pass();
        // y's word as the call passes it: a fit's with MOJOLEARN_LAYOUT_Y_MATRIX for a matrix y (YArg::fit_dtype)
        let y_dtype = if op == sys::MOJOLEARN_OP_FIT { y.fit_dtype() } else { y.dtype };
        let n_keywords = options.map_or(0, |o| o.keywords.len()) as i64; // a handful: exact
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; x and y as the call passes them (pointers to the caller's elements or to live
            // descriptors xp / the views borrow, alive past the call); form MOJOLEARN_X_FORM_WORDS writable words.
            unsafe {
                sys::mojolearn_member_call_form(family, state, op, flags, xp.data(), x.rows, x.cols, xp.dtype(), y.data,
                                                y.rows, y.cols, y_dtype, n_keywords, form.as_mut_ptr())
            }
        });
        check("member_call_form", rc)?;
        Ok(OutForm {
            check: if form[16] < 0 { -form[16] } else { 0 },
            rows: whole(form[0], "an output's rows")?,
            cols: whole(form[1], "an output's columns")?,
            dtype: form[2],
            rank: form[3],
            via_result: form[7] == sys::MOJOLEARN_CALL_FORM_RESULT,
        })
    }

    /// The key of a PLAIN call's presented form (lane predict-cache, [`plain_call`]) with X a dense numeric matrix or
    /// sequence batch (its element word, column-major or not); its callers pass no y. Any other call (a fit, a query
    /// word, no X, a table, sparse, device, strided or text X) is asked every time: None.
    fn form_key(op: i64, flags: i64, x: &View<'_>, n_keywords: i64) -> Option<FormKey> {
        let dense = x.dtype & !(255 | sys::MOJOLEARN_LAYOUT_COLUMN_MAJOR) == 0; // (a text X is described: not dense)
        if n_keywords != 0 || !plain_call(op, flags) || x.data.is_null() || !dense {
            return None;
        }
        Some(FormKey { op, flags, rows: x.rows, cols: x.cols, dtype: x.dtype, steps: x.steps })
    }

    /// THE PRESENTED FORM OF A CALL WITHOUT y, KEPT (lane predict-cache, Andrew 2026-12-11): a plain call's form
    /// ([`Estimator::form_key`]) is answered from this estimator's kept forms while no call that may change a state
    /// has run since it was asked ([`FORM_GENERATION`]); any other ask is [`Estimator::call_form`]. The bool is true
    /// for a kept form (the call then passes MOJOLEARN_CALL_CHECK_DST: [`Estimator::with_kept_form`]). A steady
    /// predict is ONE C call (was two: this ask and the call).
    fn kept_form(&self, op: i64, flags: i64, x: &View<'_>, options: Option<&Options<'_>>) -> Result<(OutForm, bool)> {
        let n_keywords = options.map_or(0, |o| o.keywords.len()) as i64; // a handful: exact
        let key = if options.is_some_and(|o| !o.arrays.is_empty() || !o.refs.is_empty()) {
            None
        } else {
            Estimator::form_key(op, flags, x, n_keywords)
        };
        let generation = self.form_generation();
        if let Some(k) = &key {
            if let Some(f) = self.forms.borrow().find(k, generation) {
                return Ok((f, true));
            }
        }
        let ask_flags = if key.is_some() { flags | sys::MOJOLEARN_CALL_KEEP_FORM } else { flags };
        let f = self.call_form(op, ask_flags, x, &YArg::none(), options)?;
        if f.check != 0 {
            if let Some(k) = key {
                self.forms.borrow_mut().keep(k, generation, f);
            }
        }
        Ok((f, false))
    }

    /// Linked (audit predict-cache, [`FORM_GENERATION`]'s rule): its state can change through another handle, or its
    /// change can change another's: it holds nested states, a [`StateRef`] of it was handed out (to a meta-estimator, a
    /// function, another thread's call), or the core made it from data this crate did not give (a handle-valued
    /// attribute's fitted clone, a model file: taken as linked, never asked). Three loads.
    fn linked(&self) -> bool {
        self.nests.get() || self.shared.get().is_some() || !self.params_known
    }

    /// The generation a kept form is asked at and checked against ([`FormGen`]): its own count, and the process-wide
    /// one only when it is linked (one atomic load then; none for an unlinked estimator).
    fn form_generation(&self) -> FormGen {
        (self.form_own.get(), if self.linked() { FORM_GENERATION.load(Ordering::Acquire) } else { u64::MAX })
    }

    /// A call that may have changed this state ran (audit predict-cache): its own kept forms go stale, and every
    /// linked estimator's when this one is linked or the call passed a nested state (`passed_nested`, which links it).
    fn state_changed(&self, passed_nested: bool) {
        self.form_own.set(self.form_own.get().wrapping_add(1));
        if passed_nested {
            self.nests.set(true);
        }
        if self.linked() {
            state_may_change();
        }
    }

    /// A call sized by its presented form (lane predict-cache): `call` gets the form and the flags to or into the call
    /// (MOJOLEARN_CALL_CHECK_DST for a kept form: the core sizes the answer inside the one call and refuses a dst of
    /// other extents before anything is written, src/capi/mojolearn_core_capi.mojo `_dst_extents_refuse`, so a kept
    /// form that turned out wrong never writes past a buffer). A refused call made from a kept form drops this
    /// estimator's kept forms and asks the form again: a different answer is called once more with it; the same
    /// answer (or a refused ask) answers the call's own refusal. Nothing more for a call whose form was asked.
    fn with_kept_form<R>(&self, op: i64, flags: i64, x: &View<'_>, options: Option<&Options<'_>>,
                         mut call: impl FnMut(OutForm, i64) -> Result<R>) -> Result<R> {
        let (f, kept) = self.kept_form(op, flags, x, options)?;
        if !kept {
            return call(f, 0);
        }
        match call(f, f.check) {
            Err(refused) if refused.stale_form => {
                self.forms.borrow_mut().clear();
                let fresh = self.call_form(op, flags, x, &YArg::none(), options)?;
                call(fresh, 0)
            }
            done => done,
        }
    }

    /// THE ONE C CALL OF THIS RUNTIME (audit of lane behind-c-a, item 4: with E1 serving every fit and call, the six
    /// call functions that each packed the same arguments and repeated the same unsafe call and error rule (fit_raw,
    /// call_raw, call_list, call_ragged, named_handle, call_admit_with) are this one): ONE mojolearn_member_call_named
    /// with op, flags, X as it passes ([`View::pass`]), y (a fit's or a partial step's with its matrix word,
    /// [`YArg::fit_dtype`], and Target::codes' class count as the reserved "__classes__"; any other call's as given), the
    /// weights, the keywords `packed`, the array `block`, the dst block `dst` and `value`; the RESULT the call keeps is
    /// returned (0: none; freed when the handle goes). A call asking its warnings (MOJOLEARN_CALL_NOTICES) takes
    /// MOJOLEARN_NOTICED as success, read by collect_warnings; any other non-zero answer is a refusal in the core's
    /// words. Nothing is allocated here: every array the call reads is the caller's (on its stack or in its values).
    #[allow(clippy::too_many_arguments)] // the call's parts, each used once
    fn invoke(&self, op: i64, flags: i64, x: &View<'_>, y: &YArg, weights: (*const c_void, i64, i64), mut packed: Packed<'_>,
              block: &ArrayBlock, dst: DstBlock<'_>, value: *mut f64) -> Result<ResultHandle> {
        let fitting = op == sys::MOJOLEARN_OP_FIT || op == sys::MOJOLEARN_OP_PARTIAL_FIT;
        if fitting {
            packed.classes(y.classes); // lane del-g1 (core12): Target::codes' count (the reserved "__classes__")
        }
        // (lane adapters-thin, row 21: a fit's y carries the one y word, MOJOLEARN_LAYOUT_Y_MATRIX for a matrix)
        let y_dtype = if fitting { y.fit_dtype() } else { y.dtype };
        let (w, w_len, w_dtype) = weights;
        let xp = x.pass();
        let (family, state) = (self.family, self.state);
        let n_dst = dst.data.len() as i64; // (0, 1, 2 or a list fit's t <= 64: exact)
        let mut result = 0i64;
        // a keyword may pass a nested estimator: its use lock is held with this state's
        let rc = self.locked(&packed.nested, || {
            // SAFETY: a live handle; x, y and the weights point at the caller's slices of rows x cols elements of their
            // dtype words (or live descriptors xp / the views borrow), borrowed for the call only (header "OWNERSHIP AND
            // LIFETIME"; NULL with 0 rows: none, "A method without X ... takes x NULL"); the keywords are `packed`'s n
            // arrays; the array block's five arrays hold block.n() entries pointing into `block` and the caller's
            // borrowed arrays (NULL with n 0); the dst block's four slices hold n_dst entries each, every shape pointing
            // at the caller's extents (NULL with n_dst 0); value NULL or a live f64; result a live local. All alive past
            // the call (borrowed by this function's arguments).
            unsafe {
                sys::mojolearn_member_call_named(
                    family, state, op, xp.data(), x.rows, x.cols, xp.dtype(), y.data, y.rows, y.cols, y_dtype, w, w_len,
                    w_dtype, packed.n(), packed.keys(), packed.kinds(), packed.numbers(), packed.integers(),
                    packed.texts(), packed.tuples(), packed.handles(), block.n(), or_null(&block.key_ptrs),
                    or_null(&block.ptrs), or_null(&block.ranks), or_null(&block.shapes), or_null(&block.dtypes), n_dst,
                    or_null(dst.data), or_null(dst.ranks), or_null(dst.shapes), or_null(dst.dtypes), flags, value,
                    &mut result,
                )
            }
        });
        let result = ResultHandle(result); // freed when it goes, after the error text is read below
        if !plain_call(op, flags) {
            // lane predict-cache: a fit, a partial step, any other op or any call with a query word may change a state:
            // its kept presented forms go stale (audit predict-cache: its own count, and the process-wide one when it
            // is linked or the call passed a nested state, Estimator::state_changed). A plain call changes none
            self.state_changed(!packed.nested.is_empty());
        }
        if flags & sys::MOJOLEARN_CALL_NOTICES != 0 {
            self.check_noticed("member_call_named", rc)?;
        } else {
            check("member_call_named", rc)?;
        }
        Ok(result)
    }

    /// ONE CALL into one output buffer (lane behind-c-a, E1), [`Estimator::invoke`] with `extra` or-ed into the call's
    /// flags (MOJOLEARN_CALL_CHECK_DST for a caller's dst). (Deleted: the choice of mojolearn_member_call by "no
    /// keywords, X given, no block, no zero width"; audit of lane behind-c-a: its own copy of the C call.)
    #[allow(clippy::too_many_arguments)] // the C call's own arguments, once per call
    fn call_raw(&self, info: &MethodInfo, x: &View<'_>, y: &YArg, out: &OutBuf, options: Option<&Options<'_>>, value: *mut f64, extra: i64) -> Result<()> {
        // parity-api (2026-12-09): a ZERO-WIDTH output (rows x 0, scikit-learn's (n, 0): the presented form's cols 0, which no
        // other output of this crate has) has no dst a C call can express (a dst of cols 0 is a vector): it is called
        // with no dst, which checks the state and X and keeps a rows x 0 RESULT field (freed). One compare
        let zero_width = out.rows > 0 && out.cols == 0 && value.is_null();
        let dsts = [out.data];
        let ranks = [if info.rank == 1 { 1 } else { 2 }];
        let extents = [out.rows, out.cols];
        let shapes = [extents.as_ptr()];
        let dtypes = [out.dtype];
        let dst = if out.data.is_null() || zero_width { DstBlock::none() } else { DstBlock::of(&dsts, &ranks, &shapes, &dtypes) };
        // (the array block: empty, all NULL, without arrays; a method offered here keeps no RESULT: freed if one came)
        self.invoke(info.op, info.flags() | extra, x, y, weights_of(options), Packed::of(options)?, &ArrayBlock::of(options)?, dst, value)
            .map(drop)
    }

    pub(crate) fn call_rows<T: Element>(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<Matrix<T>> {
        // (lane predict-cache: the form kept for a plain call, Estimator::with_kept_form; `check` its CHECK_DST)
        self.with_kept_form(info.op, info.flags(), &x, options, |f, check| {
            if f.via_result && f.cols > 0 {
                // MOJOLEARN_CALL_FORM_RESULT (a keyword-sized answer asked with keywords): the one named call with no
                // dst, its first field read once in T by the core (result_matrix); a zero-width answer is the call below
                let result = self.named_handle(info.op, info.flags(), &x, &YArg::none(), options, ptr::null_mut())?;
                return result_matrix::<T>(result.0);
            }
            let (rows, cols) = (f.rows, f.cols);
            let mut data = zeroed::<T>(product(rows, cols)?, "the call's output")?;
            let out = OutBuf::of(&mut data, rows, cols, T::DTYPE);
            self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut(), check)?;
            Ok(Matrix { data, rows, cols })
        })
    }

    /// Rows of a call IN THE DTYPE THE CORE ANSWERS (adapters4, genfix4 G4-4: the manifest's output "dtype_from_block",
    /// a float64 or float16 Sequential's predict): the presented form's rows, columns and dtype, one buffer of that
    /// dtype the core writes (an F16 one as its bytes, [`NdArray::dtype`] says which). Never a fixed float32.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has such an output
    pub(crate) fn call_rows_any(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<NdArray> {
        // (lane predict-cache: the form kept for a plain call, Estimator::with_kept_form; `check` its CHECK_DST)
        self.with_kept_form(info.op, info.flags(), &x, options, |f, check| {
            if f.via_result && f.cols > 0 {
                // lane fix-round2b, audit: an answer the call's keywords size (the spherical transforms' pairs=true,
                // float32 pairs) asked WITH keywords, which the core forms MOJOLEARN_CALL_FORM_RESULT (E2: deleted, this
                // runtime's test of MOJOLEARN_CALL_FORM_KEYWORDS against the keywords): the one named call with no dst,
                // its first array field as the core shaped it, moved out. Without keywords the dst below, written by
                // the core (no copy)
                let outputs = self.named_raw(info.op, info.flags(), &x, &YArg::none(), options, ptr::null_mut())?;
                return array_of(outputs);
            }
            let (rows, cols, dtype) = (f.rows, f.cols, f.dtype);
            let (data, p) = alloc_output(dtype, product(rows, cols)?)?;
            let out = OutBuf { data: p, rows: rows as i64, cols: cols as i64, dtype };
            self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut(), check)?;
            Ok(NdArray { shape: vec![rows, cols], data, dtype, unit: -1 })
        })
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn call_into<T: Element>(&self, info: MethodInfo, x: View<'_>, dst: MatrixViewMut<'_, T>, options: Option<&Options<'_>>) -> Result<()> {
        // lane behind-c-a (E1): ONE call with MOJOLEARN_CALL_CHECK_DST: the core sizes the answer and refuses a dst of
        // other extents in its words before anything is written (a keyword-sized answer by its keywords). (Deleted: the
        // sizing ask before the call and this runtime's extent check and its refusal text: two C calls are one.)
        let dtype = T::DTYPE | layout_bit(dst.layout);
        let out = OutBuf::of(dst.data, dst.rows, dst.cols, dtype);
        self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut(), sys::MOJOLEARN_CALL_CHECK_DST)
    }

    /// THE LIST FORM's typed companion (the generated `<method>_outputs`; lane thin3-g1: capi/mojolearn_core.h "THE LIST
    /// FORM IN PLACE"): the fit's per-output columns asked (mojolearn_member_list_counts); t 0 (a fit on one output):
    /// the plain call, a list of one (converted to T by the core, as [`Estimator::call_rows`]); else the call's form
    /// asked once (rows, dtype) and ONE mojolearn_member_call_named with one dst per output, Matrix j rows x counts[j]
    /// in the method's output dtype, written by the core straight from its answer (one copy, no RESULT, nothing copied
    /// here) when T is that dtype's element type (the generated default); another T is converted by the core's RESULT
    /// read ([`Estimator::list_converted`]; thin4-g1 D1(b), as before thin3-g1).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers a list-form method
    pub(crate) fn call_list<T: Element>(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<Vec<Matrix<T>>> {
        // the first buffer of counts; a fit of more outputs is asked again at the count the core answered (no limit of
        // the adapter's own: the core takes one dst per output for any count)
        const FIRST: usize = 64;
        let (family, state, op, flags) = (self.family, self.state, info.op, info.flags());
        let mut first = [0i64; FIRST];
        let mut t = 0i64;
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; first FIRST writable words (cap FIRST), t a live local.
            unsafe { sys::mojolearn_member_list_counts(family, state, op, flags, first.as_mut_ptr(), FIRST as i64, &mut t) }
        });
        check("member_list_counts", rc)?;
        if t == 0 {
            return Ok(vec![self.call_rows::<T>(info, x, options)?]);
        }
        let t = whole(t, "a list's output count")?;
        let mut more = Vec::new();
        let counts: &[i64] = if t <= FIRST {
            &first[..]
        } else {
            more.resize(t, 0i64);
            let mut again = 0i64;
            let rc = self.locked(&[], || {
                // SAFETY: a live handle; more t writable words (cap t), again a live local.
                unsafe { sys::mojolearn_member_list_counts(family, state, op, flags, more.as_mut_ptr(), t as i64, &mut again) }
            });
            check("member_list_counts", rc)?;
            &more[..]
        };
        let f = self.call_form(op, flags, &x, &YArg::none(), options)?;
        if f.dtype != T::DTYPE {
            // (thin4-g1 D1(b): converted, as before thin3-g1, never refused) the RESULT form of the same call (n_dst 0):
            // its t fields "<output>.<j>" each read once by mojolearn_result_get, which converts to T in the core
            return self.list_converted::<T>(op, flags, &x, options, f.rows, &counts[..t]);
        }
        let mut parts = Vec::with_capacity(t);
        for &k in &counts[..t] {
            // driver-loop: over the fit's outputs (t dsts)
            let cols = whole(k, "an output's columns")?;
            parts.push(Matrix { data: zeroed::<T>(product(f.rows, cols)?, "an output of the list")?, rows: f.rows, cols });
        }
        let dsts: Vec<*mut c_void> = parts.iter_mut().map(|p| p.data.as_mut_ptr().cast::<c_void>()).collect();
        let extents: Vec<[i64; 2]> = counts[..t].iter().map(|&k| [f.rows as i64, k]).collect();
        let shapes: Vec<*const i64> = extents.iter().map(|e| e.as_ptr()).collect();
        let ranks = vec![2i64; t];
        let dtypes = vec![f.dtype; t];
        // (audit of lane behind-c-a: the one call, Estimator::invoke, with the options' array block, which this call
        // DROPPED (it passed none); this form keeps no RESULT: freed if one came back. Deleted: its own unsafe call)
        self.invoke(op, flags, &x, &YArg::none(), weights_of(options), Packed::of(options)?, &ArrayBlock::of(options)?,
                    DstBlock::of(&dsts, &ranks, &shapes, &dtypes), ptr::null_mut())?;
        Ok(parts)
    }

    /// The list form's parts in an element type other than the method's (thin4-g1 D1(b), the conversion as it was
    /// before thin3-g1): ONE RESULT call (n_dst 0), whose fields "<output>.0" .. "<output>.<t-1>" the core cut; part j
    /// (rows x counts[j]) read once by mojolearn_result_get, which converts to T in the core. The RESULT is freed when
    /// its handle goes, on every path.
    fn list_converted<T: Element>(&self, op: i64, flags: i64, x: &View<'_>, options: Option<&Options<'_>>, rows: usize, counts: &[i64]) -> Result<Vec<Matrix<T>>> {
        let mut value = f64::NAN;
        let result = self.named_handle(op, flags, x, &YArg::none(), options, &mut value)?;
        if result.0 == 0 {
            return Err(Error::adapter("RuntimeError", "mojolearn core answered no RESULT for a fit of several outputs"));
        }
        // (lane fields-form: the part names from the RESULT's one read; was two name calls per part)
        let read = ResultRead::new(result.0)?;
        if read.public_count() < counts.len() {
            return Err(Error::adapter("RuntimeError", format!("mojolearn core answered {} parts for {} outputs", read.public_count(), counts.len())));
        }
        let names = (0..counts.len())
            .map(|i| c_string(read.name_at(i), "an output's name"))
            .collect::<Result<Vec<CString>>>()?;
        let mut parts = Vec::with_capacity(counts.len());
        for (name, &k) in names.iter().zip(counts) {
            // driver-loop: over the fit's outputs (t fields)
            let cols = whole(k, "an output's columns")?;
            let mut data = zeroed::<T>(product(rows, cols)?, "an output of the list")?;
            if !data.is_empty() {
                let bytes = byte_word(data.len(), std::mem::size_of::<T>(), "an output's bytes")?;
                let dst = data.as_mut_ptr().cast::<c_void>();
                let (mut r, mut c, mut d) = (0i64, 0i64, 0i64);
                // SAFETY: a live result handle; dst is `bytes` writable bytes (rows x cols elements of T, `data` alive
                // past the call); the core converts to T::DTYPE once; r, c, d live locals. A result read takes no lock.
                let rc = unsafe { sys::mojolearn_result_get(result.0, name.as_ptr(), dst, bytes, T::DTYPE, &mut r, &mut c, &mut d) };
                check("result_get", rc)?;
            }
            parts.push(Matrix { data, rows, cols });
        }
        Ok(parts)
    }

    pub(crate) fn call_labels(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<Labels> {
        // ABI 14 (lane adapters2; core-labels-out rows 5, 7): the labels in the form the core presents: TEXT labels in a
        // RESULT field (the labels themselves), numbers in the fit's own dtype, class codes int32. (Deleted: the label
        // state this crate kept and the class-index map through classes_.)
        // (lane predict-cache: the form kept for a plain call, Estimator::with_kept_form; `check` its CHECK_DST)
        self.with_kept_form(info.op, info.flags(), &x, options, |f, check| {
            if f.via_result {
                let mut value = f64::NAN;
                let result = self.named_handle(info.op, info.flags(), &x, &YArg::none(), options, &mut value)?;
                return labels_of(result.0);
            }
            let n = product(f.rows, f.cols)?;
            match f.dtype {
                sys::MOJOLEARN_DTYPE_I64 => {
                    let mut data = zeroed::<i64>(n, "the predicted labels")?;
                    let out = OutBuf::of(&mut data, f.rows, f.cols, sys::MOJOLEARN_DTYPE_I64);
                    self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut(), check)?;
                    Ok(Labels::I64(data))
                }
                sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_F64 => {
                    let mut data = zeroed::<f64>(n, "the predicted labels")?;
                    let out = OutBuf::of(&mut data, f.rows, f.cols, sys::MOJOLEARN_DTYPE_F64);
                    self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut(), check)?;
                    Ok(Labels::F64(data))
                }
                _ => {
                    let mut data = zeroed::<i32>(n, "the predicted labels")?;
                    let out = OutBuf::of(&mut data, f.rows, f.cols, sys::MOJOLEARN_DTYPE_I32);
                    self.call_raw(&info, &x, &YArg::none(), &out, options, ptr::null_mut(), check)?;
                    Ok(Labels::Codes(data))
                }
            }
        })
    }

    /// y of a call that is not a fit (SCORE's, or TRANSFORM's: ABI 10 "mojolearn_member_call / _call_named take a TEXT
    /// y for TRANSFORM", a label transformer's or a splitter's), passed as given: text labels in the fit's form (the
    /// core looks them up in classes_; a label the fit did not see is a miss), numbers, or class codes.
    fn call_y(y: Option<Target<'_>>) -> Result<YArg> {
        match y {
            None => Ok(YArg::none()),
            Some(Target::Numeric(v)) => Ok(YArg::view(v, 0)),
            Some(Target::Text(t)) => YArg::text(t, 0),
            Some(Target::Codes { codes, classes, outputs }) => YArg::codes(codes, classes, outputs),
        }
    }

    /// One number (a score, a count): `x` none (View::none) for a method without X (it then goes through
    /// mojolearn_member_call_named, x NULL).
    pub(crate) fn call_scalar(&self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<f64> {
        let yarg = Estimator::call_y(y)?;
        let mut value = f64::NAN;
        self.call_raw(&info, &x, &yarg, &OutBuf::none(), options, &mut value, 0)?;
        Ok(value)
    }

    /// Rows of a call that also takes y (a TRANSFORM given y: RegressOut's covariates, a label transformer's labels):
    /// sized by the two-call protocol, as [`Estimator::call_rows`].
    pub(crate) fn call_rows_y<T: Element>(&self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<Matrix<T>> {
        let yarg = Estimator::call_y(y)?;
        // (lane behind-c-a, E2: y as the call passes it; the core takes its columns as the targets)
        let f = self.call_form(info.op, info.flags(), &x, &yarg, options)?;
        let (rows, cols) = (f.rows, f.cols);
        let mut data = zeroed::<T>(product(rows, cols)?, "the call's output")?;
        let out = OutBuf::of(&mut data, rows, cols, T::DTYPE);
        self.call_raw(&info, &x, &yarg, &out, options, ptr::null_mut(), 0)?;
        Ok(Matrix { data, rows, cols })
    }

    /// A method whose outputs are a RESULT (MOJOLEARN_OUTPUT_RESULT: data-sized outputs, several named fields, a
    /// splitter's folds, a TEXT field): one mojolearn_member_call_named with no dst, then every field of the RESULT
    /// read by name in its order (mojolearn_result_count / _name / _shape / _get), the RESULT freed. `x`
    /// none (View::none) for a method without X; `y` SCORE's or TRANSFORM's as given. A SCORE-op method's number is the
    /// field `"value"` when the RESULT holds no field of that name.
    pub(crate) fn call_result(&self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<Outputs> {
        let yarg = Estimator::call_y(y)?;
        let mut value = f64::NAN;
        let mut outputs = self.named_raw(info.op, info.flags(), &x, &yarg, options, &mut value)?;
        if info.op == sys::MOJOLEARN_OP_SCORE && outputs.get("value").is_none() {
            outputs.items.push(("value".to_owned(), FunctionOutput::Scalar(value)));
        }
        Ok(outputs)
    }

    /// A METHOD THAT IS NOT A FIT AND ANSWERS THE ESTIMATOR ITSELF (lane rust-offered: Sequential's layer verbs and
    /// `compile`, a module's `load_state_dict` / `to`, a decode session's `sync_state`, a forecaster's
    /// `add_seasonality`; Python returns `self`): ONE mojolearn_member_call_named with no dst and a RESULT (op, flags,
    /// X, y and keywords as every other call of the method; the header's "A method without X ... takes x NULL"), the
    /// state changed in place by the core. Nothing is computed here. (Was: left out, "returns the estimator from
    /// operation TRANSFORM / PREDICT: the header has no such call"; the call is the same one Julia's `:self` form
    /// makes.) Its WARNINGS are kept as a fit's ([`Estimator::warnings`]; audit of lane rust-offered: the lane freed the
    /// RESULT unread and dropped them): the call asks the per-call notice channel (MOJOLEARN_CALL_NOTICES; header "a
    /// call that raises none answers 0 and costs nothing more"), its MOJOLEARN_NOTICED answer read by
    /// collect_warnings, then the RESULT's own warnings (mojolearn_result_notice: "an adapter reads it from any
    /// nonzero *result"), in that order. Once per call.
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn call_self(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<()> {
        // (a call's y is passed as given: Estimator::invoke gives the fit's MOJOLEARN_LAYOUT_Y_MATRIX word to a fit
        // only; deleted, audit of lane behind-c-a: this function's clearing of `matrix`, which undid the old rule)
        let yarg = Estimator::call_y(y)?;
        self.noticed.set(false);
        let result = self.named_handle(info.op, info.flags() | sys::MOJOLEARN_CALL_NOTICES, &x, &yarg, options, ptr::null_mut())?;
        self.collect_warnings()?;
        if result.0 != 0 {
            let found = read_notices(result.0)?;
            self.warnings.extend(found);
        }
        Ok(())
    }

    /// A RAGGED X of byte strings (thin4-g1, after thin3-core row 31: the manifest's "ragged" with a U8 X, a tokenizer's
    /// encode_batch / train): each item one entry of the call's array list named "X" (a view of the caller's bytes: no
    /// copy, no join), no X and no y; the core joins them and answers a RESULT. (Deleted: `ragged_bytes`, the join into
    /// one X and its lengths y.)
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn call_ragged_bytes<B: AsRef<[u8]>>(&self, info: MethodInfo, items: &[B], options: Option<&Options<'_>>) -> Result<Outputs> {
        let parts: Vec<(*const c_void, i64, i64)> = items
            .iter()
            .map(|b| (b.as_ref().as_ptr().cast::<c_void>(), b.as_ref().len() as i64, sys::MOJOLEARN_DTYPE_U8))
            .collect();
        self.call_ragged(info.op, info.flags(), c"X", &parts, options)
    }

    /// A RAGGED X of token-id sequences (an I64 X: decode_batch), as [`Estimator::call_ragged_bytes`].
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn call_ragged_ids<I: AsRef<[i64]>>(&self, info: MethodInfo, items: &[I], options: Option<&Options<'_>>) -> Result<Outputs> {
        let parts: Vec<(*const c_void, i64, i64)> = items
            .iter()
            .map(|s| (s.as_ref().as_ptr().cast::<c_void>(), s.as_ref().len() as i64, sys::MOJOLEARN_DTYPE_I64))
            .collect();
        self.call_ragged(info.op, info.flags(), c"X", &parts, options)
    }

    /// THE LABEL SETS (lane thin8-g1, after core8: MultiLabelBinarizer's fit / transform / fit_transform): `y` one
    /// [`ArrayRef`] per sample (its labels: numbers, or a [`PackedText`]'s texts), each one entry of the call's array
    /// list named "y" (a view: no copy, no join), no X and no y; the core joins them (their counts and labels) across
    /// its workers. A fit's flags carry its fit output and ask its warnings; every output kept in the RESULT, read once.
    /// (Deleted: the caller's flatten of the sets into one y and their counts X.)
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn call_label_sets(&mut self, info: MethodInfo, y: &[ArrayRef<'_>], options: Option<&Options<'_>>) -> Result<Outputs> {
        // (lane last-g1, after core11 R3 / R6: each sample's word as every block passes it, ArrayRef::word_for: a BOOL
        // sample DESCRIBED, which the core's label-set admission takes; it went with its bare BOOL word. `descs`
        // reserved for every sample, so no descriptor moves; alive past the call)
        let mut descs: Vec<sys::mojolearn_strided> = Vec::with_capacity(y.len());
        let parts: Vec<(*const c_void, i64, i64)> = y
            .iter()
            .map(|a| {
                let (data, dtype) = a.word_for(&mut descs);
                (data, a.shape[..(a.rank.clamp(0, 8) as usize)].iter().product::<i64>(), dtype)
            })
            .collect();
        if info.op != sys::MOJOLEARN_OP_FIT {
            return self.call_ragged(info.op, info.flags(), c"y", &parts, options);
        }
        let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
        self.noticed.set(false);
        let outputs = self.call_ragged(info.op, flags, c"y", &parts, options)?;
        self.collect_warnings()?;
        Ok(outputs)
    }

    /// A fit on label sets ([`Self::call_label_sets`] with the answer dropped: the estimator is fitted in place).
    pub(crate) fn fit_label_sets(&mut self, info: MethodInfo, y: &[ArrayRef<'_>], options: Option<&Options<'_>>) -> Result<()> {
        self.call_label_sets(info, y, options).map(|_| ())
    }

    /// The ragged call: `parts` (each item's data, element count and dtype, borrowed from the caller's items for this
    /// call) as the array block, every key `key`, rank 1; the RESULT read once.
    fn call_ragged(&self, op: i64, flags: i64, key: &'static CStr, parts: &[(*const c_void, i64, i64)], options: Option<&Options<'_>>) -> Result<Outputs> {
        // the items' element counts, each item's shape (alive past the call)
        let lengths: Vec<i64> = parts.iter().map(|p| p.1).collect();
        // (audit of lane behind-c-a: the options' arrays first (they were DROPPED here), then the items; the one call,
        // Estimator::invoke, no X and no y, no dst; deleted: this function's own block and unsafe call)
        let mut block = ArrayBlock::of(options)?;
        block.push_items(key, parts, &lengths);
        let mut value = f64::NAN;
        let result = self.invoke(op, flags, &View::none(), &YArg::none(), weights_of(options), Packed::of(options)?, &block,
                                 DstBlock::none(), &mut value)?;
        drop(block); // (alive past the call: its pointers are read during it)
        if result.0 == 0 {
            return Ok(Outputs::default());
        }
        read_fields(result.0)
    }

    /// lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a method whose result keeps a sparse X's form,
    /// called with the sparse X and its answer kept in a RESULT: the fields `data`, `indices`, `indptr` and `shape`,
    /// each copied once; an absent structure field is X's own (`None`: the result shares X's structure, no copy).
    pub(crate) fn call_sparse(&self, info: MethodInfo, x: &SparseMatrix<'_>, options: Option<&Options<'_>>) -> Result<SparseOutput> {
        let mut value = f64::NAN;
        let result = self.named_handle(info.op, info.flags(), &View::from(x), &YArg::none(), options, &mut value)?;
        let (rows, cols) = (x.desc.rows as usize, x.desc.cols as usize);
        if result.0 == 0 {
            return Ok(SparseOutput { rows, cols, indptr: None, indices: None, data: Vec::new(), warnings: Vec::new() });
        }
        // lane behind-c-a: each part read ONCE in the CSR's element type, converted by the core (mojolearn_result_get's
        // dst dtype); deleted: this runtime's read of every field in its stored dtype and its f32 -> f64 / i32 -> i64
        // loops over the elements
        let mut sparse = sparse_of(result.0, rows, cols)?; // (no "shape" field: X's own)
        sparse.warnings = read_notices(result.0)?;
        Ok(sparse)
    }

    /// A method whose answer the model's settings make a CSR matrix (sparse_output=true, a ColumnTransformer's
    /// sparse_threshold, a SparseRandomProjection of a sparse X), of any X: one call with no dst, its RESULT's four fields
    /// each read once. A dense answer is refused in words that name the method that returns it.
    #[allow(dead_code)] // a target of the GENERATED wrappers (manifest "csr_answer")
    pub(crate) fn call_csr(&self, info: MethodInfo, x: View<'_>, options: Option<&Options<'_>>) -> Result<SparseOutput> {
        let mut value = f64::NAN;
        let result = self.named_handle(info.op, info.flags(), &x, &YArg::none(), options, &mut value)?;
        csr_of(result.0)
    }

    /// [`Estimator::call_csr`] of a fit output (fit_transform): the model is fitted in place by the one call.
    #[allow(dead_code)] // a target of the GENERATED wrappers (manifest "csr_answer")
    pub(crate) fn fit_csr(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<SparseOutput> {
        let yarg = Estimator::y_arg(y)?;
        let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
        self.noticed.set(false);
        let mut value = f64::NAN;
        let made = self.named_handle(sys::MOJOLEARN_OP_FIT, flags, &x, &yarg, options, &mut value);
        let result = made.map_err(|refusal| self.refused_fit(refusal))?;
        self.collect_warnings()?;
        csr_of(result.0)
    }

    /// Lane w481: a FIT OUTPUT of a sparse X that keeps its sparse form (fit_transform of Log1pTransformer,
    /// TotalCountNormalizer, HighlyVariableGenes; C60 "output" "same" / "csr"): ONE mojolearn_member_call_named with op
    /// MOJOLEARN_OP_FIT, the fit output in the flags' query field, the CSR X, no dst and a RESULT (the core's sparse
    /// RESULT fit), read as `call_sparse` reads transform's. The model is fitted in place; its warnings are the fit's
    /// (collected as every fit's). A dense dst (`fit_rows`) is refused by the core for a sparse X.
    /// `y`: the fit's y as the dense `fit_rows` form takes it (audit w481a: was dropped, HighlyVariableGenes' optional
    /// y included; the core routes or ignores it by the method's schema).
    pub(crate) fn fit_sparse(&mut self, info: MethodInfo, x: &SparseMatrix<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<SparseOutput> {
        let yarg = Estimator::y_arg(y)?;
        let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
        self.noticed.set(false);
        let mut value = f64::NAN;
        let made = self.named_handle(sys::MOJOLEARN_OP_FIT, flags, &View::from(x), &yarg, options, &mut value);
        let result = made.map_err(|refusal| self.refused_fit(refusal))?;
        self.collect_warnings()?;
        let (rows, cols) = (x.desc.rows as usize, x.desc.cols as usize);
        if result.0 == 0 {
            return Ok(SparseOutput { rows, cols, indptr: None, indices: None, data: Vec::new(), warnings: Vec::new() });
        }
        sparse_of(result.0, rows, cols)
    }

    /// get_feature_names_out (ABI 11, op MOJOLEARN_OP_NAMES: answered by the core without a member call): one
    /// mojolearn_member_call_named with no X, the keyword `input_features` (texts; None: not sent) and a RESULT whose
    /// TEXT field "names" is read once (the RESULT freed).
    pub fn get_feature_names_out<S: AsRef<str>>(&self, input_features: Option<&[S]>) -> Result<Vec<String>> {
        let options = match input_features {
            Some(names) => Options::new().keyword("input_features", Value::texts(names)),
            None => Options::new(),
        };
        let mut value = f64::NAN;
        let outputs = self.named_raw(sys::MOJOLEARN_OP_NAMES, 0, &View::none(), &YArg::none(), Some(&options), &mut value)?;
        match outputs.get("names") {
            Some(FunctionOutput::Texts(t)) => Ok(t.clone()),
            _ => Err(Error::adapter("RuntimeError", "mojolearn core answered get_feature_names_out with no \"names\" texts")),
        }
    }

    /// An attribute read AS STORED (ABI 11: one whose dtype is the read's, F64, I64 or TEXT per call; a composed or
    /// result object's field): its texts for a TEXT attribute, else its array in the stored dtype and run-time shape
    /// (rows x cols, a vector `[rows]`); a None attribute (MOJOLEARN_DTYPE_NONE) is `None`.
    pub fn attribute_stored(&self, attribute: &str) -> Result<Option<FunctionOutput>> {
        let key = c_string(attribute, "an attribute name")?;
        self.attr_stored(&key)
    }

    pub(crate) fn attr_stored(&self, attribute: &CStr) -> Result<Option<FunctionOutput>> {
        let (rows, cols, dtype) = self.attr_size(attribute)?;
        if dtype == sys::MOJOLEARN_DTYPE_NONE {
            return Ok(None);
        }
        if dtype == sys::MOJOLEARN_DTYPE_TEXT {
            return self.attribute_text(attribute).map(|t| Some(FunctionOutput::Texts(t)));
        }
        let count = product(rows, cols.max(1))?;
        let (data, p) = alloc_output(dtype, count)?;
        if count > 0 {
            self.attr_copy(attribute, p, count, element_size(dtype), -1)?;
        }
        let shape = if cols == 0 { vec![rows] } else { vec![rows, cols] };
        Ok(Some(FunctionOutput::Array(NdArray { shape, data, dtype, unit: -1 })))
    }

    /// A FIT method whose outputs are a RESULT (ABI 10: RandomTreesEmbedding's fit_transform, its width known only
    /// after the fit): mojolearn_member_call_named with op MOJOLEARN_OP_FIT and the method's fit_output as the flags'
    /// query field; the fit is kept by the core as mojolearn_member_fit keeps it.
    /// Lane adopt-rust-mojo (B2): also a FIT / PARTIAL_FIT answering Python's RESULT OBJECT (STL.fit's DecomposeResult):
    /// the core reads its fields after the fit into the call's RESULT (mojolearn_member_call_form answers RESULT for
    /// it), so the generated struct moves them out of these outputs (no attribute read after the call).
    pub(crate) fn fit_result(&mut self, info: MethodInfo, x: View<'_>, y: Option<Target<'_>>, options: Option<&Options<'_>>) -> Result<Outputs> {
        let yarg = Estimator::y_arg(y)?;
        // (the fit asks for its warnings: MOJOLEARN_CALL_NOTICES, ABI 15)
        let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
        self.noticed.set(false);
        let op = if info.op == sys::MOJOLEARN_OP_PARTIAL_FIT { sys::MOJOLEARN_OP_PARTIAL_FIT } else { sys::MOJOLEARN_OP_FIT };
        let made = self.named_raw(op, flags, &x, &yarg, options, ptr::null_mut());
        let outputs = made.map_err(|refusal| self.refused_fit(refusal))?;
        self.collect_warnings()?;
        Ok(outputs)
    }

    /// mojolearn_member_call_named with no dst and a RESULT, read whole.
    #[allow(clippy::too_many_arguments)] // the call's parts, each used once
    fn named_raw(&self, op: i64, flags: i64, x: &View<'_>, y: &YArg, options: Option<&Options<'_>>, value: *mut f64) -> Result<Outputs> {
        let result = self.named_handle(op, flags, x, y, options, value)?;
        if result.0 == 0 {
            return Ok(Outputs::default());
        }
        // (lane fields-form: the RESULT's one read serves its fields and its "@result_class" form field)
        let read = ResultRead::new(result.0)?;
        let mut outputs = read_fields_in(&read, true)?;
        if op == sys::MOJOLEARN_OP_FIT || op == sys::MOJOLEARN_OP_PARTIAL_FIT {
            // lane adopt-rust-mojo (B2): a fit answering Python's RESULT OBJECT names its class in "@result_class"
            // (STL.fit's DecomposeResult), kept as that output (as the C reads it by name); lane fields-form: a form
            // field of the one read, no call of its own
            if let Some(class) = read.text_word("@result_class").flatten() {
                outputs.items.push(("@result_class".to_owned(), FunctionOutput::Text(class)));
            }
        }
        Ok(outputs)
    }

    /// The call of [`Estimator::named_raw`], its RESULT handle kept (freed when the handle goes).
    #[allow(clippy::too_many_arguments)] // the call's parts, each used once
    fn named_handle(&self, op: i64, flags: i64, x: &View<'_>, y: &YArg, options: Option<&Options<'_>>, value: *mut f64) -> Result<ResultHandle> {
        // (audit of lane behind-c-a: the one call, Estimator::invoke, no dst; deleted: this function's own copy of the
        // unsafe call. The y word is the fit's for op FIT / PARTIAL_FIT (was: for any call asking its warnings, which
        // call_self undid by hand), the class count a fit's; the array block the options' (lane mrun-g1 / rust-offered))
        self.invoke(op, flags, x, y, weights_of(options), Packed::of(options)?, &ArrayBlock::of(options)?, DstBlock::none(), value)
    }

    /// Fits by the method `fit` (by name: the generated structs call theirs without a lookup).
    pub fn fit<'a>(&mut self, x: impl Into<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<()> {
        let info = self.method_info("fit")?;
        self.fit_spec(info, x.into(), y, Some(options))
    }

    /// Fits by the method `fit` WITHOUT X (MOJOLEARN_INPUT_NO_X: a forecaster's fit(y), a label transformer's): x
    /// NULL, rows 0 (the header's NULL RULES: an array is NULL exactly when its count is 0).
    pub fn fit_without_x<'a>(&mut self, y: Option<Target<'a>>, options: &Options<'a>) -> Result<()> {
        let info = self.method_info("fit")?;
        self.fit_spec(info, View::none(), y, Some(options))
    }

    /// Fits by the FIT or PARTIAL_FIT method `method` by name (`partial_fit`, AutoARIMA's `search`, ...), with X or
    /// without it (None: x NULL, for an X-less method): the form a generated struct's fit methods take, for a method
    /// named at run time. Any other method is the core's call ([`Estimator::call_member`]), its answer dropped; an
    /// unknown name is refused by the core in Python's AttributeError words (mojolearn_estimator_method).
    pub fn fit_method<'a>(&mut self, method: &str, x: Option<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<()> {
        let info = self.method_info(method)?;
        if (info.op == sys::MOJOLEARN_OP_FIT || info.op == sys::MOJOLEARN_OP_PARTIAL_FIT) && info.output == sys::MOJOLEARN_OUTPUT_SELF {
            return self.fit_spec(info, x.unwrap_or_else(View::none), y, Some(options));
        }
        // (lane adopt-rust-mojo R12: a method that is not a plain fit is SERVED through the one dynamic call, not refused
        // here; deleted: this crate's "<Class>.<method> is not a fit" refusal text, a request the core serves)
        self.call_member(method, x, y, options).map(drop)
    }

    /// Calls method `method` by name: rows (by the core's output dtype and role), class labels, one number (a score,
    /// which takes `y`), or the named fields of a method whose outputs are a RESULT. `y` is also a TRANSFORM's where
    /// the method takes one (as given: text labels, numbers).
    pub fn call<'a>(&self, method: &str, x: impl Into<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<Output> {
        self.call_any(method, x.into(), y, options)
    }

    /// Calls method `method`, which takes no X (a sample, a count, a splitter's `get_n_splits`, a tree's
    /// `get_depth`), by name: as [`Estimator::call`], with x NULL ("A method without X ... takes x NULL").
    pub fn call_without_x<'a>(&self, method: &str, y: Option<Target<'a>>, options: &Options<'a>) -> Result<Output> {
        self.call_any(method, View::none(), y, options)
    }

    fn call_any<'a>(&self, method: &str, x: View<'a>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<Output> {
        let info = self.method_info(method)?;
        if info.output == sys::MOJOLEARN_OUTPUT_SCALAR {
            return self.call_scalar(info, x, y, Some(options)).map(Output::Scalar);
        }
        if info.output == sys::MOJOLEARN_OUTPUT_RESULT && info.op != sys::MOJOLEARN_OP_FIT {
            return self.call_result(info, x, y, Some(options)).map(Output::Fields);
        }
        if info.output != sys::MOJOLEARN_OUTPUT_ROWS || info.op == sys::MOJOLEARN_OP_FIT {
            // (lane adopt-rust-mojo R12, KEPT as Rust's idiom, not a product decision: what is left here is a fit or a
            // method answering the state itself (MOJOLEARN_OUTPUT_SELF), both of which CHANGE the state, which `call`'s
            // `&self` cannot; the same request is served by `fit_method` / `call_member` / `fit_outputs` on `&mut self`)
            return Err(Error::adapter(
                "TypeError",
                format!("{}.{method} gives no rows or score to a call: fit it with fit() or fit_outputs()", self.name()),
            ));
        }
        if info.role == sys::MOJOLEARN_ROLE_CLASS_CODES {
            return self.call_labels(info, x, Some(options)).map(Output::Labels);
        }
        if y.is_some() {
            return Ok(match info.output_dtype {
                sys::MOJOLEARN_DTYPE_I32 => Output::I32(self.call_rows_y(info, x, y, Some(options))?),
                sys::MOJOLEARN_DTYPE_I64 => Output::I64(self.call_rows_y(info, x, y, Some(options))?),
                sys::MOJOLEARN_DTYPE_F64 => Output::F64(self.call_rows_y(info, x, y, Some(options))?),
                _ => Output::F32(self.call_rows_y(info, x, y, Some(options))?),
            });
        }
        Ok(match info.output_dtype {
            sys::MOJOLEARN_DTYPE_I32 => Output::I32(self.call_rows(info, x, Some(options))?),
            sys::MOJOLEARN_DTYPE_I64 => Output::I64(self.call_rows(info, x, Some(options))?),
            sys::MOJOLEARN_DTYPE_F64 => Output::F64(self.call_rows(info, x, Some(options))?),
            _ => Output::F32(self.call_rows(info, x, Some(options))?),
        })
    }

    /// Fits by FIT method `method` whose outputs are a RESULT (RandomTreesEmbedding's fit_transform), by name: the
    /// fit happens in place and its named outputs come back.
    pub fn fit_outputs<'a>(&mut self, method: &str, x: impl Into<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<Outputs> {
        let info = self.method_info(method)?;
        self.fit_result(info, x.into(), y, Some(options))
    }

    /// THE DYNAMIC CALL (lane mrun-g1; the conformance runner's member cases replay through it): method `method` by its
    /// Python name, with X (None: a method without X), y and the options (keywords, sample weight, [`Options::array`] for
    /// the arrays it takes by name). A fit or a partial step fits in place and answers what the core keeps for it (no
    /// outputs for a plain fit; a fit output; Python's result object with its "@result_class"); every other call asks
    /// the core for a RESULT and answers its outputs by name and the call's number (a score; NaN when it gives none).
    pub fn call_member<'a>(&mut self, method: &str, x: Option<View<'a>>, y: Option<Target<'a>>, options: &Options<'a>) -> Result<(Outputs, f64)> {
        let x = x.unwrap_or_else(View::none);
        let info = self.method_info(method)?;
        let mut value = f64::NAN;
        let outputs = if info.op == sys::MOJOLEARN_OP_FIT || info.op == sys::MOJOLEARN_OP_PARTIAL_FIT {
            // EVERY FIT AND PARTIAL STEP (lane adopt-rust-mojo B2): the one call fit_spec makes (op, the fit output in
            // the flags' query field, its warnings asked, the y word, the options' keywords and arrays), its RESULT
            // read when the core keeps one: a fit's outputs, or Python's result object (STL.fit's DecomposeResult, the
            // core's B2). A plain fit keeps none: no read. (Was: a plain fit through fit_spec, its RESULT dropped.)
            let yarg = Estimator::y_arg(y)?;
            let op = if info.op == sys::MOJOLEARN_OP_PARTIAL_FIT { sys::MOJOLEARN_OP_PARTIAL_FIT } else { sys::MOJOLEARN_OP_FIT };
            let flags = (info.fit_output & sys::MOJOLEARN_QUERY_MASK) | sys::MOJOLEARN_CALL_NOTICES;
            self.noticed.set(false);
            let made = self.named_raw(op, flags, &x, &yarg, Some(options), &mut value);
            let out = made.map_err(|refusal| self.refused_fit(refusal))?;
            self.collect_warnings()?;
            out
        } else {
            let yarg = Estimator::call_y(y)?;
            self.named_raw(info.op, info.flags(), &x, &yarg, Some(options), &mut value)?
        };
        Ok((outputs, value))
    }

    /// Calls method `method` IN PLACE: the core reads `x` and writes the result back into the same buffer (an
    /// in-place transform, `copy=False`; the header's form: the caller's X given as dst).
    pub fn call_in_place<T: Element>(&self, method: &str, x: MatrixViewMut<'_, T>, options: &Options<'_>) -> Result<()> {
        let info = self.method_info(method)?;
        let dtype = T::DTYPE | layout_bit(x.layout);
        let out = OutBuf::of(x.data, x.rows, x.cols, dtype);
        // (lane adapters-thin, leftover copy=False: X is the caller's WRITABLE buffer, so its dtype word carries
        // MOJOLEARN_ARRAY_INOUT; the core decides whether to write it)
        let view = View { data: out.data.cast_const(), rows: out.rows, cols: out.cols, dtype: dtype | sys::MOJOLEARN_ARRAY_INOUT,
                          steps: 0, matrix: false, _borrow: PhantomData };
        self.call_raw(&info, &view, &YArg::none(), &out, Some(options), ptr::null_mut(), 0)
    }

    // ---- attributes ----------------------------------------------------------------------------------------------

    fn attribute_kind(&self, attribute: &str) -> Result<(CString, i64)> {
        let key = c_string(attribute, "an attribute name")?;
        let mut dtype = 0i64;
        // no lock: a schema read ("THREADS": ANY TIME, ANY THREAD)
        let rc = {
            // SAFETY: estimator and attribute are NUL-terminated; name_buf NULL with cap 0, count and rank NULL (NULL
            // RULES, mojolearn_estimator_attribute_info: "name_buf NULL = the name is not written (not a refusal);
            // every out may be NULL"); dtype a live local.
            unsafe {
                sys::mojolearn_estimator_attribute_info(
                    self.name.as_ptr(),
                    key.as_ptr(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut dtype,
                )
            }
        };
        check("estimator_attribute_info", rc)?;
        Ok((key, dtype))
    }

    fn attr_size(&self, attribute: &CStr) -> Result<(usize, usize, i64)> {
        let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: dst NULL sizes the attribute; rows, cols and dtype live locals.
            unsafe {
                sys::mojolearn_estimator_attribute(self.name.as_ptr(), state, attribute.as_ptr(), ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype)
            }
        });
        check("estimator_attribute", rc)?;
        Ok((whole(rows, "an attribute's rows")?, whole(cols, "an attribute's columns")?, dtype))
    }

    /// Copies the attribute into `dst`: `n` elements of `size` bytes each (the buffer the caller allocated for them).
    fn attr_copy(&self, attribute: &CStr, dst: *mut c_void, n: usize, size: usize, dst_dtype: i64) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let bytes = byte_word(n, size, "an attribute's bytes")?;
        let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: dst is `bytes` writable bytes (n elements of `size` bytes) and dst_bytes says so (the header:
            // "dst_bytes >= rows * cols ... (else refused, nothing written)"); rows, cols and dtype live locals.
            unsafe {
                sys::mojolearn_estimator_attribute(self.name.as_ptr(), state, attribute.as_ptr(), dst, bytes, dst_dtype, &mut rows, &mut cols, &mut dtype)
            }
        });
        check("estimator_attribute", rc)
    }

    pub(crate) fn attribute_matrix<T: Element>(&self, attribute: &CStr) -> Result<Matrix<T>> {
        let (rows, cols, _) = self.attr_size(attribute)?;
        self.attribute_sized(attribute, rows, cols)
    }

    /// The attribute in T's dtype, its shape already asked (one sizing call per read, never two).
    fn attribute_sized<T: Element>(&self, attribute: &CStr, rows: usize, cols: usize) -> Result<Matrix<T>> {
        let mut data = zeroed::<T>(product(rows, cols)?, "an attribute")?;
        self.attr_copy(attribute, data.as_mut_ptr().cast::<c_void>(), data.len(), size_of::<T>(), T::DTYPE)?;
        Ok(Matrix { data, rows, cols })
    }

    // (Deleted, lane adopt-rust-mojo B1: `attribute_dict`, a dict_keys attribute's float64 read paired with the
    // manifest's keys: the generated accessor reads the core's mapping, Estimator::present_value.)

    /// THE PRESENTED FORM of a fitted attribute (ABI 14, lane adapters2; core-labels-out rows 8, 9:
    /// mojolearn_estimator_attribute_form): [kind (MOJOLEARN_PRESENT_*), rank, extent0, extent1, extent2, dtype].
    fn attr_form(&self, attribute: &CStr) -> Result<[i64; 6]> {
        let mut form = [0i64; 6];
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: NUL-terminated names; form 6 writable words (the header's form[6]).
            unsafe { sys::mojolearn_estimator_attribute_form(self.name.as_ptr(), state, attribute.as_ptr(), form.as_mut_ptr()) }
        });
        check("estimator_attribute_form", rc)?;
        Ok(form)
    }

    /// An OPTIONAL list attribute (ABI 14, lane adapters2; core-labels-out row 9: the core's MOJOLEARN_PRESENT_OPTIONAL
    /// form, the manifest's "none_sentinel"): each item None (MOJOLEARN_DTYPE_NONE, Python's None) or its integer; an
    /// attribute that is None (MOJOLEARN_PRESENT_NONE) is None as a whole. (Deleted: the sentinel comparison.)
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn attribute_optional(&self, attribute: &CStr) -> Result<Option<Vec<Option<i64>>>> {
        if self.attr_form(attribute)?[0] == sys::MOJOLEARN_PRESENT_NONE {
            return Ok(None);
        }
        // (lane adopt-rust-mojo R13: the one items call, attr_items_given; was this function's own copy of it. Audit
        // adopt-rust-mojo: -1 is an ANSWER here, not a misuse: core/member_schema_run.mojo `schema_attribute_items`
        // answers a sentinel attribute holding NO sentinel (OneHotEncoder.drop_idx_ with a drop in every column) as no
        // list, "read it whole", so it is read whole, every entry an integer. The lane's MOJOLEARN_ITEMS_REFUSE refused
        // that read, and the code before it answered no items at all)
        let items = self.attr_items_given(attribute, 0)?;
        if items < 0 {
            return Ok(Some(self.attribute_matrix::<i64>(attribute)?.into_vec().into_iter().map(Some).collect()));
        }
        let state = self.state;
        let mut out = Vec::with_capacity(whole(items, "an attribute's items")?);
        // driver-loop: over the attribute's items (one per feature, once per read)
        for item in 0..items {
            let (mut rows, mut cols, mut dtype, mut cell) = (0i64, 0i64, 0i64, 0i64);
            let rc = self.locked(&[], || {
                // SAFETY: dst NULL sizes the item; rows, cols and dtype live locals.
                unsafe {
                    sys::mojolearn_estimator_attribute_item(self.name.as_ptr(), state, attribute.as_ptr(), item, ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype)
                }
            });
            check("estimator_attribute_item", rc)?;
            if dtype == sys::MOJOLEARN_DTYPE_NONE {
                out.push(None);
                continue;
            }
            let dst = ptr::addr_of_mut!(cell).cast::<c_void>();
            let rc = self.locked(&[], || {
                // SAFETY: dst one writable int64 word and dst_bytes says so.
                unsafe {
                    sys::mojolearn_estimator_attribute_item(self.name.as_ptr(), state, attribute.as_ptr(), item, dst, 8, sys::MOJOLEARN_DTYPE_I64, &mut rows, &mut cols, &mut dtype)
                }
            });
            check("estimator_attribute_item", rc)?;
            out.push(Some(cell));
        }
        Ok(Some(out))
    }

    /// A one-number attribute that may be Python's None (best_loss_ after early stopping): None for a read of no element
    /// (the core's MOJOLEARN_DTYPE_NONE), else its number. The same one read as [`Estimator::attribute_f64`].
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn attribute_optional_number<T: Element>(&self, attribute: &CStr) -> Result<Option<T>> {
        Ok(self.attribute_matrix::<T>(attribute)?.as_slice().first().copied())
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn attribute_f64(&self, attribute: &CStr) -> Result<f64> {
        let m = self.attribute_matrix::<f64>(attribute)?;
        m.as_slice().first().copied().ok_or_else(|| empty_attribute(attribute))
    }

    pub(crate) fn attribute_i64(&self, attribute: &CStr) -> Result<i64> {
        let (rows, cols, dtype) = self.attr_size(attribute)?;
        if dtype == sys::MOJOLEARN_DTYPE_U8 {
            // a BYTE attribute (a Python bool) is copied as stored only (header, mojolearn_estimator_attribute: "a
            // converted dtype is refused"): its byte, read as a number (a change of type, not a computation)
            let b = self.attr_bytes(attribute, rows, cols)?;
            return b.first().map(|&v| i64::from(v)).ok_or_else(|| empty_attribute(attribute));
        }
        let m = self.attribute_sized::<i64>(attribute, rows, cols)?;
        m.as_slice().first().copied().ok_or_else(|| empty_attribute(attribute))
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn attribute_bool(&self, attribute: &CStr) -> Result<bool> {
        Ok(self.attribute_i64(attribute)? != 0)
    }

    /// A labels attribute (classes_) in the form the core presents it (ABI 14: TEXTS for a fit on text labels, the
    /// fit's own label dtype for numbers).
    pub(crate) fn attribute_labels(&self, attribute: &CStr) -> Result<Labels> {
        let form = self.attr_form(attribute)?;
        let (rows, cols, _) = self.attr_size(attribute)?;
        // a CONTAINER attribute's form is PRESENT_RESULT with the TEXT dtype (ExtraTreesClassifier / GPC classes_ of a fit
        // on text, core/member_container_result.mojo), read as every TEXT attribute is, as Go's Model.attribute (was
        // copied as float64: "a TEXT attribute ... is copied as stored: pass dst_dtype -1 or MOJOLEARN_DTYPE_TEXT, not 1")
        // (classes_ of a fit on several outputs: every output's in turn; `present` answers one list an output)
        if form[0] == sys::MOJOLEARN_PRESENT_TEXTS || form[5] == sys::MOJOLEARN_DTYPE_TEXT {
            return Ok(Labels::Text(TextLabels { labels: result_texts(&self.attr_bytes(attribute, rows, cols)?)?, outputs: 1 }));
        }
        match form[5] {
            sys::MOJOLEARN_DTYPE_I64 | sys::MOJOLEARN_DTYPE_I32 => {
                Ok(Labels::I64(self.attribute_sized::<i64>(attribute, rows, cols)?.into_vec()))
            }
            _ => Ok(Labels::F64(self.attribute_sized::<f64>(attribute, rows, cols)?.into_vec())),
        }
    }

    fn attr_bytes(&self, attribute: &CStr, rows: usize, cols: usize) -> Result<Vec<u8>> {
        let mut data = zeroed::<u8>(product(rows, cols)?, "an attribute's bytes")?;
        self.attr_copy(attribute, data.as_mut_ptr().cast::<c_void>(), data.len(), 1, -1)?;
        Ok(data)
    }

    /// A one-byte attribute's bytes, row-major, as stored (the only form the core copies it in): a FLAG attribute
    /// (MOJOLEARN_DTYPE_BOOL, one byte 0 or 1 per element) or a U8 one (numbers, never flags: header,
    /// mojolearn_estimator_attribute).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn attribute_bytes(&self, attribute: &CStr) -> Result<Vec<u8>> {
        let (rows, cols, _) = self.attr_size(attribute)?;
        self.attr_bytes(attribute, rows, cols)
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn attribute_text(&self, attribute: &CStr) -> Result<Vec<String>> {
        let (rows, cols, _) = self.attr_size(attribute)?;
        result_texts(&self.attr_bytes(attribute, rows, cols)?)
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn attribute_list(&self, attribute: &CStr) -> Result<Vec<Matrix<f64>>> {
        let items = self.attr_items(attribute)?;
        let mut out = Vec::with_capacity(whole(items, "a list attribute's items")?);
        for item in 0..items {
            // driver-loop: over the list attribute's items (one sizing and one copy call each)
            let (r, c) = self.attr_item_size(attribute, item)?;
            let mut data = zeroed::<f64>(product(r, c)?, "a list attribute's item")?;
            if !data.is_empty() {
                let bytes = byte_word(data.len(), size_of::<f64>(), "an item's bytes")?;
                self.attr_item_copy(attribute, item, data.as_mut_ptr().cast::<c_void>(), bytes, sys::MOJOLEARN_DTYPE_F64)?;
            }
            out.push(Matrix { data, rows: r, cols: c });
        }
        Ok(out)
    }

    /// A LIST OF BYTE STRINGS (lane rust-offered; the manifest's "ragged_lengths", lm1 G5: TrainedBpeVocabulary's
    /// `tokens`): one `Vec<u8>` per item, each read as stored by mojolearn_estimator_attribute_item (the core splits the
    /// block by its lengths block; nothing is split here), as the Mojo API's `attribute_item_bytes` reads it.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such an attribute
    pub(crate) fn attribute_byte_items(&self, attribute: &CStr) -> Result<Vec<Vec<u8>>> {
        let items = self.attr_items(attribute)?;
        let mut out = Vec::with_capacity(whole(items, "a list attribute's items")?);
        for item in 0..items {
            // driver-loop: over the list attribute's items (one sizing and one copy call each)
            let (r, c) = self.attr_item_size(attribute, item)?;
            // (cols 0 is a vector of `rows` bytes, as attr_stored reads a field)
            let mut data = zeroed::<u8>(product(r, c.max(1))?, "a byte string item")?;
            if !data.is_empty() {
                let bytes = word(data.len(), "an item's bytes")?;
                self.attr_item_copy(attribute, item, data.as_mut_ptr().cast::<c_void>(), bytes, -1)?;
            }
            out.push(data);
        }
        Ok(out)
    }

    /// The item count of a LIST attribute (mojolearn_estimator_attribute_items); one that is not a list is refused BY
    /// THE CORE in its words (lane adopt-rust-mojo R13: *items given as MOJOLEARN_ITEMS_REFUSE, ABI 15: "TypeError:
    /// <Class>.<attr> is not a list attribute"; deleted: this crate's own refusal of the -1 answer and its text).
    fn attr_items(&self, attribute: &CStr) -> Result<i64> {
        self.attr_items_given(attribute, sys::MOJOLEARN_ITEMS_REFUSE)
    }

    /// The one mojolearn_estimator_attribute_items call, *items given as `given`: MOJOLEARN_ITEMS_REFUSE (a non-list
    /// refused by the core) or 0 (a non-list answered -1, for [`Estimator::attribute_optional`], where -1 is an answer).
    fn attr_items_given(&self, attribute: &CStr, given: i64) -> Result<i64> {
        let mut items = given;
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: NUL-terminated names; items a live local, given as `given` (the core reads it).
            unsafe { sys::mojolearn_estimator_attribute_items(self.name.as_ptr(), state, attribute.as_ptr(), &mut items) }
        });
        check("estimator_attribute_items", rc)?;
        Ok(items)
    }

    /// Item `item`'s (rows, cols) (mojolearn_estimator_attribute_item with dst NULL).
    fn attr_item_size(&self, attribute: &CStr, item: i64) -> Result<(usize, usize)> {
        let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: dst NULL sizes item `item` (0 .. items-1: "Call with dst NULL to size", as
            // mojolearn_estimator_attribute); rows, cols and dtype live locals.
            unsafe {
                sys::mojolearn_estimator_attribute_item(self.name.as_ptr(), state, attribute.as_ptr(), item, ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype)
            }
        });
        check("estimator_attribute_item", rc)?;
        Ok((whole(rows, "an item's rows")?, whole(cols, "an item's columns")?))
    }

    /// Item `item` copied into `dst` (`bytes` writable bytes) in `dst_dtype` (-1: as stored).
    fn attr_item_copy(&self, attribute: &CStr, item: i64, dst: *mut c_void, bytes: i64, dst_dtype: i64) -> Result<()> {
        let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: the caller's dst is `bytes` writable bytes of the item's size (attr_item_size) in dst_dtype, and
            // dst_bytes says so; rows, cols and dtype live locals.
            unsafe {
                sys::mojolearn_estimator_attribute_item(self.name.as_ptr(), state, attribute.as_ptr(), item, dst, bytes, dst_dtype, &mut rows, &mut cols, &mut dtype)
            }
        });
        check("estimator_attribute_item", rc)
    }

    /// ASSIGN A FITTED ATTRIBUTE (Python's `est.components_ = values`; mojolearn_estimator_set_attribute): `values`
    /// (any element type and rank, described: [`ArrayRef`]) converted once and copied by the core into the fitted
    /// state; the next call uses them. Only an attribute the core marks assignable (IncrementalPCA's components_, a CNN
    /// layer's gradients, BatchNorm's running statistics, Dropout's mask_, SkewedChi2Sampler's random_weights_, ...)
    /// is taken; any other is refused in AttributeError's words, a shape in ValueError's, a dtype in TypeError's.
    pub fn set_attribute(&mut self, attribute: &str, values: &ArrayRef<'_>) -> Result<()> {
        let key = c_string(attribute, "an attribute name")?;
        let desc = values.described();
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: estimator and attribute NUL-terminated; src is a live mojolearn_strided (MOJOLEARN_LAYOUT_STRIDED
            // in dtype: "rows, cols then read from it") over the caller's borrowed elements; nothing is kept.
            unsafe {
                sys::mojolearn_estimator_set_attribute(
                    self.name.as_ptr(),
                    state,
                    key.as_ptr(),
                    ptr::addr_of!(desc).cast::<c_void>(),
                    0,
                    0,
                    sys::MOJOLEARN_LAYOUT_STRIDED,
                )
            }
        });
        self.state_changed(false); // (lane predict-cache: the kept presented forms go stale, Estimator::kept_form)
        check("estimator_set_attribute", rc)
    }

    /// Fitted attribute `attribute` by its Python name, in its stored dtype (the core says where it is stored and
    /// refuses an unknown name in Python's AttributeError words).
    pub fn attribute(&self, attribute: &str) -> Result<Attribute> {
        let (key, declared) = self.attribute_kind(attribute)?;
        if declared == -1 {
            return self.attribute_labels(&key).map(Attribute::Labels); // the labels' own dtype (classes_)
        }
        // ABI 14 (lane adapters2; core-labels-out row 8): the dtype the core presents (form[5]), a bool one as its bytes
        let form = self.attr_form(&key)?;
        let (rows, cols, _) = self.attr_size(&key)?;
        if form[0] == sys::MOJOLEARN_PRESENT_TEXTS {
            return Ok(Attribute::Text(result_texts(&self.attr_bytes(&key, rows, cols)?)?));
        }
        if form[0] == sys::MOJOLEARN_PRESENT_BOOL {
            return Ok(Attribute::Bytes(self.attr_bytes(&key, rows, cols)?));
        }
        Ok(match form[5] {
            sys::MOJOLEARN_DTYPE_F32 => Attribute::F32(self.attribute_sized(&key, rows, cols)?),
            sys::MOJOLEARN_DTYPE_F64 => Attribute::F64(self.attribute_sized(&key, rows, cols)?),
            sys::MOJOLEARN_DTYPE_I32 => Attribute::I32(self.attribute_sized(&key, rows, cols)?),
            sys::MOJOLEARN_DTYPE_I64 => Attribute::I64(self.attribute_sized(&key, rows, cols)?),
            sys::MOJOLEARN_DTYPE_TEXT => Attribute::Text(result_texts(&self.attr_bytes(&key, rows, cols)?)?),
            _ => Attribute::Bytes(self.attr_bytes(&key, rows, cols)?),
        })
    }

    /// The RUN-TIME SHAPE of attribute `attribute` of this state (mojolearn_estimator_attribute_shape_n, ABI 15): its
    /// extents, rank 0 .. 8. An attribute whose rank a setting decides (GaussianMixture's `covariances_` by
    /// `covariance_type`) answers the state's own.
    pub fn attribute_shape(&self, attribute: &str) -> Result<Vec<usize>> {
        let key = c_string(attribute, "an attribute name")?;
        self.attr_shape(&key)
    }

    fn attr_shape(&self, attribute: &CStr) -> Result<Vec<usize>> {
        // ABI 15 (lane forms-a): the full shape, up to MOJOLEARN_SHAPE_MAX extents (Conv2d weight_ is rank 4; the
        // three-extent entry answered its first three only)
        let (mut rank, mut extents) = (0i64, [0i64; sys::MOJOLEARN_SHAPE_MAX as usize]);
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: NUL-terminated names; rank a live local and extents MOJOLEARN_SHAPE_MAX writable words, the
            // capacity passed beside them (header: "a capacity below the rank is refused").
            unsafe {
                sys::mojolearn_estimator_attribute_shape_n(self.name.as_ptr(), state, attribute.as_ptr(), &mut rank,
                                                           extents.as_mut_ptr(), sys::MOJOLEARN_SHAPE_MAX)
            }
        });
        check("estimator_attribute_shape_n", rc)?;
        let rank = whole(rank, "an attribute's rank")?.min(extents.len());
        extents.iter().take(rank).map(|&e| whole(e, "an attribute's extent")).collect()
    }

    /// Attribute `attribute` as an array of the state's own shape (rank 0 .. 3, [`Estimator::attribute_shape`]) and its
    /// stored dtype: the form of an attribute whose rank a setting decides. One shape read, one sizing, one copy.
    pub fn attribute_array(&self, attribute: &str) -> Result<NdArray> {
        let key = c_string(attribute, "an attribute name")?;
        self.attr_array(&key)
    }

    /// Attribute `attribute` as float64 at its full rank (the state's own shape) IN `layout`: [`Layout::ColumnMajor`]
    /// is written by the core with the first axis fastest at any rank (lane adopt-rust-mojo, B6: a column-major consumer,
    /// nalgebra or a Fortran routine, takes it as it is; no reorder here). One shape read, one copy.
    pub fn attribute_in(&self, attribute: &str, layout: Layout) -> Result<NdArray> {
        let key = c_string(attribute, "an attribute name")?;
        let shape = self.attr_shape(&key)?;
        let count = shape.iter().try_fold(1usize, |n, &e| product(n, e))?;
        let mut data = zeroed::<f64>(count, "an attribute")?;
        self.attr_copy(&key, data.as_mut_ptr().cast::<c_void>(), count, size_of::<f64>(), sys::MOJOLEARN_DTYPE_F64 | layout_bit(layout))?;
        Ok(NdArray { shape, data: ArrayData::F64(data), dtype: sys::MOJOLEARN_DTYPE_F64, unit: -1 })
    }

    /// The item count of LIST attribute `attribute` (mojolearn_estimator_attribute_items); one that is not a list is
    /// refused by the core in its words ("TypeError: <Class>.<attribute> is not a list attribute").
    pub fn attribute_items(&self, attribute: &str) -> Result<usize> {
        let key = c_string(attribute, "an attribute name")?;
        whole(self.attr_items(&key)?, "a list attribute's items")
    }

    /// The error a CLOSED model of class `estimator` raises (Python's words for a released model), as the core words
    /// and classes it (mojolearn_estimator_closed_text with buf NULL and cap -1 leaves the words as this thread's
    /// refusal, then the one refusal reader; lane adopt-rust-mojo B8b). A Rust [`Estimator`] is moved by `release`, so
    /// no call can reach a closed one: this is the error itself, for a caller that keeps its own closed flag.
    pub fn closed_error(estimator: &str) -> Error {
        let name = match c_string(estimator, "an estimator name") {
            Ok(n) => n,
            Err(e) => return e,
        };
        if let Err(e) = ensure_loaded() {
            return e;
        }
        let mut length = 0i64;
        // SAFETY: a NUL-terminated class name; buf NULL with cap -1 asks the words as the thread's refusal (nothing
        // written); length a live local.
        let rc = unsafe { sys::mojolearn_estimator_closed_text(name.as_ptr(), ptr::null_mut(), -1, &mut length) };
        if rc == 0 {
            return Error::adapter("RuntimeError", format!("mojolearn core answered no closed words for {estimator}"));
        }
        core_error("estimator_closed_text", rc)
    }

    pub(crate) fn attr_array(&self, attribute: &CStr) -> Result<NdArray> {
        let shape = self.attr_shape(attribute)?;
        let (rows, cols, dtype) = self.attr_size(attribute)?;
        let count = product(rows, cols)?;
        let (data, p) = alloc_output(dtype, count)?;
        self.attr_copy(attribute, p, count, element_size(dtype), -1)?;
        Ok(NdArray { shape, data, dtype, unit: -1 })
    }

    /// A HANDLE-VALUED attribute (a search's `best_estimator_`, a meta-estimator's `estimators_`, a GP's `kernel_`) as
    /// NEW fitted estimators this caller owns (mojolearn_estimator_result, ABI 10; each freed when dropped): one for a
    /// rank-0 attribute, one per item of a list attribute, each of ITS class as the core keeps it (ABI 11,
    /// mojolearn_estimator_class; a refusal frees every state of the result).
    pub fn attribute_estimators(&self, attribute: &str) -> Result<Vec<Estimator>> {
        let key = c_string(attribute, "an attribute name")?;
        self.attr_estimators(&key)
    }

    pub(crate) fn attr_estimators(&self, attribute: &CStr) -> Result<Vec<Estimator>> {
        let state = self.state;
        let mut result = 0i64;
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; a NUL-terminated name; result a live local (NULL RULES: "name, result may NOT be
            // NULL").
            unsafe { sys::mojolearn_estimator_result(state, attribute.as_ptr(), &mut result) }
        });
        let result = ResultHandle(result); // freed at the end; its states are this caller's (freeing it does not)
        check("estimator_result", rc)?;
        self.states_of(&ResultRead::new(result.0)?, &attribute.to_string_lossy())
    }

    /// The NEW states of a RESULT (its handle field `field` beside its "family" field), each owned by an [`Estimator`]
    /// of ITS class (lane rust-offered: [`Estimator::attribute_estimators`]'s body, shared with
    /// [`Estimator::attribute_result`]). Lane fields-form: both fields from the RESULT's one read (no call; was a
    /// shape and two get calls each).
    fn states_of(&self, read: &ResultRead, field: &str) -> Result<Vec<Estimator>> {
        let array = |name: &str| -> Result<NdArray> {
            match read.field(name)? {
                Some(FunctionOutput::Array(a)) => Ok(a),
                _ => Err(Error::adapter("RuntimeError", "mojolearn core answered a handle-valued attribute not as int64")),
            }
        };
        let handles = array(field)?;
        let families = array("family")?;
        let (ArrayData::I64(handles), ArrayData::I64(families)) = (handles.data, families.data) else {
            return Err(Error::adapter("RuntimeError", "mojolearn core answered a handle-valued attribute not as int64"));
        };
        if handles.len() != families.len() {
            // "EVERY HANDLE IS A NEW STATE THE CALLER OWNS": the pairs that can be read are freed, never leaked
            free_states(&handles, &families);
            return Err(Error::adapter("RuntimeError", "mojolearn core answered handles and families of different counts"));
        }
        // own every state first (Drop frees each, also when a later step refuses), then name them. An adoption that
        // refuses frees its own state (adopt drops it); the states after it, not yet owned by any Estimator, are freed
        // here (audit-a3-rust: they leaked before)
        let mut out = Vec::with_capacity(handles.len());
        // ABI 11 (the LENT rule): a handed-out state is a fitted clone of a nested or base state, which borrows the
        // buffers this estimator's values were lent: each new estimator holds them (Arc clones, once per read)
        let keep = self.lent_values();
        for (i, (&h, &f)) in handles.iter().zip(&families).enumerate() {
            match Estimator::adopt(Cow::Borrowed(c""), f, h, Params::new(), false) {
                Ok(mut est) => {
                    est.holds = keep.clone();
                    out.push(est)
                }
                Err(e) => {
                    free_states(handles.get(i + 1..).unwrap_or_default(), families.get(i + 1..).unwrap_or_default());
                    return Err(e);
                }
            }
        }
        // ABI 11: each state of ITS class, as the core keeps it (mojolearn_estimator_class): one read per item, every
        // state already owned (a refusal drops them all, each freed once). The family-only / given-nested matching of
        // ABI 10 is gone with it.
        for est in &mut out {
            est.name = Cow::Owned(est.state_class()?);
        }
        Ok(out)
    }

    /// A RESULT ATTRIBUTE read in the form the core gives it (lane rust-offered; ABI 11 "audit-p3-e0b SHARED NEED B",
    /// ABI 14 "@form": a search's `cv_results_`, `best_params_`, `best_score_`, `best_estimator_`; a meta-estimator's
    /// `estimators_`, `named_estimators_`, `final_estimator_`; MultiOutputClassifier's `classes_`): ONE
    /// mojolearn_estimator_result, its form asked once (mojolearn_result_form), then a value by the one nested reader
    /// (a number, texts, an array; the fields as a [`FunctionOutput::Map`]; a list / tuple the core nested; a sparse
    /// matrix), or the NEW states it hands out, each an [`Estimator`] of its class that this caller owns (one, a list,
    /// or by name). Nothing is computed here: the form is the core's. Any attribute the core reads through
    /// mojolearn_estimator_result is served (a handle-valued one too, as [`AttributeResult::States`] or
    /// [`AttributeResult::State`]).
    pub fn attribute_result(&self, attribute: &str) -> Result<AttributeResult> {
        let key = c_string(attribute, "an attribute name")?;
        self.attr_result(&key)
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn attr_result(&self, attribute: &CStr) -> Result<AttributeResult> {
        let state = self.state;
        let mut result = 0i64;
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; a NUL-terminated name; result a live local ("name, result may NOT be NULL").
            unsafe { sys::mojolearn_estimator_result(state, attribute.as_ptr(), &mut result) }
        });
        let result = ResultHandle(result); // freed at the end; its states are this caller's (freeing it does not)
        check("estimator_result", rc)?;
        self.answer_of(&ResultRead::new(result.0)?, attribute)
    }

    /// EVERY ATTRIBUTE ANSWER, BY THE CORE (lane adopt-rust-mojo, B1: mojolearn_estimator_present, ABI 15): attribute
    /// `attribute` of this state as ONE RESULT, read by the one nested reader in the form the core gives it
    /// ([`AttributeResult`]): a class constant, a construction value as [`Estimator::get_params`] answers it, a composed
    /// object's fields by their Python names (a [`FunctionOutput::Map`]), keyed states by their keys' texts
    /// ([`AttributeResult::NamedStates`]), a text form, a container, or the presented value; an estimator a parameter
    /// holds as [`FunctionOutput::Estimator`]. One C call where a composed object took 1 + 2k.
    pub fn present(&self, attribute: &str) -> Result<AttributeResult> {
        let key = c_string(attribute, "an attribute name")?;
        self.attr_present(&key)
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn attr_present(&self, attribute: &CStr) -> Result<AttributeResult> {
        let state = self.state;
        let mut result = 0i64;
        // (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read; was present, then
        // the read)
        let (mut form, mut words, mut names) = ResultRead::first_buffers();
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; a NUL-terminated name; result a live local ("state, name and result must not be
            // 0 / NULL"); form 8 words, words READ_FIELDS x FIELD_WORDS and names READ_NAMES writable, as passed.
            unsafe {
                sys::mojolearn_estimator_present_read(state, attribute.as_ptr(), &mut result, form.as_mut_ptr(), words.as_mut_ptr(), READ_FIELDS as i64, names.as_mut_ptr().cast::<c_char>(), READ_NAMES as i64)
            }
        });
        let result = ResultHandle(result); // freed at the end (also after a refused read); its NEW states are the caller's
        check("estimator_present", rc)?;
        let read = ResultRead::finish(result.0, form, words, names).map_err(|rc| core_error("result_read", rc))?;
        self.answer_of(&read, attribute)
    }

    /// [`Estimator::attr_present`] of an attribute the core answers as a VALUE (a composed object's fields, a text, a
    /// mapping): the value, read once; any states form refused in words (a generated accessor names a value form).
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn present_value(&self, attribute: &CStr) -> Result<FunctionOutput> {
        self.attr_present(attribute)?.into_value().ok_or_else(|| {
            Error::adapter("RuntimeError", format!("mojolearn core answered {}.{} as states, not a value", self.name(), attribute.to_string_lossy()))
        })
    }

    /// [`Estimator::present_value`] of a composed object (the manifest's "compose": monitor_): its fields by their
    /// Python names, moved out one by one by the generated struct.
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn present_fields(&self, attribute: &CStr) -> Result<Outputs> {
        match self.present_value(attribute)? {
            FunctionOutput::Map(fields) => Ok(fields),
            FunctionOutput::None => Ok(Outputs::default()),
            other => Ok(Outputs { shared: None, items: vec![(attribute.to_string_lossy().into_owned(), other)], warnings: Vec::new() }),
        }
    }

    /// [`Estimator::present_value`] of a text attribute (the manifest's "text" utf8 / json): the ONE text the core
    /// decoded (trailing NULs cut; a JSON text is never parsed).
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn present_text(&self, attribute: &CStr) -> Result<String> {
        match self.present_value(attribute)? {
            FunctionOutput::Text(t) => Ok(t),
            FunctionOutput::Texts(t) => Ok(t.concat()),
            _ => Err(Error::adapter("RuntimeError", format!("mojolearn core answered {}.{} not as text", self.name(), attribute.to_string_lossy()))),
        }
    }

    /// [`Estimator::attr_present`] of keyed states (the manifest's "dict" + "keys_from": SurvivalX's fitters_ by
    /// causes_): the NEW states by their keys' texts as the core names them, in order.
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn present_named(&self, attribute: &CStr) -> Result<Vec<(String, Estimator)>> {
        match self.attr_present(attribute)? {
            AttributeResult::NamedStates(v) => Ok(v),
            _ => Err(Error::adapter("RuntimeError", format!("mojolearn core answered {}.{} not as keyed states", self.name(), attribute.to_string_lossy()))),
        }
    }

    /// scikit-learn's `get_params(deep)` WHOLE (lane adopt-rust-mojo, B4: mojolearn_estimator_get_params, ABI 15): one
    /// output per key in the core's order, read by the one nested reader (an int / float / bool / text as its form, a
    /// tuple or list of numbers as the core lists it, an array, a dict a [`FunctionOutput::Map`], a nested value its
    /// nested fields); an estimator as the [`StateRef`] this estimator was given ([`FunctionOutput::Estimator`]). One
    /// C call where a reader of every key made 1 + N (or 1 + 3N); a key whose read the core refuses refuses the call.
    pub fn get_params(&self, deep: bool) -> Result<Outputs> {
        let state = self.state;
        let mut result = 0i64;
        // (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read)
        let (mut form, mut words, mut names) = ResultRead::first_buffers();
        let rc = self.locked(&[], || {
            // SAFETY: a live handle; result a live local; form 8 words, words READ_FIELDS x FIELD_WORDS and names
            // READ_NAMES writable, as passed.
            unsafe {
                sys::mojolearn_estimator_get_params_read(state, i64::from(deep), &mut result, form.as_mut_ptr(), words.as_mut_ptr(), READ_FIELDS as i64, names.as_mut_ptr().cast::<c_char>(), READ_NAMES as i64)
            }
        });
        let result = ResultHandle(result); // (freed at the end, also after a refused read)
        check("estimator_get_params", rc)?;
        let read = ResultRead::finish(result.0, form, words, names).map_err(|rc| core_error("result_read", rc))?;
        let mut out = read_fields_in(&read, false)?;
        out.items = out.items.into_iter().map(|(k, v)| (k, self.given_states(v))).collect();
        Ok(out)
    }

    /// A value read from a get_params / present RESULT with each ESTIMATOR field (the int64 handles GIVEN, never new
    /// states: nothing to free) answered as the [`StateRef`] this estimator was given ([`Estimator::nested_ref`]): a
    /// rank-0 field one [`FunctionOutput::Estimator`], a rank-1 one a list of them; containers walked (a few values).
    fn given_states(&self, o: FunctionOutput) -> FunctionOutput {
        match o {
            FunctionOutput::Array(a) if a.dtype == sys::MOJOLEARN_DTYPE_ESTIMATOR => {
                let handles = if let ArrayData::I64(h) = &a.data { h.clone() } else { Vec::new() };
                let mut refs: Vec<FunctionOutput> = handles.iter().map(|&h| FunctionOutput::Estimator(self.nested_ref(h))).collect();
                if a.shape.is_empty() && refs.len() == 1 { refs.remove(0) } else { FunctionOutput::List(refs) }
            }
            FunctionOutput::List(v) => FunctionOutput::List(v.into_iter().map(|x| self.given_states(x)).collect()),
            FunctionOutput::Tuple(v) => FunctionOutput::Tuple(v.into_iter().map(|x| self.given_states(x)).collect()),
            FunctionOutput::Map(m) => FunctionOutput::Map(Outputs {
                shared: m.shared,
                items: m.items.into_iter().map(|(k, x)| (k, self.given_states(x))).collect(),
                warnings: m.warnings,
            }),
            other => other,
        }
    }

    /// The answer of an attribute RESULT (mojolearn_estimator_result's or mojolearn_estimator_present's) in the form the
    /// core gives it: a value by the one nested reader, or its NEW states owned by estimators of their classes.
    /// Lane fields-form: `read` is the RESULT's ONE read (its form, its fields and its "@handles" / "@names" form
    /// fields; made with the answer for a present read); a result read takes no lock.
    fn answer_of(&self, read: &ResultRead, attribute: &CStr) -> Result<AttributeResult> {
        let form = read.form;
        // (audit of lane rust-offered: every form the core writes is named here and any other is refused in words,
        // never read as a value; the core marks EVERY RESULT attribute: core/member_result.mojo `member_result_form`
        // on each mojolearn_estimator_result path, "@form" CSR on a container's, and mojolearn_result_form answers
        // VALUE / FIELDS for a RESULT without the word)
        match form[0] {
            sys::MOJOLEARN_RESULT_FORM_SHARED_TABLE => {
                return nested_in(read).map(AttributeResult::Value);
            }
            sys::MOJOLEARN_RESULT_FORM_VALUE | sys::MOJOLEARN_RESULT_FORM_FIELDS | sys::MOJOLEARN_RESULT_FORM_CSR => {
                // (an ESTIMATOR field, a present answer's parameter that holds an estimator, as the caller's StateRef)
                return nested_in(read).map(|v| AttributeResult::Value(self.given_states(v)));
            }
            sys::MOJOLEARN_RESULT_FORM_STATE | sys::MOJOLEARN_RESULT_FORM_STATES | sys::MOJOLEARN_RESULT_FORM_NAMED_STATES => {}
            other => {
                return Err(Error::adapter(
                    "RuntimeError",
                    format!(
                        "mojolearn core answered {}.{} in a RESULT form this crate does not read ({other})",
                        self.name(),
                        attribute.to_string_lossy()
                    ),
                ));
            }
        }
        // the handle field the core names in "@handles" (ABI 14), else the attribute's own name (ABI 10's rule)
        let field = match read.text_word("@handles").flatten() {
            Some(name) => name,
            None => attribute.to_string_lossy().into_owned(),
        };
        if form[0] == sys::MOJOLEARN_RESULT_FORM_STATE {
            // (audit of lane rust-offered: "absent handle: None", core/member_result.mojo RESULT_FORM_STATE: a search's
            // scorer_ for scoring=None answers handle 0, family -1, which no state adopts: Python's None, as a value)
            if let Some(FunctionOutput::Array(a)) = read.field(&field)? {
                if let ArrayData::I64(h) = &a.data {
                    if h.first() == Some(&0) {
                        return Ok(AttributeResult::Value(FunctionOutput::None));
                    }
                }
            }
        }
        let mut models = self.states_of(read, &field)?;
        if form[0] == sys::MOJOLEARN_RESULT_FORM_STATES {
            return Ok(AttributeResult::States(models));
        }
        if form[0] == sys::MOJOLEARN_RESULT_FORM_STATE {
            if models.len() != 1 {
                return Err(Error::adapter("RuntimeError", format!("mojolearn core answered {} states for one", models.len())));
            }
            return Ok(AttributeResult::State(models.remove(0)));
        }
        // NAMED_STATES: the field naming each state, as "@names" names it (every state already owned: a refusal frees
        // them all)
        let names = match read.text_word("@names").flatten() {
            Some(name) => match read.field(&name)? {
                Some(FunctionOutput::Texts(t)) => t,
                Some(FunctionOutput::Text(t)) => vec![t],
                _ => Vec::new(),
            },
            None => Vec::new(),
        };
        if names.len() != models.len() {
            return Err(Error::adapter(
                "RuntimeError",
                format!("mojolearn core answered {} states and {} names", models.len(), names.len()),
            ));
        }
        Ok(AttributeResult::NamedStates(names.into_iter().zip(models).collect()))
    }

    /// THE CLASS OF THIS STATE (ABI 11, mojolearn_estimator_class): the Python class name the core keeps for a state
    /// made by name, loaded, cloned or handed out; the text buffer protocol (the length first, then exactly that
    /// buffer), under this state's locks (a state call).
    fn state_class(&self) -> Result<CString> {
        let state = self.state;
        // SAFETY: a live handle; buf NULL with cap 0 asks the length, else cap writable bytes (answer_bytes); len a live
        // local (*length is always written).
        answer_cstring("estimator_class", |buf, cap, len| {
            self.locked(&[], || unsafe { sys::mojolearn_estimator_class(state, buf, cap, len) })
        })
    }

    // ---- scikit-learn's parameter calls (ABI 9) --------------------------------------------------------------------

    /// scikit-learn's `set_params`: the values replace or join the state's own and the state is made again from them
    /// (its constructor checks run again; the handle stays the same). ABI 10: a FITTED state keeps its fit (blocks,
    /// labels, fitted shape carried by the core, so this estimator's label form and `classes_` stay as they are);
    /// where the member refuses the carry it is refused in words and the state is left as it was.
    pub fn set_params(&mut self, params: &Params) -> Result<()> {
        // ABI 11: lent, as a construction's; the shared values are kept below (no copy of an array)
        let packed = Packed::lent_params(params)?;
        let state = self.state;
        // a value may pass a nested estimator: its use lock is held with this state's
        let rc = self.locked(&packed.nested, || {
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
        // (lane predict-cache: the kept presented forms go stale, Estimator::kept_form; audit predict-cache: an estimator
        // value set here links it)
        self.state_changed(!packed.nested.is_empty() || params.entries.iter().any(|(_, v)| has_estimator(v)));
        check("estimator_set_params", rc)?;
        drop(packed);
        // the state was made again from these values: keep them beside the construction's (a scan of a handful of
        // values per set_params call, never per row). Each is the caller's SHARED value (an Arc clone, no copy of its
        // buffer), the one the core was lent; the value it replaces is released here, after the core let it go
        for (key, value) in &params.entries {
            self.params.put_shared(key.clone(), Arc::clone(value));
        }
        Ok(())
    }

    /// scikit-learn's `get_params()[key]`: the value the state was made with, else the parameter's default.
    pub fn get_param(&self, key: &str) -> Result<ParamValue> {
        let k = c_string(key, "a parameter name")?;
        let (kind, number, integer, handle) = (Cell::new(0i64), Cell::new(0f64), Cell::new(0i64), Cell::new(0i64));
        let state = self.state;
        // the text buffer protocol's second call only for a TEXT value (answer_bytes)
        let text = answer_bytes(
            "estimator_get_param",
            |buf, cap, len| {
                // SAFETY: NUL-terminated key; text_buf NULL with cap 0 asks the length alone ("*text_length is ALWAYS
                // written"), else cap writable bytes; the other out-pointers live cells.
                self.locked(&[], || unsafe {
                    sys::mojolearn_estimator_get_param(state, k.as_ptr(), kind.as_ptr(), number.as_ptr(), integer.as_ptr(), buf, cap, len, handle.as_ptr())
                })
            },
            || kind.get() != sys::MOJOLEARN_VALUE_TEXT,
        )?;
        let (kind, number, integer, handle) = (kind.get(), number.get(), integer.get(), handle.get());
        Ok(match kind {
            sys::MOJOLEARN_VALUE_NONE => ParamValue::None,
            sys::MOJOLEARN_VALUE_INT => ParamValue::Int(integer),
            sys::MOJOLEARN_VALUE_FLOAT => ParamValue::Float(number),
            sys::MOJOLEARN_VALUE_BOOL => ParamValue::Bool(number != 0.0),
            sys::MOJOLEARN_VALUE_ESTIMATOR => ParamValue::Estimator(self.nested_ref(handle)),
            sys::MOJOLEARN_VALUE_TEXT => ParamValue::Text(String::from_utf8_lossy(&text.unwrap_or_default()).into_owned()),
            sys::MOJOLEARN_VALUE_NUMBERS
            | sys::MOJOLEARN_VALUE_ARRAY
            | sys::MOJOLEARN_VALUE_DICT
            | sys::MOJOLEARN_VALUE_ESTIMATOR_LIST
            | sys::MOJOLEARN_VALUE_INTEGERS
            | sys::MOJOLEARN_VALUE_TEXTS => self.param_items(&k, kind, number)?,
            // ABI 15 (lane forms-a): the core converts a datetimes value into this crate's tick (nanoseconds)
            sys::MOJOLEARN_VALUE_DATETIMES => ParamValue::DateTimes(self.param_times(&k)?),
            // lane thin8-g1 (core8, g2 #6): a NESTED value (a param_grid, param groups) whole
            sys::MOJOLEARN_VALUE_TREE => ParamValue::Tree(self.param_tree(&k)?),
            other => ParamValue::Other { kind: other, count: integer },
        })
    }

    /// A NESTED get_params()[key] (lane thin8-g1, after core8: mojolearn_estimator_get_param_tree): its nodes in the TREE
    /// form a sent value has (one call for the sizes, one for the words, numbers and texts), read back into the
    /// [`Value`] a caller sends (List / Tuple / Map / leaves; a nested estimator as given). No decision: the layout only.
    fn param_tree(&self, key: &CStr) -> Result<Value> {
        let state = self.state;
        let (mut n, mut bytes) = (0i64, 0i64);
        let rc = self.locked(&[], || {
            // SAFETY: NUL-terminated key; words, doubles and texts_buf NULL to size first (the header: "may be NULL to
            // size first"); n and bytes live locals.
            unsafe {
                sys::mojolearn_estimator_get_param_tree(state, key.as_ptr(), &mut n, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0, &mut bytes)
            }
        });
        check("estimator_get_param_tree", rc)?;
        let nodes = whole(n, "a nested value's node count")?;
        let mut words = zeroed::<i64>(product(nodes, 2)?, "a nested value's words")?;
        let mut nums = zeroed::<f64>(nodes, "a nested value's numbers")?;
        let mut texts = zeroed::<u8>(whole(bytes, "a nested value's text bytes")?, "a nested value's texts")?;
        let cap = word(texts.len(), "the texts' capacity")?;
        let rc = self.locked(&[], || {
            // SAFETY: words holds 2n int64, nums n f64 and texts `cap` bytes, as the sizing call answered; a short texts
            // buffer is refused with nothing written.
            unsafe {
                sys::mojolearn_estimator_get_param_tree(state, key.as_ptr(), &mut n, or_null_mut(&mut words), or_null_mut(&mut nums), or_null_mut(&mut texts).cast::<c_char>(), cap, &mut bytes)
            }
        });
        check("estimator_get_param_tree", rc)?;
        let texts = node_texts(&texts);
        let mut at = 0usize;
        self.tree_value(&words, &nums, &texts, &mut at)
    }

    /// One node of a TREE read back (pre-order, its children after it; a DICT's entries a key node then its value).
    fn tree_value(&self, words: &[i64], nums: &[f64], texts: &[Vec<u8>], at: &mut usize) -> Result<Value> {
        let j = *at;
        *at += 1;
        let (Some(&head), Some(&exact)) = (words.get(2 * j), words.get(2 * j + 1)) else {
            return Err(Error::adapter("RuntimeError", "mojolearn core: a nested value's nodes end early"));
        };
        let (kind, count) = (head & 255, usize::try_from(head >> 8).unwrap_or(0));
        let number = nums.get(j).copied().unwrap_or(0.0);
        let raw = texts.get(j).cloned().unwrap_or_default();
        if kind == sys::MOJOLEARN_TREE_BYTES {
            return Ok(Value::ByteString(raw)); // (its bytes as the core kept them, never decoded)
        }
        // every other node's text is the core's valid UTF-8 (a TEXT node's by the core's rule for text answers; a class
        // name, a type name or digits besides): decoded strictly, no replacement policy of this adapter's own
        let text = String::from_utf8(raw).map_err(|_| {
            Error::adapter("RuntimeError", "mojolearn core: a nested value's text is not UTF-8 (the core's rule)".to_string())
        })?;
        let children = |n: usize, at: &mut usize| -> Result<Vec<Value>> {
            (0..n).map(|_| self.tree_value(words, nums, texts, at)).collect() // driver-loop: over the node's children
        };
        Ok(match kind {
            sys::MOJOLEARN_VALUE_INT => Value::Int(exact),
            sys::MOJOLEARN_VALUE_FLOAT => Value::Float(number),
            sys::MOJOLEARN_VALUE_BOOL => Value::Bool(number != 0.0),
            sys::MOJOLEARN_VALUE_TEXT => Value::Text(text),
            sys::MOJOLEARN_VALUE_ESTIMATOR => Value::Estimator(match exact {
                sys::MOJOLEARN_HANDLE_DROP => Nested::Drop,
                sys::MOJOLEARN_HANDLE_PASSTHROUGH => Nested::Passthrough,
                handle => Nested::State(self.nested_ref(handle)),
            }),
            sys::MOJOLEARN_TREE_LIST => Value::List(children(count, at)?),
            sys::MOJOLEARN_TREE_TUPLE => Value::Tuple(children(count, at)?),
            sys::MOJOLEARN_TREE_DICT | sys::MOJOLEARN_TREE_RECORD => {
                let pairs = children(product(count, 2)?, at)?;
                let mut entries = Vec::with_capacity(count);
                let mut it = pairs.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    // driver-loop: over the entries (a key node, then its value)
                    entries.push((if let Value::Text(t) = k { t } else { String::new() }, v));
                }
                if kind == sys::MOJOLEARN_TREE_RECORD { Value::Record(text, entries) } else { Value::Map(entries) }
            }
            sys::MOJOLEARN_TREE_BIGINT => Value::BigInt(text),
            sys::MOJOLEARN_TREE_ARRAY => Value::ArrayItem(usize::try_from(exact).unwrap_or(0)),
            sys::MOJOLEARN_VALUE_NONE => Value::None,
            _ => Value::Other(text),
        })
    }

    /// A DATETIMES parameter's elements as int64 nanoseconds since 1970 (mojolearn_estimator_get_param_times, ABI 15:
    /// unit ns (10), the core converts; NaT stays i64::MIN): one call for the count, one for the ticks.
    fn param_times(&self, key: &CStr) -> Result<DateTimes> {
        const UNIT_NS: i64 = 10; // the mojolearn_strided unit word of nanoseconds
        let state = self.state;
        let mut count = 0i64;
        let rc = self.locked(&[], || {
            // SAFETY: NUL-terminated key; ticks NULL with cap 0 asks the count ("ticks may be NULL to ask it"); count a
            // live local, written first.
            unsafe { sys::mojolearn_estimator_get_param_times(state, key.as_ptr(), UNIT_NS, 1, 0, ptr::null_mut(), 0, &mut count) }
        });
        check("estimator_get_param_times", rc)?;
        let mut ticks = zeroed::<i64>(whole(count, "a datetimes value's count")?, "a datetimes value")?;
        if !ticks.is_empty() {
            let cap = word(ticks.len(), "the ticks' capacity")?;
            let rc = self.locked(&[], || {
                // SAFETY: ticks holds `cap` writable int64 words and ticks_cap says so (a short buffer is refused before
                // anything is written).
                unsafe {
                    sys::mojolearn_estimator_get_param_times(state, key.as_ptr(), UNIT_NS, 1, 0, ticks.as_mut_ptr(), cap, ptr::null_mut())
                }
            });
            check("estimator_get_param_times", rc)?;
        }
        Ok(DateTimes::from_nanoseconds(ticks))
    }

    /// The elements of a get_param value of several (mojolearn_estimator_get_param_items, ABI 10): one call for the
    /// counts, one for the parts this kind has (the others NULL: "that part not written"). `number` is get_param's
    /// *number: an ARRAY's / INTEGERS' columns, 0 for a vector (ABI 11, audit-a3-rust SHARED NEED 2: "*number is an
    /// ARRAY's (or a matrix INTEGERS value's) COLUMN COUNT"), so a matrix comes back as the matrix it was given.
    fn param_items(&self, key: &CStr, kind: i64, number: f64) -> Result<ParamValue> {
        let state = self.state;
        let (mut n_numbers, mut n_integers, mut texts_len) = (0i64, 0i64, 0i64);
        let rc = self.locked(&[], || {
            // SAFETY: NUL-terminated key; three live out-pointers (header: "Every pointer but key may be NULL").
            unsafe {
                sys::mojolearn_estimator_get_param_sizes(state, key.as_ptr(), &mut n_numbers, &mut n_integers, &mut texts_len)
            }
        });
        // lane behind-c-a (E3): the parts' sizes are the core's (deleted: this runtime's table of the parts each kind
        // has, a DICT's 2n or n numbers, the INTEGERS / ESTIMATOR_LIST integers, which kinds carry texts, and the
        // sizing call of get_param_items it read)
        check("estimator_get_param_sizes", rc)?;
        let text_keys = kind == sys::MOJOLEARN_VALUE_DICT && texts_len > 0;
        let wants_text = texts_len > 0 || kind == sys::MOJOLEARN_VALUE_TEXTS;
        let mut numbers = zeroed::<f64>(whole(n_numbers, "a value's numbers")?, "a value's numbers")?;
        let mut integers = zeroed::<i64>(whole(n_integers, "a value's integers")?, "a value's integers")?;
        let mut texts = zeroed::<u8>(if wants_text { text_size(texts_len, "a value's texts")? } else { 0 }, "a value's texts")?;
        // the item count: an INTEGERS / ESTIMATOR_LIST value's integers, a TEXTS value's texts, a DICT's keys, else
        // its numbers (as get_param_items' *count)
        let mut count = 0i64;
        let (nw, iw, tw) = (word(numbers.len(), "numbers")?, word(integers.len(), "integers")?, word(texts.len(), "texts")?);
        let np = if numbers.is_empty() { ptr::null_mut() } else { numbers.as_mut_ptr() };
        let ip = if integers.is_empty() { ptr::null_mut() } else { integers.as_mut_ptr() };
        let tp = if texts.is_empty() { ptr::null_mut() } else { texts.as_mut_ptr().cast::<c_char>() };
        if !(numbers.is_empty() && integers.is_empty() && texts.is_empty()) {
            let rc = self.locked(&[], || {
                // SAFETY: each buffer holds the cap passed beside it (NULL with cap 0 where the kind has no such part);
                // "a buffer too short for its part is refused before anything is written into any".
                unsafe {
                    sys::mojolearn_estimator_get_param_items(state, key.as_ptr(), 0, np, nw, ip, iw, tp, tw, &mut count, ptr::null_mut())
                }
            });
            check("estimator_get_param_items", rc)?;
        }
        let n = whole(count, "a value's item count")?;
        // a dict's keys, a list's texts and names: each ended by its NUL (`n` of them)
        let ended = |bytes: &[u8]| -> Vec<String> {
            bytes.split(|&b| b == 0).take(n).map(|t| String::from_utf8_lossy(t).into_owned()).collect()
        };
        let cols = if number.is_finite() && number >= 0.0 { number as usize } else { 0 };
        Ok(match kind {
            sys::MOJOLEARN_VALUE_NUMBERS => ParamValue::Numbers(numbers),
            sys::MOJOLEARN_VALUE_ARRAY => ParamValue::Array { data: numbers, cols },
            sys::MOJOLEARN_VALUE_INTEGERS => ParamValue::Integers { data: integers, cols },
            sys::MOJOLEARN_VALUE_TEXTS => ParamValue::Texts(ended(&texts)),
            sys::MOJOLEARN_VALUE_DICT if text_keys => ParamValue::Dict(Dict::Text(ended(&texts).into_iter().zip(numbers).collect())),
            sys::MOJOLEARN_VALUE_DICT => {
                let (keys, values) = numbers.split_at(n.min(numbers.len()));
                ParamValue::Dict(Dict::Numbers(keys.iter().copied().zip(values.iter().copied()).collect()))
            }
            _ => {
                // ESTIMATOR_LIST: the handles as given (each mapped back to the StateRef this estimator was given)
                let names = if texts_len > 0 { Some(ended(&texts)) } else { None };
                let items = integers
                    .iter()
                    .map(|&h| match h {
                        sys::MOJOLEARN_HANDLE_DROP => Nested::Drop,
                        sys::MOJOLEARN_HANDLE_PASSTHROUGH => Nested::Passthrough,
                        h => Nested::State(self.nested_ref(h)),
                    })
                    .collect();
                ParamValue::EstimatorList { names, items }
            }
        })
    }

    /// The [`StateRef`] of a nested handle the core answered (get_param): the one this estimator was given (made or
    /// set_params with), so passing it on holds that state's use lock; else (a nested state the core made for a
    /// default) this state's own use lock, the state that holds it. A scan of the handful of values kept, once per
    /// get_param of an estimator value.
    fn nested_ref(&self, handle: i64) -> StateRef {
        let given = self.params.entries.iter().find_map(|(_, v)| match &**v {
            Value::Estimator(Nested::State(s)) if s.handle == handle => Some(s.clone()),
            _ => None,
        });
        // a nested state the core made for a default: it lives inside this state, which keeps its own lent values;
        // the ref keeps them too (the holder may be dropped while a meta-estimator made with the ref lives)
        given.unwrap_or_else(|| StateRef {
            handle,
            lock: Arc::clone(self.use_lock()),
            keep: self.lent_values(),
        })
    }

    /// A search's grid parameter (`param_grid`, `param_distributions`) as ONE nested value (ABI 14, lane adapters2;
    /// core-params row 18): a [`Value::Map`] of candidate [`Value::List`]s, or a [`Value::List`] of such maps. It is
    /// set_params of that parameter: the core checks it in scikit-learn's words (nothing checked here); give it at the
    /// builder with `set` just as well. (Deleted: the entry-by-entry mojolearn_estimator_grid calls.)
    pub fn grid(&mut self, param: &str, grid: Value) -> Result<()> {
        let mut p = Params::new();
        p.set(param, grid);
        self.set_params(&p)
    }

    /// Explicit folds of a `cv` parameter: fold `fold` (given in order 0, 1, ...) of train and test row numbers.
    pub fn folds(&mut self, fold: usize, train: &[i64], test: &[i64]) -> Result<()> {
        let state = self.state;
        let fold = word(fold, "fold")?;
        // a slice's length is at most isize::MAX: `as i64` is exact
        let (n_train, n_test) = (train.len() as i64, test.len() as i64);
        let rc = self.locked(&[], || {
            // SAFETY: two caller slices of n_train and n_test int64 row numbers, borrowed for the call only.
            unsafe { sys::mojolearn_estimator_folds(state, fold, train.as_ptr(), n_train, test.as_ptr(), n_test) }
        });
        check("estimator_folds", rc)
    }

    // ---- save and restore ----------------------------------------------------------------------------------------

    /// The state as the core's ONE blob (ABI 14, core-state row 15: mojolearn_state_save; fitted or not, every
    /// language's saved-state form), with the label form this estimator answers in. [`Estimator::restore_state`]
    /// brings it back; [`SavedState::to_bytes`] carries it to another process. (Deleted: the export walk, the labels
    /// read and this crate's own "MOJOLEARN-RS-STATE-1" format.)
    pub fn to_saved_state(&self) -> Result<SavedState> {
        let (family, state) = (self.family, self.state);
        let blob = answer_bytes(
            "state_save",
            |buf, cap, len| {
                // SAFETY: buf NULL sizes the blob (the two-call protocol of mojolearn_model_save), else cap writable
                // bytes (answer_bytes); len a live local.
                self.locked(&[], || unsafe { sys::mojolearn_state_save(family, state, buf.cast::<c_void>(), cap, len) })
            },
            || false,
        )?;
        Ok(SavedState { estimator: self.name().to_owned(), blob: blob.unwrap_or_default() })
    }

    /// The estimator a [`SavedState`] holds (mojolearn_state_load, the class expected: another class or another
    /// library build is refused in the core's words): it predicts, scores and digests as the saved one did.
    pub fn restore_state(saved: &SavedState) -> Result<Estimator> {
        // (lane adopt-rust-mojo R15: the blob carries its class, so the load expects none (NULL); was the class this
        // crate framed beside the blob, sent back as the expected one)
        Estimator::restore_with(saved, None)
    }

    /// [`Estimator::restore_state`] expecting class `class` (a generated type's own `restore_state`): a state of
    /// another class is refused by the core in its words (the typed restore must not wrap another class).
    pub(crate) fn restore_state_as(saved: &SavedState, class: &str) -> Result<Estimator> {
        let name = c_string(class, "an estimator name")?;
        Estimator::restore_with(saved, Some(&name))
    }

    fn restore_with(saved: &SavedState, expected: Option<&CStr>) -> Result<Estimator> {
        ensure_loaded()?;
        let (mut family, mut state) = (-1i64, 0i64);
        let length = word(saved.blob.len(), "the state's bytes")?;
        let expect = expected.map_or(ptr::null(), CStr::as_ptr);
        // (the core takes the process-wide lock for a state load, as for a model load)
        // SAFETY: the blob borrowed for the call; the expected class a live C string or NULL ("load with expected NULL":
        // the class the blob holds); two live out-pointers.
        let rc = unsafe {
            sys::mojolearn_state_load(saved.blob.as_ptr().cast::<c_void>(), length, sys::MOJOLEARN_DEVICE_DEFAULT, expect, &mut family, &mut state)
        };
        check("state_load", rc)?;
        let name = c_string(&saved.estimator, "an estimator name")?;
        Estimator::adopt(Cow::Owned(name), family, state, Params::new(), false)
    }
}

/// An estimator's state as plain data ([`Estimator::to_saved_state`]): its class name and the core's ONE state blob (ABI
/// 14, core-state row 15; the labels are the core's, kept in the blob). [`Estimator::restore_state`] brings it back;
/// [`SavedState::to_bytes`] / [`SavedState::from_bytes`] carry it to another process (the blob is the core's format:
/// the core refuses another class or another library build in its words).
#[derive(Clone, Debug)]
pub struct SavedState {
    estimator: String,
    blob: Vec<u8>,
}

impl SavedState {
    /// The estimator's Python class name.
    pub fn estimator(&self) -> &str {
        &self.estimator
    }

    /// The blob's byte count.
    pub fn len(&self) -> usize {
        self.blob.len()
    }

    /// Whether the blob is empty (never, for a saved state).
    pub fn is_empty(&self) -> bool {
        self.blob.is_empty()
    }

    /// An estimator again ([`Estimator::restore_state`]).
    pub fn restore(&self) -> Result<Estimator> {
        Estimator::restore_state(self)
    }

    /// The state as bytes: the core's blob itself (it carries its class; lane adopt-rust-mojo R15).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.blob.clone())
    }

    /// A state from [`SavedState::to_bytes`]'s bytes (any state blob the core wrote): its class read FROM THE BLOB by the
    /// core (mojolearn_state_class, ABI 15), bytes that are no state refused in the core's words. (lane adopt-rust-mojo
    /// R15; deleted: this crate's framing, the class name's length and bytes written before the blob, and its own
    /// refusals of cut bytes.)
    pub fn from_bytes(bytes: &[u8]) -> Result<SavedState> {
        ensure_loaded()?;
        let length = word(bytes.len(), "the state's bytes")?;
        // SAFETY: the caller's bytes borrowed for the call (`length` of them); buf NULL with cap 0 asks the class's
        // length alone, else cap writable bytes (answer_bytes); len a live local. A read of the bytes given: no lock.
        let class = answer_text("state_class", |buf, cap, len| unsafe {
            sys::mojolearn_state_class(bytes.as_ptr().cast::<c_void>(), length, buf, cap, len)
        })?;
        Ok(SavedState { estimator: class, blob: bytes.to_vec() })
    }
}

/// The node texts of a nested value's answer (mojolearn_estimator_get_param_tree: each followed by a NUL byte), as the
/// core wrote them: a TEXT node's is valid UTF-8 (the core's rule for text answers) and is decoded strictly by
/// [`Estimator::tree_value`], a BYTES node's raw bytes are kept as they are. No bytes is no value. (Was `texts_of`, a
/// lossy decoding of every node's text, a BYTES node's included.)
fn node_texts(bytes: &[u8]) -> Vec<Vec<u8>> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let body = bytes.strip_suffix(&[0u8]).unwrap_or(bytes);
    body.split(|b| *b == 0).map(<[u8]>::to_vec).collect()
}

/// The values of a TEXT answer (a RESULT's TEXT field, a TEXT attribute), decoded STRICTLY, as Python decodes them: the
/// core makes every such answer valid UTF-8 (capi/mojolearn_core.h THE CORE'S RULE FOR TEXT ANSWERS), so this adapter has
/// no replacement policy of its own (was from_utf8_lossy); bytes that are not UTF-8 would be the core's defect, refused
/// in words, never repaired.
fn result_texts(bytes: &[u8]) -> Result<Vec<String>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let body = bytes.strip_suffix(&[0u8]).unwrap_or(bytes);
    body.split(|b| *b == 0)
        .map(|s| {
            String::from_utf8(s.to_vec()).map_err(|_| {
                Error::adapter("RuntimeError", "mojolearn core: a TEXT answer is not UTF-8 (the core's rule)".to_string())
            })
        })
        .collect()
}

/// A TEXT field as an output: its texts ([`result_texts`]), or, when some are MISSING (the lone byte MOJOLEARN_TEXT_NA:
/// a missing category of an encoder's column of texts, a cell its inverse_transform names none for), a
/// [`FunctionOutput::List`] of them with [`FunctionOutput::None`] in those places. The strict decode of every other
/// answer finds none: nothing is searched.
fn texts_output(bytes: &[u8]) -> Result<FunctionOutput> {
    match result_texts(bytes) {
        Ok(texts) => Ok(FunctionOutput::Texts(texts)),
        Err(refusal) => {
            let body = bytes.strip_suffix(&[0u8]).unwrap_or(bytes);
            body.split(|b| *b == 0)
                .map(|s| match s {
                    [b] if i64::from(*b) == sys::MOJOLEARN_TEXT_NA => Some(FunctionOutput::None),
                    s => String::from_utf8(s.to_vec()).ok().map(FunctionOutput::Text),
                })
                .collect::<Option<Vec<FunctionOutput>>>()
                .map(FunctionOutput::List)
                .ok_or(refusal)
        }
    }
}

/// A rank-0 TEXT answer (decode's text) as ONE text: its bytes less the one NUL that ends it, a NUL inside kept (the
/// first of `result_texts`' values was cut at it).
fn result_text(bytes: &[u8]) -> Result<String> {
    let body = bytes.strip_suffix(&[0u8]).unwrap_or(bytes);
    String::from_utf8(body.to_vec())
        .map_err(|_| Error::adapter("RuntimeError", "mojolearn core: a TEXT answer is not UTF-8 (the core's rule)".to_string()))
}

fn empty_attribute(attribute: &CStr) -> Error {
    Error::adapter("ValueError", format!("attribute {} is empty", attribute.to_string_lossy()))
}

/// Frees states the core minted for this caller that no [`Estimator`] owns yet (a handle-valued attribute's states
/// when a step before their adoption refuses), each exactly once, pairwise with its family. No process lock
/// ("CONSTRUCTION and FREE ... may run on any thread at once"); a state nobody else has seen has no use lock. Error
/// path only: one free per state, never on a row.
fn free_states(handles: &[i64], families: &[i64]) {
    for (&h, &f) in handles.iter().zip(families) {
        if h > 0 {
            // SAFETY: a live handle of family `f` the core handed to this caller ("EVERY HANDLE IS A NEW STATE THE
            // CALLER OWNS: free each with mojolearn_member_free"), wrapped by no Estimator, so freed once, here.
            let _ = unsafe { sys::mojolearn_member_free(f, h) };
        }
    }
}

impl Drop for Estimator {
    fn drop(&mut self) {
        if self.state != 0 {
            let (family, state) = (self.family, self.state);
            self.state = 0;
            // SAFETY: a live handle of `family` owned by this value alone, freed exactly once (cleared above). The
            // status is not reported from a destructor: release() reports it. No process lock ("CONSTRUCTION and FREE
            // ... may run on any thread at once"); its use lock, as release() takes it.
            let _states = lock_states(self.shared.get(), &[]);
            let _ = unsafe { sys::mojolearn_member_free(family, state) };
        }
    }
}

// ---- lane adapters-thin (row 6): digest(value) of any structure as ONE TREE ----------------------------------------

/// THE VALUE GIVEN TO `digest` (Python's `digest(value)`): an array as itself, or any other value as ONE TREE, a
/// [`Value`] (None, a bool, an int, [`Value::BigInt`], a float, a text, [`Value::ByteString`], a list, a map,
/// [`Value::Record`], [`Value::Other`]) whose arrays are [`Value::ArrayItem`] nodes indexing `items` (borrowed views,
/// never copied). The core writes the structure text from the tree and hashes (core/runtime_digest_value.mojo).
/// (Deleted: DigestValue and this crate's structure encoder, digest_parts.)
#[derive(Clone, Debug)]
pub enum TreeArg<'a> {
    /// An array, sent as the function's array (float32 / float64 / int32 / int64; any other dtype, a bool array,
    /// goes as a tree of one ARRAY node).
    Array(ArrayRef<'a>),
    /// ONE TREE and the arrays its ARRAY nodes index.
    Tree(&'a Value, Vec<ArrayRef<'a>>),
}

impl<'a> TreeArg<'a> {
    /// A tree and the arrays its [`Value::ArrayItem`] nodes index, in index order.
    pub fn tree(value: &'a Value, items: Vec<ArrayRef<'a>>) -> TreeArg<'a> {
        TreeArg::Tree(value, items)
    }
}

impl<'a> From<ArrayRef<'a>> for TreeArg<'a> {
    fn from(a: ArrayRef<'a>) -> TreeArg<'a> {
        TreeArg::Array(a)
    }
}

/// (lane w669, task L2 (B)) A list of texts to digest: the [`PackedText`] as its TEXT array (the core's text digest,
/// the same 64 hex digits as Python's digest of the same list).
impl<'a> From<&'a PackedText> for TreeArg<'a> {
    fn from(t: &'a PackedText) -> TreeArg<'a> {
        TreeArg::Array(t.into())
    }
}

impl<'a> From<&'a Value> for TreeArg<'a> {
    fn from(v: &'a Value) -> TreeArg<'a> {
        TreeArg::Tree(v, Vec::new())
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
    /// lane w1325: what goes with it where a function takes an object that is one of its arrays ([`FunctionCall::run`])
    beside: Option<Beside<'a>>,
}

/// The object an array stands for, and which further arguments of a function go with it (the schema's "stands_for" with
/// "with": a control path's knots and its interpolation).
#[derive(Clone, Copy, Debug)]
struct Beside<'a> {
    held: &'a crate::objects::HeldFit<'a>,
    goes: &'static [crate::objects::Goes],
}

impl<'a> ArrayRef<'a> {
    /// This array, of the object that `held` is, with what goes with it.
    #[allow(dead_code)] // a target of the GENERATED objects: used when one states what goes with its array
    pub(crate) fn with_beside(self, held: &'a crate::objects::HeldFit<'a>, goes: &'static [crate::objects::Goes]) -> Self {
        ArrayRef { beside: Some(Beside { held, goes }), ..self }
    }

    /// THE ONE SHAPE READ of a borrowed array (lane thin8-g1: was three copies, in `new`, `of` and `bools`): `len`
    /// elements at `data` as a row-major array of `shape` and `dtype` (refused when `len` is not their product, or
    /// above rank 8).
    fn shaped<T>(data: &'a [T], shape: &[usize], dtype: i64) -> Result<Self> {
        if shape.len() > 8 {
            return Err(Error::adapter("ValueError", format!("an array has at most 8 axes; this one has {}", shape.len())));
        }
        let mut count = 1usize;
        let mut extents = [0i64; 8];
        for (slot, &e) in extents.iter_mut().zip(shape) {
            count = product(count, e)?;
            *slot = word(e, "an array's extent")?;
        }
        if count != data.len() {
            return Err(Error::adapter("ValueError", format!("{} elements are not an array of shape {shape:?}", data.len())));
        }
        // rank at most 8 (checked above): `as i64` is exact
        Ok(ArrayRef { data: data.as_ptr().cast::<c_void>(), rank: shape.len() as i64, shape: extents, dtype, _borrow: PhantomData, beside: None })
    }

    /// A row-major array of the given extents (refused when `data` does not hold their product, or above rank 8).
    pub fn new<T: Element>(data: &'a [T], shape: &[usize]) -> Result<Self> {
        ArrayRef::shaped(data, shape, T::DTYPE)
    }

    /// ABI 11: a row-major array of any FUNCTION element type ([`ArrayElement`]: the four [`Element`]s, `u8`, `u32`,
    /// `i8`, complex64 / complex128 as `[f32; 2]` / `[f64; 2]` pairs and bfloat16 as [`Bf16`]), borrowed (no copy). A
    /// function that does not take the type refuses it in the core's words.
    pub fn of<T: ArrayElement>(data: &'a [T], shape: &[usize]) -> Result<Self> {
        ArrayRef::shaped(data, shape, T::ARRAY_DTYPE)
    }

    /// A row-major BOOL array, borrowed: a Rust `bool` is one byte 0 or 1, DESCRIBED at the call (ABI 14, lane
    /// adapters2; WIRE_MOVE_CONTRACT.md A5: MOJOLEARN_DTYPE_BOOL in a mojolearn_strided, `described`), never copied.
    pub fn bools(data: &'a [bool], shape: &[usize]) -> Result<Self> {
        ArrayRef::shaped(data, shape, sys::MOJOLEARN_DTYPE_BOOL)
    }

    /// The pointer and dtype word a call passes for this array: its own for a dtype the core takes by pointer; for a
    /// BOOL array (a dtype only the strided descriptor carries) ONE mojolearn_strided pushed into `descs` (whose
    /// capacity the caller reserved for every array of the call, so no pointer into it moves), with
    /// MOJOLEARN_LAYOUT_STRIDED. Layout only: the descriptor states the caller's own row-major bytes.
    fn word_for(&self, descs: &mut Vec<sys::mojolearn_strided>) -> (*const c_void, i64) {
        if self.dtype != sys::MOJOLEARN_DTYPE_BOOL {
            return (self.data, self.dtype);
        }
        descs.push(self.described());
        let d = descs.last().map_or(ptr::null(), |d| ptr::addr_of!(*d).cast::<c_void>());
        (d, sys::MOJOLEARN_LAYOUT_STRIDED)
    }

    /// This array's row-major descriptor ([`describe`]): its own bytes, extents and BYTE strides, its dtype word as it
    /// is. Layout only.
    fn described(&self) -> sys::mojolearn_strided {
        describe(self.data, self.dtype, &self.shape[..(self.rank as usize).min(8)], None, 0)
    }

    // (Deleted, lane w682b: `ArrayRef::inout`, a mutable borrow turned into the shared `ArrayRef` that every array
    // argument takes, so an argument the core writes also took a read-only slice, and the core wrote through a
    // pointer derived from a shared borrow. An array the core writes is an [`ArrayMut`] now, and every such argument
    // takes only that type.)

    /// ABI 11: datetimes as int64 nanoseconds ([`DateTimes`], converted once), a vector of their count.
    pub fn datetimes(d: &'a DateTimes) -> Self {
        let mut shape = [0i64; 8];
        shape[0] = d.ns.len() as i64;
        ArrayRef { data: d.ns.as_ptr().cast::<c_void>(), rank: 1, shape, dtype: sys::MOJOLEARN_DTYPE_DATETIME_NS, _borrow: PhantomData, beside: None }
    }
}

/// An array the core WRITES (lane w682b): a function's in-place array (`nn.init`'s tensor, `clip_grad_norm_`'s
/// gradients, an `out=` array), an optimizer's parameters and an admit method's in-place gradients. It is made only
/// from storage borrowed MUTABLY for 'a (`&mut [T]`, `&mut Vec<T>`, `&mut Matrix<T>`, a [`MatrixViewMut`],
/// [`NdArray::as_array_mut`]), and it carries the mutable borrow's own pointer, so nothing else reads or writes that
/// storage while the view lives. Every argument the core writes takes this type: a shared borrow given there is a
/// compile error, never a write through a read-only reference. It is not `Clone` or `Copy`: one writer per borrow.
/// Nothing is copied.
#[derive(Debug)]
pub struct ArrayMut<'a> {
    array: ArrayRef<'a>,
    _borrow: PhantomData<&'a mut [u8]>,
}

impl<'a> ArrayMut<'a> {
    /// The one constructor: the shape read by [`ArrayRef`]'s own rule (`shaped`), the pointer taken from the mutable
    /// borrow after it.
    fn of_mut<T>(data: &'a mut [T], shape: &[usize], dtype: i64) -> Result<Self> {
        let (rank, extents, dtype) = {
            let r = ArrayRef::shaped(&*data, shape, dtype)?;
            (r.rank, r.shape, r.dtype)
        };
        let array = ArrayRef { data: data.as_mut_ptr().cast::<c_void>().cast_const(), rank, shape: extents, dtype, _borrow: PhantomData, beside: None };
        Ok(ArrayMut { array, _borrow: PhantomData })
    }

    /// A row-major array of the given extents, borrowed mutably (refused when `data` does not hold their product, or
    /// above rank 8).
    pub fn new<T: Element>(data: &'a mut [T], shape: &[usize]) -> Result<Self> {
        ArrayMut::of_mut(data, shape, T::DTYPE)
    }

    /// A row-major array of any FUNCTION element type ([`ArrayElement`]: complex pairs for an fft `out=`, ...),
    /// borrowed mutably. A function that does not take the type refuses it in the core's words.
    pub fn of<T: ArrayElement>(data: &'a mut [T], shape: &[usize]) -> Result<Self> {
        ArrayMut::of_mut(data, shape, T::ARRAY_DTYPE)
    }

    /// The array as the call passes it (the same pointer). For the generated wrappers, which take an `ArrayMut`
    /// wherever the core writes.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has an array the core writes
    pub(crate) fn array(&self) -> ArrayRef<'a> {
        self.array
    }
}

impl<'a, T: Element> From<&'a mut [T]> for ArrayMut<'a> {
    /// A vector of the slice's length.
    fn from(v: &'a mut [T]) -> ArrayMut<'a> {
        let mut shape = [0i64; 8];
        shape[0] = v.len() as i64;
        let array = ArrayRef { data: v.as_mut_ptr().cast::<c_void>().cast_const(), rank: 1, shape, dtype: T::DTYPE, _borrow: PhantomData, beside: None };
        ArrayMut { array, _borrow: PhantomData }
    }
}

impl<'a, T: Element> From<&'a mut Vec<T>> for ArrayMut<'a> {
    fn from(v: &'a mut Vec<T>) -> ArrayMut<'a> {
        v.as_mut_slice().into()
    }
}

impl<'a, T: Element> From<MatrixViewMut<'a, T>> for ArrayMut<'a> {
    /// A rank-2 array in the view's layout (a column-major one is written in that order).
    fn from(m: MatrixViewMut<'a, T>) -> ArrayMut<'a> {
        let MatrixViewMut { data, rows, cols, layout } = m;
        let mut shape = [0i64; 8];
        shape[0] = rows as i64;
        shape[1] = cols as i64;
        let array = ArrayRef { data: data.as_mut_ptr().cast::<c_void>().cast_const(), rank: 2, shape, dtype: T::DTYPE | layout_bit(layout), _borrow: PhantomData, beside: None };
        ArrayMut { array, _borrow: PhantomData }
    }
}

impl<'a, T: Element> From<&'a mut Matrix<T>> for ArrayMut<'a> {
    /// The owned matrix, rows x cols row-major.
    fn from(m: &'a mut Matrix<T>) -> ArrayMut<'a> {
        let mut shape = [0i64; 8];
        shape[0] = m.rows as i64;
        shape[1] = m.cols as i64;
        let array = ArrayRef { data: m.data.as_mut_ptr().cast::<c_void>().cast_const(), rank: 2, shape, dtype: T::DTYPE, _borrow: PhantomData, beside: None };
        ArrayMut { array, _borrow: PhantomData }
    }
}

// (Deleted, audit w682d: `From<ArrayMut> for ArrayRef`, which made a written array into the shared `ArrayRef` that
// `call_function` by path took for every array: the call could not tell it from a shared slice, so a read-only slice
// given there for an array the core writes was written through. The call by path takes a [`FunctionArray`] now.)

/// One array of [`call_function`] (the call by path, audit w682d): read by the core ([`FunctionArray::Read`], a shared
/// borrow) or WRITTEN by it ([`FunctionArray::Write`], an [`ArrayMut`]: a mutable borrow). The call refuses, before
/// it reaches the core, a `Read` array where the function writes that array (the generated table of the manifest's
/// in-place arrays, `functions.rs` `WRITTEN_ARRAYS`), so a shared slice is never written through, as the generated
/// wrappers refuse it at compile time. `From` an [`ArrayRef`] and an [`ArrayMut`]: `("x", a.into())`.
#[derive(Debug)]
pub enum FunctionArray<'a> {
    /// An array the call reads (a shared borrow).
    Read(ArrayRef<'a>),
    /// An array the call writes in place (a mutable borrow).
    Write(ArrayMut<'a>),
}

impl<'a> From<ArrayRef<'a>> for FunctionArray<'a> {
    fn from(a: ArrayRef<'a>) -> FunctionArray<'a> {
        FunctionArray::Read(a)
    }
}

impl<'a> From<ArrayMut<'a>> for FunctionArray<'a> {
    fn from(a: ArrayMut<'a>) -> FunctionArray<'a> {
        FunctionArray::Write(a)
    }
}

/// One bfloat16 element as its raw 16 bits (MOJOLEARN_DTYPE_BF16; lane thin8-g1: an [`ArrayRef`] of them, as Go's
/// BFloat16 and C++'s raw words, so a BF16 array reaches the core as given).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(pub u16);

/// One IEEE float16 element as its raw 16 bits (MOJOLEARN_DTYPE_F16; lane w10-glcm: an [`ArrayRef`] of them reaches a
/// function that takes float16, `models.safetensors.widen_f16`'s bits, as given). Rust has no stable `f16`: the crate
/// carries the bits and never computes on them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct F16(pub u16);

/// lane thin8-g1 (mrun-g1 SKIPPED: a method's X, y and sample_weight took f32 / f64 / i32 / i64 only): an array of ANY
/// element type the core takes ([`ArrayRef`]: u8, u32, i8, complex, [`Bf16`], bool, datetimes, the four reals) given as
/// a method's X, y or sample_weight, DESCRIBED once (one row-major mojolearn_strided over the caller's own elements,
/// MOJOLEARN_LAYOUT_STRIDED, any rank): the core reads it as it is and converts once or refuses the dtype in its words.
/// The descriptor is held HERE (stable storage) and `View::from(&described)` borrows it for the call. Nothing copied.
pub struct Described<'a> {
    desc: sys::mojolearn_strided,
    rows: i64,
    cols: i64,
    _borrow: PhantomData<&'a [u8]>,
}

impl<'a> Described<'a> {
    /// The array described (rows its first extent, cols the product of the rest; a rank-0 value one row).
    pub fn new(a: ArrayRef<'a>) -> Described<'a> {
        let r = (a.rank as usize).min(8);
        let rows = if r == 0 { 1 } else { a.shape[0] };
        let cols = a.shape[1.min(r)..r].iter().product::<i64>();
        Described { desc: a.described(), rows, cols, _borrow: PhantomData }
    }
}

impl<'b, 'a: 'b> From<&'b Described<'a>> for View<'b> {
    /// The descriptor where X, y or the weights go: dtype word MOJOLEARN_LAYOUT_STRIDED (the descriptor says the rank).
    fn from(s: &'b Described<'a>) -> View<'b> {
        View {
            data: ptr::addr_of!(s.desc).cast::<c_void>(),
            rows: s.rows,
            cols: s.cols,
            dtype: sys::MOJOLEARN_LAYOUT_STRIDED,
            steps: 0,
            matrix: false,
            _borrow: PhantomData,
        }
    }
}

// (Deleted, lane w691, ABI 17: `Dlpack`, the tensor DESCRIBED by the deleted mojolearn_dlpack_describe, a second way in
// beside [`DlpackTensor`]'s direct form, which every array argument, a function's included, now takes.)

/// The DLPack tensor's deleter, called once by the core (mojolearn_dlpack_free).
///
/// # Safety
/// `managed` must be a live managed tensor no call reads any more; it is invalid afterwards.
pub unsafe fn dlpack_free(managed: *mut c_void, versioned: bool) {
    let flags = if versioned { sys::MOJOLEARN_DLPACK_VERSIONED } else { 0 };
    // SAFETY: the caller's contract above
    unsafe {
        sys::mojolearn_dlpack_free(managed, flags);
    }
}

/// lane w687 (task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; ABI 17): THE OWNER OF ONE DLPACK
/// MANAGED TENSOR, in both directions.
/// - IN: wrap a producer's export (a `*mut DLManagedTensor` from dlpark, tch's `Tensor::to_dlpack` where available,
///   or any C producer; no crate is a dependency here: the raw pointer is the interface) with
///   [`DlpackTensor::from_raw`], and pass [`DlpackTensor::as_array`] where an estimator's or model's array goes (a
///   Program's `run_torch` / `run` on CUDA / ROCm tensors, X, y, sample_weight, a function's array): the tensor ITSELF
///   (the direct form, MOJOLEARN_LAYOUT_DLPACK), described by the core at the call's entry and refused there in its
///   words when it cannot be read (lane w691: a function's sizing call reads it too). [`DlpackTensor::as_output`] marks
///   a caller's own output of a run (MOJOLEARN_ARRAY_INOUT). [`DlpackTensor::lend`] makes one over a host array.
/// - OUT: a run's device output (`output0`, ...) taken with [`Outputs::take_dlpack`]: the core's export (kDLCUDA /
///   kDLROCM, no copy).
/// - Drop calls `mojolearn_dlpack_free` (the producer's deleter) EXACTLY ONCE; the core never calls it.
///   [`DlpackTensor::into_raw`] hands the pointer to a consumer (DLPack's consume-once rule: the consumer then calls
///   the deleter) and disarms the drop.
/// SYNCHRONIZATION: give the run the producer's stream (its `stream` keyword, a CUstream / hipStream_t as an integer:
/// the core waits on it), or synchronize your framework first and give 0. Nothing here waits or polls.
///
/// The lifetime `'a` is the memory the tensor points into: `'static` for a producer's export ([`from_raw`], a run's
/// device output), the borrowed array's for a lent tensor ([`lend`]), so a lent tensor cannot outlive its array (lane
/// w691a: was an `unsafe fn` whose contract said so).
///
/// [`from_raw`]: DlpackTensor::from_raw
/// [`lend`]: DlpackTensor::lend
#[derive(Debug)]
pub struct DlpackTensor<'a> {
    managed: *mut c_void,
    versioned: bool,
    _memory: PhantomData<&'a [u8]>,
}

// SAFETY: DLPack lets a managed tensor's deleter run on any thread, and the core's own exports say so (header "DLPACK
// AND THE ARROW C DATA INTERFACE": "Every deleter / release may run on any thread"); the owner holds only the pointer
// (a lent tensor's memory is a shared borrow, `&'a [u8]`, which is Send and Sync).
unsafe impl Send for DlpackTensor<'_> {}
// SAFETY: shared references only read the pointer and flags.
unsafe impl Sync for DlpackTensor<'_> {}

impl DlpackTensor<'static> {
    /// Owns `managed` (a `DLManagedTensor *`; with `versioned` a `DLManagedTensorVersioned *`).
    ///
    /// # Safety
    /// `managed` must be a live managed tensor that nothing else frees: this owner calls its deleter once. Its memory
    /// is the producer's (it lives until the deleter runs).
    pub unsafe fn from_raw(managed: *mut c_void, versioned: bool) -> DlpackTensor<'static> {
        DlpackTensor { managed, versioned, _memory: PhantomData }
    }
}

impl<'a> DlpackTensor<'a> {
    /// lane w691 (ABI 17; header "DLPACK AND THE ARROW C DATA INTERFACE", OUT): A CPU DLPACK TENSOR over `array`'s
    /// own memory (kDLCPU, explicit element strides), made by the CORE (mojolearn_dlpack_lend: no copy, the tensor's
    /// layout written by the core, never here), owned by the answer: its drop calls the deleter EXACTLY ONCE, which
    /// ends the core's export. Refused in the core's words: TEXT, date-time and 4-byte logical arrays. For tests and
    /// interchange: give it where an array goes with [`DlpackTensor::as_array`]. The tensor borrows the array's
    /// memory for `'a` (lane w691a: a safe fn; the borrow checker keeps the array alive, no release callback is needed)
    /// and is a read view of a shared borrow: it is lent read-only, so the core refuses it where a call writes it
    /// ([`DlpackTensor::as_output`], [`DlpackTensor::as_array_mut`]).
    pub fn lend(array: &ArrayRef<'a>, versioned: bool) -> Result<DlpackTensor<'a>> {
        let d = if array.dtype & sys::MOJOLEARN_LAYOUT_STRIDED != 0 {
            // SAFETY: a STRIDED word's data pointer is the mojolearn_strided descriptor the ArrayRef borrows
            unsafe { *(array.data.cast::<sys::mojolearn_strided>()) }
        } else {
            array.described()
        };
        // (lane w701a: READ_ONLY for a 0.x tensor too: the core keeps the mark, so no check here)
        let flags = sys::MOJOLEARN_DLPACK_READ_ONLY | if versioned { sys::MOJOLEARN_DLPACK_VERSIONED } else { 0 };
        let mut managed: i64 = 0;
        // SAFETY: `d` is ours for the call (the core copies the layout); the core writes one word at `managed`; no
        // release callback (NULL), so nothing is called back; the data stays borrowed for 'a (the answer's lifetime)
        check("mojolearn_dlpack_lend", unsafe {
            sys::mojolearn_dlpack_lend(&d, flags, ptr::null_mut(), ptr::null_mut(), &mut managed)
        })?;
        Ok(DlpackTensor { managed: managed as usize as *mut c_void, versioned, _memory: PhantomData })
    }

    /// The managed tensor (still owned here).
    pub fn as_ptr(&self) -> *mut c_void {
        self.managed
    }

    /// Whether it is a `DLManagedTensorVersioned`.
    pub fn versioned(&self) -> bool {
        self.versioned
    }

    /// Hands the tensor to a DLPack consumer (it calls the deleter) and disarms this owner.
    pub fn into_raw(self) -> *mut c_void {
        let managed = self.managed;
        std::mem::forget(self);
        managed
    }

    fn word(&self) -> i64 {
        sys::MOJOLEARN_LAYOUT_DLPACK | if self.versioned { sys::MOJOLEARN_DLPACK_VERSIONED } else { 0 }
    }

    /// The tensor where an estimator's or model's array goes (the direct form; rank and shape unread: the core
    /// describes the tensor). Borrowed for the call.
    pub fn as_array(&self) -> ArrayRef<'_> {
        ArrayRef { data: self.managed.cast_const(), rank: 0, shape: [0; 8], dtype: self.word(), _borrow: PhantomData, beside: None }
    }

    /// The tensor as a run's own output the core writes (MOJOLEARN_ARRAY_INOUT), given after the inputs, one per
    /// program output in order (io_layout's `outputs` rows size them). Borrowed mutably for the call. A read-only
    /// tensor, a lent one ([`DlpackTensor::lend`]) included, is refused in the core's words.
    pub fn as_output(&mut self) -> ArrayRef<'_> {
        let dtype = self.word() | sys::MOJOLEARN_ARRAY_INOUT;
        ArrayRef { data: self.managed.cast_const(), rank: 0, shape: [0; 8], dtype, _borrow: PhantomData, beside: None }
    }

    /// The tensor where a function WRITES an array in place (`nn.init`'s tensor, `clip_grad_norm_`'s gradients, an
    /// `out=`) or an optimizer steps it (lane w701): an [`ArrayMut`] over the tensor in the direct form, borrowed
    /// mutably for the call. A CUDA / ROCm tensor is written on the device by a function that fills it (`nn.init`;
    /// synchronize the producer first). The core refuses in its words a read-only tensor, a lent one
    /// ([`DlpackTensor::lend`]) included, and a device tensor given to a function that writes host arrays.
    pub fn as_array_mut(&mut self) -> ArrayMut<'_> {
        ArrayMut { array: self.as_array(), _borrow: PhantomData }
    }
}

impl<'b> From<&'b DlpackTensor<'_>> for View<'b> {
    /// lane w687 (L4): the tensor where X, y or the weights go, in the direct form (the core describes it; the rows and
    /// columns words are not read for it).
    fn from(t: &'b DlpackTensor<'_>) -> View<'b> {
        View { data: t.managed.cast_const(), rows: 1, cols: 1, dtype: t.word(), steps: 0, matrix: false, _borrow: PhantomData }
    }
}

impl Drop for DlpackTensor<'_> {
    fn drop(&mut self) {
        if !self.managed.is_null() {
            // SAFETY: the owner's tensor, freed once (from_raw's contract); into_raw forgets self instead
            unsafe { dlpack_free(self.managed, self.versioned) };
        }
    }
}

/// lane w687 (L4): a RESULT field that lives on the device, as an [`Outputs`] entry ([`FunctionOutput::Device`]): the
/// core's DLPack export, shared by clones of the Outputs and taken once ([`Outputs::take_dlpack`]); freed with its last
/// share when never taken.
#[derive(Clone)]
pub struct DeviceOutput(Arc<Mutex<Option<DlpackTensor<'static>>>>);

impl DeviceOutput {
    /// The export, moved out (None when taken already).
    pub fn take(&self) -> Option<DlpackTensor<'static>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

impl PartialEq for DeviceOutput {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for DeviceOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceOutput")
    }
}

/// An Arrow C data interface array and its schema released once each (mojolearn_arrow_release; a released struct's
/// release is NULL, so a second call does nothing).
///
/// # Safety
/// `array` / `schema` must each be NULL or a struct of the Arrow C data interface no call reads any more.
pub unsafe fn arrow_release(array: *mut c_void, schema: *mut c_void) {
    // SAFETY: the caller's contract above
    unsafe {
        sys::mojolearn_arrow_release(array, schema);
    }
}

mod sealed_array {
    pub trait Sealed {}
    impl Sealed for super::Bf16 {}
    impl Sealed for super::F16 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
    impl Sealed for i8 {}
    impl Sealed for [f32; 2] {}
    impl Sealed for [f64; 2] {}
}

/// An element type of a FUNCTION's array (ABI 11): the model elements, `u8` (U8), `u32` (U32), `i8` (I8), `[f32; 2]`
/// (C64: re, im) and `[f64; 2]` (C128).
pub trait ArrayElement: Copy + fmt::Debug + Send + Sync + sealed_array::Sealed + 'static {
    /// Its `MOJOLEARN_DTYPE_*` word.
    const ARRAY_DTYPE: i64;
}

impl ArrayElement for f32 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_F32;
}
impl ArrayElement for f64 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_F64;
}
impl ArrayElement for i32 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_I32;
}
impl ArrayElement for i64 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_I64;
}
impl ArrayElement for u8 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_U8;
}
impl ArrayElement for u32 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_U32;
}
impl ArrayElement for i8 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_I8;
}
impl ArrayElement for [f32; 2] {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_C64;
}
impl ArrayElement for [f64; 2] {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_C128;
}
impl ArrayElement for Bf16 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_BF16;
}
impl ArrayElement for F16 {
    const ARRAY_DTYPE: i64 = sys::MOJOLEARN_DTYPE_F16;
}

/// DATETIMES (ABI 11: a datetime X of a method whose X is "given", Prophet's ds; a function's datetime array): the
/// time points converted ONCE into int64 nanoseconds since the Unix epoch (MOJOLEARN_DTYPE_DATETIME_NS), owned here and
/// borrowed by each call (`View::from(&datetimes)`, [`ArrayRef::datetimes`]). An `i64` slice is never read as
/// nanoseconds: only this form passes datetimes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DateTimes {
    ns: Vec<i64>,
}

impl DateTimes {
    /// From system times (a time before the epoch is negative; one out of int64 nanoseconds is refused).
    pub fn new(times: &[std::time::SystemTime]) -> Result<DateTimes> {
        let mut ns = Vec::with_capacity(times.len());
        for t in times {
            let v = match t.duration_since(std::time::UNIX_EPOCH) {
                Ok(d) => i64::try_from(d.as_nanos()).ok(),
                Err(e) => i64::try_from(e.duration().as_nanos()).ok().map(|n| -n),
            };
            ns.push(v.ok_or_else(|| Error::adapter("OverflowError", "a datetime out of int64 nanoseconds"))?);
        }
        Ok(DateTimes { ns })
    }

    /// From int64 nanoseconds since the Unix epoch, as given (stated as datetimes).
    pub fn from_nanoseconds(ns: Vec<i64>) -> DateTimes {
        DateTimes { ns }
    }

    /// The number of time points.
    pub fn len(&self) -> usize {
        self.ns.len()
    }

    /// The time points as int64 nanoseconds since the Unix epoch (lane forms-a: a datetimes parameter read back).
    pub fn nanoseconds(&self) -> &[i64] {
        &self.ns
    }

    /// True when there are none.
    pub fn is_empty(&self) -> bool {
        self.ns.is_empty()
    }
}

impl<'a> From<&'a DateTimes> for View<'a> {
    /// A column of datetimes (rows x 1) as X of a method whose X is "given".
    fn from(d: &'a DateTimes) -> View<'a> {
        View {
            // a GIVEN X, empty included: a slice's pointer is never NULL (NULL is View::none, an absent X), so an empty
            // column is refused as empty, never taken as absent (was or_null here and in View::complex64)
            data: d.ns.as_ptr().cast::<c_void>(),
            rows: d.ns.len() as i64,
            cols: 1,
            dtype: sys::MOJOLEARN_DTYPE_DATETIME_NS,
            steps: 0,
            matrix: false,
            _borrow: PhantomData,
        }
    }
}

impl<'a> View<'a> {
    /// ABI 11: a complex64 matrix (`[re, im]` pairs, row-major, rows x cols) as X of a method whose X is "C64"
    /// (borrowed, no copy).
    pub fn complex64(data: &'a [[f32; 2]], rows: usize, cols: usize) -> Result<View<'a>> {
        shape_check(data.len(), rows, cols, "View::complex64")?;
        Ok(View {
            data: data.as_ptr().cast::<c_void>(),
            rows: word(rows, "X's rows")?,
            cols: word(cols, "X's columns")?,
            dtype: sys::MOJOLEARN_DTYPE_C64,
            steps: 0,
            matrix: false,
            _borrow: PhantomData,
        })
    }
}

impl<'a, T: Element> From<&'a [T]> for ArrayRef<'a> {
    fn from(v: &'a [T]) -> ArrayRef<'a> {
        let mut shape = [0i64; 8];
        shape[0] = v.len() as i64;
        ArrayRef { data: v.as_ptr().cast::<c_void>(), rank: 1, shape, dtype: T::DTYPE, _borrow: PhantomData, beside: None }
    }
}

impl<'a, T: Element> From<&'a Vec<T>> for ArrayRef<'a> {
    fn from(v: &'a Vec<T>) -> ArrayRef<'a> {
        v.as_slice().into()
    }
}

/// (lane w669, task L2 (A)) A list of texts where an array goes (`SingleCellData::set`'s `data` or `categories`: a
/// text column): the [`PackedText`]'s one buffer as a TEXT array of its extents (capi/mojolearn_core.h "THE LABELS
/// RULE"), borrowed for the call; nothing is copied here (the packing was the one copy) and the core copies it once
/// into its container.
impl<'a> From<&'a PackedText> for ArrayRef<'a> {
    fn from(t: &'a PackedText) -> ArrayRef<'a> {
        let mut shape = [0i64; 8];
        let (rank, rows, cols) = t.extents();
        shape[0] = rows;
        shape[1] = if rank == 2 { cols } else { 0 };
        ArrayRef { data: t.described(), rank, shape, dtype: TEXT_DESCRIBED, _borrow: PhantomData, beside: None }
    }
}

impl<'a, T: Element> From<MatrixView<'a, T>> for ArrayRef<'a> {
    fn from(m: MatrixView<'a, T>) -> ArrayRef<'a> {
        let mut shape = [0i64; 8];
        shape[0] = m.rows as i64;
        shape[1] = m.cols as i64;
        ArrayRef { data: m.data.as_ptr().cast::<c_void>(), rank: 2, shape, dtype: T::DTYPE | layout_bit(m.layout), _borrow: PhantomData, beside: None }
    }
}

impl<'a, T: Element> From<&'a Matrix<T>> for ArrayRef<'a> {
    fn from(m: &'a Matrix<T>) -> ArrayRef<'a> {
        m.view().into()
    }
}

// (lane w687: a second, identical `impl From<&PackedText> for ArrayRef` stood here (a conflicting implementation, a
// compile error): deleted; the one above serves a metric's y_true / y_pred on str labels, header ABI 10 decision (c).)

impl<'b, 'a: 'b> From<&'b SparseMatrix<'a>> for ArrayRef<'b> {
    /// A sparse array of a function (header, ABI 10: "array_dtypes[i] MOJOLEARN_LAYOUT_SPARSE, ranks[i] 2").
    fn from(s: &'b SparseMatrix<'a>) -> ArrayRef<'b> {
        let mut shape = [0i64; 8];
        shape[0] = s.desc.rows;
        shape[1] = s.desc.cols;
        ArrayRef { data: s.descriptor(), rank: 2, shape, dtype: sys::MOJOLEARN_LAYOUT_SPARSE, _borrow: PhantomData, beside: None }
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

/// lane wire-gen2 (C60 "output" "same" / "csr"): a method's answer for a sparse X in CSR form. `indptr` / `indices`
/// `None`: the X's own structure (the result shares it); `data` the stored values in that structure's order.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseOutput {
    /// Rows of the answer.
    pub rows: usize,
    /// Columns of the answer.
    pub cols: usize,
    /// Row offsets (rows + 1), or `None`: X's.
    pub indptr: Option<Vec<i64>>,
    /// Column of each stored value, or `None`: X's.
    pub indices: Option<Vec<i64>>,
    /// The stored values.
    pub data: Vec<f64>,
    /// The warnings the call raised, in Python's order and words.
    pub warnings: Vec<Warning>,
}

/// An array output: its extents (row-major) and elements.
#[derive(Clone, Debug, PartialEq)]
pub struct NdArray {
    shape: Vec<usize>,
    data: ArrayData,
    /// Its element's MOJOLEARN_DTYPE_* word as the core gave it (ABI 11: U32, I8, C64, C128 and the half floats are
    /// held as bytes in [`ArrayData::U8`]; DATETIME_NS as int64 nanoseconds in [`ArrayData::I64`]).
    dtype: i64,
    /// lane w20-forms: a DATETIME / TIMEDELTA field's unit word (its RESULT directory's word 14: low 8 bits numpy's
    /// unit number, the bits above the ticks' count of it); -1 for any other dtype.
    unit: i64,
}

/// Decodes `bytes` (native order) as elements of N bytes each, one copy.
fn decode<const N: usize, T>(bytes: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.chunks_exact(N).map(|c| f(c.try_into().unwrap_or([0u8; N]))).collect()
}

impl NdArray {
    /// Its extents.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Its element's `MOJOLEARN_DTYPE_*` word (`mojolearn_sys::MOJOLEARN_DTYPE_C64`, ...).
    pub fn dtype(&self) -> i64 {
        self.dtype
    }

    /// lane w779: the first element of an integer array (an output of one integer: a spline's degree).
    pub(crate) fn first_i64(&self) -> Option<i64> {
        match &self.data {
            ArrayData::I64(v) => v.first().copied(),
            ArrayData::I32(v) => v.first().map(|k| i64::from(*k)),
            _ => None,
        }
    }

    /// A complex64 array (dtype C64) as `[re, im]` pairs of f32 (one copy); None for another dtype.
    pub fn complex64(&self) -> Option<Vec<[f32; 2]>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_C64) => Some(decode::<8, _>(b, |w| {
                let (re, im) = w.split_at(4);
                [f32::from_ne_bytes(re.try_into().unwrap_or([0; 4])), f32::from_ne_bytes(im.try_into().unwrap_or([0; 4]))]
            })),
            _ => None,
        }
    }

    /// A complex128 array (dtype C128) as `[re, im]` pairs of f64 (one copy); None for another dtype.
    pub fn complex128(&self) -> Option<Vec<[f64; 2]>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_C128) => Some(decode::<16, _>(b, |w| {
                let (re, im) = w.split_at(8);
                [f64::from_ne_bytes(re.try_into().unwrap_or([0; 8])), f64::from_ne_bytes(im.try_into().unwrap_or([0; 8]))]
            })),
            _ => None,
        }
    }

    /// A uint32 array (dtype U32) as u32 (one copy); None for another dtype.
    pub fn u32s(&self) -> Option<Vec<u32>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_U32) => Some(decode::<4, _>(b, u32::from_ne_bytes)),
            _ => None,
        }
    }

    /// An int8 array (dtype I8) as i8 (one copy); None for another dtype.
    pub fn i8s(&self) -> Option<Vec<i8>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_I8) => Some(decode::<1, _>(b, i8::from_ne_bytes)),
            _ => None,
        }
    }

    /// An int16 array (dtype I16) as i16 (one copy); None for another dtype.
    pub fn i16s(&self) -> Option<Vec<i16>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_I16) => Some(decode::<2, _>(b, i16::from_ne_bytes)),
            _ => None,
        }
    }

    /// A uint16 array (dtype U16) as u16 (one copy); None for another dtype.
    pub fn u16s(&self) -> Option<Vec<u16>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_U16) => Some(decode::<2, _>(b, u16::from_ne_bytes)),
            _ => None,
        }
    }

    /// A uint64 array (dtype U64) as u64 (one copy); None for another dtype.
    pub fn u64s(&self) -> Option<Vec<u64>> {
        match (&self.data, self.dtype) {
            (ArrayData::U8(b), sys::MOJOLEARN_DTYPE_U64) => Some(decode::<8, _>(b, u64::from_ne_bytes)),
            _ => None,
        }
    }

    /// A DATETIME / TIMEDELTA array's unit word (low 8 bits numpy's unit number, the bits above the ticks' count of
    /// it: 10 ms ticks are `8 | 10 << 8`); its ticks are [`ArrayData::I64`]. -1 for any other dtype.
    pub fn unit(&self) -> i64 {
        self.unit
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
    /// Texts (a TEXT field: get_feature_names_out's names).
    Texts(Vec<String>),
    /// One text (adapters3, wire6 W6-3: a TEXT field the core declares of rank 0, Sequential.layers' layer name).
    Text(String),
    /// lane adapters-thin (THE CORE FORMS, the one nested reader): a LIST the core nested ("@nesting": a list form's
    /// arrays, a split output's parts, a list output's items, a container's items in their types, its rows).
    List(Vec<FunctionOutput>),
    /// A TUPLE the core nested (a tuple container, a row of one).
    Tuple(Vec<FunctionOutput>),
    /// A MAPPING the core nested (dotted names: a nested_result method's dict of dicts), its items by key in order.
    Map(Outputs),
    /// A sparse matrix (MOJOLEARN_RESULT_FORM_CSR: a csr container attribute).
    Sparse(SparseOutput),
    /// Python's None inside a nested value (a None item keeps its place).
    None,
    /// A flag, Python's bool: a scalar output the core answers dtype MOJOLEARN_DTYPE_BOOL (thin6-core M3). (Deleted,
    /// lane thin6-g1: `Items` / `Rows`, a function output's container the adapter presented: the core nests it, read as
    /// [`FunctionOutput::List`] / [`FunctionOutput::Tuple`], thin6-core M1.)
    Bool(bool),
    /// lane forms-a round 2 (`state_family` / `handle_family`): NEW fitted states the caller owns (cross_validate's
    /// estimators, check_cv's splitter), taken as estimators by [`Outputs::take_estimators`]; freed when dropped untaken.
    States(StateHandles),
    /// lane forms-a round 2 (`given_param`): the handle answered is the one the caller gave as this parameter: its own
    /// object (nothing new is owned).
    Given(String),
    /// lane adopt-rust-mojo (B4 / B1): an estimator a parameter holds (a MOJOLEARN_DTYPE_ESTIMATOR field of
    /// [`Estimator::get_params`] / [`Estimator::present`]: the handle GIVEN, never a new state), as the [`StateRef`]
    /// this estimator was given (its use lock held by every call that passes it on), nothing owned.
    Estimator(StateRef),
    /// lane w687 (L4; ABI 17): a field on the device (a Program's run on CUDA / ROCm tensors given no output arrays),
    /// the core's DLPack export of it; take it with [`Outputs::take_dlpack`].
    Device(DeviceOutput),
}

/// NEW state handles a function answered (lane forms-a round 2): (family, handle) pairs, a 0 handle Python's None.
/// Shared by clones of the Outputs; each state is freed once, by [`Outputs::take_estimators`] (which owns it in an
/// Estimator) or when the last share is dropped.
#[derive(Clone)]
pub struct StateHandles(Arc<HeldStates>);

/// The list a [`StateHandles`] shares: dropped once, with its last share, freeing every state not taken.
struct HeldStates(Mutex<Vec<(i64, i64)>>);

impl Drop for HeldStates {
    fn drop(&mut self) {
        let pairs = std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner));
        let (families, handles): (Vec<i64>, Vec<i64>) = pairs.into_iter().filter(|p| p.1 != 0).unzip();
        free_states(&handles, &families);
    }
}

impl StateHandles {
    fn new(pairs: Vec<(i64, i64)>) -> StateHandles {
        StateHandles(Arc::new(HeldStates(Mutex::new(pairs))))
    }

    /// The handles still held (taken ones are gone).
    pub fn len(&self) -> usize {
        self.0 .0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    /// True when none is held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn take(&self) -> Vec<(i64, i64)> {
        std::mem::take(&mut *self.0 .0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl fmt::Debug for StateHandles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StateHandles({} held)", self.len())
    }
}

impl PartialEq for StateHandles {
    /// The same shared list (never a state comparison).
    fn eq(&self, other: &StateHandles) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The outputs of a function call, or of a method whose outputs are a RESULT, by name, in their order (an output that
/// does not exist for the values given is absent).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outputs {
    items: Vec<(String, FunctionOutput)>,
    // For a shared table the entries carry only keys. Borrowing a key borrows this one array.
    shared: Option<Arc<FunctionOutput>>,
    /// ABI 11 (mojolearn_result_notice): the warnings the RESULT carries, in the order Python raises them.
    warnings: Vec<Warning>,
}

impl Outputs {
    /// The warnings the call raised (a function's or a method's RESULT: UndefinedMetricWarning, ...), in Python's
    /// order and words; empty when it raised none.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// Output `name` (a None one is absent).
    pub fn get(&self, name: &str) -> Option<&FunctionOutput> {
        let (_, value) = self.items.iter().find(|(n, _)| n == name)?;
        self.shared.as_deref().or_else(|| (!matches!(value, FunctionOutput::None)).then_some(value))
    }

    /// lane w687 (L4): the DEVICE output `name` ("output0", ...: a run on CUDA / ROCm tensors) as the owner of the
    /// core's DLPack export, moved out; refused in words when `name` is no device output or was taken. The data is
    /// complete when the call returned.
    pub fn take_dlpack(&self, name: &str) -> Result<DlpackTensor<'static>> {
        match self.items.iter().find(|(n, _)| n == name) {
            Some((_, FunctionOutput::Device(d))) => d.take().ok_or_else(|| {
                Error::adapter("ValueError", format!("the device output '{name}' was taken already"))
            }),
            _ => Err(Error::adapter("KeyError", format!("no device output '{name}' (a device output is a run's output \
                                                        on CUDA / ROCm tensors given no output arrays)"))),
        }
    }

    /// Output `name` moved out (lane adapters-thin: a nested output taken whole), or None.
    pub fn take(&mut self, name: &str) -> Option<FunctionOutput> {
        let k = self.items.iter().position(|(n, _)| n == name)?;
        let value = self.items.remove(k).1;
        if let Some(table) = &self.shared {
            if !self.items.is_empty() {
                return Some((**table).clone());  // caller takes its own array while another key still holds it
            }
            return self.shared.take().map(|last| Arc::try_unwrap(last).unwrap_or_else(|other| (*other).clone()));
        }
        (!matches!(value, FunctionOutput::None)).then_some(value)
    }

    /// Output `name` as a list the core nested (lane adapters-thin: a list form's arrays, a split output's parts, a
    /// list output's items; a tuple's items too).
    pub fn list(&self, name: &str) -> Option<&[FunctionOutput]> {
        match self.get(name) {
            Some(FunctionOutput::List(v)) | Some(FunctionOutput::Tuple(v)) => Some(v),
            _ => None,
        }
    }

    /// Output `name` as a mapping the core nested (a nested_result method's dict of dicts: Python's
    /// `result[outer][inner]` is `outputs.map(outer)?.get(inner)`).
    pub fn map(&self, name: &str) -> Option<&Outputs> {
        match self.get(name) {
            Some(FunctionOutput::Map(m)) => Some(m),
            _ => None,
        }
    }

    /// Output `name` as an array.
    pub fn array(&self, name: &str) -> Option<&NdArray> {
        match self.get(name) {
            Some(FunctionOutput::Array(a)) => Some(a),
            _ => None,
        }
    }

    /// Output `name` as texts.
    pub fn texts(&self, name: &str) -> Option<&[String]> {
        match self.get(name) {
            Some(FunctionOutput::Texts(t)) => Some(t),
            Some(FunctionOutput::Text(t)) => Some(std::slice::from_ref(t)),
            _ => None,
        }
    }

    /// Output `name` as one text (a TEXT field of rank 0; adapters3, wire6 W6-3).
    pub fn text(&self, name: &str) -> Option<&str> {
        match self.get(name) {
            Some(FunctionOutput::Text(t)) => Some(t),
            _ => None,
        }
    }

    /// Output `name` as a number.
    pub fn scalar(&self, name: &str) -> Option<f64> {
        match self.get(name) {
            Some(FunctionOutput::Scalar(v)) => Some(*v),
            _ => None,
        }
    }

    /// Output `name` as a bool (a flag output: the core answers its dtype BOOL, thin6-core M3).
    pub fn flag(&self, name: &str) -> Option<bool> {
        match self.get(name) {
            Some(FunctionOutput::Bool(v)) => Some(*v),
            _ => None,
        }
    }

    /// The NEW fitted states of output `name` as estimators this caller owns, each of ITS class as the core names it
    /// (mojolearn_estimator_class); None where the core answered no state (a failed fit, Python's None). Taken once:
    /// a second call answers nothing. (lane forms-a round 2: `state_family` / `handle_family` outputs)
    pub fn take_estimators(&self, name: &str) -> Result<Vec<Option<Estimator>>> {
        let Some(FunctionOutput::States(held)) = self.get(name) else {
            return Ok(Vec::new());
        };
        let pairs = held.take();
        let mut out: Vec<Option<Estimator>> = Vec::with_capacity(pairs.len());
        for (i, &(family, handle)) in pairs.iter().enumerate() {
            if handle == 0 {
                out.push(None);
                continue;
            }
            match Estimator::adopt(Cow::Borrowed(c""), family, handle, Params::new(), false) {
                Ok(est) => out.push(Some(est)),
                Err(e) => {
                    // the states after this one, not yet owned by an Estimator, are freed here (adopt freed its own)
                    let rest = pairs.get(i + 1..).unwrap_or_default();
                    let (fs, hs): (Vec<i64>, Vec<i64>) = rest.iter().copied().filter(|p| p.1 != 0).unzip();
                    free_states(&hs, &fs);
                    return Err(e);
                }
            }
        }
        // every state owned first (a refusal below drops them all, each freed once), then named by its class
        for est in out.iter_mut().flatten() {
            est.name = Cow::Owned(est.state_class()?);
        }
        Ok(out)
    }

    /// The ONE NEW state of output `name` (a "state" output: read_h5ad's adata, import_model's program) as the
    /// estimator this caller owns, freed once when it drops; refused in words when the output holds no single state.
    /// A generated function that answers one state returns it as its class's struct (audit w632a). Taken once.
    pub fn take_estimator(&self, name: &str) -> Result<Estimator> {
        let mut states = self.take_estimators(name)?;
        if states.len() == 1 {
            if let Some(Some(est)) = states.pop() {
                return Ok(est);
            }
        }
        // (any state taken here drops with `states`: each freed once)
        Err(Error::adapter("RuntimeError", format!("output {name} holds no single new state")))
    }

    /// The outputs in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &FunctionOutput)> {
        let shared = self.shared.as_deref();
        self.items.iter().map(move |(n, o)| (n.as_str(), shared.unwrap_or(o)))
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

/// Finds a function and reads its description once (per process for a generated wrapper). No lock: the find and every
/// description read "read tables built into the library and keep nothing" (header "THREADS": ANY TIME, ANY THREAD).
fn find_function(path: &CStr) -> Result<FunctionMeta> {
    ensure_loaded()?;
    let mut id = 0i64;
    // SAFETY: a NUL-terminated path; id a live local (NULL RULES: "name, function may NOT be NULL").
    let rc = unsafe { sys::mojolearn_function_find(path.as_ptr(), &mut id) };
    check("function_find", rc)?;
    let mut n_outputs = 0i64;
    // SAFETY: an id the core answered; n_outputs a live local, the other five NULL (NULL RULES:
    // "mojolearn_function_describe: every out may be NULL"). (The flags word is not read: the core takes the
    // process-wide lock for a function call itself, core/process_lock.mojo.)
    let rc = unsafe {
        sys::mojolearn_function_describe(id, ptr::null_mut(), ptr::null_mut(), &mut n_outputs, ptr::null_mut(), ptr::null_mut(), ptr::null_mut())
    };
    check("function_describe", rc)?;
    let mut outputs = Vec::new();
    for k in 0..n_outputs {
        let (mut kind, mut dtype, mut rank) = (0i64, 0i64, 0i64);
        // SAFETY: name_buf NULL with cap 0 asks the name's length alone, else cap writable bytes (answer_bytes); the
        // other out-pointers live locals.
        let name = answer_cstring("function_output", |buf, cap, len| unsafe {
            sys::mojolearn_function_output(id, k, buf, cap, len, &mut kind, &mut dtype, &mut rank)
        })?;
        outputs.push((name, kind));
    }
    Ok(FunctionMeta { id, outputs })
}

impl fmt::Debug for FunctionCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FunctionCell({:?})", self.path)
    }
}

/// A generated function's id and output names, found at its first call and kept for the process (a call by id
/// looks nothing up).
pub(crate) struct FunctionCell {
    path: &'static CStr,
    // (Deleted, lane w630a: `by_key`, the outputs of one RESULT field per key, genfix4 G4-1, whose one output was
    // read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7)
    // (Deleted, lane behind-c-a E4: `follows`, the generated "dtype_follows" fact that made run() ask
    // mojolearn_function_output_dtypes a second time: mojolearn_function_call_form answers a following dtype itself.)
    /// lane forms-a (plan.container_of): the outputs presented in a container or cut by their lengths (generated)
    forms: &'static [OutputForm],
    /// The named values the core takes among the arrays (plan.numbers_named, generated: an orbit's mu)
    numbers: &'static [&'static CStr],
    meta: OnceLock<Result<FunctionMeta>>,
}

impl FunctionCell {
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) const fn new(path: &'static CStr) -> Self {
        FunctionCell { path, forms: &[], numbers: &[], meta: OnceLock::new() }
    }

    /// lane forms-a: a function with outputs in a container or cut by their lengths (plan.container_of).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has such an output
    pub(crate) const fn formed(path: &'static CStr, forms: &'static [OutputForm]) -> Self {
        FunctionCell { path, forms, numbers: &[], meta: OnceLock::new() }
    }

    /// A function with named values that the core takes among the arrays, each one number or an array.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has such a function
    pub(crate) const fn numbered(path: &'static CStr, forms: &'static [OutputForm], numbers: &'static [&'static CStr]) -> Self {
        FunctionCell { path, forms, numbers, meta: OnceLock::new() }
    }

    fn get(&self) -> Result<&FunctionMeta> {
        self.meta.get_or_init(|| find_function(self.path)).as_ref().map_err(Clone::clone)
    }
}

fn alloc_output(dtype: i64, count: usize) -> Result<(ArrayData, *mut c_void)> {
    let what = "a function's output";
    let mut data = match dtype {
        sys::MOJOLEARN_DTYPE_F32 => ArrayData::F32(zeroed(count, what)?),
        sys::MOJOLEARN_DTYPE_F64 => ArrayData::F64(zeroed(count, what)?),
        sys::MOJOLEARN_DTYPE_I32 => ArrayData::I32(zeroed(count, what)?),
        // a DATETIME_NS output is int64 nanoseconds ([`NdArray::dtype`] says which)
        // (lane adopt-rust-mojo: an ESTIMATOR field, the int64 handles a get_params / present answer GAVE, held as its
        // words; Estimator::given_states answers each as the caller's StateRef)
        // (lane w20-forms, found by the light tier: a DATETIME / TIMEDELTA field, a resample's, is its int64 ticks,
        // [`NdArray::unit`] its unit word; it was refused "no Rust form")
        sys::MOJOLEARN_DTYPE_I64
        | sys::MOJOLEARN_DTYPE_DATETIME_NS
        | sys::MOJOLEARN_DTYPE_ESTIMATOR
        | sys::MOJOLEARN_DTYPE_DATETIME
        | sys::MOJOLEARN_DTYPE_TIMEDELTA => ArrayData::I64(zeroed(count, what)?),
        // (lane r8-cpp-rust: a BOOL output, one byte 0 / 1 each, as its bytes; [`NdArray::dtype`] says BOOL. It was
        // refused "no Rust form", a request the core serves)
        sys::MOJOLEARN_DTYPE_U8 | sys::MOJOLEARN_DTYPE_TEXT | sys::MOJOLEARN_DTYPE_BOOL => ArrayData::U8(zeroed(count, what)?),
        // ABI 11: U32, I8, C64, C128, F16, BF16 are held as their bytes (native order) in one U8 buffer the core writes
        // once; [`NdArray::dtype`] names the element and the typed readers ([`NdArray::complex64`], ...) decode it
        // (lane w20-forms: I16, U16, U64 likewise; they were refused "no Rust form")
        sys::MOJOLEARN_DTYPE_U32
        | sys::MOJOLEARN_DTYPE_I8
        | sys::MOJOLEARN_DTYPE_I16
        | sys::MOJOLEARN_DTYPE_U16
        | sys::MOJOLEARN_DTYPE_U64
        | sys::MOJOLEARN_DTYPE_C64
        | sys::MOJOLEARN_DTYPE_C128
        | sys::MOJOLEARN_DTYPE_F16
        | sys::MOJOLEARN_DTYPE_BF16 => ArrayData::U8(zeroed(product(count, element_size(dtype))?, what)?),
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
        sys::MOJOLEARN_DTYPE_C128 => 16,
        sys::MOJOLEARN_DTYPE_F64
        | sys::MOJOLEARN_DTYPE_I64
        | sys::MOJOLEARN_DTYPE_C64
        | sys::MOJOLEARN_DTYPE_DATETIME_NS
        | sys::MOJOLEARN_DTYPE_DATETIME
        | sys::MOJOLEARN_DTYPE_TIMEDELTA
        | sys::MOJOLEARN_DTYPE_ESTIMATOR => 8,
        // lane doors-data D1: a classifier's predict / classes_ in its labels' dtype (uint64 8, int16 / uint16 2)
        sys::MOJOLEARN_DTYPE_U64 => 8,
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_I32 | sys::MOJOLEARN_DTYPE_U32 | sys::MOJOLEARN_DTYPE_BOOL32 => 4,
        sys::MOJOLEARN_DTYPE_F16 | sys::MOJOLEARN_DTYPE_BF16 | sys::MOJOLEARN_DTYPE_I16 | sys::MOJOLEARN_DTYPE_U16 => 2,
        _ => 1,
    }
}

/// The capacity of a RESULT's first read (fields, name bytes; lane fields-form): a RESULT that fits is read whole in
/// ONE mojolearn_result_read call, a larger one in two (the first answers the sizes, no refusal).
const READ_FIELDS: usize = 16;
const READ_NAMES: usize = 1024;
const FIELD_WORDS: usize = sys::MOJOLEARN_RESULT_FIELD_WORDS as usize;

/// One field of a RESULT as its directory lists it (lane fields-form): dtype, rank, extents, the bytes a read as stored
/// copies and their address (readable until the RESULT is freed), the zero-width mark.
#[derive(Clone, Copy)]
struct FieldEntry {
    dtype: i64,
    rank: i64,
    extents: [i64; 8],
    bytes: i64,
    addr: i64,
    zero_width: bool,
    /// word 14: a DATETIME / TIMEDELTA field's unit word (a TEXT / U8 field's form mark)
    unit: i64,
}

impl FieldEntry {
    /// The values of one row: a rank-2 field's columns, 1 of any other.
    fn outputs(&self) -> Result<usize> {
        if self.rank == 2 {
            whole(self.extents[1], "a labels field's columns")
        } else {
            Ok(1)
        }
    }
}

/// THE ONE READ OF A RESULT (lane fields-form; capi/mojolearn_core.h mojolearn_result_read): its form words, then the
/// directory of its public fields (in order) and of its '@' form fields ("@form", "@handles", "@names", "@nesting",
/// "@present", ...), in ONE call for a RESULT of up to READ_FIELDS fields (two for a larger one). Every field it lists
/// is copied from its stored bytes with no further C call ([`ResultRead::field`]); a field it does not list is read
/// by name as before. (Was mojolearn_result_form, then two mojolearn_result_name and two to four mojolearn_result_get /
/// _shape calls per field, and each form field by name.)
struct ResultRead {
    result: i64,
    form: [i64; 8],
    words: Vec<i64>,
    names: Vec<u8>,
}

impl ResultRead {
    /// The read, RAW (no `check`: the refusal reader uses it too; Err the call's return code).
    fn raw(result: i64) -> std::result::Result<ResultRead, i64> {
        let (mut form, mut words, mut names) = ResultRead::first_buffers();
        // SAFETY: a live result handle; form 8 writable words (MOJOLEARN_RESULT_READ_WORDS), words READ_FIELDS x
        // FIELD_WORDS and names READ_NAMES writable, the capacities passed; a short capacity writes the form words only.
        let rc = unsafe {
            sys::mojolearn_result_read(result, form.as_mut_ptr(), words.as_mut_ptr(), READ_FIELDS as i64, names.as_mut_ptr().cast::<c_char>(), READ_NAMES as i64)
        };
        if rc != 0 {
            return Err(rc);
        }
        ResultRead::finish(result, form, words, names)
    }

    /// The first read's buffers: form words, READ_FIELDS fields' words, READ_NAMES name bytes (for the read, or the
    /// answer-and-read entries that fill them with the call that answers).
    fn first_buffers() -> ([i64; 8], Vec<i64>, Vec<u8>) {
        ([0i64; 8], vec![0i64; FIELD_WORDS * READ_FIELDS], vec![0u8; READ_NAMES])
    }

    /// The read from a first read already made into `form`, `words`, `names`: the second read only when the capacity
    /// was short (raw: the return code of a refused read).
    fn finish(result: i64, mut form: [i64; 8], mut words: Vec<i64>, mut names: Vec<u8>) -> std::result::Result<ResultRead, i64> {
        if form[6] == 0 {
            // (the capacity was short: the sizes the core answered, then the whole read)
            let fields = usize::try_from(form[1].max(0) + form[4].max(0)).map_err(|_| -1i64)?;
            let bytes = usize::try_from(form[5].max(1)).map_err(|_| -1i64)?;
            words = vec![0i64; FIELD_WORDS * fields];
            names = vec![0u8; bytes];
            // SAFETY: as above, with the capacities the core answered.
            let rc = unsafe {
                sys::mojolearn_result_read(result, form.as_mut_ptr(), words.as_mut_ptr(), fields as i64, names.as_mut_ptr().cast::<c_char>(), bytes as i64)
            };
            if rc != 0 || form[6] == 0 {
                return Err(if rc != 0 { rc } else { -1 });
            }
        }
        Ok(ResultRead { result, form, words, names })
    }

    /// The read, its refusal in the core's words.
    fn new(result: i64) -> Result<ResultRead> {
        ResultRead::raw(result).map_err(|rc| core_error("result_read", rc))
    }

    fn public_count(&self) -> usize {
        usize::try_from(self.form[1]).unwrap_or(0)
    }

    fn listed(&self) -> usize {
        self.public_count() + usize::try_from(self.form[4]).unwrap_or(0)
    }

    /// Field i's name (i < listed()).
    fn name_at(&self, i: usize) -> &str {
        let end = usize::try_from(self.words[FIELD_WORDS * i]).unwrap_or(0).min(self.names.len());
        let start = if i == 0 { 0 } else { usize::try_from(self.words[FIELD_WORDS * (i - 1)]).unwrap_or(0).min(end) };
        std::str::from_utf8(&self.names[start..end.saturating_sub(1).max(start)]).unwrap_or("")
    }

    /// The public field names, in the RESULT's order.
    fn public_names(&self) -> Vec<String> {
        (0..self.public_count()).map(|i| self.name_at(i).to_owned()).collect()
    }

    fn entry_at(&self, i: usize) -> FieldEntry {
        let w = &self.words[FIELD_WORDS * i..FIELD_WORDS * (i + 1)];
        let mut extents = [0i64; 8];
        extents.copy_from_slice(&w[3..11]);
        FieldEntry { dtype: w[1], rank: w[2], extents, bytes: w[11], addr: w[12], zero_width: w[13] != 0, unit: w[14] }
    }

    /// The index of field `name` (public or form field), None when the read does not list it. (A scan of the listed
    /// names: callers that walk every field use [`ResultRead::field_at`] by index.)
    fn index_of(&self, name: &str) -> Option<usize> {
        (0..self.listed()).find(|&i| self.name_at(i) == name)
    }

    fn entry(&self, name: &str) -> Option<FieldEntry> {
        self.index_of(name).map(|i| self.entry_at(i))
    }

    /// An entry's stored bytes.
    fn bytes_in(&self, e: &FieldEntry) -> &[u8] {
        let n = usize::try_from(e.bytes).unwrap_or(0);
        if n == 0 || e.addr == 0 {
            return &[];
        }
        // SAFETY: the address and byte count the core answered for this field, readable until the RESULT is freed,
        // which outlives every read of it (the caller holds the RESULT handle while it reads and copies).
        unsafe { std::slice::from_raw_parts(e.addr as *const u8, n) }
    }

    /// Field `name`'s stored bytes (None when not listed).
    fn bytes_of(&self, name: &str) -> Option<&[u8]> {
        self.entry(name).map(|e| self.bytes_in(&e))
    }

    /// A TEXT word field ("@handles", "@names", "@result_class", "@given.<output>", a refusal's parts): None when the
    /// read does not list it or it is not TEXT, Some(None) for a None field, Some(Some(text)) its first text.
    fn text_word(&self, name: &str) -> Option<Option<String>> {
        let e = self.entry(name)?;
        if e.dtype == sys::MOJOLEARN_DTYPE_NONE {
            return Some(None);
        }
        if e.dtype != sys::MOJOLEARN_DTYPE_TEXT {
            return None;
        }
        Some(result_texts(self.bytes_in(&e)).ok()?.into_iter().next())
    }

    /// Field `name` as [`read_field`] answers it ([`ResultRead::field_at`]); a field the read does not list is read
    /// by name as before.
    fn field(&self, name: &str) -> Result<Option<FunctionOutput>> {
        match self.index_of(name) {
            Some(i) => self.field_at(i),
            None => read_field(self.result, &c_string(name, "a field's name")?),
        }
    }

    /// Field i as [`read_field`] answers it, copied ONCE from the stored bytes the read lists (no C call); a field
    /// whose bytes do not match its stored dtype's size is read by name as before.
    fn field_at(&self, i: usize) -> Result<Option<FunctionOutput>> {
        let e = self.entry_at(i);
        let name = self.name_at(i);
        if e.dtype == sys::MOJOLEARN_DTYPE_NONE {
            return Ok(None);
        }
        if e.dtype >= 0 && (e.dtype & sys::MOJOLEARN_LAYOUT_DEVICE) != 0 {
            // lane w687 (L4): a field on the device: the core's DLPack export, owned (one bit test per field, once per
            // RESULT; never in an element loop)
            let key = c_string(name, "a field's name")?;
            let mut managed: i64 = 0;
            // SAFETY: the RESULT is live (this read holds it); `key` and `managed` outlive the call
            check("mojolearn_result_dlpack", unsafe {
                sys::mojolearn_result_dlpack(self.result, key.as_ptr(), 0, &mut managed)
            })?;
            // SAFETY: the export is ours to free once (header: its deleter releases the RESULT's device bytes)
            let owner = unsafe { DlpackTensor::from_raw(managed as usize as *mut c_void, false) };
            return Ok(Some(FunctionOutput::Device(DeviceOutput(Arc::new(Mutex::new(Some(owner)))))));
        }
        let bytes = self.bytes_in(&e);
        if e.dtype == sys::MOJOLEARN_DTYPE_TEXT {
            if e.rank == 0 {
                return Ok(Some(FunctionOutput::Text(result_text(bytes)?)));
            }
            return texts_output(bytes).map(Some);
        }
        let rank = whole(e.rank, "a result's rank")?.min(8);
        let shape = e.extents.iter().take(rank).map(|&x| whole(x, "a result's extent")).collect::<Result<Vec<usize>>>()?;
        let count = if e.zero_width { 0 } else { shape.iter().try_fold(1usize, |a, &x| product(a, x))? };
        if product(count, element_size(e.dtype))? != bytes.len() {
            return read_field(self.result, &c_string(name, "a field's name")?);
        }
        let (data, p) = alloc_output(e.dtype, count)?;
        if !bytes.is_empty() {
            // SAFETY: p holds count elements of the stored dtype, exactly bytes.len() bytes (checked above); the source
            // is the RESULT's own bytes, a different allocation.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len()) };
        }
        let ticks = e.dtype == sys::MOJOLEARN_DTYPE_DATETIME || e.dtype == sys::MOJOLEARN_DTYPE_TIMEDELTA;
        Ok(Some(FunctionOutput::Array(NdArray { shape, data, dtype: e.dtype, unit: if ticks { e.unit } else { -1 } })))
    }

    /// Field `name` as T's elements: copied from the stored bytes when stored as T, else CONVERTED BY THE CORE by name
    /// ([`field_as`]); None when absent or None.
    fn field_as<T: Element>(&self, name: &str) -> Result<Option<Vec<T>>> {
        // (the read lists every public and form field: one it does not list is absent, None with no call)
        let Some(e) = self.entry(name) else { return Ok(None) };
        if e.dtype == sys::MOJOLEARN_DTYPE_NONE {
            return Ok(None);
        }
        if e.dtype == T::DTYPE {
            let bytes = self.bytes_in(&e);
            let n = bytes.len() / size_of::<T>();
            let mut out = zeroed::<T>(n, "a field")?;
            if n > 0 {
                // SAFETY: out holds n elements of T, n * size_of::<T>() <= bytes.len(); different allocations.
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), n * size_of::<T>()) };
            }
            return Ok(Some(out));
        }
        field_as::<T>(self.result, &c_string(name, "a field's name")?)
    }

    /// Public field i as a Matrix of T ([`field_matrix`]'s rows and columns: rank 0 one value, a vector rows x 1, a
    /// zero-width field rows x 0, rank above 2 its first extent x the rest): copied from the stored bytes when stored
    /// as T, else converted by the core by name (one sizing and one copy, as before).
    fn matrix_at<T: Element>(&self, i: usize) -> Result<Option<Matrix<T>>> {
        let e = self.entry_at(i);
        if e.dtype == sys::MOJOLEARN_DTYPE_NONE {
            return Ok(None);
        }
        if e.dtype == T::DTYPE {
            let rank = whole(e.rank, "a field's rank")?.min(8);
            let r = if rank == 0 { 1 } else { whole(e.extents[0], "a field's rows")? };
            let c = if e.zero_width {
                0
            } else {
                e.extents.iter().take(rank).skip(1).try_fold(1usize, |a, &x| product(a, whole(x, "a field's extent")?))?
            };
            let bytes = self.bytes_in(&e);
            let count = product(r, c)?;
            if product(count, size_of::<T>())? == bytes.len() {
                let mut data = zeroed::<T>(count, "a field")?;
                if count > 0 {
                    // SAFETY: data holds count elements of T, exactly bytes.len() bytes (checked); different allocations.
                    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), data.as_mut_ptr().cast::<u8>(), bytes.len()) };
                }
                return Ok(Some(Matrix { data, rows: r, cols: c }));
            }
        }
        field_matrix::<T>(self.result, &c_string(self.name_at(i), "a field's name")?)
    }
}

/// Every field of a RESULT, by name in its order (mojolearn_result_count / _name; ABI 9): a TEXT field
/// (get_feature_names_out's names) as its texts, every other as an array.
fn read_fields(result: i64) -> Result<Outputs> {
    read_fields_in(&ResultRead::new(result)?, true)
}

/// [`read_fields`] over a RESULT's one read (lane fields-form: the form, every field and the nesting from ONE
/// mojolearn_result_read call, each field copied from its stored bytes; was the form call, two name calls and two to
/// four get / shape calls per field, and the three nesting fields by name), with the RESULT's warnings when `notices`.
/// A result read takes no lock. (Deleted, lane w630a: the `skip` names, whose one user was the fields-by-key output.)
fn read_fields_in(read: &ResultRead, notices: bool) -> Result<Outputs> {
    let result = read.result;
    let form = read.form;
    let mut items = Vec::with_capacity(read.public_count());
    if form[0] == sys::MOJOLEARN_RESULT_FORM_CSR {
        // (K1: a CSR RESULT is one sparse matrix, its fields data / indices / indptr / shape; lane behind-c-a: each read
        // once in the CSR's element type, sparse_of; lane fields-form: from the one read, copied where stored as such)
        let sparse = sparse_in(read, 0, 0)?;
        let warnings = if notices { read_notices(result)? } else { Vec::new() };
        return Ok(Outputs { shared: None, items: vec![(String::new(), FunctionOutput::Sparse(sparse))], warnings });
    }
    for i in 0..read.public_count() {
        // driver-loop: over the RESULT's public fields, once per RESULT
        let name = read.name_at(i);
        // (ABI 11: a None field keeps its place: an item of a nested list; absent at the top level, Outputs::get)
        let field = read.field_at(i)?.unwrap_or(FunctionOutput::None);
        items.push((name.to_owned(), field));
    }
    if form[2] != 0 || items.iter().any(|(n, _)| n.contains('.')) {
        // the grammar (core/result_store.mojo): a dotted name is a path, its prefixes mappings unless "@nesting" says
        // a list / tuple; each top-level name stays one item
        let nesting = if form[2] != 0 { Nesting::from_read(read)? } else { Nesting::default() };
        items = nest(items, &nesting, "");
        // the root "" listed (a container attribute: its items "0" .. "n-1"): ONE item, the list / tuple, named ""
        let (root, count) = nesting.form_of("");
        if root == sys::MOJOLEARN_NESTING_LIST || root == sys::MOJOLEARN_NESTING_TUPLE {
            let mut slots: Vec<FunctionOutput> = (0..count).map(|_| FunctionOutput::Map(Outputs::default())).collect();
            for (k, v) in items {
                if let Some(slot) = k.parse::<usize>().ok().and_then(|i| slots.get_mut(i)) {
                    *slot = v;
                }
            }
            let value = if root == sys::MOJOLEARN_NESTING_LIST { FunctionOutput::List(slots) } else { FunctionOutput::Tuple(slots) };
            items = vec![(String::new(), value)];
        }
    }
    // a None field is absent at the top level, as before the nested reader (iter / len never show it); it keeps its
    // place only as an item inside a nested list (thin-g1 audit)
    items.retain(|(_, o)| !matches!(o, FunctionOutput::None));
    let warnings = if notices { read_notices(result)? } else { Vec::new() };
    Ok(Outputs { shared: None, items, warnings })
}

/// RESULT field `name` in T's dtype, CONVERTED BY THE CORE (mojolearn_result_get's dst dtype: one copy, no loop here),
/// or None when the RESULT holds no such field or its value is None (asked by its size first).
fn field_as<T: Element>(result: i64, name: &CStr) -> Result<Option<Vec<T>>> {
    Ok(field_matrix::<T>(result, name)?.map(|m| m.data))
}

/// THE ONE TYPED FIELD READER (audit of lane behind-c-a, item 4: was two copies, this and `result_matrix`'s): RESULT
/// field `name` as a Matrix of T, its rows and columns asked once (a vector rows x 1, a zero-width field rows x 0), then
/// ONE mojolearn_result_get that converts to T in the core (one copy, no loop here); None when the RESULT holds no such
/// field or its value is None. A result read takes no lock.
fn field_matrix<T: Element>(result: i64, name: &CStr) -> Result<Option<Matrix<T>>> {
    let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
    // SAFETY: dst NULL sizes the field; a RESULT without the field refuses (nothing written).
    let rc = unsafe { sys::mojolearn_result_get(result, name.as_ptr(), ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype) };
    if rc != 0 || dtype == sys::MOJOLEARN_DTYPE_NONE {
        return Ok(None);
    }
    let r = whole(rows, "a field's rows")?;
    let c = if cols == COLS_ZERO_WIDTH { 0 } else { whole(cols, "a field's columns")?.max(1) };
    let count = product(r, c)?;
    let mut data = zeroed::<T>(count, "a field")?;
    if count > 0 {
        let bytes = byte_word(count, size_of::<T>(), "a field's bytes")?;
        // SAFETY: data holds `bytes` writable bytes (count elements of T), the field's size as just answered; the core
        // converts to T::DTYPE once.
        let rc = unsafe {
            sys::mojolearn_result_get(result, name.as_ptr(), data.as_mut_ptr().cast::<c_void>(), bytes, T::DTYPE, &mut rows, &mut cols, &mut dtype)
        };
        check("result_get", rc)?;
    }
    Ok(Some(Matrix { data, rows: r, cols: c }))
}

/// A CSR RESULT as one [`SparseOutput`] (lane behind-c-a): its parts data (float64), indices and indptr (int64) and
/// shape, each read once in that type by the core ([`field_as`]); no "shape" field: `rows` x `cols`.
fn sparse_of(result: i64, rows: usize, cols: usize) -> Result<SparseOutput> {
    sparse_in(&ResultRead::new(result)?, rows, cols)
}

/// A RESULT that must be one CSR matrix (its form says so), with its warnings.
fn csr_of(result: i64) -> Result<SparseOutput> {
    if result != 0 {
        let read = ResultRead::new(result)?;
        if read.form[0] == sys::MOJOLEARN_RESULT_FORM_CSR {
            let mut sparse = sparse_in(&read, 0, 0)?;
            sparse.warnings = read_notices(result)?;
            return Ok(sparse);
        }
    }
    Err(Error::adapter(
        "TypeError",
        "mojolearn: this estimator answers a dense matrix here: call the method without _csr",
    ))
}

/// [`sparse_of`] over the RESULT's one read (lane fields-form): each part copied from its stored bytes when stored in
/// the CSR's element type, else converted by the core by name (one call for that part).
fn sparse_in(read: &ResultRead, rows: usize, cols: usize) -> Result<SparseOutput> {
    let (mut rows, mut cols) = (rows, cols);
    if let Some(s) = read.field_as::<i64>("shape")? {
        if s.len() == 2 {
            rows = whole(s[0], "a sparse result's rows")?;
            cols = whole(s[1], "a sparse result's columns")?;
        }
    }
    Ok(SparseOutput {
        rows,
        cols,
        indptr: read.field_as::<i64>("indptr")?,
        indices: read.field_as::<i64>("indices")?,
        data: read.field_as::<f64>("data")?.unwrap_or_default(),
        warnings: Vec::new(),
    })
}

// (Deleted, lane fields-form: `result_names`, the public names by two mojolearn_result_name calls each; they are the
// RESULT's one read's, ResultRead::name_at / public_names.)

/// THE NESTING of one RESULT (its "@nesting" / "@nesting_forms" / "@nesting_counts" form fields, from its one read): the
/// paths whose form is not a mapping, each with its form (MOJOLEARN_NESTING_LIST / _TUPLE) and count.
#[derive(Default)]
struct Nesting {
    paths: Vec<String>,
    forms: Vec<i64>,
    counts: Vec<i64>,
}

impl Nesting {
    /// The three nesting fields from the RESULT's one read (lane fields-form: form fields of the same call, copied with
    /// no C call; was each read by name).
    fn from_read(read: &ResultRead) -> Result<Nesting> {
        let words = |name: &str| -> Result<Vec<i64>> {
            Ok(match read.field(name)? {
                Some(FunctionOutput::Array(a)) => a.data.wholes().unwrap_or_default(),
                _ => Vec::new(),
            })
        };
        let paths = match read.field("@nesting")? {
            Some(FunctionOutput::Texts(t)) => t,
            Some(FunctionOutput::Text(t)) => vec![t],
            _ => Vec::new(),
        };
        Ok(Nesting { paths, forms: words("@nesting_forms")?, counts: words("@nesting_counts")? })
    }

    /// The form of `path` (0: a mapping or an array, the default) and its count.
    fn form_of(&self, path: &str) -> (i64, usize) {
        match self.paths.iter().position(|p| p == path) {
            Some(k) => (self.forms.get(k).copied().unwrap_or(0), self.counts.get(k).map_or(0, |&c| c.max(0) as usize)),
            None => (0, 0),
        }
    }
}

/// THE ONE NESTED READER's builder (lane adapters-thin, K1): the fields of a RESULT placed by their dotted names under
/// `prefix` (moved, never copied), each top-level name one item: a leaf as read, a container as a List / Tuple (the
/// nesting's form; its items 0 .. count-1, a missing one an empty mapping) or a Map. A listed rank-1 leaf becomes its
/// elements as a list / tuple of numbers (the grammar's leaf rule: a copy of a few words).
fn nest(items: Vec<(String, FunctionOutput)>, nesting: &Nesting, prefix: &str) -> Vec<(String, FunctionOutput)> {
    // (a group's name, its own value, its members by name; clippy type_complexity)
    type Group = (String, Option<FunctionOutput>, Vec<(String, FunctionOutput)>);
    let mut groups: Vec<Group> = Vec::new();
    // ABI 15 (audit core-forms, lane adopt-rust-mojo): an EMPTY mapping (MOJOLEARN_NESTING_MAPPING, count 0) has no
    // field of its own: each such path directly under `prefix` is a group of no children (a Map of nothing below), in
    // the nesting's order, before the fields' groups (a scan of the few listed paths per level)
    for (p, &form) in nesting.paths.iter().zip(&nesting.forms) {
        if form != sys::MOJOLEARN_NESTING_MAPPING {
            continue;
        }
        let seg = if prefix.is_empty() { Some(p.as_str()) } else { p.strip_prefix(prefix).and_then(|r| r.strip_prefix('.')) };
        if let Some(seg) = seg.filter(|s| !s.is_empty() && !s.contains('.')) {
            groups.push((seg.to_owned(), None, Vec::new()));
        }
    }
    for (name, field) in items {
        let (head, rest) = match name.split_once('.') {
            Some((h, r)) => (h.to_owned(), Some(r.to_owned())),
            None => (name, None),
        };
        let k = match groups.iter().position(|g| g.0 == head) {
            Some(k) => k,
            None => {
                groups.push((head, None, Vec::new()));
                groups.len() - 1
            }
        };
        match rest {
            Some(r) => groups[k].2.push((r, field)),
            None => groups[k].1 = Some(field),
        }
    }
    let mut out = Vec::with_capacity(groups.len());
    for (key, leaf, children) in groups {
        let path = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
        let (form, count) = nesting.form_of(&path);
        let listed = form == sys::MOJOLEARN_NESTING_LIST || form == sys::MOJOLEARN_NESTING_TUPLE;
        let value = if children.is_empty() && leaf.is_none() && form == sys::MOJOLEARN_NESTING_MAPPING {
            FunctionOutput::Map(Outputs::default()) // an empty mapping (never a list of it, never None)
        } else if children.is_empty() {
            let leaf = leaf.unwrap_or(FunctionOutput::None);
            let spread: Option<Vec<FunctionOutput>> = match &leaf {
                FunctionOutput::Array(a) if listed && a.shape.len() == 1 => {
                    let one = |d: ArrayData| FunctionOutput::Array(NdArray { shape: Vec::new(), data: d, dtype: a.dtype, unit: a.unit });
                    Some(match &a.data {
                        ArrayData::F32(v) => v.iter().map(|&x| one(ArrayData::F32(vec![x]))).collect(),
                        ArrayData::F64(v) => v.iter().map(|&x| one(ArrayData::F64(vec![x]))).collect(),
                        ArrayData::I32(v) => v.iter().map(|&x| one(ArrayData::I32(vec![x]))).collect(),
                        ArrayData::I64(v) => v.iter().map(|&x| one(ArrayData::I64(vec![x]))).collect(),
                        // (lane w20-forms: one ELEMENT per item: the dtypes held as bytes (U32, I16, C64, ...) are several
                        // bytes each; was one byte per item)
                        ArrayData::U8(v) => v.chunks(element_size(a.dtype)).map(|x| one(ArrayData::U8(x.to_vec()))).collect(),
                    })
                }
                _ => None,
            };
            match spread {
                Some(elems) if form == sys::MOJOLEARN_NESTING_LIST => FunctionOutput::List(elems),
                Some(elems) => FunctionOutput::Tuple(elems),
                None => leaf,
            }
        } else {
            let inner = nest(children, nesting, &path);
            if listed {
                let mut slots: Vec<FunctionOutput> = (0..count).map(|_| FunctionOutput::Map(Outputs::default())).collect();
                for (k, v) in inner {
                    if let Some(slot) = k.parse::<usize>().ok().and_then(|i| slots.get_mut(i)) {
                        *slot = v;
                    }
                }
                if form == sys::MOJOLEARN_NESTING_LIST { FunctionOutput::List(slots) } else { FunctionOutput::Tuple(slots) }
            } else {
                FunctionOutput::Map(Outputs { shared: None, items: inner, warnings: Vec::new() })
            }
        };
        out.push((key_segment(key), value));
    }
    out
}

/// A path segment as the key it stands for, decoded by the core (header mojolearn_result_key, "THE KEY SEGMENTS"): the
/// key's text, Python's "True" / "False" / "None" for a mark. One C call over the segment in place; a segment the
/// decoding leaves as it is (every name the core writes itself, every list index: its length unchanged) is the key as
/// it is, no copy beyond the move; any other is read into one buffer of its decoded length (one call more).
fn key_segment(seg: String) -> String {
    let len = seg.len() as i64;
    let mut n: i64 = 0;
    let at = seg.as_ptr().cast::<c_char>();
    let rc = unsafe { sys::mojolearn_result_key(at, len, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0, &mut n) };
    if rc != 0 || n == len {
        return seg;
    }
    let mut buf = vec![0u8; n as usize + 1];
    let rc = unsafe {
        sys::mojolearn_result_key(at, len, ptr::null_mut(), ptr::null_mut(), buf.as_mut_ptr().cast::<c_char>(), n + 1,
                                  &mut n)
    };
    if rc != 0 {
        return seg;
    }
    buf.truncate(n as usize);
    String::from_utf8(buf).unwrap_or(seg)
}

/// THE ONE NESTED READER as a value (lane adapters-thin, K1: a container attribute's RESULT, read whole): the form
/// mojolearn_result_form answers: VALUE the one field (None: [`FunctionOutput::None`]), FIELDS a [`FunctionOutput::Map`]
/// (or the list / tuple the nesting makes of the root ""), CSR a [`FunctionOutput::Sparse`].
fn read_nested(result: i64) -> Result<FunctionOutput> {
    nested_in(&ResultRead::new(result)?)
}

/// [`read_nested`] over the RESULT's one read (lane fields-form).
fn nested_in(read: &ResultRead) -> Result<FunctionOutput> {
    if read.form[0] == sys::MOJOLEARN_RESULT_FORM_SHARED_TABLE {
        let mut fields = Outputs::default();
        if read.public_count() > 0 {
            fields.shared = read.field_at(0)?.map(Arc::new);
            fields.items = (0..read.public_count()).map(|i| {
                (key_segment(read.name_at(i).to_owned()), FunctionOutput::None)
            }).collect();
        }
        return Ok(FunctionOutput::Map(fields));
    }
    // (one item: the VALUE form's one field, the listed root, or the sparse matrix; else the mapping)
    let mut fields = read_fields_in(read, false)?;
    if fields.items.is_empty() {
        // (the VALUE form's one None field: absent at the top level of the read, Python's None here)
        return Ok(FunctionOutput::None);
    }
    if fields.items.len() == 1 {
        return Ok(fields.items.remove(0).1);
    }
    Ok(FunctionOutput::Map(fields))
}

/// THE WARNINGS OF A RESULT (ABI 11, mojolearn_result_notice): notice 0, 1, ... until *category answers -1, each by the
/// text buffer protocol (its length, then exactly that buffer). One call for a RESULT without a warning (once per
/// public call that keeps a RESULT, never per row); a read takes no lock ("A read: any thread").
fn read_notices(result: i64) -> Result<Vec<Warning>> {
    read_warnings("result_notice", None, |index, buf, cap, len, category| {
        // SAFETY: a live result handle; buf NULL with cap 0 asks the length, else cap writable bytes (answer_bytes);
        // category and len live locals ("PAST THE END ... answers *category -1 and *length 0 and returns 0").
        unsafe { sys::mojolearn_result_notice(result, index, category, buf, cap, len) }
    })
}

/// The warnings a function gave before the refusal this thread holds: the refusal's RESULT carries them
/// (mojolearn_core_last_error_result). Read after [`core_error`]; the refusal path only, and a refused read answers none.
fn refused_notices() -> Vec<Warning> {
    let mut handle = 0i64;
    // SAFETY: handle a live local (rc 0 with *result 0 when the thread holds no refusal).
    if unsafe { sys::mojolearn_core_last_error_result(&mut handle) } != 0 || handle == 0 {
        return Vec::new();
    }
    let refusal = ResultHandle(handle); // freed when it goes
    read_notices(refusal.0).unwrap_or_default()
}

/// THE ONE WARNING READER (lane thin9-g1: the RESULT's and the fitted state's loops merged): notice 0, 1, ... by
/// `notice(i, buf, cap, length, category)` (the text buffer protocol per notice: [`answer_bytes`]), `count` of them
/// (None: until *category answers -1), in the order Python raises them.
fn read_warnings(
    what: &str,
    count: Option<i64>,
    mut notice: impl FnMut(i64, *mut c_char, i64, *mut i64, *mut i64) -> i64,
) -> Result<Vec<Warning>> {
    let mut out = Vec::new();
    let mut i = 0i64;
    while count.map_or(true, |n| i < n) {
        // driver-loop: over the call's notices (a few), once per call that kept them
        let category = Cell::new(-1i64);
        let found = answer_bytes(what, |buf, cap, len| notice(i, buf, cap, len, category.as_ptr()), || category.get() < 0)?;
        let Some(text) = found else { break };
        out.push(Warning { category: WarningCategory::from_word(category.get()), text: String::from_utf8_lossy(&text).into_owned() });
        i += 1;
    }
    Ok(out)
}

// (Deleted, lane fields-form: `present_of`, the "@present" probe by a sizing and a copy call. The function call reads
// it from its RESULT's one read: the uint8 form field (one byte per visible output, 1 exists / 0 absent; absent: every
// output exists), its stored bytes.)

// (Deleted, lane fields-form: `form_word`, a TEXT form word ("@handles", "@names", "@result_class", "@given.<output>")
// by a sizing and a copy call; each is a form field of the RESULT's one read, ResultRead::text_word.)

/// One field of a RESULT: a TEXT field (ABI 10, decision (a): *rows values, *cols its byte count, copied as stored) as
/// its texts, a field whose value is Python's None (ABI 11, MOJOLEARN_DTYPE_NONE: nothing to copy) as None (the output
/// is then absent, [`Outputs::get`] answers None), every other as an array.
fn read_field(result: i64, name: &CStr) -> Result<Option<FunctionOutput>> {
    let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
    // SAFETY: dst NULL sizes the field; rows, cols and dtype live locals.
    let rc = unsafe { sys::mojolearn_result_get(result, name.as_ptr(), ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype) };
    check("result_get", rc)?;
    if dtype == sys::MOJOLEARN_DTYPE_NONE {
        return Ok(None);
    }
    if dtype != sys::MOJOLEARN_DTYPE_TEXT {
        return read_result(result, name).map(|a| Some(FunctionOutput::Array(a)));
    }
    let mut bytes = zeroed::<u8>(whole(cols, "a text field's bytes")?, "a text field")?;
    if !bytes.is_empty() {
        let cap = word(bytes.len(), "a text field's bytes")?;
        let dst = bytes.as_mut_ptr().cast::<c_void>();
        // SAFETY: dst is `cap` writable bytes ("dst_bytes >= *cols, copied as stored (dst_dtype -1 or TEXT)").
        let rc = unsafe { sys::mojolearn_result_get(result, name.as_ptr(), dst, cap, -1, &mut rows, &mut cols, &mut dtype) };
        check("result_get", rc)?;
    }
    // adapters3 (wire6 W6-3): a TEXT field the core declares of rank 0 is ONE text (whole, less its ending NUL)
    let mut rank = 0i64;
    let mut extents = [0i64; 8];
    // SAFETY: rank and extents are live locals (extents MOJOLEARN_FUNCTION_RANK_MAX long).
    let rc = unsafe { sys::mojolearn_result_shape(result, name.as_ptr(), &mut rank, extents.as_mut_ptr()) };
    if rc == 0 && rank == 0 {
        return Ok(Some(FunctionOutput::Text(result_text(&bytes)?)));
    }
    texts_output(&bytes).map(Some)
}

/// parity-api (2026-12-09): mojolearn_result_get's *cols for a zero-width field (the header's MOJOLEARN_COLS_ZERO_WIDTH).
const COLS_ZERO_WIDTH: i64 = -2;

fn read_result(result: i64, name: &CStr) -> Result<NdArray> {
    let mut rank = 0i64;
    let mut extents = [0i64; 8];
    // SAFETY: a live result handle; a NUL-terminated field name; extents is 8 writable int64 (header: "its extents into
    // shape[0 .. 7]").
    let rc = unsafe { sys::mojolearn_result_shape(result, name.as_ptr(), &mut rank, extents.as_mut_ptr()) };
    check("result_shape", rc)?;
    let (mut rows, mut cols, mut dtype) = (0i64, 0i64, 0i64);
    // SAFETY: dst NULL sizes the field ("copied into dst ... when dst != NULL"); rows, cols and dtype live locals.
    let rc = unsafe { sys::mojolearn_result_get(result, name.as_ptr(), ptr::null_mut(), 0, -1, &mut rows, &mut cols, &mut dtype) };
    check("result_get", rc)?;
    // cols 0 is a vector ("*cols (0: a vector)"); parity-api (2026-12-09): *cols MOJOLEARN_COLS_ZERO_WIDTH is a field of
    // rows x 0 (its extents from result_shape above), nothing to copy
    let count = if cols == COLS_ZERO_WIDTH {
        0
    } else {
        product(whole(rows, "a result's rows")?, whole(cols, "a result's columns")?.max(1))?
    };
    let (data, p) = alloc_output(dtype, count)?;
    if count > 0 {
        let bytes = byte_word(count, element_size(dtype), "a result's bytes")?;
        // SAFETY: p is `bytes` writable bytes of `count` elements of the stored dtype (dst_dtype -1 as stored; "a
        // buffer too short is refused, nothing written").
        let rc = unsafe { sys::mojolearn_result_get(result, name.as_ptr(), p, bytes, -1, &mut rows, &mut cols, &mut dtype) };
        check("result_get", rc)?;
    }
    let rank = whole(rank, "a result's rank")?.min(8);
    let shape = extents.iter().take(rank).map(|&e| whole(e, "a result's extent")).collect::<Result<Vec<usize>>>()?;
    // A tick field's unit word lives in the RESULT's directory only (word 14): one directory read, for a DATETIME /
    // TIMEDELTA field alone (lane w22-tools: a by-name read dropped it; every other field pays nothing)
    let unit = if dtype == sys::MOJOLEARN_DTYPE_DATETIME || dtype == sys::MOJOLEARN_DTYPE_TIMEDELTA {
        let key = name.to_str().unwrap_or("");
        ResultRead::new(result)?.entry(key).map_or(-1, |e| e.unit)
    } else {
        -1
    };
    Ok(NdArray { shape, data, dtype, unit })
}

/// One column of the core verify's report or coverage listing (ABI 12, lane CORE-VERIFY): a TEXT field's values or an
/// int64 field's words.
#[derive(Debug, Clone)]
pub(crate) enum VerifyColumn {
    Texts(Vec<String>),
    Ints(Vec<i64>),
}

/// THE CORE VERIFY (ABI 12, lane CORE-VERIFY): mojolearn_verify_run over every lane (MOJOLEARN_VERIFY_ALL, `flags`) or,
/// with `coverage`, mojolearn_verify_coverage (the core holds the process-wide lock for the whole run: it makes, fits
/// and frees states of kinds without MOJOLEARN_GIL_FREE and calls functions); the RESULT's `fields` (the manifest's names,
/// passed by the generated `verify()`) read once each by name, the RESULT freed. The core compares and hashes; this
/// reads.
pub(crate) fn verify_columns(coverage: bool, flags: i64, lane: i64, fields: &[&CStr]) -> Result<Vec<VerifyColumn>> {
    ensure_loaded()?;
    let mut result = 0i64;
    let rc = if coverage {
        // SAFETY: result a live local (NULL RULES: "result may NOT be NULL").
        unsafe { sys::mojolearn_verify_coverage(&mut result) }
    } else {
        // SAFETY: result a live local; `lane` the generated verify's (the manifest's verify_all, or a lane
        // verify_lane answered) and a flag word of the header.
        unsafe { sys::mojolearn_verify_run(lane, flags, &mut result) }
    };
    check(if coverage { "verify_coverage" } else { "verify_run" }, rc)?;
    // (lane fields-form: the RESULT's one read, every column copied from it)
    let out = ResultRead::new(result).and_then(|read| fields.iter().map(|name| verify_column(&read, name)).collect::<Result<Vec<VerifyColumn>>>());
    // SAFETY: a live result handle, freed once here ("Free a result").
    let _ = unsafe { sys::mojolearn_result_free(result) };
    out
}

/// The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the core's words).
/// Once per `verify` call that names a test.
pub(crate) fn verify_lane(test: &str) -> Result<i64> {
    ensure_loaded()?;
    let name = CString::new(test).map_err(|_| Error::adapter("ValueError", "a verify test's name holds a NUL byte"))?;
    let mut lane = 0i64;
    // SAFETY: name a live NUL-ended text, lane a live local (NULL RULES: "name, lane may NOT be NULL").
    let rc = unsafe { sys::mojolearn_verify_find(name.as_ptr(), &mut lane) };
    check("verify_find", rc)?;
    Ok(lane)
}

/// One verify column from the RESULT's one read (lane fields-form: a listed field copied from its stored bytes, an
/// int64 column of another stored dtype converted by the core by name; a field the read does not list is read by name
/// and refused in the core's words, as before).
fn verify_column(read: &ResultRead, name: &CStr) -> Result<VerifyColumn> {
    let shown = name.to_string_lossy();
    let Some(e) = read.entry(&shown) else {
        read_field(read.result, name)?;
        return Ok(VerifyColumn::Texts(Vec::new()));
    };
    if e.dtype == sys::MOJOLEARN_DTYPE_TEXT {
        return Ok(match read.field(&shown)? {
            Some(FunctionOutput::Texts(texts)) => VerifyColumn::Texts(texts),
            _ => VerifyColumn::Texts(Vec::new()),
        });
    }
    Ok(VerifyColumn::Ints(read.field_as::<i64>(&shown)?.unwrap_or_default()))
}

/// lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4): the optional arguments a frozen distribution holds
/// (`stats::norm::frozen().loc(..)`): its setters write here what a function builder's setters write into its call (the
/// same `array` / `value` statements), and each of its methods hands them to the function's builder (`apply`), so the
/// call is the function form's with those arguments. Nothing is checked or computed here.
#[derive(Clone, Debug, Default)]
pub(crate) struct Held<'a> {
    arrays: Vec<(&'static CStr, ArrayRef<'a>)>,
    values: Vec<(&'static CStr, Value)>,
}

impl<'a> Held<'a> {
    #[allow(dead_code)] // a target of the GENERATED frozen distributions
    pub(crate) fn array(&mut self, key: &'static CStr, array: ArrayRef<'a>) {
        self.arrays.push((key, array));
    }

    #[allow(dead_code)] // a target of the GENERATED frozen distributions
    pub(crate) fn value(&mut self, key: &'static CStr, value: Value) {
        self.values.push((key, value));
    }

    /// The held arguments into a function call, in the order they were given.
    #[allow(dead_code)] // a target of the GENERATED frozen distributions
    pub(crate) fn apply(&self, call: &mut FunctionCall<'a>) {
        for &(key, array) in &self.arrays {
            call.array(key, array);
        }
        for (key, value) in &self.values {
            call.value(*key, value.clone());
        }
    }
}

/// The values and arrays of one function call (the generated wrappers fill it).
#[derive(Debug, Default)]
pub(crate) struct FunctionCall<'a> {
    arrays: Vec<(Key, ArrayRef<'a>)>,
    params: Params,
    /// ABI 11 (a parameter of the manifest's "dst_of", Python's out=): an output written into the caller's buffer
    /// (output name, its pointer, its element count, its dtype), borrowed mutably for the call
    outs: Vec<(&'static CStr, *mut c_void, usize, i64)>,
    /// A refusal met while the call was built (a list item's name holding a NUL byte), answered by `run`
    error: Option<Error>,
    _out_borrow: PhantomData<&'a mut [u8]>,
}

impl<'a> FunctionCall<'a> {
    pub(crate) fn new() -> Self {
        FunctionCall { arrays: Vec::new(), params: Params::new(), outs: Vec::new(), error: None, _out_borrow: PhantomData }
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn array(&mut self, key: &'static CStr, array: ArrayRef<'a>) {
        self.arrays.push((Cow::Borrowed(key), array));
    }

    /// lane w682b: an array the core WRITES (the manifest's "inplace": [`ArrayMut`], made only from a mutable borrow),
    /// sent as every array is (the same pointer, one push); the borrow lasts as long as the call ('a).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has such a function
    pub(crate) fn array_mut(&mut self, key: &'static CStr, array: ArrayMut<'a>) {
        self.arrays.push((Cow::Borrowed(key), array.array));
    }

    /// One item of a NAMED array list (ABI 11, the manifest's "named"): its key `"<list>.<name>"` (made once).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a function
    pub(crate) fn array_named(&mut self, list: &str, name: &str, array: ArrayRef<'a>) {
        // lane last-g1 (core11): an item named "" is UNNAMED (Python's positional resample(*arrays)), keyed by the
        // list alone; the core answers unnamed items' outputs as a list, one unnamed item's as the array itself
        let key = if name.is_empty() { list.to_owned() } else { format!("{list}.{name}") };
        match c_string(&key, "an array list item's name") {
            Ok(key) => self.arrays.push((Cow::Owned(key), array)),
            Err(e) => self.error = Some(e),
        }
    }

    /// An ARRAY LIST: the key once per item, in order.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a function
    pub(crate) fn arrays(&mut self, key: &'static CStr, items: impl IntoIterator<Item = ArrayRef<'a>>) {
        for array in items {
            self.array(key, array);
        }
    }

    /// An ARRAY LIST the core writes.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a function
    pub(crate) fn arrays_mut(&mut self, key: &'static CStr, items: impl IntoIterator<Item = ArrayMut<'a>>) {
        for array in items {
            self.array_mut(key, array);
        }
    }

    /// A NAMED array list: one [`FunctionCall::array_named`] per item.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a function
    pub(crate) fn arrays_named<'n>(&mut self, list: &str, items: impl IntoIterator<Item = (&'n str, ArrayRef<'a>)>) {
        for (item, array) in items {
            self.array_named(list, item, array);
        }
    }

    /// A record given as a function's outputs: each part it holds sent under its key ([`record_part`]).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has such a function
    pub(crate) fn record(&mut self, record: &'a Outputs, parts: &[(&str, &'static CStr)]) {
        for &(part, key) in parts {
            if let Some(a) = record_part(record, part) {
                self.array(key, a);
            }
        }
    }

    /// out= (ABI 11, the manifest's "dst_of"): output `output` is written into `dst` (its element count must be the
    /// core's answer for the call; its element type is passed as the dst dtype, which the core takes or refuses in words);
    /// that output is then not among the returned [`Outputs`] (the caller's buffer holds it).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a function
    pub(crate) fn out<T: ArrayElement>(&mut self, output: &'static CStr, dst: &'a mut [T]) {
        self.outs.push((output, dst.as_mut_ptr().cast::<c_void>(), dst.len(), T::ARRAY_DTYPE));
    }

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a method or attribute
    pub(crate) fn value(&mut self, key: &'static CStr, value: Value) {
        self.params.put_static(key, value);
    }

    /// lane adapters-thin (row 6, plan "tree_filled": digest(value)): an array the `source` slot takes (float32 /
    /// float64 / int32 / int64) as itself; any other value as ONE TREE under `structure`, its arrays the `items` list
    /// (another array as a tree of one ARRAY node). The core writes the structure text from the tree.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest offers such a function
    pub(crate) fn tree_arg(&mut self, source: &'static CStr, structure: &'static CStr, items: &'static CStr, arg: TreeArg<'a>) {
        match arg {
            // (lane w669, task L2 (B): a TEXT array, a PackedText, is the source's own path too: the core's text
            // digest, the same as Python's digest of the list)
            TreeArg::Array(a)
                if [sys::MOJOLEARN_DTYPE_F32, sys::MOJOLEARN_DTYPE_F64, sys::MOJOLEARN_DTYPE_I32, sys::MOJOLEARN_DTYPE_I64,
                    TEXT_DESCRIBED]
                    .contains(&a.dtype) =>
            {
                self.array(source, a);
            }
            TreeArg::Array(a) => {
                self.array(items, a);
                self.value(structure, Value::Tree(Box::new(Value::ArrayItem(0))));
            }
            TreeArg::Tree(v, arrays) => {
                for a in arrays {
                    self.array(items, a);
                }
                self.value(structure, Value::Tree(Box::new(v.clone())));
            }
        }
    }

    pub(crate) fn keyword(&mut self, name: &str, value: Value) {
        self.params.set(name, value);
    }

    /// The value given under `key`, None where none was (objects.rs `answered`: once per object made).
    pub(crate) fn given(&self, key: &CStr) -> Option<&Value> {
        self.params.entries.iter().find(|(k, _)| k.as_ref() == key).map(|(_, v)| v.as_ref())
    }

    /// lane w1325: this call with what goes with the objects among its arrays; an argument the call gives itself stands.
    fn with_beside(&self) -> FunctionCall<'_> {
        let mut call = FunctionCall::new();
        call.arrays = self.arrays.iter().map(|(k, a)| (k.clone(), ArrayRef { beside: None, ..*a })).collect();
        call.outs = self.outs.clone();
        call.error = self.error.clone();
        call.params.error = self.params.error.clone();
        for (key, value) in &self.params.entries {
            call.params.put_shared(key.clone(), value.clone()); // small-loop(one call's named values)
        }
        for b in self.arrays.iter().filter_map(|(_, a)| a.beside) {
            for goes in b.goes {
                // small-loop(what goes with one object)
                match goes {
                    crate::objects::Goes::Array(name, held) => {
                        if let (false, Some(a)) = (call.arrays.iter().any(|(k, _)| k.as_ref() == *name), b.held.lent(held)) {
                            call.array(name, a);
                        }
                    }
                    crate::objects::Goes::Value(name, value) => {
                        if call.given(name).is_none() {
                            call.value(name, value.value());
                        }
                    }
                }
            }
        }
        call
    }

    pub(crate) fn run(&self, cell: &FunctionCell) -> Result<Outputs> {
        if self.arrays.iter().any(|(_, a)| a.beside.is_some()) {
            return self.with_beside().run(cell);
        }
        if cell.numbers.is_empty() {
            self.send(cell)
        } else {
            self.with_numbers(cell)?.send(cell)
        }
    }

    /// This call with each named number that the core takes among the arrays (`FunctionCell::numbers`) as an array of rank 0
    /// over the value itself, and None as an array not given; every other value and array as it is.
    fn with_numbers(&self, cell: &FunctionCell) -> Result<FunctionCall<'_>> {
        let mut call = FunctionCall::new();
        call.arrays = self.arrays.clone();
        call.outs = self.outs.clone();
        call.error = self.error.clone();
        call.params.error = self.params.error.clone();
        for (key, value) in &self.params.entries {
            // small-loop(one call's named values)
            let named = cell.numbers.iter().any(|n| *n == &**key);
            let array = match &**value {
                Value::Float(x) if named => ArrayRef::new(std::slice::from_ref(x), &[])?,
                Value::Int(x) if named => ArrayRef::new(std::slice::from_ref(x), &[])?,
                Value::None if named => continue,
                _ => {
                    // (a text given for one: the core refuses it in its words)
                    call.params.put_shared(key.clone(), value.clone());
                    continue;
                }
            };
            call.arrays.push((key.clone(), array));
        }
        Ok(call)
    }

    fn send(&self, cell: &FunctionCell) -> Result<Outputs> {
        if let Some(e) = &self.error {
            return Err(e.clone());
        }
        let meta = cell.get()?;
        let packed = Packed::params(&self.params)?;
        // a value may pass a nested estimator (a function of a model): its use lock is held for the call (header
        // "THREADS": a nested state is read during the call; the process-wide lock is the core's, function_run)
        let _states = lock_states(None, &packed.nested);
        let keys: Vec<*const c_char> = self.arrays.iter().map(|(k, _)| k.as_ptr()).collect();
        // (the one builder, ArrayBlock::push_ref: a BOOL array as its strided descriptor, reserved for every array)
        let mut words = ArrayBlock::with_refs(self.arrays.len());
        for (_, a) in &self.arrays {
            // driver-loop: over the function's arrays (a few)
            words.push_ref(Some(a));
        }
        let ArrayBlock { ptrs: datas, ranks, shapes, dtypes, descs: _descs, .. } = words;
        // (Deleted, lane w691: THE SIZING CALL'S DTYPE WORDS, this runtime's copy of the block's words with a described
        // array's element dtype in place of its MOJOLEARN_LAYOUT_STRIDED word. The sizing call takes the arrays'
        // addresses now, ABI 17: the core reads a descriptor's element dtype and a DLPack tensor's shape itself.)
        let n_arrays = word(self.arrays.len(), "the array count")?;
        let n_out = meta.outputs.len();
        let rank_max = sys::MOJOLEARN_FUNCTION_RANK_MAX as usize;
        let mut out_ranks = zeroed::<i64>(n_out, "the outputs' ranks")?;
        let mut out_shapes = zeroed::<i64>(product(n_out, rank_max)?, "the outputs' shapes")?;
        let mut out_dtypes = zeroed::<i64>(n_out, "the outputs' dtypes")?;
        let mut out_forms = zeroed::<i64>(n_out, "the outputs' call forms")?;
        let (ranks_w, shapes_w, dtypes_w, forms_w) =
            (out_ranks.as_mut_ptr(), out_shapes.as_mut_ptr(), out_dtypes.as_mut_ptr(), out_forms.as_mut_ptr());
        let id = meta.id;
        let rc = {
            // SAFETY: packed's n value arrays; n_arrays keys, data addresses (each a buffer, descriptor or managed
            // tensor an ArrayRef borrows, alive to the end of this call: `_descs` and the borrows), ranks, shape pointers
            // (each at 8 extents an ArrayRef owns) and dtype words; out_ranks / out_dtypes / out_forms n_outputs and
            // out_shapes n_outputs * 8 writable words (header, mojolearn_function_call_form). No element is read.
            unsafe {
                sys::mojolearn_function_call_form(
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
                    ranks_w,
                    shapes_w,
                    dtypes_w,
                    forms_w,
                )
            }
        };
        // lane behind-c-a (E4): ONE sizing call, the core's per-output call form (deleted: the second call
        // mojolearn_function_output_dtypes for a generated `follows` function, and this runtime's allocation rule on
        // the output's kind, its extents, its dtype and the generated nested / sizes forms)
        check("function_call_form", rc)?;
        // one buffer per output the core forms MOJOLEARN_CALL_FORM_DST; every other is kept in the RESULT, absent, or a
        // number in `values`. Each output's (kind, rank, extents, dtype, form) is read by iteration (no index can fall
        // outside the five arrays, which are n_out, n_out * RANK_MAX, n_out and n_out long).
        let mut buffers: Vec<Option<ArrayData>> = Vec::with_capacity(n_out);
        let mut dsts: Vec<*mut c_void> = Vec::with_capacity(n_out);
        let mut dst_shapes: Vec<*const i64> = Vec::with_capacity(n_out);
        let mut shapes_out: Vec<Vec<usize>> = Vec::with_capacity(n_out);
        let mut n_scalars = 0usize;
        let mut given_dtypes: Vec<Option<i64>> = Vec::with_capacity(n_out);
        // a given out='s own extent (rank 1: its length), per output; built only for a call given one (not written
        // after the pointers to it are taken below)
        let given_extents: Vec<i64> = if self.outs.is_empty() {
            Vec::new()
        } else {
            meta.outputs
                .iter()
                .map(|(name, _)| {
                    let mine = self.outs.iter().find(|(o, _, _, _)| *o == name.as_c_str());
                    mine.map_or(Ok(0), |&(_, _, len, _)| word(len, "an out= length"))
                })
                .collect::<Result<Vec<i64>>>()?
        };
        let answered =
            meta.outputs.iter().zip(&out_ranks).zip(out_shapes.chunks_exact(rank_max)).zip(&out_dtypes).zip(&out_forms);
        for (((((name, kind), &rank), extents), &dtype), &form) in answered {
            dst_shapes.push(extents.as_ptr());
            let extents = extents.get(..usize::try_from(rank).unwrap_or(0).min(rank_max)).unwrap_or_default();
            // (lane r8-cpp-rust: rank -1 is an output known after the call (read from the RESULT), never a rank-0 one:
            // its empty extents made a one-element dst the core refused, "an array's rank is 0 .. 8, got -1")
            let known: Option<Vec<usize>> =
                if rank < 0 { None } else { extents.iter().map(|&e| usize::try_from(e).ok()).collect() };
            // out= (ABI 11): this output into the caller's buffer, described by ITS OWN rank 1 and length; the core
            // refuses another element count in its words (lane core-audit3 C2; deleted, lane del2: this runtime's
            // element-count check). A scan of the one or two given outputs per call
            // A given out= goes to the core as this output's dst WHATEVER the sizing answer says (data-sized, absent,
            // by key, nested, a scalar): the core refuses one for an output it does not write into a dst, in its words
            // (lane final-core `_check_dsts`; lane final-adapt: was taken only for a known-extent ARRAY output, any
            // other given out= silently left unwritten)
            let mine = self.outs.iter().find(|(o, _, _, _)| *o == name.as_c_str());
            if let Some(&(_, p, _, given)) = mine {
                let k = dsts.len(); // (this output's index: one dst is pushed per output)
                if let (Some(slot), Some(own)) = (dst_shapes.last_mut(), given_extents.get(k)) {
                    *slot = own as *const i64;
                }
                if *kind == sys::MOJOLEARN_OUTPUT_KIND_SCALAR {
                    n_scalars += 1; // (its slot in the scalar answers kept, as for an output given no out=)
                }
                dsts.push(p);
                buffers.push(None);
                shapes_out.push(known.unwrap_or_default());
                given_dtypes.push(Some(given));
                continue;
            }
            given_dtypes.push(None);
            // every output as the core forms it (E4)
            match known {
                Some(shape) if form == sys::MOJOLEARN_CALL_FORM_DST => {
                    let count = shape.iter().try_fold(1usize, |acc, &e| product(acc, e))?;
                    let (data, p) = alloc_output(dtype, count)?;
                    dsts.push(p);
                    buffers.push(Some(data));
                    shapes_out.push(shape);
                }
                _ => {
                    if form == sys::MOJOLEARN_CALL_FORM_SCALAR {
                        n_scalars += 1;
                    }
                    dsts.push(ptr::null_mut());
                    buffers.push(None);
                    shapes_out.push(Vec::new());
                }
            }
        }
        // out= outputs: the dst dtype is the caller's buffer's (the core converts to it or refuses in words), its rank
        // the buffer's own (1: a slice; its length in given_extents)
        for ((slot, rank), given) in out_dtypes.iter_mut().zip(out_ranks.iter_mut()).zip(&given_dtypes) {
            if let Some(d) = given {
                *slot = *d;
                *rank = 1;
            }
        }
        let mut values = zeroed::<f64>(n_scalars, "the scalar outputs")?;
        values.fill(f64::NAN);
        let values_w = if values.is_empty() { ptr::null_mut() } else { values.as_mut_ptr() };
        let n_dst = word(n_out, "the output count")?;
        let n_values = word(n_scalars, "the scalar output count")?;
        let mut result = 0i64;
        let rc = {
            // SAFETY: as mojolearn_function_outputs above, plus the arrays' data pointers (caller slices of their
            // shapes and dtypes, "borrowed for the call"); dsts[k] NULL ("NULL to keep that output in the RESULT") or
            // a buffer of exactly the extents and dtype the core answered for output k, or a caller's out= slice
            // described by its own rank 1 and length (given_extents, alive to the end of this call); values n_values writable
            // doubles (NULL when n_values is 0); result a live local.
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
                    n_dst,
                    or_null(&dsts),
                    or_null(&out_ranks),
                    or_null(&dst_shapes),
                    or_null(&out_dtypes),
                    values_w,
                    n_values,
                    &mut result,
                )
            }
        };
        let result = ResultHandle(result); // freed at the end of this call, after its error text is read below
        // (lane predict-cache: a function may fit or change the estimators it is given: the kept presented forms go
        // stale, Estimator::kept_form)
        state_may_change();
        if rc != 0 {
            let mut refusal = core_error("function_call", rc);
            refusal.warnings = refused_notices();
            return Err(refusal);
        }
        let mut items = Vec::with_capacity(n_out);
        let mut scalars = values.into_iter();
        // the RESULT's kept fields, read ONCE when an output needs them (each public field read once, nested by the
        // grammar: a nested output is one item of its name; lane adapters-thin, K1 / K3)
        let mut kept: Option<Outputs> = None;
        // lane fields-form: the RESULT's ONE read (mojolearn_result_read: its fields and its form fields), made once
        // when the call kept a RESULT (was the "@present" probe, 1 to 2 calls, then the form, names and fields)
        let read = if result.0 != 0 { Some(ResultRead::new(result.0)?) } else { None };
        // lane thin8-g1 (core8): the outputs the call found absent ("@present"; empty: every one exists)
        let present = read.as_ref().and_then(|r| r.bytes_of("@present")).map(<[u8]>::to_vec).unwrap_or_default();
        let outputs = meta.outputs.iter().zip(buffers).zip(shapes_out).zip(&out_dtypes).zip(&given_dtypes);
        for (k, (((((name, kind), buffer), shape), &dtype), given)) in outputs.enumerate() {
            if present.get(k) == Some(&0) {
                if *kind == sys::MOJOLEARN_OUTPUT_KIND_SCALAR {
                    scalars.next(); // (an absent scalar keeps its place in `values`)
                }
                continue; // absent for these values, as the core found it
            }
            if given.is_some() {
                continue; // out=: written into the caller's buffer
            }
            let shown = name.to_string_lossy().into_owned();
            if *kind == sys::MOJOLEARN_OUTPUT_KIND_SCALAR {
                // every scalar keeps its place in `values`; one absent for these values answers dtype -1
                let v = scalars.next().unwrap_or(f64::NAN);
                if dtype == sys::MOJOLEARN_DTYPE_BOOL {
                    // thin6-core M3: a flag (has_bf16's available) by the core's dtype word (deleted, lane thin6-g1:
                    // the generated `boolean` form from the manifest's bool_outputs)
                    items.push((shown, FunctionOutput::Bool(v != 0.0)));
                } else if dtype >= 0 {
                    items.push((shown, FunctionOutput::Scalar(v)));
                }
                continue;
            }
            match (buffer, read.as_ref()) {
                (Some(data), _) => items.push((shown, FunctionOutput::Array(NdArray { shape, data, dtype, unit: -1 }))),
                (None, Some(read)) => {
                    // a TEXT field (ABI 10) as its texts, a None field (ABI 11) absent, a nested one whole, any other
                    // as an array
                    if kept.is_none() {
                        kept = Some(read_fields_in(read, &[], false)?);
                    }
                    if let Some(field) = kept.as_mut().and_then(|k| k.take(&shown)) {
                        items.push((shown, field));
                    }
                }
                (None, None) => {} // absent for these values
            }
        }
        if let Some(rest) = kept {
            // every public RESULT field no output of the function names, by its own name, as the C runner reads any
            // field (the Mojo adapter's every_field; Go's function call): from the RESULT's one read above, nothing more
            // read (lowbit.pack's w and b, deeponet_backward's branch_weights_0: "no output w")
            let named = |n: &str| meta.outputs.iter().any(|(o, _)| o.to_bytes() == n.as_bytes());
            items.extend(rest.items.into_iter().filter(|(n, _)| !n.starts_with('@') && !named(n.as_str())));
        }
        // ABI 11: a function's WARNINGS are on its RESULT (mojolearn_result_notice); no RESULT, none kept
        let warnings = if result.0 != 0 { read_notices(result.0)? } else { Vec::new() };
        if !cell.forms.is_empty() {
            // lane forms-a (plan.container_of): containers and splits, once per call
            apply_forms(&mut items, cell.forms, read.as_ref())?;
        }
        Ok(Outputs { shared: None, items, warnings })
    }
}

/// The check of a result object of class `class` (Python's `result.check()`).
pub fn check_result_object(class: &str) -> Result<Outputs> {
    // genfix3 G3-3: the check of a RESULT OBJECT (Python's OptimizeResult, QPResult, OverlapResult ... .check()): it
    // answers from no fitted model, so nothing is compared; the core's report says why, in its words (the check
    // function with estimator None and the result object's class name)
    call_function("check", &[], &[("estimator", Value::None), ("result_class", Value::Text(class.to_owned()))])
}

/// The functions [`call_function`] was called with, by path: found and described once per process.
static FOUND_BY_PATH: Mutex<Vec<(CString, FunctionMeta)>> = Mutex::new(Vec::new());

/// Calls the public function at `path` (`"metrics.r2_score"`) by name, with arrays and values by their Python names
/// (the generated wrappers do the same with the path found once). Each array is a [`FunctionArray`]: one the function
/// reads is an [`ArrayRef`] (`("x", ArrayRef::new(&x, &[n])?.into())`), one it writes in place (`nn.init`'s tensor,
/// `clip_grad_norm_`'s gradients, an `out=`) an [`ArrayMut`] (`("tensor", ArrayMut::new(&mut w, &[r, c])?.into())`).
/// A shared `ArrayRef` given for an array the function writes is refused here, before the core is reached (audit
/// w682d: the call by path took every array as an `ArrayRef`, so a read-only slice there was written through); the
/// generated wrappers refuse it at compile time.
pub fn call_function(path: &str, arrays: &[(&str, FunctionArray<'_>)], values: &[(&str, Value)]) -> Result<Outputs> {
    // audit w682d: the arrays this function writes (the manifest's "inplace", generated), read once per call by path
    // (before the library is reached at all: no find, no call)
    if let Some(keys) = crate::functions::WRITTEN_ARRAYS.iter().find(|(p, _)| *p == path).map(|(_, keys)| *keys) {
        for (k, a) in arrays {
            if matches!(a, FunctionArray::Read(_)) && keys.contains(k) {
                return Err(Error::adapter("TypeError", format!(
                    "{path}: {k} is written in place; give it as an ArrayMut (a mutable borrow: \
                     FunctionArray::Write), not a shared ArrayRef")));
            }
        }
    }
    let path = c_string(path, "a function path")?;
    // lane adapters-cost: each path is found and described ONCE per process and kept (was mojolearn_function_find,
    // _describe and two _function_output reads per output on every call); a refusal is not kept
    let known = FOUND_BY_PATH
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|(p, _)| p.as_c_str() == path.as_c_str())
        .map(|(_, m)| m.clone());
    let meta = match known {
        Some(m) => m,
        None => {
            let m = find_function(&path)?;
            FOUND_BY_PATH.lock().unwrap_or_else(PoisonError::into_inner).push((path.clone(), m.clone()));
            m
        }
    };
    // (lane thin3-g1: `forms` was missing here, a compile error since lane forms-a added the field)
    let named = crate::functions::NUMBER_ARRAYS.iter().find(|(p, _)| *p == path.as_c_str());
    let numbers: &'static [&'static CStr] = match named {
        Some(&(_, names)) => names,
        None => &[],
    };
    let cell = FunctionCell { path: c"", forms: &[], numbers, meta: OnceLock::new() };
    let _ = cell.meta.set(Ok(meta));
    let mut call = FunctionCall::new();
    for (k, a) in arrays {
        let array = match a {
            FunctionArray::Read(r) => *r,
            FunctionArray::Write(m) => m.array(),
        };
        call.arrays.push((Cow::Owned(c_string(k, "an array name")?), array));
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

// ---- the admit call form and the wave-1 values (lane wire-gen, 2026-12-07) ----------------------------------------
//
// docs/plans/SCHEMA_READER_SPEC.md C52-C59 and docs/plans/WIRE_WAVE1_CONTRACT.md A3 (ABI 13, wire-core): a method run by
// a typed core admission (ops.Session, a block, a tokenizer, the byte language model, the Hugging Face readers) is ONE
// mojolearn_member_call_named with no X, its values by name, its ARRAY BLOCK (the declared arrays in order, a variadic
// list last; named arrays with their keys), one dst per output of kind tensor / int (one int64) or state (two int64:
// family, handle) and a RESULT for tensors / data outputs. Nothing here names a method or an output: the generated
// code passes the manifest's output kinds. Cost (Care): one C call; the arrays borrowed (no copy).

/// MOJOLEARN_VALUE_BYTES (ABI 13, wire-core): written as a number until every build's header declares it.
const VALUE_BYTES: i64 = 15;

/// One output of an admit call (lane wire-gen, C55), in the method's output order.
#[derive(Debug)]
// a handful per admit call: a Box<Estimator> would only change the type callers match on
#[allow(clippy::large_enum_variant)]
pub enum AdmitOutput {
    /// A session tensor id (kind "tensor") or an exact integer (kind "int").
    Word(i64),
    /// A new object (kind "state"): an estimator of its own class, which the caller owns.
    State(Estimator),
    /// A RESULT field (kinds "tensors", "data"), read by name: see [`AdmitResult::outputs`].
    Field,
    /// A number (kind "scalar"): see [`AdmitResult::value`].
    Scalar,
    /// Nothing (kinds "self", "none", or a "state" output the call did not make).
    Nothing,
}

/// What one admit call answers: its outputs in order, the RESULT fields by name, the scalar.
#[derive(Debug)]
pub struct AdmitResult {
    /// The outputs, in the method's order.
    pub items: Vec<AdmitOutput>,
    /// The RESULT's fields (tensors and data outputs).
    pub outputs: Outputs,
    /// A scalar output's value (NaN when the method has none).
    pub value: f64,
}

impl AdmitResult {
    /// Output `k`'s word (a tensor id, an int), or an error when it is no word.
    pub fn word(&self, k: usize) -> Result<i64> {
        match self.items.get(k) {
            Some(AdmitOutput::Word(w)) => Ok(*w),
            _ => Err(Error::adapter("RuntimeError", format!("output {k} of the call is no tensor id or integer"))),
        }
    }

    /// Output `k`'s new object, taken out of the result.
    pub fn take_state(&mut self, k: usize) -> Result<Estimator> {
        match self.items.get_mut(k).map(|o| std::mem::replace(o, AdmitOutput::Nothing)) {
            Some(AdmitOutput::State(e)) => Ok(e),
            _ => Err(Error::adapter("RuntimeError", format!("output {k} of the call made no object"))),
        }
    }
}

/// A tensor of a `Session` (its id, as the session's methods answer and take one) where a function of the library takes an
/// array or a value: `functions::fft::rfft(SessionTensor(x)).n(Some(8)).call_in(&session)?`, and where an estimator of the
/// session does ([`SessionEstimator`]). The function's `call` reads arrays, and refuses one in the core's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionTensor(pub i64);

impl SessionTensor {
    /// In a required array's place: the array is given by its name instead, a sparse matrix or numbers of the call
    /// itself: `spsolve(SessionTensor::BY_NAME, b).keyword("A", Value::sparse_tensor(data, indices, indptr, shape, "csr"))`.
    pub const BY_NAME: SessionTensor = SessionTensor(i64::MIN);
}

/// The dtype word of an [`ArrayRef`] that is a session's tensor: no dtype of the core, which refuses it before it reads
/// anything ([`FunctionCall::run`] tests nothing for it).
const SESSION_TENSOR: i64 = 250;
static SESSION_TENSOR_DATA: [u64; 1] = [0];

impl From<SessionTensor> for ArrayRef<'_> {
    fn from(t: SessionTensor) -> Self {
        let mut shape = [0i64; 8];
        shape[0] = 1;
        shape[7] = t.0; // (the id, past the one axis: never an extent)
        ArrayRef { data: SESSION_TENSOR_DATA.as_ptr().cast::<c_void>(), rank: 1, shape, dtype: SESSION_TENSOR, _borrow: PhantomData, beside: None }
    }
}

impl From<SessionTensor> for Value {
    fn from(t: SessionTensor) -> Value {
        Value::Tensor(t.0)
    }
}

/// The arrays of one call in a session: its array block, which its arguments name by place ([`Value::ArrayItem`]).
type SessionBlock<'a> = Vec<Option<ArrayRef<'a>>>;
/// The one method of a session that calls what a path names (its block, its options).
pub(crate) type SessionCall<'s> = dyn Fn(&[Option<ArrayRef<'_>>], &Options<'_>) -> Result<AdmitResult> + 's;

/// An array argument of a call in a session: a tensor of it, or an array of the caller's, one entry of the block.
fn session_item<'a>(a: ArrayRef<'a>, block: &mut SessionBlock<'a>) -> Value {
    if a.dtype == SESSION_TENSOR {
        return Value::Tensor(a.shape[7]);
    }
    block.push(Some(a));
    let item = Value::ArrayItem(block.len() - 1);
    let Some(b) = a.beside else {
        return item;
    };
    // (lane w1325: an object's array under the core's mark, with what goes with it)
    let mut named = vec![("@held".to_owned(), item)];
    for goes in b.goes {
        // small-loop(what goes with one object)
        match goes {
            crate::objects::Goes::Array(name, held) => {
                if let Some(more) = b.held.lent(held) {
                    block.push(Some(more));
                    named.push((name.to_string_lossy().into_owned(), Value::ArrayItem(block.len() - 1)));
                }
            }
            crate::objects::Goes::Value(name, value) => named.push((name.to_string_lossy().into_owned(), value.value())),
        }
    }
    Value::Map(named)
}

/// An array a value holds, as the block takes it (`_holds`: the value, which outlives the call).
fn session_view<'v>(_holds: &'v Value, data: *const c_void, extents: &[i64], dtype: i64) -> ArrayRef<'v> {
    let mut shape = [0i64; 8];
    for (slot, e) in shape.iter_mut().zip(extents) {
        *slot = *e;
    }
    ArrayRef { data, rank: extents.len().min(8) as i64, shape, dtype, _borrow: PhantomData, beside: None }
}

/// A value of a call in a session as a node of its arguments: an array it holds an entry of the block, a list of texts, of
/// tensors or of estimators the list it is; any other as it is.
fn session_value<'v>(v: &'v Value, block: &mut SessionBlock<'v>) -> Result<Value> {
    let extents = |n: usize, cols: usize| if cols > 0 { vec![(n / cols) as i64, cols as i64] } else { vec![n as i64] };
    let nested = |n: &Nested| match n {
        Nested::Drop => Value::Text("drop".to_owned()),
        Nested::Passthrough => Value::Text("passthrough".to_owned()),
        state => Value::Estimator(state.clone()),
    };
    let array = match v {
        Value::Array { data, cols } => {
            session_view(v, data.as_ptr().cast::<c_void>(), &extents(data.len(), *cols), sys::MOJOLEARN_DTYPE_F64)
        }
        Value::Integers { data, cols } => {
            session_view(v, data.as_ptr().cast::<c_void>(), &extents(data.len(), *cols), sys::MOJOLEARN_DTYPE_I64)
        }
        Value::DateTimes { ns, cols } => {
            session_view(v, ns.as_ptr().cast::<c_void>(), &extents(ns.len(), *cols), sys::MOJOLEARN_DTYPE_DATETIME_NS)
        }
        Value::Float32 { data, cols } => {
            session_view(v, data.as_ptr().cast::<c_void>(), &extents(data.len(), *cols), sys::MOJOLEARN_DTYPE_F32)
        }
        Value::Bools(data) => ArrayRef::bools(data, &[data.len()])?,
        Value::Shaped { bytes, dtype, shape, .. } => session_view(v, bytes.as_ptr().cast::<c_void>(), shape, *dtype),
        Value::Texts(items) => return Ok(Value::List(items.iter().cloned().map(Value::Text).collect())),
        Value::TextColumn { bytes, offsets } => {
            let text = |w: &[i64]| String::from_utf8_lossy(&bytes[w[0] as usize..w[1] as usize]).into_owned();
            return Ok(Value::List(offsets.windows(2).map(|w| Value::Text(text(w))).collect()));
        }
        Value::Tensors(ids) => return Ok(Value::List(ids.iter().copied().map(Value::Tensor).collect())),
        Value::EstimatorList { names: None, items } => return Ok(Value::List(items.iter().map(nested).collect())),
        Value::EstimatorList { names: Some(names), items } => {
            let pair = |(name, item): (&String, &Nested)| Value::Tuple(vec![Value::Text(name.clone()), nested(item)]);
            return Ok(Value::List(names.iter().zip(items).map(pair).collect()));
        }
        Value::List(items) => return Ok(Value::List(session_values(items, block)?)),
        Value::Tuple(items) => return Ok(Value::Tuple(session_values(items, block)?)),
        Value::Map(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (name, value) in entries {
                out.push((name.clone(), session_value(value, block)?)); // small-loop(one mapping's members)
            }
            return Ok(Value::Map(out));
        }
        other => return Ok(other.clone()),
    };
    Ok(session_item(array, block))
}

fn session_values<'v>(items: &'v [Value], block: &mut SessionBlock<'v>) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(session_value(item, block)?); // small-loop(one list argument's items)
    }
    Ok(out)
}

/// THE ONE CALL a session makes of what `path` names, its arguments by position and by name. The core binds them.
fn session_call(call: &SessionCall<'_>, path: &str, block: &[Option<ArrayRef<'_>>], positional: Vec<Value>, named: Vec<(String, Value)>) -> Result<SessionAnswer> {
    let mut options = Options::new().keyword("function", Value::Text(path.to_owned()));
    if !positional.is_empty() {
        options = options.keyword("positional", Value::List(positional));
    }
    if !named.is_empty() {
        options = options.keyword("arguments", Value::Map(named));
    }
    SessionAnswer::of(call(block, &options)?)
}

impl FunctionCall<'_> {
    /// lane w885: this call made in a session: every array (a tensor of it, or an array as `call` takes it) and every value
    /// as it was given, by their names. `call` is the session's one call.
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has a Session
    pub(crate) fn run_in(&self, cell: &FunctionCell, call: &SessionCall<'_>) -> Result<SessionAnswer> {
        if let Some(e) = self.error.as_ref().or(self.params.error.as_ref()) {
            return Err(e.clone());
        }
        let refuse = |what: &str| Err(Error::adapter("TypeError", format!("{}: {what}", cell.path.to_string_lossy())));
        if !self.outs.is_empty() {
            return refuse("a function in a session answers new tensors: leave its out= out");
        }
        let mut block = SessionBlock::new();
        let mut arrays: Vec<(String, Vec<Value>)> = Vec::new();
        for (key, a) in &self.arrays {
            // small-loop(the call's arrays: a list's items under one name)
            if a.dtype == SESSION_TENSOR && a.shape[7] == SessionTensor::BY_NAME.0 {
                continue;
            }
            let key = key.to_string_lossy().into_owned();
            let item = session_item(*a, &mut block);
            match arrays.iter_mut().find(|(k, _)| *k == key) {
                Some((_, items)) => items.push(item),
                None => arrays.push((key, vec![item])),
            }
        }
        let mut named: Vec<(String, Value)> = arrays
            .into_iter()
            .map(|(key, mut items)| {
                let value = if items.len() == 1 { items.remove(0) } else { Value::List(items) };
                (key, value)
            })
            .collect();
        for (key, value) in &self.params.entries {
            named.push((key.to_string_lossy().into_owned(), session_value(value, &mut block)?)); // small-loop(the values)
        }
        session_call(call, &cell.path.to_string_lossy(), &block, Vec::new(), named)
    }
}

/// What a call answers in a `Session` (lane w885): its tensors in the reference's order, and their names beside them (a
/// part of one output as "name.part": a sparse matrix's "lap.indptr").
#[derive(Clone, Debug, PartialEq)]
pub struct SessionAnswer {
    /// The tensors' ids.
    pub tensors: Vec<i64>,
    /// Their names. A name that ends in ".@texts" is an answer of texts (`get_feature_names_out`, `feature_names_in_`, the
    /// labels of a fit on texts): the session's `function_value` of its tensor answers them.
    pub names: Vec<String>,
    /// The class of each that is an estimator ("" for an array): [`SessionEstimator::model`].
    pub classes: Vec<String>,
    /// The tensor that is, from this call on, the estimator it was made on (`fit`); None for a call that left it as it was.
    pub state: Option<i64>,
}

impl SessionAnswer {
    /// Tensor `k`, in the reference's order, to give to the next function.
    pub fn tensor(&self, k: usize) -> Option<SessionTensor> {
        self.tensors.get(k).copied().map(SessionTensor)
    }

    /// The answer of that call: the core's outputs "outputs", "names", "leading", "classes" and, last, "state" (the state's
    /// place among the tensors, from 1; 0 none).
    fn of(result: AdmitResult) -> Result<SessionAnswer> {
        let tensors = match result.outputs.array("outputs").map(NdArray::data) {
            Some(ArrayData::I64(ids)) => ids.clone(),
            _ => Vec::new(),
        };
        let texts = |name: &str| result.outputs.texts(name).map(<[String]>::to_vec).unwrap_or_default();
        let mut answer = SessionAnswer { tensors, names: texts("names"), classes: texts("classes"), state: None };
        let place = usize::try_from(result.word(result.items.len().saturating_sub(1))?).unwrap_or(0);
        if place > 0 && place <= answer.tensors.len() && place <= answer.names.len() && place <= answer.classes.len() {
            answer.state = Some(answer.tensors.remove(place - 1));
            answer.names.remove(place - 1);
            answer.classes.remove(place - 1);
        }
        Ok(answer)
    }

    /// The tensor named `name`.
    pub fn get(&self, name: &str) -> Option<i64> {
        self.names.iter().position(|n| n == name).and_then(|k| self.tensors.get(k).copied())
    }
}

/// A class's builder, which [`SessionEstimator`]s are made from: `session.make(PCA::builder().n_components(3))?`.
pub trait SessionClass {
    #[doc(hidden)]
    fn settings(self) -> (&'static CStr, Params);
}

/// One argument of an estimator's method in a session: a tensor of it ([`SessionTensor`]), another of its estimators, an
/// array of the caller's ([`ArrayRef`], borrowed for the call), or any [`Value`].
#[derive(Clone, Debug)]
pub struct SessionArg<'a>(SessionGiven<'a>);

#[derive(Clone, Debug)]
enum SessionGiven<'a> {
    Value(Value),
    Array(ArrayRef<'a>),
}

impl From<SessionTensor> for SessionArg<'_> {
    fn from(t: SessionTensor) -> Self {
        SessionArg(SessionGiven::Value(Value::Tensor(t.0)))
    }
}

impl From<&SessionEstimator<'_>> for SessionArg<'_> {
    fn from(e: &SessionEstimator<'_>) -> Self {
        SessionArg(SessionGiven::Value(Value::Tensor(e.tensor)))
    }
}

/// An estimator of a session as a setting of another: `session.make(GridSearchCV::builder().estimator(&ridge).param_grid(..))?`.
/// It goes there as it is, its fit with it.
impl From<&SessionEstimator<'_>> for Value {
    fn from(e: &SessionEstimator<'_>) -> Value {
        Value::Tensor(e.tensor)
    }
}

impl<'a> From<ArrayRef<'a>> for SessionArg<'a> {
    fn from(a: ArrayRef<'a>) -> Self {
        SessionArg(SessionGiven::Array(a))
    }
}

impl From<Value> for SessionArg<'_> {
    fn from(v: Value) -> Self {
        SessionArg(SessionGiven::Value(v))
    }
}

/// The call of what `path` names, a function, a class or a class's member, as its reference writes it: `args` by position
/// after `first`, `options` its keywords and its arrays by name.
pub(crate) fn session_path<'a, A: Into<SessionArg<'a>>>(call: &SessionCall<'_>, path: &str, first: Vec<Value>, args: impl IntoIterator<Item = A>, options: &Options<'_>) -> Result<SessionAnswer> {
    if let Some(e) = &options.keywords.error {
        return Err(e.clone());
    }
    let args: Vec<SessionArg<'a>> = args.into_iter().map(Into::into).collect();
    let mut block = SessionBlock::new();
    let mut positional = first;
    for arg in &args {
        // small-loop(the call's arguments)
        positional.push(match &arg.0 {
            SessionGiven::Value(v) => session_value(v, &mut block)?,
            SessionGiven::Array(a) => session_item(*a, &mut block),
        });
    }
    let mut named = Vec::new();
    for (key, value) in &options.keywords.entries {
        named.push((key.to_string_lossy().into_owned(), session_value(value, &mut block)?)); // small-loop(as above)
    }
    for (key, a) in &options.refs {
        named.push((key.clone(), session_item(*a, &mut block))); // small-loop(as above)
    }
    session_call(call, path, &block, positional, named)
}

/// An estimator of a `Session`: `let mut pca = session.make(PCA::builder().n_components(3))?; pca.fit([x])?;
/// let z = pca.transform([x])?;` (`x` a [`SessionTensor`]). Its methods take what the class's take, in the reference's
/// order, each place a [`SessionArg`], and answer tensors: each call is a node of the session. Its state is a value of the
/// session too, so a saved program carries it. The core binds the arguments, and refuses what the class does not have in
/// its own words.
#[derive(Clone)]
pub struct SessionEstimator<'s> {
    call: std::rc::Rc<SessionCall<'s>>,
    class: String,
    tensor: i64,
}

impl fmt::Debug for SessionEstimator<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SessionEstimator({} in tensor {})", self.class, self.tensor)
    }
}

impl<'s> SessionEstimator<'s> {
    /// No argument, for a method that takes none: `pca.get_covariance(SessionEstimator::NONE)?`.
    pub const NONE: [SessionTensor; 0] = [];

    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has a Session
    pub(crate) fn made(call: std::rc::Rc<SessionCall<'s>>, builder: impl SessionClass) -> Result<SessionEstimator<'s>> {
        let (class, settings) = builder.settings();
        if let Some(e) = &settings.error {
            return Err(e.clone());
        }
        let mut block = SessionBlock::new();
        let mut named = Vec::with_capacity(settings.entries.len());
        for (key, value) in &settings.entries {
            named.push((key.to_string_lossy().into_owned(), session_value(value, &mut block)?)); // small-loop(the settings)
        }
        let answer = session_call(&*call, &class.to_string_lossy(), &block, Vec::new(), named)?;
        SessionEstimator::of(call, &answer, 0)
    }

    /// The class at `path` made by its settings as its reference takes them (`Session::make_at`).
    #[allow(dead_code)] // a target of the GENERATED wrappers: used when the manifest has a Session
    pub(crate) fn made_at<'a, A: Into<SessionArg<'a>>>(call: std::rc::Rc<SessionCall<'s>>, path: &str, args: impl IntoIterator<Item = A>, options: &Options<'_>) -> Result<SessionEstimator<'s>> {
        let answer = session_path(&*call, path, Vec::new(), args, options)?;
        SessionEstimator::of(call, &answer, 0)
    }

    /// The estimator that is tensor `k` of an answer.
    fn of(call: std::rc::Rc<SessionCall<'s>>, answer: &SessionAnswer, k: usize) -> Result<SessionEstimator<'s>> {
        match (answer.classes.get(k), answer.tensors.get(k)) {
            (Some(class), Some(tensor)) if !class.is_empty() => Ok(SessionEstimator { call, class: class.clone(), tensor: *tensor }),
            _ => Err(Error::adapter("TypeError", format!("output {k} of the call is no estimator"))),
        }
    }

    /// The class's name.
    pub fn class_name(&self) -> &str {
        &self.class
    }

    /// The tensor of the session that is the estimator now.
    pub fn tensor(&self) -> SessionTensor {
        SessionTensor(self.tensor)
    }

    /// The call of member `name` of the class: `args` by position, `options` its keywords and its arrays by name.
    pub fn call<'a, A: Into<SessionArg<'a>>>(&mut self, name: &str, args: impl IntoIterator<Item = A>, options: &Options<'_>) -> Result<SessionAnswer> {
        let path = format!("{}.{name}", self.class);
        let answer = session_path(&*self.call, &path, vec![Value::Tensor(self.tensor)], args, options)?;
        if let Some(state) = answer.state {
            self.tensor = state;
        }
        Ok(answer)
    }

    /// A fitted attribute, by its name.
    pub fn attribute(&mut self, name: &str) -> Result<SessionAnswer> {
        self.call(name, Self::NONE, &Options::new())
    }

    /// A fitted attribute that is an estimator (`search.model("best_estimator_", 0)?`), or item `k` of one that is a list.
    pub fn model(&mut self, name: &str, k: usize) -> Result<SessionEstimator<'s>> {
        let answer = self.attribute(name)?;
        SessionEstimator::of(self.call.clone(), &answer, k)
    }
}

impl Estimator {
    /// An admit method (C59) by its MethodInfo: `arrays` the array block (None: an absent optional array), `keys` the
    /// caller's array names for a named block, `kinds` the outputs' C55 kinds in order.
    pub(crate) fn call_admit(&self, info: MethodInfo, arrays: &[Option<ArrayRef<'_>>], keys: Option<&[&str]>, kinds: &[&str], options: Option<&Options<'_>>) -> Result<AdmitResult> {
        self.call_admit_with(info, arrays, keys, kinds, options, &[])
    }

    /// [`Estimator::call_admit`] with values the generated method adds beside the caller's options (adapters4, genfix4
    /// G4-2: the estimator param whose held arrays the block passes, as its estimator value), packed in the same one
    /// pass (nothing copied).
    pub(crate) fn call_admit_with(&self, info: MethodInfo, arrays: &[Option<ArrayRef<'_>>], keys: Option<&[&str]>, kinds: &[&str], options: Option<&Options<'_>>, extra: &[(&'static CStr, Value)]) -> Result<AdmitResult> {
        let mut packed = match options {
            Some(o) => Packed::params(&o.keywords)?,
            None => Packed::empty(),
        };
        for (key, value) in extra {
            packed.keys.push(key.as_ptr());
            packed.push(value)?;
        }
        let n = arrays.len();
        // (the one builder, ArrayBlock::push_ref: a BOOL array as its strided descriptor, reserved for every array; an
        // absent optional one NULL, rank 0)
        let mut declared = ArrayBlock::with_refs(n);
        for a in arrays {
            // driver-loop: over the method's declared arrays (a few)
            declared.push_ref(a.as_ref());
        }
        let ArrayBlock { mut ptrs, mut ranks, mut dtypes, mut shapes, descs, .. } = declared;
        // lane adopt-rust-mojo (call_admit's keyword arrays, core-forms "FOR THE CORE LANE"): the CALLER'S keyword and
        // named arrays ([`Options::keyword_array`] / [`Options::array`]) follow the declared ones in the same block, by
        // name; the declared ones are then positional with key "" (member_array_block: positional entries before named
        // ones). Was: only the declared arrays were sent, the caller's own dropped. Without caller arrays the block is
        // as before (keys NULL for a positional block). Built once per call; no element copied.
        let kw = ArrayBlock::of(options)?;
        let mut ckeys: Vec<CString> = match keys {
            Some(k) => k.iter().map(|s| c_string(s, "an array name")).collect::<Result<_>>()?,
            None => Vec::new(),
        };
        if kw.n() > 0 && ckeys.is_empty() {
            ckeys = vec![CString::default(); n];
        }
        let mut key_ptrs: Vec<*const c_char> = ckeys.iter().map(|c| c.as_ptr()).collect();
        if kw.n() > 0 {
            // (kw's pointers point into kw and the options' borrowed arrays: both alive past the call)
            key_ptrs.extend_from_slice(&kw.key_ptrs);
            ptrs.extend_from_slice(&kw.ptrs);
            ranks.extend_from_slice(&kw.ranks);
            shapes.extend_from_slice(&kw.shapes);
            dtypes.extend_from_slice(&kw.dtypes);
        }
        let mut words: Vec<[i64; 2]> = vec![[0, 0]; kinds.len()];
        let one = [1i64];
        let two = [2i64];
        let mut dsts: Vec<*mut c_void> = Vec::with_capacity(kinds.len());
        let mut dranks: Vec<i64> = Vec::with_capacity(kinds.len());
        let mut dshapes: Vec<*const i64> = Vec::with_capacity(kinds.len());
        let mut ddtypes: Vec<i64> = Vec::with_capacity(kinds.len());
        for (k, kind) in kinds.iter().enumerate() {
            let (dst, shape) = match *kind {
                "tensor" | "int" => (words[k].as_mut_ptr().cast::<c_void>(), one.as_ptr()),
                "state" => (words[k].as_mut_ptr().cast::<c_void>(), two.as_ptr()),
                _ => (ptr::null_mut(), ptr::null()),
            };
            dsts.push(dst);
            dranks.push(if dst.is_null() { 0 } else { 1 });
            dshapes.push(shape);
            ddtypes.push(sys::MOJOLEARN_DTYPE_I64);
        }
        // (audit of lane behind-c-a: the one call, Estimator::invoke, the admit method's declared arrays as its block
        // (positional when no keys: key_ptrs empty, NULL), one int64 dst per output; no X, no y, no weights (an admit
        // method takes none). Deleted: this function's own unsafe call)
        let block = ArrayBlock {
            keys: ckeys,
            key_ptrs,
            ptrs,
            ranks,
            extents: Vec::new(),
            shapes,
            dtypes,
            descs,
        };
        let mut value = f64::NAN;
        let result = self.invoke(info.op, info.flags(), &View::none(), &YArg::none(), (ptr::null(), 0, 0), packed, &block,
                                 DstBlock::of(&dsts, &dranks, &dshapes, &ddtypes), &mut value)?;
        drop(block); // (alive past the call: its pointers are read during it)
        drop(kw); // (the caller's arrays' block, alive past the call as well)
        let mut items = Vec::with_capacity(kinds.len());
        for (k, kind) in kinds.iter().enumerate() {
            items.push(match *kind {
                "tensor" | "int" => AdmitOutput::Word(words[k][0]),
                "state" if words[k][1] != 0 => {
                    AdmitOutput::State(Estimator::adopt_minted(words[k][0], words[k][1], Params::new(), false)?)
                }
                "tensors" | "data" => AdmitOutput::Field,
                "scalar" => AdmitOutput::Scalar,
                _ => AdmitOutput::Nothing,
            });
        }
        let outputs = if result.0 == 0 { Outputs::default() } else { read_fields(result.0)? };
        Ok(AdmitResult { items, outputs, value })
    }
}

// (Deleted, thin4-g1: `ragged_bytes`, the join of a ragged X's items into one X and its lengths y: the core joins the
// items the generated method sends as the call's array list, Estimator::call_ragged_bytes / call_ragged_ids.)

// ---- the wave-4 forms (lane forms-a, 2026-12-08) -------------------------------------------------------------------
//
// Each form is decided ONCE in the plan layer (tools/ops/adapter_templates/plan.py) and rendered here from the same
// plan entries the Python, Julia and R runtimes read: a CONTAINER (plan.container_of: a Vec of the item type, a tuple of
// mixed items, one per row, a Vec of (key, value) pairs by keys_from, a CSR record, a flat output cut by its lengths
// output), the FOLDS value ([`Value::fold_pairs`]), the lent float32 view ([`SharedF32`]), the ABI 15 reads
// (get_param_times, attribute_shape_n: in place above) and THE RECORD SENT AS ITS PARTS ([`record_part`]). Element by
// element in the stated type, nothing computed. Cost: one pass over the elements of one read (per accessor call, as
// Python's per read); a split copies the flat output once into its items (Rust owns each).

// (Deleted, lane thin6-g1 after thin6-core M1: `Item` and `item_of`, the items of a FUNCTION output's container the
// adapter presented (causal's band, fold_sizes' rows): the core nests those outputs now, read by the one nested
// reader as FunctionOutput::List / Tuple.)

impl ArrayData {
    // (Deleted, lane behind-c-a: `reals`, the f64 conversion loop of a CSR RESULT's values: the core converts them,
    // field_as / sparse_of.)

    /// Its elements as i64, one pass (None for bytes).
    fn wholes(&self) -> Option<Vec<i64>> {
        match self {
            ArrayData::F32(v) => Some(v.iter().map(|&x| x as i64).collect()),
            ArrayData::F64(v) => Some(v.iter().map(|&x| x as i64).collect()),
            ArrayData::I32(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            ArrayData::I64(v) => Some(v.clone()),
            ArrayData::U8(_) => None,
        }
    }
}

impl Estimator {
    /// A CONTAINER ATTRIBUTE (lane adapters-thin, K4: the schema's tuple / list / csr container, which
    /// mojolearn_estimator_attribute_form answers MOJOLEARN_PRESENT_RESULT): ONE mojolearn_estimator_result read by the
    /// one nested reader, as the core nested it (each item in its stated type, a row's width, a CSR's shape: the
    /// core's): a [`FunctionOutput::List`] / [`FunctionOutput::Tuple`] of items, a [`FunctionOutput::Sparse`], or
    /// [`FunctionOutput::None`]. (Deleted: tuple_of, tuple_rows, rows_of, output_reals / _wholes, attribute_csr.)
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) fn attribute_nested(&self, attribute: &CStr) -> Result<FunctionOutput> {
        let mut result = 0i64;
        let state = self.state;
        let rc = self.locked(&[], || {
            // SAFETY: a live state; a NUL-terminated name; result a live local ("result may NOT be NULL").
            unsafe { sys::mojolearn_estimator_result(state, attribute.as_ptr(), &mut result) }
        });
        let result = ResultHandle(result);
        check("estimator_result", rc)?;
        read_nested(result.0)
    }
}

/// One window call of a [`Windows`]: (start, count) -> that window's (train, test) splits (clippy type_complexity).
pub(crate) type WindowCall<'s> = Box<dyn FnMut(i64, i64) -> Result<Vec<(NdArray, NdArray)>> + 's>;

/// AN ANSWER READ A WINDOW AT A TIME (lane adapters-thin, leftover; the manifest's "iterated": LeavePOut.split over
/// split_window): Python's generator as Rust walks it, an iterator whose each item is one window call's splits (at most
/// `chunk`), each one (train, test) pair of int64 index arrays as the core answers them (lane thin3-g1: the window
/// RESULT's pairs, moved out, no copy); the total is the core's (one count call, made when it is made). Nothing is
/// computed here.
pub struct Windows<'s> {
    window: WindowCall<'s>,
    total: i64,
    chunk: i64,
    start: i64,
}

impl<'s> Windows<'s> {
    /// thin4-g1: `window` answers a window's (train, test) splits (the generated window method, [`split_pairs`]).
    pub(crate) fn new(window: WindowCall<'s>, total: i64, chunk: i64) -> Windows<'s> {
        Windows { window, total, chunk: chunk.max(1), start: 0 }
    }

    /// The number of splits in all (the core's count).
    pub fn total(&self) -> i64 {
        self.total
    }
}

impl Iterator for Windows<'_> {
    type Item = Result<Vec<(NdArray, NdArray)>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.start >= self.total {
            return None;
        }
        let out = (self.window)(self.start, self.chunk);
        self.start += self.chunk;
        Some(out)
    }
}

/// A splitter's answer as its (train, test) pairs (thin4-g1: every splitter's split and split_window, manifest
/// "pairs"): the core's root "" LIST of TUPLEs of two arrays, moved out (no copy, nothing cut here; deleted: the four
/// flat outputs train / train_ends / test / test_ends).
pub(crate) fn split_pairs(mut out: Outputs) -> Result<Vec<(NdArray, NdArray)>> {
    let bad = || Error::adapter("RuntimeError", "mojolearn core answered a split that is not a list of (train, test) pairs");
    let Some(FunctionOutput::List(splits)) = out.take("") else {
        return Err(bad());
    };
    splits
        .into_iter()
        .map(|split| match split {
            FunctionOutput::Tuple(pair) => {
                let mut pair = pair.into_iter();
                match (pair.next(), pair.next(), pair.next()) {
                    (Some(FunctionOutput::Array(train)), Some(FunctionOutput::Array(test)), None) => Ok((train, test)),
                    _ => Err(bad()),
                }
            }
            _ => Err(bad()),
        })
        .collect()
}

impl fmt::Debug for Windows<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Windows({} of {} splits read)", self.start.min(self.total), self.total)
    }
}

/// The one count an output holds (a number, or its array's one element): an iterated answer's total.
#[allow(dead_code)] // a target of the GENERATED wrappers
pub(crate) fn count_of(outputs: &Outputs, name: &str) -> i64 {
    match outputs.get(name) {
        Some(FunctionOutput::Scalar(v)) => *v as i64,
        Some(FunctionOutput::Array(a)) => a.data.wholes().and_then(|w| w.first().copied()).unwrap_or(0),
        _ => 0,
    }
}

// (Deleted, lane adopt-rust-mojo B1: `dict_of`, the pairing of a keyed state attribute's keys read with its states
// read (CauseSpecificCoxFitter.fitters_ by causes_): the core answers them paired, mojolearn_estimator_present's
// NAMED_STATES, Estimator::present_named; its count check is the core's.)

/// One function output's form (generated): NEW states the core answers as int64 rows (family, handle) (`state_rows`:
/// state_family; lane thin3-g1, rows 16-17: its families output is a `sizes` one), one handle of family
/// `handle_family` (`handle`), the caller's own object when the core marks it given ("@given.<output>"; lane
/// adopt-rust-mojo R17 deleted the generated `given` parameter name); lane adapters-thin (K3
/// (a), (b)): `nested` an output the core answers nested in the RESULT (no dst, read whole: a split or list output
/// and, thin6-core M1, a container one), `sizes` the output another is cut by (no dst; the core leaves it: not
/// offered). (Deleted, lane thin6-g1: `items` / `rows` / `width`, the adapter's container of a function output,
/// thin6-core M1; `boolean`, a flag by the manifest's bool_outputs: the core answers its dtype BOOL, thin6-core M3.)
#[derive(Debug)]
pub(crate) struct OutputForm {
    pub(crate) name: &'static str,
    pub(crate) state_rows: bool,
    pub(crate) handle: bool,
    pub(crate) handle_family: i64,
    pub(crate) nested: bool,
    pub(crate) sizes: bool,
}

impl OutputForm {
    /// A form with no key set (the generated forms name the keys they set, `..OutputForm::BASE`).
    #[allow(dead_code)] // a target of the GENERATED wrappers
    pub(crate) const BASE: OutputForm = OutputForm { name: "", state_rows: false, handle: false, handle_family: 0,
                                                    nested: false, sizes: false };
}

/// An output's one word (a scalar, or the first element of an array): a flag or a handle.
fn first_word(o: &FunctionOutput) -> Option<i64> {
    match o {
        FunctionOutput::Scalar(v) => Some(*v as i64),
        FunctionOutput::Array(a) => a.data.wholes().and_then(|w| w.first().copied()),
        _ => None,
    }
}

/// The function's outputs in their forms (once per call, after they are read): a handle, states; a sizes output
/// leaves the outputs (lane adapters-thin: the core's). `read`: the call's RESULT's one read (None: no RESULT), whose
/// "@given.<output>" form field says a handle is the one the caller gave (lane fields-form: no call of its own).
fn apply_forms(items: &mut Vec<(String, FunctionOutput)>, forms: &[OutputForm], read: Option<&ResultRead>) -> Result<()> {
    let mut gone: Vec<&str> = Vec::new();
    for f in forms {
        if f.sizes {
            gone.push(f.name);
            continue;
        }
        if f.nested {
            continue; // read whole, as the core nested it
        }
        let Some(k) = items.iter().position(|(n, _)| n == f.name) else { continue };
        // round 2 (lane wiring-core's output keys): one handle, NEW states with their families
        if f.handle {
            // a handle is the EXACT int64 word of its RESULT field when the RESULT keeps one, as the C program reads it,
            // never the float64 of the values buffer: a handle is its index plus its generation << 32, and one above
            // 2^53 does not survive a float64. From the RESULT's one read, no call.
            let exact = read
                .and_then(|r| r.entry(f.name))
                .filter(|e| e.dtype == sys::MOJOLEARN_DTYPE_I64 && e.rank == 0)
                .and_then(|e| {
                    let b = read.map(|r| r.bytes_in(&e)).unwrap_or(&[]);
                    <[u8; 8]>::try_from(b).ok().map(i64::from_ne_bytes)
                });
            let Some(h) = exact.or_else(|| first_word(&items[k].1)) else { continue };
            // the caller's own object when the CORE marks the handle as the one it gave (lane adopt-rust-mojo R17: the
            // RESULT's "@given.<output>", TEXT: the parameter's name; nothing new owned). Deleted: this crate's scan of
            // the call's values for an equal handle, and the generated `given` parameter name it compared with.
            let given = read.and_then(|r| r.text_word(&format!("@given.{}", f.name))).flatten();
            items[k].1 = match given {
                Some(param) => FunctionOutput::Given(param),
                None => FunctionOutput::States(StateHandles::new(vec![(f.handle_family, h)])),
            };
            continue;
        }
        if f.state_rows {
            // (lane thin3-g1, rows 16-17: the core's int64 rows (family, handle), n x 2; deleted: the families
            // output's lookup and its 0 fallback)
            let rows = match &items[k].1 {
                FunctionOutput::Array(a) if a.dtype() == sys::MOJOLEARN_DTYPE_I64 => a.data.wholes(),
                _ => None,
            };
            let Some(rows) = rows.filter(|r| r.len() % 2 == 0) else {
                return Err(Error::adapter("RuntimeError", format!("the states of {} are not the core's (family, handle) rows", f.name)));
            };
            items[k].1 = FunctionOutput::States(StateHandles::new(rows.chunks_exact(2).map(|p| (p[0], p[1])).collect()));
        }
    }
    items.retain(|(n, _)| !gone.contains(&n.as_str()));
    Ok(())
}

impl NdArray {
    /// This array as a function argument, borrowed (its own dtype and extents; lane forms-a: an output passed on, as
    /// read_smiles' record to the fingerprints).
    pub fn as_array_ref(&self) -> ArrayRef<'_> {
        let mut shape = [0i64; 8];
        for (slot, &e) in shape.iter_mut().zip(&self.shape) {
            *slot = e as i64;
        }
        let data = match &self.data {
            ArrayData::F32(v) => or_null(v).cast::<c_void>(),
            ArrayData::F64(v) => or_null(v).cast::<c_void>(),
            ArrayData::I32(v) => or_null(v).cast::<c_void>(),
            ArrayData::I64(v) => or_null(v).cast::<c_void>(),
            ArrayData::U8(v) => or_null(v).cast::<c_void>(),
        };
        ArrayRef { data, rank: self.shape.len().min(8) as i64, shape, dtype: self.dtype, _borrow: PhantomData, beside: None }
    }

    /// lane w682b: this array as an argument the core WRITES ([`ArrayMut`]), borrowed mutably (an output written in
    /// place by a later call: its own dtype and extents).
    pub fn as_array_mut(&mut self) -> ArrayMut<'_> {
        let mut shape = [0i64; 8];
        for (slot, &e) in shape.iter_mut().zip(&self.shape) {
            *slot = e as i64;
        }
        let data = match &mut self.data {
            ArrayData::F32(v) => or_null_mut(v).cast::<c_void>(),
            ArrayData::F64(v) => or_null_mut(v).cast::<c_void>(),
            ArrayData::I32(v) => or_null_mut(v).cast::<c_void>(),
            ArrayData::I64(v) => or_null_mut(v).cast::<c_void>(),
            ArrayData::U8(v) => or_null_mut(v).cast::<c_void>(),
        };
        let array = ArrayRef { data: data.cast_const(), rank: self.shape.len().min(8) as i64, shape, dtype: self.dtype, _borrow: PhantomData, beside: None };
        ArrayMut { array, _borrow: PhantomData }
    }
}

/// THE RECORD SENT AS ITS PARTS (parity-large-a W-b; the manifest's "part_of"): part `name` of a record given as a
/// function's outputs (read_smiles' result to morgan_fingerprint), or None (not sent).
fn record_part<'a>(record: &'a Outputs, name: &str) -> Option<ArrayRef<'a>> {
    record.array(name).map(NdArray::as_array_ref)
}

/// The wave-4 forms (lane forms-a): one light case per form, none of which needs the core.
#[cfg(test)]
mod forms_tests {
    use super::*;

    // (Deleted, lane adopt-rust-mojo B8 / R7: `a_refusals_field_lines_become_its_fields` and
    // `an_import_refusals_problems_in_graph_order`, the tests of `Error::from_text`, this crate's parse of a refusal's
    // text, deleted with it: the core parts the refusal (mojolearn_core_last_error_result), which its native check and
    // the member case `core_forms_minmax_answers` ("closed": kind and message) cover; an adapter error keeps its class
    // word as given, `an_adapter_error_keeps_its_class_word` below.)

    #[test]
    fn an_adapter_error_keeps_its_class_word() {
        let e = Error::adapter("ValueError", "bad");
        assert_eq!((e.kind(), e.text(), e.message()), (&ErrorKind::ValueError, "ValueError: bad", "bad"));
        assert!(e.fields().is_empty() && e.problems().is_empty() && e.field("source").is_none());
    }

    #[test]
    fn fold_pairs_are_one_tree() {
        // lane adapters-thin (rows 7, 8): a list of pairs, each a list of two lists of INT nodes
        let (train0, test0, train1, test1): (&[i64], &[i64], &[i64], &[i64]) = (&[0, 1], &[2], &[2], &[0, 1]);
        let v = Value::fold_pairs(&[(train0, test0), (train1, test1)]);
        let p = Packed::values(std::slice::from_ref(&v)).unwrap();
        assert_eq!(p.kinds, vec![sys::MOJOLEARN_VALUE_TREE]);
        assert_eq!(p.integers, vec![13]);
        // SAFETY: handles[0] points at the tree's 2 x 13 node words, owned by the pack
        let words = unsafe { std::slice::from_raw_parts(p.handles[0], 26) };
        assert_eq!(&words[..8], &[sys::MOJOLEARN_TREE_LIST | (2 << 8), 0, sys::MOJOLEARN_TREE_LIST | (2 << 8), 0,
                                  sys::MOJOLEARN_TREE_LIST | (2 << 8), 0, sys::MOJOLEARN_VALUE_INT, 0]);
    }

    #[test]
    fn digest_leaves_are_tree_nodes() {
        // lane adapters-thin (row 6): a record's entries, an array node's word its item index; thin4-g1: bytes RAW, word 2
        // their count + 1 (the core writes the hex)
        let v = Value::List(vec![Value::ByteString(vec![0, 1]), Value::Record("R".into(), vec![("a".into(), Value::Int(1))]),
                                 Value::ArrayItem(1)]);
        let p = Packed::values(std::slice::from_ref(&v)).unwrap();
        // SAFETY: handles[0] / texts[0] point at the pack's node words and texts
        let words = unsafe { std::slice::from_raw_parts(p.handles[0], 12) };
        assert_eq!((words[2], words[3]), (sys::MOJOLEARN_TREE_BYTES, 3));
        assert_eq!(words[4], sys::MOJOLEARN_TREE_RECORD | (1 << 8));
        // thin2-g1: a TEXT leaf (the key "a") carries its byte length + 1 in word 2
        assert_eq!((words[6], words[7]), (sys::MOJOLEARN_VALUE_TEXT, 2));
        assert_eq!((words[10], words[11]), (sys::MOJOLEARN_TREE_ARRAY, 1));
        assert_eq!(&p.owned_bytes[0][..4], b"\x00\x00\x01\x00");
    }

    #[test]
    fn a_text_leaf_holding_nul_packs_whole() {
        // thin2-g1 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): a text and a key holding NUL travel whole,
        // each followed by the NUL that still ends it in the texts buffer
        let v = Value::List(vec![Value::Text("a\0b".into()), Value::Map(vec![("k\0".into(), Value::None)])]);
        let p = Packed::values(std::slice::from_ref(&v)).unwrap();
        // SAFETY: handles[0] points at the pack's 2 x 5 node words
        let words = unsafe { std::slice::from_raw_parts(p.handles[0], 10) };
        assert_eq!((words[2], words[3]), (sys::MOJOLEARN_VALUE_TEXT, 4));
        assert_eq!((words[6], words[7]), (sys::MOJOLEARN_VALUE_TEXT, 3));
        assert_eq!(&p.owned_bytes[0][..10], b"\0a\0b\0\0k\0\0\0");
        // a node whose text stays NUL-ended (a big int's digits) is still refused with a NUL
        assert!(Packed::values(&[Value::List(vec![Value::BigInt("1\0".into())])]).is_err());
    }

    #[test]
    fn a_rank0_text_answer_keeps_a_nul_inside() {
        // decode's text 'he' NUL 'he' as the core answers it (its bytes and the one ending NUL): read whole
        assert_eq!(result_text(b"he\0he\0").unwrap(), "he\0he");
        assert_eq!(result_text(b"he\0\0").unwrap(), "he\0");
        assert_eq!(result_text(b"\0").unwrap(), "");
        assert_eq!(result_text(b"").unwrap(), "");
    }

    #[test]
    fn a_text_or_texts_holding_nul_travel_as_a_tree() {
        // a str holding NUL: ONE TREE value whose root is the TEXT leaf, word 2 = 3 bytes + 1 (a TEXT value would end
        // at the NUL); a str without one stays a TEXT value
        let v = [Value::Text("a\0b".into()), Value::Text("ab".into())];
        let p = Packed::values(&v).unwrap();
        assert_eq!((p.kinds[0], p.integers[0], p.kinds[1]), (sys::MOJOLEARN_VALUE_TREE, 1, sys::MOJOLEARN_VALUE_TEXT));
        // SAFETY: handles[0] points at the pack's 2 x 1 node words
        let words = unsafe { std::slice::from_raw_parts(p.handles[0], 2) };
        assert_eq!((words[0], words[1]), (sys::MOJOLEARN_VALUE_TEXT, 4));
        // lane w663 (task L2): a list of texts is ONE TEXT COLUMN whatever it holds: the bytes back to back (a NUL an
        // ordinary byte, an empty item an empty range) and n + 1 int64 offsets, width 8 (was: a TREE when one held NUL)
        let given = [Value::texts(&["\0x", "", "y"])];
        let p = Packed::values(&given).unwrap();
        assert_eq!((p.kinds[0], p.integers[0], p.numbers[0]), (sys::MOJOLEARN_VALUE_TEXT_COLUMN, 3, 8.0));
        // lane w663a: Value::texts made the column once (no String per text) and the pack lends it: texts[0] and
        // tuples[0] point INTO the value, nothing owned by the pack
        let Value::TextColumn { bytes, offsets } = &given[0] else { panic!("Value::texts makes a TextColumn") };
        assert_eq!((&bytes[..], &offsets[..]), (&b"\0xy"[..], &[0i64, 2, 2, 3][..]));
        assert_eq!((p.texts[0].cast::<u8>(), p.tuples[0].cast::<i64>()), (bytes.as_ptr(), offsets.as_ptr()));
        // owned Strings (Value::Texts) are packed into one column at the call: one copy, the same layout
        let given = [Value::Texts(vec!["\0x".to_owned(), String::new(), "y".to_owned()])];
        let p = Packed::values(&given).unwrap();
        assert_eq!((p.kinds[0], p.integers[0], p.numbers[0]), (sys::MOJOLEARN_VALUE_TEXT_COLUMN, 3, 8.0));
        assert_eq!(&p.owned_bytes[0][..], b"\0xy");
        // SAFETY: tuples[0] points at the pack's 4 int64 offsets
        let offsets = unsafe { std::slice::from_raw_parts(p.tuples[0].cast::<i64>(), 4) };
        assert_eq!(offsets, &[0, 2, 2, 3]);
    }

    #[test]
    fn a_float32_value_is_described_and_lent_at_every_size() {
        let state = SharedF32::new(vec![0.5; 64]);
        let mut params = Params::new();
        params.set("conv_state", Value::float32(state.clone(), 8).unwrap());
        params.set("x", Value::float32(SharedF32::new(vec![1.0, 2.0]), 0).unwrap());
        let p = Packed::lent_params(&params).unwrap();
        let strided = sys::MOJOLEARN_VALUE_ARRAY | sys::MOJOLEARN_VALUE_STRIDED;
        assert_eq!(p.kinds, vec![strided | sys::MOJOLEARN_VALUE_LENT, strided | sys::MOJOLEARN_VALUE_LENT]);
        // SAFETY: tuples[0] points at the boxed descriptor the pack owns
        let d = unsafe { &*p.tuples[0].cast::<sys::mojolearn_strided>() };
        assert_eq!((d.dtype, d.rank, d.extent0, d.extent1, d.stride0, d.stride1),
                   (sys::MOJOLEARN_DTYPE_F32, 2, 8, 8, 32, 4));
        assert_eq!(d.data, state.as_ptr().cast::<c_void>());
        assert!(Value::float32(SharedF32::new(vec![0.0; 3]), 2).is_err());
    }

    #[test]
    fn the_nested_reader_builds_lists_tuples_and_maps() {
        // lane adapters-thin (K1): "<out>.<i>" under a LIST, a row TUPLE, dotted names of a mapping, a listed leaf
        let arr = |v: Vec<i64>| FunctionOutput::Array(NdArray { shape: vec![v.len()], dtype: 0, data: ArrayData::I64(v), unit: -1 });
        let items = vec![
            ("parts.0".to_owned(), arr(vec![7, 8])),
            ("parts.1".to_owned(), arr(vec![9])),
            ("a.b".to_owned(), FunctionOutput::Scalar(1.0)),
            ("betas".to_owned(), arr(vec![1, 2])),
        ];
        let nesting = Nesting { paths: vec!["parts".into(), "betas".into()], forms: vec![1, 2], counts: vec![2, 2] };
        let out = Outputs { shared: None, items: nest(items, &nesting, ""), warnings: Vec::new() };
        assert_eq!(out.list("parts").map(<[FunctionOutput]>::len), Some(2));
        assert!(matches!(out.map("a").and_then(|m| m.get("b")), Some(FunctionOutput::Scalar(_))));
        assert!(matches!(out.get("betas"), Some(FunctionOutput::Tuple(v)) if v.len() == 2));
    }

    #[test]
    fn keyed_table_borrows_one_array_and_supports_taking_a_key() {
        let table = FunctionOutput::Array(NdArray {
            shape: vec![1, 1], data: ArrayData::F32(vec![0.25]), dtype: sys::MOJOLEARN_DTYPE_F32, unit: -1,
        });
        let mut map = Outputs {
            items: vec![("a".to_owned(), FunctionOutput::None), ("b".to_owned(), FunctionOutput::None)],
            shared: Some(Arc::new(table)), warnings: Vec::new(),
        };
        assert!(std::ptr::eq(map.get("a").unwrap(), map.get("b").unwrap()));
        assert!(map.iter().all(|(_, item)| std::ptr::eq(item, map.get("a").unwrap())));
        assert_eq!(map.take("a").as_ref(), map.get("b"));
        assert!(matches!(map.take("b"), Some(FunctionOutput::Array(_))));
        assert!(map.is_empty());
        let mut ordinary = Outputs { items: vec![("missing".to_owned(), FunctionOutput::None)], ..Outputs::default() };
        assert!(ordinary.get("missing").is_none());
        assert!(ordinary.take("missing").is_none());
    }

    #[test]
    fn key_segments_and_an_empty_mapping() {
        // ABI 15 (audit core-forms; lane adopt-rust-mojo): a caller's key travels encoded; an empty dict is listed
        // MOJOLEARN_NESTING_MAPPING with no field of its own
        let seg = |s: &str| key_segment(s.to_owned());
        assert_eq!((seg("alpha"), seg("%s0"), seg("%s"), seg("%i-1")), ("alpha".into(), "0".into(), String::new(), "-1".into()));
        assert_eq!((seg("%r0%2E5"), seg("a%2Eb%25"), seg("%T"), seg("%F"), seg("%N")),
                   ("0.5".into(), "a.b%".into(), "True".into(), "False".into(), "None".into()));
        let items = vec![("p.%sk".to_owned(), FunctionOutput::Scalar(1.0))];
        let nesting = Nesting { paths: vec!["q".into()], forms: vec![sys::MOJOLEARN_NESTING_MAPPING], counts: vec![0] };
        let out = Outputs { shared: None, items: nest(items, &nesting, ""), warnings: Vec::new() };
        assert!(matches!(out.map("q"), Some(m) if m.is_empty()), "an empty mapping, not None");
        assert!(matches!(out.map("p").and_then(|m| m.get("k")), Some(FunctionOutput::Scalar(_))));
    }

    #[test]
    fn a_functions_output_forms() {
        // a sizes output leaves; a nested one (a split, a list and, thin6-core M1, a container: causal's band) stays
        // whole, as the core nested it (lane thin6-g1: no container of the adapter's)
        let arr = |data: ArrayData, n: usize| FunctionOutput::Array(NdArray { shape: vec![n], dtype: 0, data, unit: -1 });
        let band = FunctionOutput::Tuple(vec![FunctionOutput::Scalar(0.1), FunctionOutput::Scalar(0.9)]);
        let mut items = vec![("n_bins".to_owned(), arr(ArrayData::I64(vec![2, 3]), 2)), ("band".to_owned(), band.clone())];
        let forms = [
            OutputForm { name: "edges", nested: true, ..OutputForm::BASE },
            OutputForm { name: "n_bins", sizes: true, ..OutputForm::BASE },
            OutputForm { name: "band", nested: true, ..OutputForm::BASE },
        ];
        apply_forms(&mut items, &forms, None).unwrap();
        let out = Outputs { shared: None, items, warnings: Vec::new() };
        assert!(out.get("n_bins").is_none(), "the sizes output left the outputs");
        assert_eq!(out.get("band"), Some(&band));
    }

    #[test]
    fn the_round_two_output_forms() {
        // a 0 handle held as None (nothing to free); a flag is the core's BOOL scalar (thin6-core M3), no form
        let mut items = vec![("splitter".to_owned(), FunctionOutput::Scalar(0.0))];
        // (no RESULT: no "@given.splitter", so the handle is a new state; lane adopt-rust-mojo R17)
        let forms = [OutputForm { name: "splitter", handle: true, handle_family: 3, ..OutputForm::BASE }];
        apply_forms(&mut items, &forms, None).unwrap();
        let out = Outputs { shared: None, items, warnings: Vec::new() };
        assert_eq!(out.take_estimators("splitter").unwrap().len(), 1);
        assert!(out.take_estimators("splitter").unwrap().is_empty(), "taken once");
    }

    #[test]
    fn the_record_sent_as_its_parts() {
        let ptr_ = NdArray { shape: vec![2], dtype: sys::MOJOLEARN_DTYPE_I64, data: ArrayData::I64(vec![0, 3]), unit: -1 };
        let record = Outputs { shared: None, items: vec![("atom_ptr".to_owned(), FunctionOutput::Array(ptr_))], warnings: Vec::new() };
        let a = record_part(&record, "atom_ptr").unwrap();
        assert_eq!((a.rank, a.shape[0], a.dtype), (1, 2, sys::MOJOLEARN_DTYPE_I64));
        assert!(record_part(&record, "bond_ptr").is_none());
    }
}

#[cfg(feature = "ndarray")]
pub use ndarray_views::StridedView;

#[cfg(feature = "ndarray")]
mod ndarray_views {
    use super::{Error, MatrixView, Result, Target, View};
    use super::{sys, Element};
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::mem::size_of;
    use std::ptr;

    fn strided() -> Error {
        Error::adapter(
            "ValueError",
            "a strided ndarray view has no plain borrowed form: describe it with StridedView::from_view1 / \
             from_view2 and pass View::from(&described) (the core reads it as it is), or copy it with \
             .as_standard_layout()",
        )
    }

    /// adapters3 (item 4; core-admission row 1, the strided descriptor): an ndarray view of ANY strides (a stepped
    /// slice, a transposed or reversed view) DESCRIBED for the core: ONE mojolearn_strided over the caller's own
    /// elements (the element (0, 0) address, the extents, the BYTE strides of either sign), passed with
    /// MOJOLEARN_LAYOUT_STRIDED; the core reads it as it is and converts once. Nothing is copied. The descriptor is
    /// held HERE (stable storage), and `View::from(&described)` borrows it, so it lives as long as the call's view (as a
    /// [`super::SparseMatrix`]'s descriptor does).
    pub struct StridedView<'a> {
        desc: sys::mojolearn_strided,
        rows: i64,
        cols: i64,
        _borrow: PhantomData<&'a [u8]>,
    }

    fn describe<T: Element>(data: *const T, extents: &[usize], strides: &[isize]) -> Result<sys::mojolearn_strided> {
        let elem = size_of::<T>() as i64;
        let (mut ext, mut st) = ([0i64; 8], [0i64; 8]);
        for (k, (&e, &s)) in extents.iter().zip(strides).enumerate() {  // driver-loop: over the axes (1 or 2)
            ext[k] = i64::try_from(e).map_err(|_| Error::adapter("ValueError", "an ndarray extent does not fit int64"))?;
            st[k] = (s as i64)
                .checked_mul(elem)
                .ok_or_else(|| Error::adapter("ValueError", "an ndarray stride in bytes does not fit int64"))?;
        }
        let r = extents.len().min(8);
        Ok(super::describe(data.cast::<c_void>(), T::DTYPE, &ext[..r], Some(&st[..r]), 0))
    }

    impl<'a> StridedView<'a> {
        /// A vector view of any stride, described (rows = its length, one column).
        pub fn from_view1<T: Element>(a: ndarray::ArrayView1<'a, T>) -> Result<StridedView<'a>> {
            let n = a.len();
            let desc = describe(a.as_ptr(), &[n], a.strides())?;
            Ok(StridedView { desc, rows: n as i64, cols: 1, _borrow: PhantomData })
        }

        /// A matrix view of any strides, described.
        pub fn from_view2<T: Element>(a: ndarray::ArrayView2<'a, T>) -> Result<StridedView<'a>> {
            let (rows, cols) = a.dim();
            let desc = describe(a.as_ptr(), &[rows, cols], a.strides())?;
            Ok(StridedView { desc, rows: rows as i64, cols: cols as i64, _borrow: PhantomData })
        }
    }

    impl<'b, 'a: 'b> From<&'b StridedView<'a>> for View<'b> {
        /// The descriptor where X (or y) goes: x_dtype MOJOLEARN_LAYOUT_STRIDED, rows / cols the view's.
        fn from(s: &'b StridedView<'a>) -> View<'b> {
            View {
                data: ptr::addr_of!(s.desc).cast::<c_void>(),
                rows: s.rows,
                cols: s.cols,
                dtype: sys::MOJOLEARN_LAYOUT_STRIDED,
                steps: 0,
                // (a described array says its rank itself: rank 2 is a matrix y)
                matrix: false,
                _borrow: PhantomData,
            }
        }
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

/// THE TABLE X and today's C words (lane forms-c, ABI 15): the descriptors read back word by word as
/// capi/mojolearn_core.h lays them out. None needs the core.
#[cfg(test)]
mod table_tests {
    use super::*;

    #[test]
    fn a_table_is_its_descriptor_words() {
        let nums = [1.5f64, 2.5, 3.5];
        let codes = [1i8, -1, 0];
        let table = Table::new(
            3,
            vec![
                TableColumn::numbers(&nums),
                TableColumn::texts(&[Some("red"), None, Some("blue")]),
                TableColumn::categorical(&codes, TableColumn::texts(&[Some("x"), Some("yy")])),
            ],
        )
        .unwrap();
        let v = View::from(&table);
        assert_eq!((v.dtype, v.rows, v.cols), (sys::MOJOLEARN_X_TABLE, 3, 3));
        assert_eq!(sys::MOJOLEARN_X_TABLE, 8192);
        let t = table.descriptor();
        assert_eq!(v.data, ptr::addr_of!(*t).cast::<c_void>());
        assert_eq!((t.rows, t.cols, t.n_pieces, t.flags, t.reserved), (3, 3, 3, 0, 0));
        // SAFETY: the table's n_pieces pieces, alive with `table`
        let pieces = unsafe { std::slice::from_raw_parts(t.pieces, 3) };

        let n = &pieces[0];
        assert_eq!((n.kind, n.feature, n.rows), (sys::MOJOLEARN_COLUMN_NUMBERS, 0, 3));
        // SAFETY: a NUMBERS piece's data is its boxed rank-1 descriptor
        let d = unsafe { &*n.data.cast::<sys::mojolearn_strided>() };
        assert_eq!((d.data, d.dtype, d.rank, d.extent0, d.stride0), (nums.as_ptr().cast::<c_void>(), 1, 1, 3, 8));

        let c = &pieces[1];
        assert_eq!((c.kind, c.feature, c.rows, c.flags), (sys::MOJOLEARN_COLUMN_CELLS, 1, 3, 0));
        // SAFETY: the CELLS buffers the column owns: 3 tags, 3 words, 4 offsets, 7 text bytes
        let (tags, words, offsets, text) = unsafe {
            (
                std::slice::from_raw_parts(c.data.cast::<u8>(), 3),
                std::slice::from_raw_parts(c.aux.cast::<i64>(), 3),
                std::slice::from_raw_parts(c.offsets, 4),
                std::slice::from_raw_parts(c.text.cast::<u8>(), 7),
            )
        };
        assert_eq!(tags, &[3, 0, 3]);
        assert_eq!(words, &[0, 0, 0]);
        assert_eq!(offsets, &[0, 3, 3, 7]);
        assert_eq!(text, b"redblue");

        let k = &pieces[2];
        assert_eq!((k.kind, k.feature, k.rows, k.flags, k.count), (sys::MOJOLEARN_COLUMN_CODES, 2, 3, 0, 1));
        // SAFETY: a CODES piece's data is its codes' descriptor, aux its one category piece
        let (kd, cat) = unsafe { (&*k.data.cast::<sys::mojolearn_strided>(), &*k.aux.cast::<sys::mojolearn_column>()) };
        assert_eq!((kd.data, kd.dtype, kd.rank, kd.extent0, kd.stride0), (codes.as_ptr().cast::<c_void>(), 10, 1, 3, 1));
        assert_eq!((cat.kind, cat.rows, cat.feature), (sys::MOJOLEARN_COLUMN_CELLS, 2, 2));
        // SAFETY: the category piece's 3 offsets and 3 text bytes
        let (off, txt) =
            unsafe { (std::slice::from_raw_parts(cat.offsets, 3), std::slice::from_raw_parts(cat.text.cast::<u8>(), 3)) };
        assert_eq!(off, &[0, 1, 3]);
        assert_eq!(txt, b"xyy");
    }

    #[test]
    fn one_based_and_unsigned_codes() {
        let (codes, categories) = ([1u16, 2, 0], [10i64, 20]);
        let table = Table::new(3, vec![TableColumn::categorical(&codes, TableColumn::numbers(&categories)).one_based()])
            .unwrap();
        // SAFETY: one piece, its descriptor and category piece alive with `table`
        let (k, kd, cat) = unsafe {
            let k = &*table.descriptor().pieces;
            (k, &*k.data.cast::<sys::mojolearn_strided>(), &*k.aux.cast::<sys::mojolearn_column>())
        };
        assert_eq!((k.flags, kd.dtype, kd.stride0, cat.kind), (1, sys::MOJOLEARN_DTYPE_U16, 2, sys::MOJOLEARN_COLUMN_NUMBERS));
    }

    #[test]
    fn a_table_of_mismatched_columns_is_refused() {
        assert!(Table::new(2, vec![TableColumn::numbers(&[1.0f32])]).is_err());
        assert!(Table::new(1, Vec::new()).is_err());
        let codes = [0i32];
        let nested = TableColumn::categorical(&codes, TableColumn::texts(&[Some("a")]));
        assert!(Table::new(1, vec![TableColumn::categorical(&codes, nested)]).is_err());
    }

    #[test]
    fn y_matrix_marks_a_matrix_y_only() {
        let y = [1.0f64, 2.0];
        let vector = YArg::view(View::from(&y[..]), 0);
        let matrix = YArg::view(MatrixView::new(&y, 2, 1).unwrap().into(), 0);
        assert_eq!(vector.fit_dtype(), sys::MOJOLEARN_DTYPE_F64);
        assert_eq!(matrix.fit_dtype(), sys::MOJOLEARN_DTYPE_F64 | sys::MOJOLEARN_LAYOUT_Y_MATRIX);
    }

    #[test]
    fn notice_categories_are_named() {
        let names: Vec<&str> = (1..=10).map(|w| WarningCategory::from_word(w).as_str()).collect();
        assert_eq!(
            names,
            [
                "UserWarning",
                "RuntimeWarning",
                "UndefinedMetricWarning",
                "DataConversionWarning",
                "DeprecationWarning",
                "ComplexWarning",
                "NumericProfileSpeedWarning",
                "FitFailedWarning",
                "OptimizeWarning",
                "ConstantInputWarning"
            ]
        );
    }

    #[test]
    fn a_sparse_matrix_carries_its_counts() {
        let (indptr, indices, data) = ([0i64, 1, 3], [2i64, 0, 1], [1.0f64, 2.0, 3.0]);
        let s = SparseMatrix::csr(2, 3, &indptr, &indices, Some(&data[..])).unwrap().canonical();
        // SAFETY: the descriptor's fifteen words (repr(C): the twelve, then the three counts)
        let words = unsafe { std::slice::from_raw_parts(s.descriptor().cast::<i64>(), 15) };
        assert_eq!(words[10], sys::MOJOLEARN_SPARSE_COUNTED | sys::MOJOLEARN_SPARSE_CANONICAL);
        assert_eq!(&words[12..], &[3, 3, 3]);
    }
}

/// THE FORMS TEST'S HANDLE CASE (tools/ops/adapter_forms.sh runs it with the cfg, over the stub library): a function's
/// new state whose handle is above 2^53 (stub.big_state) is adopted by the generated wrappers' handle form as the
/// EXACT int64 word of its RESULT field, never the double of the values buffer (a handle is its index plus its
/// generation << 32), and freed once. Inside the crate: the handle form is the generated wrappers' (FunctionCell).
#[cfg(all(test, mojolearn_stub_forms))]
mod stub_forms_handles {
    use super::*;

    static F_BIG: FunctionCell =
        FunctionCell::formed(c"stub.big_state", &[OutputForm { name: "model", handle: true, ..OutputForm::BASE }]);

    fn counts() -> (f64, f64) {
        let out = call_function("stub.counts", &[], &[]).unwrap();
        match (out.get("live"), out.get("double_frees")) {
            (Some(FunctionOutput::Scalar(l)), Some(FunctionOutput::Scalar(d))) => (*l, *d),
            other => panic!("stub.counts answered {other:?}"),
        }
    }

    #[test]
    fn stub_forms_a_handle_above_2_53_from_a_function() {
        let (live, doubles) = counts();
        let out = FunctionCall::new().run(&F_BIG).unwrap();
        let mut models = out.take_estimators("model").unwrap();
        assert_eq!(models.len(), 1);
        let model = models.pop().flatten().expect("the new state");
        assert!(model.state > 1i64 << 53, "the handle {} is not the exact word above 2^53", model.state);
        assert_eq!(model.name(), "KMeans", "the class read through the handle");
        assert_eq!(counts(), (live + 1.0, doubles));
        model.release().unwrap();
        assert_eq!(counts(), (live, doubles), "not freed exactly once");
    }

    fn last_record() -> String {
        match call_function("stub.last", &[], &[]).unwrap().get("call") {
            Some(FunctionOutput::Text(t)) => t.clone(),
            other => panic!("stub.last answered {other:?}"),
        }
    }

    /// THE VERIFY'S FORMS: the verify entry sends every lane and the tamper flag as given and reads every row of the
    /// report and of the coverage (the stub's canned two-lane report; nothing is verified).
    #[test]
    fn stub_forms_the_verify_call_and_its_rows() {
        let fields = [c"lane", c"kind", c"outcome", c"digest", c"expected", c"text"];
        for (flags, outcome) in [(0i64, [0i64, 0]), (sys::MOJOLEARN_VERIFY_FLAG_TAMPER, [0, 1])] {
            let cols = verify_columns(false, flags, sys::MOJOLEARN_VERIFY_ALL, &fields).unwrap();
            assert!(last_record().starts_with(&format!("verify_run lane=-1 flags={flags}")), "{}", last_record());
            assert_eq!(cols.len(), 6);
            match (&cols[0], &cols[2]) {
                (VerifyColumn::Texts(lanes), VerifyColumn::Ints(got)) => {
                    assert_eq!(lanes, &["StubEstimator".to_owned(), "stub.function".to_owned()]);
                    assert_eq!(got.as_slice(), &outcome);
                }
                other => panic!("the report's columns: {other:?}"),
            }
        }
        // the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its
        // lane to mojolearn_verify_run; an unknown name refused by the core
        let rows = crate::functions::verify_test(false, "stub.function").unwrap();
        assert!(last_record().starts_with("verify_run lane=1 flags=0"), "{}", last_record());
        assert_eq!(rows.len(), 2);
        assert!(crate::functions::verify_test(false, "no_such_test").is_err());
        assert!(last_record().starts_with("verify_find no_such_test"), "{}", last_record());
        // the existing call form is unchanged: every lane
        let all = crate::functions::verify(false).unwrap();
        assert!(last_record().starts_with("verify_run lane=-1 flags=0"), "{}", last_record());
        assert_eq!(all.len(), 2);
        let cov = verify_columns(true, 0, sys::MOJOLEARN_VERIFY_ALL, &[c"name", c"lane"]).unwrap();
        assert!(last_record().starts_with("verify_coverage"));
        assert!(matches!(&cov[0], VerifyColumn::Texts(n) if n == &["StubEstimator".to_owned()]));
    }
}
