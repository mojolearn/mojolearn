// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! THE OBJECTS THAT HOLD A FIT (hand-written, generic; lane w779): scipy.interpolate's classes, from the manifest's
//! "objects". `functions::interpolate::objects::CubicSpline::builder(&x, &y).with("bc_type", "natural").build()?` calls the
//! object's fit once and holds its outputs and the arguments its methods take; each generated method is one call of a public
//! function with them (`s.at(&t).with("nu", 1).call()?`). Nothing is computed here, and nothing here names an object, an
//! argument or a function: the generated rows do.
#![forbid(unsafe_code)]

use std::ffi::CStr;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::runtime::{ArrayRef, Error, FunctionCall, FunctionCell, FunctionOutput, NdArray, Outputs, Result, Value};

/// What a rule makes of a held argument.
#[derive(Debug)]
pub(crate) enum RuleValue {
    /// A bool.
    Flag(bool),
    /// A text.
    Word(&'static str),
    /// An integer.
    Count(i64),
}

impl RuleValue {
    /// It as a function takes it.
    pub(crate) fn value(&self) -> Value {
        match self {
            RuleValue::Flag(b) => Value::Bool(*b),
            RuleValue::Word(w) => Value::Text((*w).to_owned()),
            RuleValue::Count(n) => Value::Int(*n),
        }
    }
}

/// What goes with an object where a function takes it as one of its arrays (lane w1325; the schema's "stands_for"): the
/// function's argument, and the held array or the value that it is.
#[derive(Debug)]
#[allow(dead_code)] // rows of the GENERATED objects: used when one states what goes with its array
pub(crate) enum Goes {
    /// A held array.
    Array(&'static CStr, &'static CStr),
    /// A value.
    Value(&'static CStr, RuleValue),
}

/// What a held argument is that was not given: always, or where the argument `when.0` is the text `when.1`.
#[derive(Debug)]
pub(crate) struct ObjectRule {
    pub(crate) param: &'static CStr,
    pub(crate) value: RuleValue,
    pub(crate) when: Option<(&'static CStr, &'static str)>,
}

/// An object: the function called at construction (None: none) with these of its arguments, the outputs kept (those in
/// `numbers` one integer each), the values its constructor takes, the arguments it holds, their rules.
#[derive(Debug)]
pub(crate) struct ObjectRow {
    pub(crate) name: &'static str,
    pub(crate) fit: Option<&'static FunctionCell>,
    pub(crate) fit_arrays: &'static [&'static CStr],
    pub(crate) fit_values: &'static [&'static CStr],
    pub(crate) keeps: &'static [&'static CStr],
    pub(crate) numbers: &'static [&'static CStr],
    pub(crate) takes: &'static [&'static CStr],
    pub(crate) holds: &'static [&'static CStr],
    pub(crate) defaults: &'static [ObjectRule],
}

/// A method's own value: its name, the function's, whether it stands for a held one when given.
#[derive(Debug)]
pub(crate) struct OwnValue {
    pub(crate) name: &'static CStr,
    pub(crate) target: &'static CStr,
    pub(crate) falls: bool,
}

/// A method: its function, the arrays and values that one gets, its own values, whether the outputs make another object, the
/// rules on that object's held values (without one: on the values of this call that are not given); and of such an object
/// the outputs it keeps (those in `numbers` one integer each), the method's own arguments it holds from then on and the held
/// ones it does not get.
#[derive(Debug)]
pub(crate) struct ObjectMethod {
    pub(crate) name: &'static str,
    pub(crate) cell: &'static FunctionCell,
    pub(crate) arrays: &'static [&'static CStr],
    pub(crate) values: &'static [&'static CStr],
    pub(crate) own: &'static [OwnValue],
    pub(crate) answers: bool,
    pub(crate) sets: &'static [ObjectRule],
    pub(crate) keeps: &'static [&'static CStr],
    pub(crate) numbers: &'static [&'static CStr],
    pub(crate) replaces: &'static [&'static CStr],
    pub(crate) drops: &'static [&'static CStr],
}

/// An array an object holds: the caller's, borrowed, or an output of its fit.
#[derive(Clone, Debug)]
enum HeldArray<'a> {
    Lent(ArrayRef<'a>),
    Own(Arc<NdArray>),
}

type Arrays<'a> = Vec<(&'static CStr, HeldArray<'a>)>;
type Values = Vec<(&'static CStr, Value)>;

/// What an object holds: arrays (the caller's borrowed, a fit's outputs its own) and values, by their names.
#[derive(Clone, Debug, Default)]
pub struct HeldFit<'a> {
    arrays: Arrays<'a>,
    values: Values,
}

fn get<'v>(values: &'v Values, name: &CStr) -> Option<&'v Value> {
    values.iter().find(|(k, _)| *k == name).map(|(_, v)| v)
}

fn put(values: &mut Values, name: &'static CStr, value: Value) {
    match values.iter_mut().find(|(k, _)| *k == name) {
        Some(entry) => entry.1 = value,
        None => values.push((name, value)),
    }
}

/// The held values the rules say, the first that holds of each argument.
fn ruled(held: &mut Values, rules: &'static [ObjectRule], seen: &Values, over: bool) {
    let mut done: Vec<&CStr> = Vec::new();
    for r in rules {
        let given = !over && get(held, r.param).is_some_and(|v| !matches!(v, Value::None));
        let holds = match r.when {
            None => true,
            Some((k, word)) => matches!(get(seen, k), Some(Value::Text(t)) if t == word),
        };
        if done.contains(&r.param) || given || !holds {
            continue;
        }
        put(held, r.param, r.value.value());
        done.push(r.param);
    }
}

/// One function called with these of the arrays and values, in its own order.
fn ask(cell: &FunctionCell, takes: (&'static [&'static CStr], &'static [&'static CStr]), arrays: &Arrays<'_>,
       values: &Values) -> Result<Outputs> {
    let mut call = FunctionCall::new();
    for name in takes.0 {
        // (a list's items share its name)
        for (_, a) in arrays.iter().filter(|(k, _)| k == name) {
            call.array(name, match a {
                HeldArray::Lent(r) => *r,
                HeldArray::Own(n) => n.as_array_ref(),
            });
        }
    }
    for name in takes.1 {
        if let Some(v) = get(values, name) {
            call.value(name, v.clone());
        }
    }
    call.run(cell)
}

impl HeldFit<'_> {
    /// The array held under `name`, the caller's or a fit's (an operator lends the other object's).
    pub(crate) fn lent(&self, name: &CStr) -> Option<ArrayRef<'_>> {
        self.arrays.iter().find(|(k, _)| *k == name).map(|(_, a)| match a {
            HeldArray::Lent(r) => *r,
            HeldArray::Own(n) => n.as_array_ref(),
        })
    }

    /// The array that stands for the object as a function's argument (one its fit always answers, or its constructor
    /// always takes: a k-d tree's points).
    pub(crate) fn given(&self, name: &'static CStr) -> ArrayRef<'_> {
        self.lent(name).expect("the object holds the array it is given as")
    }

    /// [`Self::given`] with what goes with it (lane w1325).
    #[allow(dead_code)] // a target of the GENERATED objects: used when one states what goes with its array
    pub(crate) fn given_with(&self, name: &'static CStr, goes: &'static [Goes]) -> ArrayRef<'_> {
        self.given(name).with_beside(self, goes)
    }

    /// The array held under `name` that the object's fit made (a spline's coefficients `"c"`).
    pub fn array(&self, name: &str) -> Option<&NdArray> {
        self.arrays.iter().find(|(k, _)| k.to_bytes() == name.as_bytes()).and_then(|(_, a)| match a {
            HeldArray::Own(n) => Some(n.as_ref()),
            HeldArray::Lent(_) => None,
        })
    }

    /// The value held under `name` (`"extrapolate"`).
    pub fn value(&self, name: &str) -> Option<&Value> {
        self.values.iter().find(|(k, _)| k.to_bytes() == name.as_bytes()).map(|(_, v)| v)
    }

    /// Holds the outputs `keeps` of the call of `what`, those in `numbers` as one integer each.
    fn keep(&mut self, what: &str, keeps: &'static [&'static CStr], numbers: &'static [&'static CStr], mut outputs: Outputs)
        -> Result<()> {
        for name in keeps {
            let word = name.to_string_lossy();
            let number = numbers.contains(name);
            match outputs.take(&word) {
                Some(FunctionOutput::Array(a)) if number => {
                    let k = a.first_i64().ok_or_else(|| Error::adapter("RuntimeError", format!("{what}: {word} is empty")))?;
                    put(&mut self.values, name, Value::Int(k));
                }
                Some(FunctionOutput::Scalar(k)) if number => put(&mut self.values, name, Value::Int(k as i64)),
                Some(FunctionOutput::Array(a)) => {
                    self.arrays.retain(|(k, _)| k != name);
                    self.arrays.push((*name, HeldArray::Own(Arc::new(a))));
                }
                _ => return Err(Error::adapter("RuntimeError", format!("{what}: its function answered no {word}"))),
            }
        }
        Ok(())
    }
}

/// WHAT EVERY GENERATED OBJECT HAS, for the type `$typ<'a>(HeldFit<'a>)`: made of what it holds, by its builder or by a
/// method that answers another one, and `held`.
macro_rules! held_object {
    ($typ:ident) => {
        impl<'a> From<$crate::objects::HeldFit<'a>> for $typ<'a> {
            fn from(held: $crate::objects::HeldFit<'a>) -> Self {
                $typ(held)
            }
        }

        impl<'a> $crate::objects::MethodAnswer<'a> for $typ<'a> {
            fn answer(held: $crate::objects::HeldFit<'a>, _outputs: $crate::runtime::Outputs) -> Self {
                $typ(held)
            }
        }

        impl<'a> $typ<'a> {
            /// What it holds: its fit's outputs and the arguments its methods take.
            pub fn held(&self) -> &$crate::objects::HeldFit<'a> {
                &self.0
            }
        }
    };
}
pub(crate) use held_object;

/// The name of an argument among `takes`, or the refusal of one that is not.
fn named(what: &str, name: &str, mut takes: impl Iterator<Item = (&'static CStr, &'static CStr)>) -> Result<&'static CStr> {
    takes.find(|(k, _)| k.to_bytes() == name.as_bytes()).map(|(_, target)| target).ok_or_else(|| {
        Error::adapter("TypeError", format!("{what} got an unexpected keyword argument '{name}'"))
    })
}

/// The construction of an object of type `K`: its arrays are given to `builder`, everything else by the reference's names.
#[derive(Debug)]
#[must_use]
pub struct ObjectBuilder<'a, K> {
    row: &'static ObjectRow,
    arrays: Arrays<'a>,
    values: Values,
    error: Option<Error>,
    made: PhantomData<K>,
}

impl<'a, K: From<HeldFit<'a>>> ObjectBuilder<'a, K> {
    pub(crate) fn new(row: &'static ObjectRow) -> Self {
        ObjectBuilder { row, arrays: Vec::new(), values: Vec::new(), error: None, made: PhantomData }
    }

    pub(crate) fn lend(mut self, name: &'static CStr, array: ArrayRef<'a>) -> Self {
        self.arrays.push((name, HeldArray::Lent(array)));
        self
    }

    /// The argument `name` (the reference's name); one the object does not take is refused by [`Self::build`].
    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        match named(self.row.name, name, self.row.takes.iter().map(|k| (*k, *k))) {
            Ok(key) => put(&mut self.values, key, value.into()),
            Err(e) => self.error = Some(e),
        }
        self
    }

    /// Makes the object: one call of its fit.
    pub fn build(self) -> Result<K> {
        if let Some(e) = self.error {
            return Err(e);
        }
        let row = self.row;
        let mut held = HeldFit {
            arrays: self.arrays.iter().filter(|(k, _)| row.holds.contains(k)).cloned().collect(),
            values: self.values.iter().filter(|(k, _)| row.holds.contains(k)).cloned().collect(),
        };
        ruled(&mut held.values, row.defaults, &self.values, false);
        if let Some(cell) = row.fit {
            let outputs = ask(cell, (row.fit_arrays, row.fit_values), &self.arrays, &self.values)?;
            held.keep(row.name, row.keeps, row.numbers, outputs)?;
        }
        Ok(K::from(held))
    }
}

/// The object a function answers (make_interp_spline's BSpline): `outputs` kept, and what it holds of the values given.
pub(crate) fn answered<K: From<HeldFit<'static>>>(row: &'static ObjectRow, call: &FunctionCall<'_>, outputs: Outputs)
    -> Result<K> {
    let given: Values = row.takes.iter().filter_map(|k| call.given(k).map(|v| (*k, v.clone()))).collect();
    let mut held = HeldFit { arrays: Vec::new(), values: Vec::new() };
    held.values.extend(given.iter().filter(|(k, _)| row.holds.contains(k)).cloned());
    ruled(&mut held.values, row.defaults, &given, false);
    held.keep(row.name, row.keeps, row.numbers, outputs)?;
    Ok(K::from(held))
}

/// One array, or the coordinate arrays of the points asked for, one per dimension (SciPy's `(X, Y)`), which broadcast
/// against one another: `Coordinates(vec![x.into(), y.into()])`.
#[derive(Clone, Debug)]
pub struct Coordinates<'a>(pub Vec<ArrayRef<'a>>);

/// What points are given as: one array of them, or [`Coordinates`].
pub trait Points<'a> {
    /// The arrays, in order.
    fn points(self) -> Vec<ArrayRef<'a>>;
}

impl<'a> Points<'a> for Coordinates<'a> {
    fn points(self) -> Vec<ArrayRef<'a>> {
        self.0
    }
}

impl<'a, A: Into<ArrayRef<'a>>> Points<'a> for A {
    fn points(self) -> Vec<ArrayRef<'a>> {
        vec![self.into()]
    }
}

/// The call of an object's method: its own values by name, then [`MethodCall::call`]. `R` is [`Outputs`], or the object the
/// method answers.
#[derive(Debug)]
#[must_use]
pub struct MethodCall<'a, R> {
    method: &'static ObjectMethod,
    held: HeldFit<'a>,
    own: Arrays<'a>,
    given: Values,
    error: Option<Error>,
    made: PhantomData<R>,
}

/// What a method's call makes of its function's outputs.
pub trait MethodAnswer<'a>: Sized {
    #[doc(hidden)]
    fn answer(held: HeldFit<'a>, outputs: Outputs) -> Self;
}

impl<'a> MethodAnswer<'a> for Outputs {
    fn answer(_held: HeldFit<'a>, outputs: Outputs) -> Self {
        outputs
    }
}

impl<'a, R: MethodAnswer<'a>> MethodCall<'a, R> {
    pub(crate) fn new(method: &'static ObjectMethod, held: &HeldFit<'a>) -> Self {
        MethodCall { method, held: held.clone(), own: Vec::new(), given: Vec::new(), error: None, made: PhantomData }
    }

    pub(crate) fn lend_all(mut self, name: &'static CStr, arrays: Vec<ArrayRef<'a>>) -> Self {
        self.own.extend(arrays.into_iter().map(|a| (name, HeldArray::Lent(a))));
        self
    }

    pub(crate) fn lend(mut self, name: &'static CStr, array: ArrayRef<'a>) -> Self {
        self.own.push((name, HeldArray::Lent(array)));
        self
    }

    /// An array the method can do without (lane w1232a: ODR's restart and its last_work), as the constructors take theirs.
    pub(crate) fn lend_given(self, name: &'static CStr, array: Option<ArrayRef<'a>>) -> Self {
        match array {
            Some(array) => self.lend(name, array),
            None => self,
        }
    }

    /// The other object of an operator (lane w813): each of its held arrays under the method's name for it.
    pub(crate) fn lend_held(mut self, other: &'a HeldFit<'_>, operand: &'static [(&'static CStr, &'static CStr)]) -> Self {
        for (name, target) in operand {
            if let Some(array) = other.lent(name) {
                self = self.lend(target, array);
            }
        }
        self
    }

    /// The method's argument `name`; one that the object also holds stands for the held one, unless it is
    /// [`Value::None`].
    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        match named(self.method.name, name, self.method.own.iter().map(|o| (o.name, o.target))) {
            Ok(key) => put(&mut self.given, key, value.into()),
            Err(e) => self.error = Some(e),
        }
        self
    }

    /// Runs it: one call of the method's function.
    pub fn call(self) -> Result<R> {
        if let Some(e) = self.error {
            return Err(e);
        }
        let (method, mut held, own) = (self.method, self.held, self.own);
        // (an own array stands in the place of a held one of its name: a spline's points `x`, not its data's)
        let is_own = |name: &CStr| own.iter().any(|(k, _)| *k == name);
        let mut arrays: Arrays<'a> = held.arrays.iter().filter(|(k, _)| !is_own(*k)).cloned().collect();
        arrays.extend(own.iter().cloned());
        let mut values = held.values.clone();
        for (key, value) in self.given {
            let falls = method.own.iter().any(|o| o.target == key && o.falls);
            if !(falls && matches!(value, Value::None)) {
                put(&mut values, key, value);
            }
        }
        if !method.answers && !method.sets.is_empty() {
            let seen = values.clone();
            ruled(&mut values, method.sets, &seen, false); // (`derivative(&x)` is of order 1)
        }
        let mut outputs = ask(method.cell, (method.arrays, method.values), &arrays, &values)?;
        if method.answers {
            let seen = held.values.clone();
            held.arrays.retain(|(k, _)| !method.drops.contains(k) && !(method.replaces.contains(k) && is_own(*k)));
            held.arrays.extend(own.iter().filter(|(k, _)| method.replaces.contains(k)).cloned());
            held.values.retain(|(k, _)| !method.drops.contains(k));
            for name in method.replaces {
                if let Some(v) = get(&values, name) {
                    put(&mut held.values, name, v.clone());
                }
            }
            ruled(&mut held.values, method.sets, &seen, true);
            held.keep(method.name, method.keeps, method.numbers, std::mem::take(&mut outputs))?;
        }
        Ok(R::answer(held, outputs))
    }
}
