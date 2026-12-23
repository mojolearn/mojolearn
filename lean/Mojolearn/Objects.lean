/-
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

The objects that hold a fit (hand-written, generic; lane w779): what the generated structures of
Mojolearn/Generated/Objects.lean (scipy.interpolate's classes) read of a fit's answer and of an argument given. Nothing
is computed here, and nothing here names an object, an argument or a function.
-/
import Mojolearn.Runtime

namespace Mojolearn.Held

/-- Output `name` of a fit's answer (the answer itself of a function that has one output). -/
def output (what name : String) (answer : Value) : IO Value :=
  match answer with
  | .fields fs => match fs.find? (fun p => p.1 == name) with
    | some p => return p.2
    | Option.none => throw (IO.userError s!"mojolearn (Lean 4 adapter): {what} answered no {name}")
  | v => return v

/-- An array that an object may lack: the data of a spline, which its derivative does not have. -/
def heldArray (what name : String) (held : Option NDArray) : IO NDArray :=
  match held with
  | some a => return a
  | Option.none => throw (IO.userError s!"TypeError: {what}: the object holds no {name}")

/-- Output `name` of a fit's answer, an array (the answer's own: no copy). -/
def array (what name : String) (answer : Value) : IO NDArray := do
  match ← output what name answer with
  | .array a => return a
  | _ => throw (IO.userError s!"mojolearn (Lean 4 adapter): {what} answered {name}, which is not an array")

/-- Output `name` of a fit's answer, one integer, as an argument (a spline's degree). -/
def number (what name : String) (answer : Value) : IO Arg := do
  match ← output what name answer with
  | .array a => return .given (.int (a.getInt 0))
  | v => return .given v

/-- An argument, or `held` when it is not given or None. -/
def over (own held : Arg) : Arg :=
  match own with
  | .unset => held
  | .given .none => held
  | .given v => .given v

/-- Whether an argument is the text `text`. -/
def says (a : Arg) (text : String) : Bool :=
  match a with
  | .given (.text s) => s == text
  | _ => false

end Mojolearn.Held
