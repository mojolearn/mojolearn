// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE LIBRARY'S FUNCTIONS IN A SESSION (hand-written, generic; lane w885): every function of the package, called with a
// tensor of a Session in an array's place, runs in that session and answers its tensors. The function's own wrapper is
// the call; the core binds the arguments (autograd/function_bind.mojo).

package mojolearn

import "strings"

// sessionOf is a Session as its functions need it: the model, its one method that calls a function, that method's
// outputs (the generated Session.functions).
type sessionOf struct {
	model  *Model
	method *methodInfo
	outs   []admitOut
}

// SessionTensor is a tensor of a Session where a function of the package takes an Array: spec, err :=
// FftRfft(s.TensorOf(x), nil). A function given one runs in its session, and every array it answers is one, to give to
// the next function; ID is what the session's own methods take. An estimator, which reads arrays, refuses it.
type SessionTensor struct {
	of *sessionOf
	// ID is the tensor's id in its session.
	ID int64
}

// tensorGiven says that an array argument is a session's (function.call then makes the call there).
type tensorGiven struct{ of *sessionOf }

func (tensorGiven) Error() string {
	return "TypeError: mojolearn: a tensor of a Session was given where an array is read: give its values (Session.Numpy)"
}

// DType is no element type: the values live in the session.
func (t SessionTensor) DType() DType { return DType(-1) }

// Shape is unknown here: Session.Shape answers it.
func (t SessionTensor) Shape() []int { return nil }

func (t SessionTensor) view() (arrayView, error) { return arrayView{}, tensorGiven{t.of} }

// Value is the tensor where a function takes a value: SignalFindPeaks(x, With("height", limits.Value())).
func (t SessionTensor) Value() Value { return tensorValue(t.ID) }

// sessionSparse is a sparse matrix whose parts are tensors of a Session.
type sessionSparse struct {
	of    *sessionOf
	value Value
}

func (m sessionSparse) DType() DType             { return DType(-1) }
func (m sessionSparse) Shape() []int             { return nil }
func (m sessionSparse) view() (arrayView, error) { return arrayView{}, tensorGiven{m.of} }

// SparseTensor is a sparse matrix whose parts are tensors of a Session, by the names of SciPy's parts, where a function
// takes one; format is "csr", "csc", or "coo", whose indices are the columns and indptr the rows. shape is
// ValueList(Int(rows), Int(columns)), or a tensor holding them (its Value). Rows and columns count from 0.
func SparseTensor(data, indices, indptr SessionTensor, shape Value, format string) Array {
	minor, major := "indices", "indptr"
	if format == "coo" {
		minor, major = "col", "row"
	}
	return sessionSparse{data.of, ValueDict([]string{"@sparse", "data", minor, major, "shape"},
		[]Value{Str(format), data.Value(), indices.Value(), indptr.Value(), shape})}
}

// SparseTensor is a sparse matrix a function answered in a Session, to give to another function (nil: the output is none).
func (o Output) SparseTensor() Array {
	part := func(name string) (SessionTensor, bool) {
		x, _ := o.Map.Get(name)
		t, ok := x.Array.(SessionTensor)
		return t, ok
	}
	data, a := part("data")
	indices, b := part("indices")
	indptr, c := part("indptr")
	shape, d := part("shape")
	if !a || !b || !c || !d {
		return nil
	}
	return SparseTensor(data, indices, indptr, shape.Value(), "csr")
}

// numbersValue is a small array of numbers as a nested value, a list per axis (false: not an array of numbers).
func numbersValue(a Array) (Value, bool) {
	var items []Value
	if v, ok := wideInts(a); ok {
		for _, x := range v { // small-loop(the numbers of one argument given as they are)
			items = append(items, Int(x))
		}
	} else if v, ok := wideFloats(a); ok {
		for _, x := range v { // small-loop(as above)
			items = append(items, Float(x))
		}
	} else {
		return Value{}, false
	}
	shape := a.Shape()
	if v, err := a.view(); err == nil && v.vector {
		shape = shape[:1] // (a Vector states one column, and is of rank 1)
	}
	for k := len(shape) - 1; k > 0; k-- { // small-loop(the axes)
		if shape[k] == 0 {
			break
		}
		var rows []Value
		for at := 0; at+shape[k] <= len(items); at += shape[k] { // small-loop(the rows of one axis)
			rows = append(rows, ValueList(items[at:at+shape[k]]...))
		}
		items = rows
	}
	return ValueList(items...), true
}

// sessionValue is an argument of a function's call in the session `of`.
func sessionValue(f *function, a fnArray) (Value, error) {
	switch v := a.array.(type) {
	case SessionTensor:
		return v.Value(), nil
	case sessionSparse:
		return v.value, nil
	}
	given := a.array
	if object, ok := given.(interface{ heldArray() Array }); ok { // an object that is the array it holds (BFGS)
		given = object.heldArray()
	}
	if v, ok := numbersValue(given); ok {
		return v, nil
	}
	return Value{}, newError("TypeError", "mojolearn: "+f.path+": "+a.name+
		" is no array of numbers: in a session give a tensor (Session.TensorOf)")
}

// callIn is the call of f in a session: every argument by its name, a list's items under one.
func (f *function) callIn(of *sessionOf, arrays []fnArray, opts []Option) (Outputs, error) {
	var keys []string
	var values []Value
	items := map[string][]Value{}
	for _, a := range arrays { // small-loop(the function's arrays)
		if a.array == nil {
			continue
		}
		v, err := sessionValue(f, a)
		if err != nil {
			return nil, err
		}
		if items[a.name] == nil {
			keys = append(keys, a.name)
		}
		items[a.name] = append(items[a.name], v)
	}
	for _, k := range keys { // small-loop(as above)
		if len(items[k]) == 1 {
			values = append(values, items[k][0])
		} else {
			values = append(values, ValueList(items[k]...))
		}
	}
	for _, o := range opts { // small-loop(the options given)
		if _, session := o.dst.(SessionTensor); session {
			continue
		}
		if o.dstOf != "" {
			return nil, newError("TypeError", "mojolearn: "+f.path+": a function in a session answers new tensors: leave Dst out")
		}
		keys, values = append(keys, o.key), append(values, o.value)
	}
	r, err := of.model.callAdmit(of.method, nil, nil, of.outs, []CallOption{Keyword("function", Str(f.path)),
		Keyword("arguments", ValueDict(keys, values))})
	if err != nil {
		return nil, err
	}
	var ids []int64
	var names Labels
	if got, ok := r.Outputs.Get("outputs"); ok {
		ids, _ = int64Words(got.Array)
	}
	if got, ok := r.Outputs.Get("names"); ok {
		names, _ = got.Array.(Labels)
	}
	var out Outputs
	for k, name := range names { // small-loop(one answer's tensors)
		if k >= len(ids) {
			break
		}
		tensor := SessionTensor{of, ids[k]}
		whole, part, nested := strings.Cut(name, ".")
		if !nested {
			out = append(out, Output{Name: name, Array: tensor})
			continue
		}
		if len(out) == 0 || out[len(out)-1].Name != whole {
			out = append(out, Output{Name: whole})
		}
		last := &out[len(out)-1]
		if strings.Trim(part, "0123456789") == "" { // (a list's items, "coeffs.0")
			last.Items = append(last.Items, Output{Name: part, Array: tensor})
		} else { // (a sparse matrix's parts, "lap.indptr": Output.SparseTensor)
			last.Map = append(last.Map, Output{Name: part, Array: tensor})
		}
	}
	return out, nil
}
