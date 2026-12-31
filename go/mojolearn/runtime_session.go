// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE LIBRARY IN A SESSION (hand-written, generic; lanes w885, w897): every function of the package, called with a
// tensor of a Session in an array's place, runs in that session and answers its tensors. The function's own wrapper is
// the call; an estimator made there (PCAIn(s, PCAParams{})) answers tensors the same way. The core binds the arguments
// (autograd/function_bind.mojo).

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
// FftRfft(s.TensorOf(x), nil). A function given one runs in its session (an array beside it is read there too), and every
// array it answers is one, to give to the next function or to an estimator of the session; ID is what the session's own
// methods take. An estimator that is not of the session reads arrays, and refuses it.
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

// sessionArray is an array argument of a call in a session: a tensor of it, a sparse matrix of its tensors, or an array of
// the caller's (an object that is the array it holds among them), one entry of the call's array block.
func sessionArray(a Array, block *[]Array) Value {
	switch v := a.(type) {
	case SessionTensor:
		return v.Value()
	case sessionSparse:
		return v.value
	case numberArray:
		return v.value
	}
	*block = append(*block, a)
	return arrayItem(len(*block) - 1)
}

// sessionHeld is an object given by its place: the array that it is under the core's mark, with what goes with it.
func sessionHeld(o standsWith, block *[]Array) Value {
	keys, values := []string{"@held"}, []Value{sessionArray(o, block)}
	arrays, opts := o.beside()
	for _, a := range arrays { // small-loop(what goes with one object)
		if a.array != nil {
			keys, values = append(keys, a.name), append(values, sessionArray(a.array, block))
		}
	}
	for _, v := range opts { // small-loop(as above)
		keys, values = append(keys, v.key), append(values, sessionValue(v.value, block))
	}
	return ValueDict(keys, values)
}

// callIn is the call of f in a session: every argument by its name, a list's items under one.
func (f *function) callIn(of *sessionOf, arrays []fnArray, opts []Option) (Outputs, error) {
	var keys []string
	var values []Value
	var block []Array
	items := map[string][]Value{}
	for _, a := range arrays { // small-loop(the function's arrays)
		if a.array == nil {
			continue
		}
		if items[a.name] == nil {
			keys = append(keys, a.name)
		}
		items[a.name] = append(items[a.name], sessionArray(a.array, &block))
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
		keys, values = append(keys, o.key), append(values, sessionValue(o.value, &block))
	}
	out, _, err := of.call(f.path, nil, keys, values, block)
	return out, err
}

// call is THE ONE CALL a session makes of what path names: its arguments by position and by name, the arrays among them in
// block. The answer's tensors, and the one that is from here on the estimator the call was made on (nil: none).
func (of *sessionOf) call(path string, positional []Value, keys []string, values []Value, block []Array) (Outputs, *SessionTensor, error) {
	given := []CallOption{Keyword("function", Str(path))}
	if len(positional) > 0 {
		given = append(given, Keyword("positional", ValueList(positional...)))
	}
	if len(keys) > 0 {
		given = append(given, Keyword("arguments", ValueDict(keys, values)))
	}
	r, err := of.model.callAdmit(of.method, block, nil, of.outs, given)
	if err != nil {
		return nil, nil, err
	}
	var ids []int64
	var names, classes Labels
	if got, ok := r.Outputs.Get("outputs"); ok {
		ids, _ = int64Words(got.Array)
	}
	if got, ok := r.Outputs.Get("names"); ok {
		names, _ = got.Array.(Labels)
	}
	if got, ok := r.Outputs.Get("classes"); ok {
		classes, _ = got.Array.(Labels)
	}
	// (the method's last output is "state": the state's place among the tensors, from 1)
	place := 0
	if len(r.Words) > 0 {
		place = int(r.Words[len(r.Words)-1])
	}
	var state *SessionTensor
	var out Outputs
	for k, name := range names { // small-loop(one answer's tensors)
		if k >= len(ids) {
			break
		}
		tensor := SessionTensor{of, ids[k]}
		if k == place-1 {
			state = &tensor
			continue
		}
		answer := Output{Name: name, Array: tensor}
		if texts, ok := strings.CutSuffix(name, ".@texts"); ok { // (feature_names_in_, the labels of a fit on texts)
			if answer.Array, err = of.texts(ids[k]); err != nil {
				return nil, nil, err
			}
			name, answer.Name = texts, texts
		}
		if k < len(classes) && classes[k] != "" {
			answer.Container = &SessionEstimator{of, classes[k], tensor}
		}
		whole, part, nested := strings.Cut(name, ".")
		if !nested {
			out = append(out, answer)
			continue
		}
		answer.Name = part
		if len(out) == 0 || out[len(out)-1].Name != whole {
			out = append(out, Output{Name: whole})
		}
		last := &out[len(out)-1]
		if strings.Trim(part, "0123456789") == "" { // (a list's items, "coeffs.0")
			last.Items = append(last.Items, answer)
		} else { // (a sparse matrix's parts, "lap.indptr": Output.SparseTensor)
			last.Map = append(last.Map, answer)
		}
	}
	return out, state, nil
}

// texts is the texts the tensor id stands for (Session.FunctionValue of it).
func (of *sessionOf) texts(id int64) (Array, error) {
	for _, md := range of.model.info.methods { // small-loop(the Session's methods, once per answer of texts)
		if md.name != "function_value" {
			continue
		}
		r, err := of.model.callAdmit(md, nil, nil, []admitOut{{kind: "data"}}, []CallOption{Keyword("h", Int(id))})
		if err != nil {
			return nil, err
		}
		got, _ := r.Outputs.Get("array")
		return got.Array, nil
	}
	return nil, newError("RuntimeError", "mojolearn: the library's Session has no function_value")
}

// SessionEstimator is an estimator of a Session: pca, err := PCAIn(s, PCAParams{NComponents: Some(3)}); _, err =
// pca.Fit(x); z, err := pca.Transform(x). Its methods take what the class's take, in the reference's order: a tensor of the
// session (Session.TensorOf, or the array an earlier call answered), an Array, another of its estimators, a Value or a Go
// value; what is given by name goes as Set(name, v). They answer tensors: each call is a node of the session. Its state is
// a value of the session too, so a saved program carries it. The core binds the arguments, and refuses what the class does
// not have in its own words.
type SessionEstimator struct {
	of *sessionOf
	// Class is the class's name.
	Class string
	// Tensor is the tensor of the session that is the estimator now.
	Tensor SessionTensor
}

// base makes an estimator of the session one that another of its estimators takes: GridSearchCVIn(s, GridSearchCVParams{..},
// With("estimator", Nested(ridge))), NamedItem("scale", scaler). It goes there as it is, its fit with
// it.
func (e *SessionEstimator) base() *Model { return &Model{name: e.Class, tensorOf: &e.Tensor} }

// inSession is a Session as what is made in it needs it (its generated method).
type inSession interface{ inSession() *sessionOf }

// makeOf is a generated class's <Name>In: the class made in a session with the settings its New takes.
func makeOf[S any](class string) func(s inSession, p S, more ...Option) (*SessionEstimator, error) {
	return func(s inSession, p S, more ...Option) (*SessionEstimator, error) {
		given, err := givenOptions(p, more)
		if err != nil {
			return nil, err
		}
		return makeIn(s.inSession(), class, given)
	}
}

// makePlainOf is makeOf for a class of no parameter struct.
func makePlainOf(class string) func(s inSession, more ...Option) (*SessionEstimator, error) {
	return func(s inSession, more ...Option) (*SessionEstimator, error) {
		given, err := paramOptions(nil, more)
		if err != nil {
			return nil, err
		}
		return makeIn(s.inSession(), class, given)
	}
}

func makeIn(of *sessionOf, class string, given []Option) (*SessionEstimator, error) {
	var grids []*gridEntry
	keys, values, err := valueOptions(class, given, &grids)
	if err != nil {
		return nil, err
	}
	var block []Array
	for k, v := range values { // small-loop(the settings given)
		values[k] = sessionValue(v, &block)
	}
	out, _, err := of.call(class, nil, keys, values, block)
	if err != nil {
		return nil, err
	}
	return out.model(0)
}

// model is the estimator output k is.
func (o Outputs) model(k int) (*SessionEstimator, error) {
	if k < len(o) {
		if e, ok := o[k].Container.(*SessionEstimator); ok {
			return e, nil
		}
		for _, item := range append(append([]Output{}, o[k].Items...), o[k].Map...) { // small-loop(a list of estimators)
			if e, ok := item.Container.(*SessionEstimator); ok {
				return e, nil
			}
		}
	}
	return nil, newError("TypeError", "mojolearn: the call answered no estimator")
}

// CallIn is the call of what path names, as its reference writes it: CallIn(s, "fft.rfft", x, 8) is s.fft.rfft(x, 8). Go has no
// attribute whose name is read at run time, and a method a function would write every wrapper twice: the path is a text, the
// arguments go by position in the reference's order and by name as Set(name, v), each what a method of a SessionEstimator
// takes.
func CallIn(s inSession, path string, args ...any) (Outputs, error) {
	out, _, err := s.inSession().callWith(path, nil, args)
	return out, err
}

// MakeIn is the class made in a session as its reference writes it: MakeIn(s, "KMeans", 4) is s.KMeans(4).
func MakeIn(s inSession, class string, args ...any) (*SessionEstimator, error) {
	out, _, err := s.inSession().callWith(class, nil, args)
	if err != nil {
		return nil, err
	}
	return out.model(0)
}

// Call is the call of the class's member name with args (SessionEstimator).
func (e *SessionEstimator) Call(name string, args ...any) (Outputs, error) {
	out, state, err := e.of.callWith(e.Class+"."+name, []Value{e.Tensor.Value()}, args)
	if err == nil && state != nil {
		e.Tensor = *state
	}
	return out, err
}

// callWith is call with args as the caller gives them, after the values positional holds.
func (of *sessionOf) callWith(path string, positional []Value, args []any) (Outputs, *SessionTensor, error) {
	name := path[strings.LastIndex(path, ".")+1:]
	var keys []string
	var values []Value
	var block []Array
	for _, a := range args { // small-loop(the call's arguments)
		if o, ok := a.(Option); ok {
			given, err := paramOptions(nil, []Option{o})
			if err != nil {
				return nil, nil, err
			}
			keys, values = append(keys, given[0].key), append(values, sessionValue(given[0].value, &block))
			continue
		}
		var v Value
		switch x := a.(type) {
		case *SessionEstimator:
			v = x.Tensor.Value()
		case standsWith:
			v = sessionHeld(x, &block)
		case Array:
			v = sessionArray(x, &block)
		case Estimator:
			v = Nested(x)
		default:
			given, err := paramOptions(nil, []Option{Set(name, a)})
			if err != nil {
				return nil, nil, err
			}
			v = sessionValue(given[0].value, &block)
		}
		positional = append(positional, v)
	}
	return of.call(path, positional, keys, values, block)
}

// Attribute is a fitted attribute, by its name.
func (e *SessionEstimator) Attribute(name string) (Outputs, error) { return e.Call(name) }

// Model is a fitted attribute that is an estimator (search.Model("best_estimator_")), the first of one that is a list (the
// others: Attribute's Items, each one's Container).
func (e *SessionEstimator) Model(name string) (*SessionEstimator, error) {
	out, err := e.Call(name)
	if err != nil {
		return nil, err
	}
	return out.model(0)
}
