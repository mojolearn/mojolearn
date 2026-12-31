// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE OBJECTS THAT HOLD A FIT (hand-written, generic; lane w779). scipy.interpolate's classes, from the manifest's
// "objects": the generated New<Object> calls the object's fit once and holds its outputs and the arguments its methods
// take; each generated method is one call of a public function with them. Nothing is computed here, and nothing here names
// an object, an argument or a function: the generated rows do.

package mojolearn

import "fmt"

// heldArray is an array a function takes: its name and rank word (fnArray), whether it is a list of arrays.
type heldArray struct {
	name string
	rank int
	list bool
}

// objectRule says what a held argument is that was not given: value, always (when "") or where the argument `when` is the
// text `is`.
type objectRule struct {
	param string
	value Value
	when  string
	is    string
}

// objectRow is an object: whose methods it has, the function called at construction (nil: none), the outputs kept (those
// in numbers one integer each), its arguments (takes: the values), which it holds, their rules.
type objectRow struct {
	name, makes string
	fit         *function
	fitArrays   []heldArray
	fitValues   []string
	keeps       []string
	numbers     []string
	takes       []string
	holds       []string
	defaults    []objectRule
}

// ownValue is a method's own value: its name, the function's, whether it stands for a held one when given.
type ownValue struct {
	name, target string
	falls        bool
}

// objectMethod is a method: its function, the arrays and values that one gets (held or the method's own), the row whose
// object the outputs make (nil: the outputs are the answer), the rules on that object's held values (nil: on the values of
// this call that are not given); and of such an object the outputs it keeps (those in numbers one integer each), the
// method's own arguments it holds from then on and the held ones it does not get.
type objectMethod struct {
	name     string
	fn       *function
	arrays   []heldArray
	values   []string
	own      []ownValue
	answers  *objectRow
	sets     []objectRule
	keeps    []string
	numbers  []string
	replaces []string
	drops    []string
}

// heldFit is what an object holds. The arrays given by the caller are held as they are (never copied): change one and the
// object's next call sees it.
type heldFit struct {
	kind   string
	arrays map[string][]Array
	values map[string]Value
}

// Array is the array the object holds under this name (a spline's coefficients "c"), nil when it holds none.
func (h heldFit) Array(name string) Array {
	if a := h.arrays[name]; len(a) == 1 {
		return a[0]
	}
	return nil
}

// standsWith is an object that is one of its arrays where a function takes one, and with which further arguments of that
// function go (the schema's "stands_for" with "with": a control path's knots and interpolation, CdeCdeint(path, ...)).
type standsWith interface {
	Array
	beside() ([]fnArray, []Option)
}

// besides adds what goes with the objects among a call's arrays; an argument the call gives itself stands.
func besides(arrays []fnArray, opts []Option) ([]fnArray, []Option) {
	for _, a := range arrays { // small-loop(the function's arrays, as the call gave them)
		o, with := a.array.(standsWith)
		if !with {
			continue
		}
		more, values := o.beside()
		for _, m := range more { // small-loop(what goes with one object)
			given := false
			for _, b := range arrays { // small-loop(as above)
				given = given || (b.name == m.name && b.array != nil)
			}
			if !given {
				arrays = append(arrays[:len(arrays):len(arrays)], m)
			}
		}
		for _, v := range values { // small-loop(as above)
			opts = withOption(opts, v)
		}
	}
	return arrays, opts
}

func contains(names []string, name string) bool {
	for _, n := range names {
		if n == name {
			return true
		}
	}
	return false
}

func (v Value) isText(text string) bool { return v.hasText && v.text == text }

// ruled sets the held values the rules say, the first that holds of each argument.
func ruled(held map[string]Value, rules []objectRule, seen map[string]Value, over bool) {
	done := map[string]bool{}
	for _, r := range rules { // small-loop(the schema's rules, at most two)
		if v, given := held[r.param]; done[r.param] || (!over && given && v.kind != None().kind) {
			continue
		}
		if r.when != "" && !seen[r.when].isText(r.is) {
			continue
		}
		held[r.param] = r.value
		done[r.param] = true
	}
}

// keep holds the outputs `keeps` of what's call, those in numbers as one integer each.
func (h heldFit) keep(what string, keeps, numbers []string, out Outputs) error {
	for _, name := range keeps { // small-loop(the outputs kept)
		o, ok := out.Get(name)
		if !ok {
			return newError("RuntimeError", fmt.Sprintf("mojolearn: %s: its function answered no %s", what, name))
		}
		if contains(numbers, name) {
			h.values[name] = Int(firstWord(o))
		} else {
			h.arrays[name] = []Array{o.Array}
		}
	}
	return nil
}

func laid(arrays []heldArray, given map[string][]Array) []fnArray {
	out := make([]fnArray, 0, len(arrays))
	for _, a := range arrays { // small-loop(the function's arrays)
		items, ok := given[a.name]
		if a.list {
			out = appendList(out, a.name, items, a.rank)
		} else if ok {
			out = append(out, fnArray{a.name, items[0], a.rank})
		}
	}
	return out
}

func optionsOf(names []string, given map[string]Value) []Option {
	out := make([]Option, 0, len(names))
	for _, name := range names { // small-loop(the function's values)
		if v, ok := given[name]; ok {
			out = append(out, With(name, v))
		}
	}
	return out
}

// valuesOf reads the options of an object's constructor or method by name; a name it does not take is refused.
func valuesOf(what string, opts []Option, takes func(string) (string, bool)) (map[string]Value, error) {
	keys, values, err := valueOptions(what, opts, nil)
	if err != nil {
		return nil, err
	}
	out := make(map[string]Value, len(keys))
	for i, key := range keys { // small-loop(the options given)
		name, ok := takes(key)
		if !ok {
			return nil, newError("TypeError", fmt.Sprintf("%s got an unexpected keyword argument '%s'", what, key))
		}
		out[name] = values[i]
	}
	return out, nil
}

// coordinates is Coordinates' answer: an Array only where the points asked for go (pointsOf reads its items).
type coordinates []Array

// Coordinates is the points asked for as one coordinate array per dimension (SciPy's tuple (X, Y)), which broadcast
// against one another: InterpolateGriddata(points, values, Coordinates(x, y)).
func Coordinates(arrays ...Array) Array { return coordinates(arrays) }

func (c coordinates) DType() DType {
	if len(c) == 0 || c[0] == nil {
		return Float64
	}
	return c[0].DType()
}

func (c coordinates) Shape() []int { return []int{len(c)} }

func (c coordinates) view() (arrayView, error) {
	return arrayView{}, newError("TypeError", "mojolearn: Coordinates are the points asked for, not one array")
}

// pointsOf is the arrays of points given as one array or as Coordinates.
func pointsOf(a Array) []Array {
	if c, several := a.(coordinates); several {
		return c
	}
	return []Array{a}
}

// answeredFit is the object a function answers (make_interp_spline's BSpline): out kept, and what it holds of the options.
func answeredFit(row *objectRow, out Outputs, opts []Option) (heldFit, error) {
	h := heldFit{kind: row.makes, arrays: map[string][]Array{}, values: map[string]Value{}}
	given, err := valuesOf(row.name, opts, func(k string) (string, bool) { return k, contains(row.takes, k) })
	if err != nil {
		return h, err
	}
	for _, name := range row.holds { // small-loop(the arguments held)
		if v, ok := given[name]; ok {
			h.values[name] = v
		}
	}
	ruled(h.values, row.defaults, given, false)
	return h, h.keep(row.name, row.keeps, row.numbers, out)
}

// answeredCall is one call of a function that answers an object, and the object (answeredFit).
func answeredCall(row *objectRow, fn *function, arrays []fnArray, opts []Option) (heldFit, error) {
	out, err := fn.call(arrays, opts)
	if err != nil {
		return heldFit{}, err
	}
	return answeredFit(row, out, opts)
}

// newHeldFit makes an object: its arrays by name and its options.
func newHeldFit(row *objectRow, arrays map[string][]Array, opts []Option) (heldFit, error) {
	h := heldFit{kind: row.makes, arrays: map[string][]Array{}, values: map[string]Value{}}
	given, err := valuesOf(row.name, opts, func(k string) (string, bool) { return k, contains(row.takes, k) })
	if err != nil {
		return h, err
	}
	for _, name := range row.holds { // small-loop(the arguments held)
		if a, ok := arrays[name]; ok {
			h.arrays[name] = a
		} else if v, ok := given[name]; ok {
			h.values[name] = v
		}
	}
	ruled(h.values, row.defaults, given, false)
	if row.fit == nil {
		return h, nil
	}
	out, err := row.fit.call(laid(row.fitArrays, arrays), optionsOf(row.fitValues, given))
	if err != nil {
		return h, err
	}
	return h, h.keep(row.name, row.keeps, row.numbers, out)
}

// ask is a method's call.
func (h heldFit) ask(m *objectMethod, own map[string][]Array, opts []Option) (Outputs, error) {
	arrays, values, err := h.asked(m, own, opts)
	if err != nil {
		return nil, err
	}
	return m.fn.call(laid(m.arrays, arrays), optionsOf(m.values, values))
}

// asked is what a method's call is made with: what the object holds, then the method's own arrays and options.
func (h heldFit) asked(m *objectMethod, own map[string][]Array, opts []Option) (map[string][]Array, map[string]Value, error) {
	falls := map[string]bool{}
	given, err := valuesOf(h.kind+"."+m.name, opts, func(k string) (string, bool) {
		for _, o := range m.own { // small-loop(the method's values)
			if k == o.name || k == o.target {
				falls[o.target] = o.falls
				return o.target, true
			}
		}
		return "", false
	})
	if err != nil {
		return nil, nil, err
	}
	arrays, values := map[string][]Array{}, map[string]Value{}
	for name, a := range h.arrays {
		arrays[name] = a
	}
	for name, a := range own {
		arrays[name] = a
	}
	for name, v := range h.values {
		values[name] = v
	}
	for name, v := range given {
		if !(falls[name] && v.kind == None().kind) {
			values[name] = v
		}
	}
	if m.answers == nil {
		ruled(values, m.sets, values, false) // (Derivative(x) is of order 1)
	}
	return arrays, values, nil
}

// like is another object from a method's outputs, its held arguments this one's, the method's own where they stand for
// them, or what the method's rules say.
func (h heldFit) like(m *objectMethod, own map[string][]Array, opts []Option) (heldFit, error) {
	made := heldFit{kind: m.answers.makes, arrays: map[string][]Array{}, values: map[string]Value{}}
	arrays, values, err := h.asked(m, own, opts)
	if err != nil {
		return made, err
	}
	out, err := m.fn.call(laid(m.arrays, arrays), optionsOf(m.values, values))
	if err != nil {
		return made, err
	}
	for name, a := range h.arrays {
		if !contains(m.drops, name) {
			made.arrays[name] = a
		}
	}
	for name, v := range h.values {
		if !contains(m.drops, name) {
			made.values[name] = v
		}
	}
	for _, name := range m.replaces { // small-loop(the method's arguments)
		if a, ok := arrays[name]; ok {
			made.arrays[name] = a
		} else if v, ok := values[name]; ok {
			made.values[name] = v
		}
	}
	ruled(made.values, m.sets, h.values, true)
	return made, made.keep(m.name, m.keeps, m.numbers, out)
}
