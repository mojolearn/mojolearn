// SPDX-License-Identifier: Apache-2.0

// THE TYPED PARAMETER STRUCT (lane thin4-g1, Andrew 2026-12-10: Go's compact wrapper form). Each estimator has ONE
// generated struct <Name>Params, one field per parameter of Python's constructor, its doc comment the parameter's doc,
// written once. New<Name>(p) and SetParams(p) read it through ONE generic function here (paramOptions) and the
// estimator's generated table (field index -> the core's parameter name and value kind): no reflection, nothing
// resolved per call beyond one pass over the struct's fields (a construction or set_params, never a hot path). The
// compiler checks every field name and every value's type; the core checks the values, in Python's words.
//
// UNSET IS NOT ZERO: each field is an Opt[T]. Its zero value is "not given" (the parameter is not sent and the core's
// default applies); Some(v) gives v, so a user's 0 and a default of 1.0 stay different; NoneOf[T]() gives Python's
// None (a parameter that does not take None refuses it in the core's words). Nothing here decides a default or checks
// a value.
//
// (Deleted with it: the per-parameter option functions <Name><Param>(v) Option and <Name><Param>None() Option, five to
// ten generated lines each.)

package mojolearn

// Opt is one parameter of a <Name>Params struct: not given (its zero value), a value (Some) or Python's None (NoneOf).
type Opt[T any] struct {
	v     T
	state uint8 // 0 not given, 1 a value, 2 None
}

// Some gives a parameter the value v.
func Some[T any](v T) Opt[T] { return Opt[T]{v: v, state: 1} }

// NoneOf gives a parameter Python's None (where Python's parameter takes None).
func NoneOf[T any]() Opt[T] { return Opt[T]{state: 2} }

// Get answers the value given and true, or the zero T and false when the parameter is not given or None.
func (o Opt[T]) Get() (T, bool) { return o.v, o.state == 1 }

// IsNone reports whether the parameter is given as Python's None.
func (o Opt[T]) IsNone() bool { return o.state == 2 }

// given is the field as the generic reader sees it: the value boxed once, and its state.
func (o Opt[T]) given() (any, uint8) { return o.v, o.state }

// optional is any Opt[T] (the generated paramTable lists a struct's fields as these, in the table's order).
type optional interface{ given() (any, uint8) }

// Grid is one entry of a search's grid parameter (param_grid, param_distributions): the candidates of parameter Key in
// dict number Dict (0 for a single dict). A grid field takes them in order, one per (dict, key).
type Grid struct {
	Dict       int
	Key        string
	Candidates []Value
}

// paramKind is how a field's Go value becomes the core's value (the generated table states it per field).
type paramKind uint8

const (
	paramInt           paramKind = iota // int: Int
	paramFloat                          // float64: Float
	paramBool                           // bool: Bool
	paramStr                            // string: Str (a path too)
	paramNumbers                        // []float64: Numbers (a tuple or list of numbers)
	paramMatrix                         // *Matrix[float64]: MatrixValue
	paramEstimator                      // Estimator: Nested
	paramEstimatorList                  // []ListItem: NestedList
	paramValue                          // Value: as given (a union, a dict, a lent array, a named value)
	paramTensor                         // int64: a session tensor id (Int)
	paramTensors                        // []int64: session tensor ids (TensorIDs)
	paramBytes                          // [][]byte: ByteStrings
	paramTupleTexts                     // [][]string: TupleTexts
	paramDecimal                        // string: an integer beyond int64, its decimal digits (Decimal)
	paramGrid                           // []Grid: GridParam entries, one nested value per grid parameter
)

// paramSpec is one field of a <Name>Params struct: the core's parameter name and the value's kind.
type paramSpec struct {
	name string
	kind paramKind
}

// paramStruct is a generated <Name>Params: its table (a package variable, built once) and its fields in the table's
// order (thin5-g1: one generated method, was two).
type paramStruct interface {
	paramTable() ([]paramSpec, []optional)
}

// ---- the generated estimator's common bodies (lane thin5-g1, D3) ------------------------------------------------
//
// Every generated estimator is `type <Name> struct{ *Model }` with the same constructor, restore, load, clone,
// SetParams and typed-method bodies; those bodies are written ONCE here, generic over the wrapper type, and each
// generated method stays a named, typed method of its own (the same public method set) whose body is one call.

// wrapper is a generated estimator type: a struct of one embedded *Model (go_template.estimator_go).
type wrapper interface{ ~struct{ *Model } }

// baseOf is a generated estimator's Model (its base method), nil for a nil estimator.
func baseOf[E wrapper](e *E) *Model {
	if e == nil {
		return nil
	}
	return struct{ *Model }(*e).Model
}

// wrapped is m, made by a constructor, a restore, a load or a clone, as the generated type E, or the error.
func wrapped[E wrapper](m *Model, err error) (*E, error) {
	if err != nil {
		return nil, err
	}
	return &E{m}, nil
}

// newFrom is a generated New<Name>: the options of `first` (its required arguments, in their order), then every field
// of p given (paramOptions), then `more` (a **kwargs class's opts), sent in ONE construction (newModel).
func newFrom[E wrapper](class string, p paramStruct, first, more []Option) (*E, error) {
	o, err := paramOptions(p)
	if err != nil {
		return nil, err
	}
	if len(first) > 0 {
		o = append(first, o...)
	}
	return wrapped[E](newModel(class, append(o, more...)))
}

// setParamStruct is a generated SetParams: the fields of p given replace the model's own (Model.SetParams).
func (m *Model) setParamStruct(p paramStruct) error {
	o, err := paramOptions(p)
	if err != nil {
		return err
	}
	return m.SetParams(o...)
}

// answerAs is a generated method's answer as its typed result R (the type the method's output form states), or the
// error.
func answerAs[R any](out Array, err error) (R, error) {
	if err != nil {
		var zero R
		return zero, err
	}
	return out.(R), nil
}

// paramOptions is THE ONE READER of a <Name>Params: every field given, as the option the core takes (its name, its
// value of the stated kind; None for NoneOf), in the struct's order. A field not given is not sent. Nothing is checked
// here but the generated table against the struct (a mismatch is a generator defect, refused in words).
func paramOptions(p paramStruct) ([]Option, error) {
	specs, fields := p.paramTable()
	if len(fields) != len(specs) {
		return nil, newError("RuntimeError", "mojolearn: a parameter struct and its generated table disagree")
	}
	var opts []Option
	// driver-loop: over the struct's fields (once per construction or set_params)
	for i, f := range fields {
		v, state := f.given()
		if state == 0 {
			continue
		}
		s := specs[i]
		if state == 2 {
			opts = append(opts, With(s.name, None()))
			continue
		}
		var val Value
		switch s.kind {
		case paramInt:
			val = Int(int64(v.(int)))
		case paramFloat:
			val = Float(v.(float64))
		case paramBool:
			val = Bool(v.(bool))
		case paramStr:
			val = Str(v.(string))
		case paramNumbers:
			val = Numbers(v.([]float64)...)
		case paramMatrix:
			val = MatrixValue(v.(*Matrix[float64]))
		case paramEstimator:
			val = Nested(v.(Estimator))
		case paramEstimatorList:
			val = NestedList(v.([]ListItem)...)
		case paramValue:
			val = v.(Value)
		case paramTensor:
			val = Int(v.(int64))
		case paramTensors:
			val = TensorIDs(v.([]int64)...)
		case paramBytes:
			val = ByteStrings(v.([][]byte)...)
		case paramTupleTexts:
			val = TupleTexts(v.([][]string)...)
		case paramDecimal:
			val = Decimal(v.(string))
		case paramGrid:
			for _, g := range v.([]Grid) { // small-loop(the grid's entries, as given)
				opts = append(opts, GridParam(s.name, g.Dict, g.Key, g.Candidates...))
			}
			continue
		default:
			return nil, newError("RuntimeError", "mojolearn: a parameter of an unknown kind in a generated table")
		}
		opts = append(opts, With(s.name, val))
	}
	return opts, nil
}
