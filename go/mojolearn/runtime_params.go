// SPDX-License-Identifier: Apache-2.0

// THE PARAMETER TABLE (lane thin6-g1, Andrew 2026-12-09, decided item 7: "Go uses the table"). Each estimator has ONE
// generated table <Name>Params, one row per parameter of Python's constructor (its name, the Go type it takes, its
// default as Python writes it, its doc), and each method with keywords a table <Name><Method>Keywords. A parameter is
// given by name with the ONE generic setter Set(name, v) (a method keyword with Arg(name, v)); the construction
// (newFrom, SetParams) and the method call (splitCall) read the row of that name to make v the core's value of the
// row's kind. A name the table does not hold (an alias a **kwargs class takes, a name the core refuses in its words)
// is sent by v's Go type. Nothing here decides a default or checks a value: the core does, in Python's words. A table
// is a package variable, built once; a row is looked up once per parameter given (a construction or a call's few
// keywords), never per element.
//
// (Deleted with it, lane thin6-g1: the typed parameter struct <Name>Params of Opt[T] fields with its paramSpec table
// and paramTable method, Opt / Some / NoneOf, and the per-keyword option functions <Name><Method><Keyword>(v) and
// <Name><Method><Keyword>None(), five to ten generated lines each.)

package mojolearn

import "fmt"

// ParamKind is the Go type a parameter takes and how it becomes the core's value (a table row states it).
type ParamKind uint8

const (
	ParamInt           ParamKind = iota // int (an int64 too): Int
	ParamFloat                          // float64 (an int too): Float
	ParamBool                           // bool: Bool
	ParamStr                            // string: Str (a path too)
	ParamNumbers                        // []float64: Numbers (a constructor's tuple or list of numbers)
	ParamVector                         // []float64: VectorValue (a method keyword's array of numbers)
	ParamTexts                          // []string: Texts
	ParamMatrix                         // *Matrix[float64]: MatrixValue
	ParamEstimator                      // Estimator: Nested
	ParamEstimatorList                  // []ListItem: NestedList
	ParamValue                          // Value (a union, a dict, a lent array, a named value), or a Go value above
	ParamTensor                         // int64 (an int too): a session tensor id (Int)
	ParamTensors                        // []int64: session tensor ids (TensorIDs)
	ParamBytes                          // [][]byte: ByteStrings
	ParamTupleTexts                     // [][]string: TupleTexts
	ParamDecimal                        // string: an integer beyond int64, its decimal digits (Decimal)
	ParamGridKind                       // []Grid: GridParam entries, one nested value per grid parameter
)

var paramKindNames = [...]string{"int", "float64", "bool", "string", "[]float64", "[]float64", "[]string",
	"*Matrix[float64]", "Estimator", "[]ListItem", "Value", "int64", "[]int64", "[][]byte", "[][]string",
	"string (decimal digits)", "[]Grid"}

// String is the Go type the kind takes.
func (k ParamKind) String() string {
	if int(k) < len(paramKindNames) {
		return paramKindNames[k]
	}
	return fmt.Sprintf("ParamKind(%d)", uint8(k))
}

// ParamRow is one parameter of a generated table: its Python name, the Go type it takes, its default as Python
// writes it, and its doc.
type ParamRow struct {
	Name    string
	Kind    ParamKind
	Default string
	Doc     string
}

// ParamTable is a generated estimator's parameters (<Name>Params) or a method's keywords (<Name><Method>Keywords),
// one row each, in Python's order: its Python name, the Go type it takes, its default as Python writes it, its doc.
// Give a parameter with Set(name, v) and a keyword with Arg(name, v) (nil for Python's None); only those given are
// sent, the core's default applies to the rest, and the core checks the values in Python's words.
type ParamTable []ParamRow

// Set gives the constructor parameter name the value v: a Go value of the type its table row states (an int, a
// float64, a string, a []float64, an Estimator, ...), a Value, or nil for Python's None. Only the parameters given are
// sent; every other takes the core's default. NewKMeans(Set("n_clusters", 3), Set("random_state", 0)).
func Set(name string, v any) Option { return Option{key: name, raw: v, pending: true} }

// Arg gives the method keyword name the value v (as Set does; the method's <Name><Method>Keywords table states its
// type). km.GetFeatureNamesOut(Arg("input_features", []string{"a", "b"})).
func Arg(name string, v any) CallOption { return CallOption{key: name, raw: v, pending: true} }

// Grid is one entry of a search's grid parameter (param_grid, param_distributions): the candidates of parameter Key in
// dict number Dict (0 for a single dict). Set a grid parameter to a []Grid, one entry per (dict, key), in order.
type Grid struct {
	Dict       int
	Key        string
	Candidates []Value
}

// kindOf is the kind of the row named name, and whether the table holds it (a nil table holds none).
func (t ParamTable) kindOf(name string) (ParamKind, bool) {
	for _, r := range t { // driver-loop: over one table's rows, once per parameter given
		if r.Name == name {
			return r.Kind, true
		}
	}
	return 0, false
}

// goKind is the kind a Go value is sent as when no row states one; numbers: a []float64's kind (ParamNumbers for a
// constructor, ParamVector for a method keyword).
func goKind(v any, numbers ParamKind) (ParamKind, bool) {
	switch v.(type) {
	case int, int64, int32:
		return ParamInt, true
	case float64, float32:
		return ParamFloat, true
	case bool:
		return ParamBool, true
	case string:
		return ParamStr, true
	case []float64:
		return numbers, true
	case []string:
		return ParamTexts, true
	case *Matrix[float64]:
		return ParamMatrix, true
	case []ListItem:
		return ParamEstimatorList, true
	case []int64:
		return ParamTensors, true
	case [][]byte:
		return ParamBytes, true
	case [][]string:
		return ParamTupleTexts, true
	case Estimator:
		return ParamEstimator, true
	}
	return 0, false
}

// valueOf is v, given for the parameter name, as the core's value: a Value as it is, nil as None, else by the kind
// of the table's row (by v's Go type when the table holds no such row). A Go value of another type is refused in
// words (a TypeError).
func (t ParamTable) valueOf(name string, v any, numbers ParamKind) (Value, error) {
	switch x := v.(type) {
	case nil:
		return None(), nil
	case Value:
		return x, nil
	}
	k, ok := t.kindOf(name)
	if !ok || k == ParamValue {
		if k, ok = goKind(v, numbers); !ok {
			return Value{}, newError("TypeError", fmt.Sprintf("mojolearn: %s: a Go %T is no parameter value", name, v))
		}
	}
	switch k {
	case ParamInt, ParamTensor:
		switch x := v.(type) {
		case int:
			return Int(int64(x)), nil
		case int64:
			return Int(x), nil
		case int32:
			return Int(int64(x)), nil
		}
	case ParamFloat:
		switch x := v.(type) {
		case float64:
			return Float(x), nil
		case float32:
			return Float(float64(x)), nil
		case int:
			return Float(float64(x)), nil
		case int64:
			return Float(float64(x)), nil
		}
	case ParamBool:
		if x, ok := v.(bool); ok {
			return Bool(x), nil
		}
	case ParamStr:
		if x, ok := v.(string); ok {
			return Str(x), nil
		}
	case ParamDecimal:
		if x, ok := v.(string); ok {
			return Decimal(x), nil
		}
	case ParamNumbers:
		if x, ok := v.([]float64); ok {
			return Numbers(x...), nil
		}
	case ParamVector:
		if x, ok := v.([]float64); ok {
			return VectorValue(x), nil
		}
	case ParamTexts:
		if x, ok := v.([]string); ok {
			return Texts(x...), nil
		}
	case ParamMatrix:
		if x, ok := v.(*Matrix[float64]); ok {
			return MatrixValue(x), nil
		}
	case ParamEstimator:
		if x, ok := v.(Estimator); ok {
			return Nested(x), nil
		}
	case ParamEstimatorList:
		if x, ok := v.([]ListItem); ok {
			return NestedList(x...), nil
		}
	case ParamTensors:
		if x, ok := v.([]int64); ok {
			return TensorIDs(x...), nil
		}
	case ParamBytes:
		if x, ok := v.([][]byte); ok {
			return ByteStrings(x...), nil
		}
	case ParamTupleTexts:
		if x, ok := v.([][]string); ok {
			return TupleTexts(x...), nil
		}
	}
	return Value{}, newError("TypeError", fmt.Sprintf("mojolearn: %s takes a Go %s, not a %T", name, k, v))
}

// paramOptions is THE ONE READER of the options given to a construction or set_params: every Set value made the
// core's by its row of table (a []Grid one GridParam option per entry), every other option as it is, in the order
// given. A nil table makes each by its Go type.
func paramOptions(table ParamTable, given []Option) ([]Option, error) {
	pending := false
	for _, o := range given { // small-loop(the options given: none made again when none is a Set value)
		pending = pending || o.pending
	}
	if !pending {
		return given, nil
	}
	out := make([]Option, 0, len(given))
	for _, o := range given { // driver-loop: over the options given (once per construction or set_params)
		if !o.pending {
			out = append(out, o)
			continue
		}
		if grid, ok := o.raw.([]Grid); ok {
			if k, held := table.kindOf(o.key); !held || k == ParamGridKind {
				for _, g := range grid { // small-loop(the grid's entries, as given)
					out = append(out, GridParam(o.key, g.Dict, g.Key, g.Candidates...))
				}
				continue
			}
		}
		v, err := table.valueOf(o.key, o.raw, ParamNumbers)
		if err != nil {
			return nil, err
		}
		out = append(out, With(o.key, v))
	}
	return out, nil
}

// ---- the generated estimator's shell (lane thin5-g1, D3; lane g1-size2: the mixins) ------------------------------
//
// Every generated estimator is `type <Name> struct { *Model; <its mixins> }` (runtime_mixins.go): the embedded *Model
// gives the members every model has (Digest, Save, SetParams by the class's table, ...), cloner gives Clone, and one
// mixin per shared method or accessor gives it. The type's bind fills the struct from a model (each mixin's model and
// method data, one positional literal); its info variable carries its Python name, its parameter table and wrapAs. The
// constructor, restore and loads are written ONCE here, generic over the type; each generated New / Restore / Load
// keeps its public name and is one call. (Deleted, lane g1-size2: wrapper, baseOf, setParamTable, and per estimator
// base, Clone and SetParams.)

// bound is a generated estimator type E: *E is an Estimator whose bind fills E from a model.
type bound[E any] interface {
	*E
	Estimator
	bind(m *Model)
}

// wrapped is m, made by a constructor, a restore, a load or a clone, as the generated type E of info (the model keeps
// info: its SetParams table, its Clone's type), or the error.
func wrapped[E any, P bound[E]](info *estimatorInfo, m *Model, err error) (*E, error) {
	if err != nil {
		return nil, err
	}
	m.info = info
	e := new(E)
	P(e).bind(m)
	return e, nil
}

// wrapAs is m as the generated type E (an estimatorInfo's wrap: estimatorWrapper, Clone). The caller has set m.info.
func wrapAs[E any, P bound[E]](m *Model) Estimator {
	e := P(new(E))
	e.bind(m)
	return e
}

// newFrom is a generated New<Name>: the options of `first` (its required arguments, in their order), then every
// parameter given (Set by the class's table, paramOptions; With and an alias as given), sent in ONE construction
// (newModel).
func newFrom[E any, P bound[E]](info *estimatorInfo, first, params []Option) (*E, error) {
	o, err := paramOptions(info.params, params)
	if err != nil {
		return nil, err
	}
	if len(first) > 0 {
		o = append(append([]Option{}, first...), o...)
	}
	m, err := newModel(info.name, o)
	return wrapped[E, P](info, m, err)
}

// restoreAs is a generated Restore<Name>: the model made again from what Save kept (restoreModel).
func restoreAs[E any, P bound[E]](info *estimatorInfo, s *SavedState) (*E, error) {
	m, err := restoreModel(info.name, s)
	return wrapped[E, P](info, m, err)
}

// loadAs is a generated Load<Name>: a fitted model of the class from a model file's bytes (loadModel).
func loadAs[E any, P bound[E]](info *estimatorInfo, data []byte) (*E, error) {
	m, err := loadModel(info.name, data)
	return wrapped[E, P](info, m, err)
}

// loadFileAs is a generated Load<Name>File: loadAs of the model file at path (loadModelFile).
func loadFileAs[E any, P bound[E]](info *estimatorInfo, path string) (*E, error) {
	m, err := loadModelFile(info.name, path)
	return wrapped[E, P](info, m, err)
}

// newOf, restoreOf, loadOf and loadFileOf are a generated class's New<Name> (one without required arguments),
// Restore<Name>, Load<Name> and Load<Name>File as ONE generic instantiation each (lane mrun-g1: one line apiece in the
// generated file, `var NewKMeans = newOf[KMeans](kMeansInfo)`; the call form is unchanged: NewKMeans(Set(...))).
func newOf[E any, P bound[E]](info *estimatorInfo) func(params ...Option) (*E, error) {
	return func(params ...Option) (*E, error) { return newFrom[E, P](info, nil, params) }
}

func restoreOf[E any, P bound[E]](info *estimatorInfo) func(s *SavedState) (*E, error) {
	return func(s *SavedState) (*E, error) { return restoreAs[E, P](info, s) }
}

func loadOf[E any, P bound[E]](info *estimatorInfo) func(data []byte) (*E, error) {
	return func(data []byte) (*E, error) { return loadAs[E, P](info, data) }
}

func loadFileOf[E any, P bound[E]](info *estimatorInfo) func(path string) (*E, error) {
	return func(path string) (*E, error) { return loadFileAs[E, P](info, path) }
}

// answerAs is a generated method's answer as its typed result R (the type the method's output form states), or the
// error. An answer of another type is refused in words (lane g1-size2 audit: it was an unchecked assertion, a panic);
// no answer (nil) is R's zero value.
func answerAs[R any](out Array, err error) (R, error) {
	var zero R
	if err != nil {
		return zero, err
	}
	if out == nil {
		return zero, nil
	}
	r, ok := out.(R)
	if !ok {
		return zero, newError("TypeError", fmt.Sprintf("mojolearn: the core answered a %T where %T was expected", out, zero))
	}
	return r, nil
}
