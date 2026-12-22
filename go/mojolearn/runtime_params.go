// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE TYPED PARAMETER STRUCT (lane go-api, 2026-12-10, brief go-typed: Go's parameters are checked by the compiler
// again, in compact form). Each estimator has ONE generated struct <Name>Params, one field per parameter of Python's
// constructor that New<Name> does not take as an argument: the field's Go type the parameter's (an Opt of it), its tag
// the core's name, its trailing comment its doc and default. The struct IS the table: the runtime reads its type ONCE
// (reflect, cached per type at first use: paramsOf / paramSetOf) into the packed form the generated table was (each
// field's index, core name and value kind), and each construction makes the fields given the core's values in one
// pass over that form. A method with declared keywords has the same struct <Name><Method>Args, given with Args(s).
//   - UNSET IS NOT ZERO: a field's zero value is "not given" (not sent: the core's default applies); Some(v) gives v,
//     NoneOf[T]() gives Python's None (a parameter that does not take None refuses it in the core's words).
//   - A misspelled field or a value of the wrong type does not compile: KMeansParams{NClusters: Some(3)}.
//   - Set(name, v) / Arg(name, v) stay the escape for a parameter by name (an alias a **kwargs class takes, a name the
//     struct does not hold): made the core's value by the struct's field of that name, else by v's Go type.
// Nothing here decides a default or checks a value: the core does, in Python's words. Cost (Care): the reflection is
// paid once per struct type per process; a construction or a call reads its struct's fields once (a handful), never
// per element.
//
// (Deleted with it, lane go-api: lane thin6-g1's generated ParamTable variables <Name>Params / <Name><Method>Keywords,
// one table row per parameter, and the exported ParamTable, ParamRow and ParamKind names: the struct type is the
// table now, its packed form unexported.)

package mojolearn

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
)

// ---- Opt: one parameter given, or not, or None ---------------------------------------------------------------------

// Opt is one field of a <Name>Params or <Name><Method>Args struct: not given (its zero value), a value (Some) or
// Python's None (NoneOf).
type Opt[T any] struct {
	v     T
	state uint8 // 0 not given, 1 a value, 2 None (read by the runtime at this field index: optState)
}

// optState is the index of Opt's state field (its second), read by reflection with no boxing.
const optState = 1

// Some gives a parameter the value v: Some(3) for an Opt[int], Some(0.5) for an Opt[float64].
func Some[T any](v T) Opt[T] { return Opt[T]{v: v, state: 1} }

// NoneOf gives a parameter Python's None (where Python's parameter takes None): NoneOf[int]().
func NoneOf[T any]() Opt[T] { return Opt[T]{state: 2} }

// Get answers the value given and true, or the zero T and false when the parameter is not given or None.
func (o Opt[T]) Get() (T, bool) { return o.v, o.state == 1 }

// IsNone reports whether the parameter is given as Python's None.
func (o Opt[T]) IsNone() bool { return o.state == 2 }

// given is the value given, boxed once (read only for a field given).
func (o Opt[T]) given() any { return o.v }

// optional is any Opt[T] (a <Name>Params field).
type optional interface{ given() any }

var optionalType = reflect.TypeOf((*optional)(nil)).Elem()

// ---- the value kinds -------------------------------------------------------------------------------------------------

// paramKind is the Go type a parameter takes and how it becomes the core's value (the struct field's type states it).
type paramKind uint8

const (
	paramInt           paramKind = iota // int (an int64 too): Int
	paramFloat                          // float64 (an int too): Float
	paramBool                           // bool: Bool
	paramStr                            // string: Str (a path too)
	paramNumbers                        // []float64: untypedNumbers (the core chooses tuple, list or array; B5)
	paramTexts                          // []string: Texts
	paramMatrix                         // *Matrix[float64]: MatrixValue
	paramEstimator                      // Estimator: Nested
	paramEstimatorList                  // []ListItem: NestedList
	paramValue                          // Value (a union, a dict, a lent array, a named value), or a Go value above
	paramTensor                         // int64 (an int too): a session tensor id (Int)
	paramTensors                        // []int64: session tensor ids (TensorIDs)
	paramBytes                          // [][]byte: ByteStrings
	paramTupleTexts                     // [][]string: TupleTexts
	paramDecimal                        // string: an integer beyond int64, its decimal digits (Decimal; tag ",decimal")
	paramGridKind                       // []Grid: GridParam entries, one nested value per grid parameter
	paramIntegerLists                   // [][]int64: lists of whole numbers (IntegerLists: decode_batch's id lists)
)

var paramKindNames = [...]string{"int", "float64", "bool", "string", "[]float64", "[]string",
	"*Matrix[float64]", "Estimator", "[]ListItem", "Value", "int64", "[]int64", "[][]byte", "[][]string",
	"string (decimal digits)", "[]Grid", "[][]int64"}

// String is the Go type the kind takes.
func (k paramKind) String() string {
	if int(k) < len(paramKindNames) {
		return paramKindNames[k]
	}
	return fmt.Sprintf("paramKind(%d)", uint8(k))
}

// kindOfType is the kind of an Opt's element type, and whether it is a parameter type. Asked once per struct field per
// process (paramSetOf).
func kindOfType(t reflect.Type) (paramKind, bool) {
	switch t {
	case reflect.TypeOf(int(0)):
		return paramInt, true
	case reflect.TypeOf(int64(0)):
		return paramTensor, true
	case reflect.TypeOf(float64(0)):
		return paramFloat, true
	case reflect.TypeOf(false):
		return paramBool, true
	case reflect.TypeOf(""):
		return paramStr, true
	case reflect.TypeOf([]float64(nil)):
		return paramNumbers, true
	case reflect.TypeOf([]string(nil)):
		return paramTexts, true
	case reflect.TypeOf((*Matrix[float64])(nil)):
		return paramMatrix, true
	case reflect.TypeOf((*Estimator)(nil)).Elem():
		return paramEstimator, true
	case reflect.TypeOf([]ListItem(nil)):
		return paramEstimatorList, true
	case reflect.TypeOf(Value{}):
		return paramValue, true
	case reflect.TypeOf([]int64(nil)):
		return paramTensors, true
	case reflect.TypeOf([][]byte(nil)):
		return paramBytes, true
	case reflect.TypeOf([][]string(nil)):
		return paramTupleTexts, true
	case reflect.TypeOf([]Grid(nil)):
		return paramGridKind, true
	case reflect.TypeOf([][]int64(nil)):
		return paramIntegerLists, true
	}
	return 0, false
}

// Set gives the constructor parameter name the value v by name (the escape beside the typed <Name>Params: an alias a
// **kwargs class takes, a name the struct does not hold): a Go value of the type the struct's field of that name
// takes, a Value, or nil for Python's None. NewKMeans(KMeansParams{}, Set("n_clusters", 3)).
func Set(name string, v any) Option { return Option{key: name, raw: v, pending: true} }

// Arg gives the method keyword name the value v by name (as Set does; the method's <Name><Method>Args struct states
// its type). km.GetFeatureNamesOut(Arg("input_features", []string{"a", "b"})).
func Arg(name string, v any) CallOption { return CallOption{key: name, raw: v, pending: true} }

// Args gives a method its keywords as the method's typed struct <Name><Method>Args (each field given is sent; the
// compiler checks every field's name and type): rf.Fit(x, y, Args(RandomForestClassifierFitArgs{...})). A struct of
// another method is refused in words.
func Args(s any) CallOption { return CallOption{args: s} }

// Grid is one entry of a search's grid parameter (param_grid, param_distributions): the candidates of parameter Key in
// dict number Dict (0 for a single dict). Give a grid parameter a []Grid, one entry per (dict, key), in order.
type Grid struct {
	Dict       int
	Key        string
	Candidates []Value
}

// ---- the struct's packed form (THE TABLE, read once per type) --------------------------------------------------------

// paramField is one field of a parameter struct: its index, the core's name (its tag) and its value kind.
type paramField struct {
	index int
	name  string
	kind  paramKind
}

// paramSet is a parameter struct type's packed form: its fields in the struct's order (err: a type that is no
// parameter struct, refused in words where it is given).
type paramSet struct {
	typ    reflect.Type
	fields []paramField
	err    error
}

// paramSets caches every packed form by its struct type: read once per type per process. (Lane adopt-go-cpp, B5:
// deleted paramKey's `keyword` half, which read a method's Args again so its []float64 became an ARRAY.)
var paramSets sync.Map

// paramsOf is the packed form of the constructor parameter struct S (an estimatorInfo's params).
func paramsOf[S any]() *paramSet { return paramSetOf(reflect.TypeOf((*S)(nil)).Elem()) }

// argsOf is the packed form of the method keyword struct S (a methodInfo's args).
func argsOf[S any]() *paramSet { return paramSetOf(reflect.TypeOf((*S)(nil)).Elem()) }

// paramSetOf reads struct type t once and caches it.
func paramSetOf(t reflect.Type) *paramSet {
	key := t
	if s, ok := paramSets.Load(key); ok {
		return s.(*paramSet)
	}
	s := &paramSet{typ: t}
	if t.Kind() != reflect.Struct {
		s.err = newError("TypeError", fmt.Sprintf("mojolearn: a %s is no parameter struct", t))
	} else {
		// driver-loop: over the struct type's fields, once per type per process
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			tag, ok := f.Tag.Lookup("ml")
			if !ok || !f.IsExported() || !f.Type.Implements(optionalType) || f.Type.Kind() != reflect.Struct {
				s.err = newError("TypeError", fmt.Sprintf("mojolearn: %s.%s is no parameter field (an Opt with an "+
					"`ml` tag)", t, f.Name))
				break
			}
			name, option, _ := strings.Cut(tag, ",")
			kind, known := kindOfType(f.Type.Field(0).Type)
			// (lane adopt-go-cpp, core-forms B5: deleted, a method keyword's []float64 made an ARRAY and a
			// constructor's a NUMBERS here: the core chooses by the parameter's stated type, untypedNumbers)
			switch {
			case option == "decimal" && kind == paramStr:
				kind = paramDecimal
			case !known:
				s.err = newError("TypeError", fmt.Sprintf("mojolearn: %s.%s holds a %s, no parameter type", t,
					f.Name, f.Type.Field(0).Type))
			}
			if !known {
				break
			}
			s.fields = append(s.fields, paramField{index: i, name: name, kind: kind})
		}
	}
	actual, _ := paramSets.LoadOrStore(key, s)
	return actual.(*paramSet)
}

// kindOf is the kind of the field named name, and whether the struct holds it (a nil set holds none).
func (s *paramSet) kindOf(name string) (paramKind, bool) {
	if s == nil {
		return 0, false
	}
	for _, f := range s.fields { // driver-loop: over one struct's fields, once per parameter given by name
		if f.name == name {
			return f.kind, true
		}
	}
	return 0, false
}

// each calls do for every field of p (a value of the set's type) that is given, in the struct's order: its value
// (boxed once) or none for Python's None. A field not given costs one integer read.
func (s *paramSet) each(p reflect.Value, do func(f paramField, v any, none bool) error) error {
	for _, f := range s.fields { // driver-loop: over the struct's fields, once per construction or call
		fv := p.Field(f.index)
		var err error
		switch fv.Field(optState).Uint() {
		case 0:
			continue
		case 2:
			err = do(f, nil, true)
		default:
			err = do(f, fv.Interface().(optional).given(), false)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// structOptions are the fields of the parameter struct p given, as the options the core takes, in the struct's order
// (None for NoneOf; a []Grid one GridParam option per entry).
func structOptions(s *paramSet, p reflect.Value) ([]Option, error) {
	if s.err != nil {
		return nil, s.err
	}
	var out []Option
	err := s.each(p, func(f paramField, v any, none bool) error {
		if none {
			out = append(out, With(f.name, None()))
			return nil
		}
		if grid, ok := v.([]Grid); ok {
			for _, g := range grid { // small-loop(the grid's entries, as given)
				out = append(out, GridParam(f.name, g.Dict, g.Key, g.Candidates...))
			}
			return nil
		}
		val, err := convertParam(f.name, v, f.kind)
		if err != nil {
			return err
		}
		out = append(out, With(f.name, val))
		return nil
	})
	return out, err
}

// argsValues appends the fields of the method keyword struct a given (Args) to keys / values: a struct of the
// method's own type (want; nil for a method of no generated data: a dynamic CallMethod, read by a's own type).
func argsValues(want *paramSet, method string, a any, keys []string, values []Value) ([]string, []Value, error) {
	t := reflect.TypeOf(a)
	s := want
	if s == nil {
		if t == nil {
			return keys, values, newError("TypeError", "mojolearn: Args(nil) holds no keywords")
		}
		s = paramSetOf(t)
	} else if t != s.typ {
		return keys, values, newError("TypeError", fmt.Sprintf("mojolearn: %s takes its keywords as a %s, not a %v",
			method, s.typ, t))
	}
	if s.err != nil {
		return keys, values, s.err
	}
	err := s.each(reflect.ValueOf(a), func(f paramField, v any, none bool) error {
		val := None()
		if !none {
			var err error
			if val, err = convertParam(f.name, v, f.kind); err != nil {
				return err
			}
		}
		keys = append(keys, f.name)
		values = append(values, val)
		return nil
	})
	return keys, values, err
}

// goKind is the kind a Go value is sent as when no field states one (a []float64 untyped: the core chooses its kind by
// the parameter's stated type, B5).
func goKind(v any) (paramKind, bool) {
	switch v.(type) {
	case int, int64, int32:
		return paramInt, true
	case float64, float32:
		return paramFloat, true
	case bool:
		return paramBool, true
	case string:
		return paramStr, true
	case []float64:
		return paramNumbers, true
	case []string:
		return paramTexts, true
	case *Matrix[float64]:
		return paramMatrix, true
	case []ListItem:
		return paramEstimatorList, true
	case []int64:
		return paramTensors, true
	case [][]byte:
		return paramBytes, true
	case [][]string:
		return paramTupleTexts, true
	case [][]int64:
		return paramIntegerLists, true
	case Estimator:
		return paramEstimator, true
	}
	return 0, false
}

// valueOf is v, given by name for the parameter name (Set / Arg), as the core's value: a Value as it is, nil as
// None, else by the kind of the struct's field of that name (by v's Go type when the struct holds no such field). A
// Go value of another type is refused in words (a TypeError).
func (s *paramSet) valueOf(name string, v any) (Value, error) {
	switch x := v.(type) {
	case nil:
		return None(), nil
	case Value:
		return x, nil
	}
	k, ok := s.kindOf(name)
	if !ok || k == paramValue {
		if k, ok = goKind(v); !ok {
			return Value{}, newError("TypeError", fmt.Sprintf("mojolearn: %s: a Go %T is no parameter value", name, v))
		}
	}
	return convertParam(name, v, k)
}

// convertParam is v, a Go value of kind k's type (a field's or a value given by name), as the core's value; a Value
// as it is. Another Go type is refused in words (a TypeError).
func convertParam(name string, v any, k paramKind) (Value, error) {
	if x, ok := v.(Value); ok {
		return x, nil
	}
	switch k {
	case paramInt, paramTensor:
		switch x := v.(type) {
		case int:
			return Int(int64(x)), nil
		case int64:
			return Int(x), nil
		case int32:
			return Int(int64(x)), nil
		}
	case paramFloat:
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
	case paramBool:
		if x, ok := v.(bool); ok {
			return Bool(x), nil
		}
	case paramStr:
		if x, ok := v.(string); ok {
			return Str(x), nil
		}
	case paramDecimal:
		if x, ok := v.(string); ok {
			return Decimal(x), nil
		}
	case paramNumbers:
		if x, ok := v.([]float64); ok {
			return untypedNumbers(x), nil
		}
	case paramTexts:
		if x, ok := v.([]string); ok {
			return Texts(x...), nil
		}
	case paramMatrix:
		if x, ok := v.(*Matrix[float64]); ok {
			return MatrixValue(x), nil
		}
	case paramEstimator:
		if x, ok := v.(Estimator); ok {
			return Nested(x), nil
		}
		if v == nil {
			return None(), nil
		}
	case paramEstimatorList:
		if x, ok := v.([]ListItem); ok {
			return NestedList(x...), nil
		}
	case paramTensors:
		if x, ok := v.([]int64); ok {
			return TensorIDs(x...), nil
		}
	case paramBytes:
		if x, ok := v.([][]byte); ok {
			return ByteStrings(x...), nil
		}
	case paramTupleTexts:
		if x, ok := v.([][]string); ok {
			return TupleTexts(x...), nil
		}
	case paramIntegerLists:
		if x, ok := v.([][]int64); ok {
			return IntegerLists(x...), nil
		}
	}
	return Value{}, newError("TypeError", fmt.Sprintf("mojolearn: %s takes a Go %s, not a %T", name, k, v))
}

// paramOptions is THE ONE READER of the options given BY NAME to a construction or set_params: every Set value made
// the core's by the struct's field of that name (a []Grid one GridParam option per entry), every other option as it
// is, in the order given. A nil set makes each by its Go type.
func paramOptions(s *paramSet, given []Option) ([]Option, error) {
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
			if k, held := s.kindOf(o.key); !held || k == paramGridKind {
				for _, g := range grid { // small-loop(the grid's entries, as given)
					out = append(out, GridParam(o.key, g.Dict, g.Key, g.Candidates...))
				}
				continue
			}
		}
		v, err := s.valueOf(o.key, o.raw)
		if err != nil {
			return nil, err
		}
		out = append(out, With(o.key, v))
	}
	return out, nil
}

// givenOptions is a construction's parameters: the fields of p given (its struct, read by its packed form), then
// every option given by name (Set by p's fields, With and an alias as given), in that order. A generated New with an
// array block calls it once.
func givenOptions[S any](p S, more []Option) ([]Option, error) {
	s := paramsOf[S]()
	o, err := structOptions(s, reflect.ValueOf(p))
	if err != nil {
		return nil, err
	}
	m, err := paramOptions(s, more)
	if err != nil {
		return nil, err
	}
	if len(o) == 0 {
		return m, nil
	}
	return append(o, m...), nil
}

// ---- the generated estimator's shell (lane thin5-g1, D3; lane g1-size2: the mixins) ------------------------------
//
// Every generated estimator is `type <Name> struct { *Model; <its mixins> }` (runtime_mixins.go): the embedded *Model
// gives the members every model has (IdentityDigest, ToSavedState, SetParams by the class's struct, ...), cloner gives
// Clone, and one mixin per shared method or accessor gives it. The type's bind fills the struct from a model (each
// mixin's model and method data, one positional literal); its info variable carries its Python name, its parameter
// struct's packed form and wrapAs. The constructor, restore and loads are written ONCE here, generic over the type;
// each generated New / Restore / Load keeps its public name and is one call. (Deleted, lane g1-size2: wrapper, baseOf,
// setParamTable, and per estimator base, Clone and SetParams.)

// bound is a generated estimator type E: *E is an Estimator whose bind fills E from a model.
type bound[E any] interface {
	*E
	Estimator
	bind(m *Model)
}

// wrapped is m, made by a constructor, a restore, a load or a clone, as the generated type E of info (the model keeps
// info: its SetParams struct, its Clone's type), or the error.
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

// newFrom is a generated New<Name>: the options of `first` (its required arguments, in their order), then the fields
// of p given (its <Name>Params struct), then every option given by name (Set by p's fields; With and an alias as
// given), sent in ONE construction (newModel).
func newFrom[E any, S any, P bound[E]](info *estimatorInfo, first []Option, p S, more []Option) (*E, error) {
	o, err := givenOptions(p, more)
	if err != nil {
		return nil, err
	}
	if len(first) > 0 {
		o = append(append([]Option{}, first...), o...)
	}
	m, err := newModel(info.name, o)
	return wrapped[E, P](info, m, err)
}

// newPlain is a generated New<Name> of a class with no parameter struct (no parameter but its required arguments, or
// none): the options given (With; Set by their Go types), sent in ONE construction.
func newPlain[E any, P bound[E]](info *estimatorInfo, first, more []Option) (*E, error) {
	o, err := paramOptions(nil, more)
	if err != nil {
		return nil, err
	}
	if len(first) > 0 {
		o = append(append([]Option{}, first...), o...)
	}
	m, err := newModel(info.name, o)
	return wrapped[E, P](info, m, err)
}

// restoreAs is a generated Restore<Name>: the model made again from what ToSavedState kept (restoreModel).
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

// newOf, newPlainOf, restoreOf, loadOf and loadFileOf are a generated class's New<Name> (one without required
// arguments: of its <Name>Params struct, or of none), Restore<Name>, Load<Name> and Load<Name>File as ONE generic
// instantiation each (lane mrun-g1: one line apiece in the generated file, `var NewKMeans = newOf[KMeans,
// KMeansParams](kMeansInfo)`; the call form NewKMeans(KMeansParams{...})).
func newOf[E any, S any, P bound[E]](info *estimatorInfo) func(p S, more ...Option) (*E, error) {
	return func(p S, more ...Option) (*E, error) { return newFrom[E, S, P](info, nil, p, more) }
}

// newItemsOf is a generated New<Name>Of (lane w664, the manifest's class-level "varargs": NewSequentialOf(p, linear,
// relu, out), Python's Sequential(*layers)): the items as the ONE estimator-list value of the parameter `key` (the
// value the struct's field sends, NestedList of Item each: the same C call), before the struct's fields. No item:
// New<Name>'s call. The items given here and the struct's field set too are refused (one would be dropped). Paid
// once per construction; the items are declarations the core copies (they may be closed after it).
func newItemsOf[E any, S any, P bound[E]](info *estimatorInfo, key string) func(p S, items ...Estimator) (*E, error) {
	return func(p S, items ...Estimator) (*E, error) {
		if len(items) == 0 {
			return newFrom[E, S, P](info, nil, p, nil)
		}
		o, err := givenOptions(p, nil)
		if err != nil {
			return nil, err
		}
		for _, x := range o { // driver-loop: over the given parameters (once per construction)
			if x.key == key {
				// (lane w664a: the words every language's varargs form refuses it with)
				return nil, newError("TypeError", info.name+"() got "+key+" twice: as the arguments and by name; "+
					"give them once")
			}
		}
		list := make([]ListItem, len(items))
		for k, e := range items { // driver-loop: over the constructor's items (once per construction)
			list[k] = Item(e)
		}
		m, err := newModel(info.name, append([]Option{With(key, NestedList(list...))}, o...))
		return wrapped[E, P](info, m, err)
	}
}

func newPlainOf[E any, P bound[E]](info *estimatorInfo) func(more ...Option) (*E, error) {
	return func(more ...Option) (*E, error) { return newPlain[E, P](info, nil, more) }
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

// selfOr is a generated method that answers the estimator itself (Python's `return self`: Sequential.add, a block's
// to / load_state_dict): e after a call that succeeded, else the error (lane go-api: these were not offered).
func selfOr[E any](e *E, err error) (*E, error) {
	if err != nil {
		return nil, err
	}
	return e, nil
}

// scalarAs is a generated method's one number (a PREDICT of form scalar: a tree's get_depth, Cholesky's
// profile_jitter) as T: the RESULT's one field when the core kept one, else the call's number (callDynamic's answer;
// lane go-api: these were not offered, "the C call answers one for SCORE").
func scalarAs[T int64 | float64](out Outputs, value float64, err error) (T, error) {
	if err != nil {
		return 0, err
	}
	for _, o := range out { // small-loop(the call's one output and its warnings entry)
		if o.Warnings != nil || o.Absent {
			continue
		}
		if o.Array == nil {
			return T(o.Scalar), nil
		}
		if v := elementsOf[float64](o.Array); len(v) == 1 {
			return T(v[0]), nil
		}
		return 0, newError("TypeError", fmt.Sprintf("mojolearn: output %s holds no single number", o.Name))
	}
	return T(value), nil
}
