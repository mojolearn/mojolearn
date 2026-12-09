// SPDX-License-Identifier: Apache-2.0

// The Go runner of the cross-language identity cases (lane xlang-identity; contract:
// verification/records/cross_language_identity/README.md). Every case is made through the generated Go types
// (go/mojolearn/estimators_generated.go: NewRidge with options, Fit, Predict, Coef, ...); each output is the core's,
// written in the case's dtype, row-major, to <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the
// error's text.
//
//	xlang_go <cases_dir> <out_dir>
//
// The cases are cases_generated.go (tools/ops/gen_xlang_identity.py); the inputs' files and shapes are read from
// cases.json. Serial by nature: eight small fits sharing one library.
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"

	ml "mojolearn.org/go/mojolearn"
)

type xlCase struct {
	id  string
	run func(*inputs, string) error
}

type arraySpec struct {
	File    string `json:"file"`
	DType   string `json:"dtype"`
	Shape   []int  `json:"shape"`
	Classes int    `json:"classes"`
}

type inputs struct {
	specs map[string]arraySpec
	f32   map[string]*ml.Matrix[float32]
	i32   map[string][]int32
}

func loadInputs(dir string) (*inputs, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		return nil, err
	}
	var doc struct {
		Arrays map[string]arraySpec `json:"arrays"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	in := &inputs{specs: doc.Arrays, f32: map[string]*ml.Matrix[float32]{}, i32: map[string][]int32{}}
	for name, s := range doc.Arrays {
		data, err := os.ReadFile(filepath.Join(dir, s.File))
		if err != nil {
			return nil, err
		}
		n := 1
		for _, e := range s.Shape {
			n *= e
		}
		if len(data) != 4*n {
			return nil, fmt.Errorf("xlang_go: %s holds %d bytes, cases.json says %d elements", s.File, len(data), n)
		}
		switch s.DType {
		case "F32":
			v := make([]float32, n)
			for i := range v {
				v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
			}
			cols := 1
			if len(s.Shape) == 2 {
				cols = s.Shape[1]
			}
			in.f32[name] = &ml.Matrix[float32]{Rows: s.Shape[0], Cols: cols, Data: v}
		case "I32":
			v := make([]int32, n)
			for i := range v {
				v[i] = int32(binary.LittleEndian.Uint32(data[4*i:]))
			}
			in.i32[name] = v
		default:
			return nil, fmt.Errorf("xlang_go: input %s has dtype %s", name, s.DType)
		}
	}
	return in, nil
}

// x is a matrix input, row-major, viewed.
func (in *inputs) x(name string) ml.Array { return in.f32[name] }

// y is a regressor's float targets, or a classifier's integer labels (0 .. classes-1: the core encodes them).
func (in *inputs) y(name string) ml.Array {
	if in.specs[name].Classes > 0 {
		return ml.Vector(in.i32[name])
	}
	return ml.Vector(in.f32[name].Data)
}

// put writes an output (the form a generated method or accessor returns: a Matrix or a slice) as its own row-major
// little-endian bytes. The element type the accessor returns must BE the case's dtype: the words are written as they
// came from the core, never through another type (a float32 widened to float64 and narrowed back, or a float read as
// an integer, would hide what the core answered); a different element type is a failure of the case, in words.
func put(out, id, name string, v any, dtype string) error {
	var data any
	got := ""
	switch t := v.(type) {
	case *ml.Matrix[float32]:
		data, got = t.Data, "F32"
	case *ml.Matrix[float64]:
		data, got = t.Data, "F64"
	case *ml.Matrix[int32]:
		data, got = t.Data, "I32"
	case *ml.Matrix[int64]:
		data, got = t.Data, "I64"
	case []float32:
		data, got = t, "F32"
	case []float64:
		data, got = t, "F64"
	case []int32:
		data, got = t, "I32"
	case []int64:
		data, got = t, "I64"
	default:
		return fmt.Errorf("xlang_go: %s.%s: no writer for %T", id, name, v)
	}
	if got != dtype {
		return fmt.Errorf("xlang_go: %s.%s: the Go accessor returns %s, cases.json says %s", id, name, got, dtype)
	}
	var buf bytes.Buffer
	if err := binary.Write(&buf, binary.LittleEndian, data); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(out, id+"."+name+".bin"), buf.Bytes(), 0o644)
}

// digestCase is one case of cases.json "digests" (lane thin3-g1): its id and its value as the tagged literal
// ("digests_about": {"int": n}, {"float": x}, {"bool": b}, {"text": s}, {"none": null}, {"list": [...]},
// {"tuple": [...]}, {"dict": [[key, value], ...]}).
type digestCase struct {
	ID    string          `json:"id"`
	Value json.RawMessage `json:"value"`
}

func loadDigests(dir string) ([]digestCase, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		return nil, err
	}
	var doc struct {
		Digests []digestCase `json:"digests"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	return doc.Digests, nil
}

// valueOf is a tagged node as the Go adapter's value: a number read from its own JSON text (exact), a text with its
// NUL kept, the dict's keys in the given order (ValueDict), a tuple as ValueTuple. Layout only.
func valueOf(node json.RawMessage) (ml.Value, error) {
	var tagged map[string]json.RawMessage
	if err := json.Unmarshal(node, &tagged); err != nil || len(tagged) != 1 {
		return ml.Value{}, fmt.Errorf("xlang_go: a digest node is not one tagged value: %s", node)
	}
	for tag, x := range tagged {
		switch tag {
		case "int":
			n, err := strconv.ParseInt(string(bytes.TrimSpace(x)), 10, 64)
			return ml.Int(n), err
		case "float":
			f, err := strconv.ParseFloat(string(bytes.TrimSpace(x)), 64)
			return ml.Float(f), err
		case "bool":
			var b bool
			err := json.Unmarshal(x, &b)
			return ml.Bool(b), err
		case "text":
			var s string
			err := json.Unmarshal(x, &s)
			return ml.Str(s), err
		case "none":
			return ml.None(), nil
		case "list", "tuple":
			var items []json.RawMessage
			if err := json.Unmarshal(x, &items); err != nil {
				return ml.Value{}, err
			}
			values := make([]ml.Value, len(items))
			for i, it := range items {
				v, err := valueOf(it)
				if err != nil {
					return ml.Value{}, err
				}
				values[i] = v
			}
			if tag == "tuple" {
				return ml.ValueTuple(values...), nil
			}
			return ml.ValueList(values...), nil
		case "dict":
			var entries [][2]json.RawMessage
			if err := json.Unmarshal(x, &entries); err != nil {
				return ml.Value{}, err
			}
			keys := make([]string, len(entries))
			values := make([]ml.Value, len(entries))
			for i, e := range entries {
				if err := json.Unmarshal(e[0], &keys[i]); err != nil {
					return ml.Value{}, err
				}
				v, err := valueOf(e[1])
				if err != nil {
					return ml.Value{}, err
				}
				values[i] = v
			}
			return ml.ValueDict(keys, values), nil
		default:
			return ml.Value{}, fmt.Errorf("xlang_go: the unknown digest tag %q", tag)
		}
	}
	return ml.Value{}, nil
}

// runDigest is digest(value) through the generated Go adapter (ONE TREE sent; the core writes the structure text and
// hashes it); its 64 lower-case hex digits written as their ASCII bytes to <out>/<id>.digest.bin.
func runDigest(c digestCase, out string) error {
	v, err := valueOf(c.Value)
	if err != nil {
		return err
	}
	outs, err := ml.Digest(v)
	if err != nil {
		return err
	}
	o, ok := outs.Get("value")
	if !ok {
		return fmt.Errorf("xlang_go: %s: digest answered no value", c.ID)
	}
	// thin4-g1: the core answers the digest as ONE TEXT value (rank 0: TextValue); deleted: this runner's guesses of
	// the old forms (a Labels list, a U8 matrix with its NULs trimmed)
	a, _ := o.Array.(ml.TextValue)
	text := string(a)
	if len(text) != 64 {
		return fmt.Errorf("xlang_go: %s: digest answered %q, not 64 hex digits", c.ID, text)
	}
	return os.WriteFile(filepath.Join(out, c.ID+".digest.bin"), []byte(text), 0o644)
}

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: xlang_go <cases_dir> <out_dir>")
		os.Exit(2)
	}
	in, err := loadInputs(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	failures := 0
	for _, c := range cases {
		status, word := "ok", "ok"
		if err := c.run(in, os.Args[2]); err != nil {
			status, word = err.Error(), "FAILED"
			failures++
		}
		if err := os.WriteFile(filepath.Join(os.Args[2], c.id+".status"), []byte(status), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		fmt.Printf("xlang_go: %s %s\n", c.id, word)
	}
	// lane thin3-g1: the digest(value) cases (cases.json "digests")
	digests, err := loadDigests(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	for _, c := range digests {
		status, word := "ok", "ok"
		if err := runDigest(c, os.Args[2]); err != nil {
			status, word = err.Error(), "FAILED"
			failures++
		}
		if err := os.WriteFile(filepath.Join(os.Args[2], c.ID+".status"), []byte(status), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		fmt.Printf("xlang_go: %s %s\n", c.ID, word)
	}
	if failures > 0 {
		os.Exit(1)
	}
}
