// SPDX-License-Identifier: Apache-2.0

// THE ONE CASE FILE, read by the Go runner (adapters-dedup-PLAN.md Layer 3; lane thin-g1, 2026-12-09).
//
// src/capi/tests/conformance.cases (written by tools/ops/conformance_cases.py; $MOJOLEARN_CASES names another copy,
// the sabotage arm's) is read ONCE, by TestMain, into the data conformance_test.go replays: the fixtures (F), the
// member cases (E), the list-form cases (S) and the function cases (X), laid out exactly as go_template.py's deleted
// emitters laid them out in conformance_generated_test.go (conformance_go, case_left, fit_keywords_go, refusal_go,
// fixture_go, function_cases_go, case_value_go, case_array_go, inline_case_go, split_cases_go, go_value and
// plan.stated_value; recoverable at 0e27ff9815). Go replays no verify lane (V: the core verify replays them). A record
// this runner leaves out is counted with its reason (goSkipRules, each rule citing the template rule it came from);
// the count of every kind must equal the file header's, and the run prints "cases <kind> <n>" and "skipped <n>".
//
// The FORMAT (one record per line, TAB-separated tokens, the JSON value pre-order): n null, t / f, i<int>, d<float>
// ("nan", "inf", "-inf"), s<text>, a<n> (n values follow), o<n> (n entries, each k<key> then its value); texts escape
// \\ \t \n \r \xNN. Lines starting '#' are the header (schema_hash, "count <kind> <n>").

package mojolearn

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
)

// THE ONE COMPARABLE UNIT (wave50-cross.md T1 / C2; lane w51-adapters): "CONFORMANCE replayed R failed F", printed once
// by TestMain for this test binary. R = the shared cases it replayed (an E record by its estimator, an F record by its
// function, an S record, an M case), each counted once however many tests replay it; F = those whose subtest failed.
// conformanceCase registers the case on its subtest: at the subtest's end (its parallel children included) a skipped
// one is not counted. `go test ./...` shows no output of a passing package, so the line is also written to the file
// $MOJOLEARN_CONFORMANCE_LINE names (tools/ops/adapter_tests_job.sh prints it after the run).
var conformanceTally = struct {
	sync.Mutex
	replayed, failed map[string]bool
}{replayed: map[string]bool{}, failed: map[string]bool{}}

func conformanceSeen(t *testing.T, id string) {
	t.Cleanup(func() {
		if t.Skipped() {
			return
		}
		conformanceTally.Lock()
		defer conformanceTally.Unlock()
		conformanceTally.replayed[id] = true
		if t.Failed() {
			conformanceTally.failed[id] = true
		}
	})
}

func conformanceLine() string {
	conformanceTally.Lock()
	defer conformanceTally.Unlock()
	return fmt.Sprintf("CONFORMANCE replayed %d failed %d\n", len(conformanceTally.replayed), len(conformanceTally.failed))
}

// caseNode is one JSON value of a record.
type caseNode struct {
	kind byte // 'n' 't' 'f' 'i' 'd' 's' 'a' 'o'
	i    int64
	// wide: an int beyond int64 (the format's ints have any size: Python's int, tools/ops/conformance_cases.py
	// read_cases), held whole as its decimal digits; d then holds its nearest float64 (Python's float(int)), which is
	// what number() and every float comparison read. i is 0 for a wide int; no int64 reader takes it as an int64.
	wide  string
	d     float64
	s     string
	keys  []string   // an object's keys, in the file's order
	items []caseNode // an array's items, an object's values
}

// field is an object's entry by key, or null (Python's dict.get).
func (n caseNode) field(key string) caseNode {
	if n.kind == 'o' {
		for k, name := range n.keys { // small-loop(one object's few keys)
			if name == key {
				return n.items[k]
			}
		}
	}
	return caseNode{kind: 'n'}
}

// has: the object holds key (a JSON null included).
func (n caseNode) has(key string) bool {
	for _, name := range n.keys {
		if name == key {
			return true
		}
	}
	return false
}

func (n caseNode) null() bool { return n.kind == 'n' }

// text is a string's text, "" for any other value.
func (n caseNode) text() string {
	if n.kind == 's' {
		return n.s
	}
	return ""
}

// number is a number's value (an int's too; true 1; the words "inf", "+inf", "-inf", "nan" as text too), 0 otherwise.
// (lane go-mixins: an array element written as the text "inf" read 0: linprog's bounds (1, inf), the None side of a
// pair, reached the core as (1.0, 0.0), "invalid bounds"; the C runner reads the words.)
func (n caseNode) number() float64 {
	switch n.kind {
	case 'i':
		if n.wide != "" {
			return n.d
		}
		return float64(n.i)
	case 'd':
		return n.d
	case 't':
		return 1
	case 's':
		// strconv.ParseFloat reads "inf", "+Inf", "-inf", "NaN" in any case; any other text stays 0 here
		if f, err := strconv.ParseFloat(strings.TrimSpace(n.s), 64); err == nil && (math.IsInf(f, 0) || math.IsNaN(f)) {
			return f
		}
	}
	return 0
}

// isNumber: an int, a float, or a number written as the text inf / -inf / nan (what number reads as one)
func (n caseNode) isNumber() bool {
	if n.kind == 'i' || n.kind == 'd' {
		return true
	}
	if n.kind != 's' {
		return false
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(n.s), 64)
	return err == nil && (math.IsInf(f, 0) || math.IsNaN(f))
}

// truthy is Python's truth of the value (e.get(key) in an `if`).
func (n caseNode) truthy() bool {
	switch n.kind {
	case 't':
		return true
	case 'i':
		return n.i != 0 || n.wide != ""
	case 'd':
		return n.d != 0
	case 's':
		return n.s != ""
	case 'a', 'o':
		return len(n.items) > 0
	}
	return false
}

// String is the value as Python's repr writes it, near enough for a reason text.
func (n caseNode) String() string {
	switch n.kind {
	case 'n':
		return "None"
	case 't':
		return "True"
	case 'f':
		return "False"
	case 'i':
		if n.wide != "" {
			return n.wide
		}
		return strconv.FormatInt(n.i, 10)
	case 'd':
		return strconv.FormatFloat(n.d, 'g', -1, 64)
	case 's':
		return strconv.Quote(n.s)
	case 'a':
		parts := make([]string, len(n.items))
		for k, x := range n.items {
			parts[k] = x.String()
		}
		return "[" + strings.Join(parts, ", ") + "]"
	}
	parts := make([]string, len(n.items))
	for k, x := range n.items {
		parts[k] = strconv.Quote(n.keys[k]) + ": " + x.String()
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// floatsOfNode is an array's numbers as float64 (nil for null).
func floatsOfNode(n caseNode) []float64 {
	if n.kind != 'a' {
		return nil
	}
	out := make([]float64, len(n.items))
	for k, x := range n.items {
		out[k] = x.number()
	}
	return out
}

// wideIntRefusal is the panic value of a reader that needs an int64 and meets an int beyond it (caseNode.wide): the
// value has no exact int64 form, so the reader refuses it in words, never a clamped or rounded count, id or index.
// runMemberCase turns it into its case's failure.
type wideIntRefusal struct{ digits string }

func (w wideIntRefusal) Error() string {
	return "the stated integer " + w.digits + " is beyond int64; this reader has no exact int64 form of it"
}

// exactInt is an 'i' node's int64, refusing (wideIntRefusal) an int beyond int64.
func (n caseNode) exactInt() int64 {
	if n.wide != "" {
		panic(wideIntRefusal{n.wide})
	}
	return n.i
}

// intsOfNode is an array's numbers as int (an int beyond int64 is refused, wideIntRefusal).
func intsOfNode(n caseNode) []int {
	out := make([]int, len(n.items))
	for k, x := range n.items {
		if x.kind == 'i' {
			out[k] = int(x.exactInt())
		} else {
			out[k] = int(x.number())
		}
	}
	return out
}

func unescapeCaseText(s string) string {
	if strings.IndexByte(s, '\\') < 0 {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c != '\\' || i+1 >= len(s) {
			b.WriteByte(c)
			continue
		}
		i++
		switch s[i] {
		case 't':
			b.WriteByte('\t')
		case 'n':
			b.WriteByte('\n')
		case 'r':
			b.WriteByte('\r')
		case 'x':
			if i+3 <= len(s) {
				if v, err := strconv.ParseUint(s[i+1:i+3], 16, 8); err == nil {
					b.WriteByte(byte(v))
					i += 2
					continue
				}
			}
			b.WriteByte('x')
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

// parseCaseNode reads one value's tokens from toks[*at:].
func parseCaseNode(toks []string, at *int) (caseNode, error) {
	if *at >= len(toks) {
		return caseNode{}, fmt.Errorf("the record ends inside a value")
	}
	tok := toks[*at]
	*at++
	if tok == "" {
		return caseNode{}, fmt.Errorf("an empty token")
	}
	switch tok[0] {
	case 'n', 't', 'f':
		return caseNode{kind: tok[0]}, nil
	case 'i':
		v, err := strconv.ParseInt(tok[1:], 10, 64)
		if ne, ok := err.(*strconv.NumError); ok && ne.Err == strconv.ErrRange {
			// an int beyond int64 (e.g. a scale of 2^121): held whole, never clamped or refused (field wide)
			d, ferr := strconv.ParseFloat(tok[1:], 64)
			if ferr != nil && !math.IsInf(d, 0) {
				return caseNode{}, fmt.Errorf("an int token %q: %v", tok, ferr)
			}
			return caseNode{kind: 'i', wide: tok[1:], d: d}, nil
		}
		return caseNode{kind: 'i', i: v}, err
	case 'd':
		switch tok[1:] {
		case "nan":
			return caseNode{kind: 'd', d: math.NaN()}, nil
		case "inf":
			return caseNode{kind: 'd', d: math.Inf(1)}, nil
		case "-inf":
			return caseNode{kind: 'd', d: math.Inf(-1)}, nil
		}
		v, err := strconv.ParseFloat(tok[1:], 64)
		return caseNode{kind: 'd', d: v}, err
	case 's':
		return caseNode{kind: 's', s: unescapeCaseText(tok[1:])}, nil
	case 'a', 'o':
		count, err := strconv.Atoi(tok[1:])
		if err != nil || count < 0 {
			return caseNode{}, fmt.Errorf("a count token %q", tok)
		}
		// (thin4-g1 audit: the capacity bounded by the tokens left, so a malformed count never asks for more memory
		// than the line holds; a short record fails below at "ends inside a value")
		room := count
		if left := len(toks) - *at; room > left {
			room = left
		}
		n := caseNode{kind: tok[0], items: make([]caseNode, 0, room)}
		for k := 0; k < count; k++ { // small-loop(one container's items)
			if tok[0] == 'o' {
				if *at >= len(toks) || toks[*at] == "" || toks[*at][0] != 'k' {
					return caseNode{}, fmt.Errorf("an object entry without its k<key> token")
				}
				n.keys = append(n.keys, unescapeCaseText(toks[*at][1:]))
				*at++
			}
			item, err := parseCaseNode(toks, at)
			if err != nil {
				return caseNode{}, err
			}
			n.items = append(n.items, item)
		}
		return n, nil
	}
	return caseNode{}, fmt.Errorf("a token %q of no kind", tok)
}

// ---- the runner's data (conformance_test.go replays it) ------------------------------------------------------------

var (
	conformanceSchemaHash int64
	conformanceFixtures   []conformanceFixture
	conformanceSkipped    []conformanceSkip
	conformanceCases      []conformanceCase
	functionCases         []functionCase
	// splitCases: the S records (the list form of a method), replayed by TestSplitOutputs
	splitCases []caseNode
	// caseFixtureKeys: each fixture's keys (goSkipRules' "fixture keys" rule)
	caseFixtureKeys = map[string][]string{}
)

// goSkipRules: the rules by which the Go runner leaves a record out, each the template rule it came from
// (go_template.py at 0e27ff9815).
var (
	// WHOLE_SKIPS: the skip kinds of capi/tests/conformance.cases with no case (lanes E1a / W1C-GEN)
	goWholeSkips = map[string]bool{"c_pending": true, "unrouted": true, "spec": true, "nested": true, "own_smoke": true}
	// SKIP_NUMBERS: a skip kind given as its conformance.h number (W2: nested 5, own_smoke 6)
	goSkipNumbers = map[int64]string{5: "nested", 6: "own_smoke"}
	// FIT_FORMS / GO_FIT_FORMS: the fit forms conformance_test.go's caseXY replays (an int form mapped); another is LEFT
	goFitForms         = map[int64]string{0: "xy", 1: "y_only", 2: "label_counts", 3: "y_column", 4: "y_pairs"}
	goReplayedFitForms = map[string]bool{"xy": true, "y_only": true, "label_counts": true, "y_column": true,
		"y_pairs": true}
	// FIXTURE_KEYS: the fixture keys conformanceFixture holds ("classes" is the C runner's); a fixture with others is LEFT
	goFixtureKeys = map[string]bool{"rows": true, "cols": true, "x": true, "y": true, "y_codes": true, "classes": true}
	// GO_DTYPES: the case dtypes Go has a DType for (an expectation of another dtype is LEFT)
	goCaseDTypes = map[string]DType{"F32": Float32, "F64": Float64, "I32": Int32, "I64": Int64, "U8": Uint8,
		"U32": Uint32, "I8": Int8, "C64": Complex64, "C128": Complex128, "BF16": BF16, "F16": F16}
)

// TestMain reads the case file once, before every test of the package (a missing or malformed file fails the run).
func TestMain(m *testing.M) {
	if err := loadConformanceCases(); err != nil {
		fmt.Fprintf(os.Stderr, "conformance cases: %v\n", err)
		os.Exit(1)
	}
	code := m.Run()
	line := conformanceLine()
	fmt.Print(line)
	if p := os.Getenv("MOJOLEARN_CONFORMANCE_LINE"); p != "" {
		if f, err := os.OpenFile(p, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
			_, _ = f.WriteString(line)
			_ = f.Close()
		}
	}
	os.Exit(code)
}

// caseFilePath is $MOJOLEARN_CASES, else src/capi/tests/conformance.cases of the repository holding this package.
func caseFilePath() (string, error) {
	if p := os.Getenv("MOJOLEARN_CASES"); p != "" {
		return p, nil
	}
	here, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for root := here; ; root = filepath.Dir(root) {
		p := filepath.Join(root, "src", "capi", "tests", "conformance.cases")
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
		if filepath.Dir(root) == root {
			return "", fmt.Errorf("no src/capi/tests/conformance.cases at or above %s", here)
		}
	}
}

func loadConformanceCases() error {
	path, err := caseFilePath()
	if err != nil {
		return err
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	header := map[byte]int{}
	records := map[byte][]caseNode{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<30)
	line := 0
	for sc.Scan() {
		line++
		text := sc.Text()
		if text == "" {
			continue
		}
		if text[0] == '#' {
			words := strings.Fields(text[1:])
			if len(words) == 3 && words[0] == "count" && len(words[1]) == 1 {
				n, err := strconv.Atoi(words[2])
				if err != nil {
					return fmt.Errorf("%s:%d: a count line %q", path, line, text)
				}
				header[words[1][0]] = n
			}
			if len(words) >= 2 && words[0] == "schema_hash" {
				if conformanceSchemaHash, err = strconv.ParseInt(words[1], 10, 64); err != nil {
					return fmt.Errorf("%s:%d: a schema_hash line %q", path, line, text)
				}
			}
			continue
		}
		toks := strings.Split(text, "\t")
		// (thin4-g1 audit: a record of a kind outside the file's six is a malformed file, never kept unread; lane
		// mrun-g1: M, the member cases, replayed by member_cases_test.go)
		if len(toks[0]) != 1 || !strings.Contains("FESVXM", toks[0]) {
			return fmt.Errorf("%s:%d: a record of kind %q", path, line, toks[0])
		}
		at := 1
		v, err := parseCaseNode(toks, &at)
		if err != nil {
			return fmt.Errorf("%s:%d: %v", path, line, err)
		}
		if at != len(toks) {
			return fmt.Errorf("%s:%d: %d tokens after the value", path, line, len(toks)-at)
		}
		records[toks[0][0]] = append(records[toks[0][0]], v)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	for _, kind := range []byte("FESVXM") {
		if len(records[kind]) != header[kind] {
			return fmt.Errorf("%s: %d %c records, the header counts %d", path, len(records[kind]), kind, header[kind])
		}
	}
	if len(records['F']) != 1 {
		return fmt.Errorf("%s: %d fixture records, want 1", path, len(records['F']))
	}
	loadFixtures(records['F'][0])
	loadMemberCases(records['E'])
	loadFunctionCases(records['X'])
	splitCases = records['S']
	memberCaseRecords = records['M']
	skipped := len(conformanceSkipped) + len(records['V'])
	for _, fc := range functionCases {
		if fc.skip != "" {
			skipped++
		}
	}
	fmt.Printf("cases F %d\ncases E %d\ncases S %d\ncases V 0\ncases X %d\ncases M %d\nskipped %d (V %d: the core "+
		"verify replays them)\n", len(conformanceFixtures), len(conformanceCases), len(splitCases),
		len(functionCases)-countSkippedFunctions(), len(memberCaseRecords), skipped, len(records['V']))
	return nil
}

func countSkippedFunctions() int {
	n := 0
	for _, fc := range functionCases {
		if fc.skip != "" {
			n++
		}
	}
	return n
}

// loadFixtures: the F record's fixtures, in the file's order (fixture_go).
func loadFixtures(f caseNode) {
	for k, name := range f.keys {
		fx := f.items[k]
		conformanceFixtures = append(conformanceFixtures, conformanceFixture{
			name: name, rows: int(fx.field("rows").number()), cols: int(fx.field("cols").number()),
			x: floatsOfNode(fx.field("x")), y: floatsOfNode(fx.field("y")), yCodes: int32sOfNode(fx.field("y_codes")),
		})
		caseFixtureKeys[name] = fx.keys
	}
}

func int32sOfNode(n caseNode) []int32 {
	if n.kind != 'a' {
		return nil
	}
	out := make([]int32, len(n.items))
	for k, x := range n.items {
		out[k] = int32(x.number())
	}
	return out
}

func infoNamed(name string) *estimatorInfo {
	for _, e := range estimatorInfos {
		if e.name == name {
			return e
		}
	}
	return nil
}

// fitFormName is a case's fit form by name (fit_form_name: an int form mapped, "xy" when none).
func fitFormName(e caseNode) string {
	form := e.field("fit_form")
	switch {
	case !form.truthy():
		return "xy"
	case form.kind == 'i':
		if name, ok := goFitForms[form.i]; ok && form.wide == "" {
			return name
		}
		return form.String() // (an int beyond int64: its digits, never "0")
	}
	return form.text()
}

// fitKeywordsOf: the case's conformance_fit keywords as call options (fit_keywords_go).
func fitKeywordsOf(e caseNode) ([]CallOption, error) {
	var out []CallOption
	for _, k := range e.field("fit_keywords").items {
		v, err := caseValue(k.field("kind").text(), k.field("value"), int(k.field("cols").number()))
		if err != nil {
			return nil, err
		}
		out = append(out, Keyword(k.field("param").text(), v))
	}
	return out, nil
}

// caseLeft: why the runner cannot replay member case e as it is, or "" (case_left).
func caseLeft(e caseNode, info *estimatorInfo) string {
	if form := fitFormName(e); !goReplayedFitForms[form] {
		return "fit_form " + form + ": conformance_test.go caseXY has no Go replay of it"
	}
	if _, err := fitKeywordsOf(e); err != nil {
		return "a fit keyword Go cannot pass: " + err.Error()
	}
	fixture := "shared"
	if e.has("fixture") {
		fixture = e.field("fixture").text()
	}
	keys, ok := caseFixtureKeys[fixture]
	if !ok {
		return "fixture " + fixture + " is not in conformance.cases"
	}
	var extra []string
	for _, k := range keys {
		if !goFixtureKeys[k] {
			extra = append(extra, k)
		}
	}
	if len(extra) > 0 {
		return "fixture " + fixture + " holds " + strings.Join(extra, ", ") + ", which conformanceFixture has no field for"
	}
	if info != nil && info.fit != nil && info.fit.noX && !info.fit.takesY {
		return "an X-less, y-less fit: conformance_test.go passes X on every fit"
	}
	return ""
}

// refusalOf: the stated refusal, or nil when there is none or Go cannot pass its value as its kind (refusal_go).
func refusalOf(r caseNode) (*conformanceRefusal, error) {
	if r.null() {
		return nil, nil
	}
	v, err := caseValue(r.field("kind").text(), r.field("value"), int(r.field("cols").number()))
	if err != nil {
		return nil, fmt.Errorf("its stated refusal: %v", err)
	}
	return &conformanceRefusal{param: r.field("param").text(), value: v, stage: r.field("stage").text(),
		text: r.field("text").text()}, nil
}

// loadMemberCases: the E records as conformance_go laid them out: each skipped with its reason or a case.
func loadMemberCases(es []caseNode) {
	for _, e := range es {
		name := e.field("name").text()
		info := infoNamed(name)
		skip := e.field("skip")
		skipWord := skip.text()
		if skip.kind == 'i' {
			if w, ok := goSkipNumbers[skip.i]; ok && skip.wide == "" {
				skipWord = w
			} else {
				skipWord = skip.String() // (an int beyond int64: its digits, never "0")
			}
		}
		left := func(why string) { conformanceSkipped = append(conformanceSkipped, conformanceSkip{name, why}) }
		switch {
		case goWholeSkips[skipWord]:
			left(skipWord)
			continue
		case info == nil:
			// (go_offered: no Go type, or its LEFT line in estimators_generated.go)
			left("not offered in Go (estimators_generated.go lists why)")
			continue
		case info.fit == nil:
			// (construct_input: its constructor takes the data and fits; or no Go fit form)
			left("LEFT: its fit is not offered in Go (a constructor that fits, or estimators_generated.go lists why)")
			continue
		case skip.truthy():
			left("LEFT: skip " + skipWord)
			continue
		}
		if why := caseLeft(e, info); why != "" {
			left("LEFT: " + why)
			continue
		}
		var construct []Option
		bad := ""
		for _, c := range e.field("construct").items {
			v, err := caseValue(c.field("kind").text(), c.field("value"), int(c.field("cols").number()))
			if err != nil {
				bad = err.Error()
				break
			}
			construct = append(construct, With(c.field("param").text(), v))
		}
		if bad != "" {
			left("LEFT: a construct value Go cannot pass: " + bad)
			continue
		}
		refusal, err := refusalOf(e.field("refusal"))
		if err != nil {
			fmt.Printf("LEFT: %s: %v\n", name, err) // (the case replays without its refusal)
		}
		fitKeywords, _ := fitKeywordsOf(e)
		c := conformanceCase{estimator: name, fixture: "shared", construct: construct, refusal: refusal,
			unknownKeyword: e.field("unknown_keyword").text(), labels: e.field("labels").truthy(),
			targets: int(e.field("targets").number()), digest: e.field("digest").truthy(), fitForm: fitFormName(e),
			gpuOnly: e.field("gpu_only").truthy(), fitKeywords: fitKeywords}
		if e.field("before_fit").truthy() {
			// lane last-g1 (core11: the entry names the stage): called by its name, as the C++ and Rust runners do
			c.beforeFit = e.field("before_fit_method").text()
			if c.beforeFit == "" {
				left("LEFT: its before_fit names no method (the case file predates before_fit_method)")
				continue
			}
		}
		if e.has("fixture") {
			c.fixture = e.field("fixture").text()
		}
		if dev := e.field("device"); dev.truthy() {
			c.device = &conformanceDevice{param: dev.field("param").text(), stage: dev.field("stage").text(),
				onCPU: dev.field("on_cpu").field("text").text(), onGPU: dev.field("on_gpu").field("text").text(),
				cpuServed: dev.field("on_cpu").field("served").truthy(),
				gpuServed: dev.field("on_gpu").field("served").truthy()}
		}
		if md := e.field("mode"); md.truthy() {
			c.mode = &conformanceMode{param: md.field("param").text(), stage: md.field("stage").text(),
				onFast: md.field("on_fast").field("text").text()}
		}
		conformanceCases = append(conformanceCases, c)
	}
}

// ---- values (go_value, plan.stated_value: a value read AS ITS KIND first) ------------------------------------------

func statedInt(v caseNode) (int64, error) {
	switch v.kind {
	case 'i':
		if v.wide != "" {
			return 0, fmt.Errorf("the stated value %s is beyond int64", v)
		}
		return v.i, nil
	case 'd':
		if !math.IsNaN(v.d) && !math.IsInf(v.d, 0) && v.d == math.Trunc(v.d) {
			return int64(v.d), nil
		}
	case 's':
		if n, err := strconv.ParseInt(strings.TrimSpace(v.s), 10, 64); err == nil {
			return n, nil
		}
	}
	return 0, fmt.Errorf("the stated value %s is no int", v)
}

func statedFloat(v caseNode) (float64, error) {
	switch v.kind {
	case 'i', 'd':
		return v.number(), nil
	case 's':
		// (strconv.ParseFloat reads "inf", "+inf", "-inf" and "nan" in any case: the words' own switch folded)
		if f, err := strconv.ParseFloat(strings.TrimSpace(v.s), 64); err == nil {
			return f, nil
		}
	}
	return 0, fmt.Errorf("the stated value %s is no float", v)
}

func statedBool(v caseNode) (bool, error) {
	switch v.kind {
	case 't', 'f':
		return v.kind == 't', nil
	case 'i', 'd':
		if x := v.number(); x == 0 || x == 1 {
			return x == 1, nil
		}
	case 's':
		switch strings.ToLower(strings.TrimSpace(v.s)) {
		case "true", "1", "yes":
			return true, nil
		case "false", "0", "no":
			return false, nil
		}
	}
	return false, fmt.Errorf("the stated value %s is no bool", v)
}

// caseValue is a conformance value (kind, value, cols) as the Value the runner passes (go_value); a value of no Go
// form is an error, which the caller makes a LEFT reason.
func caseValue(kind string, v caseNode, cols int) (Value, error) {
	switch kind {
	case "None":
		return None(), nil
	case "int":
		n, err := statedInt(v)
		return Int(n), err
	case "float":
		f, err := statedFloat(v)
		return Float(f), err
	case "bool":
		b, err := statedBool(v)
		return Bool(b), err
	case "str":
		if v.kind != 's' {
			return Value{}, fmt.Errorf("the stated value %s of kind str is no text", v)
		}
		return Str(v.s), nil
	case "numbers":
		if v.kind != 'a' {
			return Value{}, fmt.Errorf("the stated value %s is no tuple of numbers", v)
		}
		for _, x := range v.items {
			if x.kind != 'i' && x.kind != 'd' {
				return Value{}, fmt.Errorf("the stated value %s is no tuple of numbers", v)
			}
		}
		return Numbers(floatsOfNode(v)...), nil
	case "texts":
		if v.kind != 'a' {
			return Value{}, fmt.Errorf("the stated value %s is no list of texts", v)
		}
		out := make([]string, len(v.items))
		for k, x := range v.items {
			if x.kind != 's' {
				return Value{}, fmt.Errorf("the stated value %s is no list of texts", v)
			}
			out[k] = x.s
		}
		return Texts(out...), nil
	case "integers":
		if v.kind != 'a' {
			return Value{}, fmt.Errorf("the stated value %s is no list of integers", v)
		}
		out := make([]int64, len(v.items))
		for k, x := range v.items {
			if x.kind != 'i' || x.wide != "" {
				return Value{}, fmt.Errorf("the stated value %s is no list of int64 integers", v)
			}
			out[k] = x.i
		}
		return Integers(out...), nil
	case "array":
		if v.kind != 'a' {
			return Value{}, fmt.Errorf("the stated value %s is no array", v)
		}
		nested := len(v.items) > 0
		for _, row := range v.items {
			nested = nested && row.kind == 'a'
		}
		if nested {
			width := len(v.items[0].items)
			var flat []float64
			for _, row := range v.items {
				if len(row.items) != width {
					return Value{}, fmt.Errorf("an array value that is no matrix of numbers (rank above 2, ragged rows)")
				}
				for _, x := range row.items {
					if !x.isNumber() {
						return Value{}, fmt.Errorf("an array value that is no matrix of numbers (rank above 2, " +
							"ragged rows)")
					}
					flat = append(flat, x.number())
				}
			}
			if cols == 0 {
				cols = width
			}
			return MatrixValue(&Matrix[float64]{Rows: len(v.items), Cols: cols, Data: flat}), nil
		}
		if cols != 0 {
			// a flat value with its columns stated (SVGP's inducing_points [] with cols 3: a 0 x 3 matrix, as the C
			// runner's case_construct reads rows = count / cols)
			if len(v.items)%cols != 0 {
				return Value{}, fmt.Errorf("a flat array value of %d elements with %d columns stated", len(v.items), cols)
			}
			return MatrixValue(&Matrix[float64]{Rows: len(v.items) / cols, Cols: cols, Data: floatsOfNode(v)}), nil
		}
		return VectorValue(floatsOfNode(v)), nil
	}
	return Value{}, fmt.Errorf("a value of kind %q, which this adapter's case form does not have", kind)
}

// ---- the function cases (function_cases_go, case_value_go, case_array_go, inline_case_go) ------------------------

// caseFunctionValue: a case's named value {key, kind, integer | number | text | tuple | texts | integers}.
func caseFunctionValue(v caseNode) (Value, error) {
	kind := v.field("kind").text()
	switch kind {
	case "numbers":
		return Numbers(floatsOfNode(v.field("tuple"))...), nil
	case "texts", "integers":
		return caseValue(kind, v.field(kind), 0)
	}
	if kind == "float" && v.field("number").kind == 's' {
		f, err := statedFloat(v.field("number"))
		return Float(f), err
	}
	field := map[string]string{"int": "integer", "float": "number", "bool": "integer", "str": "text"}[kind]
	raw := caseNode{kind: 'n'}
	if field != "" {
		raw = v.field(field)
	}
	if raw.null() && (kind == "int" || kind == "bool") {
		raw = caseNode{kind: 'i'}
		if v.has("number") {
			raw = v.field("number")
		}
	}
	if raw.null() && kind == "float" {
		raw = caseNode{kind: 'd'}
	}
	if raw.null() && kind == "str" {
		raw = caseNode{kind: 's'}
	}
	if kind != "int" && kind != "float" && kind != "bool" && kind != "str" && kind != "None" {
		return Value{}, fmt.Errorf("a case value of kind %q has no Go form", kind)
	}
	return caseValue(kind, raw, 0)
}

// caseElems is an array's elements as T. An int beyond int64 is its nearest float64 for a float T (Python's float(int));
// for an integer T it has no exact form and is refused (wideIntRefusal), never T of a rounded or clamped float.
func caseElems[T float32 | float64 | int32 | int64 | uint8 | uint32 | int8](data caseNode) []T {
	var zero T
	// a float T keeps a half, an integer T truncates it to 0 (a variable: a constant 0.5 does not convert to every T)
	half := 0.5
	floatT := T(half) != zero
	out := make([]T, len(data.items))
	for k, x := range data.items {
		switch {
		case x.kind == 'i' && x.wide == "":
			out[k] = T(x.i)
		case x.kind == 'i' && !floatT:
			panic(wideIntRefusal{x.wide})
		default:
			out[k] = T(x.number())
		}
	}
	return out
}

func complexParts(data caseNode) ([]float64, error) {
	parts := floatsOfNode(data)
	if len(parts)%2 != 0 {
		return nil, fmt.Errorf("a complex case array of %d parts", len(parts))
	}
	for _, p := range parts {
		if math.IsNaN(p) || math.IsInf(p, 0) {
			return nil, fmt.Errorf("a complex case element that is not finite")
		}
	}
	return parts, nil
}

// shapedCaseArray: a vector of rank 1, a rows x cols matrix of rank 2, a Tensor above rank 2, rank 0 a one-element
// vector (case_array_go).
func shapedCaseArray[T Number](key string, d []T, a caseNode) fnArray {
	shape := a.field("shape")
	if shape.kind == 'a' && len(shape.items) > 2 {
		return fnArray{name: key, array: &Tensor[T]{Extents: intsOfNode(shape), Data: d}, rank: len(shape.items)}
	}
	if shape.kind == 'a' && len(shape.items) == 0 {
		return fnArray{name: key, array: Vector(d), rank: 0}
	}
	cols := int(a.field("cols").number())
	if cols == 0 || (shape.kind == 'a' && len(shape.items) == 1) {
		return fnArray{name: key, array: Vector(d), rank: 1}
	}
	return fnArray{name: key, array: &Matrix[T]{Rows: int(a.field("rows").number()), Cols: cols, Data: d}, rank: 2}
}

// f16Bits: the IEEE binary16 bits of v, rounded to nearest even from the float64 itself (no float32 step, so no double
// rounding); inf / nan / overflow and subnormals as IEEE says. Test data only: the package never converts.
func f16Bits(v float64) uint16 {
	b := math.Float64bits(v)
	sign := uint16((b >> 48) & 0x8000)
	exp := int((b >> 52) & 0x7ff)
	man := b & 0x000fffffffffffff
	if exp == 0x7ff {
		if man != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	e := exp - 1023 + 15
	if e >= 0x1f {
		return sign | 0x7c00
	}
	round := func(m uint64, shift uint) uint16 {
		q := m >> shift
		rem := m & ((uint64(1) << shift) - 1)
		half := uint64(1) << (shift - 1)
		if rem > half || (rem == half && q&1 == 1) {
			q++
		}
		return uint16(q)
	}
	if e <= 0 {
		if e < -10 {
			return sign
		}
		// a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal)
		return sign | round(man|(uint64(1)<<52), uint(43-e))
	}
	// a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf)
	return sign | round((uint64(e)<<52)|man, 42)
}

func caseFunctionArray(a caseNode) (fnArray, error) {
	key := a.field("key").text()
	data := a.field("data")
	switch dtype := a.field("dtype").text(); dtype {
	case "TEXT", "text":
		labels := make(Labels, len(data.items))
		for k, x := range data.items {
			labels[k] = x.text()
		}
		return fnArray{name: key, array: labels, rank: 1}, nil
	case "F32":
		return shapedCaseArray(key, caseElems[float32](data), a), nil
	case "F64":
		return shapedCaseArray(key, caseElems[float64](data), a), nil
	case "I32":
		return shapedCaseArray(key, caseElems[int32](data), a), nil
	case "I64":
		return shapedCaseArray(key, caseElems[int64](data), a), nil
	case "U8":
		return shapedCaseArray(key, caseElems[uint8](data), a), nil
	case "U32":
		return shapedCaseArray(key, caseElems[uint32](data), a), nil
	case "I8":
		return shapedCaseArray(key, caseElems[int8](data), a), nil
	case "DATETIME_NS":
		// lane arrow-y: int64 nanoseconds since the epoch as Go's datetime column (Times, MOJOLEARN_DTYPE_DATETIME_NS,
		// 8 bytes each); Times holds one column
		cols := int(a.field("cols").number())
		if cols > 1 {
			return fnArray{}, fmt.Errorf("a DATETIME_NS case array of %d columns has no Go form (Times is one column)",
				cols)
		}
		rank := 1
		if cols == 1 {
			rank = 2
		}
		return fnArray{name: key, array: &Times{ns: caseElems[int64](data)}, rank: rank}, nil
	case "BF16":
		// (W2: a BF16 case element is given as its raw 16 bits)
		bits := make([]BFloat16, len(data.items))
		for k, x := range data.items {
			bits[k] = BFloat16(int64(x.number()))
		}
		return shapedCaseArray(key, bits, a), nil
	case "F16":
		// lane w10-glcm: a F16 case array is given as its values (widen_f16's verify-lane case); encoded once to the IEEE
		// half bits Go's Float16 carries
		halves := make([]Float16, len(data.items))
		for k, x := range data.items {
			halves[k] = Float16(f16Bits(x.number()))
		}
		return shapedCaseArray(key, halves, a), nil
	case "BOOL":
		// lane r8-cpp-rust: a BOOL array as Go's BoolMatrix (one byte 0 / 1 each, DESCRIBED as MOJOLEARN_DTYPE_BOOL);
		// a vector (cols 0 or rank 1) or a rows x cols matrix (the case format's every dtype is read)
		bools := make([]bool, len(data.items))
		for k, x := range data.items {
			bools[k] = x.number() != 0
		}
		shape := a.field("shape")
		if shape.kind == 'a' && len(shape.items) > 2 {
			return fnArray{}, fmt.Errorf("a BOOL case array of rank %d has no Go form (BoolMatrix is rank 1 or 2)",
				len(shape.items))
		}
		cols := int(a.field("cols").number())
		if cols == 0 || (shape.kind == 'a' && len(shape.items) <= 1) {
			return fnArray{name: key, array: BoolVector(bools), rank: 1}, nil
		}
		return fnArray{name: key, array: &BoolMatrix{Rows: int(a.field("rows").number()), Cols: cols, Data: bools},
			rank: 2}, nil
	case "C64":
		parts, err := complexParts(data)
		if err != nil {
			return fnArray{}, err
		}
		d := make([]complex64, len(parts)/2)
		for k := range d {
			d[k] = complex(float32(parts[2*k]), float32(parts[2*k+1]))
		}
		return shapedCaseArray(key, d, a), nil
	case "C128":
		parts, err := complexParts(data)
		if err != nil {
			return fnArray{}, err
		}
		d := make([]complex128, len(parts)/2)
		for k := range d {
			d[k] = complex(parts[2*k], parts[2*k+1])
		}
		return shapedCaseArray(key, d, a), nil
	default:
		return fnArray{}, fmt.Errorf("a case array of dtype %q has no Go form", dtype)
	}
}

// caseExpectation: an expected output (an exact TEXT, the field's dtype: -1 not compared; its extents: nil not compared).
func caseExpectation(x caseNode) (functionExpect, error) {
	// (lane mrun2-g1: a value word "nan" / "inf" / "-inf" read as its number, mcNumber; floatsOfNode read a word as 0)
	e := functionExpect{name: x.field("name").text(), values: recordElems(x.field("values"), mcNumber),
		tolerance: x.field("tolerance").number(), dtype: -1}
	if c := x.field("contains"); c.kind == 's' {
		e.contains, e.hasContains = c.text(), true
	}
	if dt := x.field("dtype"); !dt.null() {
		switch w := dt.text(); w {
		case "TEXT", "text":
			e.dtype = Text
		case "DATETIME_NS":
			// lane arrow-y: Go answers a datetime output as its int64 nanoseconds (newMatrixOf / newTensorOf)
			e.dtype = Int64
		case "BOOL":
			// lane r8-cpp-rust: Go answers a BOOL output as its bytes (Matrix[uint8], runtime.go newMatrixOf), DType
			// Boolean
			e.dtype = Boolean
		default:
			d, ok := goCaseDTypes[w]
			if !ok {
				return e, fmt.Errorf("expectation %s is of dtype %s, which has no Go DType", e.name, dt)
			}
			e.dtype = d
		}
	}
	if t := x.field("text"); !t.null() {
		e.text, e.hasText = t.text(), true
	}
	if s := x.field("shape"); s.kind == 'a' {
		e.shape = intsOfNode(s)
	}
	return e, nil
}

func caseInline(ic caseNode) (out functionInlineCase, err error) {
	defer func() {
		// an int beyond int64 where an int64 is needed (an integer array's element, a shape): this case's refusal in
		// words (wideIntRefusal), never a rounded value and never a stop of the whole file
		if r := recover(); r != nil {
			w, ok := r.(wideIntRefusal)
			if !ok {
				panic(r)
			}
			out, err = functionInlineCase{}, w
		}
	}()
	c := functionInlineCase{source: ic.field("source").text(), refusal: ic.field("refusal").text(),
		column: ic.field("column").text()}
	for _, v := range ic.field("values").items {
		val, err := caseFunctionValue(v)
		if err != nil {
			return c, err
		}
		c.values = append(c.values, With(v.field("key").text(), val))
	}
	for _, a := range ic.field("arrays").items {
		arr, err := caseFunctionArray(a)
		if err != nil {
			return c, err
		}
		c.arrays = append(c.arrays, arr)
	}
	for _, x := range ic.field("expect").items {
		e, err := caseExpectation(x)
		if err != nil {
			return c, err
		}
		c.expect = append(c.expect, e)
	}
	return c, nil
}

// loadFunctionCases: the X records as function_cases_go laid them out (a function Go does not offer, or one the
// record skips, is a skip; its required array count is the core's, read when the case runs).
func loadFunctionCases(xs []caseNode) {
	for _, c := range xs {
		path := c.field("function").text()
		fn := functionsByPath[path]
		if c.field("skip").truthy() || fn == nil {
			skip := "not in the manifest"
			if s := c.field("skip"); s.truthy() {
				skip = s.text()
				if skip == "" {
					skip = s.String()
				}
			}
			functionCases = append(functionCases, functionCase{path: path, skip: skip})
			continue
		}
		fc := functionCase{path: path, fn: fn, unknownKeyword: c.field("unknown_keyword").text(), requiredArrays: -1,
			once: c.has("twice") && !c.field("twice").truthy()}
		refusal, err := refusalOf(c.field("refusal"))
		if err != nil {
			fmt.Printf("LEFT: %s: %v\n", path, err)
		}
		fc.refusal = refusal
		if v := c.field("verify"); v.kind == 'o' && v.field("makes").null() && len(v.field("arrays").items) == 0 &&
			len(v.field("values").items) > 0 {
			// the core verify lane's succeeding call (no state made, no array): the values a stated refusal is
			// replayed with when no case succeeds (cpp/tests/conformance.cpp's rule); values of no Go form leave none
			if inline, err := caseInline(v); err == nil {
				fc.verify = &inline
			}
		}
		for n, ic := range c.field("cases").items {
			inline, err := caseInline(ic)
			if err != nil {
				fmt.Printf("LEFT: %s: case %d (%s): %v\n", path, n, ic.field("source").text(), err)
				continue
			}
			fc.cases = append(fc.cases, inline)
		}
		functionCases = append(functionCases, fc)
	}
}

// ---- the list form (S records; split_cases_go) -----------------------------------------------------------------

// listShapes is callList in the method's own element type (lane thin3-g1: the dst list form writes the core's dtype,
// as the generated <Method>Outputs asks it), answering each part's (rows, cols).
func listShapes(m *Model, md *methodInfo, x Array) ([][2]int, error) {
	// (a test file cannot name cgo's types: the form's dtype word is read without them)
	m.mu.Lock()
	xv, err := viewOf(x)
	f32 := false
	if err == nil {
		form, ferr := m.presentedForm(md.op, md.queryFlags(), xv, arrayView{absent: true}, 0, false)
		err, f32 = ferr, DType(form[2]) == Float32
	}
	m.mu.Unlock()
	if err != nil {
		return nil, err
	}
	shapes := func(rows, cols []int) [][2]int {
		out := make([][2]int, len(rows))
		for i := range rows {
			out[i] = [2]int{rows[i], cols[i]}
		}
		return out
	}
	if f32 {
		parts, err := callList[float32](m, md, x, nil)
		rows, cols := make([]int, len(parts)), make([]int, len(parts))
		for i, p := range parts {
			rows[i], cols[i] = p.Rows, p.Cols
		}
		return shapes(rows, cols), err
	}
	parts, err := callList[float64](m, md, x, nil)
	rows, cols := make([]int, len(parts)), make([]int, len(parts))
	for i, p := range parts {
		rows[i], cols[i] = p.Rows, p.Cols
	}
	return shapes(rows, cols), err
}

// TestSplitOutputs replays the list form of a method (the core cuts a fit of several outputs: lane adapters-thin K2):
// each case fits its estimator on the rows x outputs y and calls the list-form companion (callList, what the
// generated `<Method>Outputs` calls), checking the parts' count and shapes; the one-array form is refused for a fit of
// several outputs; a one-output fit gives one part, the whole.
func TestSplitOutputs(t *testing.T) {
	for k, c := range splitCases {
		est, method := c.field("estimator").text(), c.field("method").text()
		t.Run(est+"."+method, func(t *testing.T) {
			conformanceSeen(t, fmt.Sprintf("S %d %s.%s", k, est, method)) // (the one comparable unit)
			info := infoNamed(est)
			if info == nil || info.fit == nil || info.method(method) == nil {
				t.Skipf("LEFT: %s.%s: no Go per-output form", est, method)
			}
			md := info.method(method)
			rows, cols, k := int(c.field("rows").number()), int(c.field("cols").number()),
				int(c.field("outputs").number())
			x := &Matrix[float64]{Rows: rows, Cols: cols, Data: floatsOfNode(c.field("x"))}
			yAll := floatsOfNode(c.field("y"))
			y := &Matrix[float64]{Rows: rows, Cols: k, Data: yAll}
			counts := intsOfNode(c.field("counts"))
			var opts []Option
			var base *Model
			if nested := c.field("nested"); !nested.null() {
				// (lane fault-arms: a META's case makes its nested base first and hands it to the constructor, which
				// clones it; the base is freed at once)
				var err error
				if base, err = newModel(nested.field("estimator").text(), nil); err != nil {
					t.Skipf("%s: %v", nested.field("estimator").text(), err)
				}
				opts = []Option{With(nested.field("param").text(), Nested(base))}
			}
			m, err := newModel(est, opts)
			if base != nil {
				_ = base.Release()
			}
			if err != nil {
				t.Skipf("%s: %v", est, err)
			}
			defer m.Release()
			if _, err := m.fit(info.fit, x, y, nil); err != nil {
				t.Fatalf("fit on %d outputs: %v", k, err)
			}
			parts, err := listShapes(m, md, x)
			if err != nil {
				t.Fatalf("%s outputs: %v", method, err)
			}
			if _, err := m.call(md, x, nil, nil); err == nil {
				t.Errorf("%s answered a fit of %d outputs; want a refusal naming its list form", method, k)
			}
			if len(parts) != len(counts) {
				t.Fatalf("%d parts, want %d", len(parts), len(counts))
			}
			for j, p := range parts {
				if p[0] != rows || p[1] != counts[j] {
					t.Errorf("part %d is %d x %d, want %d x %d", j, p[0], p[1], rows, counts[j])
				}
			}
			if c.has("whole") && !c.field("whole").truthy() {
				return
			}
			one, err := newModel(est, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer one.Release()
			first := make([]float64, rows)
			for i := range first {
				first[i] = yAll[i*k]
			}
			if _, err := one.fit(info.fit, x, Vector(first), nil); err != nil {
				t.Fatalf("fit on one output: %v", err)
			}
			whole, err := listShapes(one, md, x)
			if err != nil || len(whole) != 1 || whole[0][0] != rows || whole[0][1] != counts[0] {
				t.Errorf("one output: %d parts (%v), want one %d x %d", len(whole), err, rows, counts[0])
			}
		})
	}
}

// TestCaseFileLayout pins the reader on one record of each value form (no core call): the rules the deleted emitters
// applied (fit keywords, fit forms, skips, texts / integers values, complex and TEXT arrays, exact TEXT expectations).
func TestCaseFileLayout(t *testing.T) {
	toks := strings.Split("o3\tka\ta3\ti1\td-inf\tsx\\ty\tkb\tn\tkc\to1\tkd\tt", "\t")
	at := 0
	v, err := parseCaseNode(toks, &at)
	if err != nil || at != len(toks) {
		t.Fatalf("parse: %v (%d of %d tokens)", err, at, len(toks))
	}
	if a := v.field("a"); len(a.items) != 3 || a.items[0].i != 1 || !math.IsInf(a.items[1].d, -1) ||
		a.items[2].s != "x\ty" {
		t.Errorf("the array %s", a)
	}
	if !v.field("b").null() || !v.field("c").field("d").truthy() || !v.field("zz").null() {
		t.Errorf("null / nested / absent: %s", v)
	}
	if n, err := statedInt(caseNode{kind: 's', s: " 3"}); err != nil || n != 3 {
		t.Errorf("kind int, value \"3\": %d %v", n, err)
	}
	if b, err := statedBool(caseNode{kind: 's', s: "False"}); err != nil || b {
		t.Errorf("kind bool, value \"False\": %v %v", b, err)
	}
	if _, err := caseValue("none", caseNode{kind: 'n'}, 0); err == nil {
		t.Errorf("kind \"none\" has no Go form (go_value wrote only \"None\")")
	}
	form := caseNode{kind: 'o', keys: []string{"fit_form"}, items: []caseNode{{kind: 'i', i: 3}}}
	if fitFormName(form) != "y_column" {
		t.Errorf("fit_form 3 is %q", fitFormName(form))
	}
	arr := caseNode{kind: 'o', keys: []string{"key", "dtype", "rows", "cols", "data"}, items: []caseNode{
		{kind: 's', s: "a"}, {kind: 's', s: "C64"}, {kind: 'i', i: 2}, {kind: 'i', i: 0},
		{kind: 'a', items: []caseNode{{kind: 'd', d: 1}, {kind: 'd', d: 2}, {kind: 'd', d: 3}, {kind: 'd', d: 4}}}}}
	if a, err := caseFunctionArray(arr); err != nil || a.rank != 1 {
		t.Errorf("a C64 vector: %v %+v", err, a)
	} else if m, ok := a.array.(*Matrix[complex64]); !ok || len(m.Data) != 2 || m.Data[1] != complex(3, 4) {
		t.Errorf("a C64 vector's data: %+v", a.array)
	}
}
