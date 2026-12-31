# SPDX-License-Identifier: Apache-2.0
"""THE GO TEMPLATE (tools/ops/gen_adapters.py --lang go; lane A-GO, 2026-12-06).

Writes, from capi/mojolearn_api.json and the member and function conformance of capi/tests/conformance.cases:

    go/mojolearn/estimators_generated.go        per offered estimator: its type (embedding the runtime's *Model),
                                                New<Estimator> and its typed parameter struct <Estimator>Params,
                                                one Go method per offered Python method (its keywords' struct
                                                <Estimator><Method>Args), one typed accessor per fitted attribute,
                                                and the method data the runtime reads; the ABI version and schema
                                                hash the runtime compares at load
    go/mojolearn/functions_generated.go         per offered function: its wrapper and one option per parameter
    go/mojolearn/constants_generated.go         the public constants
    (no conformance file: go/mojolearn/conformance_cases_test.go reads src/capi/tests/conformance.cases; lane thin-g1)

The runtime is hand-written and generic: go/mojolearn/runtime.go (cgo). What this template knows is Go's IDIOM
only; every estimator, parameter, method, attribute, function and constant comes from the manifest.

ABI 10 (lane A3-GO): per estimator also Load<Estimator> / Load<Estimator>File (model files) and Clone; a method whose
outputs are a RESULT returns Outputs (get_feature_names_out: Labels); Python's container methods take Go's names
(PROTOCOL_NAMES: Len, Items, At); a method without X takes y alone or nothing; partial_fit takes the Classes keyword;
a TRANSFORM may take y (text labels); an attribute shaped by the state (or of rank 3) is a Tensor; a handle-valued
attribute gives new models ([]*Model). Go's method offer is go_offer_reason (offer.py's rules less what this runtime
serves).

ABI 11 (lane W2-GEN, sub-lane T-GM; every key read with .get() and a default, so an older manifest renders as
before): a method of offer.call_form "result" that Python answers with a tuple (several outputs, X-less or
keyword-sized rows) returns its parts in order (Model.callTuple); "names" is op opNames (MOJOLEARN_OP_NAMES, no
read of the core's number); every loaded / cloned / minted state is named by ITS class (mojolearn_estimator_class) and
estimatorWrappers gives the generated type of a class (Load, CloneEstimator, TypedEstimators); Load<Estimator> only
where "model_file"; "construct_input" "data" (the constructor takes the data and fits); "python_def" (an alias
constructor); "result_object" and an attribute's "compose" (a struct of the reads); "none" attributes (nil); exog /
lengths / array keywords as ARRAY / INTEGERS values; a function's "dst_of" (Dst), ARRAY LISTs ("list" / "named"),
rank "any" / [2, 3]; the dtypes U8 / U32 / I8 / C64 / C128 / BF16 and datetimes (Times); "package_version"
(PackageVersion). Go is 0-based: "positions" are passed as they are.

NAMES (one rule; a collision is refused by the generator, never resolved silently):
    Pascal(s) = the parts of s split at "_" and ".", each with its first letter upper-cased, joined (n_clusters ->
    NClusters, n_features_in_ -> NFeaturesIn, metrics.r2_score -> MetricsR2Score).
    (lane adapter-names: Pascal and lowerCamel run on names.plain's form, and every whole name passes go_name =
    names.ident("go", ...), the one name rule of every adapter; identifiers() answers them to
    tools/ops/check_adapter_names.py)
    an estimator type: its Python class name as it is (KMeans), Pascal of a core name that is not a Go type name
    (make_scorer -> MakeScorer, its doc saying the core name); its constructor New + it; its restore Restore + it;
    its parameters the struct <Estimator>Params, one field Pascal(param) each (KMeansParams.NClusters; lane go-api);
    a method: Pascal(method) (fit_predict -> FitPredict), its positional arguments the manifest's `positional`
    order of X and y (go_positional), its keywords the struct <Estimator> + Pascal(method) + "Args", one field
    Pascal(param) each (RandomForestClassifierFitArgs.FeatureImportances);
    a fitted attribute's accessor: Pascal(attribute) (cluster_centers_ -> ClusterCenters);
    a function: Pascal(module) + Pascal(name) (MetricsR2Score), its options + Pascal(param); its array arguments
    (and a constructor's required parameters) lowerCamel(name), + "Arg" while that is a Go keyword, a predeclared
    name, a name of the package or another argument of the wrapper (go_arg); a wrapper's own locals end in "_"
    (arrays_, m_, err_), which no lowerCamel name does;
    a constant: Pascal(module) + Pascal(lower(NAME)) (astro.GM_EARTH -> AstroGmEarth).
Every exported name is checked against the runtime's (RUNTIME_NAMES) and every other generated one; a method or
an accessor whose name meets another of its type is left out and listed (rule zero: in words, never dropped).

THE TYPED PARAMETER STRUCT (lane go-api, brief go-typed): a parameter whose manifest value type is ONE type besides
None is a field Opt[T] of that Go type (int int, float float64, bool, str string, tuple / list []float64, array
*Matrix[float64], estimator Estimator, estimator_list []ListItem; Some(v) gives it, NoneOf[T]() gives None); any other
(a union, a dict) an Opt[Value]. The field's tag is the core's name, its trailing comment the doc and default; the
runtime reads the struct type once (runtime_params.go). A required parameter (C7) is a positional argument of
New<Estimator>. Only the fields given are sent: the core's defaults hold for the others. Set(name, v) / Arg(name, v)
give a parameter by name. (A function keeps one option function per parameter, option_funcs.)

Reads three small JSON files and writes four text files: serial by nature (well under a second).

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (plan.build_plans) and this
module reads only plans: the shared offer reason and method rule, call forms, held / delivered arrays, attribute
answers, named constructors and fills are the plan's; Go's own call-form rule (`go_method_reason`) reads method plans.
"""
import json
import math
import re

from adapter_templates import names as naming
from adapter_templates import plan
from adapter_templates import forms_expect
from adapter_templates import cross_language
from adapter_templates import views

LANG = "go"
PKG = "go/mojolearn"

IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")

# The runtime's own names (go/mojolearn/runtime.go and the hand-written tests): no generated name may take one.
RUNTIME_NAMES = {
    # exported
    "DType", "Float32", "Float64", "Int32", "Int64", "Text", "Boolean", "Number", "Matrix", "NewMatrix", "Vector",
    "Tensor", "Array", "Labels", "Bools", "BoolMatrix", "Error", "LibraryColumn", "Column", "Value", "Int", "Float", "Bool", "Str",
    "None", "Numbers", "MatrixValue", "VectorValue", "Dict", "NumberDict", "Estimator", "Nested", "ListItem", "Item",
    "NamedItem", "Drop", "Passthrough", "NamedDrop", "NamedPassthrough", "NestedList", "Option", "With", "ParamGrid",
    "CallOption", "Keyword", "SampleWeight", "Warning", "Model", "SavedState", "SavedBlock", "Output", "Outputs",
    "ConstPair", "CSR", "Integers", "IntegerMatrix", "Texts", "Classes", "EstimatorRef", "ModelFormat",
    "CoreVersion", "IntegerLists",
    # ABI 11 (lane W2-GEN T-GM)
    "Uint8", "BF16", "Uint32", "Int8", "Complex64", "Complex128", "DatetimeNS", "BFloat16", "Times", "NewTimes",
    "TimesValue", "Dst", "NamedArray", "Load",
    # lane w20-forms (runtime.go: the RESULT dtypes the light tier found unread)
    "Int16", "Uint16", "U64", "Datetime", "Timedelta", "Ticks",
    # unexported (runtime.go, conformance_test.go, runtime_test.go)
    "dtypeOf", "arrayView", "viewOf", "splitText", "packText", "newMatrixOf", "newTensorOf",
    "elemSize", "newError", "lastError", "ccall", "bytesPtr", "textOut", "libOnce", "libErr", "stateAs",
    "checkLibrary", "wrapState", "gridEntry", "packed", "pack", "estimatorInfo",
    "methodInfo", "nilModel", "modelOf", "blockWord", "memberExtents", "int64Words", "newModel", "splitCall", "attributeAs", "attributeScalar", "attributeOptional",
    "attributeVector", "attributeTensor", "attributeAsLocked", "pinViews", "restoreModel", "loadModel", "loadModelFile", "coreMethod", "function",
    "fnArray", "resultField", "resultOutputs", "rank1or2", "digestCap", "digestRead", "abiVersion",
    "schemaHash", "estimatorInfos", "conformanceSchemaHash", "conformanceFixtures", "conformanceCases",
    "conformanceSkipped", "functionCases", "conformanceFixture", "conformanceRefusal", "conformanceDevice",
    "conformanceMode", "conformanceCase", "conformanceSkip", "functionCase", "functionInlineCase", "functionExpect",
    "posInf", "negInf", "nanValue", "fixtureOf", "infoOf", "caseY", "caseXY", "gpuOnlyHere",
    "expectGPUOnlyRefusal", "withParam", "expectRefusal", "refusedAtStage", "mustModel", "floats", "outputFloats",
    "replayFunctionCase", "textLabels", "expectOwnRefusal", "fitted3",
    # ABI 11 (lane W2-GEN T-GM)
    "runtimeABI", "valueOptions", "lendable", "lentValue", "lend", "unpinAll", "estimatorClass", "wrapClass",
    "typed", "callTuple", "callKeep", "appendList", "appendNamed", "rankAsGiven",
    "outputAs", "estimatorWrapper",
    # audit-w2-gen (runtime.go, conformance_test.go)
    "Callable", "categoryName", "resultNotices", "withNotices", "pinLent", "inheritNested", "emptyGiven", "givenViewOf",
    "dataSized", "caseFit", "firstLabel", "sameShape",
    # lane wire-gen (runtime_admit.go: the admit call form, the wave-1 values)
    "TensorIDs", "ByteStrings", "callRagged", "splitPairs", "listConverted", "AdmitResult", "JSON", "admitOut", "callAdmit", "valueBytes",
    # lanes w885, w897 (runtime_session.go): a session's tensor and sparse matrix in an array's place, the call made
    # there, an estimator of a session
    "tensorValue", "SparseTensor", "SessionTensor", "sessionOf", "tensorGiven", "sessionSparse", "sessionValue",
    "sessionArray", "arrayItem", "heldElements", "InSession", "SessionEstimator", "inSession", "makeOf", "makePlainOf", "makeIn",
    "CallIn", "MakeIn",  # lane w907
    "namedArrays", "errAdmitShape",
    # lane fix-cpp-args (runtime_admit.go: a named block's declared arrays and its maps' entries)
    "appendNamedArray", "appendArrayEntries",
    # lane wire-gen2 (runtime.go: fit keyword arrays, the sparse answer)
    "KeywordArrays", "fitArrays", "sparseCall", "float64sOf", "int64sOf",
    "wideInts", "wideFloats",  # lane w791: a sparse output as a *CSR (Output.CSR)
    # lane adapt2 (runtime.go / runtime_admit.go: the second wave's forms)
    "TupleTexts", "Decimal", "heldArrays",
    "deliverNamed", "OptionalItems", "ValueList", "ValueDict", "GridParam",
    "DeviceWord", "LoadOn", "newModelBlock", "CheckResultObject", "BoolVector",
    # lane forms-a (runtime_forms.go: containers, folds, lent float32, the ABI 15 reads, the record sent as its parts)
    # (lane thin6-g1: itemOf, tupleOf, rowWidth, rowsOf, tupleRowsOf and containerOf deleted, thin6-core M1)
    "FoldPair", "FoldPairs", "Float32Value", "Record", "RecordOf", "convertAll", "elementsOf", "textsOf",
    "attributeTexts", "keysAs", "outputForm", "applyForms", "valueF32Kind", "timesUnitNS", "wholeOf", "partOf",
    # lane adapters-thin (THE CORE FORMS: the one nested reader, the list form, digest's tree)
    "attributeNested", "callList", "digestTree", "treeLeaf", "resultNesting", "nestOutputs",
    # lane fields-form (runtime.go: THE ONE READ OF A RESULT, mojolearn_result_read; readNesting became its method)
    "resultRead", "readResultRaw", "readResult", "readAs", "shapedField", "readFields", "readNames", "fieldWords",
    "readBuffers", "newReadBuffers", "finishRead", "readAnswerOf",
    "listedOutput", "xStrided", "inResult", "Windows", "newWindows", "countOf",
    # lane go-api (runtime_params.go: THE TYPED PARAMETER STRUCT again, brief go-typed; lane thin6-g1's exported
    # ParamTable / ParamRow / ParamKind and its ParamX kinds are unexported: the generated struct is the table)
    "Set", "Arg", "Args", "Grid", "Opt", "Some", "NoneOf", "optional", "optionalType", "optState", "paramKind",
    "paramKindNames", "kindOfType", "paramField", "paramSet", "paramKey", "paramSets", "paramsOf", "argsOf",
    "paramSetOf", "structOptions", "argsValues", "convertParam", "givenOptions", "goKind", "paramOptions",
    "paramInt", "paramFloat", "paramBool", "paramStr", "paramNumbers", "paramTexts",
    "paramMatrix", "paramEstimator", "paramEstimatorList", "paramValue", "paramTensor", "paramTensors", "paramBytes",
    "paramTupleTexts", "paramDecimal", "paramGridKind", "presentedForm", "listShapes",
    # thin5-g1 (runtime_params.go: the generated estimator's common bodies); lane go-api: newPlain for a class of no
    # parameter struct, selfOr / scalarAs for the methods of form self and the scalar non-SCORE ones
    "wrapped", "newFrom", "newPlain", "newOf", "newPlainOf", "restoreOf", "loadOf", "loadFileOf", "answerAs",
    "selfOr", "scalarAs", "namedKeywordArrays", "firstArray", "attributeByteItems",
    # lane go-api (runtime_forms.go / runtime.go: the typed reads of text, BOOL and ESTIMATOR attributes)
    "attributeText", "attributeJSON", "attributeBools", "attributeBool", "attributeOptionalBool",
    "attributeBoolVector", "attributeEstimator",
    # lane g1-size2 (runtime_params.go: the generic shell; runtime_mixins.go's types are MIXIN_NAMES, below; runtime.go
    # estimatorWrapper's index). (Deleted: wrapper, baseOf, setParamTable.)
    "bound", "wrapAs", "restoreAs", "loadAs", "loadFileAs", "infoByClass", "infoByClassOnce",
    # lane thin9-g1: the one text-buffer reader, the one warning reader, the one array description, an import
    # refusal's problems, a framework's model, a dict with text values
    "answerBytes", "readWarnings", "describe", "tensorStrided", "Problem", "NewFramework", "MixedDict",
    # lane adopt-go-cpp: the one C call and its words, the core's refusal RESULT, the core forms' readers
    "invoke", "callScratch", "dstBlock", "oneDst", "listDsts", "callMethod",
    "stateClass", "EstimatorRefs", "decodeSegment", "emptyMappings", "placeEmpty", "keyedStates", "readAnswer",
    "attributeColumnMajor", "closedError", "wantKind", "valueUntypedNumbers", "untypedNumbers", "resultMatrix",
    "resultVector",
    # audit adopt-go-cpp: the kept presented forms (presentedForm's cache)
    "formSlots", "formGen", "stateMayChange", "formKey", "formEntry",
    # audit predict-cache: a kept form's retry compares the forms
    "errStaleForm",
}
# THE NAMES RULE OF A GENERATED TYPE (orchestrator's decision, audit left-rust, 2026-12-10; doc.go states it to users):
# 1. a generated method or accessor keeps the CORE's name (Pascal of its Python name);
# 2. the runtime's own members (MODEL_HELPERS: the embedded *Model's methods, runtime.go, and Clone, which each type
#    declares) are named so that no core name meets them; a core name that does FAILS generation (NameClash, both
#    sides named): rename the runtime's member, never the core's;
# 3. two core names of one type that give one Go name are told apart by the core name (Conv2d's forward_tensor,
#    Python's second forward, is ForwardTensor), else the later one takes the suffix Method or Attr (step2_name);
# 4. the words Go itself fixes (GO_WORDS: the embedded field Model, named after its type; MarshalBinary of
#    encoding.BinaryMarshaler, which the *Model implements) take the suffix as in 3. (A generated String or Error
#    returns (value, error), so it implements neither fmt.Stringer nor error: no word of Go's is met.)
# (Renamed in runtime.go by this rule: Close -> Release, Save -> ToSavedState, VendorUsed -> RuntimeVendor,
# NumericModeUsed -> RuntimeNumericMode, Estimators -> AttributeModels; lane go-api, which gives text attributes their
# accessors: Digest -> IdentityDigest, CausalLM's and the retired layer-placed causal LM class's digest_ taking Digest.)
MODEL_HELPERS = {"Release", "IdentityDigest", "TrainingDigest", "RuntimeNumericMode", "RuntimeVendor", "Warnings",
                 "Attribute", "AttributeShape", "AttributeDType", "AttributeModels", "WithEstimatorName", "Param",
                 "SetParams", "ToSavedState", "WriteFile", "Clone", "EstimatorName", "base", "bind",
                 "TypedEstimators", "CloneEstimator",
                 # lane thin9-g1: the attribute setter over mojolearn_estimator_set_attribute
                 "SetAttribute",
                 # audit left-rust: the *Model's other exported methods (runtime.go): its generic call and its reader
                 # of optional items
                 "CallMethod", "OptionalItems",
                 # lane go-api: the reader of any RESULT attribute, and the *Model's unexported members the generated
                 # methods call (callSelf, callDynamic) or the accessors read through (attributeIsNone, statesOf)
                 "AttributeResult", "callSelf", "callDynamic", "attributeIsNone", "statesOf",
                 # lane adopt-go-cpp: the core's whole answers (core-forms B1, B4) and the members the one call uses
                 "Present", "GetParams", "readAnswer", "invoke", "oneDst", "callMethod", "scratch",
                 # audit adopt-go-cpp: the kept presented forms (presentedForm's cache, the *Model's fields)
                 "forms", "nForms", "formNext",
                 # lane predict-cache: the *Model's mark that its last form was a kept one (invoke checks the dst)

                 # audit predict-cache: the *Model's own-change drop of its cached forms
                 "ownChanged"}
GO_WORDS = {"Model", "MarshalBinary"}
# the names rule in the user's words, in the generated estimators file's header
HEADER_NAMING = [
    "// NAMES: a generated method or accessor keeps the core's name (Pascal of Python's). The model's own methods",
    "// (Release, ToSavedState, IdentityDigest, RuntimeVendor, RuntimeNumericMode, AttributeModels, ...) are named so",
    "// that no core name meets them. Two core names of one type that give one Go name are told apart by the core",
    "// name (Conv2d's forward_tensor, Python's second forward, is ForwardTensor), else the later one takes the suffix",
    "// Method or Attr, as does an attribute named model or model_ (the embedded field Model): ModelAttr."]
# every name a type holds before its generated members (the identifier listing reads it)
MODEL_MEMBERS = MODEL_HELPERS | GO_WORDS


class NameClash(RuntimeError):
    """Rule 2 of the names rule above MODEL_HELPERS: a core name meets a runtime member's name. Generation FAILS,
    naming both sides; never a silent rename, never a LEFT line (not a ValueError, so no caller turns it into one)."""
# The language's protocol of Python's container methods (manifest "protocol", W1C-GEN section 3 (5)): Go's
# idiomatic names (a Len method, as sort.Interface; Items for the whole sequence; At for an index, as Matrix.At;
# Call for __call__, as Go names a function value's call).
PROTOCOL_NAMES = {"len": "Len", "iter": "Items", "getitem": "At", "call": "Call",
                  # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit), as Matrix.Set names it
                  "setitem": "SetItem"}
# The inputs the Go runtime passes: X (a Matrix, a rank-3 Tensor, a CSR, Times), y, sample_weight (SampleWeight), and
# the ARRAY-VALUED KEYWORD inputs (offer.KEYWORD_INPUTS: exog, lengths, a partial fit's classes) as call options.
GO_INPUTS = {"X", "y", "sample_weight"} | plan.KEYWORD_INPUTS
# The operations the runtime names (runtime.go op*): "op" + Pascal(lower(OP)); NAMES is opNames (ABI 11).
RUNTIME_OPS = {"FIT", "PREDICT", "PREDICT_PROBA", "DECISION", "SCORE", "TRANSFORM", "INVERSE_TRANSFORM",
               "PARTIAL_FIT", "PREDICT_STD", "SCORE_SAMPLES", "NAMES"}
# The manifest's element types as the runtime's DType constants and Go element types (ABI 11: one dtype table).
GO_DTYPES = {"F32": "Float32", "F64": "Float64", "I32": "Int32", "I64": "Int64", "U8": "Uint8", "U32": "Uint32",
             "I8": "Int8", "C64": "Complex64", "C128": "Complex128", "BF16": "BF16"}
GO_ELEMS = {"F32": "float32", "F64": "float64", "I32": "int32", "I64": "int64", "U8": "uint8", "U32": "uint32",
            "I8": "int8", "C64": "complex64", "C128": "complex128", "BF16": "BFloat16"}
# A parameter of one value type: its Go type and the Value it makes from `v`.
GO_SINGLE = {
    "int": ("int64", "Int(v)"),
    "float": ("float64", "Float(v)"),
    "bool": ("bool", "Bool(v)"),
    "str": ("string", "Str(v)"),
    "tuple": ("...float64", "Numbers(v...)"),
    "list": ("...float64", "Numbers(v...)"),
    # (2026-12-17) a list by its items (plan.list_items; single_type): texts, lists of whole numbers (a TREE of INT
    # leaves, exact); a list of any form is a Value
    "texts": ("...string", "Texts(v...)"),
    "integer_lists": ("...[]int64", "IntegerLists(v...)"),
    "array": ("*Matrix[float64]", "MatrixValue(v)"),
    "estimator": ("Estimator", "Nested(v)"),
    "estimator_list": ("...ListItem", "NestedList(v...)"),
}
# lane adapter-names: Go's words are the one table of adapter_templates/names.py (RESERVED["go"], GO_PREDECLARED);
# the template keeps only its own local: a wrapper's variadic `opts`, which no argument may take
GO_KEYWORDS = naming.RESERVED["go"]
GO_LOCALS = frozenset({"opts"})
GO_PREDECLARED = naming.GO_PREDECLARED | GO_LOCALS
# (lane thin-g1, Layer 3: WHOLE_SKIPS, REFUSED_BY_NAME and SKIP_NUMBERS moved into the Go runner's goSkipRules table,
# go/mojolearn/conformance_cases_test.go)


def pascal(name):
    """Pascal case of a core name after the name rule's steps 1 to 3 (names.plain: a dot joins with "_", any other
    character outside [A-Za-z0-9_] is "_", a digit first takes "n"), so a dash, a dot or a digit never reaches Go."""
    if not str(name):
        return ""
    parts = [p for p in naming.plain(LANG, name).split("_") if p]
    return "".join(p[0].upper() + p[1:] for p in parts)


def go_name(converted, kind):
    """THE GO NAME RULE (lane adapter-names): every identifier this template writes from a manifest name is its case
    conversion (pascal / lower_camel) passed through names.ident("go", ..., kind): an exported name is never a word
    of Go; an unexported one (a hidden method, an argument) takes "Arg" while it is a keyword or a predeclared name."""
    return naming.ident(LANG, converted, kind) if converted else converted


def lower_camel(name):
    s = pascal(name)
    if not s:
        return s
    s = go_name(s[:1].lower() + s[1:], "param")
    while s in GO_LOCALS:
        s += "Arg"
    return s


# lane ADAPTER-FIX (2026-12-06; the identity run's Go compile: functions_generated.go "no new variables on left side
# of :=", train_test_split's parameter `arrays` met the wrapper's local `arrays`): THE ARGUMENT RULE. A generated
# wrapper's LOCALS end in "_" (arrays_, m_, err_), a form lower_camel never gives (it joins letters and digits only),
# so no manifest name can take one. A manifest name made an ARGUMENT (a function's array, a required constructor
# parameter) is lower_camel of it, then "Arg" appended while it meets a Go keyword, a predeclared name, a name the
# package declares (names.seen: the runtime's and every generated one, the wrapper's own data variable included), or
# one of the wrapper's own fixed arguments (`fixed`: opts, a constructing fit's data); a name that starts with a digit
# takes "arg" in front. The argument keeps the manifest's name where it can: train_test_split's stays `arrays`.
def go_arg(name, names, fixed=()):
    s = lower_camel(name)
    if not s[:1].isalpha():
        s = "arg" + pascal(name)
    while s in GO_KEYWORDS or s in GO_PREDECLARED or s in names.seen or s in fixed:
        s += "Arg"
    names.args.append((names.current, name, s))  # identifiers(): the argument in its wrapper's scope
    return s


def lower_first(name):
    return name[:1].lower() + name[1:]


def go_str(s):
    """A Go interpreted string literal (JSON's escapes are Go's; UTF-8 written as it is)."""
    return json.dumps(str(s), ensure_ascii=False)


def doc_line(text):
    return " ".join(str(text or "").split())


def sentence(text):
    t = doc_line(text).rstrip(".")
    return t + "." if t else ""


def py_literal(v):
    """A value as Python writes it (for the docs only)."""
    if v is None:
        return "None"
    if v is True:
        return "True"
    if v is False:
        return "False"
    if isinstance(v, str):
        return "'%s'" % v
    if isinstance(v, list):
        return "(%s)" % ", ".join(py_literal(x) for x in v)
    return repr(v)


class Names:
    """Every Go identifier the package declares: the runtime's and the generated ones; a second taker is refused."""

    def __init__(self):
        self.seen = {n: "the runtime (go/mojolearn/runtime.go)" for n in RUNTIME_NAMES}
        self.left_estimators = set()  # lane FIX-TEMPLATES: the estimators estimators_go LEFT (no conformance row)
        # ABI 11: the result-object / compose structs declared, by Python class: (field list, Go type, declaring
        # estimator); estimators_go forgets those of an estimator it LEFTs (their declaration went with it)
        self.records = {}
        self.wrapped = []  # the estimator types made (estimatorWrappers)
        # lane adapter-names (identifiers()): the wrapper being written ("type:<T>" / "func:<path>"), every argument
        # go_arg gave in it, and every field of a struct of reads
        self.current = "package"
        self.args = []
        self.fields = []

    def take(self, ident, origin):
        if not IDENT.match(ident):
            raise ValueError("go_template: %s gives %r, which is not a Go identifier: add a naming rule" % (
                origin, ident))
        if ident in self.seen:
            raise ValueError("go_template: %s and %s both give the Go name %s: add a naming rule" % (
                self.seen[ident], origin, ident))
        self.seen[ident] = origin
        return ident


# ---- what Go offers (offer.py, then the runtime's call forms) ----------------------------------------------------


def y_input(m):
    return next((i for i in m.get("inputs") or [] if i["name"] == "y"), None)


def go_positional(m):
    """Go's positional arguments of a method: the manifest's `positional` names (Python's positional order, lane
    P3-W1B) that the runtime passes as arrays, X and y, in that order (y only where the C call takes it: Python's
    ignored y=None of an unsupervised fit is not a Go argument); every other input is an option (SampleWeight).
    Rule zero: a method without the order, or whose order the Go form cannot follow, is refused in words."""
    order = m["stated_positional"]
    if order is None:
        raise ValueError("go_template: method %s carries no `positional` order: regenerate capi/mojolearn_api.json "
                         "(python3 tools/ops/gen_member_schema.py)" % m["name"])
    takes = {i["name"] for i in m["inputs"]}
    names = [n for n in order if n in ("X", "y") and n in takes]
    if "X" in takes and "X" not in names:
        # lane left-rust: an X Python takes by keyword only (econml's fit(Y, T, *, X=None): DRLearner, S/T/X-Learner)
        # is the argument after the positional ones (was: no X argument at all, so Go could not pass it); an optional
        # one may be nil
        names.append("X")
    # lane A3-GO: a method without X (a label transformer's y, a forecaster's series, __len__) takes y alone or
    # nothing (mojolearn_member_call_named and mojolearn_member_fit take x NULL). lane left-rust: y then X in Python's
    # order (NearestNeighborMatch.estimate_att(y, X, treatment)) as Python gives them
    if names not in ([], ["y"], ["X"], ["X", "y"], ["y", "X"]):
        raise ValueError("go_template: method %s has the positional order %s: the Go form passes X then y; add a "
                         "rule" % (m["name"], order))
    return [{"X": "x", "y": "y"}[n] for n in names]


def go_estimator_reason(e):
    """Why Go does not offer the estimator, or None: offer.py's reason, except a fit offer.py leaves out for a reason
    this runtime serves (a fit without X: a forecaster's series, a label transformer's y; a rank-3 X)."""
    reason = e["reason"]
    if reason and reason.startswith("fit "):
        fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
        if fit is not None and go_offer_reason(fit) is None:
            return None
    return reason


def go_method_name(m):
    """The Go name of a method: its protocol's (Len, Items, At, Call) for a container or callable method, else
    Pascal of its PUBLIC name (offer.public_name: MCMC's fit is Python's `run`, Go's Run)."""
    if m.get("go_name"):
        return m["go_name"]  # lane left-rust: the naming rule's step 2 named it (go_offered)
    if m["hidden"]:
        # lane adapt2 (nn2b2 W2): the adapter's own call (bind_params through Model.bindHeld): unexported
        return go_name(lower_first(pascal(m["public"])), "method")
    return PROTOCOL_NAMES.get(m.get("protocol")) or go_name(pascal(m["public"]), "method")


#: lane left-rust (rule 3 of the names rule above MODEL_HELPERS, as rust_template's Names.take `core`): the suffix a
#: method or accessor takes when its Go name and its core name's Pascal are both taken in its type
STEP2_SUFFIX = {"method": "Method", "attribute": "Attr"}


def helper_clash(t, core, go, kind):
    """Rule 2 of the names rule above MODEL_HELPERS (audit left-rust): a core name whose Go name is one of the
    runtime's own members fails generation, naming both sides."""
    if go in MODEL_HELPERS:
        raise NameClash("go_template: %s %s.%s gives the Go name %s, which is the runtime's own member %s (the "
                        "embedded *Model's, go/mojolearn/runtime.go): rename the runtime's member, the core keeps its "
                        "name (go_template MODEL_HELPERS)" % (kind, t, core, go, go))


def step2_name(core, go, taken, kind):
    """RULE 3 / 4 OF THE NAMES RULE (lane left-rust; audit left-rust): a method or accessor whose Go name `go` another
    core name of its type took (Conv2d's forward_tensor is Python's `forward`, beside Forward; DRLearner's ate_ beside
    its method Ate), or a word of Go's (GO_WORDS: an attribute model_ beside the embedded field Model), takes the Pascal
    of its CORE name when that is free (ForwardTensor), else `go` with the kind's suffix (AteAttr, ModelAttr); None
    when both are taken. (A runtime member's name never reaches here: helper_clash fails generation first.)"""
    for alt in (go_name(pascal(core), kind), go + STEP2_SUFFIX[kind]):
        if alt and alt not in taken and alt not in MODEL_HELPERS:
            return alt
    return None


def type_name(name):
    """An estimator's Go type: its Python class name as it is (KMeans); a core name that is not a Go type name
    (make_scorer, a dotted name) is Pascal of it (MakeScorer), and its type's doc says its core name
    (names.renamed_doc). (Lane w513: the one class with a leading underscore, the core's `_IterableCV`, is no public
    name and not in the manifest.)"""
    name = str(name)
    if IDENT.match(name):
        return name
    return go_name(pascal(name), "type")


def accessor_name(a):
    """The Go name of a fitted attribute's accessor: Pascal of its name (cluster_centers_ -> ClusterCenters); the
    naming rule's step 2 may have named it (go_offered, lane left-rust)."""
    return a.get("go_name") or go_name(pascal(a["name"]), "attribute")


# lane thin8-g1 (core8 / capi-root2 FOR THE LANGUAGE LANES): an estimator's check(X, *, method=None) is ITS OWN admit
# method now (CausalLM / the retired layer-placed causal LM class / Sequential: mojolearn_member_call_named routes it to the core check of the
# state), so Go offers it on the type (Check); the top-level Check(estimator, X) function stays
GO_RULES = dict(plan.OFFER_RULES, check_is_function=False)


# (Deleted, lane mlb-fix: `label_sets`, this template's own reading of the manifest's "python_ragged" (5 lines). The
# plan says it: `label_sets` true and one variadic array "y", no inputs (plan.method_plan); go_offer_reason, method_go
# and method_mixin read it.)


def go_offer_reason(m):
    """Why Go does not offer the method, or None. offer.py's rules (method_reason) less what this runtime serves: a
    method without X; partial_fit's classes, exog and lengths (KEYWORD_INPUTS, call options); a rank-3 X (a Tensor);
    and every call form of offer.call_form (ABI 11 audit-a3-go SHARED NEED 2: a method of several outputs, or rows no
    X sizes, is kept in a RESULT by mojolearn_member_call_named with n_dst 0: Model.callTuple). Then the runtime's
    call forms (go_method_reason)."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    if m["label_sets"]:
        # lane mlb-fix: THE LABEL SETS (plan `label_sets`): Model.callLabelSets serves every output form (a fit's
        # model, every other form's outputs by name)
        return None
    if m["call_form"] == "admit":
        # lane wire-gen (C59): Model.callAdmit (runtime_admit.go) takes every C55 output kind the shared offer offers
        return plan.method_left_reason(m, GO_RULES)
    if any(i.get("scalar") for i in m["inputs"]):
        return plan.method_left_reason(m, GO_RULES)
    other = [i["name"] for i in m["inputs"] if i["name"] not in GO_INPUTS]
    if other:
        return "takes %s: the runtime has no form for it in this pass" % ", ".join(other)
    return go_method_reason(m)


def tuple_outputs(m):
    """The outputs a method returns as Go's TUPLE of results (Python's tuple, in its order), or None: a method of
    call form "result" (several outputs; rows no X sizes) whose outputs are named and plain (no ARRAY LIST, no
    per-item field), not a fit, not a container protocol, not Python's form "result" (a splitter's folds, a
    container's items: Outputs by name)."""
    if m["call_form"] != "result" or m["output"]["form"] == "result" or m["op"] in ("FIT", "PARTIAL_FIT"):
        return None
    if m.get("protocol") or m.get("nested_result") or m.get("result_object"):
        return None
    outputs = m.get("outputs") or []
    if not outputs or any(o.get("list") or o.get("per_item") for o in outputs):
        return None
    return outputs


def tuple_type(o):
    """A tuple part's Go type: *Matrix[T] for an array of a known element type and rank 1 or 2 (resultField's form),
    else Array (a labels output, a rank known only after the call, a TEXT one, a rank above 2)."""
    shape = (o.get("shape") or "").replace(" ", "")
    rank = shape.count(",") + 1 if shape.startswith("[") and shape != "[]" else 0
    if (o["kind_word"] == "array" and o.get("dtype") in GO_ELEMS and o.get("rank") != "call"
            and 1 <= rank <= 2 and not labels_output(o)):
        return GO_ELEMS[o["dtype"]]
    return None


def labels_output(o):
    return o.get("role") == "class_codes" or o.get("dtype") == "labels"


def go_method_reason(m):
    """Why the Go runtime does not offer a method offer.py offers, or None."""
    op, o = m["op"], m["output"]
    form = o["form"]
    y = y_input(m)
    call = m["call_form"]
    if call == "names":
        # get_feature_names_out (decision (a)): op NAMES, the core answers it with one TEXT field (Model.names)
        return None
    if op not in RUNTIME_OPS:
        return "Go runtime: the operation %s has no call form in this runtime" % op
    if call == "result" and form != "result":
        if op == "PARTIAL_FIT":
            # mojolearn_member_call_named refuses PARTIAL_FIT (capi/mojolearn_core.h): no RESULT form for it
            return "Go runtime: a partial fit answering a RESULT (call_named refuses PARTIAL_FIT)"
        if op == "FIT":
            # audit-w2-gen: the header's RESULT fit (mojolearn_member_call_named op MOJOLEARN_OP_FIT, "a FIT METHOD
            # WHOSE OUTPUTS ARE A RESULT", the flags' query field its *fit_output; ABI 11: n_dst 0 keeps every output)
            # serves a fit of several or data-sized outputs too (Model.callResult -> callKeep), as rust_template.py
            # offers it; it needs the fit_output operation that field carries
            if m.get("fit_output") not in RUNTIME_OPS:
                return "Go runtime: a RESULT fit (%s) without a fit_output operation for the flags' query field" % (
                    ", ".join(x["name"] for x in m.get("outputs") or []) or form)
            return None
        # ABI 11: several outputs, data-sized ones, or rows no X sizes, kept in the RESULT (callTuple / callResult)
        return None
    if form == "result":
        # mojolearn_member_call_named with no dst, the RESULT read by name (Model.callResult); a FIT of that form takes
        # its fit_output as the flags' query field (ABI 10)
        if op == "FIT" and m.get("fit_output") not in RUNTIME_OPS:
            return "Go runtime: a RESULT fit without a fit_output operation"
        return None
    if op in ("FIT", "PARTIAL_FIT"):
        if y is not None and y.get("class_codes") and not y.get("labels"):
            return "Go runtime: y of class codes the core does not take as labels (the runtime passes labels only)"
        if op == "PARTIAL_FIT":
            # ABI 10: a partial fit takes labels, coded against its first call's classes (the Classes keyword)
            if form != "self" or m.get("fit_output"):
                return "Go runtime: a partial_fit with an output has no call form"
            return None
        if not m.get("fit_output"):
            return None if form == "self" else "Go runtime: a fit output of form %s without fit_output" % form
        if m["fit_output"] not in RUNTIME_OPS or form != "rows":
            return "Go runtime: a training output of %s (form %s) has no call form" % (m["fit_output"], form)
        if labels_output(o):
            # the runtime sizes a training output by asking the UNFITTED state (mojolearn_member_outputs); the dtype
            # of class labels is the fit's own y, which that state has not seen
            return "Go runtime: a training output of class labels cannot be typed before the fit"
        if o.get("dtype") not in GO_DTYPES:
            return "Go runtime: a training output of dtype %s has no Go array type" % o.get("dtype")
        return None
    if form == "scalar":
        # lane go-api: a SCORE is Model.score; any other number (a tree's get_depth, Cholesky's profile_jitter) is THE
        # DYNAMIC CALL with the method's data (callDynamic: mojolearn_member_call_named, its number or its RESULT's one
        # field: scalarAs), the call the member cases replay (was: "the C call answers one for SCORE")
        return None
    if form == "rows":
        # (lane w646b, method parity: deleted the refusal "takes y on a PREDICT call (the C call reads y for a score or
        # a transform only)", AdaBoost's staged_score: every Go call is ONE mojolearn_member_call_named since lane
        # behind-c-a (runtime.go Model.call), which carries y beside X for any method whose inputs word names it, as
        # Mojo's Member.call_sized and C++'s call_result send it; the method's y is its positional argument
        # (go_positional) and goes as Model.call's y. Only methods that were LEFT reach the new form)
        if not labels_output(o) and o.get("dtype") not in GO_DTYPES:
            return "Go runtime: an output of dtype %s has no Go array type" % o.get("dtype")
        return None
    if form == "self":
        # lane go-api: a non-fit method answering the estimator itself (Sequential's layer builders, compile and add, a
        # block's to / load_state_dict, a session's close) is THE DYNAMIC CALL with the method's data (Model.callSelf:
        # one mojolearn_member_call_named, its declared arrays in the ARRAY BLOCK by name), the call the member cases
        # replay; the method returns the model (self_method_go)
        # (audit go-api: a NAMED block is the method's one map argument, self_method_go; a variadic or held array
        # outside a named block has no positional form here; no such method is in the manifest today)
        odd = [a["name"] for a in m.get("arrays") or [] if a.get("variadic") or a.get("held") or a.get("held_by")]
        if odd and not m.get("arrays_named"):
            return "Go runtime: a method of form self whose array block is variadic or held (%s) has no Go form" % (
                ", ".join(odd))
        return None
    return "Go runtime: an output of form %s has no call form in this runtime" % form


def attribute_reason(a):
    if a["answer"] is not None:
        return None  # lane adapt2: answered without a plain read (accessor_parts)
    if a.get("c_pending"):
        # the C library refuses it in these words (mojo_template.py leaves it out the same way)
        return "C path: %s" % a["c_pending"]
    if a.get("result"):
        # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name); lane go-api:
        # read by Model.AttributeResult (accessor_parts)
        return None
    if a.get("self"):
        return None  # misc-b W5: the model itself (accessor_parts)
    if a.get("ragged_lengths"):
        # lm1 G5: the byte strings the core splits by the member's lengths block; audit go-api: read item by item
        # (accessor_parts, runtime.go attributeByteItems; was not offered)
        return None
    if container_parts(a) is not None:
        return None  # lane adapters-thin: read nested (or the keyed state map) (accessor_parts)
    if a.get("state") or a.get("none") or a["compose_given"] or a.get("dtype_from_block"):
        # ABI 10 decision (d): new models the caller owns (Model.TypedEstimators over mojolearn_estimator_result);
        # ABI 11: Python's None (nil, no read), Python's composed object (a struct of reads), the read's own dtype
        return None
    dt = a.get("as") or a.get("dtype")
    if dt != "labels" and dt not in GO_ELEMS and dt not in TYPED_READS:
        return "no typed accessor for dtype %s: read it with Attribute" % dt
    return None


#: lane go-api: the dtypes besides the numbers whose accessors are one typed read (runtime_forms.go): a text, a BOOL
#: and an ESTIMATOR attribute (typed_read)
TYPED_READS = ("text", "BOOL", "ESTIMATOR")


def typed_read(a, key):
    """(Go type, expression, doc tail) of a text, BOOL or ESTIMATOR attribute (lane go-api; they were not offered: "no
    typed accessor for dtype ..."), one presented read each, by rank: a text of rank 0 a string (a JSON document's
    "text": "json" a JSON), of rank 1 []string; a BOOL of rank 0 a bool (one that may be None, "none_negative", a
    *bool), of rank 1 []bool, else the *BoolMatrix; an ESTIMATOR the model it holds, a new one the caller owns."""
    dt = a.get("as") or a.get("dtype")
    rank = a.get("rank") or 0
    if not isinstance(rank, int):
        rank = 2  # (a rank the manifest states as a word: the general form, a list of texts or the *BoolMatrix)
    if dt == "ESTIMATOR":
        return ("Estimator", "attributeEstimator(modelOf(e), %s)" % key,
                " A new model of its own type that the caller owns and releases; nil for None.")
    if dt == "text":
        if rank >= 1:
            return "[]string", "attributeTexts(modelOf(e), %s)" % key, ""
        if a.get("text") == "json":
            return "JSON", "attributeJSON(modelOf(e), %s)" % key, " A JSON document."
        return "string", "attributeText(modelOf(e), %s)" % key, ""
    if rank == 0 and a.get("none_negative"):
        return "*bool", "attributeOptionalBool(modelOf(e), %s)" % key, " nil for None."
    if rank == 0:
        return "bool", "attributeBool(modelOf(e), %s)" % key, ""
    if rank == 1:
        return "[]bool", "attributeBoolVector(modelOf(e), %s)" % key, ""
    return "*BoolMatrix", "attributeBools(modelOf(e), %s)" % key, ""


def go_offered(plans):
    """(offered estimators, left out): the shared offer less what the Go runtime has no call form for, and less a
    method or accessor whose Go name meets another of its type. Each estimator carries `offered_methods` and
    `go_attributes` (the attributes with an accessor)."""
    estimators, left = [], []
    for e in plans["estimators"]:
        why = go_estimator_reason(e)
        if why:
            left.append((e["name"], None, why))
        else:
            estimators.append(dict(e))
    for e in estimators:
        # (audit left-rust: rule 2, a runtime member's name, fails generation in helper_clash; rule 4, Go's words)
        taken = {n: "Go's own word %s (the embedded *Model)" % n for n in GO_WORDS}
        keep = []
        if e["constructs"]:
            # lane wire-gen (C56): a named constructor is New<Class><Method> (constructor_go), no type of its own
            e["offered_methods"], e["go_attributes"] = [], []
            continue
        for m in e["methods"]:
            if e.get("construct_input") and m["name"] == "fit":
                # ABI 11 (sigspec T1): the constructor takes the data and fits (New<Estimator>(data, ...)); no Fit
                e["construct_fit"] = m
                continue
            why = go_offer_reason(m)
            go = go_method_name(m)
            if (why is None and not m["hidden"] and not m.get("protocol") and m["public"] != m["name"]
                    and any(x["name"] == m["public"] for x in e["methods"])):
                # lane left-rust: its Python name is ANOTHER method's core name (Conv2d's forward_tensor is Python's
                # `forward`, beside the method forward): its core name, whatever the manifest's order (as plan.py's
                # `public_taken` of lane left-cpp)
                m = dict(m, go_name=go_name(pascal(m["name"]), "method"))
                go = m["go_name"]
            if why is None and not m["hidden"]:
                helper_clash(e["name"], m["name"], go, "method")
            if why is None and go in taken:
                # lane left-rust: rule 3 / 4 (step2_name) serves it beside the core name it meets (an unexported
                # adapter call keeps the refusal: no exported form of it is written)
                alt = None if m["hidden"] else step2_name(m["name"], go, taken, "method")
                if alt is None:
                    why = "Go name %s meets %s" % (go, taken[go])
                else:
                    m = dict(m, go_name=alt, go_taken=go)
                    go = alt
            if why:
                left.append((e["name"], m["name"], why))
                continue
            taken[go] = "the method %s" % m["name"]
            keep.append(m)
        e["offered_methods"] = keep
        attrs = []
        for a in e["attributes"]:
            go = accessor_name(a)
            why = attribute_reason(a)
            if why is None:
                helper_clash(e["name"], a["name"], go, "attribute")
            if why is None and go in taken:
                # lane left-rust: rule 3 / 4 (step2_name): DRLearner's ate_ beside its method Ate is AteAttr; an
                # attribute model_ beside the embedded field Model is ModelAttr
                alt = step2_name(a["name"], go, taken, "attribute")
                if alt is None:
                    why = "no accessor: its Go name %s meets %s; read it with Attribute" % (go, taken[go])
                else:
                    a = dict(a, go_name=alt)
                    go = alt
            if why:
                left.append((e["name"], a["name"], why))
                continue
            taken[go] = "the attribute %s" % a["name"]
            attrs.append(a)
        e["go_attributes"] = attrs
    return estimators, left


def fit_method(e):
    return next((m for m in e["offered_methods"] if m["name"] == "fit"), None)


# ---- parameters -> options -----------------------------------------------------------------------------------------


def param_doc(p):
    text = sentence(p.get("doc"))
    if p.get("choices"):
        text += " One of %s." % ", ".join(py_literal(c) for c in p["choices"])
    if p.get("required"):
        text += " Required."
    elif p["has_default_number"]:
        text += " Default: %s." % p["default_number"]
    else:
        text += " Default: %s." % py_literal(p.get("default"))
    return text.strip()


def single_type(p):
    """The parameter's one value type besides None, or None (a union, a dict, an unknown word: a Value). A list is
    typed by its items (plan.list_items, 2026-12-17; every one was []float64, so a list of texts or of id lists could
    not be given): "list" numbers, "texts" texts, "integer_lists" lists of whole numbers, None (a Value) any form."""
    parts = str(p["value"]).split("|")
    rest = [t for t in parts if t != "None"]
    if rest == ["list"]:
        items = p.get("items")
        if items == "any":
            return None
        return {"text": "texts", "integer_lists": "integer_lists"}.get(items, "list")
    if len(rest) == 1 and rest[0] in GO_SINGLE:
        return rest[0]
    return None


def option_funcs(names, prefix, owner, params, kind, ctor):
    """The option functions of `params`: kind "Option" (ctor With) or "CallOption" (ctor Keyword). Returns
    (lines, {param name: option function name}). A list parameter takes its items' Go type (single_type: a NAMES
    method's input_features its texts; was a `text_lists` flag of NAMES methods, deleted with the schema's items)."""
    out, made = [], {}
    lower = {q["name"] for q in params}
    for p in params:
        # NAMING RULE (orchestrator, wave-1 wiring): two parameters that differ only in letter case (kpss_test's and
        # select_d's `d` and `D`, the differencing orders) give one Go name; the one with capitals takes the suffix
        # "Upper" (KpssTestD for d, KpssTestDUpper for D), stated in its doc line by its Python name as every option is
        stem = pascal(p["name"])
        if p["name"] != p["name"].lower() and p["name"].lower() in lower:
            stem += "Upper"
        # lane FIX-TEMPLATES, the second naming rule: an option whose name another Go name of the package already
        # has (an estimator parameter `transform_x` and the keyword `x` of its method `transform` both give
        # <Estimator>TransformX) takes the suffix of its kind: "Option" for a constructor option, "Keyword" for a
        # method keyword; its doc line names the Python parameter, as every option's does
        if prefix + stem in names.seen:
            stem += "Option" if kind == "Option" else "Keyword"
        name = names.take(prefix + stem, "%s parameter %s" % (owner, p["name"]))
        made[p["name"]] = name
        key = go_str(p["name"])
        if p.get("reading") == "param_grid" and kind == "Option":
            out.append("// %s gives one entry of %s (a search's candidates of parameter key in dict number dict); "
                       "give one per (dict, key). %s" % (name, p["name"], param_doc(p)))
            out.append("func %s(dict int, key string, candidates ...Value) Option {" % name)
            # ABI 14 (lane adapters2; core-params row 18): every entry of this param is ONE nested value of the
            # construction (GridParam), which the core checks
            out.append("\treturn GridParam(%s, dict, key, candidates...)" % key)
            out.append("}")
            out.append("")
            continue
        if p.get("dst_of") and kind == "Option":
            # ABI 11 (S-DST-OF): Python's out= of a function: the caller's array is output dst_of's dst (Dst), never a
            # named value; the call returns it as that output
            out.append("// %s is %s (Python's out=): the function writes its output %s into a, which it returns as "
                       "that output (a's element count is the output's; it is written in a's dtype). %s" % (
                           name, p["name"], p["dst_of"], param_doc(p)))
            out.append("func %s(a Array) %s { return Dst(%s, a) }" % (name, kind, go_str(p["dst_of"])))
            out.append("")
            continue
        if p.get("reading") == "tensor":
            # lane wire-gen (C52): a session tensor id (an INT), or a list of them (MOJOLEARN_VALUE_TENSORS)
            if p.get("list"):
                out.append("// %s sets %s: session tensor ids (Python's list of tensors). %s" % (
                    name, p["name"], param_doc(p)))
                out.append("func %s(ids ...int64) %s { return %s(%s, TensorIDs(ids...)) }" % (name, kind, ctor, key))
            else:
                out.append("// %s sets %s: a session tensor id. %s" % (name, p["name"], param_doc(p)))
                out.append("func %s(id int64) %s { return %s(%s, Int(id)) }" % (name, kind, ctor, key))
            out.append("")
            if p.get("none") or "None" in str(p["value"]).split("|"):
                none = names.take(name + "None", "%s parameter %s (None)" % (owner, p["name"]))
                out.append("// %s sets %s to None." % (none, p["name"]))
                out.append("func %s() %s { return %s(%s, None()) }" % (none, kind, ctor, key))
                out.append("")
            continue
        if p.get("reading") in ("named_arrays", "held_arrays"):
            # nn3 (construct_with): delivered by a method's array block, never a named value (estimator_go); lane
            # adapt2 (offer.held_arrays): the kept arrays are New's positional []Array
            continue
        if p.get("bytes"):
            # lane adapt2 (lm1 / lm2b BYTES): byte strings that may hold NUL bytes (MOJOLEARN_VALUE_BYTES)
            out.append("// %s sets %s: byte strings (Python's list of bytes). %s" % (name, p["name"], param_doc(p)))
            out.append("func %s(v ...[]byte) %s { return %s(%s, ByteStrings(v...)) }" % (name, kind, ctor, key))
            out.append("")
            continue
        if p["tuple_texts"]:
            # lane adapt2 (nn1b W4): a list of tuples, each its fields as texts (an int as its decimal text)
            out.append("// %s sets %s: a list of tuples, each given as its fields' texts. %s" % (
                name, p["name"], param_doc(p)))
            out.append("func %s(v ...[]string) %s { return %s(%s, TupleTexts(v...)) }" % (name, kind, ctor, key))
            out.append("")
            continue
        if p.get("named_value"):
            # lane forms-a (plan "named_value": MultiLabelBinarizer's classes): the core keeps the array as the named
            # value it was given as: Integers (exact ints), Texts or VectorValue (numbers), never forced to float64
            out.append("// %s sets %s (give Integers, Texts or VectorValue: kept as given, ints exact): %s" % (
                name, p["name"], param_doc(p)))
            out.append("func %s(v Value) %s { return %s(%s, v) }" % (name, kind, ctor, key))
            out.append("")
            if "None" in str(p["value"]).split("|"):
                none = names.take(name + "None", "%s parameter %s (None)" % (owner, p["name"]))
                out.append("// %s sets %s to None." % (none, p["name"]))
                out.append("func %s() %s { return %s(%s, None()) }" % (none, kind, ctor, key))
                out.append("")
            continue
        if p.get("lent") and kind == "Option":
            # (lane adapters-thin, row 9: every ARRAY of a construction is lent, the core decides view or copy: no
            # LentValue here; the "lent" param keeps its Value option)
            out.append("// %s sets %s (%s: give a Value; an array is lent to the model, never copied): %s" % (
                name, p["name"], p["value"], param_doc(p)))
            out.append("func %s(v Value) %s { return %s(%s, v) }" % (name, kind, ctor, key))
            out.append("")
            continue
        one = single_type(p)
        if one is not None:
            gotype, conv = GO_SINGLE[one]
            if p.get("path"):
                # C58: a path is its UTF-8 text (Go's string)
                gotype, conv = "string", "Str(v)"
            if kind == "CallOption" and one in ("list", "tuple"):
                # ABI 11 (decision (m)): an array-valued METHOD keyword travels as an ARRAY value
                gotype, conv = "...float64", "VectorValue(v)"
            if p.get("positions"):
                param_text = param_doc(p) + " Positions are 0-based (Go's, as Python's); a negative one is none."
            else:
                param_text = param_doc(p)
            out.append("// %s sets %s: %s" % (name, p["name"], param_text))
            out.append("func %s(v %s) %s { return %s(%s, %s) }" % (name, gotype, kind, ctor, key, conv))
            out.append("")
            if p.get("lent_text"):
                # lane adapt2 (nn2b2 W2): an integer beyond int64, as its decimal text
                big = names.take(name + "Decimal", "%s parameter %s (its decimal text)" % (owner, p["name"]))
                out.append("// %s sets %s to an integer beyond int64, given as its decimal digits." % (big, p["name"]))
                out.append("func %s(digits string) %s { return %s(%s, Decimal(digits)) }" % (big, kind, ctor, key))
                out.append("")
            if "None" in str(p["value"]).split("|"):
                none = names.take(name + "None", "%s parameter %s (None)" % (owner, p["name"]))
                out.append("// %s sets %s to None." % (none, p["name"]))
                out.append("func %s() %s { return %s(%s, None()) }" % (none, kind, ctor, key))
                out.append("")
        else:
            out.append("// %s sets %s (%s: give a Value, such as Int, Float, Str, Dict or None): %s" % (
                name, p["name"], p["value"], param_doc(p)))
            out.append("func %s(v Value) %s { return %s(%s, v) }" % (name, kind, ctor, key))
            out.append("")
    return out, made


def keyword_input_funcs(names, prefix, owner, m):
    """ABI 11 (decision (m), plan.KEYWORD_INPUTS): a method's exog / lengths inputs as call options of ARRAY /
    INTEGERS values under the input's name (a partial fit's classes: the runtime's Classes). Returns (lines, names)."""
    out, made = [], []
    for i in m.get("inputs") or []:
        if i["name"] not in plan.KEYWORD_INPUTS or i["name"] == "classes":
            continue
        stem = pascal(i["name"])
        if prefix + stem in names.seen:
            stem += "Keyword"
        name = names.take(prefix + stem, "%s input %s" % (owner, i["name"]))
        made.append(name)
        key = go_str(i["name"])
        if i["name"] == "lengths" or i.get("dtype") in ("I32", "I64"):
            out.append("// %s gives %s (Python's %s=: whole numbers, exact), one per sequence." % (
                name, i["name"], i["name"]))
            out.append("func %s(v ...int64) CallOption { return Keyword(%s, Integers(v...)) }" % (name, key))
        else:
            out.append("// %s gives %s (Python's %s=: a matrix of one row per row of the call's data)." % (
                name, i["name"], i["name"]))
            out.append("func %s(m *Matrix[float64]) CallOption { return Keyword(%s, MatrixValue(m)) }" % (name, key))
        out.append("")
    return out, made


#: a single-typed parameter's Go type and kind label (the runtime's paramKind of that Go type, runtime_params.go
#: kindOfType: the struct field's Opt element type decides it there). An int is Go's int.
GO_FIELD = {
    "int": ("int", "ParamInt"),
    "float": ("float64", "ParamFloat"),
    "bool": ("bool", "ParamBool"),
    "str": ("string", "ParamStr"),
    "tuple": ("[]float64", "ParamNumbers"),
    "list": ("[]float64", "ParamNumbers"),
    "texts": ("[]string", "ParamTexts"),
    "integer_lists": ("[][]int64", "ParamIntegerLists"),
    "array": ("*Matrix[float64]", "ParamMatrix"),
    "estimator": ("Estimator", "ParamEstimator"),
    "estimator_list": ("[]ListItem", "ParamEstimatorList"),
}


def param_fields(p, keyword=False):
    """The Go type and kind label of parameter p, as [(suffix "", Go type, label)], or [] for a parameter New takes
    otherwise (named_arrays, held_arrays: the construction's array block; dst_of: a function's). keyword: a METHOD
    keyword (an array of numbers is a VectorValue, ParamVector). A list takes its items' type (single_type: texts
    []string, id lists [][]int64, any form a Value). (lane thin6-g1: one entry; lane go-api: an integer beyond int64
    is the struct's <Field>Decimal field beside it, struct_fields.)"""
    if p.get("reading") in ("named_arrays", "held_arrays") or p.get("dst_of"):
        return []
    if p.get("reading") == "param_grid":
        return [("", "[]Grid", "ParamGridKind")]
    if p.get("reading") == "tensor":
        return [("", "[]int64", "ParamTensors")] if p.get("list") else [("", "int64", "ParamTensor")]
    if p.get("bytes"):
        return [("", "[][]byte", "ParamBytes")]
    if p["tuple_texts"]:
        return [("", "[][]string", "ParamTupleTexts")]
    if p.get("named_value") or p.get("lent"):
        return [("", "Value", "ParamValue")]
    one = single_type(p)
    if one is None:
        return [("", "Value", "ParamValue")]
    if p.get("path"):
        return [("", "string", "ParamStr")]
    if keyword and one in ("list", "tuple"):
        return [("", "[]float64", "ParamVector")]
    return [("",) + GO_FIELD[one]]


def field_default(p):
    """A parameter's default as Python writes it ("" for a required parameter)."""
    if p.get("required"):
        return ""
    if p["has_default_number"]:
        return str(p["default_number"])
    return py_literal(p.get("default"))


def field_doc(p):
    """A struct field's trailing comment (lane go-api; was lane thin6-g1's table row's doc and default columns): the
    parameter's sentence, its choices, what a required, positions, grid or big-integer parameter takes, its default as
    Python writes it. One line (a trailing comment)."""
    text = sentence(p.get("doc"))
    if p.get("choices"):
        text += " One of %s." % ", ".join(py_literal(c) for c in p["choices"])
    if p.get("required"):
        text += " Required."
    if p.get("positions"):
        text += " Positions are 0-based (Go's, as Python's); a negative one is none."
    if p.get("reading") == "param_grid":
        text += " Entry by entry: one Grid per (dict, key), in order."
    if p.get("lent_text"):
        text += " An integer beyond int64: the Decimal field beside it."
    if not p.get("required"):
        text += " Default: %s." % field_default(p)
    return doc_line(text)


def struct_fields(params, keyword=False):
    """THE FIELDS OF A TYPED PARAMETER STRUCT (lane go-api, brief go-typed): [(Go field, Go type, core name, tag
    option, doc)] of `params` in order, one per parameter param_fields types (keyword: a method's Args): the field
    Pascal of the core name (two names that differ only in letter case: the one with capitals takes "Upper", the
    constructor options' rule), a big-integer parameter ("lent_text") a second field <Field>Decimal of its decimal
    digits (tag option "decimal"). A field name met twice, or no Go field name, fails (ValueError: the estimator LEFT in
    words, never a field dropped)."""
    out, taken = [], {}
    lower = {q["name"] for q in params}
    for p in params:
        fields = param_fields(p, keyword)
        if not fields:
            continue
        if "`" in p["name"] or '"' in p["name"] or "\\" in p["name"]:
            raise ValueError("go_template: parameter %r cannot be a struct tag: add a rule" % p["name"])
        stem = go_name(pascal(p["name"]), "field")
        if stem[:1].islower():
            stem = stem[:1].upper() + stem[1:]  # (a name the plain rule starts with a digit's "n": exported)
        if p["name"] != p["name"].lower() and p["name"].lower() in lower:
            stem += "Upper"
        parts = [(stem, fields[0][1], "", field_doc(p))]
        if p.get("lent_text"):
            parts.append((stem + "Decimal", "string", "decimal",
                          "%s as an integer beyond int64: its decimal digits." % p["name"]))
        for field, gotype, option, doc in parts:
            if not IDENT.match(field):
                raise ValueError("go_template: parameter %s gives the field %r, which is not a Go name: add a rule"
                                 % (p["name"], field))
            if field in taken:
                raise ValueError("go_template: parameters %s and %s both give the struct field %s: add a naming rule"
                                 % (taken[field], p["name"], field))
            taken[field] = p["name"]
            out.append((field, gotype, p["name"], option, doc))
    return out


def params_struct(names, struct, owner, params, keyword=False):
    """THE TYPED PARAMETER STRUCT (lane go-api, brief go-typed; Andrew's size goal kept: the struct IS the table, its
    data emitted once): the Go of `struct`, one line per parameter (`Field Opt[T] `ml:"core_name"` // doc. Default:
    d.`, the columns aligned as gofmt aligns a struct's fields), read once per type by the runtime (runtime_params.go
    paramSetOf). Returns the lines (no blank line: the caller places it among the type's declarations), or [] when no
    parameter has a field (no struct: New takes `more ...Option` alone). (Replaces lane thin6-g1's param_table: one
    `var <Name>Params = ParamTable{...}` line of {name, kind, default, doc} rows, read through Set by name.)"""
    fields = struct_fields(params, keyword)
    if not fields:
        return []
    names.take(struct, "%s (its parameter struct)" % owner)
    # identifiers(): each field its own core name (a Decimal field its tag's), so two fields of one Go name collide
    names.fields += [("struct:%s" % struct, core + ("," + opt if opt else ""), f) for f, _ty, core, opt, _d in fields]
    rows = [(f, "Opt[%s]" % ty, '`ml:"%s"`' % (core + ("," + opt if opt else "")), "// " + doc)
            for f, ty, core, opt, doc in fields]
    widths = [max(len(r[k]) for r in rows) for k in range(3)]
    return (["type %s struct {" % struct]
            + ["\t%s %s %s %s" % (r[0].ljust(widths[0]), r[1].ljust(widths[1]), r[2].ljust(widths[2]), r[3])
               for r in rows]
            + ["}"])


#: a required constructor parameter's value expression by ParamKind (runtime_params.go valueOf's forms)
KIND_VALUE = {
    "ParamInt": "Int(int64(%s))", "ParamFloat": "Float(%s)", "ParamBool": "Bool(%s)", "ParamStr": "Str(%s)",
    "ParamNumbers": "Numbers(%s...)", "ParamMatrix": "MatrixValue(%s)", "ParamEstimator": "Nested(%s)",
    "ParamEstimatorList": "NestedList(%s...)", "ParamValue": "%s", "ParamTensor": "Int(%s)",
    "ParamTensors": "TensorIDs(%s...)", "ParamBytes": "ByteStrings(%s...)", "ParamTupleTexts": "TupleTexts(%s...)",
    "ParamVector": "VectorValue(%s)", "ParamTexts": "Texts(%s...)", "ParamIntegerLists": "IntegerLists(%s...)",
}


def positional_param(p, names, fixed):
    """thin4-g1: a REQUIRED constructor parameter as a positional argument of New<Estimator> (the compiler checks it is
    given): (formal, the With option that sends it). Its type is its <Name>Params field's (param_fields), its name the
    argument rule's (go_arg)."""
    arg = go_arg(p["name"], names, fixed)
    _suffix, gotype, kind = param_fields(p)[0]
    return "%s %s" % (arg, gotype), "With(%s, %s)" % (go_str(p["name"]), KIND_VALUE[kind] % arg)


def positional(p, names, fixed):
    """A required METHOD keyword as a positional argument of an admit method: (formal, the Keyword option that sends
    it), its type the keyword table row's (param_fields keyword=True). Its name follows the argument rule (go_arg:
    never a keyword, a predeclared or package name, or one of `fixed`). (lane thin6-g1: was the call of its generated
    option function, deleted with them.)"""
    arg = go_arg(p["name"], names, fixed)
    _suffix, gotype, kind = (param_fields(p, True) or [("", "Value", "ParamValue")])[0]
    if kind not in KIND_VALUE:
        gotype, kind = "Value", "ParamValue"
    return "%s %s" % (arg, gotype), "Keyword(%s, %s)" % (go_str(p["name"]), KIND_VALUE[kind] % arg)


# ---- estimators ------------------------------------------------------------------------------------------------------


def method_info(var, m, keywords=None):
    """The methodInfo variable of a method; keywords: its keyword struct <T><Method>Args (lane go-api; splitCall reads
    its packed form, argsOf, for Args and Arg; was lane thin6-g1's keyword table)."""
    # Label sets arrive as a variadic array in Go, but the core still declares a y input.
    # The manifest carries the same input bits as the generated core table.
    takes_y = bool(m["inputs_word"] & 2) if "inputs_word" in m else y_input(m) is not None
    fit_output = "op" + pascal(m["fit_output"].lower()) if m.get("fit_output") else "0"
    query = m.get("query")
    # ABI 11: every operation has its header constant (NAMES: opNames, MOJOLEARN_OP_NAMES); nothing read of the core
    op = "op" + pascal(m["op"].lower())
    no_x = not any(i["name"] == "X" for i in m.get("inputs") or [])
    parts = tuple_outputs(m)
    outputs = (", outputs: []string{%s}" % ", ".join(go_str(x["name"]) for x in parts)) if parts else ""
    # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a sparse X (*CSR) is answered as a *CSR (the
    # runtime's sparseCall reads the RESULT's data / indices / indptr / shape; absent structure fields are X's)
    if (m.get("sparse") or {}).get("output") in ("same", "csr"):
        outputs += ", sparseSame: true"
    if keywords:
        outputs += ", args: argsOf[%s]" % keywords
    if self_answer(m):
        # audit go-api: a method that answers the estimator itself asks for its warnings (MOJOLEARN_CALL_NOTICES) and
        # keeps them as the model's (runtime.go methodInfo.self; they were dropped)
        outputs += ", self: true"
    # no width, dtype or rank here (ABI 14, lane adapters2): every output is presented by the core
    # (mojolearn_member_output_form; a fit output with MOJOLEARN_SIZE_FIT_OUTPUT), the runtime allocates what it answers;
    # y goes as given (MOJOLEARN_CLASSES_GIVEN), so no labels flag either
    return ("var %s = &methodInfo{name: %s, op: %s, fitOutput: %s, query: %d, takesY: %s, noX: %s, result: %s%s}" % (
                var, go_str(m["name"]), op, fit_output, -1 if query is None else query,
                "true" if takes_y else "false", "true" if no_x else "false",
                "true" if m["call_form"] in ("result", "names") else "false", outputs))


def return_type(o):
    if labels_output(o):
        return "Array"
    return "*Matrix[%s]" % GO_ELEMS[o["dtype"]]


def fit_output_type(m, o):
    """The answer type of a fit method with a fit output (FitTransform, FitPredict): its output's type, or Array when
    a sparse X keeps its sparse form (C60 "output" "same" / "csr"; lane w481: the fit answers a *CSR for a *CSR X, as
    the method's transform does, runtime.go `fit` -> sparseCall)."""
    if (m.get("sparse") or {}).get("output") in ("same", "csr") or m.get("csr_answer"):
        return "Array"
    return return_type(o)


def base_call(m, var, x_arg, y_arg):
    """The one statement that runs a method and drops its output (a result_object method returns the object instead):
    the call of its form, `err` declared."""
    call = m["call_form"]
    if call == "self" or (m["op"] in ("FIT", "PARTIAL_FIT") and call != "result"):
        return "_, err := modelOf(e).fit(%s, %s, %s, opts)" % (var, x_arg, y_arg)
    if call in ("result", "names"):
        return "_, err := modelOf(e).callResult(%s, %s, %s, opts)" % (var, x_arg, y_arg)
    if call == "scalar":
        return "_, err := modelOf(e).score(%s, %s, %s, opts)" % (var, x_arg, y_arg)
    return "_, err := modelOf(e).call(%s, %s, %s, opts)" % (var, x_arg, y_arg)


def comment_wrap(text, first="// ", rest="// ", width=100):
    """`text` as Go comment lines of at most `width` columns: the first line after `first`, the others after
    `rest` (a list item's continuation is indented under its text)."""
    lines, line, prefix = [], "", first
    for word in doc_line(text).split(" "):
        if line and len(prefix) + len(line) + 1 + len(word) > width:
            lines.append(prefix + line)
            line, prefix = word, rest
        else:
            line = (line + " " + word) if line else word
    if line:
        lines.append(prefix + line)
    return lines


#: (2026-12-17) how a list keyword is given, by its items (plan.list_items), for the method's help
LIST_HELP_GO = {
    "number": "; a list of numbers, Numbers(v...): a whole-number list takes each whole double as that integer",
    "text": "; a list of texts, Texts(v...)",
    "integer_lists": "; lists of whole numbers, IntegerLists(v...) ([]int64 each, exact)",
    "any": "; a Value (ValueList, ValueTuple, IntegerMatrix, ...)",
}


def list_help_go(p):
    """The help's words on how a list keyword is given ("" for any other keyword)."""
    return LIST_HELP_GO.get(p.get("items"), "")


def method_help_go(go, m):
    """(2026-12-16) The doc comment paragraphs above a method's generated line, as `go doc` shows them: the method's
    own text ("Name: text"), its keyword options and its outputs with their texts (the schema's method, param and
    output "doc"), as Go doc lists ("  - "); each paragraph followed by a blank comment line. [] when none carries a
    text."""
    out = []
    if m.get("doc"):
        out += comment_wrap("%s: %s" % (go, sentence(m["doc"]))) + ["//"]
    arrays = [a for a in m.get("arrays") or [] if a.get("doc")]
    if arrays:
        out.append("// Arrays:")
        for a in arrays:  # driver-loop: over the method's arrays (generation time)
            out += comment_wrap("%s: %s" % (a["name"], sentence(a["doc"])), "//   - ", "//     ")
        out.append("//")
    keys = [p for p in m.get("params") or [] if p.get("doc")]
    if keys:
        out.append("// Keyword options (Keyword(name, value)):")
        for p in keys:  # driver-loop: over the method's keywords (generation time)
            default = "required" if p.get("required") else "default %s" % py_literal(p.get("default"))
            out += comment_wrap("%s: %s (%s%s)." % (p["name"], sentence(p["doc"]).rstrip("."), default,
                                                    list_help_go(p)), "//   - ", "//     ")
        out.append("//")
    outs = [o for o in m.get("outputs") or [] if o.get("doc")]
    if outs:
        out.append("// Outputs:")
        for o in outs:  # driver-loop: over the method's outputs (generation time)
            out += comment_wrap("%s: %s" % (o["name"], sentence(o["doc"])), "//   - ", "//     ")
        out.append("//")
    return out


def method_forms_doc(m):
    """lane forms-a round 2 (lane wiring-core's method keys, read from the method plan): what the caller hands over;
    the runtime adds nothing (a rank-4 Tensor is already n rows of c*h*w in C order: Tensor.view). (The method's own
    text is its paragraph above, `method_help_go`.)"""
    out = ""
    if m.get("go_taken"):
        # lane left-rust (the naming rule's step 2, go_offered)
        out += " Its Go name: %s is another member's of this type (the package's names rule)." % m["go_taken"]
    if m.get("x_table"):
        # lane forms-c (plan.TABLE_FORM, method key x_table): the X of rows may be THE TABLE X (runtime_table.go: a
        # *Table is an Array, MOJOLEARN_X_TABLE), its columns lent for the call
        out += (" X may be a *Table (Numbers, Texts, Categorical columns; MOJOLEARN_X_TABLE): its columns are lent "
                "for the call.")
    if m.get("x_rank4"):
        # MOJOLEARN_INPUT_X4 (capi/mojolearn_core.h): a rank-4 X passed as n x (c*h*w), C order, no steps word
        out += (" X may be a rank-4 *Tensor (n x c x h x w, a CNN's images): it goes as n rows of c*h*w values in C "
                "order (MOJOLEARN_INPUT_X4).")
    if m.get("fit_keywords_of"):
        # the nested estimator's fit keywords (Python's **fit_params), forwarded by the core by that estimator's names
        out += (" Keyword(name, v) passes a fit keyword of the estimator given as %s (Python's **fit_params): the "
                "core forwards it and refuses an unknown name in that estimator's words." % m["fit_keywords_of"])
    # (lane runtime-decisions: the "exog_rows" doc line is gone with the key: the core takes exog in any rank)
    return out


def method_go(t, m, var, call_options, record=None):
    """The Go method of an offered Python method, its help paragraphs (`method_help_go`) above its doc line."""
    return method_help_go(go_method_name(m), m) + method_go_lines(t, m, var, call_options, record)


def method_go_lines(t, m, var, call_options, record=None):
    """The Go method of an offered Python method. record: (struct type, its builder method) of a "result_object"
    method (ABI 11: Python returns that object, here the struct of its attribute reads after the call)."""
    go = go_method_name(m)
    o = m["output"]
    y = y_input(m)
    args = go_positional(m)
    formals = ("%s Array, " % ", ".join(args)) if args else ""
    x_arg = "x" if "x" in args else "nil"
    y_arg = "y" if "y" in args else "nil"
    on = (" on %s" % " and ".join(a.upper() if a == "x" else a for a in args)) if args else ""
    opts = ""
    if call_options:
        opts = " Its keyword options: %s." % ", ".join(call_options)
    if m.get("python_name") and m["python_name"] != m["name"]:
        opts += " (The core's method %s.)" % m["name"]
    opts += method_forms_doc(m)
    if record is not None:
        struct, builder = record
        if m["op"] == "FIT":
            # lane adopt-go-cpp (core-forms B2): the fit's ONE call answers the result object in its RESULT (callDynamic:
            # the fit's call with a RESULT asked), its fields read from that answer (record_go's builder of `answer`);
            # was the fit, then one accessor read per field
            return ["// %s runs the Python method %s%s and returns its result, Python's %s: %s, answered by the fit's "
                    "call.%s" % (go, m["public"], on, struct, ", ".join(m["result_object"].get("attributes", [])), opts),
                    "func (e *%s) %s(%sopts ...CallOption) (*%s, error) {" % (t, go, formals, struct),
                    "\tanswer, _, err := modelOf(e).callDynamic(%s, %s, %s, opts)" % (var, x_arg, y_arg),
                    "\tif err != nil {",
                    "\t\treturn nil, err",
                    "\t}",
                    "\treturn e.%s(answer)" % builder,
                    "}", ""]
        lines = ["// %s runs the Python method %s%s and returns its result, Python's %s: the fitted state's %s read "
                 "once after the call.%s" % (go, m["public"], on, struct, ", ".join(
                     m["result_object"].get("attributes", [])), opts),
                 "func (e *%s) %s(%sopts ...CallOption) (*%s, error) {" % (t, go, formals, struct),
                 "\tif %s; err != nil {" % base_call(m, var, x_arg, y_arg),
                 "\t\treturn nil, err",
                 "\t}",
                 "\treturn e.%s()" % builder,
                 "}", ""]
        return lines
    if m["label_sets"]:
        # lane thin8-g1 (core8, THE LABEL SETS; lane mlb-fix: the plan's `label_sets`): y the samples' label sets, one
        # Array each, sent as the call's array block named "y" (Model.callLabelSets; deleted: the caller's flatten into
        # one y and their counts X)
        fit = m["op"] == "FIT" and not m.get("fit_output")
        lines = ["// %s runs the Python method %s on y, the samples' label sets (one Array per sample: a Vector of "
                 "numbers or Labels; the core joins them) and %s.%s" % (
                     go, m["public"], "fits the model in place" if fit else
                     "returns its outputs by name, each read once from the core's RESULT", opts)]
        if fit:
            lines += ["func (e *%s) %s(y []Array, opts ...CallOption) (*%s, error) {" % (t, go, t),
                      "\treturn selfOr(e, errOf(modelOf(e).callLabelSets(%s, y, opts)))" % var,
                      "}", ""]
        else:
            lines += ["func (e *%s) %s(y []Array, opts ...CallOption) (Outputs, error) {" % (t, go),
                      "\treturn modelOf(e).callLabelSets(%s, y, opts)" % var,
                      "}", ""]
        return lines
    parts = tuple_outputs(m)
    if parts is not None:
        return tuple_method_go(t, m, var, go, parts, formals, x_arg, y_arg, on, opts)
    y_doc = ""
    if y is not None and y.get("labels"):
        y_doc = (" y holds the class labels: numbers of any of the four element types, or Labels (text); the core "
                 "encodes them and keeps classes_.")
    elif y is not None:
        y_doc = " y holds the targets (one column per target where the estimator takes several)."
    weights = " SampleWeight gives one weight per row." if any(i["name"] == "sample_weight" for i in m["inputs"]) else ""
    lines = []
    protocol = m.get("protocol")
    if protocol == "len":
        lines.append("// %s is the Python method %s: the number of items (Go's len idiom)." % (go, m["name"]))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (int, error) {" % (t, go, formals))
        lines.append("\tn, err := modelOf(e).score(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("\treturn int(n), err")
        lines.append("}")
    elif protocol == "getitem" and o["form"] == "result":
        # the index is the method's one required keyword (Python's positional ind), a positional argument here
        p = next((q for q in m.get("params", []) if q.get("required")), None)
        if p is None or single_type(p) not in ("int", "float", "str"):
            raise ValueError("go_template: %s has no index parameter of one scalar type: add a rule" % m["name"])
        gotype, conv = GO_SINGLE[single_type(p)]
        lines.append("// %s is the Python method %s: the item at %s (a negative index counts from the end), its "
                     "fields by name.%s" % (go, m["name"], p["name"], opts))
        lines.append("func (e *%s) %s(v %s, opts ...CallOption) (Outputs, error) {" % (t, go, gotype))
        lines.append("\treturn modelOf(e).callResult(%s, %s, %s, append([]CallOption{Keyword(%s, %s)}, opts...))" % (
            var, x_arg, y_arg, go_str(p["name"]), conv))
        lines.append("}")
    elif m["op"] == "NAMES":
        lines.append("// %s returns the Python method %s: the output feature names, as the core answers them from the "
                     "fitted shape.%s" % (go, m["name"], opts))
        lines.append("func (e *%s) %s(opts ...CallOption) (Labels, error) {" % (t, go))
        lines.append("\treturn modelOf(e).names(%s, opts)" % var)
        lines.append("}")
    elif m["call_form"] == "result" and m.get("ragged"):
        # thin4-g1 (after thin3-core row 31, plan "ragged"): a RAGGED X taken as the caller's items ([][]byte for a U8 X,
        # [][]int64 token ids for an I64 X), each one entry of the call's array list named "X" (callRagged: no join, no
        # lengths y here; deleted: Ragged / RaggedIDs, the caller's join into one X and its lengths y)
        u8 = str(m.get("x_dtype") or "").upper() == "U8"
        what = ", ".join(x["name"] for x in m.get("outputs", [])) or m["name"]
        lines.append("// %s returns the Python method %s on its items (%s, one per item): its outputs by name (%s), "
                     "each read once from the core's RESULT.%s" % (
                         go, m["public"], "byte strings" if u8 else "token-id sequences", what, opts))
        lines.append("func (e *%s) %s(items [][]%s, opts ...CallOption) (Outputs, error) {" % (
            t, go, "byte" if u8 else "int64"))
        lines.append("\treturn callRagged(modelOf(e), %s, items, opts)" % var)
        lines.append("}")
    elif m["call_form"] == "result" and m.get("pairs"):
        # thin4-g1 (THE PAIRS FORM, manifest "pairs": every splitter's split and split_window): the core answers the
        # list of (train, test) pairs, read by splitPairs (nothing cut here; was: Outputs of train / train_ends / test /
        # test_ends)
        lines.append("// %s returns the Python method %s%s: its (train, test) splits in Python's order, each "
                     "[2]Array{train, test} of int64 row indices.%s%s" % (go, m["public"], on, y_doc, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) ([][2]Array, error) {" % (t, go, formals))
        lines.append("\treturn splitPairs(modelOf(e).callResult(%s, %s, %s, opts))" % (var, x_arg, y_arg))
        lines.append("}")
    elif m["call_form"] == "result":
        what = ", ".join(x["name"] for x in m.get("outputs", [])) or m["name"]
        verb = ("fits the model%s and returns" % on) if m["op"] == "FIT" else ("returns the Python method %s%s:" % (
            m["public"], on))
        nested = ""
        if m.get("nested_answer"):
            # lane adapters-thin (row 10): the core answers the dict of dicts by dotted names, nested by the one reader
            nested = " Python's result[a][b] is Get(a).Map.Get(b)."
        lists = ""
        if any(x.get("list") or x.get("per_item") for x in m.get("outputs") or []):
            lists = " A list output's items are Items(name)."
        lines.append("// %s %s its outputs by name (%s), each read once from the core's RESULT.%s%s%s%s%s" % (
            go, verb, what, nested, lists, y_doc, weights, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (Outputs, error) {" % (t, go, formals))
        lines.append("\treturn modelOf(e).callResult(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("}")
    elif m["op"] in ("FIT", "PARTIAL_FIT") and not m.get("fit_output"):
        verb = ("updates the model with one more batch" if m["op"] == "PARTIAL_FIT"
                else "fits the model (a second call refits it)")
        classes = (" Classes gives every class at the first call (Python's classes=)."
                   if any(i["name"] == "classes" for i in m["inputs"]) else "")
        lines.append("// %s %s%s (the Python method %s).%s%s%s%s" % (
            go, verb, on, m["name"], y_doc, weights, classes, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) error {" % (t, go, formals))
        lines.append("\treturn errOf(modelOf(e).fit(%s, %s, %s, opts))" % (var, x_arg, y_arg))
        lines.append("}")
    elif m["op"] == "FIT":
        rt = fit_output_type(m, o)
        # (audit w481a: the doc says the *CSR answer, as Transform's does)
        csr_doc = (" The output is a *CSR where the model's settings make it sparse, else a *Matrix."
                   if m.get("csr_answer") else
                   " A *CSR X is answered as a *CSR (its structure X's or the core's), a dense X as a *Matrix."
                   if rt == "Array" else "")
        lines.append("// %s fits the model%s and returns the output of %s for its rows, in the same call (the "
                     "Python method %s).%s%s%s%s" % (go, on, m["fit_output"].lower(), m["name"], csr_doc, y_doc,
                                                    weights, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (%s, error) {" % (t, go, formals, rt))
        # thin5-g1 (D3): the typed answer through the runtime's answerAs (was out, err / if / assertion, five lines)
        lines.append("\treturn answerAs[%s](modelOf(e).fit(%s, %s, %s, opts))" % (rt, var, x_arg, y_arg))
        lines.append("}")
    elif o["form"] == "scalar" and m["op"] != "SCORE":
        # lane go-api: a number of another operation (a tree's get_depth, Cholesky's profile_jitter): THE DYNAMIC CALL
        # with this method's data, its number or its RESULT's one field (scalarAs), an integer dtype as Go's int64
        ty = "int64" if o.get("dtype") in ("I64", "I32", "I8", "U8", "U32") else "float64"
        lines.append("// %s returns the Python method %s%s: its number.%s%s%s" % (go, m["name"], on, y_doc, weights,
                                                                             opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (%s, error) {" % (t, go, formals, ty))
        lines.append("\treturn scalarAs[%s](modelOf(e).callDynamic(%s, %s, %s, opts))" % (ty, var, x_arg, y_arg))
        lines.append("}")
    elif o["form"] == "scalar":
        lines.append("// %s returns the Python method %s%s.%s%s%s" % (go, m["name"], on, y_doc, weights, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (float64, error) {" % (t, go, formals))
        lines.append("\treturn modelOf(e).score(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("}")
    else:
        rt = return_type(o)
        labels = ""
        if labels_output(o):
            labels = (" The output is in the form of the labels the fit took: a *Matrix[float64], a *Matrix[int64], "
                      "or Labels for a fit on text.")
        if (m.get("sparse") or {}).get("output") in ("same", "csr"):
            # lane wire-gen2 (C60 "same" / "csr"): a *CSR X is answered as a *CSR, a dense X as before
            rt = "Array"
            labels += " A *CSR X is answered as a *CSR (its structure X's or the core's), a dense X as a *Matrix."
        elif m.get("csr_answer"):
            # an answer the model's settings make a CSR matrix (manifest "csr_answer"; runtime.go resultOutput)
            rt = "Array"
            labels += " The output is a *CSR where the model's settings make it sparse, else a *Matrix."
        if m["output_dtype_from_block"]:
            # adapters4 (genfix4 G4-4): the output in the dtype the core answers (OUTPUTS: the model's own)
            rt = "Array"
            labels += " Its dtype is the model's own (a *Matrix[float32], [float64] or [Float16])."
        per = "one row per row of X" if "x" in args else "one row per value of y"
        ylab = " y holds the labels to transform (numbers, or Labels)." if y is not None else ""
        # lane adapters-thin (THE LIST FORM, plan `list_form`; Go's return type is one Matrix): a list-form method keeps
        # its one-Matrix form (the core refuses its dst call for a fit of several outputs, in its words) and gains
        # <Method>Outputs, answering one Matrix per output (callList; lane thin3-g1: one dst per output, written by the
        # core, mojolearn_member_list_counts giving the columns: no RESULT, no copy in the runtime).
        sb = plan.list_form(m)
        if sb and not rt.startswith("*Matrix["):
            raise ValueError("go_template: %s.%s answers a list of outputs (list_form) but answers %s, not a Matrix"
                             % (t, m["name"], rt))
        split = go + "Outputs" if sb else None
        lines.append("// %s returns the Python method %s's output%s, %s.%s%s%s%s" % (
            go, m["name"], on, per, ylab, labels, opts, (" " + plan.split_doc(sb, split, "whole")) if sb else ""))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (%s, error) {" % (t, go, formals, rt))
        if rt == "Array":
            lines.append("\treturn modelOf(e).call(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        else:
            lines.append("\treturn answerAs[%s](modelOf(e).call(%s, %s, %s, opts))" % (rt, var, x_arg, y_arg))
        lines.append("}")
        if sb:
            # the companion: one dst per output, the core's cut written straight into each Matrix (runtime.go callList)
            lines.append("")
            lines.append("// %s returns the Python method %s's output%s as one Matrix per output of the fit. %s" % (
                split, m["name"], on, plan.split_doc(sb, None, "parts")))
            lines.append("func (e *%s) %s(%sopts ...CallOption) ([]%s, error) {" % (t, split, formals, rt))
            lines.append("\treturn callList[%s](modelOf(e), %s, %s, opts)" % (rt[len("*Matrix["):-1], var, x_arg))
            lines.append("}")
    lines.append("")
    return lines


def tuple_method_go(t, m, var, go, parts, formals, x_arg, y_arg, on, opts):
    """A method Python answers with a tuple (ABI 11, offer.call_form "result": kneighbors' (distances, indices); a
    rows method no X sizes): its parts as Go's results in the same order, each read once by name from the RESULT
    (Model.callTuple); a part the call did not give is nil."""
    types = []
    for o in parts:
        elem = tuple_type(o)
        types.append(("*Matrix[%s]" % elem, elem) if elem else ("Array", None))
    results = ", ".join("r%d %s" % (k, ty) for k, (ty, _) in enumerate(types))
    doc = ("// %s returns the Python method %s%s: %s, in Python's order, each read once from the core's RESULT (nil: "
           "one the call does not give).%s" % (go, m["public"], on, ", ".join(
               "%s (%s)" % (o["name"], o.get("dtype") or "data") for o in parts), opts))
    lines = [doc, "func (e *%s) %s(%sopts ...CallOption) (%s, err error) {" % (t, go, formals, results),
             "\tout, err := modelOf(e).callTuple(%s, %s, %s, opts)" % (var, x_arg, y_arg),
             "\tif err != nil {", "\t\treturn", "\t}"]
    for k, ((ty, elem), o) in enumerate(zip(types, parts)):
        if elem is None:
            lines.append("\tr%d = out[%d]" % (k, k))
        else:
            lines += ["\tif r%d, err = outputAs[%s](out[%d], %s); err != nil {" % (k, elem, k, go_str(o["name"])),
                      "\t\treturn", "\t}"]
    lines += ["\treturn", "}", ""]
    return lines


#: lane wire-gen (C59): the Go result of an admit method with exactly one output of these kinds; any other output set
#: answers *AdmitResult (Words, States, Outputs, Value)
ADMIT_SINGLE = {"tensor": "int64", "int": "int64", "state": "Estimator", "scalar": "float64", "data": "Array"}


def admit_outs_go(m):
    """The []admitOut literal of an admit method's outputs (their C55 kinds; a state's class, manifest kind_name)."""
    parts = []
    for o in m.get("outputs") or []:
        if o.get("kind") == "state":
            parts.append("{kind: %s, class: %s}" % (go_str("state"), go_str(o.get("kind_name") or "")))
        else:
            parts.append("{kind: %s}" % go_str(o.get("kind")))
    return "[]admitOut{%s}" % ", ".join(parts)


def admit_method_go(names, t, m, var, made, call_options):
    """The Go method of an admit method (C59; runtime_admit.go Model.callAdmit): the declared arrays as positional
    Array arguments (an optional one may be nil; a variadic list a []Array; named arrays a map[string]Array), the
    required keywords as positional arguments (sent with Keyword; `made`: the keywords of the method's table), the
    rest as CallOptions (Arg by the table's rows); the result typed
    when the method has one output (ADMIT_SINGLE), else *AdmitResult."""
    go = go_method_name(m)
    if m["calls_functions"]:
        # lane w885: the library's functions run in a session when they are given its tensors (runtime_session.go): what
        # makes one of a tensor's id, and the option that says it for a call with no tensor
        return ["// functionsOf is the session as the package's functions call it (runtime_session.go).",
                "func functionsOf(e *%s) *sessionOf { return &sessionOf{modelOf(e), %s, %s} }" % (t, var, admit_outs_go(m)),
                "", "// inSession is the session as an estimator made in it (PCAIn) calls it.",
                "func (e *%s) inSession() *sessionOf { return functionsOf(e) }" % t, "",
                "// TensorOf is the tensor id of this session where a function of the package takes an Array: the function",
                "// runs in the session, and answers its tensors.",
                "func (e *%s) TensorOf(id int64) SessionTensor { return SessionTensor{functionsOf(e), id} }" % t, "",
                "// InSession makes a call of any function one of session e, for a call that is given no tensor of it",
                "// (SignalButter, whose answer the next function takes).",
                "func InSession(e *%s) Option { return Option{dstOf: \"session\", dst: SessionTensor{functionsOf(e), 0}} }" % t,
                ""]
    formals, arrays, variadic, keys = [], [], None, "nil"
    fixed = {"opts", "e"}
    order = []  # lane adapt2: the array block in the DECLARED order ((form, arg)), several variadic lists included
    named = []  # lane fix-cpp-args: a named block's sources ((form, argument, core name, optional)), declared order
    holds_arg = None  # lane w667: the argument whose arrays the call adds to the held ones
    for a in m.get("arrays") or []:
        if a["held"] and not m.get("arrays_named"):
            # lane adapt2 (nn2b2 W1): the construction's held arrays, no argument
            order.append(("held", None))
            continue
        if a["held_by"] and not m.get("arrays_named"):
            # adapters4 (genfix4 G4-2, plan "held_by"): the held arrays of the estimator given as that param
            # (GradScaler.Step's optimizer), no argument
            order.append(("held_by", a["held_by"]))
            continue
        arg = go_arg(a["name"], names, fixed)
        fixed.add(arg)
        if m.get("arrays_named"):
            # lane fix-cpp-args (2026-12-10): a named block's sources in the declared order: a variadic array is a
            # caller-named map, a declared one ONE Array sent under its core name (the conformal X_train / y_train,
            # MoEBlock's router; an optional one nil when not given), as Python's block holds them (_dict_of_block).
            # Each was a map argument the body never read: only the LAST array's map was sent (`keys = arg`).
            formals.append("%s %s" % (arg, "map[string]Array" if a.get("variadic") else "Array"))
            named.append(("list" if a.get("variadic") else "one", arg, a["name"], bool(a.get("optional"))))
            variadic, keys = "named", arg
            continue
        if a.get("variadic"):
            formals.append("%s []Array" % arg)
            variadic = arg
            order.append(("list", arg))
            if a.get("holds"):
                holds_arg = arg  # lane w667 (plan "holds"): kept with the held arrays after the call (holdMore)
            continue
        formals.append("%s Array" % arg)
        arrays.append(arg)
        order.append(("one", arg))
    sends = []
    param_args = {}
    for p in positional_params(m, made):
        formal, send = positional(p, names, fixed)
        fixed.add(formal.split(" ")[0])
        formals.append(formal)
        sends.append(send)
        param_args[p["name"]] = formal.split(" ")[0]
    # the array block: the call's two arguments, and for a named one the statements that make them
    block, arrs, keys_arg = [], "arrs_", "keys_"
    if variadic == "named" and len(named) == 1 and named[0][0] == "list":
        block = ["\tarrs_, keys_ := namedArrays(%s)" % keys]
    elif variadic == "named":
        # (lane fix-cpp-args: the declared arrays under their names, an optional nil one left out, then each map's
        # entries in sorted key order, a key the block already holds skipped: Python's _dict_of_block)
        steps = ["arrs_, keys_ := []Array(nil), []string(nil)"]
        for form, arg, core, optional in named:
            if form == "list":
                steps.append("arrs_, keys_ = appendArrayEntries(arrs_, keys_, %s)" % arg)
            elif optional:
                steps.append("arrs_, keys_ = appendNamedArray(arrs_, keys_, %s, %s)" % (go_str(core), arg))
            else:
                # (audit fix-cpp-args: a REQUIRED one keeps its slot even when nil: the core reads the conformal
                # X_train / y_train by POSITION (conformal_member `_array(call, 0, ...)`), so leaving a nil X_train
                # out put y_train in slot 0, read as X_train; a nil slot is the core's "missing required argument")
                steps.append("arrs_, keys_ = append(arrs_, %s), append(keys_, %s)" % (arg, go_str(core)))
        block = ["\t" + step for step in steps]
    elif len([f for f, _ in order if f != "one"]) > 1 or any(f in ("held", "held_by") for f, _ in order):
        # (lane adapt2: the held arrays and the caller's lists, appended in the declared order; adapters4: another
        # estimator's held arrays through heldOf, an estimator param given only as an option passing none)
        arrs, keys_arg = "[]Array{}", "nil"
        for form, arg in order:
            item = {"held": "modelOf(e).heldArrays()...", "list": "%s..." % arg, "one": arg,
                    "held_by": "heldOf(%s)..." % param_args.get(arg, "nil")}[form]
            arrs = "append(%s, %s)" % (arrs, item)
    elif variadic:
        arrs, keys_arg = "append([]Array{%s}, %s...)" % (", ".join(arrays), variadic), "nil"
    else:
        arrs, keys_arg = "[]Array{%s}" % ", ".join(arrays), "nil"
    opts = "append([]CallOption{%s}, opts...)" % ", ".join(sends) if sends else "opts"
    outs = [o for o in m.get("outputs") or []]
    kinds = [o.get("kind") for o in outs]
    doc = "// %s runs the Python method %s (a typed core admission: the values in Python's order, checked by the core)" % (
        go, m["public"])
    if method_help_go(go, m):
        # (2026-12-16) the method's own text, keywords and outputs first, their own comment paragraphs
        doc = "\n".join(method_help_go(go, m) + [doc])
    if m.get("go_taken"):
        doc += " (its Go name: %s is another member's of this type, the package's names rule)" % m["go_taken"]
    if call_options:
        doc += ". Its keyword options: %s" % ", ".join(call_options)
    lines = []
    call_args = "%s, %s, %s, %s, %s" % (var, arrs, keys_arg, admit_outs_go(m), opts)
    call = "modelOf(e).callAdmit(%s)" % call_args
    sig = ", ".join(formals + ["opts ...CallOption"])
    if holds_arg and not (not outs or set(kinds) <= {"none"}):
        raise ValueError("Go template: %s: a method holding arrays (\"holds\") answers nothing" % m["name"])
    if not outs or set(kinds) <= {"none"}:
        # (lane w667: the added arrays kept with the held ones once the core took them)
        last = ["\t_, err := " + call, "\tif err == nil {", "\t\tmodelOf(e).holdMore(%s)" % holds_arg, "\t}",
                "\treturn err"] if holds_arg else ["\treturn errOf(%s)" % call]
        lines += [doc + ".", "func (e *%s) %s(%s) error {" % (t, go, sig)] + block + last + ["}", ""]
    elif kinds == ["self"]:
        lines += [doc + "; it returns the object.", "func (e *%s) %s(%s) (*%s, error) {" % (t, go, sig, t)] + block + [
                  "\treturn selfOr(e, errOf(%s))" % call, "}", ""]
    elif len(outs) == 1 and kinds[0] == "data" and (method_output_nested(outs[0]) or outs[0].get("per_output")):
        # (lane w651, a parity defect the cross-language state case met: a PER-OUTPUT output, ImportedProgram.Run's
        # `outputs`, is answered by the core as the LIST "outputs" of "outputs.<k>" (core/member_result.mojo
        # member_result_per_output_list), which the one nested reader gives as Items; the single-output branch below
        # returned its o.Array, nil, so Run answered nothing: it returns the nested Output, o.Items[k].Array)
        # the one data output the core answers NESTED (a list output; lane thin5-core D3, a method output's tuple /
        # list: Session.shape, learning_rates, fields "<output>.<i>" with the output a TUPLE / LIST in "@nesting"),
        # read by the one nested reader by its name. (Deleted, lane thin6-g1: the []int64 / []float64 wrap of the old
        # plain field, output_container / container_word.)
        lines += [doc + "; it returns %s as the core nests it (Items; Tuple for a tuple)." % outs[0].get("name"),
                  "func (e *%s) %s(%s) (Output, error) {" % (t, go, sig)] + block + [
                  "\treturn modelOf(e).admitOutput(%s, %s)" % (go_str(outs[0].get("name")), call_args), "}", ""]
    elif len(outs) == 1 and kinds[0] in ADMIT_SINGLE:
        k, ty = kinds[0], ADMIT_SINGLE[kinds[0]]
        take = {"tensor": "admitWord(%s)" % call, "int": "admitWord(%s)" % call, "state": "admitState(%s)" % call,
                "scalar": "admitValue(%s)" % call,
                "data": "modelOf(e).admitArray(%s, %s)" % (go_str(outs[0].get("name")), call_args)}[k]
        lines += [doc + "; it returns %s (%s)." % (outs[0].get("name"), k),
                  "func (e *%s) %s(%s) (%s, error) {" % (t, go, sig, ty)] + block + ["\treturn " + take, "}", ""]
    else:
        lines += [doc + "; its outputs (%s), in order: tensor / int words and states by index, tensors and data by "
                  "name, a scalar as Value." % ", ".join("%s (%s)" % (o.get("name"), o.get("kind")) for o in outs),
                  "func (e *%s) %s(%s) (*AdmitResult, error) {" % (t, go, sig)] + block + [
                  "\treturn " + call, "}", ""]
    return lines


def positional_params(m, made):
    """The method keywords that are positional arguments of its Go method (an admit method's; lane go-api: a method of
    form self's too): the required ones and Python's required ones ("python_required") that have a Go type (`made`),
    in the method's order. They are not fields of the method's Args struct (one way to give each)."""
    required = set(m.get("python_required") or [])
    return [p for p in m.get("params") or [] if (p.get("required") or p["name"] in required) and p["name"] in made]


def self_answer(m):
    """True for a method that answers the estimator itself and is not a fit or a partial fit (lane go-api): Sequential's
    layer builders, compile and add, a block's to / load_state_dict, a session's close (self_method_go)."""
    return (m["call_form"] == "self" and m["output"]["form"] == "self" and m["op"] not in ("FIT", "PARTIAL_FIT")
            and not m.get("label_sets"))


def self_method_go(names, t, m, var, made, call_options, answer=None):
    """THE METHOD THAT ANSWERS THE MODEL (lane go-api; was not offered: "an output of form self has no call form in this
    runtime"): X / y as Python's positional order gives them (go_positional), each declared array a positional Array
    sent in the call's ARRAY BLOCK under its core name (KeywordArrays, as the member cases send it), the required
    keywords positional (sent with Keyword), the rest by Args / Arg; ONE call (Model.callSelf: THE DYNAMIC CALL with this
    method's data). It returns the model (selfOr), or, where Python answers one of the model's attributes ("python_answer"
    {"form": "attribute"}: a decode session's close answers its state), that attribute read after the call (`answer`:
    (attribute, Go type, the accessor's expression))."""
    go = go_method_name(m)
    args = go_positional(m)
    formals = ["%s Array" % a for a in args]
    fixed = {"opts", "e"} | set(args)
    x_arg = "x" if "x" in args else "nil"
    y_arg = "y" if "y" in args else "nil"
    sends = []
    named = None
    if m.get("arrays_named"):
        # audit go-api: a NAMED block (the NN blocks' load_state_dict) is Python's one dict, a map[string]Array whose
        # entries go in the array block under their names (runtime_member.go namedKeywordArrays; was not offered)
        named = go_arg(m.get("python_dict_keyword") or "state_dict", names, fixed)
        fixed.add(named)
        formals.append("%s map[string]Array" % named)
    for a in ([] if named else m.get("arrays") or []):
        arg = go_arg(a["name"], names, fixed)
        fixed.add(arg)
        formals.append("%s Array" % arg)
        sends.append("KeywordArrays(%s, %s)" % (go_str(a["name"]), arg))
    for p in positional_params(m, made):
        formal, send = positional(p, names, fixed)
        fixed.add(formal.split(" ")[0])
        formals.append(formal)
        sends.append(send)
    opts = "append([]CallOption{%s}, opts...)" % ", ".join(sends) if sends else "opts"
    if named:
        opts = "namedKeywordArrays(%s, %s)" % (named, opts)
    call = "modelOf(e).callSelf(%s, %s, %s, %s)" % (var, x_arg, y_arg, opts)
    sig = ", ".join(formals + ["opts ...CallOption"])
    doc = "// %s runs the Python method %s" % (go, m["public"])
    if method_help_go(go, m):
        # (2026-12-16) the method's own text, keywords and outputs first, their own comment paragraphs
        doc = "\n".join(method_help_go(go, m) + [doc])
    if m.get("go_taken"):
        doc += " (its Go name: %s is another member's of this type, the package's names rule)" % m["go_taken"]
    if named:
        doc += (", its arrays given in %s by their names (%s), each sent under its name" % (
            named, ", ".join(a["name"] for a in m.get("arrays") or [])))
    elif m.get("arrays"):
        doc += ", its arrays sent by their names (%s)" % ", ".join(a["name"] for a in m["arrays"])
    if m.get("dict_keywords"):
        doc += ("; Python's one dict %s holds its keywords: give each entry as Keyword(name, v), an array as "
                "KeywordArrays(name, a)" % (m.get("python_dict_keyword") or "state_dict"))
    if call_options:
        doc += ". Its keyword options: %s" % ", ".join(call_options)
    if answer is None:
        return [doc + "; it returns the model itself (Python's `return self`).",
                "func (e *%s) %s(%s) (*%s, error) { return selfOr(e, %s) }" % (t, go, sig, t, call), ""]
    attr, ret, expr = answer
    return [doc + "; it returns the model's %s read after the call, as Python's answer is." % attr,
            "func (e *%s) %s(%s) (%s, error) {" % (t, go, sig, ret),
            "\tif err := %s; err != nil {" % call,
            "\t\tvar zero %s" % ret,
            "\t\treturn zero, err",
            "\t}",
            "\treturn %s" % expr,
            "}", ""]


def method_output_nested(o):
    """True when a METHOD's output is answered nested by the core and read by the one nested reader by its name: a
    split / list output (plan output "nested"), or, lane thin5-core D3 (plan.method_plan), an output with a tuple / list
    container (Session.shape, learning_rates), which the method plan marks "nested" (an estimator's methods are
    plans). (thin6-core: plan.output_container answers None, its call deleted.)"""
    return bool(o.get("nested")) or plan.output_plan(o)["nested"]


def container_parts(a):
    """(Go type, expression, doc tail) of an attribute the CORE answers nested (lane adapters-thin, K4: plan attribute
    "nested", any container in plan.CORE_CONTAINERS, records / named / ragged / rows_tuple included: ONE mojolearn_estimator_result read by the one nested reader,
    attributeNested: an Output whose Items are the items in their stated types, or whose Sparse is the CSR matrix), the
    keyed state map (plan "keyed_states": runtime_forms.go keyedStates, ONE mojolearn_estimator_present), or None. (Deleted: attributeTuple / attributeRows /
    attributeTupleRows / csrAttribute: the core writes each item's type, the rows' width and the CSR's shape.)"""
    key = go_str(a["name"])
    if a.get("keyed_states"):
        kind = plan.keyed_key(a, {"int": "int64", "str": "string", "float": "float64"})
        return ("map[%s]Estimator" % kind, "keyedStates[%s](modelOf(e), %s)" % (kind, key),
                " Python's dict keyed by %s." % a["keyed_states"])
    if a.get("nested") and not a.get("state"):
        return ("Output", "attributeNested(modelOf(e), %s)" % key,
                " Python's %s as the core nests it: Items (the items in their types, one per row; Tuple for a tuple) "
                "or Sparse (a CSR matrix); Absent for None." % (a.get("container") or "container"))
    return None


def function_forms(f):
    """The `forms` literal of a function (runtime_forms.go outputForm; lane forms-a): each output the plan presents in
    a container or cuts by its lengths output, or "" when none."""
    items = []
    sizes = set(f.get("sizes_outputs") or [])
    state_rows = set(f.get("state_rows_outputs") or [])
    for o in f["outputs"]:
        # lane forms-a round 2 (lane wiring-core's function output keys): NEW states as the core's (family, handle) rows
        # (state_rows_outputs; lane thin3-g1: their families output is a sizes output); one handle of a known family
        # (handle_family), the caller's own model when it is the one given as given_param. (Deleted, lane thin6-g1: a
        # flag by plan `bool_outputs`: the core answers its dtype BOOL, thin6-core M3, read in function.call.)
        if o["name"] in state_rows:
            items.append("{name: %s, stateRows: true}" % go_str(o["name"]))
            continue
        if "handle_family" in o:
            items.append("{name: %s, handle: true, handleFamily: %d, given: %s}" % (
                go_str(o["name"]), int(o["handle_family"]), go_str(o.get("given_param") or "")))
            continue
        # lane adapters-thin (K3 (a), (b)): a split or list output the core nests (no dst, read whole); the sizes
        # output it is cut by (no dst; the core leaves it: not offered); thin6-core M1: a container output (band,
        # fold_sizes, members, npde_tests) the core nests too (plan output "nested"). (Deleted, lane thin6-g1: the
        # adapter's container of a function output, contract K3 (c).)
        if o["name"] in sizes:
            items.append("{name: %s, sizes: true}" % go_str(o["name"]))
            continue
        if o.get("nested"):
            items.append("{name: %s, nested: true}" % go_str(o["name"]))
    return "[]outputForm{%s}" % ", ".join(items) if items else ""


def accessor_parts(a, known):
    """(Go result type, the expression that reads it from `e`, a doc tail) of an attribute's accessor; `known`: the
    estimator's attributes by name (a composed attribute's fields)."""
    key = go_str(a["name"])
    answer = a["answer"]
    if answer == "class_value":
        return "string", "%s, nil" % go_str(str(a["class_value"])), " The class's constant (no core read)."
    if answer == "param":
        return "any", "modelOf(e).Param(%s)" % key, " The construction value (the record; no fitted read)."
    # (Deleted, lane w712: the "dict_keys" answer and runtime_admit.go dictAttribute: the core answers a mapping)
    if answer == "none_sentinel":
        # ABI 14 (lane adapters2; core-labels-out row 9): the core presents it as OPTIONAL items (Model.OptionalItems)
        return ("[]*int64", "modelOf(e).OptionalItems(%s)" % key,
                " An entry Python holds as None is nil; an attribute that is None is nil.")
    if a.get("ragged_lengths"):
        # audit go-api (lm1 G5: TrainedBpeVocabulary's tokens): a list of byte strings the core splits by its lengths
        # block and serves as a LIST attribute, read item by item as stored (runtime.go attributeByteItems, as the Rust
        # adapter's attribute_byte_items); was not offered ("a lengths block the manifest names no reader of")
        return "[][]byte", "attributeByteItems(modelOf(e), %s)" % key, " One byte string per item, as stored."
    if a.get("result") and not a.get("state"):
        # lane go-api: a RESULT attribute (a meta-estimator's cv_results_, best_params_, estimators_), its fields by
        # name read once by Model.AttributeResult (was not offered: "no Go reader of its fields here yet")
        return ("Outputs", "modelOf(e).AttributeResult(%s)" % key,
                " Its fields by name (Get); fitted estimators are one Output whose Container is the []Estimator the "
                "caller owns and releases.")
    contained = container_parts(a)
    if contained is not None:
        return contained
    if a.get("none"):
        # ABI 11 (audit-p3-n-rand N-1): always Python's None: no C read
        return "Array", "nil, nil", " Always Python's None: nil."
    if a.get("self"):
        # misc-b W5 ("self": Python's attribute is the estimator itself: UnobservedComponents' model)
        return "Estimator", "e, nil", " The model itself."
    dt = a.get("as") or a["dtype"]
    if a.get("state"):
        # ABI 10 decision (d) / ABI 11: new models the caller owns and closes, each the generated type of its class
        return ("[]Estimator", "modelOf(e).TypedEstimators(%s)" % key,
                " Each is a new model of its own class (type-switch: *KMeans, ...) the caller owns and closes.")
    if a.get("dtype_from_block"):
        return "Array", "modelOf(e).Attribute(%s)" % key, " Its dtype is the fit's own (float64, int64 or text)."
    if dt in TYPED_READS:
        # lane go-api: a text, BOOL or ESTIMATOR attribute, one typed read (typed_read)
        return typed_read(a, key)
    pos = " Positions are 0-based; a negative one is none." if a.get("positions") else ""
    if dt == "labels":
        return "Array", "modelOf(e).Attribute(%s)" % key, " Its dtype is the labels' the fit took (Labels for a fit on text)."
    elem = GO_ELEMS[dt]
    if a.get("shape_by_state") or (a.get("rank") or 0) > 2:
        # ABI 10 decision (f): the state's own shape (mojolearn_estimator_attribute_shape), as a Tensor of that rank
        by = " Its rank is the fitted model's own (%s)." % " or ".join(a["shapes"]) if a.get("shapes") else ""
        return "*Tensor[%s]" % elem, "attributeTensor[%s](modelOf(e), %s)" % (elem, key), by + pos
    if a.get("optional_number"):
        # lane w698c (plan.optional_number): one number that may be Python's None
        return "*%s" % elem, "attributeOptional[%s](modelOf(e), %s)" % (elem, key), " Python's None is nil." + pos
    if a.get("rank") == 0:
        return elem, "attributeScalar[%s](modelOf(e), %s)" % (elem, key), pos
    if a.get("rank") == 1:
        return "[]%s" % elem, "attributeVector[%s](modelOf(e), %s)" % (elem, key), pos
    return "*Matrix[%s]" % elem, "attributeAs[%s](modelOf(e), %s)" % (elem, key), pos


def accessor_go(t, a, compose=None):
    """A fitted attribute's accessor; compose: (struct type, builder method) of a "compose" attribute (ABI 11)."""
    go = accessor_name(a)
    doc = "// %s returns the fitted attribute %s: %s" % (go, a["name"], sentence(a.get("doc")))
    if compose is not None:
        struct, builder = compose
        return [doc + " Python's %s object, as a %s of its reads." % (
                    a["compose"]["class"] if a["compose_class_given"] else struct, struct),
                "func (e *%s) %s() (*%s, error) { return e.%s() }" % (t, go, struct, builder), ""]
    ret, expr, tail = accessor_parts(a, None)
    return [doc + tail, "func (e *%s) %s() (%s, error) { return %s }" % (t, go, ret, expr), ""]


def record_go(names, t, struct, builder, fields, attrs, offered, answer=False, present=None):
    """A struct of reads (ABI 11: a method's "result_object", an attribute's "compose") and its builder method on the
    estimator. fields: [(Go field, ("attr", attribute name) | ("param", parameter name) | ("present", Python key))];
    attrs: the estimator's attributes by name; offered: the attribute names that have an accessor. A field of no
    attribute the estimator has is read with Attribute (an Array). answer (lane adopt-go-cpp, core-forms B2: a fit's
    result object): the builder takes the fit's RESULT (`answer Outputs`) and a field of a Matrix type is read from it
    (runtime_forms.go resultMatrix: no core call); any other field keeps its accessor's read. present (audit
    adopt-go-cpp, core-forms B1: a composed attribute, HMM's monitor_): the builder makes ONE Model.Present of that
    attribute and each field is the answer's Output of its Python key (fitted fields as presented, settings as
    get_params writes them; was one accessor read per field and one Param per setting, 1 + 2k C calls)."""
    if present is not None:
        decl = ["// %s is Python's %s object of %s: its fields as the core presents the attribute %s (one Present: "
                "fitted fields as presented, settings as GetParams writes them; a field the answer lacks is the zero Output)."
                % (struct, struct, t, present), "type %s struct {" % struct]
        body = ["// %s reads %s from ONE Present of %s (the caller holds no lock: Present takes the model's)." % (
                    builder, struct, present),
                "func (e *%s) %s() (*%s, error) {" % (t, builder, struct),
                "\tanswer, err := modelOf(e).Present(%s)" % go_str(present), "\tif err != nil {", "\t\treturn nil, err",
                "\t}", "\tr := &%s{}" % struct]
        width = max([len(f) for f, _ in fields] or [0])
        names.fields += [("struct:%s" % struct, "%d:%s" % (k, src), field) for k, (field, (_, src)) in enumerate(fields)]
        for field, (_kind, key) in fields:
            decl.append("\t%s %s" % (field.ljust(width), "Output"))
            body.append("\tr.%s, _ = answer.Get(%s)" % (field, go_str(key)))
        decl += ["}", ""]
        body += ["\treturn r, nil", "}", ""]
        return decl, body
    decl = ["// %s is Python's %s object of %s: each field read once from the fitted model (an attribute) or its "
            "parameters (Param)." % (struct, struct, t), "type %s struct {" % struct]
    body = ["// %s reads %s once (the caller holds no lock: each read takes the model's)." % (builder, struct),
            "func (e *%s) %s(%s) (*%s, error) {" % (t, builder, "answer Outputs" if answer else "", struct),
            "\tvar err error", "\tr := &%s{}" % struct]
    # gofmt's form: the field types in one column, aligned with blanks
    width = max([len(f) for f, _ in fields] or [0])
    # identifiers(): each field its own core name (its position and source), so two fields of one Go name collide
    names.fields += [("struct:%s" % struct, "%d:%s" % (k, src), field) for k, (field, (_, src)) in enumerate(fields)]
    for field, (kind, name) in fields:
        if kind == "param":
            ty, expr = "any", "modelOf(e).Param(%s)" % go_str(name)
        elif name in offered:
            ty, expr = accessor_parts(attrs[name], attrs)[:2]
            if expr == "nil, nil":
                ty, expr = "Array", None
            elif answer and ty.startswith("*Matrix[") and ty.endswith("]"):
                expr = "resultMatrix[%s](answer, %s)" % (ty[len("*Matrix["):-1], go_str(name))
            elif answer and ty.startswith("[]") and ty[2:] in GO_ELEMS.values():
                expr = "resultVector[%s](answer, %s)" % (ty[2:], go_str(name))
            else:
                expr = "e.%s()" % accessor_name(attrs[name])
        else:
            ty, expr = "Array", "modelOf(e).Attribute(%s)" % go_str(name)
        decl.append("\t%s %s" % (field.ljust(width), ty))
        if expr is not None:
            body += ["\tif r.%s, err = %s; err != nil {" % (field, expr), "\t\treturn nil, err", "\t}"]
    decl += ["}", ""]
    body += ["\treturn r, err", "}", ""]
    return decl, body


# ---- THE MIXINS (lane g1-size2, 2026-12-09; Andrew: "Rust, Go and C++ should drop to about a third of their size") --
#
# A method or accessor whose Go signature and one-call body many estimators share is written once in
# go/mojolearn/runtime_mixins.go on a small struct the estimator EMBEDS (Go promotes its method: km.Predict(x) is the
# same call); the estimator only names it in its struct and its bind. These tables are the mixins of that file, by the
# method's Go name and Go positional arguments (method_mixin) or the accessor's Go name, attribute and form
# (accessor_mixin). A method whose doc carries a key of its own (x_rank4, fit_keywords_of), a protocol, a result
# object, a tuple, a list form or a call form other than the plain one keeps its generated method.

#: (Go name, Go positional arguments) -> the mixin of a FIT / PARTIAL_FIT that answers nothing (method_go's fit branch)
FIT_MIXINS = {("PartialFit", ("x",)): "partialFitX", ("PartialFit", ("x", "y")): "partialFitXY"}
#: (Go name, arguments) -> the generic mixin of a FIT with a fit_output (method_go's FIT branch), over the answer type
FIT_OUTPUT_MIXINS = {("FitTransform", ("x",)): "fitTransformerX", ("FitTransform", ("x", "y")): "fitTransformerXY",
                     ("FitPredict", ("x",)): "fitPredictorX", ("FitPredict", ("x", "y")): "fitPredictorXY"}
#: (Go name, arguments) -> the mixin of a scalar method (method_go's scalar branch)
SCORE_MIXINS = {("Score", ("x",)): "scorerX", ("Score", ("x", "y")): "scorerXY"}
#: Go name -> the generic mixin of a rows method on X alone (method_go's last branch), over the answer type
ROWS_MIXINS = {"Predict": "predictor", "PredictProba": "probaPredictor", "PredictLogProba": "logProbaPredictor",
               "DecisionFunction": "decider", "Transform": "transformer", "InverseTransform": "inverseTransformer",
               "ScoreSamples": "sampleScorer"}
#: (accessor Go name, attribute, form) -> the generic mixin of a shared fitted attribute, over its element type; form:
#: "scalar" attributeScalar, "vector" attributeVector, "matrix" attributeAs
ACCESSOR_MIXINS = {("NFeaturesIn", "n_features_in_", "scalar"): "nFeaturesInScalar",
                   ("NIter", "n_iter_", "scalar"): "nIterScalar", ("NIter", "n_iter_", "vector"): "nIterVector",
                   ("Coef", "coef_", "vector"): "coefVector", ("Coef", "coef_", "matrix"): "coefMatrix",
                   ("Intercept", "intercept_", "scalar"): "interceptScalar",
                   ("Intercept", "intercept_", "vector"): "interceptVector",
                   ("Labels", "labels_", "vector"): "labelsVector",
                   ("Components", "components_", "matrix"): "componentsMatrix",
                   ("Alpha", "alpha_", "scalar"): "alphaScalar", ("Mean", "mean_", "vector"): "meanVector",
                   ("NOutputs", "n_outputs_", "scalar"): "nOutputsScalar",
                   ("NSamples", "n_samples_", "scalar"): "nSamplesScalar",
                   ("NComponents", "n_components_", "scalar"): "nComponentsScalar",
                   ("NClasses", "n_classes_", "scalar"): "nClassesScalar"}
#: the accessor mixins of no element type: (Go name, the expression accessor_parts gives) -> mixin
ACCESSOR_PLAIN_MIXINS = {("Classes", 'modelOf(e).Attribute("classes_")'): "classesAttr",
                         ("FitLoop", 'attributeNested(modelOf(e), "fit_loop_")'): "fitLoopAttr"}
#: every mixin type of runtime_mixins.go (RUNTIME_NAMES)
MIXIN_NAMES = ({"cloner", "namer"} | set(FIT_MIXINS.values()) | set(FIT_OUTPUT_MIXINS.values())
               | set(SCORE_MIXINS.values()) | set(ROWS_MIXINS.values()) | set(ACCESSOR_MIXINS.values())
               | set(ACCESSOR_PLAIN_MIXINS.values()))
RUNTIME_NAMES |= MIXIN_NAMES


def sequence_go(e, t):
    """lane w664a (the manifest's "sequence_of", plan `sequence_of`: Sequential.layers): Python's len(model) and
    model[i] in Go's protocol idiom (PROTOCOL_NAMES: len -> Len, getitem -> At), over that method's answer: the core's
    list, the RESULT's root, which the one nested reader answers as ONE Output named "" holding its Items
    (resultOutputs). Len counts them, At(i) answers item i (from 0) as the core nested it (a layer's tuple, an Output).
    Each is one call of the method, as Python's len(model) is; nothing is counted or built here. Every other class: no
    line."""
    seq = e.get("sequence_of")
    m = next((m for m in e["offered_methods"] if m["name"] == seq and not m.get("protocol")
              and m["call_form"] != "admit" and not self_answer(m)), None) if seq else None
    if m is None:
        return []
    if any(x.get("protocol") in ("len", "getitem") or go_method_name(x) in ("Len", "At")
           for x in e["offered_methods"]):
        raise ValueError("go_template: %s states sequence_of %s and a len / getitem protocol method (or a method Len / "
                         "At): both would be its Len / At" % (e["name"], seq))
    get = go_method_name(m)
    return ["// Len is Python's len(model): the number of items %s answers (the core's list)." % get,
            "func (e *%s) Len(opts ...CallOption) (int, error) {" % t,
            "\to, err := e.%s(opts...)" % get,
            "\tif err != nil {", "\t\treturn 0, err", "\t}",
            "\treturn len(o.Items(\"\")), nil",
            "}", "",
            "// At is Python's model[i]: item i (from 0) of %s's answer, as the core nests it (a layer's tuple)." % get,
            "func (e *%s) At(i int, opts ...CallOption) (Output, error) {" % t,
            "\to, err := e.%s(opts...)" % get,
            "\tif err != nil {", "\t\treturn Output{}, err", "\t}",
            "\titems := o.Items(\"\")",
            "\tif i < 0 || i >= len(items) {",
            "\t\treturn Output{}, newError(\"IndexError\", \"index out of range\")",
            "\t}",
            "\treturn items[i], nil",
            "}", ""]


def method_mixin(m):
    """The mixin field type of an offered method (runtime_mixins.go: `predictor[*Matrix[int32]]`, `fitXY`), or None
    when the method keeps its generated form. The branch is method_go's own, in its order; the answer type is the one
    method_go would write."""
    if m.get("protocol") or m.get("result_object") or m.get("hidden") or tuple_outputs(m) is not None:
        return None
    if m.get("label_sets"):
        return None  # lane thin8-g1: y the samples' label sets, a form of its own (method_go)
    if m.get("x_rank4") or m.get("fit_keywords_of") or m.get("go_taken"):
        return None  # a doc of its own (method_forms_doc), kept on its method
    if m.get("python_name") and m["python_name"] != m["name"]:
        return None
    go = go_method_name(m)
    args = tuple(go_positional(m))
    o = m["output"]
    if self_answer(m) or (o["form"] == "scalar" and m["op"] != "SCORE"):
        return None  # lane go-api: a form of its own (self_method_go; method_go's dynamic scalar)
    if m["op"] == "NAMES":
        return "namer" if go == "GetFeatureNamesOut" else None
    if m["call_form"] in ("result", "admit"):
        return None
    if m["op"] in ("FIT", "PARTIAL_FIT") and not m.get("fit_output"):
        return FIT_MIXINS.get((go, args))
    if m["op"] == "FIT":
        base = FIT_OUTPUT_MIXINS.get((go, args))
        return "%s[%s]" % (base, fit_output_type(m, o)) if base else None
    if o["form"] == "scalar":
        return SCORE_MIXINS.get((go, args))
    base = ROWS_MIXINS.get(go)
    if base is None or args != ("x",) or plan.list_form(m):
        return None
    rt = return_type(o)
    if (m.get("sparse") or {}).get("output") in ("same", "csr") or m["output_dtype_from_block"]:
        rt = "Array"
    return "%s[%s]" % (base, rt)


_ACCESSOR_FORMS = {"attributeScalar": "scalar", "attributeVector": "vector", "attributeAs": "matrix"}
# (lane go-mixins: the read is through modelOf(e) since adapters-b-owed; this still matched e.base(), so no accessor
# took its mixin and estimators_generated.go grew by ~1,900 lines of per-type accessors)
_ACCESSOR_EXPR = re.compile(r'^(attributeScalar|attributeVector|attributeAs)\[(\w+)\]\(modelOf\(e\), "(\w+)"\)$')


def accessor_mixin(a):
    """The mixin field type of a fitted attribute's accessor (runtime_mixins.go: `nFeaturesInScalar[int64]`), or None
    when it keeps its generated form: the same Go name, attribute and read as the mixin's."""
    if a.get("compose_given") or a.get("go_name"):
        return None  # (lane left-rust: a step-2 name is no mixin's)
    try:
        _ret, expr, _tail = accessor_parts(a, None)
    except (KeyError, TypeError, ValueError):
        return None
    go = accessor_name(a)
    plain = ACCESSOR_PLAIN_MIXINS.get((go, expr))
    if plain:
        return plain
    found = _ACCESSOR_EXPR.match(expr)
    if found is None or found.group(3) != a["name"]:
        return None
    base = ACCESSOR_MIXINS.get((go, a["name"], _ACCESSOR_FORMS[found.group(1)]))
    return "%s[%s]" % (base, found.group(2)) if base else None


def estimator_go(names, e):
    """The Go of one offered estimator, and its info variable."""
    t = names.take(type_name(e["name"]), "estimator %s" % e["name"])
    names.current = "type:%s.New" % t  # one wrapper, one argument scope (New<T>)
    if not t[0].isupper():
        raise ValueError("go_template: estimator %s does not start with a capital letter: add a naming rule" % t)
    lc = lower_first(t)
    info = names.take(lc + "Info", "estimator %s (its data)" % t)
    new = names.take("New" + t, "estimator %s (its constructor)" % t)
    renamed = [] if t == e["name"] else ["//", "// " + naming.renamed_doc(e["name"], t)]
    # lane g1-size2 (as Rust's thin4-g1 D4): THE TABLE X said once for the type (its mixin methods carry no doc of
    # their own)
    table = [go_method_name(m) for m in e["offered_methods"] if m.get("x_table")]
    table_doc = (["//", "// The X of %s may be a *Table (Numbers, Texts, Categorical columns; MOJOLEARN_X_TABLE): its "
                  "columns are lent for the call." % ", ".join(table)] if table else [])
    # the struct and its bind are written last (`head`), once every mixin is known: lane g1-size2, the struct embeds
    # *Model, cloner (Clone) and one mixin per shared method or accessor (runtime_mixins.go)
    # (lane mrun-g1: the "Make it with" paragraph is finished at the end, with the constructor's, Restore's and the
    # loads' doc, `ctor_doc`, and the keyword tables of the mixin methods: each said once, for the type)
    head = ["// %s is %s" % (t, sentence(e["doc"]))] + renamed + ["//"]
    mixin_tables = []
    mixins = [("cloner[%s]" % t, "cloner[%s]{m}" % t)]
    mixin_vars = []
    out = []
    # a required param_grid (ParameterGrid, ParameterSampler) is a []Grid field, entry by entry, never one positional
    # value; the core refuses it when none is given
    required = [p for p in e["params"] if p.get("required")
                and p.get("reading") not in ("param_grid", "named_arrays", "held_arrays")]
    # lane go-api (THE TYPED PARAMETER STRUCT, brief go-typed): every other parameter is a field of <T>Params (its Go
    # type, its core name in the tag, its doc and default in the trailing comment, once), the struct read once per type
    # by the runtime (paramsOf); a required one stays New's typed positional argument (the compiler checks it is
    # given). The struct is declared beside the type (`type_decls`, no blank line between type declarations). (Deleted:
    # lane thin6-g1's `var <T>Params = ParamTable{...}` rows.)
    struct = t + "Params"
    type_decls = params_struct(names, struct, "estimator %s" % t, [p for p in e["params"] if p not in required])
    has_struct = bool(type_decls)
    if has_struct:
        params_doc = ("%s; its parameters are the fields of %s (Some(v) gives one, NoneOf[T]() gives None; a field left "
                      "out is not sent and takes the core's default; a misspelled field or a value of the wrong type "
                      "does not compile), and Set(name, v) gives one by name (SetParams takes Set too)" % (new, struct))
    else:
        params_doc = "%s; it has no parameter struct (With or Set gives a keyword by name)" % new
    make_doc = ("// Make it with %s. Its family has kernels for the devices %s and the numeric modes %s; a program runs "
                "on the column of the core library it is linked with (see Column)." % (
                    params_doc, ", ".join(e.get("devices", [])), ", ".join(e.get("modes", []))))
    # every Go argument a constructor of the type may take beside its own: never one of these (go_arg's `fixed`)
    ctor_fixed = {"opts", "data", "params", "p", "more"}
    formals, sends, args = [], [], []
    # lane adapt2 (nn2b2 W1, plan "held"): the arrays the model keeps (the caller's slices, stepped in place), New's
    # first argument, bound once through the hidden delivering method
    held = []
    for h in e["held"]:
        arg = go_arg(h["param"], names, ctor_fixed)
        formals.append("%s []Array" % arg)
        args.append(arg)
        held.append((arg, lc + pascal(h["method"]) + "Method"))
    construct_fit = e.get("construct_fit")
    fit_var = None
    if construct_fit is not None:
        # ABI 11 (sigspec T1, "construct_input": "data"): Python's constructor takes the data and fits; so does New
        # (lane wire-gen: any construct_input name, BatchFeed's batches: a fit that declares "arrays" takes it as its
        # array block, every other fit as X; the Go argument stays `data`)
        formals.append("data Array")
        args.append("data")
        fit_var = names.take(lc + "ConstructFitMethod", "estimator %s (its constructing fit)" % t)
    construct_with = None
    if e.get("construct_with"):
        # nn3 (construct_with): made by name, then the named method takes the named_arrays param as its array block
        cw = next((m for m in e["methods"] if m["name"] == e["construct_with"]), None)
        na = next((p for p in e["params"] if p.get("reading") == "named_arrays"), None)
        if cw is None or na is None:
            raise ValueError("construct_with %s names no method / no named_arrays parameter" % e["construct_with"])
        arg = go_arg(na["name"], names, ctor_fixed)
        formals.append("%s map[string]Array" % arg)
        args.append(arg)
        construct_with = (cw, arg, names.take(lc + "ConstructWithMethod", "estimator %s (construct_with)" % t))
    for p in required:
        # the argument rule (go_arg): never opts, p, more, the constructing fit's data or an argument named before it
        formal, send = positional_param(p, names, ctor_fixed | {a.rstrip(".") for a in args})
        formals.append(formal)
        sends.append(send)
        name = formal.split(" ")[0]
        args.append(name + "..." if formal.split(" ", 1)[1].startswith("[]") else name)
    if not held and construct_fit is None and construct_with is None:
        # the forms test's typed construction (forms_typed_go): New's name, its required arguments' Go types in order,
        # its parameter struct and each field's name and Go type by core name
        FORMS["estimators"][e["name"]] = {
            "new": new, "struct": struct if has_struct else None,
            "required": [(p["name"], param_fields(p)[0][1]) for p in required],
            "fields": {core: (field, gotype) for field, gotype, core, opt, _d in
                       struct_fields([p for p in e["params"] if p not in required]) if not opt}}
    if len({a.rstrip(".") for a in args} | {"p", "more"}) != len(args) + 2:
        raise ValueError("go_template: estimator %s: two constructor arguments of one Go name (%s): add a naming rule"
                         % (t, ", ".join(args)))
    kwargs = (" Any other keyword Python's **kwargs takes (an alias name) is given with Set or With too."
              if e.get("kwargs") else "")
    # lane mrun-g1 (size): a constructor without required arguments, Restore and the loads are ONE generic
    # instantiation each (`var NewT = newOf[T, TParams](tInfo)`, runtime_params.go; a class of no parameter struct
    # newPlainOf[T]), consecutive, documented once in the type's doc (`ctor_doc`); a constructor with required or array
    # arguments stays a func with its own doc
    simple = construct_fit is None and construct_with is None and not held
    ctor_vars, ctor_doc = [], ""
    if IN_SESSION and not any(m["calls_functions"] for m in e["methods"]):
        # lane w897: the class made in a session (runtime_session.go): its New's settings, one line a class; a required
        # setting goes by name (Set), as every one New takes as an argument of its own does here
        made = names.take(t + "In", "estimator %s (made in a session)" % t)
        out.append("// %s makes a %s in a Session: an estimator whose methods take and answer its tensors (SessionEstimator)." % (
            made, t))
        out += ["var %s = %s(%s)" % (made, "makeOf[%s]" % struct if has_struct else "makePlainOf", go_str(e["name"])), ""]
        FORMS_IN[e["name"]] = made
    if simple and not sends:
        ctor_vars.append("var %s = newOf[%s, %s](%s)" % (new, t, struct, info) if has_struct
                         else "var %s = newPlainOf[%s](%s)" % (new, t, info))
        ctor_doc = (" %s checks the parameters given now, where the Python constructor does, and at Fit the others, "
                    "with the Python class's words (an *Error).%s" % (new, kwargs))
        vp = e.get("varargs_param")
        if vp is not None and has_struct:
            # lane w664 (the manifest's class-level "varargs", plan `varargs_param`: Sequential's layers): New<T>Of(p,
            # items...), Python's Sequential(*layers): the items as Go's variadic models, sent as the ONE estimator list
            # p's field sends (runtime_params.go newItemsOf: the same C call); every other class: no line
            of = names.take(new + "Of", "estimator %s (its constructor of %s as arguments)" % (t, vp["name"]))
            ctor_vars.append("var %s = newItemsOf[%s, %s](%s, %s)" % (of, t, struct, info, go_str(vp["name"])))
            if e["name"] in FORMS["estimators"]:
                # (the forms test's varargs check, forms_typed_go)
                FORMS["estimators"][e["name"]]["of"] = (of, vp["name"])
            # (lane w664a: a Go constructor answers a value and an error, so each item is made first, its error
            # checked, and the package has no Must helper: the doc says so plainly, no second error convention)
            ctor_doc += (" %s(p, items...) gives %s as the arguments themselves (Python's %s(*%s)): one list, as p's "
                         "field sends it (leave that field unset; both given are refused); they are declarations the "
                         "core copies at construction. Each item is made first by its own New, its error checked "
                         "(a Go constructor answers a value and an error)." % (of, vp["name"], e["name"], vp["name"]))
    elif construct_fit is not None:
        out.append("// %s makes a %s of data and fits it, as the Python constructor does, from the parameters given "
                   "(the core's checks and words, an *Error).%s" % (new, t, kwargs))
    else:
        out.append("// %s makes a %s from the parameters given. The core checks them now, where the Python "
                   "constructor does, and at Fit the others, with the Python class's words (an *Error).%s" % (
                       new, t, kwargs))
    # lane go-api: the parameter struct p (a class of none: no p), then the options given by name (Set, With, a
    # **kwargs class's alias names: by the struct's field of that name, else by their Go type)
    tail = (["p %s" % struct] if has_struct else []) + ["more ...Option"]
    tail_args = (["p"] if has_struct else []) + ["more..."]
    # the struct's fields given, then the options by name, read once (givenOptions; a class of no struct: by Go type)
    given = "givenOptions(p, more)" if has_struct else "paramOptions(nil, more)"
    signature = "func %s(%s) (*%s, error) {" % (new, ", ".join(formals + tail), t)
    if simple and not ctor_vars:
        # thin5-g1 (D3): the plain construction is the runtime's newFrom (the struct, then the options by name, then
        # newModel), one call: the required arguments' options first
        if has_struct:
            out.append("%s return newFrom[%s](%s, []Option{%s}, p, more) }" % (signature, t, info, ", ".join(sends)))
        else:
            out.append("%s return newPlain[%s](%s, []Option{%s}, more) }" % (signature, t, info, ", ".join(sends)))
        out.append("")
    elif not simple:
        out.append(signature)
    # the locals end in "_" (the argument rule, go_arg): a required parameter m or err is an argument of its own name.
    # ABI 14 (lane adapters2; core-state row 28): ONE C call makes the state, hands its array block to the methods the
    # schema delivers it to and runs the constructing fit (newModelBlock: mojolearn_estimator_new_with_block). (Deleted:
    # the constructing fit, construct_with's array call and bindHeld's bind call, each a second C call.)
    # the parameters given, read once (givenOptions), after the required arguments
    if not simple:
        out += ["\to_, err_ := %s" % given, "\tif err_ != nil {", "\t\treturn nil, err_", "\t}"]
    opts_expr = "append([]Option{%s}, o_...)" % ", ".join(sends) if sends else "o_"
    if not simple:
        # (a construction with an array block, a constructing fit or held arrays: newModelBlock, written out)
        block_keys, block_arrays, x_expr = "nil", "nil", "nil"
        if construct_fit is not None and construct_fit.get("arrays"):
            block_keys = "[]string{%s}" % go_str(construct_fit["arrays"][0]["name"])
            block_arrays = "[]Array{data}"
        elif construct_fit is not None:
            x_expr = "data"
        if construct_with is not None:
            out.append("\tarrs_, keys_ := namedArrays(%s)" % construct_with[1])
            block_keys, block_arrays = "keys_", "arrs_"
        for arg, _var in held:
            block_keys, block_arrays = "nil", arg
        out.append("\tm_, err_ := newModelBlock(%s, %s, %s, %s, %s)" % (go_str(e["name"]), opts_expr, block_keys,
                                                                        block_arrays, x_expr))
        out.append("\tif err_ != nil {")
        out.append("\t\treturn nil, err_")
        out.append("\t}")
        for arg, _var in held:
            out.append("\tm_.held = %s" % arg)
        out.append("\treturn wrapped[%s](%s, m_, nil)" % (t, info))
        out.append("}")
        out.append("")
    for d in e["dict_delivered"]:
        p, dm = {"name": d["param"]}, {"name": d["method"]}
        # lane adapt2 (lm2b GEN 3): the value's dict form (named arrays). adapters3 (wire6 W6-4): ONE call: the arrays
        # as the construction's block, which mojolearn_estimator_new_with_block delivers to the "delivered_by" method
        # itself; lane adapters-thin (row 35): sent as given, the named block alone (the counts are the core's;
        # deleted: namedCounts' DICT)
        nn = names.take("New" + t + "Named" + pascal(p["name"]), "estimator %s (its %s given as named arrays)" % (
            t, p["name"]))
        names.current = "type:%s.%s" % (t, nn)  # one wrapper, one argument scope
        others = [x for x in required if x["name"] != p["name"]]
        nformals, nsends = ["named map[string]Array"], []
        for x in others:
            formal, send = positional_param(x, names, ctor_fixed | {"named"})
            nformals.append(formal)
            nsends.append(send)
        out.append("// %s makes a %s with %s given as named arrays (Python's dict form), delivered to %s in the "
                   "same construction call; the core checks both, in Python's words." % (nn, t, p["name"], dm["name"]))
        out += ["func %s(%s) (*%s, error) {" % (nn, ", ".join(nformals + tail), t),
                "\to_, err_ := %s" % given, "\tif err_ != nil {", "\t\treturn nil, err_", "\t}",
                "\tarrs_, keys_ := namedArrays(named)",
                "\tm_, err_ := newModelBlock(%s, %s, keys_, arrs_, nil)" % (
                    go_str(e["name"]), ("append([]Option{%s}, o_...)" % ", ".join(nsends)) if nsends else "o_"),
                "\tif err_ != nil {", "\t\treturn nil, err_", "\t}",
                "\treturn wrapped[%s](%s, m_, nil)" % (t, info), "}", ""]
    if construct_fit is not None:
        # (the class's fit as estimatorInfo.fit: the conformance runner's; the constructor runs it in its one call)
        out.append(method_info(fit_var, construct_fit))
        out.append("")
    if e.get("python_def") and pascal(e["python_def"]) == t:
        # lane left-rust: the class IS Python's function (the core's make_scorer, Go's type MakeScorer): its Pascal is
        # the type's own name, so the type's New is the function (was LEFT: the alias met the type)
        out.append("// %s is Python's %s(...): %s." % (t, e["python_def"], new))
        out.append("")
    elif e.get("python_def"):
        # ABI 11 (f8 R2-F8b): Python makes it with a module-level function (make_scorer): that name, the same call
        alias = names.take(pascal(e["python_def"]), "estimator %s (its Python function %s)" % (t, e["python_def"]))
        out.append("// %s is Python's %s(...): %s." % (alias, e["python_def"], new))
        out.append("func %s(%s) (*%s, error) { return %s(%s) }" % (
            alias, ", ".join(formals + tail), t, new, ", ".join(args + tail_args)))
        out.append("")
    restore = names.take("Restore" + t, "estimator %s (its restore)" % t)
    ctor_vars.append("var %s = restoreOf[%s](%s)" % (restore, t, info))
    ctor_doc += (" %s makes it again from what ToSavedState kept (a SavedState): made from the same options, every fitted "
                 "block imported, its class labels given back; it then predicts, scores and digests as the saved one "
                 "did." % restore)
    # ABI 10: the model file (mojolearn_model_load: the Python package's save format) and scikit-learn's clone; ABI 11:
    # only for a class the model file serves (manifest "model_file", true when the key is absent: an older manifest)
    if e["model_file"] is not False:
        fmt_tag = (" Its file format is %s." % go_str(e["model_format"]).strip('"')) if e.get("model_format") else ""
        load = names.take("Load" + t, "estimator %s (its load)" % t)
        load_file = names.take("Load" + t + "File", "estimator %s (its load from a file)" % t)
        ctor_vars += ["var %s = loadOf[%s](%s)" % (load, t, info), "var %s = loadFileOf[%s](%s)" % (load_file, t, info)]
        ctor_doc += (" %s makes a fitted one from a model file's bytes (MarshalBinary, or the Python package's save) and "
                     "%s from the model file at path (WriteFile): the core reads and checks the file, its "
                     "hyperparameters included; a file of another class is refused in words.%s" % (
                         load, load_file, fmt_tag))
    else:
        ctor_doc += (" The model file does not serve %s (no Load%s): its MarshalBinary and WriteFile are refused in the "
                     "core's words." % (t, t))
    # (one line each, consecutive: gofmt needs no blank line between single-line var declarations without docs)
    out += ctor_vars + [""]
    # (lane g1-size2: Clone is the runtime's cloner mixin, SetParams the embedded Model's, by the class's parameter
    # struct, info.params: deleted here, five lines each per estimator)
    attrs = {a["name"]: a for a in e["attributes"]}
    attrs.update({a["name"]: a for a in e["go_attributes"]})  # (lane left-rust: an accessor's step-2 name, go_offered)
    offered_attrs = {a["name"] for a in e["go_attributes"] if not a["compose_given"]}
    method_vars = []
    for m in e["offered_methods"]:
        var = names.take(lc + pascal(m["name"]) + "Method", "estimator %s method %s (its data)" % (t, m["name"]))
        method_vars.append((m, var))
        # (lane left-rust: a method the naming rule's step 2 named keys its tables by that name: Conv2dForwardTensor)
        prefix = t + (go_method_name(m) if m.get("go_name") else pascal(m["public"]))
        owner = "estimator %s method %s" % (t, m["name"])
        # lane go-api (THE TYPED PARAMETER STRUCT, brief go-typed): the method's keywords are ONE struct
        # <T><Method>Args (declared beside the type, `type_decls`), given with Args(s) (Arg(name, v) by name) and read
        # by the runtime's splitCall through methodInfo.args; a keyword the Go method takes as a positional argument
        # (an admit method's or a self method's required ones, positional_params) is no field of it. (Deleted: lane
        # thin6-g1's keyword table <T><Method>Keywords.)
        keyed = [p for p in m.get("params", []) if param_fields(p, True)]
        call_made = {p["name"] for p in keyed}
        # (2026-12-17) every required keyword is typed (a positional argument or an Args field): never left out
        plan.check_required_given(LANG, owner, m.get("params"), call_made)
        own_form = m["call_form"] == "admit" or self_answer(m)
        positional_names = {p["name"] for p in positional_params(m, call_made)} if own_form else set()
        args_name = prefix + "Args"
        if args_name in names.seen:
            args_name = prefix + "MethodArgs"
        args_struct = params_struct(names, args_name, owner, [p for p in keyed if p["name"] not in positional_names],
                                    keyword=True)
        keywords = args_name if args_struct else None
        type_decls += args_struct
        input_lines, input_made = keyword_input_funcs(names, prefix, owner, m)
        it = m.get("iterated")
        lazy = (it if isinstance(it, dict) and it.get("window") and it.get("total")
                and {it["window"], it["total"]} <= {x["name"] for x in e["offered_methods"]} else None)
        mixin = method_mixin(m) if lazy is None else None
        # audit go-api: the arrays a method takes by name (IVFIndex.search's filter, Sequential.predict's graph,
        # UMAP.fit_transform's graph), each given as KeywordArrays and sent in the call's array block on every path
        # (runtime.go blockOf in call / score / callKeep / callList, fit's dynamic call): named in the docs
        by_name = ["KeywordArrays(%s, a)" % go_str(a["name"]) for a in m.get("arrays") or []
                   if not (a.get("held") or a.get("held_by"))]
        if mixin is not None:
            # lane g1-size2: the method is its mixin's (runtime_mixins.go), bound to this method's data: its data
            # variable (with the other mixins' data, consecutive) and its keyword struct stay; no method is written
            mixins.append((mixin, "%s{m, %s}" % (mixin, var)))
            mixin_vars.append(method_info(var, m, keywords))
            if keywords:
                mixin_tables.append("%s's %s" % (go_method_name(m), keywords))
            if by_name:
                mixin_tables.append("%s's arrays by name %s" % (go_method_name(m), ", ".join(by_name)))
            out += input_lines
            continue
        call_options = ((["Args(%s{...}), or Arg(name, v) by name" % keywords] if keywords else []) + input_made
                        + (by_name if m["call_form"] != "admit" and not self_answer(m) else []))
        if self_answer(m):
            # lane go-api: a method of form self (self_method_go); its data with the mixins' (consecutive vars)
            mixin_vars.append(method_info(var, m, keywords))
            names.current = "type:%s.%s" % (t, go_method_name(m))  # one wrapper, one argument scope
            pa = m.get("python_answer") if isinstance(m.get("python_answer"), dict) else {}
            answer = None
            if pa.get("form") == "attribute" and pa.get("values") in offered_attrs:
                ret, expr, _tail = accessor_parts(attrs[pa["values"]], attrs)
                answer = (pa["values"], ret, expr)
            out += self_method_go(names, t, m, var, call_made, call_options[:1] if keywords else [], answer)
            out += input_lines
            continue
        out.append(method_info(var, m, keywords))
        out.append("")
        record = None
        if m.get("result_object"):
            # ABI 11 (STL fit's DecomposeResult): Python returns this object of the fitted state's attributes
            ro = m["result_object"]
            fields = [(pascal(x), ("attr", x)) for x in ro.get("attributes", [])]
            record = record_struct(names, out, t, ro.get("class") or "Result", fields, attrs, offered_attrs,
                                   answer=m["op"] == "FIT")
        if m["call_form"] == "admit":
            names.current = "type:%s.%s" % (t, go_method_name(m))  # one wrapper, one argument scope
            out += admit_method_go(names, t, m, var, call_made, call_options[:1] if keywords else [])
        elif lazy is not None:
            # lane adapters-thin (leftover, manifest "iterated": LeavePOut.split over split_window): the whole-answer
            # method unexported (<name>All), the exported one Python's generator as Go walks it (*Windows: Next())
            go = go_method_name(m)
            hidden = method_go(t, m, var, call_options, record)
            private = go[0].lower() + go[1:] + "All"
            out += [x.replace(" %s(" % go, " %s(" % private, 1).replace("// %s " % go, "// %s " % private, 1)
                    for x in hidden]
            window_var = lc + pascal(lazy["window"]) + "Method"
            total_var = lc + pascal(lazy["total"]) + "Method"
            total_m = next(x for x in e["offered_methods"] if x["name"] == lazy["total"])
            count = ((total_m.get("outputs") or [{}])[0]).get("name") or total_m["name"]
            out += ["// %s returns the Python method %s lazily: a *Windows whose Next answers one window of at most %d "
                    "splits read from the core at a time (%s), each item one (train, test) split." % (
                        go, m["name"], int(lazy.get("chunk") or 1), lazy["window"]),
                    "func (e *%s) %s(x Array, opts ...CallOption) (*Windows, error) {" % (t, go),
                    "\tn, err := modelOf(e).callResult(%s, x, nil, opts)" % total_var,
                    "\tif err != nil {", "\t\treturn nil, err", "\t}",
                    "\treturn newWindows(func(start, count int64) (Outputs, error) {",
                    "\t\tw := append(append([]CallOption{}, opts...), Keyword(\"start\", Int(start)), "
                    "Keyword(\"count\", Int(count)))",
                    "\t\treturn modelOf(e).callResult(%s, x, nil, w)" % window_var,
                    "\t}, countOf(n, %s), %d), nil" % (go_str(count), int(lazy.get("chunk") or 1)),
                    "}", ""]
        else:
            out += method_go(t, m, var, call_options, record)
        out += input_lines
    out += sequence_go(e, t)
    for a in e["go_attributes"]:
        compose = None
        if a["compose_given"]:
            c = a["compose"]
            # audit adopt-go-cpp (core-forms B1): ONE Present of the attribute, each field the answer's Output of its
            # Python key (the core writes the composed object's fields and settings by those keys); was one accessor
            # read per field and one Param per setting
            fields = ([(pascal(k), ("present", k)) for k, _v in c["fields"]] +
                      [(pascal(k), ("present", k)) for k, _v in c["params"]])
            compose = record_struct(names, out, t, c["class"] or pascal(a["name"]), fields, attrs, offered_attrs,
                                    present=a["name"])
        if a.get("sparse_form"):
            # audit w1107a: coef_ after Sparsify, read nested as a CSR container attribute is (Output.Sparse)
            go = go_name(pascal(plan.sparse_accessor(a["name"])), "attribute")
            out += ["// %s returns %s" % (go, plan.SPARSE_FORM_DOC % a["name"]),
                    "func (e *%s) %s() (Output, error) { return attributeNested(modelOf(e), %s) }" % (
                        t, go, go_str(a["name"])), ""]
        mixin = accessor_mixin(a) if compose is None else None
        if mixin is not None:
            # lane g1-size2: a shared fitted attribute is its mixin's accessor (runtime_mixins.go)
            mixins.append((mixin, "%s{m}" % mixin))
            continue
        out += accessor_go(t, a, compose)
    if mixin_vars:
        # the mixin methods' data, consecutive (gofmt: single-line var declarations need no blank line between them)
        out += mixin_vars + [""]
    fit = next((var for m, var in method_vars if m["name"] == "fit"), fit_var)
    # lane del-g1 (core12): no "closed" words here: Model.live asks mojolearn_estimator_closed_text
    # (lane go-api: params is the parameter struct's packed form, read once per type; none for a class of no struct)
    out.append("var %s = &estimatorInfo{name: %s, %swrap: wrapAs[%s], fit: %s, methods: []*methodInfo{%s}, "
               "attributes: []string{%s}}" % (
                   info, go_str(e["name"]), ("params: paramsOf[%s], " % struct) if has_struct else "", t,
                   fit or "nil", ", ".join(var for _, var in method_vars),
                   ", ".join(go_str(a["name"]) for a in e["attributes"])))
    out.append("")
    # lane g1-size2: the struct (the embedded *Model, then each mixin, one per line: gofmt's form of embedded fields)
    # and its bind (runtime_params.go `bound`: fills the struct from a model, one positional literal in the struct's
    # order; wrapped / wrapAs call it once per model made). (Deleted: base, five lines per estimator; the runtime's
    # promoted Model.base answers Estimator.) Lane go-api: the type's parameter struct and its methods' Args structs
    # follow it, each a type declaration with no doc of its own (gofmt puts no blank line between them; the type's
    # doc says what they are), then a blank line and bind.
    keyword_doc = (" Its methods' keywords are given with Args(s) (or Arg(name, v) by name): %s." % "; ".join(
        mixin_tables) if mixin_tables else "")
    head += [make_doc + ctor_doc + keyword_doc] + table_doc
    head += ["type %s struct {" % t, "\t*Model"] + ["\t%s" % f for f, _ in mixins] + ["}"] + type_decls + [""]
    head += ["func (e *%s) bind(m *Model) {" % t,
             "\t*e = %s{%s}" % (t, ", ".join(["m"] + [lit for _, lit in mixins])), "}", ""]
    return head + out, info


def record_struct(names, out, t, cls, fields, attrs, offered, answer=False, present=None):
    """The struct of a "result_object" / "compose" (record_go), declared once per class of one field list (names.records:
    another field list of the same class name takes the estimator's name in front), and its builder method on t,
    appended to `out` (answer: a fit's result object, its builder reading the fit's RESULT, core-forms B2). Returns
    (struct type, builder)."""
    key = tuple((f, k) for f, k in fields)
    have = names.records.get(cls)
    if have is not None and have[0] == key:
        struct = have[1]
        declare = False
    else:
        struct = names.take(cls if have is None else t + cls, "the result object %s of %s" % (cls, t))
        if have is None:
            names.records[cls] = (key, struct, t)
        declare = True
    builder = names.take(lower_first(t) + struct + "Of", "the reads of %s on %s" % (struct, t))
    # a builder is a method (e.<builder>): its name is the estimator's own, so it needs no package-wide name; taken
    # anyway so two records of one estimator never meet
    decl, body = record_go(names, t, struct, builder, fields, attrs, offered, answer, present)
    if declare:
        out.extend(decl)
    out.extend(body)
    return struct, builder


def header(source, what, left):
    lines = ["// Code generated by tools/ops/gen_adapters.py --lang go from %s; DO NOT EDIT." % source,
             "// SPDX-License-Identifier: Apache-2.0", "//", "// %s" % what,
             "// Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang go."]
    if left:
        lines.append("//")
        lines += plan.header_lines(left, "//")
    return lines + ["", "package mojolearn", ""]


#: lane w897: whether the manifest has a Session (set by estimators_go), and the class made in one by core name
IN_SESSION = []
FORMS_IN = {}
#: the members of the runtime's SessionEstimator a method's name must not take (such a method is Called by its name)
SESSION_ESTIMATOR_OWN = {"Call", "Attribute", "Model", "Class", "Tensor"}


def session_methods_go(estimators):
    """lane w897: the methods of the library's classes as methods of an estimator of a session, by their references' names,
    each the one call of that name (runtime_session.go SessionEstimator.Call)."""
    found = {}
    for e in estimators:
        for m in e["methods"]:
            if m.get("protocol") is None and not m["hidden"] and not m["calls_functions"]:
                found.setdefault(pascal(m["public"]), m["public"])
    out = []
    for name, public in sorted(found.items()):
        if name in SESSION_ESTIMATOR_OWN or not name[:1].isupper() or not name.isidentifier():
            continue
        out += ["// %s calls %s of the estimator's class, which the core says whether it has (Call)." % (name, public),
                "func (e *SessionEstimator) %s(args ...any) (Outputs, error) { return e.Call(%s, args...) }" % (
                    name, go_str(public)), ""]
    return out


def estimators_go(plans, names):
    estimators, left = go_offered(plans)
    IN_SESSION[:] = [True] if any(m["calls_functions"] for e in estimators for m in e["methods"]) else []
    FORMS_IN.clear()
    words = plans["words"]
    out = header("capi/mojolearn_api.json", "The estimators of the Go adapter and the data its runtime "
                 "(runtime.go) reads.", left)
    # (audit left-rust: the names rule above MODEL_HELPERS, stated in the generated file's header comment, before the
    # blank line, the package clause and the blank line that end it)
    out[-3:-3] = ["//"] + HEADER_NAMING
    out += ["// The C API version and the estimator schema the wrappers were made from: the runtime refuses a library",
            "// built from others.",
            "const abiVersion = %d" % words["abi_version"], "",
            "const schemaHash int64 = %d" % int(words["schema_hash"]), ""]
    stated = words["stated"]
    out += ["// The vendor words of the core's vendor codes (the manifest's vendor_codes).",
            "var vendorWords = map[int64]string{%s}" % ", ".join(
                "%d: %s" % (code, go_str(word)) for word, code in sorted(stated["vendor_codes"].items(),
                                                                         key=lambda kv: kv[1])), "",
            "// opKeepsState: the operations that change no state of the model they are called on (the manifest's",
            "// ops_keep_state; a switch, as cheap as the list of compares it replaced).",
            "func opKeepsState(op int64) bool {",
            "\tswitch op {",
            "\tcase %s:" % ", ".join(
                "%d" % c for c in sorted(stated["op_codes"][k] for k in stated["ops_keep_state"])),
            "\t\treturn true",
            "\t}",
            "\treturn false",
            "}", "",
            "// categoryName is a notice category's Python warning class (the manifest's notice_categories, read by",
            "// tools/ops/gen_member_schema.py from the core's own lines); \"Warning\" for a code it does not name.",
            "func categoryName(category int64) string {",
            "\tswitch category {"]
    for word, code in sorted(stated["notice_categories"].items(), key=lambda kv: kv[1]):
        out += ["\tcase %d:" % int(code), "\t\treturn %s" % go_str(word)]
    out += ["\t}", "\treturn \"Warning\"", "}", "",
            "// errorWord is the identifier an error's class word alone says (the manifest's error_identifiers); \"INTERNAL\" for",
            "// a word that says none.",
            "func errorWord(kind string) string {",
            "\tswitch kind {"]
    for kind, name in plan.error_kind_rows(stated):
        out += ["\tcase %s:" % go_str(kind), "\t\treturn %s" % go_str(name)]
    out += ["\t}", "\treturn \"INTERNAL\"", "}", ""]
    if words["package_version"]:
        version = names.take("PackageVersion", "the manifest's package_version")
        out += ["// %s is the Mojolearn version these wrappers were generated with (CoreVersion answers the loaded "
                "library's)." % version, "const %s = %s" % (version, go_str(words["package_version"])), ""]
    infos = []
    constructors = [e for e in estimators if e["constructs"]]
    estimators = [e for e in estimators if not e["constructs"]]
    for e in estimators:
        # lane FIX-TEMPLATES: an estimator Go cannot name or map is LEFT with its reason, never a raise
        try:
            lines, info = estimator_go(names, e)
        except (ValueError, KeyError, TypeError) as why:
            names.left_estimators.add(e["name"])
            names.records = {c: r for c, r in names.records.items() if r[2] != e["name"]}
            out += ["// LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
            continue
        out += lines
        infos.append(info)
        names.wrapped.append(e["name"])
    for e in constructors:
        # lane wire-gen (C56): "<Class>.<method>" is New<Class><Method>: the state made by the ENTRY's name (its own
        # params and checks), a state of <Class>
        cls, method = e["constructs"]
        names.current = "func:%s" % e["name"]
        if cls not in names.wrapped:
            out += ["// LEFT: %s: its class %s has no Go type in this file" % (e["name"], cls), ""]
            continue
        try:
            tcls = type_name(cls)
            new = names.take("New" + tcls + pascal(method), "constructor %s" % e["name"])
            # lane go-api (THE TYPED PARAMETER STRUCT): the entry's own parameters as the struct <Class><Method>Params
            # (its fields given, then Set by name), a required one New's typed positional argument
            required = [p for p in e["params"] if p.get("required") and param_fields(p)
                        and p.get("reading") != "param_grid"]
            struct = tcls + pascal(method) + "Params"
            decl = params_struct(names, struct, "constructor %s" % e["name"],
                                 [p for p in e["params"] if p not in required])
            formals, sends = [], []
            fixed = {"opts", "params", "p", "more"}
            for p in required:
                formal, send = positional_param(p, names, fixed)
                fixed.add(formal.split(" ")[0])
                formals.append(formal)
                sends.append(send)
        except (ValueError, KeyError, TypeError) as why:
            out += ["// LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
            continue
        start = "append([]Option{%s}, o_...)" % ", ".join(sends) if sends else "o_"
        out += ["// %s is Python's %s.%s(...): %s%s" % (new, cls, method, sentence(e.get("doc")),
                                                       (" Its parameters are the fields of %s." % struct) if decl else ""),
                "func %s(%s) (*%s, error) {" % (new, ", ".join(formals + (["p %s" % struct] if decl else [])
                                                               + ["more ...Option"]), tcls),
                "\to_, err_ := %s" % ("givenOptions(p, more)" if decl else "paramOptions(nil, more)"),
                "\tif err_ != nil {", "\t\treturn nil, err_", "\t}",
                "\tm_, err_ := newModel(%s, %s)" % (go_str(e["name"]), start),
                "\tif err_ != nil {", "\t\treturn nil, err_", "\t}",
                # (lane g1-size2: a model of the class, wrapped with its info and bound by its bind)
                "\treturn wrapped[%s](%sInfo, m_, nil)" % (tcls, lower_first(tcls)), "}", ""]
        out += decl + ([""] if decl else [])
    # (every estimator's info, wrap included: runtime.go estimatorWrapper indexes them by class once, ABI 11 decision
    # (m): Load, CloneEstimator and TypedEstimators wrap a state the core names by mojolearn_estimator_class. Deleted,
    # lane g1-size2: the generated estimatorWrapper switch, two lines per class.)
    out.append("// estimatorInfos lists every estimator of this file (the conformance tests and estimatorWrapper find "
               "them by name).")
    out += go_list("estimatorInfos", "*estimatorInfo", ["\t%s," % i for i in infos])
    if IN_SESSION:
        out += session_methods_go(estimators)
    return "\n".join(out).rstrip("\n") + "\n"


# ---- functions ----------------------------------------------------------------------------------------------------


def go_functions(plans):
    out, left = [], []
    for f in plans["functions"]:
        if f.get("c_pending"):
            left.append((f["path"], None, "C path: %s" % f["c_pending"]))
        else:
            out.append(f)
    return out, left


def go_rank(a):
    """The rank word of a function array (fnArray.rank): rank1or2, rankAsGiven ("[...]" any rank; [2, 3]: a Matrix as
    rows x cols, a Tensor of its own extents) or the manifest's rank."""
    rank_word = a["rank"]
    if rank_word == [1, 2]:
        return "rank1or2"
    if isinstance(rank_word, list) or rank_word == "any" or a.get("any_rank"):
        return "rankAsGiven"
    return str(int(rank_word))


def function_name(f):
    """Pascal(module) + Pascal(name); a scoped core name (Class.method) joins its parts (Pascal splits at the dot)."""
    return go_name(pascal(f["module"]) + pascal(f["name"]) if f.get("module") else pascal(f["name"]), "function")


def one_state_type(names, f):
    """audit w632a: the Go type a function returns when its one output is ONE new state (kind "state"): the generated
    type of its declared class (`*SingleCellData`, when estimators_go made it), else `Estimator`; None for any other
    function (it returns its Outputs)."""
    outs = f.get("outputs") or []
    if len(outs) != 1 or outs[0].get("kind") != "state" or outs[0].get("conditional"):
        return None
    cls = outs[0].get("kind_name")
    return "*%s" % type_name(cls) if cls and cls in names.wrapped else "Estimator"


def body_go(names, f):
    """A class's method body (plan.method_bodies): its data alone, which its class's row or method calls; no function of the
    package and no options (`objects_go` writes the class's own)."""
    var = names.take("fn" + function_name(f), "function %s (its data)" % f["path"])
    forms = function_forms(f)
    FORMS["vars"][f["path"]] = var
    return ["var %s = &function{path: %s%s}" % (var, go_str(f["path"]), ", forms: " + forms if forms else ""), ""], var


def function_go(names, f):
    go = names.take(function_name(f), "function %s" % f["path"])
    names.current = "func:%s" % f["path"]
    var = names.take("fn" + go, "function %s (its data)" % f["path"])
    FORMS["vars"][f["path"]] = var
    arrays = {a["name"]: a for a in f["arrays"]}
    order = [s["name"] for s in f["signature"] if s["array"]]
    # ABI 11: an array that is a C-only part of another (f3a N3 "part_of") is no argument: Python has none. lane
    # forms-a (parity-large-a W-b, the record sent as its parts): the whole argument is an Array or a Record (read_smiles'
    # outputs: RecordOf); a Record's fields go as the parts, the whole then absent (runtime_forms.go wholeOf / partOf)
    parts_of = {}
    for a in f["arrays"]:
        if a.get("part_of"):
            parts_of.setdefault(a["part_of"], []).append(a)
    order = [n for n in order if not arrays[n].get("part_of")]
    formals, steps, docs, plain = [], [], [], True
    pre = []
    for name in order:
        a = arrays[name]
        # the argument rule (go_arg): the local is arrays_, so train_test_split's `arrays` keeps its name
        arg = go_arg(name, names, {"opts"} | {x.split(" ")[0] for x in formals})
        if name in parts_of:
            plain = False
            whole = "whole%s_" % pascal(name)
            formals.append("%s any" % arg)
            pre += ["\t%s, err := wholeOf(%s, %s)" % (whole, arg, go_str(name)), "\tif err != nil {",
                    "\t\treturn nil, err", "\t}"]
            steps.append("\tarrays_ = append(arrays_, fnArray{%s, %s, %s})" % (go_str(name), whole, go_rank(a)))
            for part in parts_of[name]:
                steps.append("\tarrays_ = append(arrays_, fnArray{%s, partOf(%s, %s), %s})" % (
                    go_str(part["name"]), arg, go_str(part["name"]), go_rank(part)))
            docs.append("%s (an Array of %s, or a Record of its parts %s: read_smiles' outputs, RecordOf)" % (
                arg, "/".join(a.get("dtypes") or []), ", ".join(p["name"] for p in parts_of[name])))
            continue
        rank = go_rank(a)
        dtypes = "/".join(a.get("dtypes") or [])
        sparse = ", or a *CSR" if a.get("sparse") else ""
        if a.get("list") and a.get("named"):
            plain = False
            formals.append("%s []NamedArray" % arg)
            steps.append("\tarrays_ = appendNamed(arrays_, %s, %s, %s)" % (go_str(name), arg, rank))
            docs.append("%s (a named list: each item {Name, Array}, Name \"\" an unnamed item, %s)" % (arg, dtypes))
        elif a.get("or_array"):
            # lane w779 (griddata's xi): one array itself, or `Coordinates(x, y)`, the key once per array
            plain = False
            formals.append("%s Array" % arg)
            steps.append("\tarrays_ = appendList(arrays_, %s, pointsOf(%s), %s)" % (go_str(name), arg, rank))
            docs.append("%s (%s, or several as Coordinates(x, y))" % (arg, dtypes))
        elif a.get("list"):
            plain = False
            formals.append("%s []Array" % arg)
            steps.append("\tarrays_ = appendList(arrays_, %s, %s, %s)" % (go_str(name), arg, rank))
            docs.append("%s (a list of arrays, %s)" % (arg, dtypes))
        else:
            formals.append("%s Array" % arg)
            steps.append("\tarrays_ = append(arrays_, fnArray{%s, %s, %s})" % (go_str(name), arg, rank))
            docs.append("%s (%s%s%s)" % (arg, dtypes, sparse, ", nil: not given" if a.get("optional") else ""))
    args = [x.split(" ")[0] for x in formals]
    if len(set(args)) != len(args):
        raise ValueError("go_template: function %s has two arrays of one Go name (%s): add a naming rule" % (
            f["path"], ", ".join(args)))
    filled = f["tree_filled"]
    if filled:
        return filled_function_go(names, f, go, var, filled)
    options, made = option_funcs(names, go, "function %s" % f["path"], f["params"], "Option", "With")
    plan.check_required_given(LANG, "function %s" % f["path"], f["params"], set(made))  # (2026-12-17)
    # adapters4 (genfix4 G4-1): a list output is keyed on "list" / "per_item" only (plan `item_list_outputs`). (Deleted,
    # lane w630a: `byKey`, read_h5ad's one RESULT field per key; read_h5ad answers a SingleCellData now, task L7)
    lists = bool(f["item_list_outputs"])
    # (lane behind-c-a, E4: no `follows` word: mojolearn_function_call_form answers an output whose dtype follows an
    # input array's in it, matmul's product)
    forms = function_forms(f)
    words = ""
    if forms:
        # nested and sizes outputs (the core's: no dst; Items / Map), handles, states, presented once per call
        # (runtime_forms.go applyForms)
        words = ", forms: " + forms
    # (thin-g1 audit: no `lists` word: a list output is one nested Output the core answers, read like any other)
    out = ["var %s = &function{path: %s%s}" % (var, go_str(f["path"]), words), "",
           "// %s is %s: %s" % (go, f["path"], sentence(f["doc"]))]
    if docs:
        out.append("// Its arrays: %s." % "; ".join(docs))
    if made:
        out.append("// Its options: %s." % ", ".join(made.values()))
    # audit w632a (read_h5ad's adata, import_model's program, importers.onnx.read's graph): a function that answers ONE
    # new state returns the caller's model of the output's declared class (its generated type, *SingleCellData; else
    # the Estimator of its class), as Python returns it: `d, err := AdaptersH5adReadH5ad(...); d.Get(...)`. Made once
    # per call from the state the call answered (stateAs over Outputs.State): no data copied
    state_type = one_state_type(names, f)
    # lane w779 (plan.object_answers: make_interp_spline and its like): the object that holds the outputs, whose rules read
    # the options given (`objects_go` writes its row and its type)
    answer = OBJECT_ANSWERS.get(f["path"])
    if answer is not None:
        state_type = object_type(answer)
        out.append("// It returns the %s that holds its outputs (Array(\"c\"))." % state_type)
    elif state_type is not None:
        o = f["outputs"][0]
        out.append("// It returns the new %s %s (a model of its class, owned by the caller)." % (
            o.get("kind_name") or "model", o["name"]))
    else:
        # (lane last-g1, core11 "one_item_itself": one unnamed item given, the output is that array itself, not a list)
        out.append("// It returns the function's outputs by name: %s.%s" % (", ".join(
            "%s (%s%s)" % (o["name"], o["kind"], "; one unnamed array given: the array itself"
                           if o.get("one_item_itself") else "") for o in f["outputs"]),
            " A list output's items are Items(name)." if lists else ""))
    # (lane w846) the arrays' and the outputs' own texts, as a method's (`method_help_go`)
    for title, values in (("Arrays", f["arrays"]), ("Outputs", f["outputs"])):
        texts = [x for x in values if x.get("doc")]
        if texts:
            out += ["//", "// %s:" % title]
        for x in texts:  # driver-loop: over the function's arrays / outputs (generation time)
            out += comment_wrap("%s: %s" % (x["name"], sentence(x["doc"])), "//   - ", "//     ")
    formal_text = ", ".join(formals + ["opts ...Option"])
    out.append("func %s(%s) (%s, error) {" % (go, formal_text, state_type or "Outputs"))
    given = "opts"
    for p in f["params"]:
        if plan.own_language(p, LANG):
            given = "withOption(%s, With(%s, Str(%s)))" % (given, go_str(p["name"]), go_str(plan.own_language(p, LANG)))
    if not formals:
        call = "%s.call(nil, %s)" % (var, given)
    elif plain:
        call = "%s.call([]fnArray{%s}, %s)" % (var, ", ".join(
            s[len("\tarrays_ = append(arrays_, fnArray"):-1] for s in steps), given)
    else:
        out += pre
        out.append("\tarrays_ := make([]fnArray, 0, %d)" % len(steps))
        out += steps
        call = "%s.call(arrays_, %s)" % (var, given)
    if answer is not None:
        # (runtime_objects.go answeredCall: this same call, and the object of what it answers)
        out += ["\theld_, err_ := answeredCall(%s, %s)" % (object_row(answer), call.replace(".call(", ", ", 1)[:-1]),
                "\treturn %s{held_}, err_" % state_type]
    elif state_type is None:
        out.append("\treturn %s" % call)
    else:
        out += ["\tanswer_, err_ := %s" % call, "\tif err_ != nil {", "\t\treturn nil, err_", "\t}",
                "\treturn stateAs[%s](answer_, %s)" % (state_type, go_str(f["outputs"][0]["name"]))]
    out.append("}")
    out.append("")
    # the forms test's typed call (forms_typed_go): the wrapper's name, its arrays in its formal order, each option's
    # function by core name
    FORMS["functions"][f["path"]] = {"go": go, "arrays": order, "options": made,
                                     "params": {p["name"]: p for p in f["params"]}}
    return out + options, var


def filled_function_go(names, f, go, var, filled):
    """lane adapters-thin (row 6, plan "tree_filled": digest(value)): a function whose one public argument is any Go
    value: a numeric Array goes as the argument itself, any other value as ONE TREE of it under the structure param
    and the arrays inside it as the items list (runtime_admit.go digestTree: the runtime's one tree packer; the core
    writes the structure text). (Deleted: digestParts, the structure encoder.)"""
    src, structure, items = filled
    rest = [p for p in f["params"] if p["name"] != structure]
    options, made = option_funcs(names, go, "function %s" % f["path"], rest, "Option", "With")
    arg = go_arg(src, names, {"opts"})
    out = ["var %s = &function{path: %s}" % (var, go_str(f["path"])), "",
           "// %s is %s: %s" % (go, f["path"], sentence(f["doc"])),
           "// %s is any Go value: nil, a bool, an int, a *big.Int, a float, a string, []byte, []bool, an Array, "
           "[]any, a map[string]any, a Value tree (ValueList / ValueDict) or a struct (a record), nested; the arrays "
           "inside are passed by view." % arg,
           "// It returns the function's outputs by name: %s." % ", ".join(
               "%s (%s)" % (o["name"], o["kind"]) for o in f["outputs"]),
           "func %s(%s any, opts ...Option) (Outputs, error) {" % (go, arg),
           "\twhole_, tree_, items_, err_ := digestTree(%s)" % arg,
           "\tif err_ != nil {",
           "\t\treturn nil, err_",
           "\t}",
           "\tif whole_ != nil {",
           "\t\treturn %s.call([]fnArray{{%s, whole_, rankAsGiven}}, opts)" % (var, go_str(src)),
           "\t}",
           "\tarrays_ := appendList(nil, %s, items_, rankAsGiven)" % go_str(items),
           "\treturn %s.call(arrays_, append([]Option{With(%s, tree_)}, opts...))" % (var, go_str(structure)),
           "}", ""]
    return out + options, var


def functions_go(plans, names):
    functions, left = go_functions(plans)
    out = header("capi/mojolearn_api.json", "The public functions of the core, one wrapper each.", left)
    OBJECT_ANSWERS.clear()
    OBJECT_ANSWERS.update(plan.object_answers(functions))
    made = {}
    classes = {}
    for f in functions:
        # lane wire-gen (G0 "result_class"): Python's result class of a function's RESULT, as a Go type of the same
        # fields (Outputs: Get by name, Sub for a part's fields), declared once per class name
        rc = f.get("result_class")
        if isinstance(rc, dict) and rc.get("name") and rc["name"] not in classes:
            try:
                classes[rc["name"]] = names.take(rc["name"], "the result class %s" % rc["name"])
            except (ValueError, KeyError):
                continue
            out += ["// %s is Python's %s: the outputs of %s by name%s." % (
                classes[rc["name"]], rc["name"], f["path"],
                "; its parts (%s) are Get(part).Map.Get(field)" % ", ".join(p.get("attribute", "")
                                                                           for p in rc.get("parts") or [])
                if rc.get("parts") else ""), "type %s = Outputs" % classes[rc["name"]], ""]
    bodies = plan.method_bodies(functions)
    # every function's data, a line each, one after another (each of a function's lines opens with it and a blank: gofmt
    # keeps `var` lines without a doc together, and a blank before the documented function)
    cells, before = [], len(out)
    for f in functions:
        # lane FIX-TEMPLATES: a function Go cannot name or map is LEFT with its reason (its conformance entry is then a
        # skip: function_cases_go reads `made`), never a raise
        try:
            lines, var = body_go(names, f) if f["path"] in bodies else function_go(names, f)
        except (ValueError, KeyError, TypeError) as why:
            out += ["// LEFT: %s: %s" % (f["path"], " ".join(str(why).split())), ""]
            continue
        cells.append(lines[0])
        out += lines[2:]
        made[f["path"]] = var
    out[before:before] = cells + [""] if cells else []
    try:
        out += frozen_go(names, [f for f in functions if f["path"] in made])
    except (ValueError, KeyError) as why:
        out += ["// LEFT: the frozen distributions: %s" % " ".join(str(why).split()), ""]
    try:
        out += objects_go(names, [f for f in functions if f["path"] in made])
    except (ValueError, KeyError) as why:
        out += ["// LEFT: the objects that hold a fit: %s" % " ".join(str(why).split()), ""]
    # (2026-12-14: `functionsByPath`, every wrapper by its core path for the conformance runner, is deleted with that
    # runner: the Go adapter's test is its forms test over the stub library, stub_forms_typed_test.go calling the
    # wrappers by name)
    out += verify_go(plans["verify"], names)
    return "\n".join(out).rstrip("\n") + "\n", made


def _frozen_stems(held):
    """lane w731: each held argument's lower-camel Go stem, `Upper` added to the one with capitals where two differ only
    in letter case (hypergeom's n and N: n, nUpper; Rust's rule for the same pair), so no field or argument repeats."""
    stems = {}
    for n in held:
        stem = lower_camel(n)
        if n != n.lower() and any(m != n and lower_camel(m) == stem for m in held):
            stem += "Upper"
        stems[n] = stem
    return stems


def frozen_go(names, functions):
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): scipy.stats' frozen distribution as a Go
    value: `d := StatsNorm(loc, scale, StatsNormCdfDevice("cpu"))` holds the arrays the module's wrappers take after
    their first one (in their order; nil: not given) and the options, and `d.Cdf(x)` is `StatsNormCdf(x, d's arrays...,
    d's options...)`: the same call, so the same answer, bit for bit (an Option is a name and a value, so one held
    option serves every method). Nothing is checked or computed at construction, as SciPy's frozen object. Lane w705b: a
    method takes its own arrays, none (`d.Mean()`), one or several (Expect's lb and ub, nil: not given), and, when its
    function has values of its own, their options (`d.Rvs(StatsNormRvsSize(...))`), sent after the held ones."""
    out = []
    laws = plan.frozen_laws(functions)
    for module, (holds, fs) in plan.frozen_modules(functions).items():
        first = fs[0]
        held = [n for n in FORMS["functions"][first["path"]]["arrays"] if n in holds]
        if any([n for n in FORMS["functions"][f["path"]]["arrays"] if n in holds] != held for f in fs):
            raise ValueError("go_template: %s's wrappers do not take the held arrays in one order" % module)
        ctor = names.take(go_name(pascal(module), "function"), "the frozen form of %s" % module)
        typ = names.take(ctor + "Frozen", "the frozen type of %s" % module)
        stems = _frozen_stems(held)
        fields = [stems[n] + "_" for n in held]
        out += ["// %s is the frozen form of %s (scipy.stats' frozen distribution): it holds the arrays %s and the "
                "options, and each method is the %s wrapper of that name called with them (the same call, so the "
                "same answer, bit for bit)." % (typ, module, ", ".join(held) or "(none)", module),
                "type %s struct {" % typ]
        # gofmt's form: the field types in one column, aligned with blanks
        width = max(len(fd) for fd in fields + ["opts_"])
        out += ["\t%s %s" % (fd.ljust(width), "Array") for fd in fields]
        out += ["\t%s []Option" % "opts_".ljust(width), "}", "",
                "// %s freezes %s: %s(%s, opts...) holds them (nil: an array not given)." % (
                    ctor, module, ctor, ", ".join(held)),
                "func %s(%s) %s {" % (ctor, ", ".join(["%sArg Array" % stems[n] for n in held]
                                                      + ["opts ...Option"]), typ),
                "\treturn %s{%s}" % (typ, ", ".join(["%s: %sArg" % (fd, stems[n]) for fd, n in zip(fields, held)]
                                                    + ["opts_: opts"])), "}", ""]
        for f in fs:
            go = FORMS["functions"][f["path"]]["go"]
            method = go_name(pascal(f["name"]), "function")
            arrays = FORMS["functions"][f["path"]]["arrays"]
            own = [n for n in arrays if n not in holds]
            values = [s["name"] for part in plan.frozen_own(f) for s in part if not s["array"]]
            formals = ["%sArg Array" % lower_camel(n) for n in own] + (["opts ...Option"] if values else [])
            # (the held options first; the full slice expression makes append copy, never write into the held ones)
            options = "append(d.opts_[:len(d.opts_):len(d.opts_)], opts...)..." if values else "d.opts_..."
            call = ["d.%s_" % stems[n] if n in holds else "%sArg" % lower_camel(n) for n in arrays]
            out += ["// %s is %s with the held arrays and options%s." % (
                        method, go, ", and its own %s" % ", ".join(own + values) if own or values else ""),
                    "func (d %s) %s(%s) (Outputs, error) {" % (typ, method, ", ".join(formals)),
                    "\treturn %s(%s)" % (go, ", ".join(call + [options])),
                    "}", ""]
        law = laws.get(module)
        if law:
            # (lane w805, SciPy's make_distribution(stats.gamma): the function's own first argument is a name in Go)
            o = law["object"]
            rec = FORMS["functions"][o["fit"]["path"]]
            source = {target: n for n, target in law["names"]}
            arrays = ["d.%s_" % stems[source[a]] if a in source else "nil" for a in rec["arrays"]]
            out += ["// Law is %s of this distribution: the object with its parameters, shift and scale." % rec["go"],
                    "func (d %s) Law() (%s, error) {" % (typ, object_type(OBJECT_ANSWERS[o["fit"]["path"]])),
                    "\topts := append([]Option{With(%s, Str(%s))}, d.opts_...)" % (go_str(law["text"]), go_str(law["name"])),
                    "\treturn %s(%s)" % (rec["go"], ", ".join(arrays + ["opts..."])), "}", ""]
    return out


#: lane w779: {path: its object row} of the functions that answer an object (plan.object_answers), set by functions_go
OBJECT_ANSWERS = {}


def object_type(o):
    """The Go type of the object a row makes: the reference's name. A function of that name in Go's case is the schema's to
    name otherwise (lane w785: univariate_spline_fit beside UnivariateSpline, interp1d_values beside interp1d), so that
    every language has the reference's name for the class; `objects_go` refuses the pair."""
    return go_name(pascal(o["module"]) + pascal(o["makes"]), "function")


def object_row(o):
    """The variable of an object's row."""
    return "obj" + pascal(o["module"]) + pascal(o["name"])


def object_given_go(o, typ):
    """lane w813: the methods that make an object an Array, where a function takes one: those of the array it stands for
    (the schema's "stands_for": plan.object_stands_for)."""
    stands = plan.object_stands_for(o)
    if not stands:
        return []
    held = "o.heldFit.Array(%s)" % go_str(stands)
    return ["// DType makes the object an Array: where a function takes one, it is its %s." % stands,
            "func (o %s) DType() DType { return %s.DType() }" % (typ, held), "",
            "// Shape is that array's.", "func (o %s) Shape() []int { return %s.Shape() }" % (typ, held), "",
            "func (o %s) view() (arrayView, error) { return %s.view() }" % (typ, held), ""]


def objects_go(names, functions):
    """lane w779 (plan.objects): the objects that hold a fit (scipy.interpolate's classes): `s, err :=
    NewInterpolateCubicSpline(x, y, InterpolateCubicSplineBcType("natural"))`, an InterpolatePPoly, then `s.Call(t)`,
    `s.Derivative()`. A type per object with methods over runtime_objects.go `heldFit`, a constructor per object: its
    arrays in the reference's order, everything else options by the reference's names (the class's own functions, or With).
    The rows are data; each method is one call of a function's wrapper's function. A row with its fit's own name
    (make_interp_spline) has a row alone: the function's wrapper answers its object (`function_go`)."""
    rows = plan.objects(functions)
    out = []

    def strings(items):
        return "[]string{%s}" % ", ".join(go_str(n) for n in items) if items else "nil"

    def one_line(var, typ, fields):
        """A row of data as one `var` line: its fields that hold something."""
        return "var %s = &%s{%s}" % (var, typ, ", ".join("%s: %s" % kv for kv in fields if kv[1] not in ("nil", '""')))

    def value(v):
        return "Bool(%s)" % ("true" if v else "false") if isinstance(v, bool) else \
            "Int(%d)" % v if isinstance(v, int) else "Str(%s)" % go_str(v)

    def rules(items):
        return "[]objectRule{%s}" % ", ".join("{%s, %s, %s, %s}" % (
            go_str(r["param"]), value(r["value"]), go_str(r["when"][0] if r["when"] else ""),
            go_str(r["when"][1] if r["when"] else "")) for r in items) if items else "nil"

    def split(f, taken):
        """The function's arrays (heldArray rows) and values among `taken`, in its signature's order."""
        arrays = {a["name"]: a for a in f["arrays"]}
        order = [s["name"] for s in f["signature"] if s["name"] in taken]
        return ("[]heldArray{%s}" % ", ".join("{%s, %s, %s}" % (
            go_str(n), go_rank(arrays[n]), "true" if arrays[n].get("list") else "false") for n in order if n in arrays),
            strings([n for n in order if n not in arrays]))

    def fn_var(f):
        return FORMS["vars"][f["path"]]

    def option_lines(prefix, owner, values):
        """(the option functions of a constructor's or a method's values [(its name, the value's plan)], their names): the
        class's own, whether or not its function is one of the package. A row that has its fit's name uses its fit's."""
        lines, made = option_funcs(names, prefix, owner, [dict(spec, name=n) for n, spec in values], "Option", "With")
        return lines, ", ".join(made.get(n, n) for n, _ in values)

    def formal(name, spec):
        return "%sArg %s" % (lower_camel(name), "[]Array" if spec.get("list") and not spec.get("or_array") else "Array")

    def items(name, spec):
        """A formal's arrays: a list's own, one array or the Coordinates of several, or the one array."""
        return ("pointsOf(%sArg)" if spec.get("or_array") else "%sArg" if spec.get("list") else "{%sArg}") % (
            lower_camel(name))

    def given(name, spec):
        return "%s: %s" % (go_str(name), items(name, spec))
    types, vars_ = {}, {}
    for o in rows:
        vars_[o["name"]] = names.take(object_row(o), "the row of %s.%s" % (o["module"], o["name"]))
        if o["makes"] == o["name"]:
            types[o["name"]] = names.take(object_type(o), "the object %s.%s" % (o["module"], o["name"]))
    for o in rows:
        path = "%s.%s" % (o["module"], o["name"])
        specs = {s["name"]: plan.object_spec(o, s["name"]) for s in o["signature"]}
        arrays = [s["name"] for s in o["signature"] if specs[s["name"]][0]]
        values = [s["name"] for s in o["signature"] if not specs[s["name"]][0]]
        fit_arrays, fit_values = split(o["fit"], set(o["fit_takes"])) if o["fit"] else ("nil", "nil")
        typ = types[o["makes"]]
        ctor = None if o["same_name"] else names.take("New" + go_name(pascal(o["module"]) + pascal(o["name"]), "function"), "the constructor of %s" % path)
        out += [one_line(vars_[o["name"]], "objectRow", [
            ("name", go_str(path)), ("makes", go_str("%s.%s" % (o["module"], o["makes"]))),
            ("fit", fn_var(o["fit"]) if o["fit"] else "nil"), ("fitArrays", fit_arrays), ("fitValues", fit_values),
            ("keeps", strings([k for k, _ in o["keeps"]])), ("numbers", strings([k for k, v in o["keeps"] if v])),
            ("takes", strings(values)), ("holds", strings(o["holds"])), ("defaults", rules(o["defaults"]))]), ""]
        if ctor is None:
            continue
        optional = [n for n in arrays if specs[n][1]["optional"]]
        funcs, shown = option_lines(ctor[len("New"):], "object %s" % path, [(n, specs[n][1]) for n in values])
        out += funcs
        out += ["// %s is %s: %s%s%s" % (ctor, path, sentence(o["doc"]), " Its options: %s." % shown if values else "",
                                         " nil: %s not given." % " or ".join(optional) if optional else ""),
                "func %s(%s) (%s, error) {" % (ctor, ", ".join([formal(n, specs[n][1]) for n in arrays]
                                                              + ["opts ...Option"]), typ),
                "\th, err := newHeldFit(%s, map[string][]Array{%s}, opts)" % (
                    vars_[o["name"]], ", ".join(given(n, specs[n][1]) for n in arrays)),
                "\treturn %s{h}, err" % typ, "}", ""]
    for o in rows:
        if o["makes"] != o["name"]:
            continue
        typ = types[o["name"]]
        out += ["// %s is an object of %s.%s: %s Array(name) is an array it holds (%s)." % (
                    typ, o["module"], o["name"], sentence(o["doc"]), ", ".join(o["kind"]["arrays"])),
                "type %s struct{ heldFit }" % typ, ""]
        out += object_given_go(o, typ)
        for m in o["kind"]["methods"]:
            f = m["function"]
            method = "Call" if m["name"] == "__call__" else go_name(pascal(m["name"]), "function")
            var = names.take("met" + pascal(o["module"]) + pascal(o["name"]) + method, "%s.%s's %s" % (
                o["module"], o["name"], m["name"]))
            spec = {a["name"]: a for a in f["arrays"]}
            own_arrays = [a for a in m["own"] if a["array"]]
            own_values = [a for a in m["own"] if not a["array"]]
            got_arrays, got_values = split(f, set(m["held"]) | {a["argument"] for a in m["own"]})
            out += [one_line(var, "objectMethod", [
                ("name", go_str(m["name"])), ("fn", fn_var(f)), ("arrays", got_arrays), ("values", got_values),
                ("own", "[]ownValue{%s}" % ", ".join("{%s, %s, %s}" % (
                    go_str(a["name"]), go_str(a["argument"]), "true" if a["held"] else "false") for a in own_values)
                 if own_values else "nil"),
                ("answers", vars_[m["answers"]] if m["answers"] else "nil"), ("sets", rules(m["sets"])),
                ("keeps", strings([k for k, _ in m["keeps"]])), ("numbers", strings([k for k, v in m["keeps"] if v])),
                ("replaces", strings([a["argument"] for a in m["own"] if a["replaces"]])),
                ("drops", strings(m["drops"]))]), ""]
            formals = [formal(a["name"], spec[a["argument"]]) for a in own_arrays] + ["opts ...Option"]
            own = "map[string][]Array{%s}" % ", ".join(
                "%s: %s" % (go_str(a["argument"]), items(a["name"], spec[a["argument"]]))
                for a in own_arrays) if own_arrays else "nil"
            funcs, shown = option_lines(typ + method, "%s.%s's %s" % (o["module"], o["name"], m["name"]),
                                        [(a["name"], a["spec"]) for a in own_values])
            out += funcs
            says = "// %s, with what the object holds: %s%s%s" % (
                method, sentence(plan.body_doc(f["doc"])), " Its options: %s." % shown if own_values else "",
                " It answers another %s%s." % (types[m["answers"]], ", the changed one: this one stays as it is"
                                               if m["in_place"] else "") if m["answers"] else "")
            if m["answers"]:
                out += [says, "func (o %s) %s(%s) (%s, error) {" % (typ, method, ", ".join(formals), types[m["answers"]]),
                        "\th, err := o.like(%s, %s, opts)" % (var, own), "\treturn %s{h}, err" % types[m["answers"]], "}", ""]
            else:
                out += [says, "func (o %s) %s(%s) (Outputs, error) {" % (typ, method, ", ".join(formals)),
                        "\treturn o.ask(%s, %s, opts)" % (var, own), "}", ""]
    return out


def _go_field(name):
    """A Go field name of a manifest column: "not_on_column" NotOnColumn."""
    return go_name(pascal(name), "field")


def verify_go(verify, names):
    """ABI 12 (lane CORE-VERIFY): `Verify(tamper)` and `VerifyCoverage()`, from the manifest's "verify" tables: one call
    each (go/mojolearn/runtime.go `verifyColumns`: the C call, the core holding its process lock, the RESULT's fields read by name), one
    struct row per lane, the outcome and kind codes as the manifest's words. Nothing is compared or hashed here.
    [] for a manifest without the tables."""
    if not verify:
        return []

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise ValueError("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "[]string{%s}" % ", ".join(json.dumps(w) for w, _ in ordered)

    out = ["// ---- THE CORE VERIFY (ABI 12; the manifest's \"verify\" tables; runtime.go verifyColumns)", "",
           "var verifyOutcomes = %s" % words(verify["outcomes"]),
           "var verifyKinds = %s" % words(verify["kinds"]),
           "", "const verifyTamper = %d" % verify["tamper"], "",
           "// verifyAll is the lane word of every verify test (the manifest's verify_all)",
           "const verifyAll = %d" % verify["all"], "",
           "func verifyWord(words []string, code int64) string {",
           "\tif code >= 0 && code < int64(len(words)) {",
           "\t\treturn words[code]",
           "\t}",
           "\treturn \"unknown\"",
           "}", ""]
    for func, struct, fields, coverage, doc in (
            ("Verify", "VerifyRow", verify["report"], False,
             ["// Verify verifies this library's bits: every estimator and function lane of the core's verify runs on its",
              "// small fixture, and the core compares its digest with the one reference recorded for the lane (the same",
              "// on every device in identical mode). With tamper, each lane's first input word is changed by one unit in",
              "// its last place first. One row per lane; Outcome is \"matched\", \"differs\", \"owed\", \"refused\",",
              "// \"not_on_column\" or \"unstable\". Only \"matched\" is a pass: an \"owed\" lane has no recorded reference yet, so it",
              "// is not verified. VerifyTest runs one lane by name."]),
            ("VerifyCoverage", "VerifyCoverageRow", verify["coverage"], True,
             ["// VerifyCoverage lists which estimators and functions the verify covers: one row per estimator and",
              "// function, whether it has a verify lane, a fixture, a digest and a recorded reference, and why it has",
              "// no lane."])):
        names.take(func, "the core verify (manifest \"verify\")")
        names.take(struct, "the core verify (manifest \"verify\")")
        out.append("// %s is one row of %s." % (struct, func))
        out.append("type %s struct {" % struct)
        # gofmt's form (audit go-api): the field types in one column, one blank past the widest field name
        width = max([len(_go_field(name)) for name, _ in fields] or [0])
        for name, kind in fields:
            gotype = "string" if kind == "text" or name in ("kind", "outcome") else ("bool" if coverage else "int64")
            out.append("\t%s %s" % (_go_field(name).ljust(width), gotype))
        out += ["}", ""]
        out += doc
        if coverage:
            out += ["func %s() ([]%s, error) {" % (func, struct), "\tflags := int64(0)",
                    "\tlane := int64(verifyAll)"]
        else:
            # Verify(tamper) keeps its signature (no caller or function value breaks); the optional verify test (the
            # manifest's verify_test) is the separate entry VerifyTest(tamper, test); both run the one body verifyRows
            test = verify["test"]
            names.take("VerifyTest", "the core verify (manifest \"verify\")")
            out += ["func %s(tamper bool) ([]%s, error) {" % (func, struct),
                    "\treturn verifyRows(tamper, int64(verifyAll))", "}", "",
                    "// VerifyTest is Verify of one lane: %s names it (an estimator's class name or a function's path); an" % test,
                    "// unknown name is refused in the core's words.",
                    "func VerifyTest(tamper bool, %s string) ([]%s, error) {" % (test, struct),
                    "\tlane, err := verifyLane(%s)" % test,
                    "\tif err != nil {", "\t\treturn nil, err", "\t}",
                    "\treturn verifyRows(tamper, lane)", "}", "",
                    "func verifyRows(tamper bool, lane int64) ([]%s, error) {" % struct, "\tflags := int64(0)",
                    "\tif tamper {", "\t\tflags = verifyTamper", "\t}"]
        out += ["\tcols, err := verifyColumns(%s, flags, lane, []string{%s})" % (
                    "true" if coverage else "false", ", ".join(json.dumps(n) for n, _ in fields)),
                "\tif err != nil {", "\t\treturn nil, err", "\t}"]
        n_from = None
        for k, (name, kind) in enumerate(fields):
            var = "c%d" % k
            if kind == "text":
                out += ["\t%s, ok%d := cols[%s].(Labels)" % (var, k, json.dumps(name))]
                if n_from is None:
                    n_from = "len(%s)" % var
            else:
                out += ["\t%s, ok%d := cols[%s].(*Matrix[int64])" % (var, k, json.dumps(name))]
                if n_from is None:
                    n_from = "len(%s.Data)" % var
            out += ["\tif !ok%d {" % k,
                    "\t\treturn nil, newError(\"TypeError\", \"mojolearn: the verify field %s is not a %s field\")" % (
                        name, kind),
                    "\t}"]
        out += ["\trows := make([]%s, %s)" % (struct, n_from or "0"), "\tfor i := range rows {"]
        for k, (name, kind) in enumerate(fields):
            var = "c%d" % k
            if kind == "text":
                value = "%s[i]" % var
            elif name == "outcome":
                value = "verifyWord(verifyOutcomes, %s.Data[i])" % var
            elif name == "kind":
                value = "verifyWord(verifyKinds, %s.Data[i])" % var
            elif coverage:
                value = "%s.Data[i] != 0" % var
            else:
                value = "%s.Data[i]" % var
            out.append("\t\trows[i].%s = %s" % (_go_field(name), value))
        out += ["\t}", "\treturn rows, nil", "}", ""]
    return out


# ---- constants ----------------------------------------------------------------------------------------------------


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def const_value(c):
    """(Go declaration keyword, Go expression) of a constant, or None (no Go form: listed)."""
    v = c["value"]
    if c.get("form") == "pairs":
        items = []
        for pair in v:
            if not isinstance(pair, list) or len(pair) != 2:
                return None
            parts = []
            for x in pair:
                if x is None:
                    parts.append("nil")
                elif isinstance(x, bool):
                    parts.append("true" if x else "false")
                elif isinstance(x, int):
                    parts.append("int64(%d)" % x)
                elif isinstance(x, float) and math.isfinite(x):
                    parts.append("float64(%s)" % repr(x))
                elif isinstance(x, str):
                    parts.append(go_str(x))
                else:
                    return None
            items.append("{Key: %s, Value: %s}" % (parts[0], parts[1]))
        return "var", "[]ConstPair{%s}" % ", ".join(items)
    if isinstance(v, bool):
        return "const", "true" if v else "false"
    if isinstance(v, int):
        return "const", "%d" % v
    if isinstance(v, float):
        return ("const", repr(v)) if math.isfinite(v) else None
    if isinstance(v, str):
        return "const", go_str(v)
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            return "var", "[]string{%s}" % ", ".join(go_str(x) for x in v)
        if all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            return "var", "[]int64{%s}" % ", ".join("%d" % x for x in v)
        if all(is_number(x) and math.isfinite(x) for x in v):
            return "var", "[]float64{%s}" % ", ".join(repr(float(x)) for x in v)
        tree = go_any(v)
        return ("var", tree) if tree is not None else None
    if isinstance(v, dict):
        vals = list(v.values())
        if all(isinstance(x, int) and not isinstance(x, bool) for x in vals):
            return "var", "map[string]int64{%s}" % ", ".join("%s: %d" % (go_str(k), x) for k, x in v.items())
        if all(is_number(x) and math.isfinite(x) for x in vals):
            return "var", "map[string]float64{%s}" % ", ".join(
                "%s: %s" % (go_str(k), repr(float(x))) for k, x in v.items())
        if all(isinstance(x, str) for x in vals):
            return "var", "map[string]string{%s}" % ", ".join("%s: %s" % (go_str(k), go_str(x)) for k, x in v.items())
        tree = go_any(v)
        return ("var", tree) if tree is not None else None
    return None


def go_any(x):
    """The Go expression of a nested or mixed constant value as `any` (lane thin9-g1, api-fix FAMILIES: rows that hold
    a null item; was "no Go form"): nil, bool, int64, float64, string, []any, map[string]any; None when a leaf has no
    Go form (a non-finite float, a non-text key)."""
    if x is None:
        return "nil"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return "int64(%d)" % x
    if isinstance(x, float):
        return "float64(%s)" % repr(x) if math.isfinite(x) else None
    if isinstance(x, str):
        return go_str(x)
    if isinstance(x, list):
        items = [go_any(i) for i in x]
        return None if any(i is None for i in items) else "[]any{%s}" % ", ".join(items)
    if isinstance(x, dict):
        parts = []
        for k, item in x.items():
            e = go_any(item)
            if e is None or not isinstance(k, str):
                return None
            parts.append("%s: %s" % (go_str(k), e))
        return "map[string]any{%s}" % ", ".join(parts)
    return None


def constants_go(plans, names):
    body, left = [], []
    for c in plans["constants"]:
        where = "%s.%s" % (c["module"], c["name"]) if c.get("module") else c["name"]
        decl = const_value(c)
        if decl is None:
            left.append((where, None, "Go: no constant form for its value"))
            continue
        stem = pascal(c["module"]) + pascal(c["name"].lower()) if c.get("module") else pascal(c["name"].lower())
        stem = go_name(stem, "constant")
        # naming rule: Go has one name space per package, and Pascal case drops the case that tells Python's
        # linalg.PROFILE (the constant) from linalg.profile (the function): the constant takes "Value"
        # (LinalgProfile the function, LinalgProfileValue the constant); its doc line states its Python name
        if stem in names.seen:
            stem += "Value"
        go = names.take(stem, "constant %s" % where)
        body.append("// %s is %s: %s" % (go, where, sentence(c.get("doc"))))
        body.append("%s %s = %s" % (decl[0], go, decl[1]))
        body.append("")
    out = header("capi/mojolearn_api.json", "The public constants of the core.", left)
    return "\n".join(out + body).rstrip("\n") + "\n"


# ---- the conformance cases ------------------------------------------------------------------------------------------
#
# LAYER 3 (lane thin-g1, 2026-12-09; adapters-dedup-PLAN.md): no case data is generated for Go. The runner
# go/mojolearn/conformance_cases_test.go reads THE ONE CASE FILE (src/capi/tests/conformance.cases) at test time and
# lays each record out as this template's emitters did. DELETED here (recoverable at lane/thin-g1's parent,
# 0e27ff9815): go_value, refusal_go, fixture_go, FIXTURE_KEYS, FIT_FORMS, GO_FIT_FORMS, fit_keywords_go, case_left,
# conformance_go, split_cases_go, fit_form_name, function_cases_go, case_value_go, case_number_go, case_array_go,
# inline_case_go, WHOLE_SKIPS, REFUSED_BY_NAME, SKIP_NUMBERS and the file conformance_generated_test.go. The skip
# rules live in the runner's table (goSkipRules), each citing the rule above it came from.


def go_list(var, elem, rows):
    """A package-level slice of one element per line; an empty one on one line (gofmt's form)."""
    if not rows:
        return ["var %s = []%s{}" % (var, elem), ""]
    return ["var %s = []%s{" % (var, elem)] + rows + ["}", ""]


def identifiers(plans):
    """THE NAMES THIS TEMPLATE WRITES (lane adapter-names; tools/ops/check_adapter_names.py): (scope, kind, core,
    emitted) for every Go identifier render makes from the manifest, by the same functions in the same order (the
    estimator, function and constant files are rendered into a recording Names, their text dropped). Scopes are Go's:
    "package" (every name Names.take gave: types, constructors, options, functions, constants, their data
    variables), "type:<T>" (one estimator type's method set: the embedded *Model's members, its methods and
    accessors), "args:func:<path>" / "args:type:<T>" (one wrapper's arguments, go_arg: a namespace of their own)
    and "struct:<S>" (a struct of reads' fields). The conformance test file's struct fields are the template's own fixed words, not manifest names."""
    names = Names()
    estimators_go(plans, names)
    functions_go(plans, names)
    constants_go(plans, names)
    for ident, origin in names.seen.items():
        if origin.startswith("the runtime"):
            continue
        # the core name is the origin's words (unique per take: Names.take refuses a second taker of one name)
        yield ("package", "constant" if origin.startswith("constant") else "function", origin, ident)
    for scope, core, emitted in names.args:
        yield ("args:" + scope, "param", core, emitted)
    for scope, core, emitted in names.fields:
        yield (scope, "field", core, emitted)
    estimators, _ = go_offered(plans)
    for e in estimators:
        if e["name"] in names.left_estimators or e["constructs"]:
            continue
        scope = "type:%s" % type_name(e["name"])
        for member in sorted(MODEL_MEMBERS):
            yield (scope, "method", "*Model.%s" % member, member)
        for m in e["offered_methods"]:
            yield (scope, "method", m["name"], go_method_name(m))
        for a in e["go_attributes"]:
            yield (scope, "attribute", a["name"] + " (attribute)", accessor_name(a))


#: what the forms test's typed cases call, recorded as the wrappers are written (estimator_go, function_go)
FORMS = {"functions": {}, "estimators": {}, "vars": {}}  # ("vars": every function's data variable by path, a body's too)


def _go_value(gotype, kind, value, estimator_var):
    """The Go expression of a case's value for an argument of Go type `gotype`."""
    if kind == "estimator":
        return estimator_var
    if gotype in ("int", "int64"):
        return str(int(value))
    if gotype == "float64":
        return repr(float(value))
    if gotype == "bool":
        return "true" if value else "false"
    if gotype == "string":
        return go_str(value)
    # a Value (a union of types)
    return {"int": "Int(%d)", "float": "Float(%r)", "bool": "Bool(%s)", "str": "Str(%s)"}[kind] % (
        int(value) if kind == "int" else float(value) if kind == "float" else ("true" if value else "false")
        if kind == "bool" else go_str(value))


def _go_option_type(p):
    """The Go type an option function of `p` takes (option_funcs' rule for the plain forms)."""
    if p.get("named_value") or p.get("lent"):
        return "Value"
    if p.get("reading") == "tensor":
        return "int64"
    one = single_type(p)
    if one is None:
        return "Value"
    if p.get("path"):
        return "string"
    return GO_SINGLE[one][0]


def forms_typed_go(plans):
    """THE TYPED ENTRIES OF THE FORMS TEST (go/mojolearn/stub_forms_typed_test.go): one generated function and one
    generated constructor per distinct signature shape (plan.forms_cases, of what this template wrote: FORMS), each
    called with plain values over the stub library and its record (stub.last) checked."""
    cases = plan.forms_cases(plans, lambda c: c["path"] in FORMS["functions"],
                             lambda c: c["name"] in FORMS["estimators"], language=LANG)
    state = FORMS["estimators"].get(plan.FORMS_STATE_CLASS)
    session = FORMS["estimators"].get("Session")
    out = ["//go:build mojolearn_stub_forms", "",
           "// SPDX-License-Identifier: Apache-2.0", "//",
           # Go's own mark of a generated file (https://go.dev/s/generatedcode): gofmt, go vet and pkg.go.dev read it
           "// Code generated by tools/ops/gen_adapters.py --lang go from capi/mojolearn_api.json; DO NOT EDIT.", "//",
           "// THE TYPED ENTRIES OF THE FORMS TEST (tools/ops/adapter_forms.sh): ONE generated function and ONE generated",
           "// constructor per distinct signature shape of the schema (tools/ops/adapter_templates/plan.py forms_cases),",
           "// each called with plain values over the stub library, which answers these functions by their real paths and",
           "// computes nothing; its record of the call (stub.last) shows the name, the arrays in order with their ranks,",
           "// shapes and sums, and each value's kind and value.",
           "package mojolearn", "", 'import (', '\t"strings"', '\t"testing"', ')', "",
           "type typedLine struct {", "\thead  string", "\tparts []string", "}", "",
           "// (expected_calls.json \"array_data\": array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k)",
           "func typedArray(rank int, offset float64) Array {", "\tif rank == 2 {", "\t\tm := NewMatrix[float64](2, 2)",
           "\t\tcopy(m.Data, []float64{1 + offset, 2 + offset, 3 + offset, 4 + offset})", "\t\treturn m", "\t}",
           "\treturn Vector([]float64{1 + offset, 2 + offset, 3 + offset})", "}", "",
           "// every expected line by its head (the arrays by name: their order is no meaning, expected_calls.json)",
           "func typedCheck(t *testing.T, record string, expect []typedLine) {", "\tt.Helper()",
           "\tfor _, fault := range typedFaults(record, expect) {", "\t\tt.Error(fault)", "\t}", "}", "",
           "// what the record lacks of the expected lines",
           "func typedFaults(record string, expect []typedLine) []string {", "\tvar faults []string",
           '\tlines := strings.Split(record, "\\n")',
           "\tfor _, e := range expect {", "\t\tat := -1", "\t\tfor k, l := range lines {",
           '\t\t\tif l == e.head || strings.HasPrefix(l, e.head+" ") {', "\t\t\t\tat = k", "\t\t\t\tbreak", "\t\t\t}",
           "\t\t}", "\t\tif at < 0 {",
           '\t\t\tfaults = append(faults, "no line "+e.head+" in the record:\\n"+record)',
           "\t\t\tcontinue", "\t\t}", "\t\tfor _, p := range e.parts {",
           "\t\t\tif !strings.Contains(lines[at], p) {", '\t\t\t\tfaults = append(faults, lines[at]+" lacks "+p)', "\t\t\t}",
           "\t\t}", "\t}", "\treturn faults", "}", ""]
    entries_at = len(out)
    out += ["func TestStubFormsTypedEntries(t *testing.T) {",
           "\tcases := []struct {", "\t\tname   string", "\t\tcall   func() error", "\t\texpect []typedLine",
           "\t}{"]

    def expect_go(expect):
        return "[]typedLine{%s}" % ", ".join(
            "{%s, %s}" % (go_str(h), "[]string{%s}" % ", ".join(go_str(p) for p in parts) if parts else "nil")
            for h, parts in expect)

    for c in cases["functions"]:
        r = FORMS["functions"][c["path"]]
        sent = {n: rank for n, _form, rank in c["arrays"]}
        args = ["typedArray(%d, %d)" % (sent[n], c["offsets"][n]) if n in sent else "nil" for n in r["arrays"]]
        if any(n not in r["params"] for n, _k, _v, _r in c["values"]):
            # a value of the expected call the wrapper has no option for: a gap, named by gen_adapters.py
            forms_expect.GAPS.append((LANG, "function", c["path"]))
            continue
        body = []
        if any(k == "estimator" for _n, k, _v, _r in c["values"]):
            if state is None or state["struct"] is None or state["required"]:
                continue
            body += ["\t\t\tstate_, err := %s(%s{})" % (state["new"], state["struct"]), "\t\t\tif err != nil {",
                     "\t\t\t\treturn err", "\t\t\t}", "\t\t\tdefer state_.Release()"]
        for n, kind, v, _req in c["values"]:
            p = r["params"][n]
            args.append("%s(%s)" % (r["options"][n], _go_value(_go_option_type(p), kind, v, "state_")))
        body += ["\t\t\t_, err := %s(%s)" % (r["go"], ", ".join(args)) if not body else
                 "\t\t\t_, err = %s(%s)" % (r["go"], ", ".join(args)), "\t\t\treturn err"]
        out += ["\t\t{%s, func() error {" % go_str(c["path"])] + body + ["\t\t}, %s}," % expect_go(c["expect"])]
        if c["session"] and session is not None and session["struct"] is not None and not session["required"]:
            # lane w885: the same function called in a session, a tensor for each array
            args = ["x_" if n in sent else "nil" for n in r["arrays"]]
            args += ["%s(%s)" % (r["options"][n], _go_value(_go_option_type(r["params"][n]), kind, v, ""))
                     for n, kind, v, _req in c["values"]] + ["InSession(s_)"]
            out += ["\t\t{%s, func() error {" % go_str(c["path"] + " in a session"),
                    "\t\t\ts_, err := %s(%s{})" % (session["new"], session["struct"]), "\t\t\tif err != nil {",
                    "\t\t\t\treturn err", "\t\t\t}", "\t\t\tdefer s_.Release()",
                    "\t\t\tid_, err := s_.Tensor(Vector([]float64{1, 2}))", "\t\t\tif err != nil {", "\t\t\t\treturn err",
                    "\t\t\t}", "\t\t\tx_ := s_.TensorOf(id_)", "\t\t\t_ = x_",
                    "\t\t\t_, err = %s(%s)" % (r["go"], ", ".join(args)), "\t\t\treturn err",
                    "\t\t}, %s}," % expect_go(c["session"])]
    for c in cases["estimators"]:
        r = FORMS["estimators"][c["name"]]
        given = {n: (k, v) for n, k, v, _req in c["values"]}
        args = [_go_value(gotype, given[n][0], given[n][1], "nil") for n, gotype in r["required"]]
        fields, more = [], []
        for n, kind, v, req in c["values"]:
            if req:
                continue
            if r["struct"] is not None and n in r["fields"]:
                field, gotype = r["fields"][n]
                fields.append("%s: Some(%s)" % (field, _go_value(gotype, kind, v, "nil")))
            else:
                more.append("Set(%s, %s)" % (go_str(n), _go_value("Value", kind, v, "nil")))
        if r["struct"] is not None:
            args.append("%s{%s}" % (r["struct"], ", ".join(fields)))
        args += more
        out += ["\t\t{%s, func() error {" % go_str(c["name"]),
                "\t\t\tm, err := %s(%s)" % (r["new"], ", ".join(args)), "\t\t\tif err != nil {", "\t\t\t\treturn err",
                "\t\t\t}", "\t\t\treturn m.Release()", "\t\t}, %s}," % expect_go(c["expect"])]
    out += ["\t}", "\tfor _, c := range cases {", "\t\tc := c", "\t\tt.Run(c.name, func(t *testing.T) {",
            "\t\t\tif err := c.call(); err != nil {", '\t\t\t\tt.Fatalf("%s: %v", c.name, err)', "\t\t\t}",
            "\t\t\ttypedCheck(t, stubLast(t), c.expect)", "\t\t})", "\t}", "}", ""]
    for core, r in FORMS["estimators"].items():
        if not r.get("of") or state is None or state.get("struct") is None or r.get("struct") is None \
                or r["of"][1] not in r["fields"]:
            continue
        # lane w664 (the manifest's class-level "varargs", New<T>Of): the variadic items make the SAME C call as the
        # struct's list field (one estimator list of the same two handles): the two records are equal
        of, key = r["of"]
        field = r["fields"][key][0]
        out += ["func TestStubFormsTypedVarargs%s(t *testing.T) {" % r["new"][len("New"):],
                "\ta, err := %s(%s{})" % (state["new"], state["struct"]),
                "\tif err != nil {", "\t\tt.Fatal(err)", "\t}",
                "\tb, err := %s(%s{})" % (state["new"], state["struct"]),
                "\tif err != nil {", "\t\tt.Fatal(err)", "\t}",
                "\tlisted, err := %s(%s{%s: Some([]ListItem{Item(a), Item(b)})})" % (r["new"], r["struct"], field),
                "\tif err != nil {", "\t\tt.Fatal(err)", "\t}",
                "\tfirst := stubLast(t)",
                "\tvaried, err := %s(%s{}, a, b)" % (of, r["struct"]),
                "\tif err != nil {", "\t\tt.Fatal(err)", "\t}",
                "\tif second := stubLast(t); !strings.Contains(first, \"kind=ESTIMATOR_LIST\") || second != first {",
                '\t\tt.Fatalf("%s varargs: the records differ:\\n%%s\\n%%s", first, second)' % core,
                "\t}",
                "\tfor _, m := range []interface{ Release() error }{listed, varied, a, b} {",
                "\t\tif err := m.Release(); err != nil {", "\t\t\tt.Fatal(err)", "\t\t}", "\t}",
                "}", ""]
    if session is not None and session["struct"] is not None and not session["required"]:
        out[entries_at:entries_at] = session_script_go(cases["session_calls"], session, expect_go)
    return "\n".join(out)


def session_script_go(script, session, expect_go):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it."""
    if script is None or script["class"] not in FORMS_IN or script["class"] not in FORMS["estimators"]:
        return []
    r, ids, made = FORMS["estimators"][script["class"]], script["ids"], FORMS_IN[script["class"]]
    fields = []
    for v in script["values"]:
        field, gotype = r["fields"][v["name"]]
        fields.append("%s: Some(%s)" % (field, _go_value(gotype, v["kind"], v["value"], "nil")))
    opened = ["\ts, err := %s(%s{})" % (session["new"], session["struct"]), "\tif err != nil {", "\t\tt.Fatal(err)", "\t}",
              "\tdefer s.Release()"]

    def checked(expect):
        return "\ttypedCheck(t, stubLast(t), %s)" % expect_go(expect)

    def asked(call, want, expect):
        return ["\tif got, err := %s; err != nil || len(got) != 1 || got[0].Array.(SessionTensor).ID != %d {" % (call, want),
                "\t\tt.Fatalf(\"%s: %%v %%v\", got, err)" % call.replace('"', ""), "\t}", checked(expect)]

    out = ["func TestAnEstimatorInASession(t *testing.T) {"] + opened + [
        "\tid, err := s.Tensor(Vector([]float64{1, 2}))", "\tif err != nil {", "\t\tt.Fatal(err)", "\t}",
        "\tx := s.TensorOf(id)", "\test, err := %s(s, %s{%s})" % (made, r["struct"], ", ".join(fields)),
        "\tif err != nil {", "\t\tt.Fatal(err)", "\t}", "\trecord := stubLast(t)",
        "\ttypedCheck(t, record, %s)" % expect_go(script["made"]),
        "\tfor _, name := range []string{%s} {" % ", ".join(go_str(n) for n in script["absent"]),
        "\t\tif strings.Contains(record, \"t\"+name+\",\") {", "\t\t\tt.Errorf(\"%s is not given, and was sent\", name)",
        "\t\t}", "\t}", "\tif _, err := est.Fit(x); err != nil || est.Tensor.ID != %d {" % ids["fitted"],
        "\t\tt.Fatalf(\"Fit: %v %v\", est, err)", "\t}", checked(script["fit"])]
    out += asked("est.Transform(x)", ids["transform"], script["transform"])
    out += asked("est.FitTransform(x)", ids["fit_transform"], script["fit_transform"])
    out += asked("est.Attribute(%s)" % go_str(script["attribute"]), ids["attribute"], script["read"])
    out += ["\tif _, err := est.%s(x); err == nil || !strings.Contains(err.Error(), %s) {" % (
                pascal(script["refused"]["member"]), go_str(script["refused"]["words"])),
            "\t\tt.Errorf(\"a member it has not: %v\", err)", "\t}",
            "\t// PLANTED: a call that lost its keywords does not pass the check above",
            "\tif _, err := %s(s, %s{}); err != nil {" % (made, r["struct"]), "\t\tt.Fatal(err)", "\t}",
            "\tif len(typedFaults(stubLast(t), %s)) == 0 {" % expect_go(script["made"]),
            "\t\tt.Error(\"a lost keyword is not caught\")", "\t}", "}", ""]
    one, several = script["array"], script["several"]
    if one is not None and one["path"] in FORMS["functions"]:
        f = FORMS["functions"][one["path"]]
        args = ["Vector([]float64{%s})" % ", ".join(repr(float(v)) for v in one["data"]) if n == one["name"] else "nil"
                for n in f["arrays"]]
        out += ["func TestAnArrayOfTheCallersInASession(t *testing.T) {"] + opened + [
            "\tif _, err := %s(%s); err != nil {" % (f["go"], ", ".join(args + ["InSession(s)"])), "\t\tt.Fatal(err)", "\t}",
            checked(one["expect"]), "}", ""]
    if several is not None and several["path"] in FORMS["functions"]:
        f = FORMS["functions"][several["path"]]
        out += ["func TestSeveralOutputsInASession(t *testing.T) {"] + opened + [
            "\tgot, err := %s(%s)" % (f["go"], ", ".join("s.TensorOf(1)" for _n in f["arrays"])),
            "\tif err != nil {", "\t\tt.Fatal(err)", "\t}"]
        for k, n in enumerate(several["leading"] + several["more"]):
            out += ["\tif got[%d].Name != %s || got[%d].Array.(SessionTensor).ID != %d {" % (k, go_str(n), k, ids[n]),
                    "\t\tt.Errorf(\"%s: %%v\", got[%d])" % (n, k), "\t}"]
        out += ["}", ""]
    return out


GO_ELEM = {"F32": "float32", "F64": "float64", "I32": "int32", "I64": "int64"}


def _go_number(v, dtype):
    return str(int(v)) if dtype in ("I32", "I64") else repr(float(v))


def _go_array(dtype, shape, data):
    """The Go expression of one case array (row-major data: Matrix.Data's order)."""
    elem = GO_ELEM[dtype]
    items = "[]%s{%s}" % (elem, ", ".join(_go_number(v, dtype) for v in data))
    if len(shape) == 1:
        return "mojolearn.Vector(%s)" % items
    if len(shape) >= 3:
        # (lane w620c) a rank-3 X, rows x steps x features: a dense row-major Tensor (the runtime passes it as one
        # rank-3 strided descriptor, tensorStrided); (lane w651) any rank above 2 the same way, its stated extents
        # (spectral_conv1d's rank-4 weight)
        return "&mojolearn.Tensor[%s]{Extents: []int{%s}, Data: %s}" % (elem, ", ".join("%d" % s for s in shape),
                                                                       items)
    return "mat(%d, %d, %s)" % (shape[0], shape[1], items)


def _go_case_value(kind, value):
    """A case value as the runtime's Value (With / the generic constructor)."""
    return {"int": "mojolearn.Int(%d)", "float": "mojolearn.Float(%s)", "bool": "mojolearn.Bool(%s)",
            "str": "mojolearn.Str(%s)"}[kind] % (
        int(value) if kind == "int" else repr(float(value)) if kind == "float" else
        ("true" if value else "false") if kind == "bool" else go_str(value))


def _go_option_value(p, kind, value):
    """A function case value for its option function (the option's Go type, `_go_option_type`)."""
    v = _go_value(_go_option_type(p), kind, value, "nil")
    # (_go_value writes the package's union constructors unqualified: Int(3), Str("a"); this file is package main)
    for word in ("Int(", "Float(", "Bool(", "Str("):
        if v.startswith(word):
            return "mojolearn." + v
    return v


def cross_language_go(plans):
    """THE GO CASE RUNNER of the one-time cross-language identity test (go/cross_language/main.go;
    adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test, as the install check's
    program of tools/ops/install_checks.sh's go unit (INSTALL_PROGRAM=cross_language): a fresh module requiring the
    package. Estimators through the generic constructor and method call (NewModel, CallMethod: the same construction
    and calls the generated New<Name> and methods make), functions through their generated wrappers (FORMS); every
    digest is the core's (IdentityDigest, Digest)."""
    cases = cross_language.cases(plans)
    out = ["// SPDX-License-Identifier: Apache-2.0", "//",
           "// Code generated by tools/ops/gen_adapters.py --lang go from capi/mojolearn_api.json; DO NOT EDIT.", "//"]
    out += cross_language.notice("//")
    out += ["//", "// The Go case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md):",
            "// every case of tools/ops/cross_language_cases.txt through the installed package; one line per digest.",
            "// Serial by nature: one case after another over one library load.",
            "package main", "", "import (", '\t"fmt"'] + (
                # (lane w651: the state cases' temporary directory)
                ['\t"os"', '\t"path/filepath"'] if cross_language.state_cases(plans) else []) + ['\t"strings"', "",
            '\t"github.com/mojolearn/mojolearn/go/mojolearn"', ")", "",
            "var run = 0", "",
            "func mat[T mojolearn.Number](rows, cols int, data []T) mojolearn.Array {",
            "\tm := mojolearn.NewMatrix[T](rows, cols)", "\tcopy(m.Data, data)", "\treturn m", "}", "",
            "func line(name, part, text string) { fmt.Printf(\"XLANG\\t%s\\t%s\\t%s\\n\", name, part, text) }", "",
            "func refused(name, part string, err error) {",
            "\tline(name, part, \"REFUSED\\t\"+strings.Join(strings.Fields(err.Error()), \" \"))", "}", "",
            "// the JSON text of a function's \"value\" output (one TEXT value, its bytes or its texts: the same text)",
            "func text(o mojolearn.Outputs, err error) (string, error) {", "\tif err != nil {", '\t\treturn "", err',
            "\t}", '\tv, ok := o.Get("value")', "\tif !ok {", '\t\treturn "", fmt.Errorf("no value output")', "\t}",
            "\tswitch a := v.Array.(type) {", "\tcase mojolearn.TextValue:", "\t\treturn string(a), nil",
            "\tcase mojolearn.Labels:", '\t\treturn strings.Join(a, ""), nil', "\tcase *mojolearn.Matrix[uint8]:",
            '\t\treturn strings.TrimRight(string(a.Data), "\\x00"), nil', "\t}",
            '\treturn "", fmt.Errorf("the value output is a %T, not its JSON text", v.Array)', "}", "",
            "// the one array an answer holds (the warnings' entry, Absent, is not it)",
            "func answer(o mojolearn.Outputs, name string) (mojolearn.Array, error) {",
            "\tif name != \"\" {", "\t\tif v, ok := o.Get(name); ok && !v.Absent && v.Array != nil {",
            "\t\t\treturn v.Array, nil", "\t\t}", "\t}",
            "\tfor _, e := range o {", "\t\tif !e.Absent && e.Array != nil {", "\t\t\treturn e.Array, nil", "\t\t}",
            "\t}", '\treturn nil, fmt.Errorf("the answer holds no array")', "}", "",
            "// THE ANSWER'S FORM (every language's rule, adapter_templates/cross_language.py): a rank-2 rows x cols",
            "// matrix in its own element type (a vector n x 1), over the answer's own Data (no element copied), and its",
            "// dtype word",
            "func form2(a mojolearn.Array) (mojolearn.Array, string, error) {", "\tswitch m := a.(type) {",
            "\tcase *mojolearn.Matrix[float32]:",
            '\t\treturn &mojolearn.Matrix[float32]{Rows: m.Rows, Cols: m.Cols, Data: m.Data}, "F32", nil',
            "\tcase *mojolearn.Matrix[float64]:",
            '\t\treturn &mojolearn.Matrix[float64]{Rows: m.Rows, Cols: m.Cols, Data: m.Data}, "F64", nil',
            "\tcase *mojolearn.Matrix[int32]:",
            '\t\treturn &mojolearn.Matrix[int32]{Rows: m.Rows, Cols: m.Cols, Data: m.Data}, "I32", nil',
            "\tcase *mojolearn.Matrix[int64]:",
            '\t\treturn &mojolearn.Matrix[int64]{Rows: m.Rows, Cols: m.Cols, Data: m.Data}, "I64", nil', "\t}",
            '\treturn nil, "", fmt.Errorf("the answer is a %T, not one dense matrix", a)', "}", "",
            "// THE DIGEST of one answer: the core's function digest, ONE call; the line names the dtype and rows x cols",
            "// of the matrix handed over",
            "func digest(name, part string, a mojolearn.Array) {", "\tf, word, err := form2(a)", "\tif err != nil {",
            "\t\trefused(name, part, err)", "\t\treturn", "\t}",
            "\tt, err := text(mojolearn.Digest(f))", "\tif err != nil {", "\t\trefused(name, part, err)", "\t\treturn",
            "\t}", "\tshape := f.Shape()",
            '\tline(name, part, fmt.Sprintf("%s\\t%s\\t%dx%d", t, word, shape[0], shape[1]))', "}", "",
            # (lane w669) a list of str (a text column's answer): handed to digest as that list (the core's text
            # digest, the same in every language); the dtype word TEXT and rows x cols its count x 1
            "// THE DIGEST of a list of str: the core's function digest of the list, ONE call (TEXT, its count x 1)",
            "func digestTexts(name, part string, values []string) {",
            "\tt, err := text(mojolearn.Digest(values))", "\tif err != nil {", "\t\trefused(name, part, err)",
            "\t\treturn", "\t}",
            '\tline(name, part, fmt.Sprintf("%s\\tTEXT\\t%dx1", t, len(values)))', "}", "",
            "func estimator(name, class string, opts []mojolearn.Option, fit bool, x, y mojolearn.Array, method string) {",
            "\trun++", '\tpart := "state"', "\tif !fit {", "\t\tpart = method", "\t}",
            "\tm, err := mojolearn.NewModel(class, opts...)", "\tif err != nil {", "\t\trefused(name, part, err)",
            "\t\treturn", "\t}", "\tdefer m.Release()",
            "\tif fit {", '\t\tif _, _, err := m.CallMethod("fit", x, y); err != nil {', "\t\t\trefused(name, part, err)",
            "\t\t\treturn", "\t\t}", "\t\td, err := m.IdentityDigest()", "\t\tif err != nil {",
            '\t\t\trefused(name, "state", err)', "\t\t} else {", '\t\t\tline(name, "state", d)', "\t\t}", "\t}",
            '\tif method == "" {', "\t\treturn", "\t}", "\to, _, err := m.CallMethod(method, x, nil)", "\tif err != nil {",
            "\t\trefused(name, method, err)", "\t\treturn", "\t}", "\ta, err := answer(o, method)", "\tif err != nil {",
            "\t\trefused(name, method, err)", "\t\treturn", "\t}", "\tdigest(name, method, a)", "}", "",
            # lane w646b (the attribute kind): fitted, then the attribute read by name (Model.Present, the core's one
            # attribute answer), each listed field digested (a rank-0 number as a 1 x 1 matrix of its declared dtype)
            "func attribute(name, class string, opts []mojolearn.Option, x, y mojolearn.Array, attr string, fields, "
            "parts, dtypes []string) {",
            "\trun++", "\tm, err := mojolearn.NewModel(class, opts...)", "\tif err != nil {",
            '\t\trefused(name, "state", err)', "\t\treturn", "\t}", "\tdefer m.Release()",
            '\tif _, _, err := m.CallMethod("fit", x, y); err != nil {', '\t\trefused(name, "state", err)',
            "\t\treturn", "\t}", "\td, err := m.IdentityDigest()", "\tif err != nil {",
            '\t\trefused(name, "state", err)', "\t\treturn", "\t}", '\tline(name, "state", d)',
            "\to, err := m.Present(attr)", "\tif err != nil {", "\t\trefused(name, parts[0], err)", "\t\treturn", "\t}",
            "\tfor i, f := range fields {", "\t\tv, ok := o.Get(f)", "\t\tif !ok || v.Absent {",
            '\t\t\trefused(name, parts[i], fmt.Errorf("the attribute\'s answer has no field %s", f))', "\t\t\tcontinue",
            "\t\t}", "\t\tif v.Array != nil {", "\t\t\tdigest(name, parts[i], v.Array)", "\t\t\tcontinue", "\t\t}",
            "\t\tswitch dtypes[i] {", '\t\tcase "I64":', "\t\t\tdigest(name, parts[i], mat(1, 1, []int64{int64(v.Scalar)}))",
            '\t\tcase "I32":', "\t\t\tdigest(name, parts[i], mat(1, 1, []int32{int32(v.Scalar)}))",
            '\t\tcase "F32":', "\t\t\tdigest(name, parts[i], mat(1, 1, []float32{float32(v.Scalar)}))",
            "\t\tdefault:", "\t\t\tdigest(name, parts[i], mat(1, 1, []float64{v.Scalar}))", "\t\t}", "\t}", "}", "",
            "func function(name, output string, o mojolearn.Outputs, err error) {", "\trun++", "\tif err != nil {",
            "\t\trefused(name, output, err)", "\t\treturn", "\t}", "\ta, err := answer(o, output)", "\tif err != nil {",
            "\t\trefused(name, output, err)", "\t\treturn", "\t}", "\tdigest(name, output, a)", "}", "",
            "func main() {", '\treport, err := text(mojolearn.RuntimeReport())', "\tif err != nil {",
            '\t\tfmt.Println("INSTALL_CHECK error:", err)', "\t\treturn", "\t}",
            '\tfmt.Printf("INSTALL_CHECK report %s\\n", report)']
    for c in cases:
        if c["kind"] in ("estimator", "attribute"):
            rows, cols, xdata = c["x"]
            opts = ", ".join("mojolearn.With(%s, %s)" % (go_str(k), _go_case_value(kind, v)) for k, kind, v in c["values"])
            y = "nil"
            if c["y"] is not None:
                form, data = c["y"]
                y = _go_array("I32" if form == "labels" else "F32", (len(data),), data)
            steps = c.get("x_steps", 0)
            xshape = (rows, cols) if not steps else (rows, steps, cols // steps)
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): `attribute` above
                fields = c["attribute_fields"]
                out += ["\tattribute(%s, %s, []mojolearn.Option{%s}, %s, %s, %s, []string{%s}, []string{%s}, "
                        "[]string{%s})" % (
                            go_str(c["case"]), go_str(c["estimator"]), opts, _go_array("F32", xshape, xdata), y,
                            go_str(c["attribute"]), ", ".join(go_str(f) for f in fields),
                            ", ".join(go_str(cross_language.attribute_part(c["attribute"], f)) for f in fields),
                            ", ".join(go_str(d) for d in c["attribute_dtypes"]))]
                continue
            out += ["\testimator(%s, %s, []mojolearn.Option{%s}, %s, %s, %s, %s)" % (
                go_str(c["case"]), go_str(c["estimator"]), opts, "true" if c["fit"] else "false",
                _go_array("F32", xshape, xdata), y, go_str(c["method"] or ""))]
            continue
        r = FORMS["functions"].get(c["path"])
        if r is None or any(k not in r["options"] for k, _kind, _v in c["values"]) or any(
                k not in r["arrays"] for k, *_ in c["arrays"]):
            cross_language.GAPS.append((c["case"], "the Go adapter offers no wrapper of %s taking these values and "
                                                   "arrays" % c["path"]))
            continue
        given = {k: (d, s, data) for k, d, s, data, _pos in c["arrays"]}
        args = [_go_array(*given[n]) if n in given else "nil" for n in r["arrays"]]
        options = ["mojolearn.%s(%s)" % (r["options"][k], _go_option_value(r["params"][k], kind, v))
                   for k, kind, v in c["values"]]
        if c.get("dlpack"):
            # lane w691 (the CPU DLPack element, cross_language.py `_dlpack_case`): each array lent as a kDLCPU tensor
            # by the core (mojolearn.LendDLPack), given as itself (the direct form), closed once after the call (a
            # lend the core refuses is the case's REFUSED line, in its words)
            lend, names = ["\t\tvar lerr error"], []
            for j, n in enumerate(r["arrays"]):
                if n not in given:
                    names.append("nil")
                    continue
                lend += ["\t\tt%d, e%d := mojolearn.LendDLPack(%s, false)" % (j, j, _go_array(*given[n])),
                         "\t\tif e%d != nil && lerr == nil {" % j, "\t\t\tlerr = e%d" % j, "\t\t}"]
                names.append("t%d" % j)
            closes = ["\t\tt%d.Close()" % j for j, n in enumerate(r["arrays"]) if n in given]
            out += ["\t{"] + lend + ["\t\tif lerr != nil {",
                                     "\t\t\tfunction(%s, %s, nil, lerr)" % (go_str(c["case"]), go_str(c["output_name"])),
                                     "\t\t} else {",
                                     "\t\t\to, err := mojolearn.%s(%s)" % (r["go"], ", ".join(names + options)),
                                     "\t\t\tfunction(%s, %s, o, err)" % (go_str(c["case"]), go_str(c["output_name"])),
                                     "\t\t}"] + closes + ["\t}"]
            continue
        # (Go passes a two-value call only as the whole argument list: the answer is named first)
        out += ["\t{", "\t\to, err := mojolearn.%s(%s)" % (r["go"], ", ".join(args + options)),
                "\t\tfunction(%s, %s, o, err)" % (go_str(c["case"]), go_str(c["output_name"])), "\t}"]
    out += _xl_states_go(plans)
    out += ['\tfmt.Printf("XLANG_END\\t%d\\n", run)', "}", ""]
    return "\n".join(out)


def _xl_states_go(plans):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the Go runner, as a Go user
    writes them: `d, err := mojolearn.NewSingleCellData()`, `d.Set(data, nil, ..., slot, key)`, the generated
    AdaptersH5adWriteH5ad / `back, err := AdaptersH5adReadH5ad(AdaptersH5adReadH5adPath(path))` (the container it
    returns), `back.Get(slot, Arg("key", ...))` and its data; `p, err := ImportModel(ImportModelSource(...))`, its Run on
    the input by name and the first item of its per-output list. The names are the ones this template wrote (FORMS,
    go_method_name); the h5ad file goes in a directory the runner makes (os.MkdirTemp) and removes."""
    states = cross_language.state_cases(plans)
    if not states:
        return []
    estimators = {e["name"]: e for e in plans["estimators"]}
    methods = {e["name"]: {m["name"]: m for m in e["methods"]} for e in plans["estimators"]}
    fns, classes = FORMS["functions"], FORMS["estimators"]

    def option(path, core, expr):
        # the function's option of one core value, given a Go expression of a string or of the model
        r = fns[path]
        gotype = _go_option_type(r["params"][core])
        if core in ("adata", "container"):
            # the model itself (write_h5ad's adata; lane w657a: adapters.single_cell.run's container)
            return "mojolearn.%s(%s)" % (r["options"][core], expr)
        return "mojolearn.%s(%s)" % (r["options"][core], expr if gotype == "string" else "mojolearn.Str(%s)" % expr)

    out = ["\t// (lane w651) the state cases' own temporary directory (the h5ad round trip writes its file there)",
           '\tdir, dirErr := os.MkdirTemp("", "xlang_state_")',
           # (audit w651a: used even when the h5ad case is a GAP, so the runner still compiles and prints its other
           # cases; the verdict then fails on the gap by name)
           "\t_, _ = dir, filepath.Join"]
    for c in states:
        out.append("\t// %s" % c["case"])
        if c["form"] == "h5ad":
            need = ("adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "adapters.single_cell.run")
            if any(p not in fns for p in need) or "SingleCellData" not in classes or \
                    any(k not in fns[need[0]]["options"] for k in ("filepath", "adata")) or \
                    "path" not in fns[need[1]]["options"] or \
                    any(k not in fns[need[2]]["options"] for k in ("function", "arguments", "container")):
                cross_language.GAPS.append((c["case"], "the Go adapter writes no write_h5ad, read_h5ad, "
                                                       "adapters.single_cell.run or SingleCellData of these options"))
                continue
            m_set, m_get = methods["SingleCellData"]["set"], methods["SingleCellData"]["get"]
            n_arrays = len(m_set.get("arrays") or [])
            required = [p["name"] for p in m_set.get("params") or [] if p.get("required")]
            parts = c["elements"]
            body = ["\t{", "\t\trun++", "\t\tparts := []string{%s}" % ", ".join(go_str(p[6]) for p in parts),
                    "\t\tback, err := func() (*mojolearn.%s, error) {" % type_name("SingleCellData"),
                    "\t\t\tif dirErr != nil {", "\t\t\t\treturn nil, dirErr", "\t\t\t}",
                    "\t\t\tpath := filepath.Join(dir, %s)" % go_str(c["file"]),
                    "\t\t\tdefer os.Remove(path)",
                    "\t\t\td, err := mojolearn.%s()" % classes["SingleCellData"]["new"],
                    "\t\t\tif err != nil {", "\t\t\t\treturn nil, err", "\t\t\t}", "\t\t\tdefer d.Release()"]
            for slot, key, dtype, rows, cols, data, _part in parts:
                given = {"slot": go_str(slot), "key": go_str(key)}
                if any(r not in given for r in required):
                    cross_language.GAPS.append((c["case"], "SingleCellData.set requires %s" % ", ".join(required)))
                    return []
                # (lane w669) the text element is Go's own list of str, a Labels (the TEXT array it packs once)
                array = ("mojolearn.Labels{%s}" % ", ".join(go_str(v) for v in data)
                         if dtype == cross_language.TEXT_DTYPE else _go_array(dtype, (rows, cols), data))
                body += ["\t\t\tif err := d.%s(%s); err != nil {" % (go_method_name(m_set), ", ".join(
                    [array] + ["nil"] * (n_arrays - 1) + [given[r] for r in required])),
                         "\t\t\t\treturn nil, err", "\t\t\t}"]
            # (lane w657a) one workflow step run by the core on the container (its outputs written into it)
            body += ["\t\t\tif _, err := mojolearn.%s(%s, %s, %s); err != nil {" % (
                fns[need[2]]["go"], option(need[2], "function", go_str(c["step"]["function"])),
                option(need[2], "arguments", go_str(c["step"]["arguments"])), option(need[2], "container", "d")),
                     "\t\t\t\treturn nil, err", "\t\t\t}"]
            body += ["\t\t\tif _, err := mojolearn.%s(%s, %s); err != nil {" % (
                fns[need[0]]["go"], option(need[0], "filepath", "path"), option(need[0], "adata", "d")),
                     "\t\t\t\treturn nil, err", "\t\t\t}",
                     "\t\t\treturn mojolearn.%s(%s)" % (fns[need[1]]["go"], option(need[1], "path", "path")),
                     "\t\t}()",
                     "\t\tif err != nil {", "\t\t\tfor _, p := range parts {", '\t\t\t\trefused(%s, p, err)' % go_str(c["case"]),
                     "\t\t\t}", "\t\t} else {"]
            get_required = [p["name"] for p in m_get.get("params") or [] if p.get("required")]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                given = {"slot": go_str(slot), "key": go_str(key)}
                args = [given[r] for r in get_required] + [
                    'mojolearn.Keyword("%s", mojolearn.Str(%s))' % (k, given[k]) for k in ("slot", "key")
                    if k not in get_required]
                body += ["\t\t\tif r, err := back.%s(%s); err != nil {" % (go_method_name(m_get), ", ".join(args)),
                         "\t\t\t\trefused(%s, %s, err)" % (go_str(c["case"]), go_str(part)),
                         "\t\t\t} else if o, ok := r.Outputs.Get(%s); !ok || o.Array == nil {" % go_str(c["get_output"]),
                         '\t\t\t\trefused(%s, %s, fmt.Errorf("get answered no %s array"))' % (
                             go_str(c["case"]), go_str(part), c["get_output"])]
                if dtype == cross_language.TEXT_DTYPE:
                    # (lane w669) the text element's answer: Go's list of str (a TEXT field reads as Labels), digested
                    # as that list
                    body += ["\t\t\t} else if l, ok := o.Array.(mojolearn.Labels); !ok {",
                             '\t\t\t\trefused(%s, %s, fmt.Errorf("get answered a %%T, not a list of str", o.Array))' % (
                                 go_str(c["case"]), go_str(part)),
                             "\t\t\t} else {", "\t\t\t\tdigestTexts(%s, %s, []string(l))" % (go_str(c["case"]),
                                                                                          go_str(part)),
                             "\t\t\t}"]
                else:
                    body += ["\t\t\t} else {", "\t\t\t\tdigest(%s, %s, o.Array)" % (go_str(c["case"]), go_str(part)),
                             "\t\t\t}"]
            body += ["\t\t\tback.Release()", "\t\t}", "\t}"]
            out += body
        else:
            path = "import_model"
            if path not in fns or "source" not in fns[path]["options"] or "ImportedProgram" not in estimators:
                cross_language.GAPS.append((c["case"], "the Go adapter writes no import_model of a source option"))
                continue
            run = methods["ImportedProgram"]["run"]
            out += ["\t{", "\t\trun++"]
            # (lane w705b) every input of the model, by its name, a dense row-major Tensor of its stated extents
            given = []
            for j, (key, dtype, shape, data) in enumerate(c["inputs"]):
                if data is None:
                    out += ["\t\tx%d := make([]%s, %d)" % (j, GO_ELEM[dtype], cross_language.input_count(shape)),
                            "\t\tfor k := range x%d {" % j, "\t\t\tx%d[k] = %s" % (j, repr(float(c["fill"]))), "\t\t}"]
                else:
                    out.append("\t\tx%d := []%s{%s}" % (j, GO_ELEM[dtype], ", ".join(_go_number(v, dtype) for v in data)))
                given.append("%s: &mojolearn.Tensor[%s]{Extents: []int{%s}, Data: x%d}" % (
                    go_str(key), GO_ELEM[dtype], ", ".join(str(s) for s in shape), j))
            out += ["\t\tp, err := mojolearn.%s(%s)" % (fns[path]["go"], option(path, "source", go_str(c["source"]))),
                    "\t\tif err != nil {", "\t\t\trefused(%s, %s, err)" % (go_str(c["case"]), go_str(c["output"])),
                    "\t\t} else {",
                    "\t\t\to, err := p.%s(map[string]mojolearn.Array{%s})" % (go_method_name(run), ", ".join(given)),
                    "\t\t\tif err != nil {", "\t\t\t\trefused(%s, %s, err)" % (go_str(c["case"]), go_str(c["output"])),
                    "\t\t\t} else if len(o.Items) <= %d || o.Items[%d].Array == nil {" % (c["index"], c["index"]),
                    '\t\t\t\trefused(%s, %s, fmt.Errorf("the run answered no such output in its list %s"))' % (
                        go_str(c["case"]), go_str(c["output"]), c["list"]),
                    "\t\t\t} else {", "\t\t\t\tdigest(%s, %s, o.Items[%d].Array)" % (
                        go_str(c["case"]), go_str(c["output"]), c["index"]),
                    "\t\t\t}", "\t\t\tp.Release()", "\t\t}", "\t}"]
    return out + ["\tif dirErr == nil {", "\t\tos.Remove(dir)", "\t}"]


def render(manifest, conformance, function_conformance=None):
    """The Go files; `function_conformance` is conformance.cases' X records, handed over by gen_adapters.py
    (lane P3-W1B: its cases inline; this template reads no file itself)."""
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    # the manifest is read once (plan.build_plans); everything below renders plans
    plans = plan.build_plans(manifest, conformance, function_conformance)
    FORMS["functions"].clear()
    FORMS["vars"].clear()
    FORMS["estimators"].clear()
    names = Names()
    estimators = estimators_go(plans, names)
    functions, _function_vars = functions_go(plans, names)
    constants = constants_go(plans, names)
    # (lane thin-g1, Layer 3: no conformance_generated_test.go; conformance_cases_test.go reads the one case file)
    files = {PKG + "/estimators_generated.go": estimators,
             PKG + "/functions_generated.go": functions,
             PKG + "/constants_generated.go": constants}
    out = {path: _multi_line_funcs(text) for path, text in files.items()}
    for path, text in out.items():
        no_unused_parameters(path, text)
    out[PKG + "/stub_forms_typed_test.go"] = forms_typed_go(plans)
    # the one-time cross-language identity test's runner (after functions_go: it calls the wrappers FORMS recorded)
    out[cross_language.RUNNERS["go"]] = cross_language_go(plans)
    return out


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every Go operation (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": 'import "github.com/mojolearn/mojolearn/go/mojolearn"',
    "arrays": {
        "dense": "a *mojolearn.Matrix[T] of float32, float64, int32 or int64, row after row in its Data: "
                 "mojolearn.NewMatrix[float32](rows, cols), or mojolearn.Vector(data) for a vector",
        "sparse": "a *mojolearn.CSR", "table": "a *mojolearn.Table", "text": "a mojolearn.Labels, a []string", "absent": "nil"},
    "settings": "a model's as a field of its <Class>Params, the name in PascalCase: mojolearn.KMeansParams{NClusters: "
                "mojolearn.Some(3)}; a function's as an option after its arrays, the function's name and the parameter's: "
                "mojolearn.MetricsR2ScoreForceFinite(true); a method's as mojolearn.Keyword(\"name\", mojolearn.Int(3)), its "
                "weights as mojolearn.SampleWeight(w); one left out takes the default",
    "answers": "a method's one array is a *Matrix and its one number a number; a function answers Outputs, read by name with "
               "Get(\"name\")",
    "errors": "every call returns an error as its last value: a *mojolearn.Error (errors.As) whose text is the library's "
              "message and begins with its class (ValueError, TypeError, ...); its Code() is the stable code "
              "(INVALID_ARGUMENT, NOT_FITTED, ...) and Field(\"argument\") the argument it is "
              "about; Warnings() lists the warnings, whose Details says what each is",
    "lifetime": "the model owns native memory: Release frees it now, the garbage collector's finalizer otherwise; an "
                "input array is read during the call only, except a large array given to a constructor, which the model "
                "keeps until it is released",
    "function_lifetime": "arrays are read during the call only; the outputs are Go memory of the caller",
    "comment": "// %s", "make": "%s\nif err != nil {\n\treturn err\n}", "run": "if err := %s; err != nil {\n\treturn err\n}",
    "keep": "answer, err := %s\nif err != nil {\n\treturn err\n}",
}
#: a field of a generated parameter struct (params_struct): its Go name and its core name (no second, `,decimal`, field of one)
_VIEW_FIELD = re.compile(r"^\t(\w+)\s+\S+\s+`ml:\"([^\",]+)\"", re.M)


def view_entries(plans):
    """The catalog entries this package offers (views.entries), by the offer `render` uses."""
    estimators, left = go_offered(plans)
    functions, functions_left = go_functions(plans)
    OBJECT_ANSWERS.clear()
    OBJECT_ANSWERS.update(plan.object_answers(functions))
    for table in FORMS.values():
        table.clear()
    # (the two whole files, once, as `render` writes them: a name taken in the package leaves an operation out, and the
    # objects' rows name the data of the functions written before them)
    names = Names()
    estimators_go(plans, names)
    text, made = functions_go(plans, names)
    at = text.find("\nvar obj")
    objects = text[at:] if at >= 0 else ""
    out = views.entries(plans, {e["name"]: e for e in estimators if e["name"] not in names.left_estimators},
                        {f["path"]: f for f in functions if f["path"] in made}, left + functions_left,
                        plan.method_bodies(functions), views.object_rows(functions))
    return [dict(entry, wrapped=names.wrapped, text=objects) for entry in out]


def _view_given(arguments, optional=(), fields=""):
    """The arguments of the shortest call of a generated Go function: every declared one but the variadic options, a
    parameter struct as its literal of the `fields` it needs, an array that may be absent (`optional`, core names) as nil."""
    absent = {n.replace("_", "").lower() for n in optional}
    out = []
    for piece in views.split(arguments):
        a = views.argument(piece, "space")
        if a["variadic"]:
            continue
        if a["type"].endswith("Params"):
            out.append("mojolearn.%s{%s}" % (a["type"], fields))
        else:
            out.append("nil" if a["name"].lower() in absent else a["name"])
    return ", ".join(out)


def _view_signature(found):
    return "%s%s) %s" % (found["match"].group(0), found["arguments"], found["after"].rstrip("{").strip())


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS), its declarations read from the text the writers above give."""
    p, where, imports = entry["plan"], "go_template: %s" % entry["path"], VIEW["import"]
    if entry["kind"] == "object":
        new = "New" + go_name(pascal(p["module"]) + pascal(p["name"]), "function")
        found = views.heads(entry["text"], r"^func %s\(" % re.escape(new))
        if not found:
            return None  # (functions_go leaves the objects out with their reason)
        absent = [lower_camel(s["name"]) + "Arg" for s in p["signature"] for is_array, spec in
                  [plan.object_spec(p, s["name"])] if is_array and spec["optional"]]
        methods, typ = [], object_type(entry["class"])
        for m in entry["class"]["kind"]["methods"]:
            method = "Call" if m["name"] == "__call__" else go_name(pascal(m["name"]), "function")
            said = views.head("%s.%s" % (where, m["name"]), entry["text"],
                              r"^func \(o %s\) %s\(" % (re.escape(typ), re.escape(method)))
            methods.append((m["name"], "model.%s(%s)" % (method, _view_given(said["arguments"])), _view_signature(said),
                            said["after"].rstrip("{").strip()))
        return views.object_view(entry, imports, "model, err := mojolearn.%s(%s)" % (
            new, _view_given(found[0]["arguments"], absent)), _view_signature(found[0]), methods)
    names = Names()
    names.wrapped = list(entry["wrapped"])
    if entry["kind"] == "function":
        try:
            go, text = function_name(p), function_go(names, p)[0]
        except (ValueError, KeyError, TypeError):
            return None  # (functions_go leaves it out too, with its reason)
        found = views.head(where, text, r"^func %s\(" % re.escape(go))
        made = (FORMS["functions"].get(p["path"]) or {}).get("options") or {}
        needs = views.function_needs(p)
        given = [_view_given(found["arguments"], [a["name"] for a in p["arrays"] if a["optional"] and a["name"] not in needs])]
        given += ["mojolearn.%s(%s)" % (made[n], lower_camel(n)) for n in needs if n in made]
        return views.view(entry, imports, renamed={n: option for n, option in made.items() if option != go + pascal(n)},
                          calls={"call": "mojolearn.%s(%s)" % (go, ", ".join(g for g in given if g))},
                          signatures={"call": _view_signature(found)},
                          returns={"call": found["after"].rstrip("{").strip()})
    if p["constructs"]:
        text = estimators_go(views.subset(entry), Names())
        new = "New" + type_name(p["constructs"][0]) + pascal(p["constructs"][1])
        if "// LEFT: %s: " % p["name"] in text:
            return None
        found = views.head(where, text, r"^func %s\(" % re.escape(new))
        at = text.find("type %sParams struct {" % new[len("New"):])
        fields = _view_fields(text[at:]) if at >= 0 else {}
        return views.view(entry, imports,
                          "model, err := mojolearn.%s(%s)" % (new, _view_given(found["arguments"], (), _view_needed(p, fields))),
                          signatures={"construct": _view_signature(found)}, renamed=_view_renamed(fields))
    t = type_name(p["name"])
    try:
        text = "\n".join(estimator_go(names, p)[0])
    except (ValueError, KeyError, TypeError):
        return None  # (estimators_go leaves it out too, with its reason)
    written = views.heads(text, r"^func New%s\(" % re.escape(t))
    struct = t + "Params"
    at = text.find("type %s struct {" % struct)
    fields = _view_fields(text[at:]) if at >= 0 else {}
    needed = _view_needed(p, fields)
    if written:
        given, signature = _view_given(written[0]["arguments"], (), needed), _view_signature(written[0])
    elif re.search(r"^var New%s = newOf\[" % re.escape(t), text, re.M):
        # (runtime_params.go newOf: func(p S, more ...Option) (*E, error))
        given = "mojolearn.%s{%s}" % (struct, needed)
        signature = "func New%s(p %s, more ...Option) (*%s, error)" % (t, struct, t)
    elif re.search(r"^var New%s = newPlainOf\[" % re.escape(t), text, re.M):
        given, signature = "", "func New%s(more ...Option) (*%s, error)" % (t, t)
    else:
        raise views.NoDeclaration("%s: the template wrote no New%s" % (where, t))
    calls, signatures, returns = {}, {"construct": signature}, {}
    for name, m in views.shown_methods(p):
        pattern = r"^func \(e \*%s\) %s\(" % (re.escape(t), re.escape(go_method_name(m)))
        # (a method a mixin gives its type has no text of its own: the text method_go writes for its form is its form)
        found = (views.heads(text, pattern) or [views.head("%s.%s" % (where, name), method_go_lines(t, m, "m", []),
                                                           pattern)])[0]
        optional = [x["name"] for x in m["inputs"] + m["arrays"] if x["name"] and x["optional"] and not views.needed(m, x["name"])]
        calls[name] = "model.%s(%s)" % (go_method_name(m), _view_given(found["arguments"], optional))
        signatures[name] = _view_signature(found)
        returns[name] = found["after"].rstrip("{").strip()
    return views.view(entry, imports, "model, err := mojolearn.New%s(%s)" % (t, given), calls, signatures, returns,
                      _view_renamed(fields))


def _view_fields(text):
    """{core name: its field} of the parameter struct that opens `text`."""
    return {core: field for field, core in _VIEW_FIELD.findall(text.split("\n}", 1)[0])}


def _view_needed(p, fields):
    """The fields a construction must give: the required parameters that are no argument of New (a param_grid)."""
    return ", ".join("%s: mojolearn.Some(%s)" % (fields[q["name"]], lower_camel(q["name"])) for q in p["params"]
                     if q["required"] and q["name"] in fields)


def _view_renamed(fields):
    return {core: field for core, field in fields.items() if field != pascal(core)}


class UnusedParameter(Exception):
    """A generated Go function names a parameter its body never reads (lane fix-cpp-args, 2026-12-10: the conformal Fit
    took xTrain and yTrain and sent only fitParamsArrays; Go's compiler says nothing of an unused parameter). Generation
    FAILS naming the function and the parameter. Not a Refused (nothing catches it)."""


#: a Go string, raw string or rune literal (its contents are not code: a key "X_train" is not a use of xTrain)
_GO_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|`[^`]*`|\'(?:\\.|[^\'\\])*\'')
_GO_FUNC_NAME = re.compile(r"\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(")


def _go_code_only(line):
    """`line` as code: its literals emptied, its // and /* */ comments removed (one scan from the left; audit
    fix-cpp-args: a `/* xTrain */` was read as a use)."""
    out, k, n = [], 0, len(line)
    while k < n:
        if line.startswith("//", k):
            break
        if line.startswith("/*", k):
            end = line.find("*/", k + 2)
            out.append(" ")
            k = n if end < 0 else end + 2
            continue
        if line[k] in "\"'`":
            lit = _GO_LITERAL.match(line, k)
            if lit:
                out.append(line[k] * 2)
                k = lit.end()
                continue
        out.append(line[k])
        k += 1
    return "".join(out)


def _go_closing(text, start):
    """The index of the parenthesis closing the one at text[start], or -1."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "(":
            depth += 1
        elif text[k] == ")":
            depth -= 1
            if depth == 0:
                return k
    return -1


def _go_parameter_names(params):
    """The named parameters of a Go parameter list (`a, b Array, opts ...CallOption`: a, b, opts); an unnamed list
    (`Array, error`) or `_` gives none."""
    parts, depth, cur = [], 0, ""
    for ch in params:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    parts = [p for p in parts if p]
    if not any(len(p.split(None, 1)) == 2 for p in parts):
        return []
    return [p.split(None, 1)[0] for p in parts if p.split(None, 1)[0] != "_"]


def unused_parameters(text):
    """Every (line number, function, parameter) of `text`'s top-level functions (gofmt's form: `func` at column 0, a
    body on its header's line or ending at a `}` line of column 0) whose body never names a parameter (the receiver
    excluded). Literals and comments are not uses."""
    lines = text.split("\n")
    found = []
    i = 0
    # (one pass over the emitted lines, at generation: a body found is skipped whole, so the scan is serial by nature)
    while i < len(lines):
        line = _go_code_only(lines[i])
        if not line.startswith("func "):
            i += 1
            continue
        k = 4
        if line[k:].lstrip().startswith("("):
            k = _go_closing(line, line.index("(", k)) + 1
        head = _GO_FUNC_NAME.match(line, k) if k > 0 else None
        close = _go_closing(line, head.end() - 1) if head else -1
        if close < 0:
            # (audit fix-cpp-args: a func whose parameter list does not close on its line would be one the scan cannot
            # see: generation fails rather than pass it unread)
            raise UnusedParameter("go_template: line %d: a func head whose parameter list does not close on its line; "
                                  "the unused-parameter scan reads one-line heads only" % (i + 1))
        j = i
        if line.rstrip().endswith("{"):
            body = []
            while j + 1 < len(lines) and lines[j + 1].rstrip() != "}":
                j += 1
                body.append(_go_code_only(lines[j]))
            body = "\n".join(body)
            j += 1
        else:
            body = line[close + 1:]
        for name in _go_parameter_names(line[head.end():close]):
            if not re.search(r"\b%s\b" % re.escape(name), body):
                found.append((i + 1, head.group(1), name))
        i = j + 1
    return found


def no_unused_parameters(path, text):
    """`text` when no function it defines names a parameter its body does not use; else generation FAILS."""
    unused = unused_parameters(text)
    if unused:
        raise UnusedParameter("go_template: %s: %d named parameter(s) the generated body never sends: %s" % (
            path, len(unused), "; ".join("line %d %s(... %s ...)" % u for u in unused[:20])))
    return text


_ONE_LINE_FUNC = re.compile(r"^(func .*) \{ return (.*) \}$")


def _gofmt_comment(line):
    """A comment line as gofmt leaves it: gofmt (Go 1.19+ doc comments) rewrites a pair of backquotes into a left
    curly quote and a pair of single quotes into a right one, so the schema's reST ``code`` (and a Python '') would
    be rewritten (the build's gofmt.diff: every hunk was a ``...`` in a doc comment). The generator writes Go's own
    forms instead: `code` in single backquotes, and "" for an empty text. Code lines are left alone."""
    if not line.lstrip(" \t").startswith("//"):
        return line
    while "``" in line:
        line = line.replace("``", "`")
    return line.replace("''", '""')


#: go/printer's funcBody: a body written on its header's line stays there when the header's width plus the body's
#: statements' width is at most 100 (maxSize); kept here with a margin of 5 for any width gofmt counts differently
_ONE_LINE_MAX = 95


def _multi_line_funcs(text):
    """Every `func ... { return X }` that gofmt would not keep on one line on three lines: gofmt keeps the one-line
    form only while the header and `return X` together are at most 100 columns wide (go/printer funcBody) and rewrites
    a longer one, so the generated file stays gofmt-clean; a short one stays one line (lane g1-size2: was three lines
    always). Every comment line in gofmt's form (_gofmt_comment)."""
    out = []
    for line in text.split("\n"):
        m = _ONE_LINE_FUNC.match(line)
        if m and len(m.group(1).encode("utf-8")) + len(("return " + m.group(2)).encode("utf-8")) <= _ONE_LINE_MAX:
            out.append(line)
        elif m:
            out.extend([m.group(1) + " {", "\treturn " + m.group(2), "}"])
        else:
            out.append(_gofmt_comment(line))
    return "\n".join(out)
