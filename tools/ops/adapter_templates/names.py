# SPDX-License-Identifier: Apache-2.0
"""THE NAME RULE OF EVERY ADAPTER (lane adapter-names, 2026-12-09).

Every identifier a template writes from a manifest name (an estimator, method, function, constant, module,
attribute, parameter, keyword, table key, struct field, test case field) goes through ONE function of its language
here: `ident(lang, name, kind)` (or the language's own function below, which is the same thing). The function is
deterministic and depends on the name and its kind only, so a name is the same in every file of a language and from
one generation to the next. The words of each language are DATA in this module (RESERVED, ESCAPES, RENAME_SUFFIX),
and `legal(lang, text, kind)` answers whether an emitted text is a legal identifier of that language: the generator
check (tools/ops/check_adapter_names.py) runs it over every identifier every template emits, from the manifest alone.

Cause: two generated adapters did not parse in their own language (Julia exported `Class.method` as written; R wrote
the Python method `repeat` bare, a reserved word), so the adapter could not load at all.

THE RULE, in order (`plain`, then the language's step):
1. a dot (a scoped core name: `Class.method`, `models.config`) joins the parts with the language's SCOPE_JOIN ("__" in
   Python, the form its generated function already had; "_" elsewhere; R keeps the dot, which R names allow);
2. every other character outside [A-Za-z0-9_] (a dash, a space, a non-ASCII letter) becomes "_";
3. a name that starts with a digit (or, where the language needs a letter first, an underscore), or is only
   underscores (a blank or a hole, not a name), takes LEAD[lang] in front ("n3d" for "3d");
4. a name that is still a reserved word of the language (RESERVED) is ESCAPED where the language has an escape for
   that kind of name and the escape keeps the caller's name (Julia var"end" for a keyword argument, R `repeat` and
   "repeat" for an argument or a list key, Lean «attribute» for a binder or field), else RENAMED with the language's
   suffix (RENAME_SUFFIX: Python, C++, Rust, MATLAB, Julia, Lean "_"; Mojo "_value"; Go "Arg"; R "_model" for a
   method or estimator, the convention its base-name clashes already used, "_" for anything else).
A rename is documented where the name is defined: `renamed_doc(core, emitted)` is the sentence every template puts
in the generated docs of a renamed definition ("Its core name is `Class.method`.").

Case conversion (Go's PascalCase, Lean's lowerCamelCase, R's snake_case of a class) stays the template's; it runs on
the result of `plain` and the reserved step runs on its result (`ident` takes the converted name when the template
converts: `ident("go", pascal(...), "method")`). Collisions after conversion are the check's: two core names of one
scope that give one emitted name (case-folded where the scope is a file system: a scope whose name starts with
"file:") fail the generator.
"""
import re
import zlib

LANGS = ("cpp", "go", "julia", "lean", "matlab", "mojo", "python", "r", "rust")

#: THE KINDS of identifier (the check's words; a template names the kind of each identifier it yields)
DEFINITION_KINDS = ("estimator", "method", "function", "constant", "module", "attribute", "type", "file", "object")
VALUE_KINDS = ("param", "keyword", "field", "key", "local", "case_field")
KINDS = DEFINITION_KINDS + VALUE_KINDS

# ---- the words of each language (data) -----------------------------------------------------------------------------

RESERVED = {
    # Python 3.10+ keywords (keyword.kwlist); the soft keywords (match, case, type, _) are legal names
    "python": frozenset({
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
        "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
        "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield"}),
    # R's reserved words (?Reserved)
    "r": frozenset({
        "if", "else", "repeat", "while", "function", "for", "next", "break", "TRUE", "FALSE", "NULL", "Inf", "NaN",
        "NA", "NA_integer_", "NA_real_", "NA_character_", "NA_complex_", "in"}),
    # Julia's keywords (1.9 .. 1.13), the contextual ones included (abstract / mutable / primitive type, outer,
    # public) and the infix words in and isa
    "julia": frozenset({
        "baremodule", "begin", "break", "catch", "const", "continue", "do", "else", "elseif", "end", "export",
        "false", "finally", "for", "function", "global", "if", "import", "let", "local", "macro", "module", "quote",
        "return", "struct", "true", "try", "using", "while", "abstract", "mutable", "primitive", "type", "where",
        "in", "isa", "outer", "public"}),
    # Go's 25 keywords
    "go": frozenset({
        "break", "case", "chan", "const", "continue", "default", "defer", "else", "fallthrough", "for", "func", "go",
        "goto", "if", "import", "interface", "map", "package", "range", "return", "select", "struct", "switch",
        "type", "var"}),
    # Rust's strict and reserved keywords (2021 and 2024 editions) and the weak `union`
    "rust": frozenset({
        "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for", "if", "impl",
        "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "self", "Self", "static",
        "struct", "super", "trait", "true", "type", "unsafe", "use", "where", "while", "async", "await", "dyn",
        "abstract", "become", "box", "do", "final", "macro", "override", "priv", "typeof", "unsized", "virtual",
        "yield", "try", "gen", "union"}),
    # C++23 keywords and alternative tokens
    "cpp": frozenset({
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case", "catch",
        "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval", "constexpr",
        "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype", "default", "delete",
        "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
        "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
        "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
        "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
        "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
        "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq"}),
    # MATLAB / Octave keywords (iskeyword) and the classdef block words
    "matlab": frozenset({
        "break", "case", "catch", "classdef", "continue", "else", "elseif", "end", "for", "function", "global", "if",
        "otherwise", "parfor", "persistent", "return", "spmd", "switch", "try", "while", "properties", "methods",
        "events", "enumeration", "arguments", "unwind_protect", "unwind_protect_cleanup", "end_try_catch",
        "end_unwind_protect", "endfunction", "endif", "endfor", "endwhile", "endswitch", "do", "until"}),
    # Lean 4's keywords and command words (an identifier cannot be one; «name» escapes it)
    "lean": frozenset({
        "abbrev", "at", "attribute", "axiom", "break", "by", "calc", "catch", "class", "continue", "decreasing_by",
        "def", "deriving", "do", "else", "end", "example", "exists", "export", "extends", "finally", "for", "forall",
        "from", "fun", "have", "if", "import", "in", "include", "inductive", "infix", "infixl", "infixr", "instance",
        "let", "local", "macro", "macro_rules", "match", "meta", "mut", "mutual", "namespace", "noncomputable",
        "nomatch", "nofun", "notation", "obtain", "omit", "opaque", "open", "partial", "postfix", "prefix",
        "private", "protected", "public", "repeat", "return", "section", "set_option", "show", "sorry", "structure",
        "suffices", "syntax", "termination_by", "then", "theorem", "try", "universe", "unless", "unsafe", "using",
        "variable", "where", "while", "with", "Type", "Sort", "Prop", "this", "elab", "elab_rules", "initialize",
        "builtin_initialize", "declare_syntax_cat", "nonrec", "unif_hint", "only", "generalizing", "renaming",
        "hiding"}),
    # Mojo's keywords, argument conventions and the words the parser still claims (AGENTS.md part 6: out, read,
    # match, case, fn), and Python's other words
    "mojo": frozenset({
        "out", "read", "match", "case", "ref", "var", "def", "fn", "struct", "mut", "owned", "deinit", "in", "is",
        "not", "and", "or", "if", "elif", "else", "for", "while", "return", "raise", "raises", "try", "except",
        "finally", "pass", "import", "from", "with", "as", "self", "Self", "None", "True", "False", "comptime",
        "trait", "alias", "break", "continue", "lambda", "yield", "global", "imm", "inout", "borrowed", "async",
        "await", "del", "assert", "nonlocal", "let", "class"}),
}

#: Go's predeclared names: legal, but a parameter or local of one shadows the builtin the generated body calls
GO_PREDECLARED = frozenset({
    "any", "append", "bool", "byte", "cap", "clear", "close", "comparable", "complex", "complex64", "complex128",
    "copy", "delete", "error", "false", "float32", "float64", "imag", "int", "int8", "int16", "int32", "int64", "iota",
    "len", "make", "max", "min", "new", "nil", "panic", "print", "println", "real", "recover", "rune", "string",
    "true", "uint", "uint8", "uint16", "uint32", "uint64", "uintptr"})
#: the names Rust's raw form r#name cannot take
RUST_NOT_RAW = frozenset({"self", "Self", "super", "crate", "_"})
#: macros the C and C++ standard headers (and the GNU modes: unix, linux) may define: a C++ name equal to one would
#: not compile
CPP_MACROS = frozenset({
    "NULL", "EOF", "NAN", "INFINITY", "HUGE_VAL", "HUGE_VALF", "HUGE_VALL", "errno", "assert", "stdin", "stdout",
    "stderr", "EXIT_SUCCESS", "EXIT_FAILURE", "BUFSIZ", "FILENAME_MAX", "CHAR_BIT", "CHAR_MAX", "CHAR_MIN", "INT_MAX",
    "INT_MIN", "LONG_MAX", "LONG_MIN", "SIZE_MAX", "RAND_MAX", "INT8_MAX", "INT16_MAX", "INT32_MAX", "INT64_MAX",
    "INT8_MIN", "INT16_MIN", "INT32_MIN", "INT64_MIN", "UINT8_MAX", "UINT16_MAX", "UINT32_MAX", "UINT64_MAX",
    "FLT_MAX", "FLT_MIN", "DBL_MAX", "DBL_MIN", "FLT_EPSILON", "DBL_EPSILON", "M_PI", "M_E", "EDOM", "ERANGE",
    "EILSEQ", "offsetof", "setjmp", "va_arg", "va_start", "va_end", "va_copy", "isnan", "isinf", "isfinite",
    "signbit", "fpclassify", "unix", "linux", "major", "minor", "makedev"})
#: MATLAB's namelengthmax
MATLAB_NAME_MAX = 63

#: how a dotted core name's parts are joined (rule step 1); None keeps the dot (R names allow it)
SCOPE_JOIN = {"python": "__", "r": None, "julia": "_", "go": "_", "rust": "_", "cpp": "_", "matlab": "_",
              "lean": "_", "mojo": "_"}
#: what goes in front of a name that starts with a character the language cannot start a name with (rule step 3)
LEAD = {lang: "n" for lang in LANGS}
#: the kinds whose reserved names are ESCAPED (the caller still writes the core's name), with the escape's form
ESCAPES = {
    "julia": (("param", "keyword", "key"), 'var"%s"'),
    "r": (("param", "keyword", "key", "field", "case_field"), "`%s`"),
    "lean": (("param", "keyword", "field", "case_field", "local"), "«%s»"),
}
#: the suffix a reserved name takes when it is RENAMED (rule step 4): {lang: {kind: suffix, None: the default}}
RENAME_SUFFIX = {
    "python": {None: "_"},
    "r": {None: "_", "method": "_model", "estimator": "_model"},
    "julia": {None: "_"},
    "go": {None: "Arg"},
    "rust": {None: "_"},
    "cpp": {None: "_"},
    "matlab": {None: "_"},
    "lean": {None: "_"},
    "mojo": {None: "_value"},
}

#: a plain identifier of each language (no escape)
PLAIN = {
    "python": re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$"),
    "r": re.compile(r"^(?:[A-Za-z]|\.[A-Za-z_.])[A-Za-z0-9._]*$|^\.$"),
    "julia": re.compile(r"^[A-Za-z_][A-Za-z0-9_!]*$"),
    "go": re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$"),
    "rust": re.compile(r"^(?:[A-Za-z][A-Za-z0-9_]*|_[A-Za-z0-9_]+)$"),
    "cpp": re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$"),
    "matlab": re.compile(r"^[A-Za-z][A-Za-z0-9_]*$"),
    "lean": re.compile(r"^[A-Za-z_][A-Za-z0-9_'!?]*(?:\.[A-Za-z_][A-Za-z0-9_'!?]*)*$"),
    "mojo": re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$"),
}
#: the languages whose first character must be a letter (an underscore start takes LEAD too)
LETTER_FIRST = frozenset({"r", "matlab"})


# ---- the rule ------------------------------------------------------------------------------------------------------


def plain(lang, name):
    """Rule steps 1 to 3: the dots joined, every other non-identifier character "_", a lead before a digit."""
    s = str(name)
    join = SCOPE_JOIN[lang]
    if join is not None:
        s = s.replace(".", join)
    keep = "A-Za-z0-9_" + ("." if join is None else "")
    s = re.sub(r"[^%s]" % keep, "_", s)
    if not s:
        s = LEAD[lang]
    if s[0].isdigit() or (lang in LETTER_FIRST and s[0] in "_.") or not s.strip("_"):
        s = LEAD[lang] + s
    return s


def reserved(lang, name):
    """True when `name` (bare) is a reserved word of `lang` (or, in C++, a standard macro or a reserved form: a
    double underscore, or "_" and a capital; in Go, for a parameter or local, a predeclared name)."""
    if name in RESERVED[lang]:
        return True
    if lang == "cpp":
        return name in CPP_MACROS or "__" in name or bool(re.match(r"^_[A-Z]", name))
    return False


def _suffix(lang, kind):
    table = RENAME_SUFFIX[lang]
    return table.get(kind, table[None])


def ident(lang, name, kind):
    """THE ONE NAME FUNCTION of a language (module note): the emitted identifier of core name `name` of `kind`."""
    if lang not in LANGS:
        raise ValueError("names: no language %r" % (lang,))
    if kind not in KINDS:
        raise ValueError("names: no kind %r" % (kind,))
    s = plain(lang, name)
    if lang == "cpp":
        # C++ reserves every name holding "__" or starting "_" and a capital: one underscore of each run, and a
        # lead before "_X"
        s = re.sub(r"_{2,}", "_", s)
        if re.match(r"^_[A-Z]", s):
            s = LEAD[lang] + s
    if lang == "go" and kind in ("param", "keyword", "local"):
        while s in RESERVED["go"] or s in GO_PREDECLARED:
            s += _suffix(lang, kind)
        return s
    if not reserved(lang, s):
        return _fit_length(lang, s)
    escape = ESCAPES.get(lang)
    if escape and kind in escape[0]:
        return escape[1] % s
    # (Rust: the "_" suffix, the template's rule since lane A3-RUST, not r#name: r# has no form for self / Self /
    # super / crate, and one rule for every name keeps a name stable)
    while reserved(lang, s):
        s += _suffix(lang, kind)
    return _fit_length(lang, s)


def _fit_length(lang, s):
    """MATLAB's namelengthmax: a longer name keeps its first 54 characters, "_" and 8 hex digits of its CRC-32
    (deterministic; two long names of one prefix stay apart)."""
    if lang == "matlab" and len(s) > MATLAB_NAME_MAX:
        return "%s_%08x" % (s[:MATLAB_NAME_MAX - 9], zlib.crc32(s.encode()) & 0xFFFFFFFF)
    return s


def python_ident(name, kind):
    return ident("python", name, kind)


def r_ident(name, kind):
    return ident("r", name, kind)


def julia_ident(name, kind):
    return ident("julia", name, kind)


def go_ident(name, kind):
    return ident("go", name, kind)


def rust_ident(name, kind):
    return ident("rust", name, kind)


def cpp_ident(name, kind):
    return ident("cpp", name, kind)


def matlab_ident(name, kind):
    return ident("matlab", name, kind)


def lean_ident(name, kind):
    return ident("lean", name, kind)


def mojo_ident(name, kind):
    return ident("mojo", name, kind)


def renamed(lang, name, kind):
    """True when `ident` changes the name (an escape keeps it: the caller still writes the core's name)."""
    return bare(lang, ident(lang, name, kind)) != str(name)


def renamed_doc(core, emitted=None):
    """The sentence the generated docs of a renamed definition carry (module note): its core name."""
    return "Its core name is `%s`." % core


def renamed_note(core, emitted, shown=None):
    """`renamed_doc` after a space, where a definition's name is not the one its core name has here (`core`), or "". `shown`:
    the name the sentence gives where it is another (a method's with its class)."""
    return "" if emitted == core else " " + renamed_doc(shown or core)


# ---- one scope's names ----------------------------------------------------------------------------------------------


class Refused(Exception):
    """A name or a value that a language's template cannot express: what asks for it is listed as not offered, with these words,
    never dropped in silence."""


class NameClash(RuntimeError):
    """A core name that meets a name of the language's hand-written runtime: generation FAILS, naming both sides. Never a silent
    rename and never a line of what is not offered (no caller catches it: it is not a Refused nor a ValueError): the runtime's
    member is renamed, it is the adapter's own word; the core keeps its name."""


def take(taken, name, what, refusal, others=()):
    """Takes `name` for `what` in a scope, `taken` {name: what has it}, or the first of `others` (the second names a language
    gives) that is free, and answers it; where none is, raises `refusal(what has `name`)`."""
    for given in (name,) + tuple(others):
        if given not in taken:
            taken[given] = what
            return given
    raise refusal(taken[name])


# ---- the check's side ----------------------------------------------------------------------------------------------


def bare(lang, text):
    """The name an emitted text stands for: an escape removed (var"x", `x`, «x», r#x, a quoted list key "x")."""
    t = str(text)
    if lang == "julia" and t.startswith('var"') and t.endswith('"'):
        return t[4:-1]
    if lang == "r" and len(t) >= 2 and t[0] == t[-1] and t[0] in "`\"":
        return t[1:-1]
    if lang == "lean" and t.startswith("«") and t.endswith("»"):
        return t[1:-1]
    if lang == "rust" and t.startswith("r#"):
        return t[2:]
    return t


def legal(lang, text, kind):
    """None when `text` is a legal identifier of `lang` for an identifier of `kind`, else the reason in words."""
    t = str(text)
    if lang not in LANGS:
        return "no language %r" % lang
    if lang == "julia" and t.startswith('var"'):
        if kind not in ESCAPES["julia"][0]:
            return "a %s is never written var\"...\" (only a keyword argument or a NamedTuple key)" % kind
        return None if re.match(r'^var"[^"\\$]+"$', t) else "not a Julia var\"...\" name"
    if lang == "r" and t[:1] in "`\"":
        if t[:1] == '"' and kind not in ("key", "case_field", "field"):
            return "only a list key is written quoted"
        if kind not in ESCAPES["r"][0]:
            return "a %s is never back-quoted (a caller would have to back-quote it too)" % kind
        return None if re.match(r'^([`"])[^`"\\]+\1$', t) else "not a quoted R name"
    if lang == "lean" and t.startswith("«"):
        return None if re.match(r"^«[^«»]+»$", t) else "not a Lean «...» name"
    if lang == "rust" and t.startswith("r#"):
        b = t[2:]
        if b in RUST_NOT_RAW:
            return "r#%s is not a Rust name (self, Self, super and crate have no raw form)" % b
        return None if PLAIN["rust"].match(b) else "not a Rust raw identifier"
    if not t.isascii() or not PLAIN[lang].match(t):
        return "not a %s identifier (characters)" % lang
    parts = t.split(".") if lang == "lean" else [t]
    for p in parts:
        if reserved(lang, p):
            return "%s is a reserved word of %s" % (p, lang)
    if lang == "go" and kind in ("param", "keyword", "local") and t in GO_PREDECLARED:
        return "%s is Go's predeclared %s: a %s of that name shadows it" % (t, t, kind)
    if lang == "matlab" and len(t) > MATLAB_NAME_MAX:
        return "longer than MATLAB's %d characters" % MATLAB_NAME_MAX
    if not t.strip("_"):
        return "%r is no name (only underscores: a blank or a hole)" % t
    return None


def fold(scope, text, lang):
    """The form two names of one scope are compared in: case-folded where the scope is a file system ("file:...":
    MATLAB's one file per name on a case-insensitive file system), the bare name elsewhere."""
    b = bare(lang, text)
    return b.casefold() if str(scope).startswith("file:") else b
