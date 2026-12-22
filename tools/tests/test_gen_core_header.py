# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_core_header.py: capi/mojolearn_core.h generated from capi/mojolearn_core.h.in, the `#|` C blocks
beside the library root's @export functions and capi/capi_abi.mojo CAPI_ABI_VERSION. The reader of the Mojo exports
(names, arguments across lines, Int words only, the block above each), the C block grammar (documentation, the one
prototype layout, `@renamed`), the refusal of a function the template or the library misses, names twice or names
wrongly (an export it lacks, an internal entry, another argument count or name), the C-type rule, the render, --check
on a temporary checkout, and the checked-in header against its own inputs. Reads files only; compiles nothing.

    python3 -m pytest -q tools/tests/test_gen_core_header.py
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gen_core_header", ROOT / "tools" / "ops" / "gen_core_header.py")
gch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gch)

MOJO = '''# SPDX-License-Identifier: Apache-2.0
"""a library root for the test: `@export ... abi("C")` in a docstring is no export"""


#| /* the version */
#| int64_t mojolearn_core_abi_version(void);
@export
def mojolearn_core_abi_version() abi("C") -> Int:
    return 15


#| int64_t mojolearn_member_new(int64_t family, const double *params, int64_t n_params,
#|                              int64_t device, int64_t *state);
@export
def mojolearn_member_new(family: Int, params: Int, n_params: Int,
                         device: Int, state: Int) abi("C") -> Int:
    return 0


#| int64_t mojolearn_model_format(const void *bytes, int64_t length, int64_t *len);
#|@renamed 2 len out_length
@export
def mojolearn_model_format(bytes: Int, length: Int, out_length: Int) abi("C") -> Int:
    return 0


@export
def mojolearn_internal_probe(word: Int) abi("C") -> Int:
    return 0


def _helper(x: Int) -> Int:
    return x
'''
TEMPLATE = """@# a test template
 *
 * a test header
 */
/* ---- info ---------- */
@abi
@function mojolearn_core_abi_version
@function mojolearn_member_new
@function mojolearn_model_format
#endif
"""
ABI = "comptime CAPI_ABI_VERSION = 15\n"
INTERNAL = {"mojolearn_internal_probe": 1}


def problems(mojo=MOJO, template=TEMPLATE, abi=ABI):
    return gch.build(mojo, template, abi, INTERNAL)[1]


def test_the_exports_are_read_across_lines_with_their_argument_names_and_blocks():
    exports, found = gch.parse_exports(MOJO)
    assert found == []
    assert list(exports) == ["mojolearn_core_abi_version", "mojolearn_member_new", "mojolearn_model_format",
                             "mojolearn_internal_probe"]
    assert exports["mojolearn_member_new"]["args"] == ["family", "params", "n_params", "device", "state"]
    assert exports["mojolearn_core_abi_version"]["args"] == []
    assert MOJO.splitlines()[exports["mojolearn_member_new"]["line"] - 1].startswith("def mojolearn_member_new(")
    assert exports["mojolearn_core_abi_version"]["block"] == ["#| /* the version */",
                                                              "#| int64_t mojolearn_core_abi_version(void);"]
    assert exports["mojolearn_internal_probe"]["block"] == []


def test_an_export_of_another_mojo_type_or_without_abi_c_is_refused():
    _, found = gch.parse_exports(MOJO.replace("device: Int", "device: Float64"))
    assert any("argument device is Float64" in p for p in found)
    _, found = gch.parse_exports(MOJO.replace('state: Int) abi("C") -> Int', 'state: Int) abi("C") -> Bool'))
    assert any("returns Bool" in p for p in found)
    _, found = gch.parse_exports(MOJO.replace('def mojolearn_model_format(bytes: Int, length: Int, out_length: Int) '
                                              'abi("C")', 'def mojolearn_model_format(bytes: Int, length: Int, '
                                              'out_length: Int)'))
    assert any("@export mojolearn_model_format is not" in p for p in found)


def test_the_inputs_render_the_header():
    data, found = gch.build(MOJO, TEMPLATE, ABI, INTERNAL)
    assert found == []
    assert gch.render(data) == "\n".join([
        gch.SPDX_LINE, gch.GENERATED_LINES[0], gch.GENERATED_LINES[1],
        " *", " * a test header", " */",
        "/* ---- info ---------- */",
        "#define MOJOLEARN_CORE_ABI_VERSION 15",
        "/* the version */",
        "int64_t mojolearn_core_abi_version(void);",
        "int64_t mojolearn_member_new(int64_t family, const double *params, int64_t n_params,",
        "                             int64_t device, int64_t *state);",
        "int64_t mojolearn_model_format(const void *bytes, int64_t length, int64_t *len);",
        "#endif"]) + "\n"
    # the model the adapter templates read: text, abi and function items
    kinds = [next(iter(k for k in ("text", "abi", "function") if k in item)) for item in data["items"]]
    assert kinds == ["text", "abi", "function", "function", "function", "text"]
    new = data["items"][3]
    assert new["args"] == [["int64_t family", "const double *params", "int64_t n_params"],
                           ["int64_t device", "int64_t *state"]] and "indent" not in new and "doc" not in new
    assert data["items"][4]["renamed"] == [{"position": 2, "c": "len", "export": "out_length"}]
    # another continuation indent is kept as the item's "indent"
    data, found = gch.build(MOJO.replace("#|                              int64_t device", "#|     int64_t device"),
                            TEMPLATE, ABI, INTERNAL)
    assert found == [] and data["items"][3]["indent"] == 4
    assert "\n    int64_t device, int64_t *state);\n" in gch.render(data)


def test_the_abi_number_is_read_from_capi_abi():
    data, found = gch.build(MOJO, TEMPLATE, "comptime CAPI_ABI_VERSION = 16\n", INTERNAL)
    assert found == [] and "#define MOJOLEARN_CORE_ABI_VERSION 16\n" in gch.render(data)
    assert any("no `comptime CAPI_ABI_VERSION" in p for p in problems(abi="comptime OTHER = 1\n"))


def test_an_exported_function_the_template_does_not_place_or_without_a_block_is_refused():
    assert any("exports mojolearn_member_new, which" in p and "@function mojolearn_member_new" in p
               for p in problems(template=TEMPLATE.replace("@function mojolearn_member_new\n", "")))
    bare = MOJO.replace("#| int64_t mojolearn_member_new(int64_t family, const double *params, int64_t n_params,\n"
                        "#|                              int64_t device, int64_t *state);\n", "")
    assert any("exports mojolearn_member_new with no C block" in p for p in problems(mojo=bare))


def test_a_template_line_the_library_does_not_export_or_names_twice_is_refused():
    found = problems(template=TEMPLATE.replace("#endif", "@function mojolearn_member_gone\n#endif"))
    assert any("does not @export mojolearn_member_gone" in p for p in found)
    found = problems(template=TEMPLATE.replace("#endif", "@function mojolearn_member_new\n#endif"))
    assert any("@function mojolearn_member_new twice" in p for p in found)
    assert any("is no template line" in p for p in problems(template=TEMPLATE.replace("@abi", "@abi 15")))
    assert any("0 `@abi` lines" in p for p in problems(template=TEMPLATE.replace("@abi\n", "")))


def test_an_internal_export_stays_out():
    found = problems(template=TEMPLATE.replace("#endif", "@function mojolearn_internal_probe\n#endif"))
    assert any("INTERNAL entry" in p for p in found)
    blocked = MOJO.replace("@export\ndef mojolearn_internal_probe",
                           "#| int64_t mojolearn_internal_probe(int64_t word);\n@export\ndef mojolearn_internal_probe")
    assert any("a C block over the INTERNAL entry mojolearn_internal_probe" in p for p in problems(mojo=blocked))


def test_a_stray_or_malformed_block_line_is_refused():
    stray = MOJO.replace("def _helper", "#| /* a stray C line */\n\ndef _helper")
    assert any("a `#|` line that is no C block" in p for p in problems(mojo=stray))
    odd = MOJO.replace("#| /* the version */", "#|/* the version */")
    assert any("is neither `#| <text>`" in p for p in problems(mojo=odd))
    no_proto = MOJO.replace("#| int64_t mojolearn_core_abi_version(void);\n", "")
    assert any("has no prototype line" in p for p in problems(mojo=no_proto))
    other = MOJO.replace("#| int64_t mojolearn_core_abi_version(void);", "#| int64_t mojolearn_core_version(void);")
    assert any("is not mojolearn_core_abi_version's" in p for p in problems(mojo=other))
    loose = MOJO.replace("int64_t family, const double *params", "int64_t family,  const double *params")
    assert any("not in the one layout" in p or "is not a C declaration" in p for p in problems(mojo=loose))
    ragged = MOJO.replace("#|                              int64_t device, int64_t *state);",
                          "#|                              int64_t device,\n#|                             "
                          "int64_t *state);")
    assert any("not in the one layout" in p for p in problems(mojo=ragged))
    unclosed = MOJO.replace("int64_t *len);", "int64_t *len)")
    assert any("does not end with ');'" in p for p in problems(mojo=unclosed))


def test_another_argument_count_or_name_is_refused_and_renamed_must_map_something():
    found = problems(mojo=MOJO.replace("int64_t device, int64_t *state);", "int64_t device);"))
    assert any("takes 4 arguments, its export" in p and "5" in p for p in found)
    found = problems(mojo=MOJO.replace("const double *params", "const double *weights"))
    assert any("argument 1 weights is params in its export" in p for p in found)
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length\n", ""))
    assert any("argument 2 len is out_length in its export" in p and "#|@renamed 2 len out_length" in p for p in found)


def test_a_renamed_line_is_exact_and_refused_when_stale():
    # audit w14xa: position and both names must hold; a moved argument, a changed name on either side, a position
    # past the end, a position named twice or an identity entry is refused
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length", "#|@renamed 1 len out_length"))
    assert any("`@renamed` argument 1 is len -> out_length" in p and "stale" in p for p in found)
    assert any("argument 2 len is out_length in its export" in p for p in found)
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length", "#|@renamed 2 len out_len"))
    assert any("`@renamed` argument 2 is len -> out_len" in p and "out_length" in p for p in found)
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length", "#|@renamed 2 len out_length\n#|@renamed 7 x y"))
    assert any("names argument 7, which mojolearn_model_format does not have: stale" in p for p in found)
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length", "#|@renamed 2 len out_length\n"
                                                                     "#|@renamed 2 len out_length"))
    assert any("names argument 2 twice" in p for p in found)
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length", "#|@renamed 2 len out_length\n"
                                                                     "#|@renamed 0 bytes bytes"))
    assert any("maps bytes to itself" in p for p in found)
    found = problems(mojo=MOJO.replace("#|@renamed 2 len out_length", "#|@renamed two len out_length"))
    assert any("is neither `#| <text>`" in p for p in found)


def test_every_export_form_the_full_form_does_not_read_is_refused():
    # audit w14xa: an @export the full form does not read is never skipped silently
    forms = [MOJO.replace("@export\ndef mojolearn_model_format", '@export("x")\ndef mojolearn_model_format'),
             MOJO.replace("@export\ndef mojolearn_model_format", "@export\nfn mojolearn_model_format"),
             MOJO.replace("@export\ndef mojolearn_model_format", "@export\n# a note\ndef mojolearn_model_format"),
             MOJO.replace("@export\ndef mojolearn_model_format", "@export\ndef ml_model_format"),
             MOJO.replace("length: Int, out_length", "length: Int = 0, out_length"),
             MOJO.replace("def _helper", "@export\ndef _helper")]
    for text in forms:
        exports, found = gch.parse_exports(text)
        assert any("is not `@export` over" in p or "is not `name: Type`" in p for p in found), text


def test_a_line_naming_a_function_outside_a_comment_is_refused():
    found = problems(template=TEMPLATE.replace("#endif", "void mojolearn_member_gone(void);\n#endif"))
    assert any("outside a comment" in p for p in found)
    assert problems(template=TEMPLATE.replace(" * a test header", " * mojolearn_member_new(...) makes a member")) == []
    found = problems(template=TEMPLATE.replace("#endif", "int64_t mojolearn_member_new(int64_t family);\n#endif"))
    assert any("declares a function" in p for p in found)
    found = problems(template=TEMPLATE.replace("#endif", "#define MOJOLEARN_CORE_ABI_VERSION 16\n#endif"))
    assert any("it is the `@abi` line" in p for p in found)
    found = problems(mojo=MOJO.replace("#| /* the version */", "#| #define MOJOLEARN_CORE_ABI_VERSION 16"))
    assert any("it is the `@abi` line" in p for p in found)


def test_a_by_value_argument_must_be_int64():
    assert any("n_params is passed by value as double" in p
               for p in problems(mojo=MOJO.replace("int64_t n_params,", "double n_params,")))
    assert any("passed by value as int" in p for p in problems(mojo=MOJO.replace("int64_t n_params,", "int n_params,")))
    assert any("is not a C declaration" in p for p in problems(mojo=MOJO.replace("int64_t n_params,", "n_params,")))


def test_a_mojo_define_is_written_from_its_constant_and_a_typed_one_is_refused():
    # (2026-12-15: a constant is typed once, in Mojo; check_capi_header.py `mirror` says which constant a define mirrors)
    constants = {"MOJOLEARN_OP_FIT": 3, "MOJOLEARN_DTYPE_BOOL": 16, "MOJOLEARN_MODE_DEFAULT": -1,
                 "MOJOLEARN_OP_GONE": "MOJOLEARN_OP_GONE mirrors MEMBER_OP_GONE, which core/member_abi.mojo does not "
                                      "define as `comptime MEMBER_OP_GONE = <n>`"}

    def resolve(define):
        return constants.get(define)

    template = TEMPLATE.replace("@abi\n", "@abi\n#define MOJOLEARN_OP_FIT @mojo\n#define MOJOLEARN_DTYPE_BOOL @mojo"
                                          "          /* one byte */\n#define MOJOLEARN_MODE_DEFAULT @mojo\n"
                                          "#define MOJOLEARN_SHAPE_MAX 8\n")
    data, found = gch.build(MOJO, template, ABI, INTERNAL, resolve)
    assert found == []
    assert ("\n#define MOJOLEARN_CORE_ABI_VERSION 15\n#define MOJOLEARN_OP_FIT 3\n#define MOJOLEARN_DTYPE_BOOL 16"
            "          /* one byte */\n#define MOJOLEARN_MODE_DEFAULT -1\n#define MOJOLEARN_SHAPE_MAX 8\n") in gch.render(data)
    # the model the adapter generators read carries the value, never the mark
    assert not any("@mojo" in line for item in data["items"] for line in item.get("text", []))
    # a number typed where its constant gives it; a mark with no constant; a constant Mojo does not define; no sources
    _, found = gch.build(MOJO, template.replace("MOJOLEARN_OP_FIT @mojo", "MOJOLEARN_OP_FIT 3"), ABI, INTERNAL, resolve)
    assert any("MOJOLEARN_OP_FIT types its number" in p for p in found)
    _, found = gch.build(MOJO, template.replace("MOJOLEARN_SHAPE_MAX 8", "MOJOLEARN_SHAPE_MAX @mojo"), ABI, INTERNAL,
                         resolve)
    assert any("MOJOLEARN_SHAPE_MAX holds `@mojo` but mirrors no Mojo constant" in p for p in found)
    _, found = gch.build(MOJO, template.replace("MOJOLEARN_OP_FIT @mojo", "MOJOLEARN_OP_GONE @mojo"), ABI, INTERNAL,
                         resolve)
    assert any("which core/member_abi.mojo does not define" in p for p in found)
    _, found = gch.build(MOJO, template, ABI, INTERNAL)
    assert any("no Mojo constants were read" in p for p in found)


def test_a_mojo_constant_is_read_only_as_one_decimal():
    # (the header's values are written from this reader: a constant in another spelling is not read, so a define that
    # mirrors it is refused by name, never written from the digits before an operator)
    text = ("comptime A = 3\ncomptime B = -1  # a comment\ncomptime C = 2 + A\ncomptime D = 1 << 44\n"
            "comptime E = 0x10\ncomptime F: Int = 5\ncomptime G = Int64(7)\ncomptime H = A\n    comptime I = 9\n"
            "comptime J = 1.5\n")
    assert gch._check_module().comptimes(text) == {"A": 3, "B": -1}


def test_the_real_mirror_resolves_a_define_by_its_mojo_constant():
    resolve = gch.mojo_constants(ROOT / "src")
    assert isinstance(resolve("MOJOLEARN_OP_FIT"), int) and isinstance(resolve("MOJOLEARN_DTYPE_BOOL"), int)
    assert resolve("MOJOLEARN_RESULT_FIELD_WORDS") == 15 and resolve("MOJOLEARN_FEATURES_VECTOR") == -1
    assert resolve("MOJOLEARN_SHAPE_MAX") is None and resolve("MOJOLEARN_CORE_H") is None


def test_every_hand_written_runtime_pins_the_librarys_interface_version():
    # lane w701a: the Python and Go runtimes state the version they are written against and refuse another; both still
    # said 16 when the library, header and generated files went to 17, so `import mojolearn` refused and the Go
    # package did not compile. (R, C++, MATLAB, Lean and Julia read it from the header or a generated file.)
    import re

    def number(path, pattern):
        found = re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)
        assert len(found) == 1, (path, found)
        return int(found[0])

    version = number("src/capi/capi_abi.mojo", r"^comptime CAPI_ABI_VERSION = (\d+)")
    for path, pattern in (("python_capi/mojolearn_capi/_runtime.py", r"^RUNTIME_ABI = (\d+)$"),
                          ("go/mojolearn/runtime.go", r"^const runtimeABI = (\d+)$"),
                          ("rust/mojolearn/src/runtime.rs", r"MOJOLEARN_CORE_ABI_VERSION == (\d+)\);")):
        assert number(path, pattern) == version, path


def _checkout(tmp_path, mojo=MOJO, template=TEMPLATE):
    capi = tmp_path / "src" / "capi"
    capi.mkdir(parents=True)
    # the temporary library's internal entry is one check_capi_header.py INTERNAL_EXPORTS names (the generator reads
    # that list from the check itself)
    (capi / "mojolearn_core_capi.mojo").write_text(mojo.replace("mojolearn_internal_probe", "mojolearn_verify_multi_gpu"
                                                                ).replace("(word: Int)", "(a: Int, b: Int)"))
    (capi / "mojolearn_core.h.in").write_text(template)
    (capi / "capi_abi.mojo").write_text(ABI)
    return capi / "mojolearn_core.h"


def test_check_fails_on_a_stale_header_and_passes_once_written(tmp_path, capsys):
    header = _checkout(tmp_path)
    assert gch.main(["--root", str(tmp_path), "--check"]) == 1  # no header yet
    assert "differs" in capsys.readouterr().out
    assert gch.main(["--root", str(tmp_path)]) == 0
    assert header.read_text().startswith(gch.SPDX_LINE + "\n" + gch.GENERATED_LINES[0] + "\n")
    assert gch.main(["--root", str(tmp_path), "--check"]) == 0
    out = capsys.readouterr().out
    assert "gen_core_header: 3 functions, 0 problems, 0 files differ" in out
    header.write_text(header.read_text().replace("int64_t n_params", "int64_t count"))
    assert gch.main(["--root", str(tmp_path), "--check"]) == 1
    assert "1 files differ" in capsys.readouterr().out


def test_check_fails_on_an_input_problem_and_writes_nothing(tmp_path, capsys):
    header = _checkout(tmp_path, template=TEMPLATE.replace("@function mojolearn_member_new\n", ""))
    assert gch.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "CORE_HEADER" in out and "1 files differ" in out
    assert not header.exists()


def test_the_checked_in_header_is_what_its_inputs_give():
    data, found = gch.model(ROOT / "src")
    assert found == []
    assert gch.render(data) == (ROOT / "src" / gch.HEADER).read_text(encoding="utf-8")
    assert sum(1 for item in data["items"] if "function" in item) >= 100  # (113 on 2026-12-15)
