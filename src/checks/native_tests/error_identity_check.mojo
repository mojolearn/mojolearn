# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A REFUSAL IS, FROM ITS WORDS (core/error_identifiers.mojo through core/refusal_result.mojo; lane w1212, 2026-12-31):
one refusal of every identifier as its site words it, and the fields read from it. The verify's tests raise eleven of the
identifiers through the C interface (core/schema/verify_lanes.d/error_identifiers_w1212.json); the two a caller cannot make
a whole, installed library raise on purpose are held here alone: INTERNAL and LIBRARY_NOT_FOUND.

Light: strings in memory; no fit, no device; nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.error_identifiers import error_identity, error_rows
from core.refusal_fields import refusal_field
from core.refusal_result import refusal_result_fields, notice_result_fields
from core.result_array import ResultArray


def _value(fields: List[ResultArray], name: String) raises -> String:
    """The text of the one field `name` of a refusal's RESULT."""
    var found = String("")
    var seen = 0
    for i in range(len(fields)):  # small-loop(a refusal's fields)
        if fields[i].name == name:
            var bytes = List[UInt8]()
            for b in range(len(fields[i].data) - 1):  # small-loop(one field's bytes, less its NUL)
                bytes.append(fields[i].data[b])
            found = String(StringSlice(unsafe_from_utf8=Span(bytes)))
            seen += 1
    require(seen == 1, "one field '" + name + "', found " + String(seen))
    return found^


def _is(text: String, error: String) raises:
    var got = _value(refusal_result_fields(text), String("error"))
    require(got == error, "'" + text + "' is " + error + ", got " + got)


def test_every_identifier_has_a_refusal() raises:
    var said: List[String] = [
        "INVALID_ARGUMENT|ValueError: x must be finite",
        "UNSUPPORTED_OPERATION|NotImplementedError: `poly_order` is not supported.",
        "NO_DEVICE_FORM|NotImplementedError: mojolearn core: fft.fft has no kernel on this library's column (cpu identical); it runs on a GPU column: load libmojolearn_core_<target>_identical (or _fast) beside this library",
        "UNSUPPORTED_GRADIENT|ValueError: Session.cross_entropy: no derivative with respect to weight is implemented, and the tensor given requires a gradient.",
        "NOT_CONVERGED|LinAlgError: mojolearn.linalg.eigh_tridiagonal: the eigenvalue computation did not converge",
        "OUT_OF_MEMORY|RuntimeError: CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY",
        "NOT_FITTED|RuntimeError: this estimator is not fitted yet",
        "NO_VERIFICATION_EVIDENCE|AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so there is nothing to compare",
        "INTERNAL|ValueError: mojolearn: internal error (please report it): a tree query's r values end early",
        "IO_ERROR|FileNotFoundError: no file /tmp/a.onnx",
        "WRONG_STATE|RuntimeError: this Ridge has been closed",
        "VERIFICATION_FAILED|CrossVendorMismatch: worker 1 disagrees at step 3",
        "LIBRARY_NOT_FOUND|RuntimeError: mojolearn core: the family unit 'image' of this library could not be loaded (/x/lib.so): no such file; it is installed beside the library",
    ]
    var rows = error_rows()
    require(len(said) == len(rows), "one refusal for each of the " + String(len(rows)) + " identifiers")
    for i in range(len(said)):  # small-loop(the identifiers)
        var parts = said[i].split("|")
        require(rows[i].startswith(String(parts[0]) + "|" + String(i + 1) + "|"), "row " + String(i) + ": " + rows[i])
        _is(String(parts[1]), String(parts[0]))
    _is(String("RuntimeError: mojolearn core: a dense matrix is shorter than its shape"), String("INTERNAL"))
    _is(String("a text of no class word"), String("INTERNAL"))


def test_a_runtime_error_a_caller_can_act_on_is_not_internal() raises:
    # (each identifier once per kind of site: a class word alone, RuntimeError or ValueError, would have said another)
    _is(String("RuntimeError: structure and input must have equal rank"), String("INVALID_ARGUMENT"))
    _is(String("QhullError: QH6214 qhull input error: not enough points to construct initial simplex"), String("INVALID_ARGUMENT"))
    _is(String("RuntimeError: step() has already been called since the last update()."), String("WRONG_STATE"))
    _is(String("ValueError: this session is closed"), String("WRONG_STATE"))
    _is(String("RuntimeError: Root-finding calculation failed"), String("NOT_CONVERGED"))
    _is(String("ValueError: mojolearn IVFIndex: call fit (or load) before extend"), String("NOT_FITTED"))
    _is(String("RuntimeError: this build has no training device arrays (identical GPU builds only)"), String("NO_DEVICE_FORM"))
    # and one part of the library contradicting another is internal, whatever class word it got
    _is(String("ValueError: linalg native ABI: invalid gemm address count"), String("INTERNAL"))
    _is(String("RuntimeError: geostat function entry: the request layout differs"), String("INTERNAL"))


def _argument(reason: String, names: List[String]) raises -> String:
    var e = error_identity("ValueError: " + reason, String("ValueError"), String("f"), names)
    return e.argument.copy()


def test_an_argument_is_named_only_where_the_words_are_about_it() raises:
    var names: List[String] = ["a", "x", "y", "n", "axis"]
    # the check that refused states it: the words begin with it, whatever they say after
    require(_argument(String("x must be less than y, got 3"), names) == "x", "x before y")
    require(_argument(String("mojolearn core C API: f: `axis` takes an int"), names) == "axis", "after two prefixes")
    require(_argument(String("f() got multiple values for argument 'n'"), names) == "n", "Python's call error")
    # the words hold exactly one name, as a whole word
    require(_argument(String("the rows of y sum to 0"), names) == "y", "one name")
    # they hold two: none is answered
    require(_argument(String("the rows of x and of y differ in number"), names) == "", "two names")
    # no name: "a" the article, a part of a word, what the caller gave
    require(_argument(String("a singular matrix has no inverse; its axes differ"), names) == "", "no name")
    require(_argument(String("give a float, got 'x'"), names) == "", "the caller's value")


def test_what_a_warning_is() raises:
    var fields = notice_result_fields(String("Maximum number of iterations 7 reached. Increase it to improve convergence."),
                                      String("NMF"))
    require(_value(fields, String("error")) == "NOT_CONVERGED" and _value(fields, String("operation")) == "NMF"
            and _value(fields, String("see")) == "mojolearn describe NMF", "a fit that stopped early")
    require(_value(fields, String("reason")).startswith("Maximum number of iterations 7 reached."), "its words")
    var other = notice_result_fields(String("Gram matrix was provided but X was centered to fit intercept"), String(""))
    require(_value(other, String("error")) == "" and _value(other, String("see")) == "", "a warning about something else")


def test_an_argument_and_what_it_takes() raises:
    var names: List[String] = ["alpha", "tol", "X"]
    var e = error_identity(String("ValueError: The 'tol' parameter of Lasso must be a float in the range [0.0, inf). Got -1 instead."),
                           String("ValueError"), String("Lasso.fit"), names)
    require(e.operation == "Lasso.fit" and e.argument == "tol" and e.supported == "a float in the range [0.0, inf)"
            and e.see == "mojolearn describe Lasso.fit", "tol: '" + e.argument + "' takes '" + e.supported + "', see " + e.see)
    # a name inside another word, or said of nothing, is no argument
    var none = error_identity(String("ValueError: Xs and alphabet differ"), String("ValueError"), String("Lasso.fit"), names)
    require(none.argument == "" and none.supported == "", "no argument, got '" + none.argument + "'")
    var extra = error_identity(String("TypeError: Lasso.fit() got an unexpected keyword argument 'tolerance'"),
                               String("TypeError"), String(""), names)
    require(extra.operation == "Lasso.fit" and extra.argument == "tolerance", "an unexpected keyword: '" + extra.operation
            + "', '" + extra.argument + "'")


def _suggests(text: String, names: List[String], given: String, nearest: String, supported: String, instead: String) raises:
    """One refusal's alternatives (core/error_identifiers.mojo `_say_alternatives`), each worked out from its words by hand."""
    var e = error_identity("ValueError: " + text, String("ValueError"), String("f"), names)
    require(e.given == given and e.nearest == nearest and e.supported == supported and e.instead == instead, "'" + text + "': given '"
            + e.given + "', nearest '" + e.nearest + "', supported '" + e.supported + "', instead '" + e.instead + "'")


def test_a_refusal_suggests_what_to_give_instead() raises:
    var names: List[String] = ["tol", "max_iter", "method"]
    # a text that is none of the words: the nearest by its letters, letter case apart (slsqb is one letter from slsqp)
    _suggests(String("f: method 'slsqb' is not available: use 'BFGS', 'SLSQP' or 'trust-constr'"), names, String("'slsqb'"),
              String("SLSQP"), String("'BFGS', 'SLSQP' or 'trust-constr'"), String(""))
    _suggests(String("numeric_mode must be fast, identical or None, got 'identicle'"), names, String("'identicle'"),
              String("identical"), String("fast, identical or None"), String(""))
    _suggests(String("unknown objective 'rosenbrok' ('rosenbrock', 'quadratic')"), names, String("'rosenbrok'"),
              String("rosenbrock"), String("'rosenbrock', 'quadratic'"), String(""))
    _suggests(String("f: no facet is named 'gpus': the facets are cpu, gpu"), names, String("'gpus'"), String("gpu"),
              String("cpu, gpu"), String(""))
    # what follows the list says why, and is no word of it
    _suggests(String("f: metric 'euclid' is not one of 'euclidean' and 'cityblock': on a line the plan is found by sorting"), names,
              String("'euclid'"), String("euclidean"), String("'euclidean' and 'cityblock'"), String(""))
    # far from every word: none is suggested. A number and a type have no nearest word
    _suggests(String("device must be 'gpu', 'cpu' or None, got 'quantum'"), names, String("'quantum'"), String(""),
              String("'gpu', 'cpu' or None"), String(""))
    _suggests(String("The 'tol' parameter of Lasso must be a float in the range [0.0, inf). Got -1 instead."), names, String("-1"),
              String(""), String("a float in the range [0.0, inf)"), String(""))
    _suggests(String("max_iter must be an int, got str"), names, String("str"), String(""), String("an int"), String(""))
    # an argument the operation does not have: the one it has, and all of them
    _suggests(String("f() got an unexpected keyword argument 'tolerance'"), names, String(""), String("tol"),
              String("tol, max_iter, method"), String(""))
    _suggests(String("f() got an unexpected keyword argument 'maxiter'"), names, String(""), String("max_iter"),
              String("tol, max_iter, method"), String(""))
    # another operation, by its path; a full stop behind it is the sentence's
    _suggests(String("k reaches the order of A. Use mojolearn.linalg.eigh on the dense matrix."), names, String(""), String(""),
              String(""), String("linalg.eigh"))
    _suggests(String("x is complex: use mojolearn.fft.fft."), names, String(""), String(""), String("mojolearn.fft.fft"),
              String("fft.fft"))
    # an array of a wrong shape, in the two ways the families say it: the shape given, and the one it has to have
    var arrays: List[String] = ["nodes", "theta"]
    _suggests(String("nodes has shape (3, 4); it is (2, n), a row for each variable, or one point of 2 numbers"), arrays,
              String("shape (3, 4)"), String(""), String("(2, n), a row for each variable, or one point of 2 numbers"), String(""))
    _suggests(String("theta is (samples, features), got shape (3,)"), arrays, String("shape (3,)"), String(""),
              String("(samples, features)"), String(""))
    # a name asked of a program: the one it has
    _suggests(String("wrt: the program has no input or parameter 'input5' (it has: input0, parameter0)"), names, String("'input5'"),
              String("input0"), String("input0, parameter0"), String(""))
    # words that suggest nothing say nothing
    _suggests(String("x is singular"), names, String(""), String(""), String(""), String(""))


def test_a_gradient_refusal_names_what_has_a_rule() raises:
    var head = String("ValueError: backward: the function 'stats.gamma.cdf' has no derivative rule for these arguments, and the loss depends on a tensor it was given that requires a gradient. Give it a detached tensor (Session.detach) to use its result as a constant, or define the rule with Session.custom_op")
    var listed = error_identity(
        head + ". Its rule serves real values, and gradients with respect to x, loc, scale only: the others have no closed form in the library's functions",
        String("ValueError"), String("Session.backward"), List[String]())
    require(listed.operation == "stats.gamma.cdf" and listed.supported == "x, loc, scale", "the listed arguments: '"
            + listed.operation + "', '" + listed.supported + "'")
    var told = error_identity(head + ". Its rule serves c and x, not the knots", String("ValueError"),
                              String("Session.backward"), List[String]())
    require(told.supported == "c and x, not the knots", "the rule's own words: '" + told.supported + "'")
    var none = error_identity(head, String("ValueError"), String("Session.backward"), List[String]())
    require(none.supported == "" and none.error == "UNSUPPORTED_GRADIENT", "no rule at all: '" + none.supported + "'")


def test_a_field_line_of_the_refusal_stands_as_given() raises:
    var fields = refusal_result_fields(String("ValueError: no") + refusal_field("error", "WRONG_STATE"))
    require(_value(fields, String("error")) == "WRONG_STATE", "the site's own identifier")
    require(_value(fields, String("message")) == "ValueError: no" and _value(fields, String("reason")) == "no",
            "its words, with and without the class word")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
