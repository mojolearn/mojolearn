// SPDX-License-Identifier: Apache-2.0
//
// The tests' only helper (no test framework): CHECK(condition), expect_error(line, call, text, what) (the whole text)
// and expect_ok count passes and failures; summary() prints them and is the runner's exit status (nonzero on any
// failure).
#ifndef MOJOLEARN_CPP_TESTS_CHECK_HPP
#define MOJOLEARN_CPP_TESTS_CHECK_HPP

#include <cstdio>
#include <exception>
#include <string>

#include "mojolearn/mojolearn.hpp"

namespace check {

inline int &failures() {
    static int n = 0;
    return n;
}

inline int &passes() {
    static int n = 0;
    return n;
}

inline void fail(int line, const std::string &what) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what.c_str());
    ++failures();
}

inline void pass() { ++passes(); }

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        if (condition) {                                                                                               \
            ::check::pass();                                                                                           \
        } else {                                                                                                       \
            ::check::fail(__LINE__, #condition);                                                                       \
        }                                                                                                              \
    } while (0)

/// `call` must throw a mojolearn::Error whose text IS `text`, whole (the core's words as the conformance table or the
/// core's source has them; a substring would pass a wrong or wrapped message).
template <class F>
void expect_error(int line, F &&call, const std::string &text, const std::string &what) {
    try {
        call();
    } catch (const mojolearn::Error &e) {
        if (std::string(e.what()) != text) {
            fail(line, what + ": expected the text <" + text + ">, got <" + e.what() + ">");
        } else {
            pass();
        }
        return;
    } catch (const std::exception &e) {
        fail(line, what + ": a non-mojolearn exception <" + e.what() + ">");
        return;
    }
    fail(line, what + ": no error; expected <" + text + ">");
}

/// `call` must throw a mojolearn::Error of a Python class with words after it ("NotImplementedError: ..."): ONLY where
/// no table holds the core's words (an unrouted family: core/member_route_resolve.mojo `member_route_refusal` words
/// name this library's column, which neither capi/tests/conformance.cases nor the manifest carries).
template <class F>
void expect_refused(int line, F &&call, const std::string &what) {
    try {
        call();
    } catch (const mojolearn::Error &e) {
        // (lane adopt-go-cpp, B8: the core's kind is "Error" for a text that names no class, so the text must START with
        // the kind and ": ")
        const std::string text = e.what();
        if (e.kind().empty() || text.size() <= e.kind().size() + 2 ||
            text.compare(0, e.kind().size() + 2, e.kind() + ": ") != 0) {
            fail(line, what + ": expected a Python class word and its text, got <" + e.what() + ">");
        } else {
            pass();
        }
        return;
    } catch (const std::exception &e) {
        fail(line, what + ": a non-mojolearn exception <" + e.what() + ">");
        return;
    }
    fail(line, what + ": no error; expected a refusal");
}

/// `call` must not throw; a mojolearn::Error is reported with its text.
template <class F>
void expect_ok(int line, F &&call, const std::string &what) {
    try {
        call();
        pass();
    } catch (const std::exception &e) {
        fail(line, what + ": " + e.what());
    }
}

inline int summary(const char *suite) {
    std::printf("%s: %d passed, %d failed\n", suite, passes(), failures());
    return failures() == 0 ? 0 : 1;
}

} // namespace check

#endif // MOJOLEARN_CPP_TESTS_CHECK_HPP
